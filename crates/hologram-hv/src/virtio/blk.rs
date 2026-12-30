//! virtio-blk (device 2) over the κ disk.
//!
//! Requests are served in the notifying vCPU's own thread: a read is a copy from the overlay,
//! the store or the verified base straight into the guest's buffers, so there is no queue to a
//! worker and no second copy.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::{Device, GuestMem, Queue, F_VERSION_1};
use crate::disk::KappaDisk;

const T_IN: u32 = 0;
const T_OUT: u32 = 1;
const T_FLUSH: u32 = 4;
const T_GET_ID: u32 = 8;
const S_OK: u8 = 0;
const S_IOERR: u8 = 1;
const S_UNSUPP: u8 = 2;
const F_FLUSH: u64 = 1 << 9;
const F_BLK_SIZE: u64 = 1 << 6;
const F_SEG_MAX: u64 = 1 << 2;

/// The bounce buffer: requests are streamed through it, so a large request costs no allocation.
const CHUNK: usize = 128 * 1024;

/// The answer to a flush (HCI-120): done only once the disk's save is done, else an error.
/// The save runs on the storage thread, and the guest waits until that save finishes.
fn flush_status(saver: &Saver) -> u8 {
    if saver.save() {
        S_OK
    } else {
        S_IOERR
    }
}

/// Saves the disk off the thread that serves the guest. Dropping it ends the thread.
struct Saver {
    tx: Option<std::sync::mpsc::Sender<std::sync::mpsc::Sender<Result<(), String>>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Saver {
    fn start(disk: Arc<Mutex<KappaDisk>>) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<std::sync::mpsc::Sender<Result<(), String>>>();
        let thread = std::thread::Builder::new()
            .name("hv-storage".into())
            .spawn(move || {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                crate::kvm::seccomp::confine(crate::kvm::seccomp::Role::Storage);
                while let Ok(reply) = rx.recv() {
                    let result = match disk.lock() {
                        Ok(mut d) => d.flush().map(|_| ()).map_err(|e| format!("{e:?}")),
                        Err(_) => Err("disk lock poisoned".into()),
                    };
                    if let Err(ref e) = result {
                        eprintln!("hologram-hv: disk save failed: {e}");
                    }
                    let _ = reply.send(result);
                }
            })
            .expect("storage thread");
        Self {
            tx: Some(tx),
            thread: Some(thread),
        }
    }

    fn save(&self) -> bool {
        let (tx, rx) = std::sync::mpsc::channel();
        let Some(sender) = self.tx.as_ref() else {
            eprintln!("hologram-hv: disk save failed: storage thread stopped");
            return false;
        };
        if sender.send(tx).is_err() {
            eprintln!("hologram-hv: disk save failed: storage thread stopped");
            return false;
        }
        match rx.recv() {
            Ok(Ok(())) => true,
            Ok(Err(_)) => false,
            Err(_) => {
                eprintln!("hologram-hv: disk save failed: storage thread stopped");
                false
            }
        }
    }
}

impl Drop for Saver {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The byte where a request at `sector` (512-byte units) starts; none when it doesn't fit in 64
/// bits, so such a request is an error, never a request at the start of the disk.
fn byte_place(sector: u64) -> Option<u64> {
    sector.checked_mul(512)
}

/// What the guest last did with its disk, for a sleep that waits until it has written everything.
#[derive(Clone, Default)]
pub struct Seen(Arc<Mutex<Last>>);

#[derive(Default)]
struct Last {
    /// Requests to make what was written permanent, each done on this computer.
    kept: u64,
    /// A request is being served.
    busy: bool,
    /// When the last one was done.
    at: Option<Instant>,
}

impl Seen {
    /// How many requests to make everything permanent were done, and for how many milliseconds
    /// the disk has not been used: 0 only while it is, `u64::MAX` when it never was.
    #[must_use]
    pub fn look(&self) -> (u64, u64) {
        let ms = |t: Instant| (t.elapsed().as_millis() as u64).max(1);
        self.0.lock().map_or((0, 0), |l| {
            (l.kept, if l.busy { 0 } else { l.at.map_or(u64::MAX, ms) })
        })
    }

    fn begin(&self) {
        if let Ok(mut l) = self.0.lock() {
            l.busy = true;
        }
    }

    fn end(&self, kept: bool) {
        if let Ok(mut l) = self.0.lock() {
            l.kept += u64::from(kept);
            (l.busy, l.at) = (false, Some(Instant::now()));
        }
    }
}

/// The block device.
pub struct Blk {
    seen: Seen,
    disk: Arc<Mutex<KappaDisk>>,
    saver: Saver,
    capacity: u64,
    /// The block size told to Linux, as the disk's mark records it (`hvBlock`).
    block: u32,
    buf: Vec<u8>,
    /// The request just served made everything permanent.
    kept: bool,
}

impl Blk {
    /// A device over `disk`.
    #[must_use]
    pub fn new(disk: Arc<Mutex<KappaDisk>>) -> Self {
        let (capacity, block) = disk
            .lock()
            .map(|d| (d.len() / 512, d.block()))
            .unwrap_or_default();
        let saver = Saver::start(disk.clone());
        Self {
            seen: Seen::default(),
            disk,
            saver,
            capacity,
            block,
            buf: vec![0u8; CHUNK],
            kept: false,
        }
    }

    /// What the guest did with the disk, as it goes on.
    #[must_use]
    pub fn seen(&self) -> Seen {
        self.seen.clone()
    }

    /// The data segments of a request: for a read, the writable descriptors less the final
    /// status byte; for a write, the readable ones after the 16-byte header.
    fn segments(c: &super::Chain, write: bool) -> Vec<(u64, usize)> {
        let mut segs = Vec::new();
        if write {
            let mut skip = 16usize;
            for d in c.descs.iter().filter(|d| !d.write) {
                let len = d.len as usize;
                if skip >= len {
                    skip -= len;
                    continue;
                }
                segs.push((d.addr + skip as u64, len - skip));
                skip = 0;
            }
        } else {
            for d in c.descs.iter().filter(|d| d.write) {
                segs.push((d.addr, d.len as usize));
            }
            if let Some(last) = segs.last_mut() {
                last.1 = last.1.saturating_sub(1);
            }
        }
        segs
    }

    fn serve(&mut self, mem: &dyn GuestMem, c: &super::Chain) -> (u8, u32) {
        let mut hdr = [0u8; 16];
        if c.descs.first().is_none_or(|d| d.write || d.len < 16)
            || mem.read(c.descs[0].addr, &mut hdr).is_err()
        {
            return (S_IOERR, 0);
        }
        let ty = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let sector = u64::from_le_bytes(hdr[8..16].try_into().unwrap_or_default());
        if ty == T_FLUSH {
            let status = flush_status(&self.saver);
            self.kept = status == S_OK;
            return (status, 0);
        }
        let Ok(mut disk) = self.disk.lock() else {
            return (S_IOERR, 0);
        };
        match ty {
            T_IN | T_OUT => {
                let write = ty == T_OUT;
                let Some(mut pos) = byte_place(sector) else {
                    return (S_IOERR, 0);
                };
                let mut moved = 0u32;
                for (addr, len) in Self::segments(c, write) {
                    let mut k = 0usize;
                    while k < len {
                        let n = (len - k).min(CHUNK);
                        let b = &mut self.buf[..n];
                        let ok = if write {
                            mem.read(addr + k as u64, b).is_ok() && disk.write(pos, b).is_ok()
                        } else {
                            disk.read(pos, b).is_ok() && mem.write(addr + k as u64, b).is_ok()
                        };
                        if !ok {
                            return (S_IOERR, moved);
                        }
                        pos += n as u64;
                        k += n;
                        if !write {
                            moved += n as u32;
                        }
                    }
                }
                (S_OK, moved)
            }
            T_GET_ID => {
                let mut id = [0u8; 20];
                id[..11].copy_from_slice(b"hologram-hv");
                match c.write_at(mem, 0, &id) {
                    Ok(w) => (S_OK, w as u32),
                    Err(_) => (S_IOERR, 0),
                }
            }
            _ => (S_UNSUPP, 0),
        }
    }
}

impl Device for Blk {
    fn id(&self) -> u32 {
        2
    }
    fn features(&self) -> u64 {
        F_VERSION_1 | F_FLUSH | F_BLK_SIZE | F_SEG_MAX
    }
    fn queues(&self) -> usize {
        1
    }
    fn config(&self) -> Vec<u8> {
        let mut c = vec![0u8; 24];
        c[0..8].copy_from_slice(&self.capacity.to_le_bytes());
        c[12..16].copy_from_slice(&126u32.to_le_bytes()); // seg_max
        c[20..24].copy_from_slice(&self.block.to_le_bytes()); // blk_size
        c
    }
    fn notify(&mut self, _q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let mut used = false;
        // A malformed chain was consumed; rings outside RAM end the pass.
        while let Ok(Some(c)) = queues[0].pop(mem) {
            self.seen.begin();
            let (status, written) = self.serve(mem, &c);
            self.seen.end(std::mem::take(&mut self.kept));
            // The status byte is the last writable byte of the chain.
            let at = c.writable_len().saturating_sub(1);
            let _ = c.write_at(mem, at, &[status]);
            let _ = queues[0].put(mem, c.head, written + 1);
            used = true;
        }
        used
    }
}

#[cfg(test)]
mod tests {
    use super::{byte_place, Seen};

    /// Only a request that is done counts, and a disk in use is never at rest.
    #[test]
    fn what_was_seen_is_what_was_done() {
        let seen = Seen::default();
        assert_eq!(seen.look(), (0, u64::MAX));
        seen.begin();
        assert_eq!(seen.look(), (0, 0));
        seen.end(false);
        let (kept, rest) = seen.look();
        assert!(kept == 0 && rest > 0, "over, and not in use");
        seen.begin();
        seen.end(true);
        std::thread::sleep(std::time::Duration::from_millis(3));
        let (kept, rest) = seen.clone().look();
        assert!(kept == 1 && (3..1000).contains(&rest));
    }

    /// A sector whose byte place doesn't fit in 64 bits is no place at all.
    #[test]
    fn a_sector_past_the_byte_range_is_no_place() {
        assert_eq!(byte_place(2), Some(1024));
        assert_eq!(
            byte_place((u64::MAX >> 9) - 1),
            Some(((u64::MAX >> 9) - 1) * 512)
        );
        assert_eq!(byte_place(1 << 55), None);
        assert_eq!(byte_place(u64::MAX), None);
    }
}
