//! virtio-blk (device 2) over the κ disk, or over a volume: a file of the owner's.
//!
//! Requests are served in the notifying vCPU's own thread: a read is a copy from the overlay,
//! the store or the verified base straight into the guest's buffers, so there is no queue to a
//! worker and no second copy.

use std::sync::{Arc, Mutex};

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

/// What a block device reads and writes.
enum Backing {
    /// The root disk: an overlay over verified pieces, kept only as names at a sleep.
    Kappa(Arc<Mutex<KappaDisk>>),
    /// A volume: the owner's file, written in place and synced on a flush.
    File(std::fs::File),
}

impl Backing {
    fn read(&mut self, pos: u64, b: &mut [u8]) -> bool {
        match self {
            Backing::Kappa(d) => d.lock().is_ok_and(|mut d| d.read(pos, b).is_ok()),
            Backing::File(f) => at::read(f, pos, b),
        }
    }
    fn write(&mut self, pos: u64, b: &[u8]) -> bool {
        match self {
            Backing::Kappa(d) => d.lock().is_ok_and(|mut d| d.write(pos, b).is_ok()),
            Backing::File(f) => at::write(f, pos, b),
        }
    }
    /// Nothing is promised of the root disk past a sleep but the names, so its flush has
    /// nothing to wait for. A volume's flush is the file's: the guest is told only once the
    /// host says the bytes are kept.
    fn flush(&mut self) -> bool {
        match self {
            Backing::Kappa(_) => true,
            Backing::File(f) => f.sync_data().is_ok(),
        }
    }
    /// Where the backing ends, when the device itself must hold requests to it.
    fn end(&self) -> Option<u64> {
        match self {
            Backing::Kappa(_) => None,
            Backing::File(f) => f.metadata().ok().map(|m| m.len() / 512 * 512),
        }
    }
}

/// Whole reads and writes of a file at a position, with no seek shared between calls.
mod at {
    use std::fs::File;
    #[cfg(unix)]
    pub fn read(f: &File, pos: u64, b: &mut [u8]) -> bool {
        std::os::unix::fs::FileExt::read_exact_at(f, b, pos).is_ok()
    }
    #[cfg(unix)]
    pub fn write(f: &File, pos: u64, b: &[u8]) -> bool {
        std::os::unix::fs::FileExt::write_all_at(f, b, pos).is_ok()
    }
    #[cfg(windows)]
    pub fn read(f: &File, mut pos: u64, mut b: &mut [u8]) -> bool {
        use std::os::windows::fs::FileExt;
        while !b.is_empty() {
            match f.seek_read(b, pos) {
                Ok(0) | Err(_) => return false,
                Ok(n) => {
                    b = &mut b[n..];
                    pos += n as u64;
                }
            }
        }
        true
    }
    #[cfg(windows)]
    pub fn write(f: &File, mut pos: u64, mut b: &[u8]) -> bool {
        use std::os::windows::fs::FileExt;
        while !b.is_empty() {
            match f.seek_write(b, pos) {
                Ok(0) | Err(_) => return false,
                Ok(n) => {
                    b = &b[n..];
                    pos += n as u64;
                }
            }
        }
        true
    }
}

/// The block device.
pub struct Blk {
    disk: Backing,
    /// Where a volume's file ends; `None` for the root disk, which holds its own bounds.
    end: Option<u64>,
    capacity: u64,
    buf: Vec<u8>,
}

impl Blk {
    /// A device over `disk`.
    #[must_use]
    pub fn new(disk: Arc<Mutex<KappaDisk>>) -> Self {
        let capacity = disk.lock().map(|d| d.len() / 512).unwrap_or(0);
        Self {
            disk: Backing::Kappa(disk),
            end: None,
            capacity,
            buf: vec![0u8; CHUNK],
        }
    }

    /// A volume over the owner's `file`: its whole sectors, written in place.
    #[must_use]
    pub fn volume(file: std::fs::File) -> Self {
        let disk = Backing::File(file);
        let end = disk.end().unwrap_or(0);
        Self {
            disk,
            end: Some(end),
            capacity: end / 512,
            buf: vec![0u8; CHUNK],
        }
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
        let (disk, end) = (&mut self.disk, self.end.unwrap_or(u64::MAX));
        match ty {
            T_IN | T_OUT => {
                let write = ty == T_OUT;
                let mut pos = sector.saturating_mul(512);
                let mut moved = 0u32;
                for (addr, len) in Self::segments(c, write) {
                    let mut k = 0usize;
                    while k < len {
                        let n = (len - k).min(CHUNK);
                        let b = &mut self.buf[..n];
                        // A volume's file ends where the guest was told it does: nothing past it
                        // is read, and a write there does not grow the owner's file.
                        let ok = pos.checked_add(n as u64).is_some_and(|e| e <= end)
                            && if write {
                                mem.read(addr + k as u64, b).is_ok() && disk.write(pos, b)
                            } else {
                                disk.read(pos, b) && mem.write(addr + k as u64, b).is_ok()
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
            T_FLUSH => (if disk.flush() { S_OK } else { S_IOERR }, 0),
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
        c[20..24].copy_from_slice(&4096u32.to_le_bytes()); // blk_size
        c
    }
    fn notify(&mut self, _q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let mut used = false;
        // A malformed chain was consumed; rings outside RAM end the pass.
        while let Ok(Some(c)) = queues[0].pop(mem) {
            let (status, written) = self.serve(mem, &c);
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
    use super::super::testmem::VecMem;
    use super::super::{Chain, Desc};
    use super::*;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::sync::Mutex;

    /// A request of `ty` at `sector` with `data` bytes of payload at guest address 0x100.
    fn request(mem: &VecMem, ty: u32, sector: u64, data: usize) -> Chain {
        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(&ty.to_le_bytes());
        hdr[8..].copy_from_slice(&sector.to_le_bytes());
        mem.write(0, &hdr).unwrap();
        let payload = Desc {
            addr: 0x100,
            len: data as u32,
            write: ty == T_IN,
        };
        let status = Desc {
            addr: 0x2000,
            len: 1,
            write: true,
        };
        let head = Desc {
            addr: 0,
            len: 16,
            write: false,
        };
        let descs = if ty == T_IN {
            // The status byte is the last writable byte: one descriptor holds data and status.
            vec![
                head,
                Desc {
                    len: data as u32 + 1,
                    ..payload
                },
            ]
        } else {
            vec![head, payload, status]
        };
        Chain { head: 0, descs }
    }

    fn volume(len: u64) -> (std::path::PathBuf, Blk) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("hv-volume-{}-{n}", std::process::id()));
        std::fs::File::create(&path).unwrap().set_len(len).unwrap();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        (path, Blk::volume(file))
    }

    #[test]
    fn a_volume_keeps_what_the_guest_writes_in_the_owners_file() {
        let (path, mut blk) = volume(8 * 512);
        let mem = VecMem(Mutex::new(vec![0u8; 0x3000]));
        mem.write(0x100, &[0xA5u8; 1024]).unwrap();
        assert_eq!(blk.serve(&mem, &request(&mem, T_OUT, 2, 1024)).0, S_OK);
        assert_eq!(blk.serve(&mem, &request(&mem, T_FLUSH, 0, 0)).0, S_OK);
        // On the file itself, at the sector's place, and nowhere else.
        let mut on_disk = Vec::new();
        std::fs::File::open(&path)
            .unwrap()
            .read_to_end(&mut on_disk)
            .unwrap();
        assert_eq!(on_disk.len(), 8 * 512);
        assert!(on_disk[..1024].iter().all(|b| *b == 0));
        assert!(on_disk[1024..2048].iter().all(|b| *b == 0xA5));
        assert!(on_disk[2048..].iter().all(|b| *b == 0));
        // Read back through the device.
        mem.write(0x100, &[0u8; 1024]).unwrap();
        assert_eq!(blk.serve(&mem, &request(&mem, T_IN, 2, 1024)), (S_OK, 1024));
        let mut back = [0u8; 1024];
        mem.read(0x100, &mut back).unwrap();
        assert!(back.iter().all(|b| *b == 0xA5));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_volume_ends_where_its_file_does() {
        let (path, mut blk) = volume(8 * 512 + 100); // the odd bytes are not a sector
        assert_eq!(blk.capacity, 8);
        let mem = VecMem(Mutex::new(vec![0u8; 0x3000]));
        // A write that would run past the last sector is refused and the file does not grow.
        assert_eq!(blk.serve(&mem, &request(&mem, T_OUT, 7, 1024)).0, S_IOERR);
        assert_eq!(blk.serve(&mem, &request(&mem, T_IN, 8, 512)).0, S_IOERR);
        assert_eq!(
            blk.serve(&mem, &request(&mem, T_OUT, u64::MAX / 2, 512)).0,
            S_IOERR
        );
        let mut f = std::fs::File::open(&path).unwrap();
        assert_eq!(f.seek(SeekFrom::End(0)).unwrap(), 8 * 512 + 100);
        let _ = f.flush();
        let _ = std::fs::remove_file(path);
    }
}
