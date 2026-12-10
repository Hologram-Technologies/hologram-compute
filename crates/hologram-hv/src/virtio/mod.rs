//! Virtio over MMIO (virtio 1.2, §4.2: the "version 2" register layout), split virtqueues, and
//! the devices, written against [`GuestMem`] so every backend shares them.
//!
//! Every access to guest memory is a bounded copy through [`GuestMem`]; a descriptor that points
//! outside RAM, a chain longer than its queue, or a loop ends the request, never the monitor.

pub mod blk;
pub mod fs;
pub mod gpu;
pub mod input;
pub mod net;
pub mod serial;
pub mod vsock;

use std::sync::atomic::{fence, Ordering};

/// Guest physical memory as the devices see it.
pub trait GuestMem: Send + Sync {
    /// Copy `buf.len()` bytes from guest physical `gpa`.
    ///
    /// # Errors
    ///
    /// [`OutOfRange`] when any byte lies outside RAM.
    fn read(&self, gpa: u64, buf: &mut [u8]) -> Result<(), OutOfRange>;
    /// Copy `data` to guest physical `gpa`, and remember the pages as written (they are fresh
    /// at the next sleep).
    ///
    /// # Errors
    ///
    /// [`OutOfRange`] when any byte lies outside RAM.
    fn write(&self, gpa: u64, data: &[u8]) -> Result<(), OutOfRange>;
    /// The host's own address of guest bytes `[gpa, gpa + len)`, where the memory can give one
    /// (the bytes are in RAM and lie in one piece on the host). A device that hands guest
    /// memory to a library needs it; every other device copies with `read` and `write`.
    fn host(&self, _gpa: u64, _len: usize) -> Option<*mut u8> {
        None
    }
    /// Remember `[gpa, gpa + len)` as written through an address `host` gave, so the pages are
    /// fresh at the next sleep.
    fn wrote(&self, _gpa: u64, _len: usize) {}
}

/// A guest address outside RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutOfRange;

fn rd16(m: &dyn GuestMem, a: u64) -> Result<u16, OutOfRange> {
    let mut b = [0; 2];
    m.read(a, &mut b)?;
    Ok(u16::from_le_bytes(b))
}

/// `VIRTIO_F_VERSION_1`.
pub const F_VERSION_1: u64 = 1 << 32;

const DESC_NEXT: u16 = 1;
const DESC_WRITE: u16 = 2;

/// One descriptor of a chain.
#[derive(Debug, Clone, Copy)]
pub struct Desc {
    /// Guest address.
    pub addr: u64,
    /// Length in bytes.
    pub len: u32,
    /// Whether the device writes it.
    pub write: bool,
}

/// A descriptor chain taken from the available ring.
#[derive(Debug, Clone)]
pub struct Chain {
    /// The head index, returned through the used ring.
    pub head: u16,
    /// The descriptors, in order.
    pub descs: Vec<Desc>,
}

impl Chain {
    /// Every byte of the device-readable descriptors, in order (at most `limit`).
    ///
    /// # Errors
    ///
    /// When a descriptor lies outside RAM.
    pub fn read_all(&self, m: &dyn GuestMem, limit: usize) -> Result<Vec<u8>, OutOfRange> {
        let mut out = Vec::new();
        for d in self.descs.iter().filter(|d| !d.write) {
            let n = (d.len as usize).min(limit.saturating_sub(out.len()));
            let at = out.len();
            out.resize(at + n, 0);
            m.read(d.addr, &mut out[at..])?;
        }
        Ok(out)
    }

    /// Bytes the device may write.
    #[must_use]
    pub fn writable_len(&self) -> usize {
        self.descs
            .iter()
            .filter(|d| d.write)
            .map(|d| d.len as usize)
            .sum()
    }

    /// Write `data` into the device-writable descriptors starting `skip` bytes in; returns how
    /// many bytes fit.
    ///
    /// # Errors
    ///
    /// When a descriptor lies outside RAM.
    pub fn write_at(
        &self,
        m: &dyn GuestMem,
        mut skip: usize,
        mut data: &[u8],
    ) -> Result<usize, OutOfRange> {
        let mut done = 0;
        for d in self.descs.iter().filter(|d| d.write) {
            let len = d.len as usize;
            if skip >= len {
                skip -= len;
                continue;
            }
            let n = (len - skip).min(data.len());
            m.write(d.addr + skip as u64, &data[..n])?;
            done += n;
            data = &data[n..];
            skip = 0;
            if data.is_empty() {
                break;
            }
        }
        Ok(done)
    }
}

/// A split virtqueue as the driver configured it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Queue {
    /// Entries (a power of two, at most the device's maximum).
    pub size: u16,
    /// Driver set `QueueReady`.
    pub ready: bool,
    /// Descriptor table.
    pub desc: u64,
    /// Available (driver) ring.
    pub avail: u64,
    /// Used (device) ring.
    pub used: u64,
    /// The next available entry the device will take.
    pub next_avail: u16,
    /// The next used entry the device will fill.
    pub next_used: u16,
}

impl Queue {
    /// Take the next available chain, if the driver offered one.
    ///
    /// # Errors
    ///
    /// When the rings or a descriptor lie outside RAM, or the chain is malformed (then the
    /// head is still consumed, so a bad chain is skipped, not retried forever).
    pub fn pop(&mut self, m: &dyn GuestMem) -> Result<Option<Chain>, OutOfRange> {
        if !self.ready || self.size == 0 {
            return Ok(None);
        }
        let idx = rd16(m, self.avail + 2)?;
        if idx == self.next_avail {
            return Ok(None);
        }
        fence(Ordering::Acquire);
        let slot = u64::from(self.next_avail % self.size);
        let head = rd16(m, self.avail + 4 + 2 * slot)?;
        self.next_avail = self.next_avail.wrapping_add(1);
        let mut descs = Vec::new();
        let mut i = head;
        loop {
            if i >= self.size || descs.len() >= usize::from(self.size) {
                return Err(OutOfRange);
            }
            let mut d = [0u8; 16];
            m.read(self.desc + 16 * u64::from(i), &mut d)?;
            let addr = u64::from_le_bytes(d[0..8].try_into().map_err(|_| OutOfRange)?);
            let len = u32::from_le_bytes(d[8..12].try_into().map_err(|_| OutOfRange)?);
            let flags = u16::from_le_bytes([d[12], d[13]]);
            let next = u16::from_le_bytes([d[14], d[15]]);
            descs.push(Desc {
                addr,
                len,
                write: flags & DESC_WRITE != 0,
            });
            if flags & DESC_NEXT == 0 {
                break;
            }
            i = next;
        }
        Ok(Some(Chain { head, descs }))
    }

    /// Return a chain to the driver with `len` bytes written.
    ///
    /// # Errors
    ///
    /// When the used ring lies outside RAM.
    pub fn put(&mut self, m: &dyn GuestMem, head: u16, len: u32) -> Result<(), OutOfRange> {
        let slot = u64::from(self.next_used % self.size);
        let mut e = [0u8; 8];
        e[..4].copy_from_slice(&u32::from(head).to_le_bytes());
        e[4..].copy_from_slice(&len.to_le_bytes());
        m.write(self.used + 4 + 8 * slot, &e)?;
        self.next_used = self.next_used.wrapping_add(1);
        fence(Ordering::Release);
        m.write(self.used + 2, &self.next_used.to_le_bytes())
    }

    fn save(&self, o: &mut Vec<u8>) {
        o.extend_from_slice(&self.size.to_le_bytes());
        o.push(u8::from(self.ready));
        for v in [self.desc, self.avail, self.used] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.extend_from_slice(&self.next_avail.to_le_bytes());
        o.extend_from_slice(&self.next_used.to_le_bytes());
    }

    fn load(r: &mut crate::kappa::Reader<'_>) -> Option<Self> {
        let size = u16::from_le_bytes(r.take(2).ok()?.try_into().ok()?);
        let ready = r.take(1).ok()?[0] != 0;
        let desc = r.u64().ok()?;
        let avail = r.u64().ok()?;
        let used = r.u64().ok()?;
        let next_avail = u16::from_le_bytes(r.take(2).ok()?.try_into().ok()?);
        let next_used = u16::from_le_bytes(r.take(2).ok()?.try_into().ok()?);
        Some(Self {
            size,
            ready,
            desc,
            avail,
            used,
            next_avail,
            next_used,
        })
    }
}

/// A virtio device behind a transport.
pub trait Device: Send {
    /// The virtio device ID.
    fn id(&self) -> u32;
    /// Offered features ([`F_VERSION_1`] included).
    fn features(&self) -> u64;
    /// Number of queues.
    fn queues(&self) -> usize;
    /// The configuration space.
    fn config(&self) -> Vec<u8>;
    /// The driver wrote `data` at `off` of the configuration space.
    fn config_write(&mut self, _off: usize, _data: &[u8]) {}
    /// Whether the configuration changed since this was last asked (the driver is then told).
    fn config_changed(&mut self) -> bool {
        false
    }
    /// The driver notified queue `q`. Returns whether a used buffer was added.
    fn notify(&mut self, q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool;
    /// Work arriving from the host side (network frames, agent bytes). Returns whether a used
    /// buffer was added.
    fn poll(&mut self, _queues: &mut [Queue], _mem: &dyn GuestMem) -> bool {
        false
    }
    /// Whether the device's work may take long enough that the guest's processor should not
    /// wait for it: the machine then serves its queues on a thread of their own.
    fn later(&self) -> bool {
        false
    }
    /// The driver reset the device.
    fn reset(&mut self) {}
    /// State beyond the transport's that a sleep must keep.
    fn save(&self) -> Vec<u8> {
        Vec::new()
    }
    /// The dual of [`Device::save`].
    fn restore(&mut self, _state: &[u8]) {}
    /// Shared memory region `id` of the device, as (guest address, length): memory the device
    /// lends the driver beside the queues (virtio 1.2 §2.10). None when it has no such region.
    fn shm(&self, _id: u8) -> Option<(u64, u64)> {
        None
    }
}

/// The virtio-mmio register file around one device.
pub struct Transport {
    /// The device.
    pub dev: Box<dyn Device>,
    /// Its queues.
    pub queues: Vec<Queue>,
    status: u32,
    dev_feat_sel: u32,
    drv_feat_sel: u32,
    drv_features: u64,
    queue_sel: u32,
    /// The shared memory region the driver is asking about (`SHMSel`). Only read while the
    /// driver sets the device up, so a sleep does not keep it.
    shm_sel: u32,
    isr: u32,
    config_gen: u32,
}

/// The largest queue a device offers.
pub const QUEUE_MAX: u16 = 256;

impl Transport {
    /// A transport for `dev`.
    #[must_use]
    pub fn new(dev: Box<dyn Device>) -> Self {
        let n = dev.queues();
        Self {
            dev,
            queues: vec![Queue::default(); n],
            status: 0,
            dev_feat_sel: 0,
            drv_feat_sel: 0,
            drv_features: 0,
            queue_sel: 0,
            shm_sel: 0,
            isr: 0,
            config_gen: 0,
        }
    }

    fn q(&mut self) -> Option<&mut Queue> {
        self.queues.get_mut(self.queue_sel as usize)
    }

    /// Whether the device asks for its queues to be served off the guest's processors
    /// ([`Device::later`]).
    #[must_use]
    pub fn later(&self) -> bool {
        self.dev.later()
    }

    /// Whether the driver has finished setting the device up (`DRIVER_OK`).
    #[must_use]
    pub fn live(&self) -> bool {
        self.status & 4 != 0
    }

    /// A register read at `off` within the window.
    pub fn read(&mut self, off: u64, data: &mut [u8]) {
        if off >= 0x100 {
            let cfg = self.dev.config();
            for (i, b) in data.iter_mut().enumerate() {
                *b = cfg.get((off - 0x100) as usize + i).copied().unwrap_or(0);
            }
            return;
        }
        let v: u32 = match off {
            0x000 => 0x7472_6976,
            0x004 => 2,
            0x008 => self.dev.id(),
            0x00c => 0x554d_4551,
            0x010 => {
                let f = self.dev.features();
                if self.dev_feat_sel == 0 {
                    f as u32
                } else if self.dev_feat_sel == 1 {
                    (f >> 32) as u32
                } else {
                    0
                }
            }
            0x034 => u32::from(if self.q().is_some() { QUEUE_MAX } else { 0 }),
            0x044 => u32::from(self.q().is_some_and(|q| q.ready)),
            0x060 => self.isr,
            0x070 => self.status,
            // The selected shared memory region: length then base, each low then high. One the
            // device does not have reads as absent (length and base all ones, virtio 1.2
            // §4.2.2.1), which is what a driver checks before it claims the region.
            0x0b0 | 0x0b4 | 0x0b8 | 0x0bc => {
                let region = u8::try_from(self.shm_sel)
                    .ok()
                    .and_then(|id| self.dev.shm(id));
                match (region, off) {
                    (Some((_, len)), 0x0b0) => len as u32,
                    (Some((_, len)), 0x0b4) => (len >> 32) as u32,
                    (Some((base, _)), 0x0b8) => base as u32,
                    (Some((base, _)), _) => (base >> 32) as u32,
                    (None, _) => u32::MAX,
                }
            }
            0x0fc => self.config_gen,
            _ => 0,
        };
        let b = v.to_le_bytes();
        let n = data.len().min(4);
        data[..n].copy_from_slice(&b[..n]);
    }

    /// A register write at `off`. Returns the queue the driver notified, if it did.
    pub fn write(&mut self, off: u64, data: &[u8]) -> Option<usize> {
        if off >= 0x100 {
            self.dev.config_write((off - 0x100) as usize, data);
            return None;
        }
        let mut b = [0u8; 4];
        let n = data.len().min(4);
        b[..n].copy_from_slice(&data[..n]);
        let v = u32::from_le_bytes(b);
        let lo = |x: &mut u64, v: u32| *x = (*x & !0xffff_ffff) | u64::from(v);
        let hi = |x: &mut u64, v: u32| *x = (*x & 0xffff_ffff) | (u64::from(v) << 32);
        match off {
            0x014 => self.dev_feat_sel = v,
            0x020 => {
                if self.drv_feat_sel == 0 {
                    lo(&mut self.drv_features, v);
                } else if self.drv_feat_sel == 1 {
                    hi(&mut self.drv_features, v);
                }
            }
            0x024 => self.drv_feat_sel = v,
            0x030 => self.queue_sel = v,
            0x0ac => self.shm_sel = v,
            0x038 => {
                if let Some(q) = self.q() {
                    q.size = (v as u16).min(QUEUE_MAX);
                }
            }
            0x044 => {
                if let Some(q) = self.q() {
                    q.ready = v == 1;
                }
            }
            0x050 => return Some(v as usize),
            0x064 => self.isr &= !v,
            0x070 => {
                if v == 0 {
                    self.reset();
                } else {
                    self.status = v;
                }
            }
            0x080 => {
                if let Some(q) = self.q() {
                    lo(&mut q.desc, v)
                }
            }
            0x084 => {
                if let Some(q) = self.q() {
                    hi(&mut q.desc, v)
                }
            }
            0x090 => {
                if let Some(q) = self.q() {
                    lo(&mut q.avail, v)
                }
            }
            0x094 => {
                if let Some(q) = self.q() {
                    hi(&mut q.avail, v)
                }
            }
            0x0a0 => {
                if let Some(q) = self.q() {
                    lo(&mut q.used, v)
                }
            }
            0x0a4 => {
                if let Some(q) = self.q() {
                    hi(&mut q.used, v)
                }
            }
            _ => {}
        }
        None
    }

    fn reset(&mut self) {
        self.status = 0;
        self.isr = 0;
        self.drv_features = 0;
        for q in &mut self.queues {
            *q = Queue::default();
        }
        self.dev.reset();
    }

    /// Run the device for queue `q`; returns whether the guest must be interrupted.
    pub fn notify(&mut self, q: usize, mem: &dyn GuestMem) -> bool {
        if !self.live() || q >= self.queues.len() {
            return false;
        }
        let used = self.dev.notify(q, &mut self.queues, mem);
        if used {
            self.isr |= 1;
        }
        used | self.config_event()
    }

    /// Tell the driver of a configuration change, if there is one (interrupt status bit 1).
    fn config_event(&mut self) -> bool {
        let changed = self.dev.config_changed();
        if changed {
            self.isr |= 2;
            self.config_gen = self.config_gen.wrapping_add(1);
        }
        changed
    }

    /// Let the device take host-side work; returns whether the guest must be interrupted.
    pub fn poll(&mut self, mem: &dyn GuestMem) -> bool {
        if !self.live() {
            return false;
        }
        let used = self.dev.poll(&mut self.queues, mem);
        if used {
            self.isr |= 1;
        }
        used | self.config_event()
    }

    /// The transport's and the device's state.
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut o = Vec::new();
        for v in [
            self.status,
            self.dev_feat_sel,
            self.drv_feat_sel,
            self.queue_sel,
            self.isr,
            self.config_gen,
        ] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.extend_from_slice(&self.drv_features.to_le_bytes());
        o.extend_from_slice(&(self.queues.len() as u32).to_le_bytes());
        for q in &self.queues {
            q.save(&mut o);
        }
        let d = self.dev.save();
        o.extend_from_slice(&(d.len() as u64).to_le_bytes());
        o.extend_from_slice(&d);
        o
    }

    /// Step over one saved transport in `r` and return its device's own state.
    pub fn device_state<'a>(r: &mut crate::kappa::Reader<'a>) -> Option<&'a [u8]> {
        r.take(6 * 4 + 8).ok()?;
        let n = r.u32().ok()? as usize;
        r.take(n * 31).ok()?;
        r.bytes().ok()
    }

    /// The dual of [`Transport::save`]. Returns `None` for state that does not fit this device.
    pub fn restore(&mut self, r: &mut crate::kappa::Reader<'_>) -> Option<()> {
        self.status = r.u32().ok()?;
        self.dev_feat_sel = r.u32().ok()?;
        self.drv_feat_sel = r.u32().ok()?;
        self.queue_sel = r.u32().ok()?;
        self.isr = r.u32().ok()?;
        self.config_gen = r.u32().ok()?;
        self.drv_features = r.u64().ok()?;
        let n = r.u32().ok()? as usize;
        if n != self.queues.len() {
            return None;
        }
        for q in &mut self.queues {
            *q = Queue::load(r)?;
        }
        let d = r.bytes().ok()?;
        self.dev.restore(d);
        Some(())
    }
}

#[cfg(test)]
pub(crate) mod testmem {
    use super::{GuestMem, OutOfRange};
    use std::sync::Mutex;

    /// Plain memory for device tests.
    pub struct VecMem(pub Mutex<Vec<u8>>);

    impl GuestMem for VecMem {
        fn read(&self, gpa: u64, buf: &mut [u8]) -> Result<(), OutOfRange> {
            let m = self.0.lock().map_err(|_| OutOfRange)?;
            let s = m
                .get(gpa as usize..gpa as usize + buf.len())
                .ok_or(OutOfRange)?;
            buf.copy_from_slice(s);
            Ok(())
        }
        fn write(&self, gpa: u64, data: &[u8]) -> Result<(), OutOfRange> {
            let mut m = self.0.lock().map_err(|_| OutOfRange)?;
            m.get_mut(gpa as usize..gpa as usize + data.len())
                .ok_or(OutOfRange)?
                .copy_from_slice(data);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testmem::VecMem;
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn pop_follows_a_chain_and_put_publishes() {
        let m = VecMem(Mutex::new(vec![0; 0x10000]));
        let mut q = Queue {
            size: 8,
            ready: true,
            desc: 0x1000,
            avail: 0x2000,
            used: 0x3000,
            ..Queue::default()
        };
        // desc 0 → 1: a readable 16-byte header, then a writable 512-byte buffer.
        let mut d0 = Vec::new();
        d0.extend_from_slice(&0x4000u64.to_le_bytes());
        d0.extend_from_slice(&16u32.to_le_bytes());
        d0.extend_from_slice(&DESC_NEXT.to_le_bytes());
        d0.extend_from_slice(&1u16.to_le_bytes());
        m.write(0x1000, &d0).unwrap();
        let mut d1 = Vec::new();
        d1.extend_from_slice(&0x5000u64.to_le_bytes());
        d1.extend_from_slice(&512u32.to_le_bytes());
        d1.extend_from_slice(&DESC_WRITE.to_le_bytes());
        d1.extend_from_slice(&0u16.to_le_bytes());
        m.write(0x1010, &d1).unwrap();
        m.write(0x2004, &0u16.to_le_bytes()).unwrap();
        m.write(0x2002, &1u16.to_le_bytes()).unwrap();
        let c = q.pop(&m).unwrap().unwrap();
        assert_eq!(c.descs.len(), 2);
        assert_eq!(c.writable_len(), 512);
        assert!(q.pop(&m).unwrap().is_none());
        assert_eq!(c.write_at(&m, 10, b"hello").unwrap(), 5);
        q.put(&m, c.head, 15).unwrap();
        let mut idx = [0u8; 2];
        m.read(0x3002, &mut idx).unwrap();
        assert_eq!(u16::from_le_bytes(idx), 1);
    }

    #[test]
    fn a_looping_chain_is_refused() {
        let m = VecMem(Mutex::new(vec![0; 0x10000]));
        let mut q = Queue {
            size: 4,
            ready: true,
            desc: 0x1000,
            avail: 0x2000,
            used: 0x3000,
            ..Queue::default()
        };
        let mut d0 = Vec::new();
        d0.extend_from_slice(&0x4000u64.to_le_bytes());
        d0.extend_from_slice(&16u32.to_le_bytes());
        d0.extend_from_slice(&DESC_NEXT.to_le_bytes());
        d0.extend_from_slice(&0u16.to_le_bytes());
        m.write(0x1000, &d0).unwrap();
        m.write(0x2002, &1u16.to_le_bytes()).unwrap();
        assert!(q.pop(&m).is_err());
        assert!(q.pop(&m).unwrap().is_none(), "the bad head was consumed");
    }

    /// A device with one shared memory region, number 1, and nothing else.
    struct Lender;
    impl Device for Lender {
        fn id(&self) -> u32 {
            16
        }
        fn features(&self) -> u64 {
            F_VERSION_1
        }
        fn queues(&self) -> usize {
            0
        }
        fn config(&self) -> Vec<u8> {
            Vec::new()
        }
        fn notify(&mut self, _: usize, _: &mut [Queue], _: &dyn GuestMem) -> bool {
            false
        }
        fn shm(&self, id: u8) -> Option<(u64, u64)> {
            (id == 1).then_some((0x10_0000_0000, 0x2_0000_0000))
        }
    }

    #[test]
    fn a_shared_memory_region_is_read_by_its_number_and_any_other_is_absent() {
        let mut t = Transport::new(Box::new(Lender));
        let reg = |t: &mut Transport, off: u64| {
            let mut b = [0u8; 4];
            t.read(off, &mut b);
            u32::from_le_bytes(b)
        };
        // Region 0, selected at reset, is not one the device has.
        for off in [0x0b0, 0x0b4, 0x0b8, 0x0bc] {
            assert_eq!(reg(&mut t, off), u32::MAX);
        }
        t.write(0x0ac, &1u32.to_le_bytes());
        assert_eq!(
            [0x0b0, 0x0b4, 0x0b8, 0x0bc].map(|off| reg(&mut t, off)),
            [0, 2, 0, 0x10]
        );
        // A number past a byte is no region, not region 1 again.
        t.write(0x0ac, &0x101u32.to_le_bytes());
        assert_eq!(reg(&mut t, 0x0b0), u32::MAX);
    }
}
