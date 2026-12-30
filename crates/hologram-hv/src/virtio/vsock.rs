//! virtio-vsock (device 19): stream sockets between the host and the guest agent.
//!
//! The host is CID 2 and the guest CID 3. Only the host opens connections ([`VsockHost::connect`]),
//! so the guest reaches nothing on the host: a connection request from the guest is answered
//! with a reset. Flow control is the protocol's credit scheme: each side advertises its buffer
//! and how much of it it has consumed, and nobody sends past the other's free space.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{Device, GuestMem, Queue, F_VERSION_1};

/// The guest's context ID.
pub const GUEST_CID: u64 = 3;
const HOST_CID: u64 = 2;
const HDR: usize = 44;
const TYPE_STREAM: u16 = 1;
const OP_REQUEST: u16 = 1;
const OP_RESPONSE: u16 = 2;
const OP_RST: u16 = 3;
const OP_SHUTDOWN: u16 = 4;
const OP_RW: u16 = 5;
const OP_CREDIT_UPDATE: u16 = 6;
const OP_CREDIT_REQUEST: u16 = 7;
/// What the host side advertises it can buffer.
const BUF_ALLOC: u32 = 1 << 20;
const MAX_PAYLOAD: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, Default)]
struct Hdr {
    src_port: u32,
    dst_port: u32,
    len: u32,
    op: u16,
    flags: u32,
    buf_alloc: u32,
    fwd_cnt: u32,
}

impl Hdr {
    fn encode(&self, fwd_cnt: u32) -> [u8; HDR] {
        let mut b = [0u8; HDR];
        b[0..8].copy_from_slice(&HOST_CID.to_le_bytes());
        b[8..16].copy_from_slice(&GUEST_CID.to_le_bytes());
        b[16..20].copy_from_slice(&self.src_port.to_le_bytes());
        b[20..24].copy_from_slice(&self.dst_port.to_le_bytes());
        b[24..28].copy_from_slice(&self.len.to_le_bytes());
        b[28..30].copy_from_slice(&TYPE_STREAM.to_le_bytes());
        b[30..32].copy_from_slice(&self.op.to_le_bytes());
        b[32..36].copy_from_slice(&self.flags.to_le_bytes());
        b[36..40].copy_from_slice(&BUF_ALLOC.to_le_bytes());
        b[40..44].copy_from_slice(&fwd_cnt.to_le_bytes());
        b
    }
    fn decode(b: &[u8]) -> Option<(Self, u64)> {
        let u32_at = |i: usize| {
            b.get(i..i + 4)
                .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let src_cid = u64::from_le_bytes(b.get(0..8)?.try_into().ok()?);
        Some((
            Self {
                src_port: u32_at(16)?,
                dst_port: u32_at(20)?,
                len: u32_at(24)?,
                op: u16::from_le_bytes([*b.get(30)?, *b.get(31)?]),
                flags: u32_at(32)?,
                buf_alloc: u32_at(36)?,
                fwd_cnt: u32_at(40)?,
            },
            src_cid,
        ))
    }
}

#[derive(PartialEq, Eq)]
enum State {
    Connecting,
    Open,
    Closing,
}

struct Conn {
    state: State,
    to_guest: VecDeque<u8>,
    from_guest: Sender<Vec<u8>>,
    /// Bytes sent to the guest.
    tx_cnt: u32,
    peer_buf: u32,
    peer_fwd: u32,
    /// Bytes taken from the guest.
    fwd_cnt: u32,
    fwd_told: u32,
}

#[derive(Default)]
struct Shared {
    conns: HashMap<(u32, u32), Conn>,
    ctrl: VecDeque<Hdr>,
    next_port: u32,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// The host's side of the device: open streams to guest ports.
#[derive(Clone, Default)]
pub struct VsockHost(Arc<Mutex<Shared>>);

/// One stream to the guest.
pub struct Stream {
    host: VsockHost,
    key: (u32, u32),
    rx: Receiver<Vec<u8>>,
    buf: VecDeque<u8>,
}

impl VsockHost {
    /// A host side with nothing open.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Call `wake` whenever the host has something for the device (so its thread need not spin).
    pub fn set_wake(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        if let Ok(mut s) = self.0.lock() {
            s.wake = Some(wake);
        }
    }

    fn kick(&self) {
        let w = self.0.lock().ok().and_then(|s| s.wake.clone());
        if let Some(w) = w {
            w();
        }
    }

    /// Open a stream to guest `port`. Returns once the request is queued; the first `recv`
    /// waits for the guest to accept (or reset).
    #[must_use]
    pub fn connect(&self, port: u32) -> Option<Stream> {
        let (tx, rx) = mpsc::channel();
        let key = {
            let mut s = self.0.lock().ok()?;
            s.next_port = s.next_port.max(1024) + 1;
            let key = (s.next_port, port);
            s.conns.insert(
                key,
                Conn {
                    state: State::Connecting,
                    to_guest: VecDeque::new(),
                    from_guest: tx,
                    tx_cnt: 0,
                    peer_buf: 0,
                    peer_fwd: 0,
                    fwd_cnt: 0,
                    fwd_told: 0,
                },
            );
            s.ctrl.push_back(Hdr {
                src_port: key.0,
                dst_port: key.1,
                op: OP_REQUEST,
                ..Hdr::default()
            });
            key
        };
        self.kick();
        Some(Stream {
            host: self.clone(),
            key,
            rx,
            buf: VecDeque::new(),
        })
    }

    /// Drop every connection (a sleep: the streams are the host's, not the machine's).
    pub fn drop_all(&self) {
        if let Ok(mut s) = self.0.lock() {
            s.conns.clear();
            s.ctrl.clear();
        }
    }
}

impl Stream {
    /// Queue bytes for the guest.
    pub fn send(&self, data: &[u8]) -> bool {
        let ok = self.host.0.lock().is_ok_and(|mut s| {
            s.conns.get_mut(&self.key).is_some_and(|c| {
                c.to_guest.extend(data);
                c.state != State::Closing
            })
        });
        self.host.kick();
        ok
    }

    /// Fill `out` from the guest, waiting at most `timeout`. `None` when the stream is closed
    /// (or was never accepted) and nothing is left; `Some(0)` on a timeout.
    pub fn recv(&mut self, out: &mut [u8], timeout: Duration) -> Option<usize> {
        if self.buf.is_empty() {
            match self.rx.recv_timeout(timeout) {
                Ok(b) => self.buf.extend(b),
                Err(RecvTimeoutError::Timeout) => return Some(0),
                Err(RecvTimeoutError::Disconnected) => return None,
            }
        }
        let n = out.len().min(self.buf.len());
        for (o, b) in out.iter_mut().zip(self.buf.drain(..n)) {
            *o = b;
        }
        Some(n)
    }

    /// Read exactly `out.len()` bytes, waiting at most `timeout` between pieces.
    pub fn recv_exact(&mut self, out: &mut [u8], timeout: Duration) -> bool {
        let mut got = 0;
        while got < out.len() {
            match self.recv(&mut out[got..], timeout) {
                Some(0) | None => return false,
                Some(n) => got += n,
            }
        }
        true
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(mut s) = self.host.0.lock() {
            if s.conns.remove(&self.key).is_some() {
                s.ctrl.push_back(Hdr {
                    src_port: self.key.0,
                    dst_port: self.key.1,
                    op: OP_SHUTDOWN,
                    flags: 3,
                    ..Hdr::default()
                });
            }
        }
        self.host.kick();
    }
}

/// The device.
pub struct Vsock {
    host: VsockHost,
}

impl Vsock {
    /// The device over `host`.
    #[must_use]
    pub fn new(host: VsockHost) -> Self {
        Self { host }
    }

    fn rx(&self, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let Ok(mut s) = self.host.0.lock() else {
            return false;
        };
        let mut used = false;
        loop {
            // Control packets first, then data in credit.
            let (hdr, payload) = if let Some(h) = s.ctrl.pop_front() {
                let fwd = s
                    .conns
                    .get(&(h.src_port, h.dst_port))
                    .map_or(0, |c| c.fwd_cnt);
                if let Some(c) = s.conns.get_mut(&(h.src_port, h.dst_port)) {
                    c.fwd_told = c.fwd_cnt;
                }
                (h.encode(fwd), Vec::new())
            } else {
                let mut found = None;
                for (k, c) in s.conns.iter_mut() {
                    if c.state != State::Open || c.to_guest.is_empty() {
                        continue;
                    }
                    let free = c.peer_buf.wrapping_sub(c.tx_cnt.wrapping_sub(c.peer_fwd)) as usize;
                    let n = c.to_guest.len().min(free).min(MAX_PAYLOAD);
                    if n == 0 {
                        continue;
                    }
                    found = Some((*k, n));
                    break;
                }
                let Some((k, n)) = found else { break };
                let c = s.conns.get_mut(&k).expect("found above");
                let payload: Vec<u8> = c.to_guest.iter().take(n).copied().collect();
                let h = Hdr {
                    src_port: k.0,
                    dst_port: k.1,
                    op: OP_RW,
                    len: n as u32,
                    ..Hdr::default()
                };
                c.fwd_told = c.fwd_cnt;
                (h.encode(c.fwd_cnt), payload)
            };
            let c = match queues[0].pop(mem) {
                Ok(Some(c)) if c.writable_len() >= HDR => c,
                Ok(Some(c)) => {
                    let _ = queues[0].put(mem, c.head, 0);
                    continue;
                }
                _ => {
                    // No buffer: put the packet back for the next pass.
                    let (h, _) = Hdr::decode(&hdr).expect("encoded above");
                    if h.op == OP_RW {
                        // Data stays queued in the connection; nothing to undo.
                    } else {
                        s.ctrl.push_front(h);
                    }
                    break;
                }
            };
            let room = c.writable_len() - HDR;
            let payload = &payload[..payload.len().min(room)];
            let mut hdr = hdr;
            hdr[24..28].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            let n =
                c.write_at(mem, 0, &hdr).unwrap_or(0) + c.write_at(mem, HDR, payload).unwrap_or(0);
            let _ = queues[0].put(mem, c.head, n as u32);
            if !payload.is_empty() {
                let (h, _) = Hdr::decode(&hdr).expect("encoded above");
                if let Some(conn) = s.conns.get_mut(&(h.src_port, h.dst_port)) {
                    conn.to_guest.drain(..payload.len());
                    conn.tx_cnt = conn.tx_cnt.wrapping_add(payload.len() as u32);
                }
            }
            used = true;
        }
        used
    }

    fn tx(&self, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let mut used = false;
        while let Ok(Some(c)) = queues[1].pop(mem) {
            used = true;
            let pkt = c.read_all(mem, HDR + MAX_PAYLOAD).unwrap_or_default();
            let _ = queues[1].put(mem, c.head, 0);
            let Some((h, src_cid)) = Hdr::decode(&pkt) else {
                continue;
            };
            if src_cid != GUEST_CID {
                continue;
            }
            let Ok(mut s) = self.host.0.lock() else {
                continue;
            };
            // The guest's (src, dst) is the host's (dst, src).
            let key = (h.dst_port, h.src_port);
            let reset = Hdr {
                src_port: key.0,
                dst_port: key.1,
                op: OP_RST,
                ..Hdr::default()
            };
            let Some(conn) = s.conns.get_mut(&key) else {
                if h.op != OP_RST {
                    s.ctrl.push_back(reset);
                }
                continue;
            };
            conn.peer_buf = h.buf_alloc;
            conn.peer_fwd = h.fwd_cnt;
            match h.op {
                OP_RESPONSE => conn.state = State::Open,
                OP_RW => {
                    let data = pkt.get(HDR..HDR + h.len as usize).unwrap_or(&[]).to_vec();
                    conn.fwd_cnt = conn.fwd_cnt.wrapping_add(data.len() as u32);
                    let _ = conn.from_guest.send(data);
                    if conn.fwd_cnt.wrapping_sub(conn.fwd_told) > BUF_ALLOC / 2 {
                        s.ctrl.push_back(Hdr {
                            src_port: key.0,
                            dst_port: key.1,
                            op: OP_CREDIT_UPDATE,
                            ..Hdr::default()
                        });
                    }
                }
                OP_CREDIT_REQUEST => {
                    s.ctrl.push_back(Hdr {
                        src_port: key.0,
                        dst_port: key.1,
                        op: OP_CREDIT_UPDATE,
                        ..Hdr::default()
                    });
                }
                OP_CREDIT_UPDATE => {}
                OP_SHUTDOWN | OP_RST => {
                    s.conns.remove(&key);
                    if h.op == OP_SHUTDOWN {
                        s.ctrl.push_back(reset);
                    }
                }
                // A guest-initiated connection: the host listens on nothing.
                _ => s.ctrl.push_back(reset),
            }
        }
        used
    }
}

impl Device for Vsock {
    fn id(&self) -> u32 {
        19
    }
    fn features(&self) -> u64 {
        F_VERSION_1
    }
    fn queues(&self) -> usize {
        3
    }
    fn config(&self) -> Vec<u8> {
        GUEST_CID.to_le_bytes().to_vec()
    }
    fn notify(&mut self, q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let t = if q == 1 { self.tx(queues, mem) } else { false };
        self.rx(queues, mem) || t
    }
    fn poll(&mut self, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        self.rx(queues, mem)
    }
    fn reset(&mut self) {
        self.host.drop_all();
    }
}

#[cfg(test)]
mod tests {
    use super::super::testmem::VecMem;
    use super::*;

    /// One split ring as a guest driver keeps it: where it lies, the next free avail entry and
    /// the used entries already read.
    struct Ring {
        size: u16,
        base: u64,
        next: u16,
        seen: u16,
    }

    impl Ring {
        fn desc(&self) -> u64 {
            self.base
        }
        fn avail(&self) -> u64 {
            self.base + u64::from(self.size) * 16
        }
        fn used(&self) -> u64 {
            self.base + 0x1000
        }
        fn queue(&self) -> Queue {
            Queue {
                size: self.size,
                ready: true,
                desc: self.desc(),
                avail: self.avail(),
                used: self.used(),
                ..Queue::default()
            }
        }
        /// Offer descriptor `slot` (one buffer at `addr`, `len` bytes) to the device.
        fn offer(&mut self, m: &VecMem, slot: u16, addr: u64, len: u32, write: bool) {
            let mut d = Vec::new();
            d.extend_from_slice(&addr.to_le_bytes());
            d.extend_from_slice(&len.to_le_bytes());
            d.extend_from_slice(&(if write { 2u16 } else { 0 }).to_le_bytes());
            d.extend_from_slice(&0u16.to_le_bytes());
            m.write(self.desc() + u64::from(slot) * 16, &d).unwrap();
            let at = self.avail() + 4 + u64::from(self.next % self.size) * 2;
            m.write(at, &slot.to_le_bytes()).unwrap();
            self.next = self.next.wrapping_add(1);
            m.write(self.avail() + 2, &self.next.to_le_bytes()).unwrap();
        }
        /// The chains the device has finished since the last call: (slot, bytes written).
        fn done(&mut self, m: &VecMem) -> Vec<(u16, u32)> {
            let mut b = [0u8; 2];
            m.read(self.used() + 2, &mut b).unwrap();
            let idx = u16::from_le_bytes(b);
            let mut out = Vec::new();
            while self.seen != idx {
                let mut e = [0u8; 8];
                let at = self.used() + 4 + u64::from(self.seen % self.size) * 8;
                m.read(at, &mut e).unwrap();
                let id = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                let len = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
                out.push((id as u16, len));
                self.seen = self.seen.wrapping_add(1);
            }
            out
        }
    }

    fn guest_header(h: &Hdr) -> Vec<u8> {
        let mut b = h.encode(h.fwd_cnt).to_vec();
        b[0..8].copy_from_slice(&GUEST_CID.to_le_bytes());
        b[8..16].copy_from_slice(&HOST_CID.to_le_bytes());
        b[36..40].copy_from_slice(&h.buf_alloc.to_le_bytes());
        b
    }

    /// A guest that answers with more than the host's buffer, sending as Linux does: packets
    /// of at most 64 KiB, never past the credit the host's headers give, and no credit request
    /// of its own. Everything must arrive, in order: the host has to say it has taken what it
    /// was sent. An agent's answer past 1 MiB (a command's output) waited on this for ever.
    #[test]
    fn an_answer_larger_than_the_hosts_buffer_arrives_whole() {
        const TOTAL: usize = 3 << 20;
        const GUEST_PORT: u32 = 1024;
        const GUEST_BUF: u32 = 256 << 10;
        let m = VecMem(Mutex::new(vec![0; 8 << 20]));
        let (rx_bufs, tx_bufs) = (0x10_0000u64, 0x20_0000u64);
        let rx_size = (HDR + 4096) as u32;
        let tx_size = (HDR + MAX_PAYLOAD) as u64;
        let mut rx = Ring {
            size: 8,
            base: 0x1000,
            next: 0,
            seen: 0,
        };
        let mut tx = Ring {
            size: 8,
            base: 0x4000,
            next: 0,
            seen: 0,
        };
        let mut queues = [rx.queue(), tx.queue(), Queue::default()];
        for slot in 0..8u16 {
            rx.offer(&m, slot, rx_bufs + u64::from(slot) * 0x2000, rx_size, true);
        }
        let host = VsockHost::new();
        let mut dev = Vsock::new(host.clone());
        let mut stream = host.connect(GUEST_PORT).unwrap();

        let want: Vec<u8> = (0..TOTAL).map(|i| (i * 7 + i / 4096) as u8).collect();
        let (mut host_port, mut peer_buf, mut peer_fwd) = (0u32, 0u32, 0u32);
        let (mut sent, mut free_tx): (usize, Vec<u16>) = (0, (0..8).collect());
        let mut got = Vec::with_capacity(TOTAL);
        let mut buf = vec![0u8; 1 << 20];
        let mut rounds = 0;
        while got.len() < TOTAL && rounds < 20_000 {
            rounds += 1;
            dev.notify(0, &mut queues, &m);
            // What the host sent: the connection request, and its headers' credit.
            for (slot, len) in rx.done(&m) {
                let at = rx_bufs + u64::from(slot) * 0x2000;
                let mut p = vec![0u8; len as usize];
                m.read(at, &mut p).unwrap();
                let (h, _) = Hdr::decode(&p).unwrap();
                peer_buf = h.buf_alloc;
                peer_fwd = h.fwd_cnt;
                if h.op == OP_REQUEST {
                    host_port = h.src_port;
                    let r = Hdr {
                        src_port: GUEST_PORT,
                        dst_port: host_port,
                        op: OP_RESPONSE,
                        buf_alloc: GUEST_BUF,
                        ..Hdr::default()
                    };
                    let s = free_tx.pop().unwrap();
                    m.write(tx_bufs + u64::from(s) * tx_size, &guest_header(&r))
                        .unwrap();
                    tx.offer(&m, s, tx_bufs + u64::from(s) * tx_size, HDR as u32, false);
                }
                rx.offer(&m, slot, at, rx_size, true);
            }
            // As much of the answer as the host's credit allows.
            while host_port != 0 && sent < TOTAL {
                let credit = peer_buf.wrapping_sub((sent as u32).wrapping_sub(peer_fwd)) as usize;
                let n = (TOTAL - sent).min(MAX_PAYLOAD).min(credit);
                let Some(s) = (n > 0).then(|| free_tx.pop()).flatten() else {
                    break;
                };
                let h = Hdr {
                    src_port: GUEST_PORT,
                    dst_port: host_port,
                    op: OP_RW,
                    len: n as u32,
                    buf_alloc: GUEST_BUF,
                    ..Hdr::default()
                };
                let at = tx_bufs + u64::from(s) * tx_size;
                m.write(at, &guest_header(&h)).unwrap();
                m.write(at + HDR as u64, &want[sent..sent + n]).unwrap();
                tx.offer(&m, s, at, (HDR + n) as u32, false);
                sent += n;
            }
            dev.notify(1, &mut queues, &m);
            free_tx.extend(tx.done(&m).into_iter().map(|(s, _)| s));
            // The host takes what came.
            while let Some(k) = stream.recv(&mut buf, Duration::from_millis(1)) {
                if k == 0 {
                    break;
                }
                got.extend_from_slice(&buf[..k]);
            }
        }
        assert_eq!(got.len(), TOTAL, "{} of {TOTAL} bytes arrived", got.len());
        assert!(got == want, "the bytes arrived in order");
    }
}
