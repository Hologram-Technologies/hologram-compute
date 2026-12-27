//! virtio-net (device 1): the guest's network, which ends in the monitor.
//!
//! The guest's frames go to the tab emulator's userspace NAT (ARP, DHCP, DNS, TCP), so the
//! guest's view of its network is the tab's, byte for byte: `10.0.2.15`, gateway `10.0.2.2`.
//! Nothing is bridged to a host interface. A TCP stream leaves only through [`PolicyEgress`], the
//! host-side proxy, and only when the model says so: the name the guest looked up must be listed
//! (`hvListed`), and every address it resolves to must pass `hvEgress4`/`hvEgress6` (no private,
//! loopback, link-local or reserved ranges, web ports only). A connection to a bare address the
//! guest never looked up has no name, so it is never listed.
//!
//! Nothing reaches the guest from outside unless the host forwards a port ([`Forwards`]): a
//! listener on `127.0.0.1` whose connections the same NAT opens toward the guest's port. There
//! are none until one is asked for, and each is first put to the model (`hvForward`).

use std::collections::{BTreeMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::time::Duration;

use hologram_emulator::emulator::net::{Egress, EgressStatus, Nat, StdIngress, GUEST_MAC};

use super::{Device, GuestMem, Queue, F_VERSION_1};
use crate::policy;

const F_MAC: u64 = 1 << 5;
const HDR: usize = 12;
const MAX_FRAME: usize = 65_536;

enum Conn {
    Resolving(Receiver<Option<TcpStream>>),
    Open { s: TcpStream, out: Vec<u8> },
    Closed,
}

type Lookup = (String, u16, Sender<Option<TcpStream>>);

/// The host-side proxy that applies the model's egress rule.
pub struct PolicyEgress {
    allow: Vec<String>,
    conns: BTreeMap<u32, Conn>,
    next: u32,
    lookups: Sender<Lookup>,
    /// Connections refused, by name or address, with the model's reason.
    pub refused: Vec<(String, policy::Refusal)>,
}

impl PolicyEgress {
    /// A proxy that lets the guest reach the names in `allow` (and their subdomains).
    ///
    /// Name lookups need the host's resolver configuration, so they run on a thread started
    /// here, before the monitor's other threads are confined by seccomp; that thread only
    /// resolves a name the model listed, judges every address, and connects.
    #[must_use]
    pub fn new(allow: Vec<String>) -> Self {
        let (lookups, rx) = mpsc::channel::<Lookup>();
        std::thread::Builder::new()
            .name("hv-resolver".into())
            .spawn(move || {
                for (host, port, reply) in rx {
                    std::thread::spawn(move || {
                        let addrs: Vec<SocketAddr> = (host.as_str(), port)
                            .to_socket_addrs()
                            .map(Iterator::collect)
                            .unwrap_or_default();
                        let stream = addrs
                            .into_iter()
                            .filter(|a| policy::egress(a.ip(), a.port(), true).is_ok())
                            .find_map(|a| {
                                TcpStream::connect_timeout(&a, Duration::from_secs(10)).ok()
                            });
                        if let Some(s) = &stream {
                            let _ = s.set_nonblocking(true);
                            let _ = s.set_nodelay(true);
                        }
                        let _ = reply.send(stream);
                    });
                }
            })
            .ok();
        Self {
            allow,
            conns: BTreeMap::new(),
            next: 1,
            lookups,
            refused: Vec::new(),
        }
    }

    fn id(&mut self, c: Conn) -> u32 {
        let id = self.next;
        self.next = self.next.wrapping_add(1).max(1);
        self.conns.insert(id, c);
        id
    }
}

impl Egress for PolicyEgress {
    fn connect(&mut self, ip: [u8; 4], port: u16) -> u32 {
        // No name: the model is still asked, with nothing listed; it refuses.
        let addr = std::net::IpAddr::from(ip);
        if let Err(r) = policy::egress(addr, port, false) {
            self.refused.push((addr.to_string(), r));
        }
        self.id(Conn::Closed)
    }

    fn connect_host(&mut self, _ip: [u8; 4], host: &str, port: u16) -> u32 {
        if !policy::listed(host, &self.allow) {
            self.refused
                .push((host.to_string(), policy::Refusal::NotListed));
            return self.id(Conn::Closed);
        }
        // Resolved and connected off the device thread; every address is judged before use.
        let (tx, rx) = mpsc::channel();
        if self.lookups.send((host.to_string(), port, tx)).is_err() {
            return self.id(Conn::Closed);
        }
        self.id(Conn::Resolving(rx))
    }

    fn status(&mut self, id: u32) -> EgressStatus {
        let Some(c) = self.conns.get_mut(&id) else {
            return EgressStatus::Closed;
        };
        if let Conn::Resolving(rx) = c {
            match rx.try_recv() {
                Ok(Some(s)) => *c = Conn::Open { s, out: Vec::new() },
                Ok(None) | Err(TryRecvError::Disconnected) => *c = Conn::Closed,
                Err(TryRecvError::Empty) => return EgressStatus::Connecting,
            }
        }
        match c {
            Conn::Open { .. } => EgressStatus::Open,
            Conn::Resolving(_) => EgressStatus::Connecting,
            Conn::Closed => EgressStatus::Closed,
        }
    }

    fn recv(&mut self, id: u32) -> Vec<u8> {
        let Some(Conn::Open { s, .. }) = self.conns.get_mut(&id) else {
            return Vec::new();
        };
        let mut buf = vec![0u8; 16384];
        match s.read(&mut buf) {
            Ok(0) => {
                self.conns.insert(id, Conn::Closed);
                Vec::new()
            }
            Ok(n) => {
                buf.truncate(n);
                buf
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => Vec::new(),
            Err(_) => {
                self.conns.insert(id, Conn::Closed);
                Vec::new()
            }
        }
    }

    fn send(&mut self, id: u32, data: &[u8]) {
        let Some(Conn::Open { s, out }) = self.conns.get_mut(&id) else {
            return;
        };
        out.extend_from_slice(data);
        while !out.is_empty() {
            match s.write(out) {
                Ok(0) => break,
                Ok(n) => {
                    out.drain(..n);
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(_) => {
                    self.conns.insert(id, Conn::Closed);
                    return;
                }
            }
        }
    }

    fn close(&mut self, id: u32) {
        self.conns.remove(&id);
    }
}

/// The ports forwarded to the guest: listeners on this computer's loopback address.
///
/// A forward is opened and closed by the machine's owner, on the owner's thread; the device
/// thread only accepts on the listeners it finds here.
#[derive(Clone)]
pub struct Forwards(std::sync::Arc<std::sync::Mutex<StdIngress>>);

impl Default for Forwards {
    fn default() -> Self {
        Self(std::sync::Arc::new(
            std::sync::Mutex::new(StdIngress::new()),
        ))
    }
}

impl Forwards {
    /// Forward `127.0.0.1:host_port` (0: any free port) to the guest's `guest_port`. Returns
    /// the host port.
    ///
    /// # Errors
    ///
    /// When the port cannot be listened on.
    pub fn open(&self, host_port: u16, guest_port: u16) -> std::io::Result<u16> {
        let mut i = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("forwards"))?;
        i.forward(host_port, guest_port)
    }

    /// Stop forwarding `host_port`. Returns whether it was forwarded.
    pub fn close(&self, host_port: u16) -> bool {
        self.0.lock().is_ok_and(|mut i| i.unforward(host_port))
    }

    /// The forwards: `(host port, guest port)`.
    #[must_use]
    pub fn list(&self) -> Vec<(u16, u16)> {
        self.0.lock().map(|i| i.forwards()).unwrap_or_default()
    }
}

/// The network device.
pub struct Net {
    nat: Nat,
    egress: PolicyEgress,
    forwards: Forwards,
    pending: VecDeque<Vec<u8>>,
}

impl Net {
    /// A device whose traffic leaves through `egress` and arrives through `forwards`.
    #[must_use]
    pub fn new(egress: PolicyEgress, forwards: Forwards) -> Self {
        Self {
            nat: Nat::new(),
            egress,
            forwards,
            pending: VecDeque::new(),
        }
    }

    fn deliver(&mut self, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        while let Some(f) = self.nat.take_rx() {
            self.pending.push_back(f);
        }
        let mut used = false;
        while let Some(frame) = self.pending.front() {
            let c = match queues[0].pop(mem) {
                Ok(Some(c)) => c,
                _ => break,
            };
            let mut hdr = [0u8; HDR];
            hdr[10] = 1; // num_buffers
            let n =
                c.write_at(mem, 0, &hdr).unwrap_or(0) + c.write_at(mem, HDR, frame).unwrap_or(0);
            let _ = queues[0].put(mem, c.head, n as u32);
            self.pending.pop_front();
            used = true;
        }
        used
    }
}

impl Device for Net {
    fn id(&self) -> u32 {
        1
    }
    fn features(&self) -> u64 {
        F_VERSION_1 | F_MAC
    }
    fn queues(&self) -> usize {
        2
    }
    fn config(&self) -> Vec<u8> {
        let mut c = GUEST_MAC.to_vec();
        c.extend_from_slice(&[0, 0]);
        c
    }
    fn notify(&mut self, q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let mut used = false;
        if q == 1 {
            while let Ok(Some(c)) = queues[1].pop(mem) {
                if let Ok(b) = c.read_all(mem, HDR + MAX_FRAME) {
                    if b.len() > HDR {
                        self.nat.on_guest_frame(&b[HDR..], &mut self.egress);
                    }
                }
                let _ = queues[1].put(mem, c.head, 0);
                used = true;
            }
        }
        self.deliver(queues, mem) || used
    }
    fn poll(&mut self, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        self.nat.poll(&mut self.egress);
        if let Ok(mut i) = self.forwards.0.lock() {
            self.nat.poll_ingress(&mut *i);
        }
        self.deliver(queues, mem)
    }
    fn reset(&mut self) {
        self.pending.clear();
    }
    /// The names behind the addresses the guest was given: it may still use them after a wake.
    fn save(&self) -> Vec<u8> {
        self.nat.save_names()
    }
    fn restore(&mut self, state: &[u8]) {
        self.nat.restore_names(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A network with nothing listed: every connection is refused, and `refused` says to what the
    /// guest asked to connect. Nothing leaves this computer.
    fn net() -> Net {
        Net::new(PolicyEgress::new(Vec::new()), Forwards::default())
    }

    fn ipv4(proto: u8, dst: [u8; 4], l4: &[u8]) -> Vec<u8> {
        let mut f = vec![0u8; 14];
        f[6..12].copy_from_slice(&GUEST_MAC);
        f[12] = 0x08; // IPv4
        let mut h = [0u8; 20];
        h[0] = 0x45;
        h[2..4].copy_from_slice(&(20 + l4.len() as u16).to_be_bytes());
        h[8] = 64;
        h[9] = proto;
        h[12..16].copy_from_slice(&[10, 0, 2, 15]);
        h[16..20].copy_from_slice(&dst);
        f.extend_from_slice(&h);
        f.extend_from_slice(l4);
        f
    }

    /// The guest looks `name` up; the address it is given.
    fn look_up(net: &mut Net, name: &str) -> [u8; 4] {
        ask(net, name).expect("an address")
    }

    /// The guest looks `name` up; the address it is given, or `None` when the name is refused.
    fn ask(net: &mut Net, name: &str) -> Option<[u8; 4]> {
        let mut q = vec![0, 7, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        for label in name.split('.') {
            q.push(label.len() as u8);
            q.extend_from_slice(label.as_bytes());
        }
        q.extend_from_slice(&[0, 0, 1, 0, 1]); // the root, A, IN
        let mut u = Vec::new();
        u.extend_from_slice(&40_001u16.to_be_bytes());
        u.extend_from_slice(&53u16.to_be_bytes());
        u.extend_from_slice(&(8 + q.len() as u16).to_be_bytes());
        u.extend_from_slice(&[0, 0]);
        u.extend_from_slice(&q);
        net.nat
            .on_guest_frame(&ipv4(17, [10, 0, 2, 3], &u), &mut net.egress);
        let answer = net.nat.take_rx().expect("an answer");
        let dns = &answer[14 + 20 + 8..];
        match (dns[3] & 0x0f, dns[7]) {
            (0, 1) => Some(dns[dns.len() - 4..].try_into().expect("four bytes")),
            (5, 0) => None,
            other => panic!("{name}: answered {other:?}"),
        }
    }

    /// The guest connects to `ip`; what it was refused to connect to.
    fn connect(net: &mut Net, port: u16, ip: [u8; 4]) -> String {
        let mut t = [0u8; 20];
        t[0..2].copy_from_slice(&port.to_be_bytes());
        t[2..4].copy_from_slice(&80u16.to_be_bytes());
        t[12] = 5 << 4;
        t[13] = 0x02; // SYN
        t[14] = 0xff; // window
        let before = net.egress.refused.len();
        net.nat.on_guest_frame(&ipv4(6, ip, &t), &mut net.egress);
        assert_eq!(net.egress.refused.len(), before + 1, "refused once");
        net.egress.refused[before].0.clone()
    }

    #[test]
    fn an_address_given_before_a_sleep_is_the_same_name_after_the_wake() {
        let mut slept = net();
        let first = look_up(&mut slept, "first.example");
        let state = slept.save();

        let mut woken = net();
        woken.restore(&state);
        let second = look_up(&mut woken, "second.example");
        assert_ne!(first, second);
        assert_eq!(connect(&mut woken, 40_000, first), "first.example");
        assert_eq!(connect(&mut woken, 40_001, second), "second.example");
        assert_eq!(look_up(&mut woken, "first.example"), first);
    }

    #[test]
    fn a_sleep_from_before_names_were_kept_gives_an_old_address_to_no_other_name() {
        let old = look_up(&mut net(), "first.example");
        let mut woken = net();
        woken.restore(&[]);
        let new = look_up(&mut woken, "second.example");
        assert_ne!(old, new);
        assert_eq!(connect(&mut woken, 40_000, old), "198.18.0.1");
        assert_eq!(connect(&mut woken, 40_001, new), "second.example");
    }

    #[test]
    fn no_address_is_given_twice_across_two_sleeps() {
        // From a fresh machine that slept with no name yet, and from an old sleep.
        for start in [net().save(), Vec::new()] {
            let mut one = net();
            one.restore(&start);
            let first = look_up(&mut one, "first.example");
            let mut two = net();
            two.restore(&one.save());
            let second = look_up(&mut two, "second.example");
            let mut three = net();
            three.restore(&two.save());
            let third = look_up(&mut three, "third.example");
            assert!(first != second && second != third && first != third);
            assert_eq!(connect(&mut three, 40_000, first), "first.example");
            assert_eq!(connect(&mut three, 40_001, second), "second.example");
            assert_eq!(connect(&mut three, 40_002, third), "third.example");
        }
        // A fresh machine's empty list is not an old sleep's: it starts at the first address.
        let mut fresh = net();
        fresh.restore(&net().save());
        assert_eq!(look_up(&mut fresh, "first.example"), [198, 18, 0, 1]);
    }

    #[test]
    fn a_damaged_list_wakes_and_refuses_every_old_address_and_every_new_name() {
        let mut slept = net();
        let old = look_up(&mut slept, "first.example");
        look_up(&mut slept, "other.example");
        let good = slept.save();
        let with = |at: usize, byte: u8| {
            let mut b = good.clone();
            b[at] = byte;
            b
        };
        let twice = {
            let mut one = net();
            look_up(&mut one, "first.example");
            let one = one.save();
            let mut b = one.clone();
            b.extend_from_slice(&one[8..]);
            b[4] = 2;
            b
        };
        let damaged = [
            good[..3].to_vec(),              // cut in the first number
            good[..8].to_vec(),              // the names gone
            good[..good.len() - 1].to_vec(), // cut in the last name
            with(0, 1),                      // the first number
            with(4, 1),                      // the next free number
            with(6, 0xff),                   // the next free number out of range
            with(8, 200),                    // a length
            with(10, 0xff),                  // not text
            twice,                           // one name twice
        ];
        for (i, state) in damaged.iter().enumerate() {
            let mut woken = net();
            woken.restore(state);
            assert_eq!(ask(&mut woken, "second.example"), None, "list {i}");
            assert_eq!(connect(&mut woken, 40_000, old), "198.18.0.1", "list {i}");
            // Still so after another sleep.
            let mut again = net();
            again.restore(&woken.save());
            assert_eq!(ask(&mut again, "third.example"), None, "list {i}");
            assert_eq!(connect(&mut again, 40_000, old), "198.18.0.1", "list {i}");
        }
    }
}
