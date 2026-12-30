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
//!
//! The guest's time questions are answered here, from this computer's clock. After a wake a guest
//! without our helper sees its card unplugged for a moment (`hvCardOut`), so that it asks at once.

use std::collections::{BTreeMap, VecDeque};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use hologram_emulator::emulator::net::{Egress, EgressStatus, Nat, Socket, StdIngress, GUEST_MAC};

use super::{Device, GuestMem, Queue, F_VERSION_1};
use crate::policy;

const F_MAC: u64 = 1 << 5;
const F_STATUS: u64 = 1 << 16;
const HDR: usize = 12;
const MAX_FRAME: usize = 65_536;

enum Conn {
    Resolving(Receiver<Option<TcpStream>>),
    Open(Socket),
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

    fn socket(&mut self, id: u32) -> Option<&mut Socket> {
        match self.conns.get_mut(&id) {
            Some(Conn::Open(s)) => Some(s),
            _ => None,
        }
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
                Ok(Some(s)) => *c = Conn::Open(Socket::new(s)),
                Ok(None) | Err(TryRecvError::Disconnected) => *c = Conn::Closed,
                Err(TryRecvError::Empty) => return EgressStatus::Connecting,
            }
        }
        match c {
            Conn::Open(s) => s.status(),
            Conn::Resolving(_) => EgressStatus::Connecting,
            Conn::Closed => EgressStatus::Closed,
        }
    }

    fn recv(&mut self, id: u32) -> Vec<u8> {
        self.socket(id).map(Socket::recv).unwrap_or_default()
    }

    fn send(&mut self, id: u32, data: &[u8]) -> usize {
        self.socket(id).map_or(0, |s| s.send(data))
    }

    fn finish(&mut self, id: u32) {
        if let Some(s) = self.socket(id) {
            s.finish();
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

/// Says to the network device that the computer is back from its own sleep. For the guest that is
/// a wake: its clock is behind.
#[derive(Clone, Default)]
pub struct Back(Arc<AtomicBool>);

impl Back {
    /// The computer is back.
    pub fn say(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// The network device.
pub struct Net {
    nat: Nat,
    egress: PolicyEgress,
    forwards: Forwards,
    pending: VecDeque<Vec<u8>>,
    /// What the connections' clock counts from.
    since: Instant,
    /// Whether our helper runs in the guest.
    helper: bool,
    /// Restored from a sleep; the guest has not run since.
    slept: bool,
    /// When this device was first served after a wake, or after the computer was back.
    woken: Option<Instant>,
    back: Back,
    /// Whether the card says that it is plugged in.
    plugged: bool,
}

impl Net {
    /// A device whose traffic leaves through `egress` and arrives through `forwards`.
    #[must_use]
    pub fn new(egress: PolicyEgress, forwards: Forwards, helper: bool) -> Self {
        Self {
            nat: Nat::new(),
            egress,
            forwards,
            pending: VecDeque::new(),
            since: Instant::now(),
            helper,
            slept: false,
            woken: None,
            back: Back::default(),
            plugged: true,
        }
    }

    /// The way to say that the computer itself has slept.
    #[must_use]
    pub fn back(&self) -> Back {
        self.back.clone()
    }

    /// This computer's clocks, for the network.
    fn clocks(&mut self) {
        self.nat.clock(self.since.elapsed().as_millis() as u64);
        if let Ok(now) = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH) {
            self.nat.wall(now);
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
        F_VERSION_1 | F_MAC | F_STATUS
    }
    fn queues(&self) -> usize {
        2
    }
    fn config(&self) -> Vec<u8> {
        let mut c = GUEST_MAC.to_vec();
        c.extend_from_slice(&u16::from(self.plugged).to_le_bytes());
        c
    }
    fn config_changed(&mut self) -> bool {
        let ms = self.woken.map_or(0, |t| t.elapsed().as_millis() as u64);
        let plugged = !policy::card_out(self.helper, self.woken.is_some(), ms);
        std::mem::replace(&mut self.plugged, plugged) != plugged
    }
    fn notify(&mut self, q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let mut used = false;
        self.clocks();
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
        if std::mem::take(&mut self.slept) | self.back.0.swap(false, Ordering::SeqCst) {
            self.woken = Some(Instant::now());
        }
        self.clocks();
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
    /// And the ends of its connections: at the wake it is told that each broke off.
    fn save(&self) -> Vec<u8> {
        self.nat.save()
    }
    fn restore(&mut self, state: &[u8]) {
        self.nat.restore(state);
        self.slept = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A network with nothing listed: every connection is refused, and `refused` says to what the
    /// guest asked to connect. Nothing leaves this computer.
    fn net() -> Net {
        Net::new(PolicyEgress::new(Vec::new()), Forwards::default(), false)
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

    /// Whoever is asked, the time comes from this computer, with the question's own mark.
    #[test]
    fn a_time_question_is_answered_from_this_computers_clock() {
        let mut net = net();
        let question = |port: u16, first: u8, len: usize| {
            let mut u = [40_002u16.to_be_bytes(), port.to_be_bytes()].concat();
            u.extend_from_slice(&(8 + len as u16).to_be_bytes());
            u.extend_from_slice(&[0, 0]);
            u.extend((0..len).map(|i| if i == 0 { first } else { i as u8 }));
            ipv4(17, [198, 18, 0, 9], &u)
        };
        let mut say = |f: &[u8]| {
            net.clocks();
            net.nat.on_guest_frame(f, &mut net.egress);
            net.nat.take_rx()
        };
        let unix = || {
            let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
            now.unwrap().as_millis() as u64
        };
        let before = unix();
        let f = say(&question(123, 0x23, 48)).expect("an answer");
        let after = unix();
        assert_eq!(f[26..34], [198, 18, 0, 9, 10, 0, 2, 15]);
        let a = &f[42..];
        assert_eq!((a.len(), a[0], a[1]), (48, 0x24, 10));
        assert_eq!(a[24..32], (40..48).collect::<Vec<u8>>()[..]);
        let word = |at: usize| u64::from(u32::from_be_bytes(a[at..at + 4].try_into().unwrap()));
        let said = (word(40) + (1 << 32) - 2_208_988_800) % (1 << 32) * 1000
            + (word(44) * 1000).div_ceil(1 << 32);
        assert!((before..=after).contains(&said), "{before} {said} {after}");
        // Another port, a server's answer, an old version, one cut short.
        for q in [
            (124, 0x23, 48),
            (123, 0x24, 48),
            (123, 0x0b, 48),
            (123, 0x23, 47),
        ] {
            assert!(say(&question(q.0, q.1, q.2)).is_none(), "{q:?}");
        }
    }

    /// Only after a wake, for a moment, and never for a guest with our helper.
    #[test]
    fn after_a_wake_the_card_is_unplugged_for_a_moment() {
        for helper in [false, true] {
            let mut net = Net::new(PolicyEgress::new(Vec::new()), Forwards::default(), helper);
            let up = |net: &Net| net.config()[6] == 1;
            assert!(!net.config_changed() && up(&net));
            net.restore(&[]);
            net.woken = net.slept.then(Instant::now);
            assert_eq!((net.config_changed(), up(&net)), (!helper, helper));
            assert!(!net.config_changed(), "told once");
            net.woken = Instant::now().checked_sub(Duration::from_secs(1));
            assert_eq!((net.config_changed(), up(&net)), (!helper, true));
            // The computer itself slept: the same, told once.
            let mem = crate::virtio::testmem::VecMem(std::sync::Mutex::new(vec![0; 4096]));
            net.back().say();
            for woken in [true, false] {
                net.woken = None;
                net.poll(&mut [Queue::default(), Queue::default()], &mem);
                assert_eq!(net.woken.is_some(), woken);
            }
        }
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
            // First it hears that the connection it had open broke off (RST and ACK).
            let told = again.nat.take_rx().expect("the open connection");
            assert_eq!(
                told[14 + 20 + 2..][..2],
                40_000u16.to_be_bytes(),
                "list {i}"
            );
            assert_eq!(told[14 + 20 + 13], 0x14, "list {i}");
            assert_eq!(ask(&mut again, "third.example"), None, "list {i}");
            assert_eq!(connect(&mut again, 40_000, old), "198.18.0.1", "list {i}");
        }
    }
}

/// Connections to a listener on this computer, put where a looked-up one would stand, so that
/// nothing leaves the computer.
#[cfg(test)]
mod streams {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    const SYN: u8 = 2;
    const FIN: u8 = 1;
    const RST: u8 = 4;
    const ACK: u8 = 16;
    const FAR: [u8; 4] = [198, 18, 9, 9];
    const ROOM: usize = 262_144;

    /// One connection as Linux sees it, and its far side.
    struct Guest {
        net: Net,
        far: Option<TcpStream>,
        port: u16,
        seq: u32,
        ack: u32,
        window: usize,
        /// The marks Linux was told, and the bytes it got.
        marks: u8,
        got: Vec<u8>,
    }

    impl Guest {
        /// Connected, on `port`, over `net`.
        fn on(net: Net, port: u16) -> Self {
            let l = TcpListener::bind("127.0.0.1:0").expect("a listener");
            let s = TcpStream::connect(l.local_addr().expect("its address")).expect("connected");
            let far = l.accept().expect("accepted").0;
            far.set_nonblocking(true).expect("not blocking");
            let mut g = Self {
                net,
                far: Some(far),
                port,
                seq: 1,
                ack: 0,
                window: 0,
                marks: 0,
                got: Vec::new(),
            };
            let id = g.net.egress.next;
            g.say(SYN, &[]);
            g.net.egress.conns.insert(id, Conn::Open(Socket::new(s)));
            g.round();
            g.say(ACK, &[]);
            g.round();
            g.marks = 0;
            g
        }

        fn new() -> Self {
            let net = Net::new(PolicyEgress::new(Vec::new()), Forwards::default(), false);
            Self::on(net, 40_000)
        }

        fn say(&mut self, flags: u8, data: &[u8]) {
            let mut t = vec![0u8; 20];
            t[0..2].copy_from_slice(&self.port.to_be_bytes());
            t[2..4].copy_from_slice(&80u16.to_be_bytes());
            t[4..8].copy_from_slice(&self.seq.to_be_bytes());
            t[8..12].copy_from_slice(&self.ack.to_be_bytes());
            (t[12], t[13], t[14], t[15]) = (5 << 4, flags, 0xff, 0xff);
            t.extend_from_slice(data);
            let mut f = vec![0u8; 34];
            f[6..12].copy_from_slice(&GUEST_MAC);
            (f[12], f[14], f[22], f[23]) = (8, 0x45, 64, 6);
            f[16..18].copy_from_slice(&(20 + t.len() as u16).to_be_bytes());
            f[26..30].copy_from_slice(&[10, 0, 2, 15]);
            f[30..34].copy_from_slice(&FAR);
            f.extend_from_slice(&t);
            self.net.nat.on_guest_frame(&f, &mut self.net.egress);
        }

        /// One round of the engine, and what Linux is told in it.
        fn round(&mut self) {
            self.net.nat.poll(&mut self.net.egress);
            self.hear();
        }

        fn hear(&mut self) {
            while let Some(f) = self.net.nat.take_rx() {
                let t = &f[34..];
                let number = |at: usize| u32::from_be_bytes(t[at..at + 4].try_into().expect("4"));
                let data = &t[usize::from(t[12] >> 4) * 4..];
                self.got.extend_from_slice(data);
                self.marks |= t[13] & (FIN | RST);
                let marks = u32::from(t[13] & (SYN | FIN) != 0);
                (self.ack, self.seq) = (number(4) + data.len() as u32 + marks, number(8));
                self.window = u16::from_be_bytes([t[14], t[15]]).into();
            }
        }

        /// Rounds until `enough`, with Linux acknowledging what it got; fails after 20 seconds.
        fn until(&mut self, what: &str, mut enough: impl FnMut(&mut Self) -> bool) {
            let t = Instant::now();
            while !enough(self) {
                assert!(t.elapsed() < Duration::from_secs(20), "{what}");
                self.round();
                self.say(ACK, &[]);
            }
        }

        /// Linux sends as long as the window lets it, up to `n` bytes: how many were taken.
        fn upload(&mut self, n: usize) -> usize {
            let mut sent = 0;
            while sent < n && self.window > 0 {
                let before = self.seq;
                let part = 1460.min(self.window).min(n - sent);
                let data: Vec<u8> = (sent..sent + part).map(|i| (i % 251) as u8).collect();
                self.say(ACK, &data);
                self.hear();
                sent += self.seq.wrapping_sub(before) as usize;
            }
            sent
        }

        /// What the far side has now, at most `most` bytes of it.
        fn far_reads(&mut self, most: usize) -> Vec<u8> {
            let mut b = vec![0u8; most];
            let n = self.far.as_mut().map_or(0, |f| f.read(&mut b).unwrap_or(0));
            b.truncate(n);
            b
        }

        fn held(&self) -> usize {
            self.net.egress.conns.len()
        }
    }

    /// `n` bytes as `upload` sends them.
    fn right(b: &[u8]) -> bool {
        b.iter().enumerate().all(|(i, v)| *v == (i % 251) as u8)
    }

    #[test]
    fn what_waits_is_limited_and_all_of_it_arrives_over_a_slow_line() {
        let mut g = Guest::new();
        let (all, mut sent, mut got) = (4 << 20, 0, Vec::new());
        // The far side reads nothing: Linux is stopped by the window, with one room full.
        while g.window > 0 {
            sent += g.upload(1460);
            if g.window == 0 {
                g.round();
            }
        }
        let waits = g.net.nat.save().len();
        assert!(waits < 100, "a sleep keeps no content: {waits}");
        g.until("the upload arrives", |g| {
            let b = g.far_reads(16 << 10);
            got.extend_from_slice(&b);
            if sent < all && g.window > 0 {
                sent += g.upload((all - sent).min(1460));
            }
            got.len() >= all && sent >= all
        });
        assert_eq!(got.len(), sent);
    }

    #[test]
    fn everything_sent_before_closing_arrives_in_order_and_then_the_end() {
        let mut g = Guest::new();
        let sent = g.upload(ROOM);
        assert!(sent > 0);
        g.say(FIN | ACK, &[]);
        let (mut got, mut end) = (Vec::new(), false);
        g.until("the end arrives", |g| {
            let mut b = [0u8; 4096];
            match g.far.as_mut().expect("the far side").read(&mut b) {
                Ok(0) => end = true,
                Ok(n) => got.extend_from_slice(&b[..n]),
                Err(_) => {}
            }
            end
        });
        assert_eq!(got.len(), sent);
        assert!(right(&got));
    }

    #[test]
    fn an_answer_after_linux_said_all_arrives_and_then_nothing_is_held() {
        let mut g = Guest::new();
        g.say(ACK, b"ask");
        g.hear();
        g.say(FIN | ACK, &[]);
        let mut asked = Vec::new();
        g.until("the question arrives", |g| {
            asked.extend_from_slice(&g.far_reads(16));
            asked == b"ask"
        });
        for _ in 0..50 {
            g.round();
            g.say(ACK, &[]);
        }
        assert_eq!(g.held(), 1, "the far side may still answer");
        g.far
            .as_mut()
            .expect("far")
            .write_all(b"late")
            .expect("sent");
        g.far = None;
        g.until("the answer arrives", |g| g.marks & FIN != 0);
        assert_eq!((g.got.as_slice(), g.marks), (&b"late"[..], FIN));
        g.until("let go", |g| g.held() == 0);
    }

    #[test]
    fn a_thousand_broken_off_by_linux_leave_nothing_held() {
        let mut net = Net::new(PolicyEgress::new(Vec::new()), Forwards::default(), false);
        for i in 0..1000 {
            let mut g = Guest::on(net, 30_000 + i);
            g.say(RST, &[]);
            g.round();
            assert_eq!(g.held(), 0);
            net = g.net;
        }
    }

    #[test]
    fn a_download_the_far_side_breaks_off_is_told_as_broken_off() {
        let mut g = Guest::new();
        g.say(ACK, b"ask");
        g.round();
        std::thread::sleep(Duration::from_millis(100));
        g.far = None; // with something unread: the system breaks the connection off
        g.until("Linux is told", |g| g.marks != 0);
        assert_eq!((g.marks, g.held()), (RST, 0));
    }

    #[test]
    fn a_dead_connection_found_while_sending_is_let_go_and_told() {
        let mut g = Guest::new();
        g.far
            .as_mut()
            .expect("far")
            .write_all(b"part")
            .expect("sent");
        g.until("the part arrives", |g| g.got == b"part");
        g.far = None;
        g.until("Linux is told", |g| {
            if g.marks & RST == 0 && g.held() > 0 {
                g.say(ACK, b"more");
                g.hear();
            }
            g.held() == 0
        });
        assert_ne!(g.marks & RST, 0);
    }

    #[test]
    fn a_far_side_that_stays_silent_after_linux_said_all_is_let_go_after_four_minutes() {
        let mut g = Guest::new();
        g.net.nat.clock(1_000);
        g.say(FIN | ACK, &[]);
        g.round();
        g.net.nat.clock(240_999);
        g.round();
        assert_eq!((g.held(), g.marks), (1, 0));
        g.net.nat.clock(241_000);
        g.round();
        assert_eq!((g.held(), g.marks), (0, RST));
        // Open on both sides it may be quiet as long as it likes.
        let mut g = Guest::new();
        g.net.nat.clock(86_400_000);
        g.round();
        assert_eq!((g.held(), g.marks), (1, 0));
    }

    #[test]
    fn after_a_sleep_with_a_full_room_linux_is_told_that_it_broke_off() {
        let mut g = Guest::new();
        g.upload(ROOM);
        let (state, seq, ack) = (g.net.save(), g.seq, g.ack);
        g.net = Net::new(PolicyEgress::new(Vec::new()), Forwards::default(), false);
        g.net.restore(&state);
        g.hear();
        assert_eq!(g.marks, RST, "without Linux saying anything");
        assert_eq!(
            (g.seq, g.ack),
            (seq, ack),
            "with the counters Linux expects"
        );
        // And whoever still sends, as after an older sleep, is told so too.
        g.marks = 0;
        g.say(ACK, b"more");
        g.hear();
        assert_eq!(g.marks, RST);
    }
}
