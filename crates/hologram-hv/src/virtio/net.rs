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
//! A machine may also hold a seat on a [`Link`]: a wire it shares with the other machines of one
//! owner, each a process of its own. The card is still the only card. The model decides, frame by
//! frame, which way a frame goes (`hvLinkOut`): to the NAT as before, onto the wire, or nowhere.
//! A frame goes onto the wire only from a machine that was given a seat, only under the seat's
//! own address, and never when it is for the gateway; a machine hears from the wire only what is
//! addressed to it, or a question about an address of the link's subnet (`hvLinkIn`). A machine
//! with no seat behaves exactly as it did.

use std::collections::{BTreeMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::time::Duration;

use hologram_emulator::emulator::net::{Egress, EgressStatus, Nat, StdIngress, GUEST_MAC, GW_MAC};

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

/// The wire under a [`Link`]: frames to a seat, and frames from the others.
pub trait Wire: Send {
    /// Send `frame` to `seat`. A seat nobody holds is not an error: the frame is lost.
    fn send(&mut self, seat: u8, frame: &[u8]);
    /// The next frame that arrived, if one has.
    fn recv(&mut self) -> Option<Vec<u8>>;
}

/// The wire as datagram sockets in one directory, `<seat>.sock` each. Whoever may write to the
/// directory may join the link, so the directory is the owner's alone.
#[cfg(unix)]
pub struct SocketWire {
    dir: std::path::PathBuf,
    seat: u8,
    sock: std::os::unix::net::UnixDatagram,
    buf: Vec<u8>,
}

#[cfg(unix)]
impl SocketWire {
    /// Take `seat` in `dir`. A socket left there by a machine that slept is replaced.
    ///
    /// # Errors
    ///
    /// The directory cannot be written, or the socket cannot be bound.
    pub fn bind(dir: &std::path::Path, seat: u8) -> std::io::Result<Self> {
        let path = dir.join(format!("{seat}.sock"));
        let _ = std::fs::remove_file(&path);
        let sock = std::os::unix::net::UnixDatagram::bind(&path)?;
        sock.set_nonblocking(true)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            seat,
            sock,
            buf: vec![0; MAX_FRAME],
        })
    }
}

#[cfg(unix)]
impl Wire for SocketWire {
    fn send(&mut self, seat: u8, frame: &[u8]) {
        let _ = self
            .sock
            .send_to(frame, self.dir.join(format!("{seat}.sock")));
    }
    fn recv(&mut self) -> Option<Vec<u8>> {
        let n = self.sock.recv(&mut self.buf).ok()?;
        Some(self.buf[..n].to_vec())
    }
}

#[cfg(unix)]
impl Drop for SocketWire {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.dir.join(format!("{}.sock", self.seat)));
    }
}

/// A machine's seat on a link shared with its owner's other machines.
///
/// A seat is a number from 1 to [`Link::SEATS`]. It fixes the machine's address on the wire
/// ([`Link::mac`]), so a frame's destination names the seat it goes to and there is nothing to
/// learn or forget. The link's subnet is `10.0.3.0/24`; by convention seat `n` is `10.0.3.n`.
pub struct Link {
    seat: u8,
    wire: Box<dyn Wire>,
}

/// The first five bytes of every address on a link.
const LINK_OUI: [u8; 5] = [0x52, 0x54, 0x00, 0x4c, 0x4b];
/// The link's subnet: `10.0.3.0/24`.
const LINK_NET: [u8; 3] = [10, 0, 3];
const ET_ARP: [u8; 2] = [0x08, 0x06];

impl Link {
    /// The seats of a link.
    pub const SEATS: u8 = 32;

    /// `seat` on `wire`, when the model says it is a seat (`hvLinkSeat`).
    #[must_use]
    pub fn new(seat: u8, wire: Box<dyn Wire>) -> Option<Self> {
        policy::link_seat(seat).then_some(Self { seat, wire })
    }

    /// `seat` on the link kept in `dir` (see [`SocketWire`]).
    ///
    /// # Errors
    ///
    /// Not a seat, or the socket cannot be bound.
    #[cfg(unix)]
    pub fn join(dir: &std::path::Path, seat: u8) -> std::io::Result<Self> {
        let wire = SocketWire::bind(dir, seat)?;
        Self::new(seat, Box::new(wire))
            .ok_or_else(|| std::io::Error::new(ErrorKind::InvalidInput, "not a seat of a link"))
    }

    /// The address of `seat` on the wire.
    #[must_use]
    pub fn mac(seat: u8) -> [u8; 6] {
        let mut m = [0; 6];
        m[..5].copy_from_slice(&LINK_OUI);
        m[5] = seat;
        m
    }

    /// Whether `frame` is an ARP packet, and whether the address it asks about is the link's.
    fn arp(frame: &[u8]) -> (bool, bool) {
        let arp = frame[12..14] == ET_ARP;
        (arp, arp && frame.len() >= 42 && frame[38..41] == LINK_NET)
    }

    /// Where the guest's `frame` goes, as the model decides; one for the wire is sent.
    fn out(&mut self, frame: &[u8]) -> policy::Route {
        if frame.len() < 14 {
            return policy::Route::Nat;
        }
        let (arp, subnet) = Self::arp(frame);
        let group = frame[0] & 1 == 1;
        let route = policy::link_out(
            true,
            frame[6..12] == Self::mac(self.seat),
            arp,
            subnet,
            frame[..6] == GW_MAC,
            group,
        );
        if route == policy::Route::Wire {
            if group {
                for s in (1..=Self::SEATS).filter(|s| *s != self.seat) {
                    self.wire.send(s, frame);
                }
            } else if frame[..5] == LINK_OUI && policy::link_seat(frame[5]) {
                self.wire.send(frame[5], frame);
            }
        }
        route
    }

    /// The next frame from the wire that the model lets this machine hear.
    fn take(&mut self) -> Option<Vec<u8>> {
        while let Some(f) = self.wire.recv() {
            if f.len() < 14 || f.len() > MAX_FRAME {
                continue;
            }
            let (arp, subnet) = Self::arp(&f);
            if policy::link_in(
                true,
                f[..6] == Self::mac(self.seat),
                f[0] & 1 == 1,
                arp,
                subnet,
            ) {
                return Some(f);
            }
        }
        None
    }
}

/// Frames waiting for the guest beyond which the wire's are dropped, as a full switch would.
const LINK_BACKLOG: usize = 4096;

/// The network device.
pub struct Net {
    nat: Nat,
    egress: PolicyEgress,
    forwards: Forwards,
    link: Option<Link>,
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
            link: None,
            pending: VecDeque::new(),
        }
    }

    /// The same device with a seat on `link`.
    #[must_use]
    pub fn with_link(mut self, link: Link) -> Self {
        self.link = Some(link);
        self
    }

    fn deliver(&mut self, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        while let Some(f) = self.nat.take_rx() {
            self.pending.push_back(f);
        }
        if let Some(link) = &mut self.link {
            while let Some(f) = link.take() {
                if self.pending.len() < LINK_BACKLOG {
                    self.pending.push_back(f);
                }
            }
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
                        let frame = &b[HDR..];
                        let route = match &mut self.link {
                            Some(link) => link.out(frame),
                            None => policy::Route::Nat,
                        };
                        if route == policy::Route::Nat {
                            self.nat.on_guest_frame(frame, &mut self.egress);
                        }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// A wire in memory: every seat's inbox.
    #[derive(Clone, Default)]
    struct Hub(Arc<Mutex<BTreeMap<u8, VecDeque<Vec<u8>>>>>);
    struct Port(Hub, u8);
    impl Wire for Port {
        fn send(&mut self, seat: u8, frame: &[u8]) {
            if let Some(q) = self.0 .0.lock().unwrap().get_mut(&seat) {
                q.push_back(frame.to_vec());
            }
        }
        fn recv(&mut self) -> Option<Vec<u8>> {
            self.0 .0.lock().unwrap().get_mut(&self.1)?.pop_front()
        }
    }
    fn seat(hub: &Hub, n: u8) -> Link {
        hub.0.lock().unwrap().insert(n, VecDeque::new());
        Link::new(n, Box::new(Port(hub.clone(), n))).unwrap()
    }
    fn frame(dst: [u8; 6], src: [u8; 6], et: [u8; 2], body: &[u8]) -> Vec<u8> {
        let mut f = dst.to_vec();
        f.extend_from_slice(&src);
        f.extend_from_slice(&et);
        f.extend_from_slice(body);
        f
    }
    /// An ARP question from `src` about `10.0.<net>.<host>`.
    fn who_has(src: [u8; 6], net: u8, host: u8) -> Vec<u8> {
        let mut b = vec![0u8; 28];
        b[24..28].copy_from_slice(&[10, 0, net, host]);
        frame([0xff; 6], src, ET_ARP, &b)
    }
    const IP: [u8; 2] = [0x08, 0x00];

    #[test]
    fn a_frame_reaches_only_the_seat_it_names() {
        let hub = Hub::default();
        let (mut a, mut b, mut c) = (seat(&hub, 1), seat(&hub, 2), seat(&hub, 3));
        let f = frame(Link::mac(2), Link::mac(1), IP, b"to two");
        assert_eq!(a.out(&f), policy::Route::Wire);
        assert_eq!(b.take(), Some(f));
        assert_eq!(c.take(), None);
        assert_eq!(a.take(), None);
    }

    #[test]
    fn a_question_about_the_links_subnet_reaches_every_other_seat() {
        let hub = Hub::default();
        let (mut a, mut b, mut c) = (seat(&hub, 1), seat(&hub, 2), seat(&hub, 3));
        let q = who_has(Link::mac(1), 3, 2);
        assert_eq!(a.out(&q), policy::Route::Wire);
        assert_eq!(b.take(), Some(q.clone()));
        assert_eq!(c.take(), Some(q));
        assert_eq!(a.take(), None);
    }

    #[test]
    fn the_gateway_and_the_wider_network_stay_with_the_nat() {
        let hub = Hub::default();
        let (mut a, mut b) = (seat(&hub, 1), seat(&hub, 2));
        // To the gateway, a question about the gateway, and a broadcast that is not ARP (DHCP).
        for f in [
            frame(GW_MAC, Link::mac(1), IP, b"out"),
            who_has(Link::mac(1), 2, 2),
            frame([0xff; 6], Link::mac(1), IP, b"dhcp"),
        ] {
            assert_eq!(a.out(&f), policy::Route::Nat);
        }
        assert_eq!(b.take(), None);
    }

    #[test]
    fn a_frame_under_another_address_goes_nowhere() {
        let hub = Hub::default();
        let (mut a, mut b) = (seat(&hub, 1), seat(&hub, 2));
        // Seat 1 writing as seat 3, and as the address every machine boots with.
        for src in [Link::mac(3), GUEST_MAC] {
            let f = frame(Link::mac(2), src, IP, b"forged");
            assert_eq!(a.out(&f), policy::Route::Drop);
            assert_eq!(a.out(&who_has(src, 3, 2)), policy::Route::Drop);
        }
        assert_eq!(b.take(), None);
    }

    #[test]
    fn a_seat_hears_nothing_meant_for_another() {
        let hub = Hub::default();
        let mut b = seat(&hub, 2);
        let mut raw = Port(hub.clone(), 9);
        // Put on seat 2's wire by something that ignores the rules.
        raw.send(2, &frame(Link::mac(3), Link::mac(1), IP, b"for three"));
        raw.send(
            2,
            &frame([0xff; 6], Link::mac(1), IP, b"broadcast, not arp"),
        );
        raw.send(2, &who_has(Link::mac(1), 2, 2));
        raw.send(2, &[0u8; 6]);
        assert_eq!(b.take(), None);
    }

    #[test]
    fn only_the_models_seats_exist() {
        let hub = Hub::default();
        for n in [0, Link::SEATS + 1, 255] {
            assert!(Link::new(n, Box::new(Port(hub.clone(), n))).is_none());
        }
        assert!(Link::new(Link::SEATS, Box::new(Port(hub.clone(), Link::SEATS))).is_some());
        // A frame for an address that is no seat is not sent anywhere.
        let mut a = seat(&hub, 1);
        let mut far = Link::mac(1);
        far[5] = 200;
        hub.0.lock().unwrap().insert(200, VecDeque::new());
        assert_eq!(
            a.out(&frame(far, Link::mac(1), IP, b"x")),
            policy::Route::Wire
        );
        assert!(hub.0.lock().unwrap()[&200].is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn two_processes_worth_of_sockets_carry_a_frame() {
        let dir = std::env::temp_dir().join(format!("hv-link-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (mut a, mut b) = (Link::join(&dir, 1).unwrap(), Link::join(&dir, 2).unwrap());
        assert!(Link::join(&dir, 0).is_err());
        let f = frame(Link::mac(2), Link::mac(1), IP, b"over the socket");
        assert_eq!(a.out(&f), policy::Route::Wire);
        assert_eq!(b.take(), Some(f));
        // A seat that left: the frame is lost, nothing fails.
        drop(b);
        assert_eq!(
            a.out(&frame(Link::mac(2), Link::mac(1), IP, b"nobody")),
            policy::Route::Wire
        );
        drop(a);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir(&dir);
    }
}
