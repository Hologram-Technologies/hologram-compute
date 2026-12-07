//! The machine's policy: words of `model/src/Policy.lex.tex`, proved in
//! `model/src/PolicyProofs.lex.tex`, projected to Rust by `lexlean production build` (LexLean
//! 0.4.6), carried unedited in the `hologram-hv-policy` crate. Nothing here decides; it
//! names the model's numbers.
//!
//! What the proofs hold (each a kernel-checked theorem):
//! - `nativeNeedsAll`: the hypervisor engine is chosen only inside the desktop app, where a
//!   hypervisor is present and the person allowed it.
//! - `otherWindowRefused`, `grantOwnWindowOnly`, `grantAgreesWithAnswer`: only Hologram's own
//!   window is granted the machine's calls, and the grant and the per-call answer agree.
//! - `asleepNeverRefused`, `wakeFirstOnlyAsleep`: a call to a sleeping machine is answered, never
//!   refused: files directly, run and type after a wake.
//! - `workNeedsAwake`, `busyOnlyInTransition`: run and type go through only while awake, and a
//!   call is turned away only while the machine is waking or sleeping.
//! - `statesClosed`, `awakeOnlyFromWaking`: the lifecycle never leaves its four states, and
//!   reaches awake only from waking.
//! - `egressNeedsListing`, `privateRefused`, `v6NeedsGlobal`: traffic leaves only for a listed
//!   name, never to a private, loopback or link-local address, and over IPv6 only to global
//!   unicast.
//! - `subdomainListed`, `caseFolded`, `lookalikeRefused`, `emptyListRefuses`: how names match.
//! - `screenBounded`: a screen is at least 320 by 200 and at most 7680 by 4320.
//! - `inputBounded`: only the four kinds of event are delivered, each within its range.
//! - `forwardNeverPrivileged`: a forward is to a real guest port and never to a host port
//!   below 1024.
//! - `unjoinedNeverLinks`, `unjoinedNeverHears`: a machine with no seat on a link sends every
//!   frame to the NAT, as before, and hears nothing from a wire.
//! - `linkNeedsOwnAddress`: a frame goes onto the wire only under the sender's own address.
//! - `gatewayNeverLinked`: a frame for the gateway, or a broadcast that is not an ARP question
//!   about the link's subnet, never goes onto the wire.
//! - `strangerNeverHeard`: a machine hears from the wire only a frame addressed to it, or an ARP
//!   broadcast about the link's subnet.
//! - `seatsBounded`: a link has seats 1 to 32.

use std::net::IpAddr;

/// Which engine runs a machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// The computer's hypervisor (this crate).
    Native,
    /// The tab's emulator.
    Emulator,
}

/// `hvEngine`: native only in the desktop app, where a hypervisor is present and the person
/// allowed it.
#[must_use]
pub fn engine(app: bool, hypervisor: bool, permitted: bool) -> Engine {
    match hologram_hv_policy::hv_engine::run(
        u64::from(app),
        u64::from(hypervisor),
        u64::from(permitted),
    ) {
        0 => Engine::Native,
        _ => Engine::Emulator,
    }
}

/// The lifecycle's states, as the model numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// A manifest in the store, nothing running.
    Asleep = 0,
    /// Restoring or booting.
    Waking = 1,
    /// Running.
    Awake = 2,
    /// Writing its names.
    Sleeping = 3,
}

impl State {
    fn from_word(n: u64) -> Self {
        match n {
            1 => Self::Waking,
            2 => Self::Awake,
            3 => Self::Sleeping,
            _ => Self::Asleep,
        }
    }
}

/// What the host asks of a machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// Wake (or boot).
    Wake = 0,
    /// Sleep to names.
    Sleep = 1,
    /// Run a command through the guest agent.
    Run = 2,
    /// Type into the console.
    Type = 3,
    /// Read the console.
    Console = 4,
    /// Read or write `/workspace`.
    Files = 5,
    /// Power off, keeping nothing.
    Stop = 6,
    /// Read the screen: the rectangles that changed.
    Look = 7,
    /// Deliver a key, pointer or wheel event.
    Input = 8,
    /// Forward a guest port to this computer, or stop.
    Forward = 9,
    /// Set the screen's size.
    Screen = 10,
}

impl Call {
    /// Every call.
    pub const ALL: [Call; 11] = [
        Call::Wake,
        Call::Sleep,
        Call::Run,
        Call::Type,
        Call::Console,
        Call::Files,
        Call::Stop,
        Call::Look,
        Call::Input,
        Call::Forward,
        Call::Screen,
    ];
}

/// The lifecycle's events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A wake began.
    Wake = 0,
    /// The guest is ready.
    Ready = 1,
    /// A sleep began.
    Sleep = 2,
    /// The names are written.
    Slept = 3,
    /// What began did not finish.
    Failed = 4,
}

/// Which window calls: Hologram's own, or any other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// Hologram's own window.
    Own,
    /// Any other window (an app's, a remote page's).
    Other,
}

impl Window {
    fn word(self) -> u64 {
        match self {
            Self::Own => 0,
            Self::Other => 1,
        }
    }
}

/// The model's answer to a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    /// Go ahead.
    Allow,
    /// The machine is waking or sleeping: ask again when it is done.
    Busy,
    /// Not a call the machine has.
    Unknown,
    /// This window is not granted the machine.
    NoGrant,
    /// The machine is asleep: wake it, then make the call.
    WakeFirst,
}

impl Answer {
    /// The refusal's name on the page (`machine.*`), or `None` when the call proceeds.
    #[must_use]
    pub fn code(self) -> Option<&'static str> {
        match self {
            Self::Allow | Self::WakeFirst => None,
            Self::Busy => Some("machine.busy"),
            Self::Unknown => Some("machine.call"),
            Self::NoGrant => Some("machine.grant"),
        }
    }
}

/// `hvCall`: the answer to `call` from `window` while the machine is in `state`.
#[must_use]
pub fn answer(window: Window, state: State, call: Call) -> Answer {
    match hologram_hv_policy::hv_call::run(window.word(), state as u64, call as u64) {
        0 => Answer::Allow,
        1 => Answer::Busy,
        3 => Answer::NoGrant,
        4 => Answer::WakeFirst,
        _ => Answer::Unknown,
    }
}

/// `hvGrant`: whether `window` is granted `call` at all (what a Tauri capability file lists).
#[must_use]
pub fn granted(window: Window, call: Call) -> bool {
    hologram_hv_policy::hv_grant::run(window.word(), call as u64)
}

/// `hvNext`: the state after `event`.
#[must_use]
pub fn next(state: State, event: Event) -> State {
    State::from_word(hologram_hv_policy::hv_next::run(state as u64, event as u64))
}

/// `hvScreen`: whether the machine offers a screen of `width` by `height` pixels (320 by 200 up
/// to 7680 by 4320).
#[must_use]
pub fn screen(width: u32, height: u32) -> bool {
    hologram_hv_policy::hv_screen::run(u64::from(width), u64::from(height))
}

/// `hvInput`: whether the machine delivers this event. `kind` is 0 for a key (`a` its evdev
/// code, `b` up or down), 1 for a pointer position (`a`, `b` in 0..=32767), 2 for a pointer
/// button, 3 for the wheel (`a`, `b` the sizes of the horizontal and vertical steps).
#[must_use]
pub fn input(kind: u8, a: u32, b: u32) -> bool {
    hologram_hv_policy::hv_input::run(u64::from(kind), u64::from(a), u64::from(b))
}

/// Where a frame from the guest goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// To the NAT: the gateway, and through it the allow-listed network.
    Nat,
    /// Onto the link's wire.
    Wire,
    /// Nowhere.
    Drop,
}

/// `hvLinkOut`: where a frame from the guest goes. `joined`: the machine has a seat on a link;
/// `own`: the frame's source is the seat's address; `arp` and `subnet`: it is an ARP packet, and
/// about an address of the link's subnet; `gateway` and `group`: its destination is the gateway,
/// or a broadcast or multicast address.
#[must_use]
pub fn link_out(
    joined: bool,
    own: bool,
    arp: bool,
    subnet: bool,
    gateway: bool,
    group: bool,
) -> Route {
    match hologram_hv_policy::hv_link_out::run(
        u64::from(joined),
        u64::from(own),
        u64::from(arp),
        u64::from(subnet),
        u64::from(gateway),
        u64::from(group),
    ) {
        0 => Route::Nat,
        1 => Route::Wire,
        _ => Route::Drop,
    }
}

/// `hvLinkIn`: whether the machine hears a frame from the wire. `mine`: it is addressed to the
/// machine's seat; the rest as in [`link_out`].
#[must_use]
pub fn link_in(joined: bool, mine: bool, group: bool, arp: bool, subnet: bool) -> bool {
    hologram_hv_policy::hv_link_in::run(
        u64::from(joined),
        u64::from(mine),
        u64::from(group),
        u64::from(arp),
        u64::from(subnet),
    )
}

/// `hvLinkSeat`: whether `seat` is a seat of a link (1 to 32).
#[must_use]
pub fn link_seat(seat: u8) -> bool {
    hologram_hv_policy::hv_link_seat::run(u64::from(seat))
}

/// Why a forward was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoForward {
    /// Not a port a guest can listen on.
    GuestPort,
    /// A host port below 1024 (0 asks for any free port).
    HostPort,
}

/// `hvForward`: whether guest port `guest` may be forwarded to host port `host` (0: any free
/// port). The listener's address is not the model's to choose: it is always `127.0.0.1`.
///
/// # Errors
///
/// The model's [`NoForward`].
pub fn forward(guest: u16, host: u16) -> Result<(), NoForward> {
    match hologram_hv_policy::hv_forward::run(u64::from(guest), u64::from(host)) {
        0 => Ok(()),
        1 => Err(NoForward::GuestPort),
        _ => Err(NoForward::HostPort),
    }
}

/// Why traffic was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The name is not on the list.
    NotListed,
    /// A private, loopback, link-local, multicast or reserved address.
    Private,
    /// A port other than the web's.
    Port,
}

fn egress_answer(n: u64) -> Result<(), Refusal> {
    match n {
        0 => Ok(()),
        1 => Err(Refusal::NotListed),
        2 => Err(Refusal::Private),
        _ => Err(Refusal::Port),
    }
}

/// `hvListed`: whether `host` is on `allow`, as a name or a subdomain of one, ASCII case folded.
#[must_use]
pub fn listed(host: &str, allow: &[String]) -> bool {
    let mut list = hologram_hv_policy::hv_listed::List::nil();
    for entry in allow.iter().rev() {
        list = hologram_hv_policy::hv_listed::List::cons(
            hologram_hv_policy::hv_listed::Bytes::lit(entry.as_bytes()),
            list,
        );
    }
    hologram_hv_policy::hv_listed::run(
        hologram_hv_policy::hv_listed::Bytes::lit(host.as_bytes()),
        list,
    )
    .unwrap_or(false)
}

/// `hvEgress4` / `hvEgress6`: whether the guest may reach `addr:port`, given whether the name it
/// asked for is listed.
///
/// # Errors
///
/// The model's [`Refusal`].
pub fn egress(addr: IpAddr, port: u16, listed: bool) -> Result<(), Refusal> {
    match addr {
        IpAddr::V4(a) => {
            let [a, b, c, d] = a.octets();
            egress_answer(hologram_hv_policy::hv_egress4::run(
                u64::from(a),
                u64::from(b),
                u64::from(c),
                u64::from(d),
                u64::from(port),
                u64::from(listed),
            ))
        }
        IpAddr::V6(a) => {
            // An IPv4-mapped address is judged as the IPv4 address it is.
            if let Some(v4) = a.to_ipv4_mapped() {
                return egress(IpAddr::V4(v4), port, listed);
            }
            let s = a.segments();
            egress_answer(hologram_hv_policy::hv_egress6::run(
                u64::from(s[0]),
                u64::from(s[1]),
                u64::from(port),
                u64::from(listed),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_projected_words_answer_as_proved() {
        assert_eq!(engine(true, true, true), Engine::Native);
        assert_eq!(engine(false, true, true), Engine::Emulator);
        assert_eq!(engine(true, true, false), Engine::Emulator);
        assert_eq!(engine(true, false, true), Engine::Emulator);

        use Call::*;
        for c in Call::ALL {
            assert_eq!(answer(Window::Other, State::Awake, c), Answer::NoGrant);
            assert!(!granted(Window::Other, c));
            assert!(granted(Window::Own, c));
            // A sleeping machine answers every call.
            assert!(
                matches!(
                    answer(Window::Own, State::Asleep, c),
                    Answer::Allow | Answer::WakeFirst
                ),
                "{c:?}"
            );
        }
        assert_eq!(answer(Window::Own, State::Asleep, Run), Answer::WakeFirst);
        assert_eq!(answer(Window::Own, State::Asleep, Files), Answer::Allow);
        assert_eq!(answer(Window::Own, State::Awake, Run), Answer::Allow);
        assert_eq!(answer(Window::Own, State::Waking, Run), Answer::Busy);
        assert_eq!(answer(Window::Own, State::Sleeping, Files), Answer::Busy);
        assert_eq!(answer(Window::Own, State::Waking, Console), Answer::Allow);
        assert_eq!(Answer::Busy.code(), Some("machine.busy"));
        for c in [Look, Input, Forward, Screen] {
            assert_eq!(answer(Window::Own, State::Asleep, c), Answer::WakeFirst);
            assert_eq!(answer(Window::Own, State::Awake, c), Answer::Allow);
            assert_eq!(answer(Window::Own, State::Waking, c), Answer::Busy);
        }
        assert!(screen(1920, 1080) && screen(7680, 4320) && screen(320, 200));
        assert!(!screen(7681, 4320) && !screen(1920, 4321) && !screen(319, 200) && !screen(0, 0));
        assert!(input(0, 30, 1) && input(1, 32767, 0) && input(2, 272, 1) && input(3, 120, 0));
        assert!(!input(0, 0, 1) && !input(0, 300, 1) && !input(1, 32768, 0) && !input(2, 30, 1));
        assert!(!input(4, 1, 1) && !input(3, 12001, 0) && !input(0, 30, 2));
        assert_eq!(forward(22, 0), Ok(()));
        assert_eq!(forward(22, 2222), Ok(()));
        assert_eq!(forward(0, 2222), Err(NoForward::GuestPort));
        assert_eq!(forward(22, 22), Err(NoForward::HostPort));

        // No seat: every frame is the NAT's, whatever it says.
        assert_eq!(link_out(false, true, true, true, false, true), Route::Nat);
        assert_eq!(
            link_out(false, true, false, false, false, false),
            Route::Nat
        );
        assert!(!link_in(false, true, true, true, true));
        // A seat: to another seat, and an ARP question about the link's subnet.
        assert_eq!(
            link_out(true, true, false, false, false, false),
            Route::Wire
        );
        assert_eq!(link_out(true, true, true, true, false, true), Route::Wire);
        // The gateway, the gateway's ARP and other broadcasts stay with the NAT.
        assert_eq!(link_out(true, true, false, false, true, false), Route::Nat);
        assert_eq!(link_out(true, true, true, false, false, true), Route::Nat);
        assert_eq!(link_out(true, true, false, false, false, true), Route::Nat);
        // Under another address: nowhere.
        assert_eq!(
            link_out(true, false, false, false, false, false),
            Route::Drop
        );
        assert_eq!(link_out(true, false, true, true, false, true), Route::Drop);
        assert!(link_in(true, true, false, false, false));
        assert!(link_in(true, false, true, true, true));
        assert!(!link_in(true, false, false, false, false));
        assert!(!link_in(true, false, true, false, false));
        assert!(!link_in(true, false, true, true, false));
        assert!(link_seat(1) && link_seat(32));
        assert!(!link_seat(0) && !link_seat(33) && !link_seat(255));

        let mut s = State::Asleep;
        for e in [Event::Wake, Event::Ready, Event::Sleep, Event::Slept] {
            s = next(s, e);
        }
        assert_eq!(s, State::Asleep);
        assert_eq!(next(State::Asleep, Event::Ready), State::Asleep);
        assert_eq!(next(State::Sleeping, Event::Failed), State::Awake);

        let allow = vec!["github.com".to_string(), "deb.debian.org".to_string()];
        assert!(listed("api.GitHub.com", &allow));
        assert!(!listed("evilgithub.com", &allow));
        assert!(!listed("github.com.evil.net", &allow));
        assert!(!listed("", &allow));

        let pub4: IpAddr = "140.82.112.3".parse().unwrap();
        assert_eq!(egress(pub4, 443, true), Ok(()));
        assert_eq!(egress(pub4, 443, false), Err(Refusal::NotListed));
        assert_eq!(egress(pub4, 22, true), Err(Refusal::Port));
        for p in [
            "10.1.2.3",
            "127.0.0.1",
            "192.168.1.1",
            "172.20.0.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
        ] {
            assert_eq!(
                egress(p.parse().unwrap(), 443, true),
                Err(Refusal::Private),
                "{p}"
            );
        }
        assert_eq!(
            egress("2606:4700::1111".parse().unwrap(), 443, true),
            Ok(())
        );
        for p in [
            "::1",
            "fe80::1",
            "fd00::1",
            "2001:db8::1",
            "::ffff:10.0.0.1",
            "2002::1",
        ] {
            assert_eq!(
                egress(p.parse().unwrap(), 443, true),
                Err(Refusal::Private),
                "{p}"
            );
        }
    }
}
