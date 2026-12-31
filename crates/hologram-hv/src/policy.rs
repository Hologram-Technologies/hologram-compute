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
//! - `neverMoreAheadThanTheRoomByOurCount`, `onlyTimeFrees`, `whatFitsGoesAtOnce`,
//!   `nothingWaitsForEver`: by our count, at most 32 events are ahead of the guest's reader, and
//!   what waits goes on as time passes.
//! - `forwardNeverPrivileged`: a forward is to a real guest port and never to a host port
//!   below 1024.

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
    /// Running, with no helper of ours inside.
    Running = 4,
    /// Writing its names, with no helper of ours inside.
    SleepingAlone = 5,
}

impl State {
    fn from_word(n: u64) -> Self {
        match n {
            1 => Self::Waking,
            2 => Self::Awake,
            3 => Self::Sleeping,
            4 => Self::Running,
            5 => Self::SleepingAlone,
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
    /// The guest ended itself (powered off, reset, or a fault the machine cannot go on from).
    Halted = 5,
    /// The processors run, in a machine with no helper of ours to answer.
    Running = 6,
    /// Nothing yet.
    Nothing = 7,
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

/// The model's answer to a call, as the model numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    /// Go ahead.
    Allow = 0,
    /// The machine is waking or sleeping: ask again when it is done.
    Busy = 1,
    /// Not a call the machine has.
    Unknown = 2,
    /// This window is not granted the machine.
    NoGrant = 3,
    /// The machine is asleep: wake it, then make the call.
    WakeFirst = 4,
    /// The machine has no helper of ours inside to do it.
    NoHelper = 5,
    /// Linux switched itself off: only a wake asked for by itself starts it.
    SwitchedOff = 6,
}

impl Answer {
    fn from_word(n: u64) -> Self {
        match n {
            0 => Self::Allow,
            1 => Self::Busy,
            3 => Self::NoGrant,
            4 => Self::WakeFirst,
            5 => Self::NoHelper,
            6 => Self::SwitchedOff,
            _ => Self::Unknown,
        }
    }

    /// The refusal's name on the page (`machine.*`), or `None` when the call proceeds.
    #[must_use]
    pub fn code(self) -> Option<&'static str> {
        match self {
            Self::Allow | Self::WakeFirst => None,
            Self::Busy => Some("machine.busy"),
            Self::Unknown => Some("machine.call"),
            Self::NoGrant => Some("machine.grant"),
            Self::NoHelper => Some("machine.helper"),
            Self::SwitchedOff => Some("machine.off"),
        }
    }
}

/// `hvCall`: the answer to `call` from `window` while the machine is in `state`; `helper`: our helper is inside.
#[must_use]
pub fn answer(window: Window, state: State, call: Call, helper: bool) -> Answer {
    Answer::from_word(hologram_hv_policy::hv_call::run(
        window.word(),
        state as u64,
        call as u64,
        u64::from(helper),
    ))
}

/// `hvOff`: `answer` for a machine whose Linux has switched itself off (`off`): a call that would start it is refused.
#[must_use]
pub fn off(off: bool, answer: Answer) -> Answer {
    Answer::from_word(hologram_hv_policy::hv_off::run(
        u64::from(off),
        answer as u64,
    ))
}

/// `hvGrant`: whether `window` is granted `call` at all (what a Tauri capability file lists).
#[must_use]
pub fn granted(window: Window, call: Call) -> bool {
    hologram_hv_policy::hv_grant::run(window.word(), call as u64)
}

/// `hvStarted`: what a start has come to: `ready` once our `helper` answered; without one, `running` once the
/// processors run.
#[must_use]
pub fn started(helper: bool, ready: bool, running: bool) -> Event {
    let [helper, ready, running] = [helper, ready, running].map(u64::from);
    match hologram_hv_policy::hv_started::run(helper, ready, running) {
        1 => Event::Ready,
        6 => Event::Running,
        _ => Event::Nothing,
    }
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

/// `hvGpu`: whether a guest shown in `window` draws with the computer's GPU. It does exactly
/// when the window is Hologram's own, the computer has a GPU (`gpu`), and the engine's renderer
/// started (`renderer`); otherwise it draws in software. Proved: a GPU that is present with a
/// renderer that started is always used (`gpuAlwaysUsed`), and never without all three
/// (`gpuNeedsAll`).
#[must_use]
pub fn gpu(window: Window, gpu: bool, renderer: bool) -> bool {
    hologram_hv_policy::hv_gpu::run(window.word(), u64::from(gpu), u64::from(renderer)) == 1
}

/// What a guest asks of the 3D screen device, as `hvGpuAdmit` sorts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuCommand {
    /// Make a context.
    ContextMake = 0,
    /// Use a context: run commands in it, or destroy it.
    ContextUse = 1,
    /// Use a resource in a context.
    ContextResource = 2,
    /// Make a resource.
    ResourceMake = 3,
    /// Use a resource.
    ResourceUse = 4,
}

/// Why the 3D screen device refuses a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuRefusal {
    /// The context is not one the guest may name here: never made, made already, the
    /// renderer's own (0), or one past the 256 a guest may hold.
    Context,
    /// The resource is not one the guest may name here: never made, made already, or one
    /// past the 65536 a guest may hold.
    Resource,
    /// No such command.
    Command,
}

/// `hvGpuAdmit`: whether the 3D screen device passes a guest's command on to the renderer.
/// The caller says what it knows: whether `context` and the command's resource are ones the
/// guest made, and how many of each it holds. Proved over those facts: nothing runs in a
/// context never made, no resource never made is used, and neither count passes its limit.
/// That the facts are true is the caller's to keep, and what the renderer does with a command
/// passed on is outside the model.
///
/// # Errors
///
/// The refusal the device answers the guest with.
pub fn gpu_admit(
    command: GpuCommand,
    context: u32,
    context_known: bool,
    resource_known: bool,
    contexts: usize,
    resources: usize,
) -> Result<(), GpuRefusal> {
    match hologram_hv_policy::hv_gpu_admit::run(
        command as u64,
        u64::from(context),
        u64::from(context_known),
        u64::from(resource_known),
        contexts as u64,
        resources as u64,
    ) {
        0 => Ok(()),
        1 => Err(GpuRefusal::Context),
        2 => Err(GpuRefusal::Resource),
        _ => Err(GpuRefusal::Command),
    }
}

/// `hvCardOut`: whether the network card says that it is unplugged: for a moment after a wake,
/// `since_ms` ago, and only to a guest without our helper, which sets its clock itself.
#[must_use]
pub fn card_out(helper: bool, woken: bool, since_ms: u64) -> bool {
    hologram_hv_policy::hv_card_out::run(u64::from(helper), u64::from(woken), since_ms)
}

/// `hvInput`: whether the machine delivers this event. `kind` is 0 for a key (`a` its evdev
/// code, `b` up or down), 1 for a pointer position (`a`, `b` in 0..=32767), 2 for a pointer
/// button, 3 for the wheel (`a`, `b` the sizes of the horizontal and vertical steps).
#[must_use]
pub fn input(kind: u8, a: u32, b: u32) -> bool {
    hologram_hv_policy::hv_input::run(u64::from(kind), u64::from(a), u64::from(b))
}

/// `hvKeys`: whether the guest may be given a report of `events` events now, when `ahead` events
/// were given that it may not have read yet, `elapsed_ms` ago. The new count, or `None`: not yet.
#[must_use]
pub fn keys(pointer: bool, ahead: u64, elapsed_ms: u64, events: u64) -> Option<u64> {
    let now = hologram_hv_policy::hv_keys::run(u64::from(pointer), ahead, elapsed_ms, events);
    (now > 0).then_some(now)
}

/// `hvPage`'s answer for a page the guest touched or the prefetcher reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    /// Its piece was read and is what its name says: copy it in.
    Fill,
    /// The page has no name: it was zero at the sleep.
    Zero,
    /// Its piece is missing or is not what its name says: the machine stops and names the page.
    Stop,
}

/// `hvPage` (proved `damagedNeverFilled`, `namedNeverBlank`): what becomes of a page, given
/// whether it is named, whether its piece was read, and whether the bytes are its name.
#[must_use]
pub fn page(named: bool, read: bool, matches: bool) -> Page {
    match hologram_hv_policy::hv_page::run(u64::from(named), u64::from(read), u64::from(matches)) {
        0 => Page::Fill,
        1 => Page::Zero,
        _ => Page::Stop,
    }
}

/// What the kernel answered a call that fills pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Filled.
    Done = 0,
    /// Another thread filled it first (`EEXIST`).
    There = 1,
    /// Anything else: the waiting processor was not woken.
    Other = 2,
    /// The call must be made again (`EAGAIN`): the mapping was changing, or it filled only part.
    Again = 3,
}

/// `hvFilled` (proved `otherFillNeverGoesOn`): whether the machine may go on after a fill call.
#[must_use]
pub fn filled(answer: Fill) -> bool {
    hologram_hv_policy::hv_filled::run(answer as u64)
}

/// `hvAppend` (proved `appendOnlyWhenAloneAndKnown`): whether a record may be appended to the
/// pack: only by the program that holds the store's writer lock (`locked`), and only when the
/// pack's length is the end this store knows (`same`), so no record lands where another wrote.
#[must_use]
pub fn append(locked: bool, same: bool) -> bool {
    hologram_hv_policy::hv_append::run(u64::from(locked), u64::from(same))
}

/// `hvAgain` (proved `againIsNeverFilled`): whether a fill call is made again.
#[must_use]
pub fn again(answer: Fill) -> bool {
    hologram_hv_policy::hv_again::run(answer as u64)
}

/// `hvRelease` (proved `blankOnlyWhenNothingRuns`): whether a page that cannot be had may be
/// given blank, only to free our own threads waiting on it: once the machine is stopped and no
/// processor of it runs, so no guest step can see it.
#[must_use]
pub fn release(halted: bool, running: u32) -> bool {
    hologram_hv_policy::hv_release::run(u64::from(halted), u64::from(running))
}

/// `hvPhase`'s answer: what one processor does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// No pause is asked: run.
    Run,
    /// A pause is asked and not everything has stopped: stay stopped, read nothing.
    Stop,
    /// Every processor has stopped and the devices have ended: read the state.
    Save,
}

/// `hvPhase` (proved `saveOnlyWhenAllStopped`, `runOnlyUnasked`): a processor's step, given
/// whether a pause is asked, how many of the machine's `vcpus` have stopped, and whether the
/// device threads have ended. Nothing runs once the first state is read.
#[must_use]
pub fn phase(asked: bool, stopped: u32, vcpus: u32, ended: bool) -> Phase {
    match hologram_hv_policy::hv_phase::run(
        u64::from(asked),
        u64::from(stopped),
        u64::from(vcpus),
        u64::from(ended),
    ) {
        0 => Phase::Run,
        2 => Phase::Save,
        _ => Phase::Stop,
    }
}

/// What lies after a damaged pack record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum After {
    /// It ends exactly where the pack ends.
    AtEnd = 0,
    /// The record after it is whole and is what its name says.
    Good = 1,
    /// Neither can be shown.
    Unknown = 2,
}

/// `hvRecord`'s answer for one record of a pack being opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Record {
    /// Whole and what its name says.
    Good,
    /// Its bytes are not their name, but the pack goes on soundly after it: read past it. Its
    /// piece is not listed, so only a machine that needs it is refused, by name.
    Skip,
    /// It runs past the pack's end and nothing before it was damaged: a sleep cut short. It is
    /// kept aside before the pack is set to end before it.
    Tail,
    /// Nothing after it can be read: the store is refused and its files stay as they are.
    Unreadable,
}

/// `hvRecord` (proved `tailNeverAfterDamage`, `tailOnlyWhenNothingFollows`,
/// `goodOnlyWhenItMatches`, `skipOnlyWithSoundGround`): what one record of a pack leads to, given
/// whether its whole body was read, whether the bytes are its name, what lies after it, whether
/// a damaged record was met before it, and, for one that runs past the end, whether it was shown
/// that no whole record that is its name starts after it (`alone`).
#[must_use]
pub fn record(read: bool, matches: bool, after: After, damaged: bool, alone: bool) -> Record {
    match hologram_hv_policy::hv_record::run(
        u64::from(read),
        u64::from(matches),
        after as u64,
        u64::from(damaged),
        u64::from(alone),
    ) {
        0 => Record::Good,
        1 => Record::Skip,
        2 => Record::Tail,
        _ => Record::Unreadable,
    }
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
            assert_eq!(
                answer(Window::Other, State::Awake, c, true),
                Answer::NoGrant
            );
            assert!(!granted(Window::Other, c));
            assert!(granted(Window::Own, c));
            // A sleeping machine answers every call.
            assert!(
                matches!(
                    answer(Window::Own, State::Asleep, c, true),
                    Answer::Allow | Answer::WakeFirst
                ),
                "{c:?}"
            );
        }
        assert_eq!(
            answer(Window::Own, State::Asleep, Run, true),
            Answer::WakeFirst
        );
        assert_eq!(
            answer(Window::Own, State::Asleep, Files, true),
            Answer::Allow
        );
        assert_eq!(answer(Window::Own, State::Awake, Run, true), Answer::Allow);
        assert_eq!(answer(Window::Own, State::Waking, Run, true), Answer::Busy);
        assert_eq!(
            answer(Window::Own, State::Sleeping, Files, true),
            Answer::Busy
        );
        assert_eq!(
            answer(Window::Own, State::Waking, Console, true),
            Answer::Allow
        );
        assert_eq!(Answer::Busy.code(), Some("machine.busy"));
        for c in [Look, Input, Forward, Screen] {
            assert_eq!(
                answer(Window::Own, State::Asleep, c, true),
                Answer::WakeFirst
            );
            assert_eq!(answer(Window::Own, State::Awake, c, true), Answer::Allow);
            assert_eq!(answer(Window::Own, State::Waking, c, true), Answer::Busy);
        }
        assert!(screen(1920, 1080) && screen(7680, 4320) && screen(320, 200));
        assert!(!screen(7681, 4320) && !screen(1920, 4321) && !screen(319, 200) && !screen(0, 0));
        assert!(input(0, 30, 1) && input(1, 32767, 0) && input(2, 272, 1) && input(3, 120, 0));
        assert!(!input(0, 0, 1) && !input(0, 300, 1) && !input(1, 32768, 0) && !input(2, 30, 1));
        assert!(!input(4, 1, 1) && !input(3, 12001, 0) && !input(0, 30, 2));
        // Sixteen reports of a key at once, then one for every two milliseconds.
        assert_eq!(keys(false, 0, 0, 2), Some(2));
        assert_eq!(keys(false, 30, 0, 2), Some(32));
        assert_eq!(keys(false, 32, 1, 2), None);
        assert_eq!(keys(false, 32, 2, 2), Some(32));
        assert_eq!(keys(true, 32, 1, 3), Some(32));
        assert_eq!(forward(22, 0), Ok(()));
        assert_eq!(forward(22, 2222), Ok(()));
        assert_eq!(forward(0, 2222), Err(NoForward::GuestPort));
        assert_eq!(forward(22, 22), Err(NoForward::HostPort));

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
        for p in ["2606:4700::1111", "2001:200::1"] {
            assert_eq!(egress(p.parse().unwrap(), 443, true), Ok(()), "{p}");
        }
        for p in [
            "::1",
            "fe80::1",
            "fd00::1",
            "2001::1",
            "2001:1::1",
            "2001:1ff::1",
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

    /// The GPU is used exactly when the window is ours, a GPU is present and the renderer started.
    #[test]
    fn a_guest_draws_with_the_gpu_only_when_all_three_hold() {
        for window in [Window::Own, Window::Other] {
            for present in [false, true] {
                for renderer in [false, true] {
                    let want = window == Window::Own && present && renderer;
                    assert_eq!(gpu(window, present, renderer), want);
                }
            }
        }
    }

    /// The new words answer as their theorems say, on every case the host can ask.
    /// The model's numbers go out and come back as the same answer; `hvOff` changes "wake first" alone.
    #[test]
    fn an_answer_is_its_number() {
        for n in 0..7 {
            let a = Answer::from_word(n);
            assert_eq!(a as u64, n);
            let off = if a == Answer::WakeFirst {
                Answer::SwitchedOff
            } else {
                a
            };
            assert_eq!((super::off(false, a), super::off(true, a)), (a, off));
        }
    }

    /// A number no rule gives is named as the safe answer of its point in the model's list, `Points.lex.tex`.
    #[test]
    fn a_number_outside_its_row_is_named_as_the_safe_answer() {
        use hologram_hv_policy::hv_settled::run as settled;
        for n in 0..1000 {
            for call in [18, 19] {
                // `hvOff` alone answers "switched off" (6); both rules are named by the same code.
                if call == 19 || n != 6 {
                    let want = Answer::from_word(settled(call, n));
                    assert_eq!(Answer::from_word(n), want, "point {call}, {n}");
                }
            }
            assert_eq!(State::from_word(n), State::from_word(settled(20, n)), "{n}");
            for egress in [21, 22] {
                let want = egress_answer(settled(egress, n));
                assert_eq!(egress_answer(n), want, "point {egress}, {n}");
            }
        }
    }

    #[test]
    fn pages_fills_phases_records_and_a_halted_guest() {
        for named in [false, true] {
            for read in [false, true] {
                for matches in [false, true] {
                    let p = page(named, read, matches);
                    assert_eq!(p == Page::Fill, named && read && matches);
                    assert_eq!(p == Page::Zero, !named);
                }
            }
        }
        assert!(filled(Fill::Done) && filled(Fill::There) && !filled(Fill::Other));
        assert_eq!(phase(false, 0, 4, false), Phase::Run);
        assert_eq!(phase(true, 3, 4, true), Phase::Stop);
        assert_eq!(phase(true, 4, 4, false), Phase::Stop);
        assert_eq!(phase(true, 4, 4, true), Phase::Save);
        assert_eq!(phase(true, 0, 0, true), Phase::Stop);
        assert_eq!(
            record(true, true, After::Unknown, true, false),
            Record::Good
        );
        assert_eq!(
            record(false, false, After::AtEnd, false, true),
            Record::Tail
        );
        assert_eq!(
            record(false, false, After::AtEnd, false, false),
            Record::Unreadable
        );
        assert_eq!(
            record(false, false, After::AtEnd, true, true),
            Record::Unreadable
        );
        assert_eq!(record(true, false, After::Good, false, false), Record::Skip);
        assert_eq!(
            record(true, false, After::AtEnd, false, false),
            Record::Skip
        );
        assert_eq!(
            record(true, false, After::Unknown, false, false),
            Record::Unreadable
        );
        // A machine without our helper: it runs, sleeps and wakes, and refuses only what the helper does.
        assert_eq!(started(true, false, true), Event::Nothing);
        assert_eq!(started(true, true, true), Event::Ready);
        assert_eq!(started(false, false, false), Event::Nothing);
        assert_eq!(started(false, false, true), Event::Running);
        for (from, event, to) in [
            (State::Waking, Event::Running, State::Running),
            (State::Running, Event::Sleep, State::SleepingAlone),
            (State::SleepingAlone, Event::Slept, State::Asleep),
            (State::SleepingAlone, Event::Failed, State::Running),
            (State::Running, Event::Halted, State::Asleep),
        ] {
            assert_eq!(next(from, event), to);
        }
        for c in Call::ALL {
            let a = answer(Window::Own, State::Running, c, false);
            let needs = matches!(c, Call::Run | Call::Files);
            assert_eq!(a == Answer::NoHelper, needs, "{c:?}");
            assert_eq!(a.code(), needs.then_some("machine.helper"));
            if needs {
                // Sentence 7, and no step offered with it.
                let n = crate::MachineError::Refused(a).number();
                assert_eq!(n, 7);
                assert_eq!(hologram_hv_policy::hv_say::run(n, 0, 0), 7);
                assert_eq!(hologram_hv_policy::hv_say_step::run(7, 0), 0);
            }
        }
        assert_eq!(next(State::Awake, Event::Halted), State::Asleep);
        assert_eq!(next(State::Asleep, Event::Halted), State::Asleep);
    }
}
