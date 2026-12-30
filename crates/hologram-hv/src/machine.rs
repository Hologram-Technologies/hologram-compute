//! The face every backend shows: boot or wake, run, type, read the console, read and write
//! `/workspace`, sleep. Every call is first put to the model (`policy::allowed`), and every
//! state change goes through `policy::next`, so a backend cannot run a command on a machine that
//! is not awake or wake one that is.

use std::path::{Path, PathBuf};
use std::time::Duration;

use hologram_space::KappaLabel71;

pub use crate::agent_proto::Output;
use crate::policy::{self, Answer, Call, Event, State, Window};
pub use crate::virtio::gpu::{Frame, Pointer, Rect};
pub use crate::virtio::input::Input;

/// How to run a machine.
#[derive(Clone, Debug)]
pub struct Config {
    /// Guest RAM in MiB.
    pub mem_mib: u64,
    /// Virtual processors.
    pub vcpus: u32,
    /// The κ store directory (pieces, manifests).
    pub store: PathBuf,
    /// A scratch directory for the disk overlay of a machine with no disk folder.
    pub scratch: PathBuf,
    /// The machine's own disk folder: its saved disk (the mark and its list), its overlay while
    /// it runs, and its lock. `None` is a disk that keeps nothing once the machine stops.
    pub disk_dir: Option<PathBuf>,
    /// The machine's last sleep, for a cold start of a disk folder with no mark (one saved before
    /// marks were kept, after a PC restart): its disk opens as that sleep left it. Never given without a disk folder:
    /// the start is then refused when that sleep is not held.
    pub last_sleep: Option<KappaLabel71>,
    /// The machine's own disk image, as the caller's own list names it: a wake compares it with the sleep's, and a
    /// start without the sleep needs it for a disk whose mark names none (`hvImage`). `None` where the caller has none
    /// to name. An engine is given it for a cold start only when that start passes over the machine's sleep; the
    /// disk's next mark then names it.
    pub image: Option<KappaLabel71>,
    /// Our helper is inside: the handle and a cold start take it from the machine's record ([`Base::helper`]). A
    /// sleep wakes only as it slept, with the helper or without (`hvSleepHelper`).
    pub helper: bool,
    /// The caller's own list says that the machine started without its last sleep and has saved its disk since
    /// ([`crate::native::NativeMachine::passed_over`]): it starts from the disk then, and that sleep only gives the
    /// shared folder's files (`hvWayIn`).
    pub passed_over: bool,
    /// Names the guest may reach (and their subdomains); empty means no network at all.
    pub allow: Vec<String>,
    /// Copy the guest's console to standard error as it is written.
    pub echo_console: bool,
    /// Who hears the console as it is written (shared across wakes).
    pub listeners: Listeners,
    /// The screen's size in pixels; `None` is a machine with no screen.
    pub display: Option<(u32, u32)>,
    /// The computer has a GPU and the machine is shown in Hologram's own window: the two facts
    /// `hvGpu` asks of the caller. The third, that the renderer started, is the engine's own.
    /// Where all three hold the guest draws with the GPU; otherwise in software, as without
    /// this. Such a machine does not sleep yet.
    #[cfg(feature = "gpu3d")]
    pub gpu: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mem_mib: 2048,
            vcpus: 4,
            store: PathBuf::from("hvstore"),
            scratch: std::env::temp_dir(),
            disk_dir: None,
            last_sleep: None,
            image: None,
            helper: true,
            passed_over: false,
            allow: Vec::new(),
            echo_console: false,
            listeners: Listeners::default(),
            display: None,
            #[cfg(feature = "gpu3d")]
            gpu: false,
        }
    }
}

/// What a machine is booted from: every input is a κ in the store, except the published disk,
/// whose verified pieces are read in place from `disk_path`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Base {
    /// The kernel's ELF (unpacked once from the pinned `vmlinuz`).
    pub kernel: KappaLabel71,
    /// The initrd: our agent and modules, or the system's own first files, byte for byte.
    pub initrd: KappaLabel71,
    /// The published disk.
    pub disk: KappaLabel71,
    /// Its 1 MiB piece table.
    pub disk_tree: KappaLabel71,
    /// Where the disk's bytes are on this computer. The second form of the record does not hold it: it is empty there
    /// until the caller names the place, so the same system has the same name on every computer.
    pub disk_path: PathBuf,
    /// The system's own kernel command line, for a machine that starts from the system's own files, with no helper of
    /// ours inside; `None` for one that starts with ours.
    pub own_line: Option<String>,
}

/// The longest command line the kernel takes whole on x86-64 (its limit is 2,048 bytes, the closing zero included).
const LINE_LIMIT: u64 = 2047;
/// The word of a second-form record for a kernel entered directly, with no firmware (`hvStart`).
const START_DIRECT: &str = "direct";

impl Base {
    /// Whether our helper is inside: a system that starts from its own files has none.
    #[must_use]
    pub fn helper(&self) -> bool {
        self.own_line.is_none()
    }

    /// The record's form (`hvForm`).
    #[must_use]
    pub fn form(&self) -> u64 {
        let own_line = u64::from(self.own_line.is_some());
        hologram_hv_policy::hv_form::run(own_line, u64::from(self.helper()))
    }

    /// The kernel command line it starts with.
    #[must_use]
    pub fn line(&self) -> &str {
        self.own_line.as_deref().unwrap_or(crate::layout::CMDLINE)
    }

    /// Whether `line` may be a system's own command line (`hvByte`, `hvLine`).
    #[must_use]
    pub fn line_allowed(line: &str) -> bool {
        let not_plain = |b: &u8| !hologram_hv_policy::hv_byte::run(u64::from(*b));
        let odd = line.as_bytes().iter().filter(|b| not_plain(b)).count();
        hologram_hv_policy::hv_line::run(line.len() as u64, LINE_LIMIT, odd as u64)
    }

    /// The base as a small text record (itself stored as a κ).
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        if self.form() == 2 {
            return format!(
                "hologram-hv base 2\nkernel {}\ninitrd {}\ndisk {}\ndisk_tree {}\nstart {START_DIRECT}\nline {}\n",
                self.kernel.as_str(),
                self.initrd.as_str(),
                self.disk.as_str(),
                self.disk_tree.as_str(),
                self.line()
            )
            .into_bytes();
        }
        format!(
            "hologram-hv base 1\nkernel {}\ninitrd {}\ndisk {}\ndisk_tree {}\ndisk_path {}\n",
            self.kernel.as_str(),
            self.initrd.as_str(),
            self.disk.as_str(),
            self.disk_tree.as_str(),
            self.disk_path.display()
        )
        .into_bytes()
    }

    /// The dual of [`Base::encode`]. A second-form record has one spelling only: anything but the bytes `encode` gives
    /// is refused, and so is a start word (`hvStart`) or a command line the rules do not allow.
    #[must_use]
    pub fn decode(b: &[u8]) -> Option<Self> {
        let t = std::str::from_utf8(b).ok()?;
        let mut lines = t.lines();
        let form = match lines.next()? {
            "hologram-hv base 1" => 1,
            "hologram-hv base 2" => 2,
            _ => return None,
        };
        let mut get = |k: &str| -> Option<String> {
            let l = lines.next()?;
            l.strip_prefix(k)?.strip_prefix(' ').map(str::to_string)
        };
        let label = |s: String| KappaLabel71::from_bytes(s.as_bytes()).ok();
        let mut base = Self {
            kernel: label(get("kernel")?)?,
            initrd: label(get("initrd")?)?,
            disk: label(get("disk")?)?,
            disk_tree: label(get("disk_tree")?)?,
            disk_path: PathBuf::new(),
            own_line: None,
        };
        // The start word's number: 0 for a record that has none, 1 for `direct`, 2 for one this engine does not know.
        let word = if form == 1 {
            base.disk_path = PathBuf::from(get("disk_path")?);
            0
        } else {
            let word = if get("start")? == START_DIRECT { 1 } else { 2 };
            base.own_line = Some(get("line").filter(|l| Self::line_allowed(l))?);
            word
        };
        let known = hologram_hv_policy::hv_start::run(form, word) == 1;
        (known && (form == 1 || base.encode() == b)).then_some(base)
    }
}

/// A sleeping machine: its manifest's κ.
pub type Snapshot = KappaLabel71;

/// Measurements a backend reports (each `None` where it does not apply).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Pages named in the manifest.
    pub pages_named: u64,
    /// Pages hashed at this sleep (written since the last wake).
    pub pages_hashed: u64,
    /// Disk blocks hashed at this sleep.
    pub blocks_hashed: u64,
    /// Piece bytes written to the store at this sleep.
    pub bytes_written: u64,
    /// The manifest's own bytes.
    pub manifest_bytes: u64,
    /// Piece bytes read from the store since wake (pages and disk blocks).
    pub bytes_read: u64,
    /// Pages fetched on first touch since wake.
    pub pages_fetched: u64,
    /// Base disk bytes read (and verified) since boot or wake.
    pub base_bytes_read: u64,
}

/// What a wake did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Woke {
    /// Restored from a snapshot (rather than booted cold, or already awake).
    pub restored: bool,
    /// Milliseconds until the guest agent answered.
    pub ms: u64,
}

/// What a sleep did.
#[derive(Clone, Debug)]
pub struct Slept {
    /// The machine's κ label.
    pub label: Snapshot,
    /// Milliseconds the sleep took (0 when the machine was already asleep).
    pub ms: u64,
    /// What it cost.
    pub stats: Stats,
}

/// One entry of a `/workspace` directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Its name within the directory.
    pub name: String,
    /// Whether it is a directory.
    pub dir: bool,
    /// Its size in bytes (0 for a directory).
    pub bytes: u64,
}

/// A console listener: called with the bytes as the guest writes them.
pub type Listener = Box<dyn Fn(&[u8]) + Send + Sync>;

/// The console's listeners, shared by a machine across its wakes.
#[derive(Clone, Default)]
pub struct Listeners(std::sync::Arc<std::sync::Mutex<ListenerTable>>);

/// The last id given, and the listeners by id.
type ListenerTable = (u64, Vec<(u64, Listener)>);

impl std::fmt::Debug for Listeners {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.0.lock().map(|g| g.1.len()).unwrap_or(0);
        write!(f, "Listeners({n})")
    }
}

impl Listeners {
    /// Add a listener; returns its id.
    pub fn add(&self, l: Listener) -> u64 {
        self.0.lock().map_or(0, |mut g| {
            g.0 += 1;
            let id = g.0;
            g.1.push((id, l));
            id
        })
    }
    /// Remove listener `id`.
    pub fn remove(&self, id: u64) {
        if let Ok(mut g) = self.0.lock() {
            g.1.retain(|(i, _)| *i != id);
        }
    }
    /// Hand `bytes` to every listener.
    pub fn call(&self, bytes: &[u8]) {
        if let Ok(g) = self.0.lock() {
            for (_, l) in &g.1 {
                l(bytes);
            }
        }
    }
}

/// Why a call failed.
#[derive(Debug)]
pub enum MachineError {
    /// The model refuses this call (see [`MachineError::code`]).
    Refused(Answer),
    /// The hypervisor is not available here.
    NoHypervisor(String),
    /// A boot input is wrong.
    Boot(String),
    /// The store failed or lacks a piece.
    Store(String),
    /// The hypervisor or the host failed.
    Host(String),
    /// The guest agent did not answer.
    Agent(String),
    /// The model refuses what the call carries: a screen size, an input event or a port
    /// outside what the machine offers.
    Outside(&'static str),
    /// The disk refuses by name (HCI-117 to HCI-123).
    Disk(crate::disk::Refusal),
    /// The same, after Linux had run in this start.
    Stopped(crate::disk::Refusal),
}

impl From<crate::disk::DiskError> for MachineError {
    fn from(e: crate::disk::DiskError) -> Self {
        match e {
            crate::disk::DiskError::Refused(r) => Self::Disk(r),
            // Its own name: `disk.wake` would read as a disk changed since, which starts cold.
            crate::disk::DiskError::OtherImage => Self::Disk(crate::disk::Refusal::SleepImage),
            crate::disk::DiskError::Missing(_) => Self::Disk(crate::disk::Refusal::Missing),
            e => Self::Store(format!("disk: {e:?}")),
        }
    }
}

impl MachineError {
    /// The error's name on the page: `machine.grant`, `machine.busy`, `machine.call` for the
    /// model's refusals, the disk's own name (`disk.mark`, …) for its refusals, `machine.failed`
    /// for anything else.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Refused(a) => a.code().unwrap_or("machine.failed"),
            Self::Outside(_) => "machine.call",
            Self::Disk(r) | Self::Stopped(r) => crate::disk::refusal_name(*r as u8),
            _ => "machine.failed",
        }
    }

    /// The number of [`MachineError::code`] in the table of `hvSay` and `hvStartWithout`; 0 for a name the table does
    /// not hold.
    #[must_use]
    pub fn number(&self) -> u64 {
        match self.code() {
            "machine.grant" => 1,
            "machine.busy" => 2,
            "machine.helper" => 7,
            "disk.missing" => 8,
            "disk.mark" => 9,
            "disk.unsaved" => 10,
            "sleep.image" => 11,
            "sleep.lost" => 12,
            "sleep.part" => 13,
            "sleep.read" => 15,
            "disk.block" => 17,
            "disk.newer" => 19,
            "sleep.processor" => 23,
            "sleep.newer" => 24,
            _ => 0,
        }
    }
}

impl std::fmt::Display for MachineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {self:?}", self.code())
    }
}

impl std::error::Error for MachineError {}

/// The lifecycle, held to the model.
#[derive(Debug, Clone, Copy)]
pub struct Lifecycle {
    state: State,
    helper: bool,
}

impl Lifecycle {
    /// An asleep machine; `helper`: our helper is inside.
    #[must_use]
    pub fn new(helper: bool) -> Self {
        Self {
            state: State::Asleep,
            helper,
        }
    }
    /// The current state.
    #[must_use]
    pub fn state(self) -> State {
        self.state
    }
    /// The model's answer to `call` from `window` now; a refusal is an error.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`].
    pub fn check(self, window: Window, call: Call) -> Result<Answer, MachineError> {
        let a = policy::answer(window, self.state, call, self.helper);
        match a.code() {
            None => Ok(a),
            Some(_) => Err(MachineError::Refused(a)),
        }
    }
    /// Move by `event`, as the model says.
    pub fn on(&mut self, event: Event) {
        self.state = policy::next(self.state, event);
    }
}

/// A machine, whatever runs it: the commands the desktop app's `machine` plugin exposes, one to
/// one. Every call names the window making it and is first put to the model; a sleeping machine
/// answers every call (files without waking, run and type after a wake).
pub trait Machine {
    /// Where it is in its lifecycle.
    fn state(&self) -> State;
    /// Wake: restore `from` (or the machine's own last sleep), else boot cold.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn wake(&mut self, window: Window, from: Option<Snapshot>) -> Result<Woke, MachineError>;
    /// Run `command` with `/bin/sh -c` in `cwd` (home when empty).
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn run(
        &mut self,
        window: Window,
        command: &str,
        cwd: &str,
        timeout: Duration,
    ) -> Result<Output, MachineError>;
    /// A way to run commands that needs no hold on this machine, so several run side by side
    /// ([`crate::agent_proto::Commands`]). It is asked for as [`Machine::run`] is, through the
    /// same checks, and wakes the machine the same way. `None` where the machine has none; then
    /// [`Machine::run`] is the way.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn commands(
        &mut self,
        window: Window,
    ) -> Result<Option<crate::agent_proto::Commands>, MachineError> {
        let _ = window;
        Ok(None)
    }
    /// Type into the serial console.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn type_keys(&mut self, window: Window, bytes: &[u8]) -> Result<(), MachineError>;
    /// The console's recent output.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`] for another window.
    fn console(&self, window: Window) -> Result<Vec<u8>, MachineError>;
    /// Call `listener` with the console's bytes as they are written; returns its id.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`] for another window.
    fn listen(&self, window: Window, listener: Listener) -> Result<u64, MachineError>;
    /// Stop calling the listener `id`.
    fn unlisten(&self, id: u64);
    /// A file of `/workspace`.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn read_file(&mut self, window: Window, path: &str) -> Result<Option<Vec<u8>>, MachineError>;
    /// The entries of a `/workspace` directory (`""` is its root); `None` when there is none.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn list_files(
        &mut self,
        window: Window,
        path: &str,
    ) -> Result<Option<Vec<Entry>>, MachineError>;
    /// Remove a file or an empty directory of `/workspace`; returns whether it was there.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn remove_file(&mut self, window: Window, path: &str) -> Result<bool, MachineError>;
    /// Write a file of `/workspace`.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn write_file(&mut self, window: Window, path: &str, data: &[u8]) -> Result<(), MachineError>;
    /// Sleep: every page and block written since wake named, the manifest stored.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn sleep(&mut self, window: Window) -> Result<Slept, MachineError>;
    /// Power off, keeping nothing since the last sleep.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`].
    fn stop(&mut self, window: Window) -> Result<(), MachineError>;
    /// The screen: the rectangles that changed since this window last looked, and their pixels
    /// (`whole`: all of it). A machine with no screen returns a frame of no size.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn look(&mut self, _window: Window, _whole: bool) -> Result<Frame, MachineError> {
        Err(MachineError::Host("this backend has no screen".into()))
    }
    /// [`Machine::look`] with the changed tiles written into `out`, a buffer the caller keeps
    /// and hands to every look, so the machine allocates nothing for one; the frame returned
    /// has no rectangles and no pixels. The layout is that of
    /// `hologram_hv::virtio::gpu::Display::look_tiles`.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn look_tiles(
        &mut self,
        _window: Window,
        _whole: bool,
        _out: &mut Vec<u8>,
    ) -> Result<Frame, MachineError> {
        Err(MachineError::Host("this backend has no screen".into()))
    }
    /// The pointer's image, 64 by 64 pixels of B8G8R8A8 (see [`Frame::pointer`]).
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn pointer_image(&mut self, _window: Window) -> Result<Vec<u8>, MachineError> {
        Err(MachineError::Host("this backend has no screen".into()))
    }
    /// Set the screen's size; the guest lays itself out again.
    ///
    /// # Errors
    ///
    /// [`MachineError`]; [`MachineError::Outside`] for a size the model does not offer.
    fn screen(&mut self, _window: Window, _width: u32, _height: u32) -> Result<(), MachineError> {
        Err(MachineError::Host("this backend has no screen".into()))
    }
    /// Deliver a key, pointer or wheel event now.
    ///
    /// # Errors
    ///
    /// [`MachineError`]; [`MachineError::Outside`] for an event the model does not deliver.
    fn input(&mut self, _window: Window, _input: Input) -> Result<(), MachineError> {
        Err(MachineError::Host("this backend has no keyboard".into()))
    }
    /// Forward `127.0.0.1:host_port` (0: any free port) to the guest's `guest_port`; returns
    /// the host port. Nothing is forwarded until this is called, and a forward ends with the
    /// machine's sleep.
    ///
    /// # Errors
    ///
    /// [`MachineError`]; [`MachineError::Outside`] for ports the model refuses.
    fn forward(
        &mut self,
        _window: Window,
        _guest_port: u16,
        _host_port: u16,
    ) -> Result<u16, MachineError> {
        Err(MachineError::Host("this backend forwards no ports".into()))
    }
    /// Stop forwarding `host_port`; returns whether it was forwarded.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn unforward(&mut self, _window: Window, _host_port: u16) -> Result<bool, MachineError> {
        Err(MachineError::Host("this backend forwards no ports".into()))
    }
}

/// What a hypervisor backend gives the handle ([`crate::native::NativeMachine`]): a running
/// machine, booted cold or woken from a snapshot. The handle asks the model before each call;
/// an engine only carries the call out.
pub trait Engine: Sized {
    /// Boot `base` cold.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn boot(cfg: Config, base: &Base) -> Result<Self, MachineError>;
    /// Wake the machine named by `snapshot`; its base disk's bytes are at `disk_path`.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn wake(cfg: Config, snapshot: &Snapshot, disk_path: &Path) -> Result<Self, MachineError>;
    /// Run `cmd` in `cwd` through the guest agent.
    ///
    /// # Errors
    ///
    /// [`MachineError::Agent`] when the agent does not answer.
    fn run_cmd(&mut self, cmd: &str, cwd: &str, timeout: Duration) -> Result<Output, MachineError>;
    /// Commands through the guest agent that need no hold on the machine (see
    /// [`crate::agent_proto::Commands`]); `None` where the engine has none.
    fn commands(&self) -> Option<crate::agent_proto::Commands> {
        None
    }
    /// Type into the serial console.
    fn type_bytes(&self, bytes: &[u8]);
    /// The console's recent output.
    fn console_tail(&self) -> Vec<u8>;
    /// The workspace.
    fn workspace(&self) -> crate::virtio::fs::Workspace;
    /// Replace the workspace with one saved in the emulator's encoding.
    fn adopt_workspace(&self, saved: &[u8]);
    /// Sleep now.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    fn sleep_now(&mut self) -> Result<(Snapshot, Stats), MachineError>;
    /// Power off now, keeping nothing.
    fn power_off(&mut self);
    /// Why the guest has stopped by itself (powered off, reset, or a fault it cannot go on
    /// from), or `None` while it runs. Its machine answers as `hvNext` says after `Halted`.
    fn halted(&self) -> Option<String>;
    /// The refusal that stopped the running guest: a page of its sleep that could not be had. `None` for any other
    /// stop, and for an engine that checks every page before the guest runs.
    fn refused(&self) -> Option<crate::disk::Refusal> {
        None
    }
    /// Whether this machine's devices were ended for a sleep, so that it cannot run on although
    /// its guest did not stop by itself.
    fn ended(&self) -> bool;
    /// The screen's host side.
    fn display(&self) -> crate::virtio::gpu::Display;
    /// The rectangles of the screen that changed since the last look (`whole`: all of it).
    fn look(&self, whole: bool) -> Frame;
    /// [`Engine::look`] with the changed tiles written into `out` (see [`Machine::look_tiles`]).
    fn look_tiles(&self, whole: bool, out: &mut Vec<u8>) -> Frame;
    /// Offer the guest a screen of another size.
    fn resize(&self, width: u32, height: u32);
    /// Deliver `input` now; `false` when the guest is taking none.
    fn send_input(&self, input: Input) -> bool;
    /// How many of the guest's requests to make its disk permanent were done, and for how many
    /// milliseconds it has not used its disk ([`crate::virtio::blk::Seen::look`]).
    fn disk_seen(&self) -> (u64, u64);
    /// The ports forwarded to the guest.
    fn forwards(&self) -> crate::virtio::net::Forwards;
}

/// One named page of RAM: its number, its digest, and where its bytes are in the pack.
pub(crate) type Named = (u64, [u8; 32], u64);

/// Name the pages `pages` of a machine being slept, by both engines: each is read (`read`, `false`
/// when it can't be), hashed, and kept (`put`, `None` when it can't be) unless its name is
/// unchanged; an all-zero page has no name. `names` then holds these beside the old names of the
/// pages not looked at. Both lists ascend by page.
///
/// Every page is named or none is: a page not read, not kept, or whose thread died refuses the
/// whole, and `names` stays as it was. An old name kept for a changed page would wake as old
/// memory.
///
/// # Errors
///
/// [`MachineError::Store`].
#[cfg(any(windows, all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) fn name_pages(
    names: &mut std::sync::Arc<Vec<Named>>,
    pages: &[u64],
    read: impl Fn(u64, &mut [u8; crate::layout::PAGE as usize]) -> bool + Sync,
    put: impl Fn(&[u8; 32], &[u8]) -> Option<u64> + Sync,
) -> Result<(), MachineError> {
    use crate::kappa;
    use crate::layout::PAGE;
    type Looked = (u64, Option<([u8; 32], u64)>);
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    let chunk = pages.len().div_ceil(threads).max(1);
    let old: &[Named] = names;
    let (read, put) = (&read, &put);
    let refused = |why: &str| MachineError::Store(why.into());
    let results: Vec<Result<Vec<Looked>, MachineError>> = std::thread::scope(|sc| {
        let hs: Vec<_> = pages
            .chunks(chunk)
            .map(|part| {
                sc.spawn(move || {
                    let mut buf = Box::new([0u8; PAGE as usize]);
                    part.iter()
                        .map(|&i| {
                            if !read(i, &mut buf) {
                                return Err(refused("a page could not be read"));
                            }
                            if kappa::is_zero(&buf[..]) {
                                return Ok((i, None));
                            }
                            let d = kappa::digest(&buf[..]);
                            // Unchanged since it was named: nothing to store.
                            if let Ok(k) = old.binary_search_by_key(&i, |n| n.0) {
                                if old[k].1 == d {
                                    return Ok((i, Some((d, old[k].2))));
                                }
                            }
                            match put(&d, &buf[..]) {
                                Some(off) => Ok((i, Some((d, off)))),
                                None => Err(refused("a page could not be stored")),
                            }
                        })
                        .collect()
                })
            })
            .collect();
        // Every thread is joined before any answer is read: one left unjoined would pass its
        // panic on.
        hs.into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(refused("a page was not looked at")))
            })
            .collect()
    });
    let results: Vec<Vec<Looked>> = results.into_iter().collect::<Result<_, _>>()?;
    // Merge: the old names of pages not looked at, and the new name (or none) of each page
    // that was. Both lists ascend.
    let new: Vec<Looked> = results.into_iter().flatten().collect();
    let mut merged = Vec::with_capacity(old.len() + new.len() / 2);
    let (mut i, mut j) = (0, 0);
    while i < old.len() || j < new.len() {
        if j < new.len() && (i >= old.len() || new[j].0 <= old[i].0) {
            if i < old.len() && old[i].0 == new[j].0 {
                i += 1;
            }
            if let Some((d, o)) = new[j].1 {
                merged.push((new[j].0, d, o));
            }
            j += 1;
        } else {
            merged.push(old[i]);
            i += 1;
        }
    }
    *names = std::sync::Arc::new(merged);
    Ok(())
}

#[cfg(all(test, any(windows, all(target_os = "linux", target_arch = "x86_64"))))]
mod tests {
    use super::*;
    use crate::kappa;
    use crate::layout::PAGE;
    use std::sync::Arc;

    /// Page `i` full of `byte`.
    fn page(byte: u8) -> [u8; PAGE as usize] {
        [byte; PAGE as usize]
    }

    /// A machine slept once: pages 0 to 3 and 9 named, each full of its number plus one.
    fn slept() -> Arc<Vec<Named>> {
        Arc::new(
            [0u64, 1, 2, 3, 9]
                .iter()
                .map(|&i| (i, kappa::digest(&page(i as u8 + 1)), 100 + i))
                .collect(),
        )
    }

    /// Where a test's store keeps a page: told from its bytes, past every old place.
    fn kept(_: &[u8; 32], bytes: &[u8]) -> Option<u64> {
        Some(1000 + u64::from(bytes[0]))
    }

    /// What `names` says of each page: its number, its digest's first four bytes, its place.
    fn said(names: &[Named]) -> Vec<(u64, String, u64)> {
        names
            .iter()
            .map(|(i, d, o)| (*i, d[..4].iter().map(|b| format!("{b:02x}")).collect(), *o))
            .collect()
    }

    /// (1) A hashing thread that dies refuses the sleep: its page's old name is not kept.
    #[test]
    fn a_page_whose_thread_died_refuses_the_sleep() {
        let mut names = slept();
        let read = |i: u64, b: &mut [u8; PAGE as usize]| {
            assert!(i != 1, "planted: the thread dies at page 1");
            *b = page(50);
            true
        };
        let r = name_pages(&mut names, &[0, 1, 2], read, kept);
        assert!(r.is_err(), "slept with {:?}", said(&names));
        assert_eq!(names, slept(), "the old names stand");
    }

    /// (2) A page that can't be read refuses the sleep: it is not taken for a blank one.
    #[test]
    fn a_page_that_cannot_be_read_refuses_the_sleep() {
        let mut names = slept();
        let read = |i: u64, b: &mut [u8; PAGE as usize]| {
            *b = page(50);
            i != 1
        };
        let r = name_pages(&mut names, &[0, 1, 2], read, kept);
        assert!(r.is_err(), "slept with {:?}", said(&names));
        assert_eq!(names, slept(), "the old names stand");
    }

    /// (3) A page the store refuses leaves every name as it was.
    #[test]
    fn a_page_that_cannot_be_kept_leaves_the_names_as_they_were() {
        let mut names = slept();
        let read = |i: u64, b: &mut [u8; PAGE as usize]| {
            *b = page(50 + i as u8);
            true
        };
        let put = |d: &[u8; 32], b: &[u8]| if b[0] == 51 { None } else { kept(d, b) };
        assert!(name_pages(&mut names, &[0, 1, 2], read, put).is_err());
        assert_eq!(names, slept(), "the old names stand");
    }

    /// (4) Page 0 unchanged, 1 changed, 2 now blank, 3 and 9 not looked at, 5 new, 6 new and
    /// blank, 12 new: the names are those the code gave before it was one function.
    #[test]
    fn the_names_are_those_given_before() {
        let mut names = slept();
        let read = |i: u64, b: &mut [u8; PAGE as usize]| {
            *b = page([1, 50, 0, 0, 0, 55, 0, 0, 0, 0, 0, 0, 62][i as usize]);
            true
        };
        let put = |d: &[u8; 32], b: &[u8]| {
            assert!(b[0] != 1, "an unchanged page is not stored again");
            kept(d, b)
        };
        name_pages(&mut names, &[0, 1, 2, 5, 6, 12], read, put).unwrap();
        let want = [
            (0, "ed6fa966", 100),
            (1, "1efb5d91", 1050),
            (3, "c1bf71b6", 103),
            (5, "0bd6b64b", 1055),
            (9, "a347c950", 109),
            (12, "c66481a7", 1062),
        ];
        assert_eq!(
            said(&names),
            want.map(|(i, d, o): (u64, &str, u64)| (i, d.to_string(), o))
        );
    }
}
