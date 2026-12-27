//! The machine as the desktop app holds it: asleep or awake, the same handle, whichever
//! hypervisor carries it ([`Engine`]).
//!
//! [`NativeMachine`] owns the lifecycle and answers every call through the model. While asleep
//! it answers files from the workspace it kept at sleep (or read from the manifest), and wakes
//! the machine first for run and type, so a call to a sleeping machine is never refused. Console
//! listeners and the workspace outlive each wake.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use hologram_emulator::emulator::ninep::{self, Fs9p};
use hologram_space::KappaStore;

use crate::base::{store_err, workspace_of};
use crate::disk::Refusal;
use crate::kappa::Manifest;
use crate::machine::{
    Base, Config, Engine, Entry, Frame, Input, Lifecycle, Listener, Machine, MachineError, Output,
    Slept, Snapshot, Woke,
};
use crate::pack::PackStore;
use crate::policy;
use crate::policy::{Answer, Call, Event, State, Window};

/// The handle (see the module).
pub struct NativeMachine<E: Engine> {
    cfg: Config,
    base: Base,
    life: Lifecycle,
    running: Option<E>,
    /// The machine's last sleep.
    label: Option<Snapshot>,
    /// The workspace while asleep, in the emulator's encoding, and whether it changed since.
    asleep_ws: Option<Vec<u8>>,
    asleep_ws_dirty: bool,
    /// Why the running machine was started fresh though it had slept, or `None` when it was not.
    pub fresh: Option<&'static str>,
    /// Whether Linux answered, before the last sleep, that its files are written to its disk. On a Linux host this is
    /// not shown to be so: there the thread that saves the disk may not be allowed to open its files.
    pub written_out: bool,
}

impl<E: Engine> NativeMachine<E> {
    /// An asleep machine of `base`; its first wake boots cold unless given a snapshot.
    #[must_use]
    pub fn new(cfg: Config, base: Base) -> Self {
        Self {
            cfg,
            base,
            life: Lifecycle::default(),
            running: None,
            label: None,
            asleep_ws: None,
            asleep_ws_dirty: false,
            fresh: None,
            written_out: false,
        }
    }

    /// An asleep machine whose last sleep is `label` (a published snapshot or its own).
    #[must_use]
    pub fn from_snapshot(cfg: Config, base: Base, label: Snapshot) -> Self {
        Self {
            label: Some(label),
            ..Self::new(cfg, base)
        }
    }

    /// The running machine, for measurement.
    #[must_use]
    pub fn running(&self) -> Option<&E> {
        self.running.as_ref()
    }

    fn disk_path(&self) -> PathBuf {
        self.base.disk_path.clone()
    }

    fn awake(&mut self) -> Result<&mut E, MachineError> {
        self.running
            .as_mut()
            .ok_or_else(|| MachineError::Host("not running".into()))
    }

    fn asleep_workspace(&mut self) -> Result<Fs9p, MachineError> {
        if self.asleep_ws.is_none() {
            self.asleep_ws = Some(match &self.label {
                Some(l) => workspace_of(&self.cfg.store, l)?,
                None => {
                    let mut v = Vec::new();
                    Fs9p::new().snapshot_into(&mut v);
                    v
                }
            });
        }
        ninep::from_snapshot(self.asleep_ws.as_deref().unwrap_or_default())
            .ok_or_else(|| MachineError::Store("workspace".into()))
    }
}

impl<E: Engine> NativeMachine<E> {
    /// Lets go of a running machine that can no longer run, keeping its files: its workspace
    /// becomes the asleep one, which the next wake adopts, and the life model is told
    /// (`hvNext` after `Halted`).
    fn let_go(&mut self, mut m: E) {
        let mut ws = Vec::new();
        if let Ok(w) = m.workspace().lock() {
            w.snapshot_into(&mut ws);
        }
        m.power_off();
        self.asleep_ws = Some(ws);
        self.asleep_ws_dirty = true;
        self.life.on(Event::Halted);
    }

    /// Every call that needs the machine asks here first, the one place a guest that stopped by
    /// itself is found and let go, so no call goes on to it as if it were awake.
    fn check(&mut self, window: Window, call: Call) -> Result<Answer, MachineError> {
        if let Some(m) = self.running.take() {
            match m.halted() {
                Some(_) => self.let_go(m),
                None => self.running = Some(m),
            }
        }
        self.life.check(window, call)
    }

    /// Change the workspace: the running machine's, or (asleep) the one kept at sleep, which the
    /// next wake adopts.
    fn with_workspace_mut(&mut self, f: impl FnOnce(&mut Fs9p)) -> Result<(), MachineError> {
        if let Some(m) = &self.running {
            if let Ok(mut w) = m.workspace().lock() {
                f(&mut w);
            }
            return Ok(());
        }
        let mut fs = self.asleep_workspace()?;
        f(&mut fs);
        let mut v = Vec::new();
        fs.snapshot_into(&mut v);
        self.asleep_ws = Some(v);
        self.asleep_ws_dirty = true;
        Ok(())
    }
}

/// How long a wake waits for the guest to take the time of day.
const CLOCK_LIMIT: Duration = Duration::from_secs(5);

/// How long a sleep waits for the guest to write its files to its disk.
const SYNC_LIMIT: Duration = Duration::from_secs(30);

/// The guest's command that sets its time of day to `unix` seconds since 1970 (UTC). `date`'s
/// `@seconds` form is read alike by GNU's and BusyBox's.
#[must_use]
pub fn clock_command(unix: u64) -> String {
    format!("date -u -s @{unix}")
}

impl<E: Engine> Machine for NativeMachine<E> {
    fn state(&self) -> State {
        // A guest that stopped by itself is not awake: its state is what `hvNext` gives after
        // `Halted`, though nothing has been told yet.
        match self.running.as_ref().and_then(Engine::halted) {
            Some(_) => crate::policy::next(self.life.state(), Event::Halted),
            None => self.life.state(),
        }
    }

    fn wake(&mut self, window: Window, from: Option<Snapshot>) -> Result<Woke, MachineError> {
        self.check(window, Call::Wake)?;
        if self.running.is_some() {
            return Ok(Woke {
                restored: false,
                ms: 0,
            });
        }
        let t0 = Instant::now();
        if from.is_some() && from != self.label {
            self.label = from;
            self.asleep_ws = None;
            self.asleep_ws_dirty = false;
        }
        self.life.on(Event::Wake);
        self.fresh = None;
        // A cold start lays the disk's saved blocks over this machine's image, and neither the list nor its mark names
        // the image. The last sleep does, so the two are compared first: on another image the files would be damaged.
        let last = self.label.or(self.cfg.last_sleep);
        // A disk never saved in its own folder opens as that sleep left it, never as the bare image.
        let cold = Config {
            last_sleep: last,
            ..self.cfg.clone()
        };
        let same_image = |m: &Self| -> Result<Option<&'static str>, MachineError> {
            let Some(l) = last else { return Ok(None) };
            let store = PackStore::shared(&m.cfg.store).map_err(store_err("open store"))?;
            // Read as a wake reads it: where its locator says first, then by the index.
            let whole = |b: &Vec<u8>| hologram_space::kappa::address_bytes(b) == l;
            let located = store
                .read_locator(&l)
                .map(|r| r.map(|(m, _, _)| m).filter(whole));
            let bytes = match located {
                Ok(Some(b)) => Some(b),
                located => match store
                    .get(&l)
                    .map_err(store_err(crate::machine::SLEEP_UNREADABLE))?
                    .map(|b| b.to_vec())
                    .filter(whole)
                {
                    Some(b) => Some(b),
                    // Lost only where the locator too was read and names no such sleep; one that cannot be read now
                    // stops the start, since the sleep may be there, over another image.
                    None => located.map_err(store_err(crate::machine::SLEEP_UNREADABLE))?,
                },
            };
            let slept = bytes.and_then(|b| Manifest::decode(&b).ok());
            let Some(slept) = slept else {
                // A lost or damaged sleep locks no good disk out: the folder's own mark and list decide the start, and
                // a folder without them is refused when the disk opens, since it would need that sleep.
                return match &m.cfg.disk_dir {
                    Some(_) => Ok(Some("last sleep lost")),
                    None => Err(MachineError::Disk(Refusal::Missing)),
                };
            };
            let other = u64::from(slept.disk_base != m.base.disk);
            match hologram_hv_policy::hv_disk_fits::run(0, 0, other, 0, 0, 0) {
                0 => Ok(None),
                _ => Err(crate::disk::DiskError::OtherImage.into()),
            }
        };
        let mut lost = None;
        let mut r = match &self.label {
            Some(l) => {
                let own = Config {
                    image: Some(self.base.disk),
                    ..self.cfg.clone()
                };
                E::wake(own, l, &self.disk_path())
            }
            None => same_image(self).and_then(|why| {
                lost = why;
                E::boot(cold.clone(), &self.base)
            }),
        };
        self.fresh = lost;
        // Whether the machine really woke: its label alone does not say so after the start below.
        let mut woke = self.label.is_some();
        // `hvDiskFits` answers disk.wake (HCI-123): a sleep is not put over a disk changed since it, and the machine starts
        // cold on the disk as it is. Only this refusal, and once: any other stops the wake with its name, another image
        // too, which the rule answers before a changed disk, so nothing is asked again here. The label is
        // kept, since the workspace is kept in the sleep alone: the next cold start reads it there again.
        if matches!(r, Err(MachineError::Disk(Refusal::Wake))) && woke {
            woke = false;
            self.fresh = Some("disk changed");
            // The sleep's files, unless newer ones are held already; without them nothing is started.
            r = self.asleep_workspace().and_then(|_| {
                self.asleep_ws_dirty = true;
                E::boot(cold, &self.base)
            });
        }
        match r {
            Ok(m) => {
                if self.asleep_ws_dirty {
                    if let Some(ws) = &self.asleep_ws {
                        m.adopt_workspace(ws);
                    }
                }
                self.asleep_ws = None;
                self.asleep_ws_dirty = false;
                self.running = Some(m);
                self.life.on(Event::Ready);
                // A machine that slept wakes with its clocks where they stopped, so its time of
                // day is behind by as long as it slept: it is told the host's. Left as it is
                // when the guest does not answer; nothing else of a wake depends on it.
                if woke {
                    if let (Some(m), Ok(now)) = (
                        self.running.as_mut(),
                        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH),
                    ) {
                        let _ = m.run_cmd(&clock_command(now.as_secs()), "", CLOCK_LIMIT);
                    }
                }
                Ok(Woke {
                    restored: woke,
                    ms: t0.elapsed().as_millis() as u64,
                })
            }
            Err(e) => {
                self.fresh = None;
                self.life.on(Event::Failed);
                Err(e)
            }
        }
    }

    fn run(
        &mut self,
        window: Window,
        command: &str,
        cwd: &str,
        timeout: Duration,
    ) -> Result<Output, MachineError> {
        if self.check(window, Call::Run)? == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        self.awake()?.run_cmd(command, cwd, timeout)
    }

    fn commands(
        &mut self,
        window: Window,
    ) -> Result<Option<crate::agent_proto::Commands>, MachineError> {
        if self.check(window, Call::Run)? == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        Ok(self.awake()?.commands())
    }

    fn type_keys(&mut self, window: Window, bytes: &[u8]) -> Result<(), MachineError> {
        if self.check(window, Call::Type)? == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        self.awake()?.type_bytes(bytes);
        Ok(())
    }

    fn console(&self, window: Window) -> Result<Vec<u8>, MachineError> {
        self.life.check(window, Call::Console)?;
        Ok(self
            .running
            .as_ref()
            .map(E::console_tail)
            .unwrap_or_default())
    }

    fn listen(&self, window: Window, listener: Listener) -> Result<u64, MachineError> {
        self.life.check(window, Call::Console)?;
        Ok(self.cfg.listeners.add(listener))
    }

    fn unlisten(&self, id: u64) {
        self.cfg.listeners.remove(id);
    }

    fn read_file(&mut self, window: Window, path: &str) -> Result<Option<Vec<u8>>, MachineError> {
        self.check(window, Call::Files)?;
        match &self.running {
            Some(m) => Ok(m
                .workspace()
                .lock()
                .ok()
                .and_then(|w| w.read_path(path).map(<[u8]>::to_vec))),
            None => Ok(self.asleep_workspace()?.read_path(path).map(<[u8]>::to_vec)),
        }
    }

    fn write_file(&mut self, window: Window, path: &str, data: &[u8]) -> Result<(), MachineError> {
        self.check(window, Call::Files)?;
        self.with_workspace_mut(|fs| fs.write_path(path, data))
    }

    fn list_files(
        &mut self,
        window: Window,
        path: &str,
    ) -> Result<Option<Vec<Entry>>, MachineError> {
        self.check(window, Call::Files)?;
        let list = |fs: &Fs9p| {
            let path = path.trim_matches('/');
            let raw = if path.is_empty() {
                Some(fs.list_root())
            } else {
                fs.list_path(path)
            };
            raw.map(|v| {
                v.into_iter()
                    .map(|(name, dir, bytes)| Entry {
                        name,
                        dir,
                        bytes: bytes as u64,
                    })
                    .collect()
            })
        };
        match &self.running {
            Some(m) => Ok(m.workspace().lock().ok().and_then(|w| list(&w))),
            None => Ok(list(&self.asleep_workspace()?)),
        }
    }

    fn remove_file(&mut self, window: Window, path: &str) -> Result<bool, MachineError> {
        self.check(window, Call::Files)?;
        let mut gone = false;
        self.with_workspace_mut(|fs| gone = fs.delete_path(path))?;
        Ok(gone)
    }

    fn sleep(&mut self, window: Window) -> Result<Slept, MachineError> {
        self.check(window, Call::Sleep)?;
        // Linux writes what it holds to its disk first, so files saved before a sleep that is never woken are on it.
        // What is written between this and the pause is in the sleep alone. A guest that does not answer in time
        // sleeps all the same.
        if let Some(m) = self.running.as_mut() {
            self.written_out =
                matches!(m.run_cmd("sync", "", SYNC_LIMIT), Ok(o) if o.exit_code == 0);
        }
        let Some(mut m) = self.running.take() else {
            // Already asleep: its label stands.
            return self
                .label
                .map(|label| Slept {
                    label,
                    ms: 0,
                    stats: crate::Stats::default(),
                })
                .ok_or_else(|| MachineError::Host("never woken".into()));
        };
        self.life.on(Event::Sleep);
        let t0 = Instant::now();
        let mut ws = Vec::new();
        if let Ok(w) = m.workspace().lock() {
            w.snapshot_into(&mut ws);
        }
        match m.sleep_now() {
            Ok((label, stats)) => {
                self.label = Some(label);
                self.asleep_ws = Some(ws);
                self.asleep_ws_dirty = false;
                self.life.on(Event::Slept);
                Ok(Slept {
                    label,
                    ms: t0.elapsed().as_millis() as u64,
                    stats,
                })
            }
            Err(e) => {
                self.life.on(Event::Failed);
                // A sleep that failed after the machine's devices were ended cannot run on: it is
                // let go with its files kept, as a guest that stopped. One that failed before
                // runs on as it was.
                if m.ended() {
                    self.let_go(m);
                } else {
                    self.running = Some(m);
                }
                Err(e)
            }
        }
    }

    fn look(&mut self, window: Window, whole: bool) -> Result<Frame, MachineError> {
        if self.check(window, Call::Look)? == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        Ok(self.awake()?.look(whole))
    }

    fn look_tiles(
        &mut self,
        window: Window,
        whole: bool,
        out: &mut Vec<u8>,
    ) -> Result<Frame, MachineError> {
        if self.check(window, Call::Look)? == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        Ok(self.awake()?.look_tiles(whole, out))
    }

    fn pointer_image(&mut self, window: Window) -> Result<Vec<u8>, MachineError> {
        if self.check(window, Call::Look)? == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        Ok(self.awake()?.display().pointer_image())
    }

    fn screen(&mut self, window: Window, width: u32, height: u32) -> Result<(), MachineError> {
        let answer = self.check(window, Call::Screen)?;
        if !policy::screen(width, height) {
            return Err(MachineError::Outside("screen size"));
        }
        // The size is the machine's from now on: this wake's and every later one's.
        self.cfg.display = Some((width, height));
        if answer == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        self.awake()?.resize(width, height);
        Ok(())
    }

    fn input(&mut self, window: Window, input: Input) -> Result<(), MachineError> {
        let answer = self.check(window, Call::Input)?;
        let (kind, a, b) = input.words();
        if !policy::input(kind, a, b) {
            return Err(MachineError::Outside("input event"));
        }
        if answer == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        if self.awake()?.send_input(input) {
            Ok(())
        } else {
            Err(MachineError::Host("the guest is not taking input".into()))
        }
    }

    fn forward(
        &mut self,
        window: Window,
        guest_port: u16,
        host_port: u16,
    ) -> Result<u16, MachineError> {
        let answer = self.check(window, Call::Forward)?;
        if policy::forward(guest_port, host_port).is_err() {
            return Err(MachineError::Outside("port"));
        }
        if answer == Answer::WakeFirst {
            self.wake(window, None)?;
        }
        self.awake()?
            .forwards()
            .open(host_port, guest_port)
            .map_err(|e| MachineError::Host(format!("forward: {e}")))
    }

    fn unforward(&mut self, window: Window, host_port: u16) -> Result<bool, MachineError> {
        self.check(window, Call::Forward)?;
        Ok(self
            .running
            .as_ref()
            .is_some_and(|m| m.forwards().close(host_port)))
    }

    fn stop(&mut self, window: Window) -> Result<(), MachineError> {
        self.check(window, Call::Stop)?;
        if let Some(mut m) = self.running.take() {
            m.power_off();
            // Back to the last sleep (or the base): nothing since it is kept.
            self.life.on(Event::Sleep);
            self.life.on(Event::Slept);
        }
        Ok(())
    }
}

#[cfg(test)]
mod clock_tests {
    use super::clock_command;

    #[test]
    fn the_time_of_day_is_given_as_seconds_since_1970() {
        assert_eq!(clock_command(1_796_774_400), "date -u -s @1796774400");
    }
}

/// What a refused wake becomes, on every system: the engine here is a stand-in that answers as told.
#[cfg(test)]
mod a_refused_wake {
    use super::*;
    use crate::kappa;
    use std::cell::{Cell, RefCell};
    use std::path::Path;

    thread_local! {
        static ANSWER: Cell<Option<Refusal>> = const { Cell::new(None) };
        static IMAGE: Cell<Option<hologram_space::KappaLabel71>> = const { Cell::new(None) };
        static BOOTS: Cell<u32> = const { Cell::new(0) };
        static WAKES: Cell<u32> = const { Cell::new(0) };
        static ADOPTED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    struct Stub;

    impl Engine for Stub {
        fn boot(_: Config, _: &Base) -> Result<Self, MachineError> {
            BOOTS.set(BOOTS.get() + 1);
            Ok(Self)
        }
        fn wake(cfg: Config, _: &Snapshot, _: &Path) -> Result<Self, MachineError> {
            WAKES.set(WAKES.get() + 1);
            IMAGE.set(cfg.image);
            Err(match ANSWER.get() {
                Some(r) => MachineError::Disk(r),
                None => crate::disk::DiskError::OtherImage.into(),
            })
        }
        fn run_cmd(&mut self, _: &str, _: &str, _: Duration) -> Result<Output, MachineError> {
            panic!("a cold start sets no clock")
        }
        fn type_bytes(&self, _: &[u8]) {}
        fn console_tail(&self) -> Vec<u8> {
            Vec::new()
        }
        fn workspace(&self) -> crate::virtio::fs::Workspace {
            unimplemented!()
        }
        fn adopt_workspace(&self, saved: &[u8]) {
            ADOPTED.set(saved.to_vec());
        }
        fn sleep_now(&mut self) -> Result<(Snapshot, crate::machine::Stats), MachineError> {
            unimplemented!()
        }
        fn power_off(&mut self) {}
        fn halted(&self) -> Option<String> {
            None
        }
        fn ended(&self) -> bool {
            false
        }
        fn display(&self) -> crate::virtio::gpu::Display {
            unimplemented!()
        }
        fn look(&self, _: bool) -> Frame {
            unimplemented!()
        }
        fn look_tiles(&self, _: bool, _: &mut Vec<u8>) -> Frame {
            unimplemented!()
        }
        fn resize(&self, _: u32, _: u32) {}
        fn send_input(&self, _: Input) -> bool {
            false
        }
        fn forwards(&self) -> crate::virtio::net::Forwards {
            unimplemented!()
        }
    }

    /// A machine whose own image is `image`, in a new folder, and its last sleep, over the image `slept_over`.
    fn machine(name: &str, slept_over: &[u8]) -> (Config, Base, Snapshot) {
        let dir = std::env::temp_dir().join(format!("hv-native-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let k = hologram_space::kappa::address_bytes;
        let man = kappa::Manifest {
            mem_bytes: 0,
            vcpus: 1,
            backend: b"test".to_vec(),
            machine: Vec::new(),
            devices: Vec::new(),
            disk_base: k(slept_over),
            disk_tree: k(b"tree"),
            disk_bytes: 0,
            disk_blocks: Vec::new(),
            ram: Vec::new(),
        };
        let store = dir.join("store");
        let slept = PackStore::shared(&store)
            .unwrap()
            .put("blake3", &man.encode())
            .unwrap();
        let cfg = Config {
            store,
            disk_dir: Some(dir.join("disk")),
            ..Config::default()
        };
        let base = Base {
            kernel: k(b"kernel"),
            initrd: k(b"initrd"),
            disk: k(b"image"),
            disk_tree: k(b"tree"),
            disk_path: dir.join("img"),
        };
        (cfg, base, slept)
    }

    #[test]
    fn starts_cold_once_with_its_files_only_when_the_disk_changed() {
        // The engine's answer to the wake (none: another image), and how many cold starts follow.
        for (n, (answer, boots)) in [
            (Some(Refusal::Wake), 1),
            (Some(Refusal::Mark), 0),
            (None, 0),
        ]
        .into_iter()
        .enumerate()
        {
            let (cfg, base, slept) = machine(&format!("refused{n}"), b"image");
            let own = base.disk;
            let mut m = NativeMachine::<Stub>::from_snapshot(cfg, base, slept);
            let mut files = Fs9p::new();
            files.write_path("kept", b"yes");
            let mut held = Vec::new();
            files.snapshot_into(&mut held);
            m.asleep_ws = Some(held.clone());
            ANSWER.set(answer);
            BOOTS.set(0);
            WAKES.set(0);
            ADOPTED.set(Vec::new());
            let woke = m.wake(Window::Own, None);
            assert_eq!(BOOTS.get(), boots, "case {n}");
            assert_eq!(
                IMAGE.take(),
                Some(own),
                "the wake is told the machine's own image"
            );
            if boots == 1 {
                assert!(!woke.expect("a cold start").restored);
                assert_eq!(m.fresh, Some("disk changed"));
                assert_eq!(ADOPTED.take(), held, "the sleep's files");
                assert_eq!(m.label, Some(slept), "the sleep is still named");
            } else {
                match woke {
                    Err(MachineError::Disk(r)) => assert_eq!((n, r), (1, Refusal::Mark)),
                    Err(MachineError::Store(why)) => {
                        assert_eq!(
                            (n, why.as_str()),
                            (2, "this sleep belongs to another image")
                        );
                    }
                    _ => panic!("case {n}: started, or refused for another reason"),
                }
                assert_eq!(WAKES.take(), 1, "asked once, never in a loop");
                assert_eq!(m.fresh, None);
                assert!(m.asleep_ws.is_some(), "the files are still held");
            }
        }
        // The disk changed, and the sleep's files are neither held nor readable: nothing is started without them.
        let (cfg, base, _) = machine("no-files", b"image");
        let gone = hologram_space::kappa::address_bytes(b"a sleep no longer held");
        let mut m = NativeMachine::<Stub>::from_snapshot(cfg, base, gone);
        ANSWER.set(Some(Refusal::Wake));
        BOOTS.set(0);
        match m.wake(Window::Own, None) {
            Err(MachineError::Store(why)) => {
                assert_eq!(why, "the last sleep cannot be read; nothing was changed");
            }
            _ => panic!("started without its files, or refused in other words"),
        }
        assert_eq!((BOOTS.get(), m.fresh), (0, None));
    }

    #[test]
    fn a_lost_sleep_leaves_the_start_to_the_disk_and_another_images_stops_it() {
        // That the disk then opens at its own save, or refuses without one, is base.rs's test.
        let (cfg, base, _) = machine("lost", b"image");
        let gone = hologram_space::kappa::address_bytes(b"a sleep no longer held");
        let cfg = Config {
            last_sleep: Some(gone),
            ..cfg
        };
        BOOTS.set(0);
        let mut m = NativeMachine::<Stub>::new(cfg.clone(), base.clone());
        m.wake(Window::Own, None).expect("a cold start");
        assert_eq!((BOOTS.get(), m.fresh), (1, Some("last sleep lost")));
        // With no disk folder there is no other copy of the files, so nothing is started.
        let mut m = NativeMachine::<Stub>::new(
            Config {
                disk_dir: None,
                ..cfg
            },
            base,
        );
        let woke = m.wake(Window::Own, None);
        assert!(matches!(woke, Err(MachineError::Disk(Refusal::Missing))));
        assert_eq!(BOOTS.get(), 1);
        // The last sleep is over another image: found by the index alone, then by its locator alone (the index is made
        // again without it), and last with a locator that cannot be read (a folder in its place): never started.
        let (cfg, base, slept) = machine("other", b"another image");
        let cfg = Config {
            last_sleep: Some(slept),
            ..cfg
        };
        let loc = cfg.store.join("loc");
        let loc = loc.join(slept.as_str().replacen(':', "-", 1));
        for (by, why) in [
            ("index", "this sleep belongs to another image"),
            ("locator", "this sleep belongs to another image"),
            (
                "neither",
                "the last sleep cannot be read; nothing was changed",
            ),
        ] {
            if by == "locator" {
                let store = PackStore::shared(&cfg.store).unwrap();
                store.write_locator(&slept, &[], &[]).unwrap();
                drop(store);
                // Its header alone: an index that names no piece.
                let index = cfg.store.join("index");
                let whole = std::fs::read(&index).unwrap();
                std::fs::write(&index, &whole[..16]).unwrap();
                let store = PackStore::shared(&cfg.store).unwrap();
                assert!(store.get(&slept).unwrap().is_none());
            }
            if by == "neither" {
                std::fs::remove_file(&loc).unwrap();
                std::fs::create_dir(&loc).unwrap();
            }
            assert_eq!(loc.exists(), by != "index");
            let mut m = NativeMachine::<Stub>::new(cfg.clone(), base.clone());
            match m.wake(Window::Own, None) {
                Err(MachineError::Store(said)) => assert!(said.starts_with(why), "{by}: {said}"),
                _ => panic!("{by}: started, or refused for another reason"),
            }
        }
        assert_eq!(BOOTS.get(), 1);
    }
}

/// A guest that powers itself off keeps its files. Like tests/whp_machine.rs, it needs the pinned
/// machine in a store and runs only where `HV_STORE` and `HV_BASE` are set.
#[cfg(all(test, windows))]
mod a_stopped_guest {
    use super::*;
    use crate::whp::{load_base, WhpMachine};

    #[test]
    fn keeps_the_files_written_since_its_last_sleep() {
        let (Ok(store), Ok(base)) = (std::env::var("HV_STORE"), std::env::var("HV_BASE")) else {
            eprintln!("not run: set HV_STORE and HV_BASE to a store with the pinned machine");
            return;
        };
        let cfg = Config {
            mem_mib: 1024,
            vcpus: 2,
            store: PathBuf::from(store),
            ..Config::default()
        };
        let label = hologram_space::KappaLabel71::from_bytes(base.as_bytes()).expect("a label");
        let base = load_base(&cfg.store, &label).expect("base");
        let limit = Duration::from_secs(60);
        let mut m = NativeMachine::<WhpMachine>::new(cfg, base);
        m.run(Window::Own, "echo kept > /workspace/written", "", limit)
            .expect("write");
        // The guest ends itself; the run may or may not answer.
        let _ = m.run(Window::Own, "poweroff -f", "", Duration::from_secs(5));
        let t0 = Instant::now();
        while m.state() == State::Awake {
            assert!(
                t0.elapsed() < Duration::from_secs(30),
                "the stop was never seen"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        // In between, asleep: the files are read, listed and written from the kept workspace.
        assert_eq!(
            m.read_file(Window::Own, "written")
                .expect("read")
                .as_deref(),
            Some(&b"kept\n"[..])
        );
        assert!(m.list_files(Window::Own, "").expect("list").is_some());
        m.write_file(Window::Own, "after", b"too")
            .expect("write asleep");
        // Woken again: both are there for the guest.
        let o = m
            .run(
                Window::Own,
                "cat /workspace/written /workspace/after",
                "",
                limit,
            )
            .expect("run");
        assert_eq!(o.stdout, b"kept\ntoo");
        // Stopped again before each of these: the call wakes the machine, never reaches the stopped one.
        for call in ["screen", "input", "forward"] {
            let _ = m.run(Window::Own, "poweroff -f", "", Duration::from_secs(5));
            let t0 = Instant::now();
            while m.state() == State::Awake {
                assert!(
                    t0.elapsed() < Duration::from_secs(30),
                    "no stop before {call}"
                );
                std::thread::sleep(Duration::from_millis(100));
            }
            // What the woken guest makes of it is not asked here: it may not take input yet.
            let _ = match call {
                "screen" => m.screen(Window::Own, 1280, 800),
                "input" => m.input(
                    Window::Own,
                    Input::Key {
                        code: 30,
                        down: true,
                    },
                ),
                _ => m.forward(Window::Own, 8080, 0).map(drop),
            };
            assert_eq!(m.state(), State::Awake, "{call} did not wake the machine");
        }
        m.stop(Window::Own).expect("stop");
    }
}
