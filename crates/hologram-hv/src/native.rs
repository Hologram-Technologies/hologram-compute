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
use hologram_space::piece::blake3_digest;

use crate::base::{read_record, store_err, workspace_of};
use crate::disk::{mark_image, Refusal};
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
    /// Of the last refused start, or of a stop because a page of the sleep could not be had: 1 when Linux had run
    /// before its sleep was found incomplete, else 0.
    pub refused_ran: u64,
    /// How many starts in a row were refused as `sleep.read`, the last one included; 0 again when Linux starts.
    pub refused_tries: u64,
    /// `hvImage`'s answer at that refusal: 0 the disk is over this machine's image, 1 over another, 2 not known.
    pub refused_image: u64,
    /// That refusal's number ([`MachineError::number`]); 0 for none.
    refused_code: u64,
    /// The refusal that stopped a running machine, until a wake is asked for again: its sleep is not woken again by a
    /// call that only needs the machine awake. With whether a caller was told.
    stopped: Option<(Refusal, bool)>,
    /// Set by a start that passed over the last sleep, until the next sleep: the disk's mark as it was before that
    /// start. Another mark now says that the disk was saved since.
    without: Option<Option<Snapshot>>,
}

impl<E: Engine> NativeMachine<E> {
    /// An asleep machine of `base`; its first wake boots cold unless given a snapshot.
    #[must_use]
    pub fn new(cfg: Config, base: Base) -> Self {
        let helper = base.helper();
        Self {
            cfg: Config { helper, ..cfg },
            base,
            life: Lifecycle::new(helper),
            running: None,
            label: None,
            asleep_ws: None,
            asleep_ws_dirty: false,
            fresh: None,
            written_out: false,
            refused_ran: 0,
            refused_tries: 0,
            refused_image: 2,
            refused_code: 0,
            stopped: None,
            without: None,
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

    /// The files of a machine that is not running: those held here, else those of its last sleep, its own or the one
    /// it was given for a start from the disk. A sleep that cannot be read is refused, never shown as no files.
    fn asleep_workspace(&mut self) -> Result<Fs9p, MachineError> {
        if self.asleep_ws.is_none() {
            self.asleep_ws = Some(match &self.label.or(self.cfg.last_sleep) {
                Some(l) => workspace_of(&self.cfg.store, l)?,
                None => {
                    let mut v = Vec::new();
                    Fs9p::new().snapshot_into(&mut v);
                    v
                }
            });
        }
        ninep::from_snapshot(self.asleep_ws.as_deref().unwrap_or_default())
            .ok_or(MachineError::Disk(Refusal::SleepLost))
    }

    /// Whether the disk is over this machine's image (`hvImage`): its mark says so, else the caller's own list
    /// ([`Config::image`]); 2 when neither names one.
    fn image(&self) -> u64 {
        let own = blake3_digest(&self.base.disk).ok();
        let marked = self
            .cfg
            .disk_dir
            .as_ref()
            .and_then(|d| mark_image(&d.join("mark")));
        let listed = self.cfg.image;
        hologram_hv_policy::hv_image::run(
            u64::from(marked.is_some()),
            u64::from(marked == own),
            u64::from(listed.is_some()),
            u64::from(listed == Some(self.base.disk)),
        )
    }

    /// The disk's mark now; `None` without a disk folder, or a mark that can be read.
    fn mark(&self) -> Option<Snapshot> {
        let dir = self.cfg.disk_dir.as_ref()?;
        crate::disk::mark_kappa(&dir.join("mark")).ok().flatten()
    }

    /// Whether the disk is the way in, and no longer the last sleep (`hvWayIn`): Linux was started without that sleep,
    /// and the disk was saved since. The caller keeps this beside the sleep's name ([`Config::passed_over`]); the name
    /// stays, since the shared folder's files may be in that sleep alone.
    #[must_use]
    pub fn passed_over(&self) -> bool {
        let listed = self.cfg.passed_over;
        let without = listed || self.without.is_some();
        let saved = listed || self.without.is_some_and(|before| self.mark() != before);
        // A sleep since then ends it: `sleep` clears both.
        hologram_hv_policy::hv_way_in::run(u64::from(without), u64::from(saved), 0) == 1
    }

    /// Keep what a refusal was, for the page and for a start without the sleep. `ran`: Linux had run.
    fn note(&mut self, e: &MachineError, ran: bool) {
        self.refused_code = e.number();
        self.refused_ran = u64::from(ran);
        self.refused_tries = match e {
            MachineError::Disk(Refusal::SleepRead) => self.refused_tries.saturating_add(1),
            _ => 0,
        };
        self.refused_image = self.image();
    }

    /// Wake for a call that needs the machine awake: never a sleep whose missing page stopped it, which only a wake
    /// asked for by itself tries again.
    fn wake_first(&mut self, window: Window) -> Result<Woke, MachineError> {
        if let Some((r, told)) = &mut self.stopped {
            *told = true;
            return Err(MachineError::Disk(*r));
        }
        self.wake(window, None)
    }

    /// Start Linux from its disk after its last sleep was refused, when `hvStartWithout` allows it: that sleep is
    /// passed over and kept as it is. The disk opens at its last save, or, never saved in its own folder, at the
    /// blocks the sleep's record names. The shared folder's files are the ones held here, else the sleep's; where the
    /// record is lost the folder is empty, and [`NativeMachine::fresh`] says so.
    ///
    /// # Errors
    ///
    /// [`MachineError::Outside`] when no such refusal came before; [`MachineError::Disk`] with `sleep.image` for
    /// another image or one not known; the disk's own refusal.
    pub fn start_without_sleep(&mut self, window: Window) -> Result<Woke, MachineError> {
        self.check(window, Call::Wake)?;
        if self.running.is_some() {
            return Ok(Woke {
                restored: false,
                ms: 0,
            });
        }
        let t0 = Instant::now();
        let image = self.image();
        match hologram_hv_policy::hv_start_without::run(
            self.refused_code,
            self.refused_tries,
            image,
        ) {
            0 => {}
            1 => return Err(MachineError::Outside("no refused sleep to start without")),
            _ => return Err(MachineError::Disk(Refusal::SleepImage)),
        }
        self.start_from_disk(t0)
    }

    /// Start Linux from its disk, passing over its last sleep.
    fn start_from_disk(&mut self, t0: Instant) -> Result<Woke, MachineError> {
        // Without a folder of its own the disk kept nothing, and the image alone is not this machine's disk.
        if self.cfg.disk_dir.is_none() {
            return Err(MachineError::Disk(Refusal::Missing));
        }
        self.life.on(Event::Wake);
        let fresh = if self.asleep_workspace().is_ok() {
            self.asleep_ws_dirty = true;
            "sleep incomplete"
        } else {
            self.asleep_ws = None;
            self.asleep_ws_dirty = false;
            "last sleep lost"
        };
        let cfg = Config {
            last_sleep: self.label.or(self.cfg.last_sleep),
            image: Some(self.base.disk),
            ..self.cfg.clone()
        };
        let before = self.mark();
        let started = E::boot(cfg, &self.base);
        if started.is_ok() {
            // The mark before the first such start stands until a sleep: a second one may end before Linux saves again.
            self.without.get_or_insert(before);
        }
        self.fresh = Some(fresh);
        self.begun(started, false, t0)
    }

    /// The end of every start: hold the machine that started, or keep why it was refused.
    fn begun(
        &mut self,
        started: Result<E, MachineError>,
        woke: bool,
        t0: Instant,
    ) -> Result<Woke, MachineError> {
        match started {
            Ok(m) => {
                if self.asleep_ws_dirty {
                    if let Some(ws) = &self.asleep_ws {
                        m.adopt_workspace(ws);
                    }
                }
                self.asleep_ws = None;
                self.asleep_ws_dirty = false;
                self.running = Some(m);
                self.life
                    .on(policy::started(self.base.helper(), true, true));
                (self.refused_code, self.refused_ran, self.refused_tries) = (0, 0, 0);
                self.stopped = None;
                // A machine that slept wakes with its clocks where they stopped, so its time of
                // day is behind by as long as it slept: it is told the host's. Left as it is
                // when the guest does not answer; nothing else of a wake depends on it.
                // Without a helper nobody inside can be told, and `hvCall` says so.
                if woke && self.life.check(Window::Own, Call::Run).is_ok() {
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
                let stopped = match e {
                    MachineError::Stopped(r) | MachineError::Disk(r @ Refusal::SleepStopped) => {
                        Some(r)
                    }
                    _ => None,
                };
                let e = stopped.map_or(e, MachineError::Disk);
                self.note(&e, stopped.is_some());
                self.stopped = stopped.map(|r| (r, true));
                Err(e)
            }
        }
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
                Some(_) => {
                    let refused = m.refused();
                    self.let_go(m);
                    if let Some(r) = refused {
                        self.note(&MachineError::Disk(r), true);
                        self.stopped = Some((r, false));
                    }
                }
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
            (self.without, self.cfg.passed_over) = (None, false);
            // What was refused was another sleep.
            (self.refused_code, self.refused_ran, self.refused_tries) = (0, 0, 0);
            self.stopped = None;
        }
        // A sleep whose missing page stopped the machine is tried again only once somebody was told of the stop.
        if let Some((r, told)) = &mut self.stopped {
            if !std::mem::replace(told, true) {
                return Err(MachineError::Disk(*r));
            }
        }
        self.stopped = None;
        if self.passed_over() {
            if self.image() != 0 {
                return Err(MachineError::Disk(Refusal::SleepImage));
            }
            return self.start_from_disk(t0);
        }
        self.life.on(Event::Wake);
        self.fresh = None;
        // A cold start lays the disk's saved blocks over this machine's image, and neither the list nor its mark names
        // the image. The last sleep does, so the two are compared first: on another image the files would be damaged.
        let last = self.label.or(self.cfg.last_sleep);
        // A disk never saved in its own folder opens as that sleep left it, never as the bare image.
        let cold = Config {
            last_sleep: last,
            image: None,
            ..self.cfg.clone()
        };
        // Refused too when the sleep cannot be read: `start_without_sleep` is then the way on, once a person says so.
        let same_image = |m: &Self| -> Result<(), MachineError> {
            let Some(l) = last else { return Ok(()) };
            let store = PackStore::shared(&m.cfg.store).map_err(store_err("open store"))?;
            let (slept, _) = read_record(&store, &l)?;
            let other = u64::from(slept.disk_base != m.base.disk);
            match hologram_hv_policy::hv_disk_fits::run(0, 0, other, 0, 0, 0) {
                0 => Ok(()),
                _ => Err(crate::disk::DiskError::OtherImage.into()),
            }
        };
        let mut r = match &self.label {
            Some(l) => {
                let own = Config {
                    image: Some(self.base.disk),
                    ..self.cfg.clone()
                };
                E::wake(own, l, &self.disk_path())
            }
            None => same_image(self).and_then(|()| {
                // The shared folder is as that sleep left it, unless newer files are held already.
                if last.is_some() {
                    self.asleep_workspace()?;
                    self.asleep_ws_dirty = true;
                }
                E::boot(cold.clone(), &self.base)
            }),
        };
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
        self.begun(r, woke, t0)
    }

    fn run(
        &mut self,
        window: Window,
        command: &str,
        cwd: &str,
        timeout: Duration,
    ) -> Result<Output, MachineError> {
        if self.check(window, Call::Run)? == Answer::WakeFirst {
            self.wake_first(window)?;
        }
        self.awake()?.run_cmd(command, cwd, timeout)
    }

    fn commands(
        &mut self,
        window: Window,
    ) -> Result<Option<crate::agent_proto::Commands>, MachineError> {
        if self.check(window, Call::Run)? == Answer::WakeFirst {
            self.wake_first(window)?;
        }
        Ok(self.awake()?.commands())
    }

    fn type_keys(&mut self, window: Window, bytes: &[u8]) -> Result<(), MachineError> {
        if self.check(window, Call::Type)? == Answer::WakeFirst {
            self.wake_first(window)?;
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
        // sleeps all the same. `hvSync` decides, and `hvSyncTime` how long; a Linux without our helper is not asked.
        if let Some(m) = self.running.as_mut() {
            let helper = u64::from(self.base.helper());
            let sync =
                |asked, answer, ms| hologram_hv_policy::hv_sync::run(helper, asked, answer, ms);
            let mut answer = sync(0, 0, 0);
            if answer == 0 {
                let limit = Duration::from_millis(hologram_hv_policy::hv_sync_time::run(helper));
                let asked = Instant::now();
                let written = matches!(m.run_cmd("sync", "", limit), Ok(o) if o.exit_code == 0);
                let ms = u64::try_from(asked.elapsed().as_millis()).unwrap_or(u64::MAX);
                answer = sync(1, if written { 1 } else { 2 }, ms);
            }
            self.written_out = answer == 2;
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
                (self.without, self.cfg.passed_over) = (None, false);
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
            self.wake_first(window)?;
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
            self.wake_first(window)?;
        }
        Ok(self.awake()?.look_tiles(whole, out))
    }

    fn pointer_image(&mut self, window: Window) -> Result<Vec<u8>, MachineError> {
        if self.check(window, Call::Look)? == Answer::WakeFirst {
            self.wake_first(window)?;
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
            self.wake_first(window)?;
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
            self.wake_first(window)?;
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
            self.wake_first(window)?;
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
    use hologram_space::KappaStore;
    use std::cell::{Cell, RefCell};
    use std::path::Path;

    thread_local! {
        static ANSWER: Cell<Option<Refusal>> = const { Cell::new(None) };
        static IMAGE: Cell<Option<hologram_space::KappaLabel71>> = const { Cell::new(None) };
        static BOOTS: Cell<u32> = const { Cell::new(0) };
        static WAKES: Cell<u32> = const { Cell::new(0) };
        static ADOPTED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        /// The last sleep and the image the last cold start was given.
        static STARTED: Cell<(Option<Snapshot>, Option<Snapshot>)> = const { Cell::new((None, None)) };
        /// Why the running machine stopped by itself, when it did.
        static STOPPED: Cell<Option<Refusal>> = const { Cell::new(None) };
    }

    struct Stub;

    impl Engine for Stub {
        fn boot(cfg: Config, _: &Base) -> Result<Self, MachineError> {
            BOOTS.set(BOOTS.get() + 1);
            STARTED.set((cfg.last_sleep, cfg.image));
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
            let files = ninep::from_snapshot(&ADOPTED.with_borrow(Vec::clone));
            std::sync::Arc::new(std::sync::Mutex::new(files.unwrap_or_default()))
        }
        fn adopt_workspace(&self, saved: &[u8]) {
            ADOPTED.set(saved.to_vec());
        }
        fn sleep_now(&mut self) -> Result<(Snapshot, crate::machine::Stats), MachineError> {
            unimplemented!()
        }
        fn power_off(&mut self) {}
        fn halted(&self) -> Option<String> {
            STOPPED.get().map(|_| "a page is missing".into())
        }
        fn refused(&self) -> Option<Refusal> {
            STOPPED.get()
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

    /// The devices' state of a sleep whose shared folder holds `files`, as an engine writes it.
    fn devices(files: &[(&str, &[u8])]) -> Vec<u8> {
        use crate::virtio::{fs::P9, serial::Serial, Transport};
        let mut out = Serial::new().save();
        // The disk's place, then the shared folder's: only the second is read.
        for files in [&[], files] {
            let mut fs = Fs9p::new();
            for (path, bytes) in files {
                fs.write_path(path, bytes);
            }
            let fs = std::sync::Arc::new(std::sync::Mutex::new(fs));
            out.extend_from_slice(&Transport::new(Box::new(P9::new(fs))).save());
        }
        out
    }

    /// A machine whose own image is `image`, in a new folder, and its last sleep, over the image `slept_over`.
    fn machine(name: &str, slept_over: &[u8]) -> (Config, Base, Snapshot) {
        machine_with(name, slept_over, Vec::new())
    }

    fn machine_with(name: &str, slept_over: &[u8], devices: Vec<u8>) -> (Config, Base, Snapshot) {
        let dir = std::env::temp_dir().join(format!("hv-native-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let k = hologram_space::kappa::address_bytes;
        let man = kappa::Manifest {
            helper: true,
            block: 4096,
            mem_bytes: 0,
            vcpus: 1,
            backend: b"test".to_vec(),
            machine: Vec::new(),
            devices,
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
            own_line: None,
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
                let e = woke.expect_err("a refusal");
                assert_eq!(e.code(), ["", "disk.mark", "sleep.image"][n], "case {n}");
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
        assert_eq!(refused(m.wake(Window::Own, None)), "sleep.lost");
        assert_eq!((BOOTS.get(), m.fresh), (0, None));
    }

    fn refused<T>(r: Result<T, MachineError>) -> &'static str {
        r.err().map_or("started", |e| e.code())
    }

    #[test]
    fn a_lost_sleep_starts_only_when_asked_and_another_images_never() {
        // That the disk then opens at its own save, or refuses without one, is base.rs's test.
        let (cfg, base, _) = machine("lost", b"image");
        let gone = hologram_space::kappa::address_bytes(b"a sleep no longer held");
        let own = Some(base.disk);
        let cfg = Config {
            last_sleep: Some(gone),
            ..cfg
        };
        BOOTS.set(0);
        // What the caller's list names, and what a start without the sleep then answers.
        for (listed, image, answer) in [
            (own, 0, "started"),
            (Some(gone), 1, "sleep.image"),
            (None, 2, "sleep.image"),
        ] {
            let cfg = Config {
                image: listed,
                ..cfg.clone()
            };
            let mut m = NativeMachine::<Stub>::new(cfg, base.clone());
            let before = BOOTS.get();
            // Before any refusal there is nothing to start without.
            assert!(matches!(
                m.start_without_sleep(Window::Own),
                Err(MachineError::Outside(_))
            ));
            assert_eq!(refused(m.wake(Window::Own, None)), "sleep.lost");
            assert_eq!(
                (m.refused_ran, m.refused_tries, m.refused_image),
                (0, 0, image)
            );
            assert_eq!(refused(m.list_files(Window::Own, "")), "sleep.lost");
            assert_eq!((BOOTS.get(), m.fresh), (before, None));
            assert_eq!(refused(m.start_without_sleep(Window::Own)), answer);
            if answer == "started" {
                assert_eq!(m.fresh, Some("last sleep lost"));
                assert_eq!(STARTED.get(), (Some(gone), own));
                assert_eq!(BOOTS.get(), before + 1);
            } else {
                assert_eq!(BOOTS.get(), before);
            }
        }
        // With no disk folder there is no other copy of the files, so nothing is started.
        let mut m = NativeMachine::<Stub>::new(
            Config {
                disk_dir: None,
                image: own,
                ..cfg
            },
            base,
        );
        assert_eq!(refused(m.wake(Window::Own, None)), "sleep.lost");
        assert_eq!(refused(m.start_without_sleep(Window::Own)), "disk.missing");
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
            ("index", "sleep.image"),
            ("locator", "sleep.image"),
            ("neither", "sleep.read"),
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
            assert_eq!(refused(m.wake(Window::Own, None)), why, "{by}");
            // Another image is never started without the sleep; one that cannot be read now is tried again first.
            assert!(matches!(
                m.start_without_sleep(Window::Own),
                Err(MachineError::Outside(_))
            ));
        }
        assert_eq!(BOOTS.get(), 1);
        // Refused as not readable now a second time in a row, it may be passed over.
        let cfg = Config {
            image: Some(base.disk),
            ..cfg
        };
        let mut m = NativeMachine::<Stub>::new(cfg, base);
        for tries in [1, 2] {
            assert_eq!(refused(m.wake(Window::Own, None)), "sleep.read");
            assert_eq!(m.refused_tries, tries);
        }
        m.start_without_sleep(Window::Own).expect("a start");
        assert_eq!((BOOTS.get(), m.refused_tries), (2, 0));
    }

    /// The shared files of the last sleep, one of them no text.
    const FILES: [(&str, &[u8]); 2] = [("a", b"kept\n"), ("b", &[0, 255, 10, 13, 0])];

    #[test]
    fn a_start_from_the_disk_brings_the_last_sleeps_files() {
        let (cfg, base, slept) = machine_with("shared", b"image", devices(&FILES));
        let cfg = Config {
            last_sleep: Some(slept),
            ..cfg
        };
        let record = |cfg: &Config| {
            let store = PackStore::shared(&cfg.store).unwrap();
            let found = store.get(&slept).unwrap();
            found.expect("the record").to_vec()
        };
        let before = record(&cfg);
        BOOTS.set(0);
        ADOPTED.set(Vec::new());
        let mut m = NativeMachine::<Stub>::new(cfg.clone(), base);
        // Before the start they are listed and read, and one written now stands beside them.
        assert_eq!(
            m.list_files(Window::Own, "").unwrap().map(|l| l.len()),
            Some(2)
        );
        m.write_file(Window::Own, "new", b"written before the start")
            .unwrap();
        let woke = m.wake(Window::Own, None).expect("a start from the disk");
        assert!(!woke.restored);
        assert_eq!(BOOTS.get(), 1);
        // No image is passed on: this start passes over nothing.
        assert_eq!(STARTED.get(), (Some(slept), None));
        for (path, bytes) in FILES
            .into_iter()
            .chain([("new", &b"written before the start"[..])])
        {
            assert_eq!(
                m.read_file(Window::Own, path).unwrap().as_deref(),
                Some(bytes),
                "{path}"
            );
        }
        assert!(record(&cfg) == before, "the old sleep is as it was");
    }

    /// Started without its lost sleep, with its disk saved since, a machine whose Linux then turned itself off starts
    /// from its disk, without asking again; before that save it still asks. The caller's own list may say so too, after
    /// a restart of the app.
    #[test]
    fn a_disk_saved_after_a_start_without_the_sleep_is_the_way_in() {
        let (cfg, base, _) = machine("way-in", b"image");
        let gone = hologram_space::kappa::address_bytes(b"a sleep no longer held");
        let own = Some(base.disk);
        let cfg = Config { image: own, ..cfg };
        let dir = cfg.disk_dir.clone().unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        ANSWER.set(Some(Refusal::SleepLost));
        BOOTS.set(0);
        WAKES.set(0);
        STOPPED.set(None);
        let mut m = NativeMachine::<Stub>::from_snapshot(cfg.clone(), base.clone(), gone);
        let turned_off = |m: &mut NativeMachine<Stub>| {
            STOPPED.set(Some(Refusal::SleepRead));
            let _ = m.list_files(Window::Own, "");
            STOPPED.set(None);
            m.stopped = None;
            assert!(m.running.is_none());
        };
        assert_eq!(refused(m.wake(Window::Own, None)), "sleep.lost");
        m.start_without_sleep(Window::Own).expect("a start");
        turned_off(&mut m);
        // Nothing saved yet: that sleep is still asked for.
        assert!(!m.passed_over());
        assert_eq!(refused(m.wake(Window::Own, None)), "sleep.lost");
        assert_eq!((BOOTS.get(), WAKES.get()), (1, 2));
        m.start_without_sleep(Window::Own).expect("a start");
        std::fs::write(dir.join("mark"), b"saved since").unwrap();
        turned_off(&mut m);
        // Saved: the disk is the way in, as often as it is asked, and the sleep's name is kept.
        assert!(m.passed_over());
        for n in 3..5 {
            let woke = m.wake(Window::Own, None).expect("a start from the disk");
            assert!(!woke.restored);
            assert_eq!((BOOTS.get(), WAKES.get(), m.label), (n, 2, Some(gone)));
            assert_eq!(STARTED.get(), (Some(gone), own));
            turned_off(&mut m);
        }
        // Another app start: the caller's list says it, and only over this machine's image.
        for (image, answer) in [(own, "started"), (Some(gone), "sleep.image")] {
            let cfg = Config {
                passed_over: true,
                image,
                ..cfg.clone()
            };
            let mut m = NativeMachine::<Stub>::from_snapshot(cfg, base.clone(), gone);
            assert_eq!(refused(m.wake(Window::Own, None)), answer);
            assert_eq!(WAKES.get(), 2);
        }
        // Another sleep, named by the caller, ends it.
        let other = hologram_space::kappa::address_bytes(b"another sleep");
        assert_eq!(refused(m.wake(Window::Own, Some(other))), "sleep.lost");
        assert!(!m.passed_over());
        assert_eq!(WAKES.get(), 3);
    }

    #[test]
    fn a_damaged_record_shows_nothing_and_the_disk_still_starts() {
        let (cfg, base, slept) = machine_with("damaged", b"image", devices(&FILES));
        let cfg = Config {
            last_sleep: Some(slept),
            image: Some(base.disk),
            ..cfg
        };
        // One byte of a shared file, inside the record.
        let store = PackStore::shared(&cfg.store).unwrap();
        store.flush().unwrap();
        drop(store);
        let pack = cfg.store.join("pack");
        let mut bytes = std::fs::read(&pack).unwrap();
        let at = bytes.windows(5).position(|w| w == b"kept\n").unwrap();
        bytes[at] = b'l';
        std::fs::write(&pack, &bytes).unwrap();
        BOOTS.set(0);
        ADOPTED.set(b"untouched".to_vec());
        let mut m = NativeMachine::<Stub>::new(cfg, base);
        assert_eq!(refused(m.list_files(Window::Own, "")), "sleep.lost");
        assert_eq!(refused(m.read_file(Window::Own, "a")), "sleep.lost");
        assert_eq!(refused(m.wake(Window::Own, None)), "sleep.lost");
        assert_eq!(BOOTS.get(), 0);
        m.start_without_sleep(Window::Own).expect("a start");
        assert_eq!((BOOTS.get(), m.fresh), (1, Some("last sleep lost")));
        assert_eq!(ADOPTED.take(), b"untouched", "no files are handed over");
        assert!(
            std::fs::read(&pack).unwrap() == bytes,
            "the damaged sleep is kept as it was"
        );
    }

    #[test]
    fn a_page_gone_while_linux_runs_is_told_once_and_never_tried_in_a_loop() {
        let (cfg, base, slept) = machine_with("stopped", b"image", devices(&FILES));
        let cfg = Config {
            last_sleep: Some(slept),
            image: Some(base.disk),
            ..cfg
        };
        for told_by in ["a call", "a wake"] {
            let mut m = NativeMachine::<Stub>::new(cfg.clone(), base.clone());
            STOPPED.set(None);
            m.wake(Window::Own, None).expect("a start");
            m.label = Some(slept);
            STOPPED.set(Some(Refusal::SleepStopped));
            ANSWER.set(Some(Refusal::SleepPart));
            WAKES.set(0);
            if told_by == "a call" {
                // Calls that need the machine awake say why it stopped, however often, and wake nothing.
                for _ in 0..3 {
                    let ran = m.run(Window::Own, "true", "", Duration::from_secs(1));
                    assert_eq!(refused(ran), "sleep.part");
                }
            } else {
                assert_eq!(refused(m.wake(Window::Own, None)), "sleep.part");
            }
            assert_eq!(WAKES.get(), 0, "{told_by}");
            assert_eq!((m.refused_ran, m.refused_image), (1, 0));
            // The files are the ones it held when it stopped.
            assert_eq!(
                m.read_file(Window::Own, "a").unwrap().as_deref(),
                Some(&b"kept\n"[..])
            );
            // Asked again, the sleep is tried: refused before Linux ran, this time.
            assert_eq!(refused(m.wake(Window::Own, None)), "sleep.part");
            assert_eq!((WAKES.get(), m.refused_ran), (1, 0), "{told_by}");
            STOPPED.set(None);
            m.start_without_sleep(Window::Own).expect("a start");
            assert_eq!(m.fresh, Some("sleep incomplete"));
            assert_eq!(STARTED.get(), (Some(slept), Some(m.base.disk)));
            assert_eq!(
                m.read_file(Window::Own, "a").unwrap().as_deref(),
                Some(&b"kept\n"[..])
            );
        }
        ANSWER.set(None);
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
