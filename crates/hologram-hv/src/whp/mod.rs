//! The Windows backend: the machine on the Windows Hypervisor Platform (WHP), in process.
//!
//! One partition whose local APICs the platform emulates, RAM from one allocation, one thread
//! per virtual processor and one device thread (network and vsock). What KVM carries in the
//! kernel and WHP does not is here in the monitor: the I/O APIC ([`crate::ioapic`]), the decoding
//! of the instructions that touch a device ([`crate::insn`]) and the CMOS clock ([`crate::rtc`]).
//! WHP has no PIT and no 8259; the guest does not need them, because the partition shows it
//! Hyper-V's own clock interface (the reference TSC page and the frequency registers), from
//! which Linux takes its time base and its APIC timer's rate without calibrating anything.
//!
//! The devices are the ones the KVM backend attaches, in the same windows on the same lines, so
//! the same pinned kernel, initrd and disk boot on either.

pub mod mem;
pub mod sys;
pub mod vcpu;

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hologram_space::{KappaLabel71, KappaStore};

use crate::agent_proto;
use crate::base::{host, open_disk, store_err};
pub use crate::base::{import, load_base, workspace_of};
use crate::boot;
use crate::disk::KappaDisk;
use crate::insn;
use crate::ioapic::IoApic;
use crate::kappa::{self, Manifest, Reader};
use crate::layout::{self, Slot, PAGE};
use crate::machine::{Base, Config, Lifecycle, MachineError, Output, Snapshot, Stats};
use crate::pack::PackStore;
use crate::policy::Event;
use crate::rtc;
use crate::virtio::blk::Blk;
use crate::virtio::fs::{Workspace, P9};
use crate::virtio::gpu::{Display, Frame, Gpu};
use crate::virtio::input::{Input, InputDevice, InputHost, Kind};
use crate::virtio::net::{Forwards, Net, PolicyEgress};
use crate::virtio::serial::Serial;
use crate::virtio::vsock::{Stream, Vsock, VsockHost};
use crate::virtio::{GuestMem, Transport};
use mem::GuestRam;

/// The manifest's backend tag: a machine slept here wakes only here.
const BACKEND: &[u8] = b"whp-x86_64";

/// A page looked at by a sleep: its index and, unless it is zero, its digest and pack offset.
type Looked = (u64, Option<([u8; 32], u64)>);
use sys::{Exit, Partition, Val};

/// The handle the desktop app holds, on Windows.
pub type NativeMachine = crate::native::NativeMachine<WhpMachine>;

/// Whether the Windows Hypervisor Platform is enabled on this computer.
#[must_use]
pub fn available() -> bool {
    sys::present()
}

/// Wakes the device thread.
#[derive(Default)]
struct Kick {
    pending: Mutex<bool>,
    cv: Condvar,
}

impl Kick {
    fn notify(&self) {
        if let Ok(mut p) = self.pending.lock() {
            *p = true;
        }
        self.cv.notify_all();
    }
    /// Wait for a kick, at most `limit`.
    fn wait(&self, limit: Duration) {
        if let Ok(p) = self.pending.lock() {
            if let Ok((mut p, _)) = self.cv.wait_timeout_while(p, limit, |p| !*p) {
                *p = false;
            }
        }
    }
}

/// Everything the exits touch.
struct Bus {
    part: Arc<Partition>,
    ram: Arc<GuestRam>,
    vcpus: u32,
    serial: Mutex<Serial>,
    ioapic: Mutex<IoApic>,
    /// The CMOS register the guest last selected.
    rtc_index: AtomicU8,
    transports: Vec<Mutex<Transport>>,
    /// Shared with the vsock host alone, which must not keep the partition alive.
    kick: Arc<Kick>,
    stop: AtomicBool,
    why: Mutex<Option<String>>,
}

impl Bus {
    fn halt(&self, why: &str) {
        if let Ok(mut w) = self.why.lock() {
            w.get_or_insert_with(|| why.to_string());
        }
        self.stop.store(true, Ordering::SeqCst);
        self.kick.notify();
        for i in 0..self.vcpus {
            self.part.cancel(i);
        }
    }

    fn deliver(&self, d: Option<crate::ioapic::Delivery>) {
        if let Some(d) = d {
            if let Err(e) = self
                .part
                .interrupt(d.mode, d.logical, d.level, d.dest, d.vector)
            {
                self.halt(&e);
            }
        }
    }

    /// Pulse interrupt line `gsi`.
    fn raise_gsi(&self, gsi: u32) {
        let d = self.ioapic.lock().ok().and_then(|mut a| a.pulse(gsi));
        self.deliver(d);
    }

    fn raise(&self, slot: usize) {
        self.raise_gsi(Slot::ALL[slot].gsi());
    }

    /// Let a device take what the host has for it, now, on the caller's thread.
    fn poll(&self, slot: Slot) {
        let i = slot as usize;
        if self.transports[i]
            .lock()
            .is_ok_and(|mut t| t.poll(&*self.ram))
        {
            self.raise(i);
        }
    }

    fn pio_out(&self, port: u16, size: u8, value: u32) {
        let v = value as u8;
        if (layout::COM1_PORT..layout::COM1_PORT + 8).contains(&port) {
            let rose = self
                .serial
                .lock()
                .map(|mut s| s.write(port - layout::COM1_PORT, v))
                .unwrap_or(false);
            if rose {
                self.raise_gsi(layout::COM1_GSI);
            }
        } else if port == layout::PM1A_CNT_PORT || port == layout::PM1A_CNT_PORT + 1 {
            let w = if size >= 2 {
                value as u16
            } else {
                u16::from(v) << ((port - layout::PM1A_CNT_PORT) * 8)
            };
            if w & (1 << 13) != 0 {
                self.halt("poweroff");
            }
        } else if port == 0x64 && v == 0xfe {
            self.halt("reset");
        } else if port == 0x70 {
            self.rtc_index.store(v, Ordering::Relaxed);
        }
    }

    fn pio_in(&self, port: u16) -> u32 {
        if (layout::COM1_PORT..layout::COM1_PORT + 8).contains(&port) {
            let (v, rose) = self
                .serial
                .lock()
                .map(|mut s| s.read(port - layout::COM1_PORT))
                .unwrap_or((0xff, false));
            if rose {
                self.raise_gsi(layout::COM1_GSI);
            }
            u32::from(v)
        } else if (layout::PM1A_EVT_PORT..layout::PM1A_EVT_PORT + 4).contains(&port) {
            0
        } else if port == layout::PM1A_CNT_PORT {
            1 // SCI_EN: always in ACPI mode
        } else if port == 0x71 {
            let unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            u32::from(rtc::read(self.rtc_index.load(Ordering::Relaxed), unix))
        } else {
            u32::MAX
        }
    }

    fn slot(addr: u64) -> Option<(usize, u64)> {
        let off = addr.checked_sub(layout::MMIO_BASE)?;
        let i = (off / layout::MMIO_SIZE) as usize;
        (i < Slot::ALL.len()).then_some((i, off % layout::MMIO_SIZE))
    }

    fn mmio_read(&self, addr: u64, data: &mut [u8]) {
        data.fill(0);
        if let Some(off) = addr.checked_sub(layout::IOAPIC_ADDR).filter(|o| *o < 0x20) {
            let v = self.ioapic.lock().map_or(0, |a| a.read(off));
            let n = data.len().min(4);
            data[..n].copy_from_slice(&v.to_le_bytes()[..n]);
        } else if let Some((i, off)) = Self::slot(addr) {
            if let Ok(mut t) = self.transports[i].lock() {
                t.read(off, data);
            }
        }
    }

    fn mmio_write(&self, addr: u64, data: &[u8]) {
        if let Some(off) = addr.checked_sub(layout::IOAPIC_ADDR).filter(|o| *o < 0x20) {
            let mut b = [0u8; 4];
            let n = data.len().min(4);
            b[..n].copy_from_slice(&data[..n]);
            let d = self
                .ioapic
                .lock()
                .ok()
                .and_then(|mut a| a.write(off, u32::from_le_bytes(b)));
            self.deliver(d);
            return;
        }
        let Some((i, off)) = Self::slot(addr) else {
            return;
        };
        let Ok(mut t) = self.transports[i].lock() else {
            return;
        };
        let Some(q) = t.write(off, data) else { return };
        let slot = Slot::ALL[i];
        if matches!(slot, Slot::Net | Slot::Vsock) {
            // Sockets live on the device thread.
            drop(t);
            self.kick.notify();
        } else if t.notify(q, &*self.ram) {
            drop(t);
            self.raise(i);
        }
    }

    /// Carry out one exit of processor `vp`. An error stops the machine.
    fn serve(&self, vp: u32, exit: Exit) -> Result<(), String> {
        match exit {
            Exit::Io {
                port,
                size,
                write,
                rax,
                string,
                next,
            } => {
                if string {
                    return Err(format!(
                        "string I/O on port {port:#x}: this backend does not carry it out"
                    ));
                }
                let mask = if size >= 4 {
                    0xffff_ffff
                } else {
                    (1u64 << (u32::from(size) * 8)) - 1
                };
                let mut new = rax;
                if write {
                    self.pio_out(port, size, (rax & mask) as u32);
                } else {
                    let v = u64::from(self.pio_in(port)) & mask;
                    // A 32-bit `in` clears the upper half of rax; narrower ones keep the rest.
                    new = if size >= 4 { v } else { (rax & !mask) | v };
                }
                self.part
                    .set(vp, &[sys::RIP, sys::RAX], &[Val::r64(next), Val::r64(new)])
            }
            Exit::Memory {
                gpa,
                bytes,
                n,
                rip,
                long,
                ..
            } => {
                let code = &bytes[..usize::from(n)];
                let Some(a) = insn::decode(code, long) else {
                    return Err(format!(
                        "device access at {gpa:#x} by an instruction this backend does not decode \
                         (rip {rip:#x}: {code:02x?})"
                    ));
                };
                let next = Val::r64(rip + u64::from(a.len));
                let len = usize::from(a.bytes);
                match a.kind {
                    insn::Kind::Load { reg, width, signed } => {
                        let mut data = [0u8; 8];
                        self.mmio_read(gpa, &mut data[..len]);
                        let name = sys::Name::from(reg.index);
                        let old = self.part.get(vp, &[name])?[0].lo;
                        let new = insn::loaded(
                            old,
                            u64::from_le_bytes(data),
                            a.bytes,
                            reg,
                            width,
                            signed,
                        );
                        self.part.set(vp, &[sys::RIP, name], &[next, Val::r64(new)])
                    }
                    kind => {
                        let src = match kind {
                            insn::Kind::StoreReg(r) => {
                                self.part.get(vp, &[sys::Name::from(r.index)])?[0].lo
                            }
                            _ => 0,
                        };
                        let v = insn::stored(kind, a.bytes, src);
                        self.mmio_write(gpa, &v.to_le_bytes()[..len]);
                        self.part.set(vp, &[sys::RIP], &[next])
                    }
                }
            }
            // The platform's local APIC waits out a `hlt` itself; if one reaches here, yield.
            Exit::Halt => {
                std::thread::yield_now();
                Ok(())
            }
            Exit::Canceled => Ok(()),
            Exit::Shutdown => {
                self.halt("shutdown (triple fault or reboot)");
                Ok(())
            }
            Exit::Other { reason, rip } => Err(format!(
                "the processor stopped for a reason this backend does not handle \
                 (exit reason {reason:#x} at rip {rip:#x})"
            )),
        }
    }
}

/// The handshake between the controller and one vCPU thread.
#[derive(Default)]
struct Ctl {
    state: Mutex<CtlState>,
    cv: Condvar,
}

#[derive(Default)]
struct CtlState {
    pause: bool,
    paused: bool,
}

struct VcpuThread {
    handle: JoinHandle<()>,
    ctl: Arc<Ctl>,
}

fn run_vcpu(vp: u32, bus: Arc<Bus>, ctl: Arc<Ctl>, ready: Arc<std::sync::Barrier>) {
    ready.wait();
    loop {
        if bus.stop.load(Ordering::SeqCst) {
            return;
        }
        {
            let mut s = ctl
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if s.pause {
                s.paused = true;
                ctl.cv.notify_all();
                while s.pause && !bus.stop.load(Ordering::SeqCst) {
                    s = ctl
                        .cv
                        .wait(s)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                s.paused = false;
                continue;
            }
        }
        match bus.part.run(vp).and_then(|exit| bus.serve(vp, exit)) {
            Ok(()) => {}
            Err(e) => bus.halt(&e),
        }
    }
}

fn device_loop(bus: &Bus) {
    let net = Slot::Net as usize;
    let vs = Slot::Vsock as usize;
    while !bus.stop.load(Ordering::SeqCst) {
        bus.kick.wait(Duration::from_millis(2));
        for i in [net, vs] {
            let raised = bus.transports[i]
                .lock()
                .is_ok_and(|mut t| t.notify(1, &*bus.ram) | t.poll(&*bus.ram));
            if raised {
                bus.raise(i);
            }
        }
    }
}

/// The machine on WHP.
pub struct WhpMachine {
    life: Lifecycle,
    #[allow(dead_code)]
    cfg: Config,
    bus: Arc<Bus>,
    vcpus: Vec<VcpuThread>,
    device: Option<JoinHandle<()>>,
    store: Arc<PackStore>,
    disk: Arc<Mutex<KappaDisk>>,
    workspace: Workspace,
    vsock: VsockHost,
    agent: Option<Stream>,
    display: Display,
    keys: InputHost,
    pointer: InputHost,
    forwards: Forwards,
    /// RAM names, ascending: the page, its digest, and where its piece sits in the pack.
    names: Arc<Vec<(u64, [u8; 32], u64)>>,
    /// Pages a wake read from the store before the guest ran.
    pages_fetched: u64,
    /// How long the last boot or wake took, to the agent's first answer.
    pub ready_after: Duration,
}

impl WhpMachine {
    /// Whether this computer can run the backend.
    #[must_use]
    pub fn available() -> bool {
        available()
    }

    fn assemble(
        cfg: Config,
        store: Arc<PackStore>,
        ram: Arc<GuestRam>,
        disk: KappaDisk,
        workspace: Workspace,
        vcpus: u32,
    ) -> Result<Self, MachineError> {
        if !available() {
            return Err(MachineError::NoHypervisor(
                "the Windows Hypervisor Platform is not enabled on this computer".into(),
            ));
        }
        let part = Arc::new(Partition::new(vcpus).map_err(MachineError::Host)?);
        // Each part of RAM (`layout::ram_parts`) at its own guest address.
        for (gpa, place, len) in layout::ram_parts(ram.len()) {
            // SAFETY: the allocation is committed and page-aligned, each part lies inside it,
            // and it outlives the partition: both live in the bus, where the partition is
            // declared (and so dropped) first.
            #[allow(unsafe_code)]
            unsafe {
                part.map(
                    ram.host_ptr().cast::<u8>().add(place as usize).cast(),
                    gpa,
                    len,
                    true,
                )
            }
            .map_err(MachineError::Host)?;
        }

        let disk = Arc::new(Mutex::new(disk));
        let vsock = VsockHost::new();
        let display = Display::new(cfg.display);
        let (keys, pointer) = (InputHost::default(), InputHost::default());
        let forwards = Forwards::default();
        // In `Slot` order.
        let transports = vec![
            Mutex::new(Transport::new(Box::new(Blk::new(disk.clone())))),
            Mutex::new(Transport::new(Box::new(P9::new(workspace.clone())))),
            Mutex::new(Transport::new(Box::new(Net::new(
                PolicyEgress::new(cfg.allow.clone()),
                forwards.clone(),
            )))),
            Mutex::new(Transport::new(Box::new(Vsock::new(vsock.clone())))),
            Mutex::new(Transport::new(Box::new(Gpu::new(display.clone())))),
            Mutex::new(Transport::new(Box::new(InputDevice::new(
                Kind::Keyboard,
                keys.clone(),
            )))),
            Mutex::new(Transport::new(Box::new(InputDevice::new(
                Kind::Pointer,
                pointer.clone(),
            )))),
        ];
        let mut serial = Serial::new();
        {
            let (echo, listeners) = (cfg.echo_console, cfg.listeners.clone());
            serial.set_sink(Box::new(move |b| {
                if echo {
                    use std::io::Write;
                    let _ = std::io::stderr().write_all(b);
                }
                listeners.call(b);
            }));
        }
        let bus = Arc::new(Bus {
            part,
            ram,
            vcpus,
            serial: Mutex::new(serial),
            ioapic: Mutex::new(IoApic::new()),
            rtc_index: AtomicU8::new(0),
            transports,
            kick: Arc::new(Kick::default()),
            stop: AtomicBool::new(false),
            why: Mutex::new(None),
        });
        {
            let k = bus.kick.clone();
            vsock.set_wake(Arc::new(move || k.notify()));
        }
        Ok(Self {
            life: Lifecycle::default(),
            cfg,
            bus,
            vcpus: Vec::new(),
            device: None,
            store,
            disk,
            workspace,
            vsock,
            agent: None,
            display,
            keys,
            pointer,
            forwards,
            names: Arc::new(Vec::new()),
            pages_fetched: 0,
            ready_after: Duration::ZERO,
        })
    }

    fn start(&mut self) -> Result<(), MachineError> {
        let n = self.bus.vcpus;
        let ready = Arc::new(std::sync::Barrier::new(n as usize + 1));
        for i in 0..n {
            let (bus, ctl, ready) = (self.bus.clone(), Arc::new(Ctl::default()), ready.clone());
            let c = ctl.clone();
            let handle = std::thread::Builder::new()
                .name(format!("hv-vcpu{i}"))
                .stack_size(1 << 20)
                .spawn(move || run_vcpu(i, bus, c, ready))
                .map_err(host("spawn vcpu"))?;
            self.vcpus.push(VcpuThread { handle, ctl });
        }
        let bus = self.bus.clone();
        self.device = Some(
            std::thread::Builder::new()
                .name("hv-devices".into())
                .stack_size(1 << 20)
                .spawn(move || device_loop(&bus))
                .map_err(host("spawn device thread"))?,
        );
        ready.wait();
        Ok(())
    }

    fn wait_agent(&mut self, t0: Instant, limit: Duration) -> Result<(), MachineError> {
        while t0.elapsed() < limit {
            if self.bus.stop.load(Ordering::SeqCst) {
                return Err(MachineError::Host(self.why()));
            }
            if let Some(mut s) = self.vsock.connect(agent_proto::PORT) {
                if agent_proto::call(&mut s, "", "", Duration::from_millis(500)).is_some() {
                    self.agent = Some(s);
                    self.ready_after = t0.elapsed();
                    self.life.on(Event::Ready);
                    return Ok(());
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        self.life.on(Event::Failed);
        Err(MachineError::Agent(format!("no answer within {limit:?}")))
    }

    fn why(&self) -> String {
        self.bus
            .why
            .lock()
            .ok()
            .and_then(|w| w.clone())
            .unwrap_or_else(|| "stopped".into())
    }

    /// Boot `base` cold: the kernel at its PVH entry, the initrd, the published disk.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    pub fn boot(cfg: Config, base: &Base) -> Result<Self, MachineError> {
        let t0 = Instant::now();
        let store = PackStore::shared(&cfg.store).map_err(store_err("open store"))?;
        // The store reads by its index, unverified: the kernel and the start files are compared
        // with their names, as a wake compares its manifest, before any byte is placed.
        let get = |k: &KappaLabel71, what: &'static str| -> Result<Vec<u8>, MachineError> {
            let bytes = store
                .get(k)
                .map_err(store_err(what))?
                .map(|b| b.to_vec())
                .ok_or_else(|| MachineError::Store(format!("{what} not in the store")))?;
            if hologram_space::kappa::address_bytes(&bytes) != *k {
                return Err(MachineError::Store(format!(
                    "the {what} is not what its name names"
                )));
            }
            Ok(bytes)
        };
        let elf = get(&base.kernel, "kernel")?;
        let kernel = boot::Kernel::parse(&elf).map_err(|e| MachineError::Boot(format!("{e:?}")))?;
        let initrd = get(&base.initrd, "initrd")?;
        let mem = (cfg.mem_mib << 20).min(layout::MAX_RAM);
        let ram = Arc::new(GuestRam::new(mem).map_err(host("guest memory"))?);
        for &(paddr, off, n) in &kernel.segments {
            ram.write(paddr, &elf[off..off + n])
                .map_err(|_| MachineError::Boot("kernel segment outside RAM".into()))?;
        }
        // Under the device window, where the kernel's early code reaches it.
        let initrd_at = (mem.min(layout::LOW_RAM) - initrd.len() as u64) & !(PAGE - 1);
        if initrd_at < kernel.end {
            return Err(MachineError::Boot(
                "the initrd does not fit above the kernel".into(),
            ));
        }
        ram.write(initrd_at, &initrd)
            .map_err(|_| MachineError::Boot("initrd".into()))?;
        let writes = boot::start_info(mem, initrd_at, initrd.len() as u64, layout::CMDLINE)
            .into_iter()
            .chain(boot::acpi_tables(cfg.vcpus))
            .chain(std::iter::once((
                layout::GDT_ADDR,
                boot::gdt().iter().flat_map(|g| g.to_le_bytes()).collect(),
            )));
        for (at, b) in writes {
            ram.write(at, &b)
                .map_err(|_| MachineError::Boot("boot structures".into()))?;
        }
        drop(elf);
        drop(initrd);
        let disk = open_disk(
            &cfg,
            &store,
            base.disk,
            base.disk_tree,
            &base.disk_path,
            &Vec::new(),
            None,
            None,
        )?;
        store.forget_index();
        let workspace: Workspace =
            Arc::new(Mutex::new(hologram_emulator::emulator::ninep::Fs9p::new()));
        let vcpus = cfg.vcpus;
        let mut m = Self::assemble(cfg, store, ram, disk, workspace, vcpus)?;
        enter(&m.bus.part, kernel.pvh_entry).map_err(MachineError::Host)?;
        m.life.on(Event::Wake);
        m.start()?;
        m.wait_agent(t0, Duration::from_secs(60))?;
        Ok(m)
    }

    /// Wake the machine named by `snapshot`; its base disk's bytes are at `disk_path`. Every
    /// named page is read from the store and checked against its name before the guest runs
    /// (this backend does not yet fetch pages on first touch, as the KVM backend does).
    ///
    /// # Errors
    ///
    /// [`MachineError`]. A machine that slept on another backend is refused by name.
    pub fn wake(cfg: Config, snapshot: &Snapshot, disk_path: &Path) -> Result<Self, MachineError> {
        let t0 = Instant::now();
        let store = PackStore::shared(&cfg.store).map_err(store_err("open store"))?;
        let located = store.read_locator(snapshot);
        let bytes = match &located {
            Some((m, _, _)) => m.clone(),
            None => store
                .get(snapshot)
                .map_err(store_err("manifest"))?
                .ok_or_else(|| MachineError::Store("manifest not in the store".into()))?
                .to_vec(),
        };
        if hologram_space::kappa::address_bytes(&bytes) != *snapshot {
            return Err(MachineError::Store(
                "the manifest is not what its name names".into(),
            ));
        }
        let man = Manifest::decode(&bytes).map_err(store_err("manifest"))?;
        drop(bytes);
        if man.backend != BACKEND {
            return Err(MachineError::Boot(format!(
                "whp.backend: this machine slept on {}, and wakes only there",
                String::from_utf8_lossy(&man.backend)
            )));
        }
        let offsets: Vec<u64> =
            match located.filter(|(_, o, _)| o.len() == man.ram.len() + man.disk_blocks.len()) {
                Some((_, o, _)) => o,
                None => man
                    .ram
                    .iter()
                    .chain(&man.disk_blocks)
                    .map(|(_, d)| {
                        store.locate(d).map(|l| l.0).ok_or_else(|| {
                            MachineError::Store("a named piece is not in the store".into())
                        })
                    })
                    .collect::<Result<_, _>>()?,
            };
        let (ram_off, disk_off) = offsets.split_at(man.ram.len());
        let names: Arc<Vec<(u64, [u8; 32], u64)>> = Arc::new(
            man.ram
                .iter()
                .zip(ram_off)
                .map(|((p, d), o)| (*p, *d, *o))
                .collect(),
        );
        let ram = Arc::new(GuestRam::new(man.mem_bytes).map_err(host("guest memory"))?);
        fill(&ram, &names, &store)?;
        let disk = open_disk(
            &cfg,
            &store,
            man.disk_base,
            man.disk_tree,
            disk_path,
            &man.disk_blocks,
            Some(disk_off),
            Some(snapshot),
        )?;
        store.forget_index();
        let workspace: Workspace =
            Arc::new(Mutex::new(hologram_emulator::emulator::ninep::Fs9p::new()));
        let mut cfg = cfg;
        cfg.mem_mib = man.mem_bytes >> 20;
        cfg.vcpus = man.vcpus;
        let mut m = Self::assemble(cfg, store, ram, disk, workspace, man.vcpus)?;
        m.pages_fetched = names.len() as u64;
        m.names = names;
        m.restore_machine(&man.machine)?;
        m.restore_devices(&man.devices)?;
        m.life.on(Event::Wake);
        m.start()?;
        // A screen of another size than the one it slept with: the guest is told now.
        m.bus.poll(Slot::Gpu);
        drop(man);
        m.wait_agent(t0, Duration::from_secs(30))?;
        Ok(m)
    }

    fn restore_machine(&self, b: &[u8]) -> Result<(), MachineError> {
        let bad = || MachineError::Store("machine state".into());
        let part = &self.bus.part;
        let mut r = Reader::new(b);
        let ioapic =
            IoApic::restore(&mut Reader::new(r.bytes().map_err(|_| bad())?)).ok_or_else(bad)?;
        *self.bus.ioapic.lock().map_err(|_| bad())? = ioapic;
        let reference = r.u64().map_err(|_| bad())?;
        let tsc = r.u64().map_err(|_| bad())?;
        part.set_reference_time(reference)
            .map_err(MachineError::Host)?;
        for vp in 0..self.bus.vcpus {
            vcpu::restore(part, vp, r.bytes().map_err(|_| bad())?).map_err(MachineError::Host)?;
        }
        // Every processor's counter continues from the one sleeping value, each advanced by
        // the host's own counter for the time the loop took, so they stay equal.
        let first = sys::host_tsc();
        for vp in 0..self.bus.vcpus {
            let now = tsc.wrapping_add(sys::host_tsc().wrapping_sub(first));
            part.set(vp, &[vcpu::TSC], &[Val::r64(now)])
                .map_err(MachineError::Host)?;
        }
        Ok(())
    }

    fn restore_devices(&self, b: &[u8]) -> Result<(), MachineError> {
        let bad = || MachineError::Store("device state".into());
        let mut r = Reader::new(b);
        self.bus
            .serial
            .lock()
            .map_err(|_| bad())?
            .restore(&mut r)
            .ok_or_else(bad)?;
        for t in &self.bus.transports {
            t.lock()
                .map_err(|_| bad())?
                .restore(&mut r)
                .ok_or_else(bad)?;
        }
        Ok(())
    }

    /// Stop every processor between two instructions; they wait until the machine ends.
    fn pause(&self) -> Result<(), MachineError> {
        let poisoned = |_| MachineError::Host("poisoned".into());
        for t in &self.vcpus {
            t.ctl.state.lock().map_err(poisoned)?.pause = true;
        }
        for (i, t) in self.vcpus.iter().enumerate() {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                self.bus.part.cancel(i as u32);
                let s = t.ctl.state.lock().map_err(poisoned)?;
                let (s, _) = t
                    .ctl
                    .cv
                    .wait_timeout(s, Duration::from_millis(1))
                    .map_err(|_| MachineError::Host("poisoned".into()))?;
                if s.paused {
                    break;
                }
                if Instant::now() > deadline {
                    return Err(MachineError::Host("a processor did not pause".into()));
                }
            }
        }
        Ok(())
    }

    fn halt_threads(&mut self) {
        self.bus.stop.store(true, Ordering::SeqCst);
        self.bus.kick.notify();
        for (i, t) in self.vcpus.drain(..).enumerate() {
            t.ctl.cv.notify_all();
            while !t.handle.is_finished() {
                self.bus.part.cancel(i as u32);
                t.ctl.cv.notify_all();
                std::thread::sleep(Duration::from_millis(1));
            }
            let _ = t.handle.join();
        }
        if let Some(d) = self.device.take() {
            let _ = d.join();
        }
    }

    /// Wait until the console's recent output contains `needle`.
    pub fn wait_console(&self, needle: &[u8], limit: Duration) -> bool {
        let t0 = Instant::now();
        while t0.elapsed() < limit {
            if self.bus.serial.lock().is_ok_and(|s| {
                let (a, b) = s.tail.as_slices();
                let mut v = a.to_vec();
                v.extend_from_slice(b);
                v.windows(needle.len()).any(|w| w == needle)
            }) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        false
    }

    /// Forget the console output so far.
    pub fn clear_console(&self) {
        if let Ok(mut s) = self.bus.serial.lock() {
            s.tail.clear();
        }
    }

    /// What the store has done since this machine started.
    #[must_use]
    pub fn read_stats(&self) -> Stats {
        let d = self.disk.lock().map(|d| d.stats).unwrap_or_default();
        Stats {
            pages_fetched: self.pages_fetched,
            bytes_read: self.pages_fetched * PAGE + d.named_bytes_read,
            base_bytes_read: d.base_bytes_read,
            ..Stats::default()
        }
    }

    /// Physical memory this process holds apart from guest RAM, and what guest RAM holds: the
    /// process's working set, less the pages of it that are guest RAM.
    #[must_use]
    pub fn monitor_rss(&self) -> Option<(u64, u64)> {
        let guest = self.bus.ram.resident();
        Some((mem::working_set()?.saturating_sub(guest), guest))
    }

    /// Run `cmd` in `cwd` through the guest agent.
    ///
    /// # Errors
    ///
    /// [`MachineError::Agent`] when the agent does not answer.
    pub fn run_cmd(
        &mut self,
        cmd: &str,
        cwd: &str,
        timeout: Duration,
    ) -> Result<Output, MachineError> {
        if self.agent.is_none() {
            self.agent = self.vsock.connect(agent_proto::PORT);
        }
        let s = self
            .agent
            .as_mut()
            .ok_or_else(|| MachineError::Agent("no stream".into()))?;
        match agent_proto::call(s, cmd, cwd, timeout) {
            Some(o) => Ok(o),
            None => {
                self.agent = None;
                Err(MachineError::Agent(format!("no answer within {timeout:?}")))
            }
        }
    }

    /// Type into the serial console.
    pub fn type_bytes(&self, bytes: &[u8]) {
        let rose = self
            .bus
            .serial
            .lock()
            .map(|mut s| s.push_input(bytes))
            .unwrap_or(false);
        if rose {
            self.bus.raise_gsi(layout::COM1_GSI);
        }
    }

    /// The console's recent output.
    #[must_use]
    pub fn console_tail(&self) -> Vec<u8> {
        self.bus
            .serial
            .lock()
            .map(|s| s.tail.iter().copied().collect())
            .unwrap_or_default()
    }

    /// The workspace.
    #[must_use]
    pub fn workspace(&self) -> Workspace {
        self.workspace.clone()
    }

    /// The screen's host side.
    #[must_use]
    pub fn display(&self) -> Display {
        self.display.clone()
    }

    /// The rectangles of the screen that changed since the last look (`whole`: all of it).
    #[must_use]
    pub fn look(&self, whole: bool) -> Frame {
        self.display.look(&*self.bus.ram, whole)
    }

    /// [`WhpMachine::look`] with the changed tiles written into `out`, a buffer the caller keeps
    /// (see `Display::look_tiles`).
    #[must_use]
    pub fn look_tiles(&self, whole: bool, out: &mut Vec<u8>) -> Frame {
        self.display.look_tiles(&*self.bus.ram, whole, out)
    }

    /// Offer the guest a screen of another size, and tell it now.
    pub fn resize(&self, width: u32, height: u32) {
        self.display.resize(width, height);
        self.bus.poll(Slot::Gpu);
    }

    /// Deliver `input` now. `false` when the guest has taken nothing for so long that the queue
    /// is full.
    pub fn send_input(&self, input: Input) -> bool {
        let (host, slot) = if input.is_key() {
            (&self.keys, Slot::Keys)
        } else {
            (&self.pointer, Slot::Pointer)
        };
        let taken = host.push(input);
        self.bus.poll(slot);
        taken
    }

    /// The ports forwarded to the guest.
    #[must_use]
    pub fn forwards(&self) -> Forwards {
        self.forwards.clone()
    }

    /// Sleep now (the caller has asked the model).
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    pub fn sleep_now(&mut self) -> Result<(Snapshot, Stats), MachineError> {
        self.life.on(Event::Sleep);
        let r = self.sleep_inner();
        if r.is_err() {
            self.life.on(Event::Failed);
        }
        r
    }

    fn sleep_inner(&mut self) -> Result<(Snapshot, Stats), MachineError> {
        let written_before = self.store.bytes_written();
        let mut stats = self.read_stats();
        self.agent = None;
        self.pause()?;
        // No device may write RAM past this point: the device thread ends.
        self.bus.stop.store(true, Ordering::SeqCst);
        self.bus.kick.notify();
        if let Some(d) = self.device.take() {
            let _ = d.join();
        }
        self.vsock.drop_all();

        let part = self.bus.part.clone();
        part.suspend_time().map_err(MachineError::Host)?;
        let mut machine = Vec::new();
        let put = |o: &mut Vec<u8>, b: &[u8]| {
            o.extend_from_slice(&(b.len() as u64).to_le_bytes());
            o.extend_from_slice(b);
        };
        put(
            &mut machine,
            &self
                .bus
                .ioapic
                .lock()
                .map_err(|_| MachineError::Host("ioapic".into()))?
                .save(),
        );
        machine.extend_from_slice(
            &part
                .reference_time()
                .map_err(MachineError::Host)?
                .to_le_bytes(),
        );
        let tsc = part.get(0, &[vcpu::TSC]).map_err(MachineError::Host)?[0].lo;
        machine.extend_from_slice(&tsc.to_le_bytes());
        for vp in 0..self.bus.vcpus {
            put(
                &mut machine,
                &vcpu::save(&part, vp).map_err(MachineError::Host)?,
            );
        }

        // The pages to look at: those the guest wrote since the partition mapped them (the
        // platform's dirty bitmap) and those the host wrote. Each is hashed and kept unless
        // its name is unchanged.
        let ram = self.bus.ram.clone();
        // Each part's bitmap, laid end to end: a part begins on a whole word of it (`LOW_RAM`
        // is a multiple of 64 pages), so page numbers stay places in RAM.
        let mut dirty = Vec::with_capacity((ram.len() / PAGE).div_ceil(64) as usize);
        for (gpa, place, len) in layout::ram_parts(ram.len()) {
            dirty.resize((place / PAGE / 64) as usize, 0);
            dirty.extend(part.dirty(gpa, len).map_err(MachineError::Host)?);
        }
        for (w, h) in dirty.iter_mut().zip(ram.take_host_dirty()) {
            *w |= h;
        }
        let pages: Vec<u64> = dirty
            .iter()
            .enumerate()
            .flat_map(|(i, w)| {
                let w = *w;
                (0..64)
                    .filter(move |b| w & (1 << b) != 0)
                    .map(move |b| i as u64 * 64 + b)
            })
            .filter(|p| *p < ram.len() / PAGE)
            .collect();
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(8);
        let chunk = pages.len().div_ceil(threads).max(1);
        let store = self.store.clone();
        let old = self.names.clone();
        let results: Vec<Vec<Looked>> = std::thread::scope(|sc| {
            let hs: Vec<_> = pages
                .chunks(chunk)
                .map(|part| {
                    let (ram, store, old) = (ram.clone(), store.clone(), old.clone());
                    sc.spawn(move || {
                        let mut buf = Box::new([0u8; PAGE as usize]);
                        part.iter()
                            .map(|&i| {
                                if ram.read_page(i, &mut buf).is_err() || kappa::is_zero(&buf[..]) {
                                    return (i, None);
                                }
                                let d = kappa::digest(&buf[..]);
                                // Unchanged since it was named: nothing to store.
                                if let Ok(k) = old.binary_search_by_key(&i, |n| n.0) {
                                    if old[k].1 == d {
                                        return (i, Some((d, old[k].2)));
                                    }
                                }
                                match store.put_hashed(&d, &buf[..]) {
                                    Ok((off, _)) => (i, Some((d, off))),
                                    // Not stored: the page cannot be named, so the sleep fails below.
                                    Err(_) => (i, Some((d, u64::MAX))),
                                }
                            })
                            .collect()
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().unwrap_or_default())
                .collect()
        });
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
        self.names = Arc::new(merged);
        stats.pages_hashed = pages.len() as u64;
        if self.names.iter().any(|n| n.2 == u64::MAX) {
            return Err(MachineError::Store("a page could not be stored".into()));
        }

        // The disk is saved first (a save that fails fails the sleep), so the sleep names the
        // saved blocks, and records the mark it was made over.
        let (blocks, block_offsets, hashed, mark) = {
            let mut d = self
                .disk
                .lock()
                .map_err(|_| MachineError::Host("disk".into()))?;
            d.flush().map_err(MachineError::from)?;
            let mark = d.mark_kappa().map_err(MachineError::from)?;
            let (b, o, h) = d.sleep_names().map_err(store_err("disk"))?;
            (b, o, h, mark)
        };
        stats.blocks_hashed = hashed;

        let mut devices = self
            .bus
            .serial
            .lock()
            .map_err(|_| MachineError::Host("serial".into()))?
            .save();
        for t in &self.bus.transports {
            devices.extend_from_slice(
                &t.lock()
                    .map_err(|_| MachineError::Host("device".into()))?
                    .save(),
            );
        }

        let (base, tree, disk_bytes) = {
            let d = self
                .disk
                .lock()
                .map_err(|_| MachineError::Host("disk".into()))?;
            (d.base_kappa, d.tree_kappa, d.len())
        };
        let man = Manifest {
            mem_bytes: ram.len(),
            vcpus: self.bus.vcpus,
            backend: BACKEND.to_vec(),
            machine,
            devices,
            disk_base: base,
            disk_tree: tree,
            disk_bytes,
            disk_blocks: blocks,
            ram: self.names.iter().map(|(i, d, _)| (*i, *d)).collect(),
        };
        let bytes = man.encode();
        let k = self
            .store
            .put("blake3", &bytes)
            .map_err(store_err("manifest"))?;
        let offsets: Vec<u64> = self
            .names
            .iter()
            .map(|n| n.2)
            .chain(block_offsets)
            .collect();
        self.store
            .write_locator(&k, &offsets, &[])
            .map_err(host("locator"))?;
        if let Some(m) = &mark {
            self.store.mark_locator(&k, m).map_err(host("locator"))?;
        }
        self.store.flush().map_err(store_err("flush"))?;
        self.store.forget_index();
        stats.pages_named = man.ram.len() as u64;
        stats.manifest_bytes = bytes.len() as u64;
        stats.bytes_written = self.store.bytes_written() - written_before;
        self.halt_threads();
        self.life.on(Event::Slept);
        Ok((k, stats))
    }

    /// Replace the workspace with one saved in the emulator's encoding.
    pub fn adopt_workspace(&self, saved: &[u8]) {
        if let (Some(fs), Ok(mut w)) = (
            hologram_emulator::emulator::ninep::from_snapshot(saved),
            self.workspace.lock(),
        ) {
            *w = fs;
        }
    }

    /// Power off now, keeping nothing.
    pub fn power_off(&mut self) {
        self.halt_threads();
    }
}

impl Drop for WhpMachine {
    fn drop(&mut self) {
        self.halt_threads();
    }
}

/// Read every named page from the store into `ram`, each checked against its name.
///
/// Pages are taken in pack order and read in runs: one read call for pages that sit within
/// [`RUN`] bytes of each other, since a call a page is slow (Windows lets one read at a time
/// through a file handle, so more threads would not help).
fn fill(
    ram: &Arc<GuestRam>,
    names: &Arc<Vec<(u64, [u8; 32], u64)>>,
    store: &Arc<PackStore>,
) -> Result<(), MachineError> {
    /// The most one read call covers.
    const RUN: u64 = 4 << 20;
    let mut order: Vec<u32> = (0..names.len() as u32).collect();
    order.sort_unstable_by_key(|&i| names[i as usize].2);
    // Runs of `order`: (first, one past last).
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut first = 0;
    for k in 1..=order.len() {
        let start = names[order[first] as usize].2;
        if k == order.len() || names[order[k] as usize].2 + PAGE - start > RUN {
            runs.push((first, k));
            first = k;
        }
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let (order, runs, next) = (&order, &runs, &next);
    let bad: Option<u64> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(move || {
                    let mut buf = vec![0u8; RUN as usize];
                    loop {
                        let &(a, b) = runs.get(next.fetch_add(1, Ordering::Relaxed))?;
                        let start = names[order[a] as usize].2;
                        let end = names[order[b - 1] as usize].2 + PAGE;
                        let span = &mut buf[..(end - start) as usize];
                        if store.read_into(start, span).is_err() {
                            return Some(names[order[a] as usize].0);
                        }
                        for &i in &order[a..b] {
                            let (p, d, off) = names[i as usize];
                            let page = &span[(off - start) as usize..][..PAGE as usize];
                            // `hvPage`, the rule the KVM pager asks too: only a page that is its
                            // name is loaded; any other refuses the wake, naming the page.
                            if crate::policy::page(true, true, kappa::digest(page) == d)
                                != crate::policy::Page::Fill
                                || ram.load(p * PAGE, page).is_err()
                            {
                                return Some(p);
                            }
                        }
                    }
                })
            })
            .collect();
        hs.into_iter()
            .find_map(|h| h.join().unwrap_or(Some(u64::MAX)))
    });
    match bad {
        None => Ok(()),
        Some(p) => Err(MachineError::Store(format!(
            "page {p} is missing from the store or is not what its name names"
        ))),
    }
}

/// Put the boot processor at the PVH entry: 32-bit protected mode, paging off, `ebx` holding
/// the address of `hvm_start_info`.
fn enter(part: &Partition, entry: u32) -> Result<(), String> {
    let data = Val::segment(0, 0xffff_ffff, 0x10, 0xc093);
    part.set(
        0,
        &[
            sys::CS,
            sys::DS,
            sys::ES,
            sys::FS,
            sys::GS,
            sys::SS,
            sys::TR,
            sys::GDTR,
            sys::IDTR,
            sys::CR0,
            sys::CR3,
            sys::CR4,
            sys::EFER,
            sys::RFLAGS,
            sys::RBX,
            sys::RIP,
        ],
        &[
            Val::segment(0, 0xffff_ffff, 0x08, 0xc09b),
            data,
            data,
            data,
            data,
            data,
            Val::segment(0, 0x67, 0x18, 0x8b),
            Val::table(layout::GDT_ADDR, 31),
            Val::table(0, 0),
            Val::r64(0x11), // PE | ET
            Val::r64(0),
            Val::r64(0),
            Val::r64(0),
            Val::r64(2),
            Val::r64(layout::START_INFO_ADDR),
            Val::r64(u64::from(entry)),
        ],
    )
}

impl crate::machine::Engine for WhpMachine {
    fn boot(cfg: Config, base: &Base) -> Result<Self, MachineError> {
        WhpMachine::boot(cfg, base)
    }
    fn wake(cfg: Config, snapshot: &Snapshot, disk_path: &Path) -> Result<Self, MachineError> {
        WhpMachine::wake(cfg, snapshot, disk_path)
    }
    fn run_cmd(&mut self, cmd: &str, cwd: &str, timeout: Duration) -> Result<Output, MachineError> {
        WhpMachine::run_cmd(self, cmd, cwd, timeout)
    }
    fn commands(&self) -> Option<crate::agent_proto::Commands> {
        Some(crate::agent_proto::Commands::new(self.vsock.clone()))
    }
    fn type_bytes(&self, bytes: &[u8]) {
        WhpMachine::type_bytes(self, bytes);
    }
    fn console_tail(&self) -> Vec<u8> {
        WhpMachine::console_tail(self)
    }
    fn workspace(&self) -> Workspace {
        WhpMachine::workspace(self)
    }
    fn adopt_workspace(&self, saved: &[u8]) {
        WhpMachine::adopt_workspace(self, saved);
    }
    fn sleep_now(&mut self) -> Result<(Snapshot, Stats), MachineError> {
        WhpMachine::sleep_now(self)
    }
    fn halted(&self) -> Option<String> {
        // Stopped by itself: every such stop names its reason; a sleep's own end of the devices
        // names none.
        self.bus.why.lock().ok().and_then(|w| w.clone())
    }

    fn ended(&self) -> bool {
        self.bus.stop.load(Ordering::SeqCst) && self.halted().is_none()
    }

    fn power_off(&mut self) {
        WhpMachine::power_off(self);
    }
    fn display(&self) -> Display {
        WhpMachine::display(self)
    }
    fn look(&self, whole: bool) -> Frame {
        WhpMachine::look(self, whole)
    }
    fn look_tiles(&self, whole: bool, out: &mut Vec<u8>) -> Frame {
        WhpMachine::look_tiles(self, whole, out)
    }
    fn resize(&self, width: u32, height: u32) {
        WhpMachine::resize(self, width, height);
    }
    fn send_input(&self, input: Input) -> bool {
        WhpMachine::send_input(self, input)
    }
    fn forwards(&self) -> Forwards {
        WhpMachine::forwards(self)
    }
}
