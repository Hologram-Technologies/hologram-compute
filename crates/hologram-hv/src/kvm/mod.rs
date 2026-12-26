//! The KVM backend (Linux, x86-64): the machine on the computer's own hypervisor.
//!
//! One VM, one memory slot with dirty logging, the in-kernel PIC, I/O APIC and PIT, one thread
//! per vCPU, one device thread (network and vsock), and on a wake one pager thread. The vCPU
//! threads serve MMIO and port exits themselves: the console, the PM1 registers, and virtio-blk
//! and virtio-9p requests run where the exit happened; virtio-net and virtio-vsock are handed to
//! the device thread, the only thread allowed sockets. The screen's commands run on the vCPU
//! that sent them; a look copies the changed rectangles on the caller's thread, and a key or
//! pointer event is written into the guest's buffer on the caller's thread too.

pub mod mem;
pub mod native;
pub mod seccomp;
pub mod vcpu;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hologram_space::{KappaLabel71, KappaStore};
use kvm_bindings::{
    kvm_clock_data, kvm_irqchip, kvm_pit_config, kvm_pit_state2, kvm_userspace_memory_region,
    CpuId, KVM_IRQCHIP_IOAPIC, KVM_IRQCHIP_PIC_MASTER, KVM_IRQCHIP_PIC_SLAVE,
    KVM_MEM_LOG_DIRTY_PAGES, KVM_PIT_SPEAKER_DUMMY,
};
use kvm_ioctls::{Kvm, VcpuExit, VcpuFd, VmFd};
use vmm_sys_util::eventfd::EventFd;
use zerocopy::{AsBytes, FromBytes};

use crate::agent_proto;
use crate::base::open_disk;
pub use crate::base::{import, load_base, workspace_of};
use crate::boot;
use crate::disk::KappaDisk;
use crate::kappa::{self, Manifest, Reader};
use crate::layout::{self, Slot, PAGE};
use crate::machine::{Base, Config, Lifecycle, MachineError, Output, Snapshot, Stats};
use crate::pack::PackStore;
use crate::policy::{self, Event};
use crate::virtio::blk::Blk;
use crate::virtio::fs::{Workspace, P9};
use crate::virtio::gpu::{Display, Frame, Gpu};
use crate::virtio::input::{Input, InputDevice, InputHost, Kind};
use crate::virtio::net::{Forwards, Net, PolicyEgress};
use crate::virtio::serial::Serial;
use crate::virtio::vsock::{Stream, Vsock, VsockHost};
use crate::virtio::{Device, GuestMem, Transport};
use mem::{GuestRam, Pager};

const BACKEND: &[u8] = b"kvm-x86_64";

/// A page looked at by a sleep: its index and, unless it is zero, its digest and pack offset.
type Looked = (u64, Option<([u8; 32], u64)>);

fn host<E: std::fmt::Display>(what: &'static str) -> impl Fn(E) -> MachineError {
    move |e| MachineError::Host(format!("{what}: {e}"))
}
fn store_err<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> MachineError {
    move |e| MachineError::Store(format!("{what}: {e:?}"))
}

/// Everything the exits touch.
struct Bus {
    ram: Arc<GuestRam>,
    serial: Mutex<Serial>,
    com1: EventFd,
    transports: Vec<Mutex<Transport>>,
    irqs: Vec<EventFd>,
    kick: EventFd,
    stop: AtomicBool,
    why: Mutex<Option<String>>,
    /// How many processor threads may still run a guest step.
    running: std::sync::atomic::AtomicU32,
    /// Whether the screen device's work is done on its own thread, not the processor's that
    /// rang it (the 3D device: the host may draw for milliseconds, and the guest should not
    /// stand still for them).
    gpu_later: bool,
    /// Set when the guest rang the screen device and its thread has not yet taken the work.
    gpu_due: (Mutex<bool>, Condvar),
}

impl Bus {
    fn halt(&self, why: &str) {
        if let Ok(mut w) = self.why.lock() {
            w.get_or_insert_with(|| why.to_string());
        }
        self.stop.store(true, Ordering::SeqCst);
        let _ = self.kick.write(1);
    }

    fn raise(&self, slot: usize) {
        let _ = self.irqs[slot].write(1);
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

    fn pio_out(&self, port: u16, data: &[u8]) {
        let v = data.first().copied().unwrap_or(0);
        if (layout::COM1_PORT..layout::COM1_PORT + 8).contains(&port) {
            let rose = self
                .serial
                .lock()
                .map(|mut s| s.write(port - layout::COM1_PORT, v))
                .unwrap_or(false);
            if rose {
                let _ = self.com1.write(1);
            }
        } else if port == layout::PM1A_CNT_PORT || port == layout::PM1A_CNT_PORT + 1 {
            let w = if data.len() >= 2 {
                u16::from_le_bytes([data[0], data[1]])
            } else {
                u16::from(v) << ((port - layout::PM1A_CNT_PORT) * 8)
            };
            if w & (1 << 13) != 0 {
                self.halt("poweroff");
            }
        } else if port == 0x64 && v == 0xfe {
            self.halt("reset");
        }
    }

    fn pio_in(&self, port: u16, data: &mut [u8]) {
        if (layout::COM1_PORT..layout::COM1_PORT + 8).contains(&port) {
            let (v, rose) = self
                .serial
                .lock()
                .map(|mut s| s.read(port - layout::COM1_PORT))
                .unwrap_or((0xff, false));
            data.fill(0);
            data[0] = v;
            if rose {
                let _ = self.com1.write(1);
            }
        } else if (layout::PM1A_EVT_PORT..layout::PM1A_EVT_PORT + 4).contains(&port) {
            data.fill(0);
        } else if port == layout::PM1A_CNT_PORT {
            data.fill(0);
            data[0] = 1; // SCI_EN: always in ACPI mode
        } else {
            data.fill(0xff);
        }
    }

    fn slot(addr: u64) -> Option<(usize, u64)> {
        let off = addr.checked_sub(layout::MMIO_BASE)?;
        let i = (off / layout::MMIO_SIZE) as usize;
        (i < Slot::ALL.len()).then_some((i, off % layout::MMIO_SIZE))
    }

    fn mmio_read(&self, addr: u64, data: &mut [u8]) {
        data.fill(0);
        if let Some((i, off)) = Self::slot(addr) {
            if let Ok(mut t) = self.transports[i].lock() {
                t.read(off, data);
            }
        }
    }

    fn mmio_write(&self, addr: u64, data: &[u8]) {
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
            let _ = self.kick.write(1);
        } else if self.gpu_later && matches!(slot, Slot::Gpu) {
            drop(t);
            if let Ok(mut due) = self.gpu_due.0.lock() {
                *due = true;
            }
            self.gpu_due.1.notify_one();
        } else if t.notify(q, &*self.ram) {
            drop(t);
            self.raise(i);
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
    /// A pause is asked.
    pause: bool,
    /// This processor has stopped and said so.
    stopped: bool,
    /// What the pause has seen, for `hvPhase`: processors stopped, processors in all, and whether
    /// the device threads have ended. Set only once all of them hold.
    counts: (u32, u32, bool),
    saved: Option<Result<Vec<u8>, String>>,
}

struct VcpuThread {
    handle: JoinHandle<()>,
    ctl: Arc<Ctl>,
}

extern "C" fn on_kick(_: libc::c_int, _: *mut libc::siginfo_t, _: *mut libc::c_void) {}

fn kick_signal() -> libc::c_int {
    vmm_sys_util::signal::SIGRTMIN()
}

#[allow(unsafe_code)]
fn kick_thread(h: &JoinHandle<()>) {
    use std::os::unix::thread::JoinHandleExt;
    // SAFETY: the thread is alive until joined, and the signal has a handler that does nothing,
    // so its only effect is to end a blocking KVM_RUN with EINTR.
    unsafe { libc::pthread_kill(h.as_pthread_t(), kick_signal()) };
}

fn run_vcpu(
    mut v: VcpuFd,
    bus: Arc<Bus>,
    ctl: Arc<Ctl>,
    msrs: Arc<Vec<u32>>,
    ready: Arc<std::sync::Barrier>,
) {
    seccomp::confine(seccomp::Role::Vcpu);
    ready.wait();
    loop {
        // This processor's step is `hvPhase`'s answer: run; stand still once a pause is asked;
        // read its state only when every processor has stopped and the devices have ended.
        // Nothing runs once the first state is read.
        let lock = || {
            ctl.state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        let step = {
            let mut s = lock();
            let step = policy::phase(s.pause, s.counts.0, s.counts.1, s.counts.2);
            // A pause lifted before anything was saved: this processor runs on, no longer stopped.
            s.stopped &= step != policy::Phase::Run;
            step
        };
        match step {
            policy::Phase::Run => {}
            policy::Phase::Stop => {
                // Finish an access the last exit left half done, without entering the guest,
                // then stand still and say so.
                v.set_kvm_immediate_exit(1);
                let _ = v.run();
                v.set_kvm_immediate_exit(0);
                let mut s = lock();
                s.stopped = true;
                ctl.cv.notify_all();
                let _ = ctl.cv.wait_timeout(s, Duration::from_millis(10));
                continue;
            }
            policy::Phase::Save => {
                let mut s = lock();
                s.saved = Some(vcpu::save(&v, &msrs));
                // Back to standing still until the machine is let go.
                s.counts = (0, 0, false);
                ctl.cv.notify_all();
                continue;
            }
        }
        if bus.stop.load(Ordering::SeqCst) {
            return;
        }
        match v.run() {
            Ok(VcpuExit::IoOut(port, data)) => bus.pio_out(port, data),
            Ok(VcpuExit::IoIn(port, data)) => bus.pio_in(port, data),
            Ok(VcpuExit::MmioRead(addr, data)) => bus.mmio_read(addr, data),
            Ok(VcpuExit::MmioWrite(addr, data)) => bus.mmio_write(addr, data),
            Ok(VcpuExit::Shutdown) => bus.halt("shutdown (triple fault or reboot)"),
            Ok(VcpuExit::SystemEvent(t, _)) => bus.halt(&format!("system event {t}")),
            Ok(VcpuExit::FailEntry(r, c)) => {
                bus.halt(&format!("entry failed: reason {r:#x} cpu {c}"))
            }
            Ok(VcpuExit::InternalError) => bus.halt("KVM internal error"),
            // With the kernel's own interrupt chip, no other stop reaches us in a sound run
            // (hlt and the interrupt window stay in the kernel): any other halts, named.
            Ok(other) => bus.halt(&format!(
                "the processor stopped for a reason this backend does not handle: {other:?}"
            )),
            Err(e) if e.errno() == libc::EINTR || e.errno() == libc::EAGAIN => {}
            Err(e) => bus.halt(&format!("KVM_RUN: {e}")),
        }
    }
}

/// The machine on KVM.
pub struct KvmMachine {
    life: Lifecycle,
    cfg: Config,
    kvm: Kvm,
    vm: VmFd,
    bus: Arc<Bus>,
    vcpus: Vec<VcpuThread>,
    cpuids: Vec<CpuId>,
    device: Option<JoinHandle<()>>,
    /// The thread that does the screen device's work when it is done later ([`Bus::gpu_later`]).
    gpu_queue: Option<JoinHandle<()>>,
    store: Arc<PackStore>,
    disk: Arc<Mutex<KappaDisk>>,
    workspace: Workspace,
    vsock: VsockHost,
    agent: Option<Stream>,
    display: Display,
    keys: InputHost,
    pointer: InputHost,
    forwards: Forwards,
    /// RAM names, ascending: the page, its digest, and where its piece sits in the pack. Shared
    /// with the pager.
    names: Arc<Vec<(u64, [u8; 32], u64)>>,
    /// Whether KVM logs dirty pages (`HV_DIRTY_LOG=1`); otherwise a sleep looks at every resident
    /// page and hashes it, which costs the guest nothing while it runs.
    dirty_log: bool,
    /// Named pages the guest touched between wake and ready (recorded for the next wake).
    hot: Vec<u64>,
    pager: Option<Pager>,
    /// How long the last boot or wake took, to the agent's first answer.
    pub ready_after: Duration,
}

struct Parts {
    ram: Arc<GuestRam>,
    disk: KappaDisk,
    workspace: Workspace,
    pager: Option<Pager>,
}

impl KvmMachine {
    /// Whether this computer can run the backend (`/dev/kvm` opens).
    #[must_use]
    pub fn available() -> bool {
        Kvm::new().is_ok()
    }

    fn assemble(
        cfg: Config,
        store: Arc<PackStore>,
        p: Parts,
        vcpus: u32,
    ) -> Result<(Self, Vec<VcpuFd>, Vec<u32>), MachineError> {
        let kvm = Kvm::new().map_err(|e| MachineError::NoHypervisor(e.to_string()))?;
        let dirty_log = std::env::var("HV_DIRTY_LOG").is_ok_and(|v| v == "1");
        let vm = kvm.create_vm().map_err(host("create vm"))?;
        vm.set_tss_address(0xfffb_d000).map_err(host("tss"))?;
        vm.create_irq_chip().map_err(host("irqchip"))?;
        vm.create_pit2(kvm_pit_config {
            flags: KVM_PIT_SPEAKER_DUMMY,
            ..Default::default()
        })
        .map_err(host("pit"))?;
        set_memory(&vm, &p.ram, dirty_log)?;

        let com1 = EventFd::new(libc::EFD_NONBLOCK).map_err(host("eventfd"))?;
        vm.register_irqfd(&com1, layout::COM1_GSI)
            .map_err(host("irqfd"))?;
        let mut irqs = Vec::new();
        for s in Slot::ALL {
            let fd = EventFd::new(libc::EFD_NONBLOCK).map_err(host("eventfd"))?;
            vm.register_irqfd(&fd, s.gsi()).map_err(host("irqfd"))?;
            irqs.push(fd);
        }

        let disk = Arc::new(Mutex::new(p.disk));
        let vsock = VsockHost::new();
        let display = Display::new(cfg.display);
        let (keys, pointer) = (InputHost::default(), InputHost::default());
        let forwards = Forwards::default();
        // In `Slot` order.
        let transports = vec![
            Mutex::new(Transport::new(Box::new(Blk::new(disk.clone())))),
            Mutex::new(Transport::new(Box::new(P9::new(p.workspace.clone())))),
            Mutex::new(Transport::new(Box::new(Net::new(
                PolicyEgress::new(cfg.allow.clone()),
                forwards.clone(),
            )))),
            Mutex::new(Transport::new(Box::new(Vsock::new(vsock.clone())))),
            Mutex::new(Transport::new(Self::screen_device(&cfg, &display))),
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
        let gpu_later = transports[Slot::Gpu as usize]
            .lock()
            .is_ok_and(|t| t.later());
        let bus = Arc::new(Bus {
            ram: p.ram,
            serial: Mutex::new(serial),
            com1,
            transports,
            irqs,
            kick: EventFd::new(libc::EFD_NONBLOCK).map_err(host("eventfd"))?,
            stop: AtomicBool::new(false),
            why: Mutex::new(None),
            running: std::sync::atomic::AtomicU32::new(0),
            gpu_later,
            gpu_due: (Mutex::new(false), Condvar::new()),
        });
        {
            let b = bus.clone();
            vsock.set_wake(Arc::new(move || {
                let _ = b.kick.write(1);
            }));
        }

        let mut fds = Vec::new();
        let mut cpuids = Vec::new();
        for id in 0..vcpus {
            fds.push(vm.create_vcpu(u64::from(id)).map_err(host("create vcpu"))?);
            cpuids.push(vcpu::cpuid(&kvm, id, vcpus).map_err(MachineError::Host)?);
        }
        fds[0].set_cpuid2(&cpuids[0]).map_err(host("set cpuid"))?;
        let msrs = vcpu::msr_list(&kvm, &fds[0]).map_err(MachineError::Host)?;

        let m = Self {
            life: Lifecycle::default(),
            cfg,
            kvm,
            vm,
            bus,
            vcpus: Vec::new(),
            cpuids,
            device: None,
            gpu_queue: None,
            store,
            disk,
            workspace: p.workspace,
            vsock,
            agent: None,
            display,
            keys,
            pointer,
            forwards,
            names: Arc::new(Vec::new()),
            dirty_log,
            hot: Vec::new(),
            pager: p.pager,
            ready_after: Duration::ZERO,
        };
        Ok((m, fds, msrs))
    }

    fn start(&mut self, fds: Vec<VcpuFd>, msrs: Vec<u32>) -> Result<(), MachineError> {
        static HANDLER: std::sync::Once = std::sync::Once::new();
        HANDLER.call_once(|| {
            let _ = vmm_sys_util::signal::register_signal_handler(kick_signal(), on_kick);
        });
        let msrs = Arc::new(msrs);
        let ready = Arc::new(std::sync::Barrier::new(fds.len() + 1));
        for (i, v) in fds.into_iter().enumerate() {
            let (bus, ctl, msrs, ready) = (
                self.bus.clone(),
                Arc::new(Ctl::default()),
                msrs.clone(),
                ready.clone(),
            );
            let c = ctl.clone();
            // Counted before it can run, and uncounted when it has returned (`hvRelease`).
            self.bus.running.fetch_add(1, Ordering::SeqCst);
            let handle = std::thread::Builder::new()
                .name(format!("hv-vcpu{i}"))
                .stack_size(1 << 20)
                .spawn(move || {
                    let counted = bus.clone();
                    run_vcpu(v, bus, c, msrs, ready);
                    counted.running.fetch_sub(1, Ordering::SeqCst);
                })
                .map_err(|e| {
                    self.bus.running.fetch_sub(1, Ordering::SeqCst);
                    host("spawn vcpu")(e)
                })?;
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
        if self.bus.gpu_later {
            let bus = self.bus.clone();
            self.gpu_queue = Some(
                std::thread::Builder::new()
                    .name("hv-gpu-queue".into())
                    .stack_size(1 << 20)
                    .spawn(move || gpu_loop(&bus))
                    .map_err(host("spawn screen device thread"))?,
            );
        }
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
        mem::tune_allocator();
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
        let ram = Arc::new(GuestRam::new(mem).map_err(host("map ram"))?);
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
        // Everything else this machine reads, it reads by offset: the index can go.
        store.forget_index();
        let workspace: Workspace =
            Arc::new(Mutex::new(hologram_emulator::emulator::ninep::Fs9p::new()));
        let vcpus = cfg.vcpus;
        let (mut m, fds, msrs) = Self::assemble(
            cfg,
            store,
            Parts {
                ram,
                disk,
                workspace,
                pager: None,
            },
            vcpus,
        )?;
        for (i, v) in fds.iter().enumerate() {
            vcpu::setup(v, &m.cpuids[i], (i == 0).then_some(kernel.pvh_entry))
                .map_err(MachineError::Host)?;
        }
        m.life.on(Event::Wake);
        m.start(fds, msrs)?;
        mem::trim();
        m.wait_agent(t0, Duration::from_secs(60))?;
        Ok(m)
    }

    /// Wake the machine named by `snapshot`; its base disk's bytes are at `disk_path`. Memory is
    /// mapped, not read: each page arrives when the guest first touches it.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    pub fn wake(cfg: Config, snapshot: &Snapshot, disk_path: &Path) -> Result<Self, MachineError> {
        let t0 = Instant::now();
        mem::tune_allocator();
        let store = PackStore::shared(&cfg.store).map_err(store_err("open store"))?;
        // The locator the sleep wrote says where the manifest and every named piece are, and
        // which pages the guest needed first; without it the index answers by name.
        rss_trace("store open");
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
                "a {} manifest",
                String::from_utf8_lossy(&man.backend)
            )));
        }
        let (offsets, hot) =
            match located.filter(|(_, o, _)| o.len() == man.ram.len() + man.disk_blocks.len()) {
                Some((_, o, h)) => (o, h),
                None => (
                    man.ram
                        .iter()
                        .chain(&man.disk_blocks)
                        .map(|(_, d)| {
                            store.locate(d).map(|l| l.0).ok_or_else(|| {
                                MachineError::Store("a named piece is not in the store".into())
                            })
                        })
                        .collect::<Result<_, _>>()?,
                    Vec::new(),
                ),
            };
        rss_trace("manifest decoded");
        let (ram_off, disk_off) = offsets.split_at(man.ram.len());
        let names: Vec<(u64, [u8; 32], u64)> = man
            .ram
            .iter()
            .zip(ram_off)
            .map(|((p, d), o)| (*p, *d, *o))
            .collect();
        let ram = Arc::new(GuestRam::new(man.mem_bytes).map_err(host("map ram"))?);
        let pager = Pager::register(&ram).map_err(host("userfaultfd"))?;
        let names = Arc::new(names);
        // The pager stops the machine by name when a page cannot be had (`hvPage`, `hvFilled`);
        // the bus it stops is made below, before any processor runs and so before any fault.
        let bus_for_pager: Arc<std::sync::OnceLock<Arc<Bus>>> =
            Arc::new(std::sync::OnceLock::new());
        // A page that cannot be had before the bus is there (our own reads while the machine is
        // put together): its reason is kept here, and the wake answers it by name.
        let early: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let (halt_slot, halt_early) = (bus_for_pager.clone(), early.clone());
        let (state_slot, state_early) = (bus_for_pager.clone(), early.clone());
        pager
            .serve(
                ram.host_addr(),
                ram.len(),
                names.clone(),
                store.clone(),
                Arc::new(move |why: &str| match halt_slot.get() {
                    Some(bus) => bus.halt(why),
                    None => {
                        if let Ok(mut e) = halt_early.lock() {
                            e.get_or_insert_with(|| why.to_string());
                        }
                    }
                }),
                // Whether the machine is stopped, and how many of its processors still run: no
                // processor runs before the bus is there.
                Arc::new(move || match state_slot.get() {
                    Some(bus) => (
                        bus.why.lock().map_or(true, |w| w.is_some()),
                        bus.running.load(Ordering::SeqCst),
                    ),
                    None => (state_early.lock().map_or(true, |e| e.is_some()), 0),
                }),
            )
            .map_err(host("pager"))?;
        // `HV_PREFETCH=1`: the pages the last wake touched first; measured here without gain (they
        // are scattered across the pack). `HV_PREFETCH=all`: every named page, behind the guest, so
        // that after a moment nothing waits on its first touch; the machine then holds all its memory.
        let ahead = match std::env::var("HV_PREFETCH").as_deref() {
            Ok("1") => hot,
            Ok("all") => names.iter().map(|n| n.0).collect(),
            _ => Vec::new(),
        };
        if !ahead.is_empty() {
            pager
                .prefetch(ram.host_addr(), names.clone(), ahead, store.clone())
                .map_err(host("prefetch"))?;
        }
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
        rss_trace("disk opened");
        let workspace: Workspace =
            Arc::new(Mutex::new(hologram_emulator::emulator::ninep::Fs9p::new()));
        let mut cfg = cfg;
        cfg.mem_mib = man.mem_bytes >> 20;
        cfg.vcpus = man.vcpus;
        let (mut m, fds, msrs) = Self::assemble(
            cfg,
            store,
            Parts {
                ram,
                disk,
                workspace,
                pager: Some(pager),
            },
            man.vcpus,
        )?;
        rss_trace("assembled");
        let _ = bus_for_pager.set(m.bus.clone());
        if let Some(why) = early.lock().ok().and_then(|e| e.clone()) {
            m.bus.halt(&why);
        }
        m.names = names;
        m.restore_machine(&man.machine, &fds)?;
        m.restore_devices(&man.devices)?;
        // A page that could not be had while the machine was put together: no processor has
        // run, and the wake is refused with the page named.
        if let Some(why) = m.bus.why.lock().ok().and_then(|w| w.clone()) {
            return Err(MachineError::Store(why));
        }
        rss_trace("restored");
        m.life.on(Event::Wake);
        m.start(fds, msrs)?;
        // A screen of another size than the one it slept with: the guest is told now.
        m.bus.poll(Slot::Gpu);
        drop(man);
        mem::trim();
        rss_trace("started");
        m.wait_agent(t0, Duration::from_secs(30))?;
        rss_trace("ready");
        // What the guest needed to get here: the next wake brings it in ahead of the guest.
        m.hot = m
            .pager
            .as_ref()
            .map(|p| p.filled_named(&m.names))
            .unwrap_or_default();
        Ok(m)
    }

    fn restore_machine(&self, b: &[u8], fds: &[VcpuFd]) -> Result<(), MachineError> {
        let bad = || MachineError::Store("machine state".into());
        let mut r = Reader::new(b);
        for id in [
            KVM_IRQCHIP_PIC_MASTER,
            KVM_IRQCHIP_PIC_SLAVE,
            KVM_IRQCHIP_IOAPIC,
        ] {
            let mut c = kvm_irqchip::read_from(r.bytes().map_err(|_| bad())?).ok_or_else(bad)?;
            c.chip_id = id;
            self.vm.set_irqchip(&c).map_err(host("set irqchip"))?;
        }
        let pit = kvm_pit_state2::read_from(r.bytes().map_err(|_| bad())?).ok_or_else(bad)?;
        self.vm.set_pit2(&pit).map_err(host("set pit"))?;
        let mut clock = kvm_clock_data::read_from(r.bytes().map_err(|_| bad())?).ok_or_else(bad)?;
        clock.flags = 0;
        self.vm.set_clock(&clock).map_err(host("set clock"))?;
        for (i, v) in fds.iter().enumerate() {
            vcpu::restore(v, &self.cpuids[i], r.bytes().map_err(|_| bad())?)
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
        for (i, t) in self.bus.transports.iter().enumerate() {
            // A machine that slept before it had a screen, a keyboard or a pointer has no
            // state for them, and its guest never met them: they stay as reset.
            if r.is_empty() && i > Slot::Vsock as usize {
                break;
            }
            t.lock()
                .map_err(|_| bad())?
                .restore(&mut r)
                .ok_or_else(bad)?;
        }
        Ok(())
    }

    /// Pause in two rounds, as `hvPhase` asks: every processor stops and says so; the device
    /// threads end, so nothing can write memory or raise an interrupt; only then does each
    /// processor read its own state. A signal can no longer reach a processor already saved.
    fn pause(&mut self) -> Result<Vec<Vec<u8>>, MachineError> {
        fn poisoned<T>(_: T) -> MachineError {
            MachineError::Host("poisoned".into())
        }
        for t in &self.vcpus {
            t.ctl.state.lock().map_err(poisoned)?.pause = true;
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        let n = self.vcpus.len();
        let all = u32::try_from(n).unwrap_or(u32::MAX);
        // Each processor is told the true count as it stands (`hvPhase` answers it Stop until
        // every one has stopped and the devices have ended); the wait ends when the same rule
        // would answer Save once the devices end.
        let mut stopped = 0;
        while policy::phase(true, stopped, all, true) != policy::Phase::Save {
            if Instant::now() > deadline {
                // Nothing was saved and the devices still run: the pause is lifted, and the guest
                // runs on as it was. The sleep fails.
                for t in &self.vcpus {
                    if let Ok(mut s) = t.ctl.state.lock() {
                        s.pause = false;
                        s.counts = (0, 0, false);
                    }
                    t.ctl.cv.notify_all();
                }
                return Err(MachineError::Host(format!(
                    "{} of {n} processors did not stop",
                    all - stopped
                )));
            }
            for t in &self.vcpus {
                kick_thread(&t.handle);
            }
            std::thread::sleep(Duration::from_millis(1));
            stopped = u32::try_from(
                self.vcpus
                    .iter()
                    .filter(|t| t.ctl.state.lock().is_ok_and(|s| s.stopped))
                    .count(),
            )
            .unwrap_or(u32::MAX);
            for t in &self.vcpus {
                if let Ok(mut s) = t.ctl.state.lock() {
                    s.counts = (stopped, all, false);
                }
            }
        }
        // No device may write RAM or raise an interrupt past this point: the device threads end.
        self.end_devices();
        // The silent-wake test, the repaired order: the same gap, now after everything stopped.
        #[cfg(feature = "wide-pause-gap")]
        std::thread::sleep(Duration::from_millis(50));
        for t in &self.vcpus {
            t.ctl.state.lock().map_err(poisoned)?.counts = (all, all, true);
            t.ctl.cv.notify_all();
        }
        let mut out = Vec::new();
        for t in &self.vcpus {
            loop {
                let s = t.ctl.state.lock().map_err(poisoned)?;
                let (mut s, _) = t
                    .ctl
                    .cv
                    .wait_timeout(s, Duration::from_millis(1))
                    .map_err(poisoned)?;
                if let Some(r) = s.saved.take() {
                    out.push(r.map_err(MachineError::Host)?);
                    break;
                }
                if Instant::now() > deadline {
                    return Err(MachineError::Host("a processor did not save".into()));
                }
            }
        }
        Ok(out)
    }

    /// End the device threads: the network and vsock thread, then the 3D queue.
    fn end_devices(&mut self) {
        self.bus.stop.store(true, Ordering::SeqCst);
        let _ = self.bus.kick.write(1);
        if let Some(d) = self.device.take() {
            let _ = d.join();
        }
        self.bus.gpu_due.1.notify_all();
        if let Some(d) = self.gpu_queue.take() {
            let _ = d.join();
        }
    }

    fn halt_threads(&mut self) {
        self.bus.stop.store(true, Ordering::SeqCst);
        let _ = self.bus.kick.write(1);
        for t in self.vcpus.drain(..) {
            // A processor standing still in a pause is let go, so it sees the stop and ends.
            if let Ok(mut s) = t.ctl.state.lock() {
                s.pause = false;
                s.counts = (0, 0, false);
            }
            t.ctl.cv.notify_all();
            while !t.handle.is_finished() {
                kick_thread(&t.handle);
                t.ctl.cv.notify_all();
                std::thread::sleep(Duration::from_millis(1));
            }
            let _ = t.handle.join();
        }
        if let Some(d) = self.device.take() {
            let _ = d.join();
        }
        self.bus.gpu_due.1.notify_all();
        if let Some(d) = self.gpu_queue.take() {
            let _ = d.join();
        }
        if let Some(p) = &self.pager {
            p.stop();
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

    /// Forget the console output so far (so a later [`KvmMachine::wait_console`] sees only new text).
    pub fn clear_console(&self) {
        if let Ok(mut s) = self.bus.serial.lock() {
            s.tail.clear();
        }
    }

    /// Resident memory of the monitor process excluding guest RAM, in bytes (from
    /// `/proc/self/smaps`: total RSS less the RSS of the guest mapping).
    #[must_use]
    pub fn monitor_rss(&self) -> Option<(u64, u64)> {
        let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
        let base = self.bus.ram.host_addr();
        let (mut total, mut guest, mut in_guest) = (0u64, 0u64, false);
        for line in smaps.lines() {
            if let Some((range, _)) = line.split_once(' ') {
                if let Some((a, _)) = range.split_once('-') {
                    if let Ok(start) = u64::from_str_radix(a, 16) {
                        in_guest = start == base;
                        continue;
                    }
                }
            }
            if let Some(v) = line.strip_prefix("Rss:") {
                let kb: u64 = v.trim().trim_end_matches(" kB").trim().parse().unwrap_or(0);
                total += kb * 1024;
                if in_guest {
                    guest += kb * 1024;
                }
            }
        }
        Some((total - guest, guest))
    }

    /// What the store and the pager have done since this machine started.
    #[must_use]
    pub fn read_stats(&self) -> Stats {
        let d = self.disk.lock().map(|d| d.stats).unwrap_or_default();
        let (fetched, pbytes) = self.pager.as_ref().map_or((0, 0), |p| {
            (
                p.stats.fetched.load(Ordering::Relaxed),
                p.stats.bytes.load(Ordering::Relaxed),
            )
        });
        Stats {
            pages_fetched: fetched,
            bytes_read: pbytes + d.named_bytes_read,
            base_bytes_read: d.base_bytes_read,
            ..Stats::default()
        }
    }
}

/// With `HV_RSS_TRACE=1`, print the process's resident memory at a point of a wake.
fn rss_trace(at: &str) {
    if std::env::var("HV_RSS_TRACE").is_ok_and(|v| v == "1") {
        let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let rss = s.lines().find(|l| l.starts_with("VmRSS")).unwrap_or("");
        eprintln!("hv: {at}: {rss}");
    }
}

#[allow(unsafe_code)]
fn set_memory(vm: &VmFd, ram: &GuestRam, dirty_log: bool) -> Result<(), MachineError> {
    // One slot for each part of RAM (`layout::ram_parts`), numbered in their order.
    for (slot, (gpa, place, len)) in layout::ram_parts(ram.len()).into_iter().enumerate() {
        let region = kvm_userspace_memory_region {
            slot: slot as u32,
            flags: if dirty_log {
                KVM_MEM_LOG_DIRTY_PAGES
            } else {
                0
            },
            guest_phys_addr: gpa,
            memory_size: len,
            userspace_addr: ram.host_addr() + place,
        };
        // SAFETY: the mapping outlives the VM (both are owned by the machine, the mapping
        // dropped after the VM fd), and it is never unmapped while the slot exists.
        unsafe { vm.set_user_memory_region(region) }.map_err(host("memory slot"))?;
    }
    Ok(())
}

/// The screen device's work, when the guest's processors do not wait for it: each time the
/// guest rings, both of its queues are served here and the guest is interrupted when answers
/// are ready. The guest goes on preparing its next commands meanwhile.
fn gpu_loop(bus: &Bus) {
    seccomp::confine(seccomp::Role::Device);
    let i = Slot::Gpu as usize;
    while !bus.stop.load(Ordering::SeqCst) {
        let due = {
            let Ok(due) = bus.gpu_due.0.lock() else {
                return;
            };
            let Ok((mut due, _)) =
                bus.gpu_due
                    .1
                    .wait_timeout_while(due, Duration::from_millis(50), |d| !*d)
            else {
                return;
            };
            std::mem::take(&mut *due)
        };
        if !due {
            continue;
        }
        let raised = bus.transports[i]
            .lock()
            .is_ok_and(|mut t| t.notify(0, &*bus.ram) | t.notify(1, &*bus.ram));
        if raised {
            bus.raise(i);
        }
    }
}

fn device_loop(bus: &Bus) {
    seccomp::confine(seccomp::Role::Device);
    let fd = {
        use std::os::fd::AsRawFd;
        bus.kick.as_raw_fd()
    };
    let net = Slot::Net as usize;
    let vs = Slot::Vsock as usize;
    while !bus.stop.load(Ordering::SeqCst) {
        let mut p = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        #[allow(unsafe_code)]
        // SAFETY: one pollfd, ours, for at most 2 ms.
        let _ = unsafe { libc::poll(&mut p, 1, 2) };
        let _ = bus.kick.read();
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

impl KvmMachine {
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
            let _ = self.bus.com1.write(1);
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

    /// The screen's host side (to wait for a frame, or read the pointer's image).
    #[must_use]
    pub fn display(&self) -> Display {
        self.display.clone()
    }

    /// The rectangles of the screen that changed since the last look (`whole`: all of it),
    /// copied from guest memory on this thread.
    #[must_use]
    pub fn look(&self, whole: bool) -> Frame {
        self.display.look(&*self.bus.ram, whole)
    }

    /// [`KvmMachine::look`] as tiles in a buffer the caller keeps (see [`Display::look_tiles`]).
    #[must_use]
    pub fn look_tiles(&self, whole: bool, out: &mut Vec<u8>) -> Frame {
        self.display.look_tiles(&*self.bus.ram, whole, out)
    }

    /// Offer the guest a screen of another size, and tell it now.
    pub fn resize(&self, width: u32, height: u32) {
        self.display.resize(width, height);
        self.bus.poll(Slot::Gpu);
    }

    /// Deliver `input` now: it is in the guest's buffer, and the interrupt raised, when this
    /// returns. `false` when the guest has taken nothing for so long that the queue is full.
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

    /// The screen device: the 3D one where `hvGpu` says the guest draws with the GPU (the
    /// caller's two facts, and the renderer having started), the software one otherwise.
    #[cfg(feature = "gpu3d")]
    fn screen_device(cfg: &Config, display: &Display) -> Box<dyn Device> {
        use crate::policy::{self, Window};
        use crate::virtio::gpu::gpu3d::{Gpu3d, CAPSET_VIRGL2};
        // `Config::gpu` is the caller's word for both of its facts.
        let window = Window::Own;
        // The renderer is started only where the caller's facts could let it be used.
        let device = (cfg.gpu && policy::gpu(window, cfg.gpu, true))
            .then(|| Gpu3d::start(display.clone(), &[CAPSET_VIRGL2]));
        let started = matches!(device, Some(Ok(_)));
        match device {
            Some(Ok(d)) if policy::gpu(window, cfg.gpu, started) => Box::new(d),
            other => {
                if let Some(Err(e)) = other {
                    eprintln!("hv: {e}; the guest draws in software");
                }
                Box::new(Gpu::new(display.clone()))
            }
        }
    }

    /// The screen device: the software one.
    #[cfg(not(feature = "gpu3d"))]
    fn screen_device(_cfg: &Config, display: &Display) -> Box<dyn Device> {
        Box::new(Gpu::new(display.clone()))
    }

    /// Replace the workspace with one saved in the emulator's encoding (written while asleep).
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

impl KvmMachine {
    fn sleep_inner(&mut self) -> Result<(Snapshot, Stats), MachineError> {
        if self.display.gpu() {
            // The renderer's state is not saved yet; a sleep would wake to a broken screen.
            return Err(MachineError::Host(
                "a machine that draws with the GPU does not sleep yet".into(),
            ));
        }
        let written_before = self.store.bytes_written();
        let mut stats = self.read_stats();
        self.agent = None;
        // The device threads end inside the pause, before any processor's state is read.
        let vcpu_states = self.pause()?;
        self.vsock.drop_all();

        let mut machine = Vec::new();
        let put = |o: &mut Vec<u8>, b: &[u8]| {
            o.extend_from_slice(&(b.len() as u64).to_le_bytes());
            o.extend_from_slice(b);
        };
        for id in [
            KVM_IRQCHIP_PIC_MASTER,
            KVM_IRQCHIP_PIC_SLAVE,
            KVM_IRQCHIP_IOAPIC,
        ] {
            let mut c = kvm_irqchip {
                chip_id: id,
                ..Default::default()
            };
            self.vm.get_irqchip(&mut c).map_err(host("get irqchip"))?;
            put(&mut machine, c.as_bytes());
        }
        put(
            &mut machine,
            self.vm.get_pit2().map_err(host("get pit"))?.as_bytes(),
        );
        put(
            &mut machine,
            self.vm.get_clock().map_err(host("get clock"))?.as_bytes(),
        );
        for s in &vcpu_states {
            put(&mut machine, s);
        }

        // The pages to look at: those written since wake (KVM's dirty log and the host's own
        // writes), or every resident page, each hashed and kept unless its name is unchanged.
        let ram = self.bus.ram.clone();
        let host_dirty = ram.take_host_dirty();
        let dirty = if self.dirty_log {
            // Each slot's log, laid end to end: a part of RAM begins on a whole word of the
            // bitmap (`LOW_RAM` is a multiple of 64 pages), so page numbers stay places in RAM.
            let mut d = Vec::with_capacity((ram.len() / PAGE).div_ceil(64) as usize);
            for (slot, (_, place, len)) in layout::ram_parts(ram.len()).into_iter().enumerate() {
                d.resize((place / PAGE / 64) as usize, 0);
                d.extend(
                    self.vm
                        .get_dirty_log(slot as u32, len as usize)
                        .map_err(host("dirty log"))?,
                );
            }
            for (w, h) in d.iter_mut().zip(host_dirty) {
                *w |= h;
            }
            d
        } else {
            ram.resident().map_err(host("mincore"))?
        };
        let pages: Vec<u64> = dirty
            .iter()
            .enumerate()
            .flat_map(|(i, w)| {
                let w = *w;
                (0..64)
                    .filter(move |b| w & (1 << b) != 0)
                    .map(move |b| i as u64 * 64 + b)
            })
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
            vcpus: self.cfg.vcpus,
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
            .write_locator(&k, &offsets, &self.hot)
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
}

impl Drop for KvmMachine {
    fn drop(&mut self) {
        self.halt_threads();
        let _ = &self.kvm;
    }
}

impl crate::machine::Engine for KvmMachine {
    fn boot(cfg: Config, base: &Base) -> Result<Self, MachineError> {
        KvmMachine::boot(cfg, base)
    }
    fn wake(cfg: Config, snapshot: &Snapshot, disk_path: &Path) -> Result<Self, MachineError> {
        KvmMachine::wake(cfg, snapshot, disk_path)
    }
    fn run_cmd(&mut self, cmd: &str, cwd: &str, timeout: Duration) -> Result<Output, MachineError> {
        KvmMachine::run_cmd(self, cmd, cwd, timeout)
    }
    fn commands(&self) -> Option<crate::agent_proto::Commands> {
        Some(crate::agent_proto::Commands::new(self.vsock.clone()))
    }
    fn type_bytes(&self, bytes: &[u8]) {
        KvmMachine::type_bytes(self, bytes);
    }
    fn console_tail(&self) -> Vec<u8> {
        KvmMachine::console_tail(self)
    }
    fn workspace(&self) -> Workspace {
        KvmMachine::workspace(self)
    }
    fn adopt_workspace(&self, saved: &[u8]) {
        KvmMachine::adopt_workspace(self, saved);
    }
    fn sleep_now(&mut self) -> Result<(Snapshot, Stats), MachineError> {
        KvmMachine::sleep_now(self)
    }
    fn halted(&self) -> Option<String> {
        // Stopped by itself: every such stop names its reason (`Bus::halt`); a sleep's own end of
        // the devices names none.
        self.bus.why.lock().ok().and_then(|w| w.clone())
    }

    fn ended(&self) -> bool {
        self.bus.stop.load(Ordering::SeqCst) && self.halted().is_none()
    }

    fn power_off(&mut self) {
        KvmMachine::power_off(self);
    }
    fn display(&self) -> Display {
        KvmMachine::display(self)
    }
    fn look(&self, whole: bool) -> Frame {
        KvmMachine::look(self, whole)
    }
    fn look_tiles(&self, whole: bool, out: &mut Vec<u8>) -> Frame {
        KvmMachine::look_tiles(self, whole, out)
    }
    fn resize(&self, width: u32, height: u32) {
        KvmMachine::resize(self, width, height);
    }
    fn send_input(&self, input: Input) -> bool {
        KvmMachine::send_input(self, input)
    }
    fn forwards(&self) -> Forwards {
        KvmMachine::forwards(self)
    }
}
