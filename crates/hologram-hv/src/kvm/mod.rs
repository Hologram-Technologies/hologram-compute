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

use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hologram_space::{KappaLabel71, KappaStore, PieceTree};
use kvm_bindings::{
    kvm_clock_data, kvm_irqchip, kvm_pit_config, kvm_pit_state2, kvm_userspace_memory_region,
    CpuId, KVM_IRQCHIP_IOAPIC, KVM_IRQCHIP_PIC_MASTER, KVM_IRQCHIP_PIC_SLAVE,
    KVM_MEM_LOG_DIRTY_PAGES, KVM_PIT_SPEAKER_DUMMY,
};
use kvm_ioctls::{Kvm, VcpuExit, VcpuFd, VmFd};
use vmm_sys_util::eventfd::EventFd;
use zerocopy::{AsBytes, FromBytes};

use crate::agent_proto;
use crate::boot;
use crate::disk::KappaDisk;
use crate::kappa::{self, Manifest, Reader};
use crate::layout::{self, Slot, PAGE};
use crate::machine::{Base, Config, Lifecycle, MachineError, Output, Snapshot, Stats};
use crate::pack::PackStore;
use crate::policy::Event;
use crate::virtio::blk::Blk;
use crate::virtio::fs::{Workspace, P9};
use crate::virtio::gpu::{Display, Frame, Gpu};
use crate::virtio::input::{Input, InputDevice, InputHost, Kind};
use crate::virtio::net::{Forwards, Link, Net, PolicyEgress};
use crate::virtio::serial::Serial;
use crate::virtio::vsock::{Stream, Vsock, VsockHost};
use crate::virtio::{GuestMem, Transport};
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
    pause: bool,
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
        if bus.stop.load(Ordering::SeqCst) {
            return;
        }
        {
            let mut s = ctl
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if s.pause {
                s.saved = Some(vcpu::save(&v, &msrs));
                ctl.cv.notify_all();
                while s.pause && !bus.stop.load(Ordering::SeqCst) {
                    s = ctl
                        .cv
                        .wait(s)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                continue;
            }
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
            Ok(_) => {}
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
        let mut net = Net::new(PolicyEgress::new(cfg.allow.clone()), forwards.clone());
        if let Some((dir, seat)) = &cfg.link {
            net = net.with_link(Link::join(dir, *seat).map_err(host("link"))?);
        }
        let transports = vec![
            Mutex::new(Transport::new(Box::new(Blk::new(disk.clone())))),
            Mutex::new(Transport::new(Box::new(P9::new(p.workspace.clone())))),
            Mutex::new(Transport::new(Box::new(net))),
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
            ram: p.ram,
            serial: Mutex::new(serial),
            com1,
            transports,
            irqs,
            kick: EventFd::new(libc::EFD_NONBLOCK).map_err(host("eventfd"))?,
            stop: AtomicBool::new(false),
            why: Mutex::new(None),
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
            let handle = std::thread::Builder::new()
                .name(format!("hv-vcpu{i}"))
                .stack_size(1 << 20)
                .spawn(move || run_vcpu(v, bus, c, msrs, ready))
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
        mem::tune_allocator();
        let store = Arc::new(PackStore::open(&cfg.store).map_err(store_err("open store"))?);
        let get = |k: &KappaLabel71, what: &'static str| -> Result<Vec<u8>, MachineError> {
            store
                .get(k)
                .map_err(store_err(what))?
                .map(|b| b.to_vec())
                .ok_or_else(|| MachineError::Store(format!("{what} not in the store")))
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
        let initrd_at = (mem - initrd.len() as u64) & !(PAGE - 1);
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
        let store = Arc::new(PackStore::open(&cfg.store).map_err(store_err("open store"))?);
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
        pager
            .serve(ram.host_addr(), ram.len(), names.clone(), store.clone())
            .map_err(host("pager"))?;
        // Measured here without gain (the hot pages are scattered across the pack), so off unless asked.
        if !hot.is_empty() && std::env::var("HV_PREFETCH").is_ok_and(|v| v == "1") {
            pager
                .prefetch(ram.host_addr(), names.clone(), hot, store.clone())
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
        m.names = names;
        m.restore_machine(&man.machine, &fds)?;
        m.restore_devices(&man.devices)?;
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

    fn pause(&self) -> Result<Vec<Vec<u8>>, MachineError> {
        for t in &self.vcpus {
            t.ctl
                .state
                .lock()
                .map_err(|_| MachineError::Host("poisoned".into()))?
                .pause = true;
        }
        let mut out = Vec::new();
        for t in &self.vcpus {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                kick_thread(&t.handle);
                let s = t
                    .ctl
                    .state
                    .lock()
                    .map_err(|_| MachineError::Host("poisoned".into()))?;
                let (mut s, _) = t
                    .ctl
                    .cv
                    .wait_timeout(s, Duration::from_millis(1))
                    .map_err(|_| MachineError::Host("poisoned".into()))?;
                if let Some(r) = s.saved.take() {
                    out.push(r.map_err(MachineError::Host)?);
                    break;
                }
                if Instant::now() > deadline {
                    return Err(MachineError::Host("a vCPU did not pause".into()));
                }
            }
        }
        Ok(out)
    }

    fn halt_threads(&mut self) {
        self.bus.stop.store(true, Ordering::SeqCst);
        let _ = self.bus.kick.write(1);
        for t in self.vcpus.drain(..) {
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

fn open_disk(
    cfg: &Config,
    store: &Arc<PackStore>,
    base: KappaLabel71,
    tree_k: KappaLabel71,
    path: &Path,
    named: &kappa::Names,
    offsets: Option<&[u64]>,
) -> Result<KappaDisk, MachineError> {
    let tree_bytes = store
        .get(&tree_k)
        .map_err(store_err("disk tree"))?
        .ok_or_else(|| MachineError::Store("disk tree not in the store".into()))?;
    let tree = PieceTree::decode(&tree_bytes).map_err(store_err("disk tree"))?;
    let file = File::open(path).map_err(host("open base disk"))?;
    std::fs::create_dir_all(&cfg.scratch).map_err(host("scratch"))?;
    let ov_path = cfg.scratch.join(format!(
        "hv-overlay-{}-{}",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    let overlay = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&ov_path)
        .map_err(host("overlay"))?;
    // The overlay is the machine's alone: unlinked now, it disappears with the process.
    let _ = std::fs::remove_file(&ov_path);
    KappaDisk::new(
        file,
        base,
        tree,
        tree_k,
        overlay,
        named,
        offsets,
        store.clone(),
    )
    .map_err(|e| MachineError::Store(format!("disk: {e:?}")))
}

#[allow(unsafe_code)]
fn set_memory(vm: &VmFd, ram: &GuestRam, dirty_log: bool) -> Result<(), MachineError> {
    let region = kvm_userspace_memory_region {
        slot: 0,
        flags: if dirty_log {
            KVM_MEM_LOG_DIRTY_PAGES
        } else {
            0
        },
        guest_phys_addr: 0,
        memory_size: ram.len(),
        userspace_addr: ram.host_addr(),
    };
    // SAFETY: the mapping outlives the VM (both are owned by the machine, the mapping dropped
    // after the VM fd), and it is never unmapped while the slot exists.
    unsafe { vm.set_user_memory_region(region) }.map_err(host("memory slot"))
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
                Err(MachineError::Agent("no answer".into()))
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
        let written_before = self.store.bytes_written();
        let mut stats = self.read_stats();
        self.agent = None;
        let vcpu_states = self.pause()?;
        // No device may write RAM past this point: the device thread ends.
        self.bus.stop.store(true, Ordering::SeqCst);
        let _ = self.bus.kick.write(1);
        if let Some(d) = self.device.take() {
            let _ = d.join();
        }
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
            let mut d = self
                .vm
                .get_dirty_log(0, ram.len() as usize)
                .map_err(host("dirty log"))?;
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

        let (blocks, block_offsets, hashed) = self
            .disk
            .lock()
            .map_err(|_| MachineError::Host("disk".into()))?
            .sleep_names()
            .map_err(store_err("disk"))?;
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

/// Import the pinned files into `store` and return the base record's κ and the base: the
/// kernel's ELF (unpacked from `vmlinuz`), an initrd built from `agent` and the modules under
/// `modules` (the disk's own `/usr/lib/modules/<release>/kernel`), and the disk's piece table.
///
/// # Errors
///
/// [`MachineError`].
pub fn import(
    store_dir: &Path,
    vmlinuz: &Path,
    agent: &Path,
    modules: &Path,
    disk: &Path,
) -> Result<(KappaLabel71, Base), MachineError> {
    let store = PackStore::open(store_dir).map_err(store_err("open store"))?;
    let bz = std::fs::read(vmlinuz).map_err(host("read vmlinuz"))?;
    let elf = boot::vmlinux_from_bzimage(&bz).map_err(|e| MachineError::Boot(format!("{e:?}")))?;
    boot::Kernel::parse(&elf).map_err(|e| MachineError::Boot(format!("{e:?}")))?;
    let kernel = store.put("blake3", &elf).map_err(store_err("kernel"))?;
    let agent = std::fs::read(agent).map_err(host("read agent"))?;
    let mut mods = Vec::new();
    for m in boot::MODULES {
        let b = std::fs::read(modules.join(m)).map_err(host("read module"))?;
        let name = m.rsplit('/').next().unwrap_or(m).to_string();
        mods.push((name, b));
    }
    let initrd = store
        .put("blake3", &boot::initrd(&agent, &mods))
        .map_err(store_err("initrd"))?;
    let mut f = File::open(disk).map_err(host("open disk"))?;
    let mut b = hologram_space::PieceTreeBuilder::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf).map_err(host("read disk"))?;
        if n == 0 {
            break;
        }
        b.update(&buf[..n]);
    }
    let tree = b.finish();
    let disk_k = tree.kappa();
    let disk_tree = store
        .put("blake3", &tree.encode())
        .map_err(store_err("tree"))?;
    let base = Base {
        kernel,
        initrd,
        disk: disk_k,
        disk_tree,
        disk_path: disk.to_path_buf(),
    };
    let bk = store
        .put("blake3", &base.encode())
        .map_err(store_err("base"))?;
    store.flush().map_err(store_err("flush"))?;
    Ok((bk, base))
}

/// The workspace a sleeping machine holds, in the emulator's encoding, read from its manifest.
///
/// # Errors
///
/// [`MachineError::Store`].
pub fn workspace_of(store_dir: &Path, snapshot: &Snapshot) -> Result<Vec<u8>, MachineError> {
    let store = PackStore::open(store_dir).map_err(store_err("open store"))?;
    let bytes = match store.read_locator(snapshot) {
        Some((m, _, _)) => m,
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
    let bad = || MachineError::Store("device state".into());
    let mut r = Reader::new(&man.devices);
    Serial::new().restore(&mut r).ok_or_else(bad)?;
    Transport::device_state(&mut r).ok_or_else(bad)?; // virtio-blk
    let p9 = Transport::device_state(&mut r).ok_or_else(bad)?;
    let mut r = Reader::new(p9);
    let n = r.u32().map_err(|_| bad())? as usize;
    r.take(12 * n).map_err(|_| bad())?;
    Ok(r.take(p9.len() - 4 - 12 * n).map_err(|_| bad())?.to_vec())
}

/// The base record named `k`.
///
/// # Errors
///
/// [`MachineError::Store`].
pub fn load_base(store_dir: &Path, k: &KappaLabel71) -> Result<Base, MachineError> {
    let store = PackStore::open(store_dir).map_err(store_err("open store"))?;
    let b = store
        .get(k)
        .map_err(store_err("base"))?
        .ok_or_else(|| MachineError::Store("base not in the store".into()))?;
    Base::decode(&b).ok_or_else(|| MachineError::Store("not a base record".into()))
}
