//! The Mac backend: an unmodified arm64 Linux on Hypervisor.framework.
//!
//! The process owns guest RAM, maps it into the VM, and serves PL011 and virtio-mmio exits
//! with this crate's own devices. The GIC is the framework's. Sleep and wake of κ pages are
//! refused by name in this slice; a file written to the disk is kept by the disk folder.

pub mod boot;
pub mod fdt;
pub mod mem;
pub mod sys;
pub mod uart;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hologram_space::{KappaLabel71, KappaStore};

use crate::base::{open_disk, store_err};
use crate::layout_arm::{
    self, DTB_OFFSET, GICD_BASE, GICR_BASE, INITRD_OFFSET, MMIO_BASE, MMIO_SIZE, RAM_BASE,
    UART_BASE, UART_INTID, UART_SIZE, VIRTIO_INTID,
};
use crate::machine::{Base, Config, Engine, MachineError, Output, Snapshot, Stats};
use crate::pack::PackStore;
use crate::policy;
use crate::virtio::blk::Blk;
use crate::virtio::fs::{Workspace, P9};
use crate::virtio::gpu::{Display, Frame};
use crate::virtio::net::Forwards;
use crate::virtio::Transport;
use mem::GuestRam;
use uart::Pl011;

/// The handle the desktop app holds, on a Mac.
pub type NativeMachine = crate::native::NativeMachine<HvfMachine>;

/// Host processor: 0 x86-64, 1 arm64, 2 other (`hvArchMatch`).
#[must_use]
pub fn host_arch() -> u64 {
    if cfg!(target_arch = "aarch64") {
        1
    } else if cfg!(target_arch = "x86_64") {
        0
    } else {
        2
    }
}

/// Whether Hypervisor.framework can create a VM here.
#[must_use]
pub fn available() -> bool {
    sys::vm_create().is_ok() && {
        sys::vm_destroy();
        true
    }
}

/// Import an arm64 kernel, initrd and disk into `store`.
///
/// # Errors
///
/// [`MachineError`].
pub fn import(
    store_dir: &Path,
    kernel: &Path,
    initrd: &Path,
    disk: &Path,
    line: &str,
) -> Result<(KappaLabel71, Base), MachineError> {
    if !Base::line_allowed(line) {
        return Err(MachineError::Boot(
            "the command line is empty, too long, or not plain text".into(),
        ));
    }
    let store = PackStore::shared(store_dir).map_err(store_err("open store"))?;
    let raw = std::fs::read(kernel).map_err(|e| MachineError::Host(format!("read kernel: {e}")))?;
    let image = boot::image_from(&raw)?;
    let initrd =
        std::fs::read(initrd).map_err(|e| MachineError::Host(format!("read initrd: {e}")))?;
    let kernel = store.put("blake3", &image).map_err(store_err("kernel"))?;
    let initrd = store.put("blake3", &initrd).map_err(store_err("initrd"))?;
    let mut f =
        std::fs::File::open(disk).map_err(|e| MachineError::Host(format!("open disk: {e}")))?;
    let mut b = hologram_space::PieceTreeBuilder::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf)
            .map_err(|e| MachineError::Host(format!("read disk: {e}")))?;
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
        own_line: Some(line.to_string()),
    };
    let bk = store
        .put("blake3", &base.encode())
        .map_err(store_err("base"))?;
    store.flush().map_err(store_err("flush"))?;
    Ok((bk, base))
}

/// A running arm64 machine.
pub struct HvfMachine {
    ram: Arc<GuestRam>,
    bus: Arc<Bus>,
    workspace: Workspace,
    display: Display,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    vcpu: Arc<Mutex<Option<u64>>>,
}

struct Bus {
    ram: Arc<GuestRam>,
    uart: Mutex<Pl011>,
    transports: Vec<Mutex<Transport>>,
    stop: AtomicBool,
    why: Mutex<Option<String>>,
}

impl Bus {
    fn halt(&self, why: &str) {
        if let Ok(mut w) = self.why.lock() {
            w.get_or_insert_with(|| why.to_string());
        }
        self.stop.store(true, Ordering::SeqCst);
    }

    fn mmio_read(&self, gpa: u64, size: usize) -> u64 {
        let mut buf = vec![0u8; size];
        self.mmio(gpa, &mut buf, false);
        let mut v = 0u64;
        for (i, b) in buf.iter().enumerate() {
            v |= u64::from(*b) << (8 * i);
        }
        v
    }

    fn mmio_write(&self, gpa: u64, size: usize, val: u64) {
        let mut buf = vec![0u8; size];
        for i in 0..size {
            buf[i] = (val >> (8 * i)) as u8;
        }
        self.mmio(gpa, &mut buf, true);
    }

    fn mmio(&self, gpa: u64, buf: &mut [u8], write: bool) {
        if (UART_BASE..UART_BASE + UART_SIZE).contains(&gpa) {
            if let Ok(mut u) = self.uart.lock() {
                if write {
                    let v = u32::from_le_bytes(pad4(buf));
                    u.write(gpa - UART_BASE, v);
                } else {
                    let v = u.read(gpa - UART_BASE);
                    let b = v.to_le_bytes();
                    let n = buf.len().min(4);
                    buf[..n].copy_from_slice(&b[..n]);
                }
                sys::set_spi(UART_INTID, u.irq());
            }
            return;
        }
        if gpa >= MMIO_BASE {
            let slot = ((gpa - MMIO_BASE) / MMIO_SIZE) as usize;
            let off = (gpa - MMIO_BASE) % MMIO_SIZE;
            if let Some(t) = self.transports.get(slot) {
                if let Ok(mut t) = t.lock() {
                    if write {
                        if t.write(off, buf).is_some() {
                            let _ = t.notify(0, &*self.ram);
                        }
                    } else {
                        t.read(off, buf);
                    }
                }
                sys::set_spi(VIRTIO_INTID + slot as u32, true);
                sys::set_spi(VIRTIO_INTID + slot as u32, false);
            }
        }
    }
}

fn pad4(buf: &[u8]) -> [u8; 4] {
    let mut b = [0u8; 4];
    let n = buf.len().min(4);
    b[..n].copy_from_slice(&buf[..n]);
    b
}

impl HvfMachine {
    /// Boot `base` cold.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    pub fn boot(cfg: Config, base: &Base) -> Result<Self, MachineError> {
        refuse_start()?;
        let store = PackStore::shared(&cfg.store).map_err(store_err("open store"))?;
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
        let image = get(&base.kernel, "kernel")?;
        let initrd = get(&base.initrd, "initrd")?;
        let mem = cfg.mem_mib << 20;
        let ram =
            Arc::new(GuestRam::new(mem).map_err(|e| MachineError::Host(format!("map ram: {e}")))?);
        sys::vm_create()?;
        sys::vm_map(ram.as_ptr(), RAM_BASE, mem as usize)?;
        sys::gic_create(GICD_BASE, GICR_BASE)?;
        let load = RAM_BASE + boot::text_offset(&image);
        ram.write(load, &image)
            .map_err(|_| MachineError::Boot("kernel outside RAM".into()))?;
        let initrd_at = RAM_BASE + INITRD_OFFSET;
        ram.write(initrd_at, &initrd)
            .map_err(|_| MachineError::Boot("initrd outside RAM".into()))?;
        let dtb = fdt::dtb(
            mem,
            base.line(),
            Some((initrd_at, initrd_at + initrd.len() as u64)),
            2,
        );
        let dtb_at = RAM_BASE + DTB_OFFSET;
        ram.write(dtb_at, &dtb)
            .map_err(|_| MachineError::Boot("dtb outside RAM".into()))?;
        let disk = open_disk(
            &cfg,
            &store,
            base.disk,
            base.disk_tree,
            &base.disk_path,
            &Vec::new(),
            None,
            None,
            hologram_hv_policy::hv_block_new::run(base.form()),
        )?;
        store.forget_index();
        let disk = Arc::new(Mutex::new(disk));
        let workspace: Workspace =
            Arc::new(Mutex::new(hologram_emulator::emulator::ninep::Fs9p::new()));
        let transports = vec![
            Mutex::new(Transport::new(Box::new(Blk::new(disk)))),
            Mutex::new(Transport::new(Box::new(P9::new(workspace.clone())))),
        ];
        let stop = Arc::new(AtomicBool::new(false));
        let bus = Arc::new(Bus {
            ram: ram.clone(),
            uart: Mutex::new(Pl011::new()),
            transports,
            stop: AtomicBool::new(false),
            why: Mutex::new(None),
        });
        let vcpu = Arc::new(Mutex::new(None));
        let thread = spawn_vcpu(bus.clone(), dtb_at, load, stop.clone(), vcpu.clone())?;
        let mut m = Self {
            ram,
            bus,
            workspace,
            display: Display::new(None),
            stop,
            thread: Some(thread),
            vcpu,
        };
        m.wait_shell(Duration::from_secs(60))?;
        Ok(m)
    }

    fn wait_shell(&mut self, limit: Duration) -> Result<(), MachineError> {
        let t0 = Instant::now();
        while t0.elapsed() < limit {
            if self.bus.stop.load(Ordering::SeqCst) {
                return Err(MachineError::Host(self.why()));
            }
            let tail = self.console_tail();
            if tail.windows(2).any(|w| w == b"# " || w == b"$ ") {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(MachineError::Agent(format!(
            "no shell within {limit:?}: {}",
            String::from_utf8_lossy(&self.console_tail())
        )))
    }

    fn why(&self) -> String {
        self.bus
            .why
            .lock()
            .ok()
            .and_then(|w| w.clone())
            .unwrap_or_else(|| "stopped".into())
    }

    /// Type into the console.
    pub fn type_bytes(&self, bytes: &[u8]) {
        if let Ok(mut u) = self.bus.uart.lock() {
            u.push(bytes);
            sys::set_spi(UART_INTID, u.irq());
        }
    }

    /// Recent console bytes.
    #[must_use]
    pub fn console_tail(&self) -> Vec<u8> {
        self.bus
            .uart
            .lock()
            .map(|u| u.tail.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Run `cmd` on the guest shell.
    pub fn run_cmd(
        &mut self,
        cmd: &str,
        _cwd: &str,
        timeout: Duration,
    ) -> Result<Output, MachineError> {
        let mark = format!("HV_DONE_{}", Instant::now().elapsed().as_nanos());
        let line = format!("{cmd}; echo {mark}:$?\n");
        let before = self.console_tail().len();
        self.type_bytes(line.as_bytes());
        let t0 = Instant::now();
        while t0.elapsed() < timeout {
            let tail = self.console_tail();
            let text = String::from_utf8_lossy(&tail[before.min(tail.len())..]);
            if let Some(at) = text.find(&mark) {
                let rest = &text[at + mark.len()..];
                let code = rest
                    .strip_prefix(':')
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1);
                let stdout = text[..at].as_bytes().to_vec();
                return Ok(Output {
                    stdout,
                    stderr: Vec::new(),
                    exit_code: code,
                });
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(MachineError::Agent("no answer".into()))
    }

    /// Power off.
    pub fn power_off(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.bus.halt("power off");
        if let Ok(id) = self.vcpu.lock() {
            if let Some(id) = *id {
                sys::vcpu_exit(id);
            }
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        sys::vm_unmap(RAM_BASE, self.ram.len() as usize);
        sys::vm_destroy();
    }
}

fn spawn_vcpu(
    bus: Arc<Bus>,
    dtb: u64,
    entry: u64,
    stop: Arc<AtomicBool>,
    slot: Arc<Mutex<Option<u64>>>,
) -> Result<JoinHandle<()>, MachineError> {
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let created = sys::vcpu_create();
        let (id, exit) = match created {
            Ok(v) => v,
            Err(e) => {
                let _ = tx.send(Err(e));
                return;
            }
        };
        if let Ok(mut s) = slot.lock() {
            *s = Some(id);
        }
        let setup = (|| {
            sys::set_reg(id, sys::REG_PC, entry)?;
            sys::set_reg(id, sys::x(0), dtb)?;
            sys::set_reg(id, sys::REG_CPSR, 0x3c5)?;
            Ok(())
        })();
        if let Err(e) = setup {
            let _ = tx.send(Err(e));
            sys::vcpu_destroy(id);
            return;
        }
        let _ = tx.send(Ok(()));
        run_loop(id, exit, &bus, &stop);
        sys::vcpu_destroy(id);
    });
    rx.recv()
        .map_err(|_| MachineError::Host("vCPU thread died".into()))??;
    Ok(handle)
}

fn run_loop(id: u64, exit: *mut sys::Exit, bus: &Bus, stop: &AtomicBool) {
    while !stop.load(Ordering::SeqCst) && !bus.stop.load(Ordering::SeqCst) {
        if sys::vcpu_run(id).is_err() {
            bus.halt("hv_vcpu_run");
            break;
        }
        // SAFETY: the framework owns `exit` for the life of this vCPU; we only read it.
        let ex = unsafe { &*exit };
        if ex.reason == sys::EXIT_CANCELED {
            continue;
        }
        if ex.reason != sys::EXIT_EXCEPTION {
            continue;
        }
        if !handle_exception(
            id,
            bus,
            ex.exception.syndrome,
            ex.exception.physical_address,
        ) {
            break;
        }
    }
}

fn handle_exception(id: u64, bus: &Bus, syndrome: u64, gpa: u64) -> bool {
    let ec = (syndrome >> 26) & 0x3f;
    match ec {
        0x01 => true, // WFI/WFE
        0x16 | 0x17 => {
            psci(id, bus);
            let pc = sys::get_reg(id, sys::REG_PC).unwrap_or(0);
            let _ = sys::set_reg(id, sys::REG_PC, pc + 4);
            !bus.stop.load(Ordering::SeqCst)
        }
        0x24 => {
            mmio(id, bus, syndrome, gpa);
            let pc = sys::get_reg(id, sys::REG_PC).unwrap_or(0);
            let _ = sys::set_reg(id, sys::REG_PC, pc + 4);
            true
        }
        _ => {
            bus.halt(&format!("unhandled exit ec={ec:#x} gpa={gpa:#x}"));
            false
        }
    }
}

fn psci(id: u64, bus: &Bus) {
    let fid = sys::get_reg(id, sys::x(0)).unwrap_or(0);
    let ret = match fid {
        0x8400_0000 | 0x8400_000a => 0, // VERSION, FEATURES
        0x8400_0008 | 0xc400_0008 => {
            bus.halt("guest system off");
            0
        }
        0x8400_0009 | 0xc400_0009 => {
            bus.halt("guest system reset");
            0
        }
        _ => u64::MAX, // NOT_SUPPORTED
    };
    let _ = sys::set_reg(id, sys::x(0), ret);
}

fn mmio(id: u64, bus: &Bus, syndrome: u64, gpa: u64) {
    let isv = (syndrome >> 24) & 1;
    if isv == 0 {
        bus.halt("mmio without a syndrome");
        return;
    }
    let size = 1usize << ((syndrome >> 22) & 3);
    let srt = ((syndrome >> 16) & 0x1f) as u32;
    let write = (syndrome >> 6) & 1 == 1;
    if write {
        let val = if srt == 31 {
            0
        } else {
            sys::get_reg(id, sys::x(srt)).unwrap_or(0)
        };
        bus.mmio_write(gpa, size, val);
    } else {
        let val = bus.mmio_read(gpa, size);
        if srt != 31 {
            let _ = sys::set_reg(id, sys::x(srt), val);
        }
    }
}

fn refuse_start() -> Result<(), MachineError> {
    let present = u64::from(available());
    // Probe creates and destroys a VM; `available` already did that. Recreate happens in boot.
    match policy::mac_start(host_arch(), 1, present) {
        0 => Ok(()),
        1 => Err(MachineError::Boot(
            "mac.arch: the guest processor is not this Mac's".into(),
        )),
        _ => Err(MachineError::NoHypervisor(
            "mac.hypervisor: Hypervisor.framework is not available".into(),
        )),
    }
}

fn refuse_call(feat: u64) -> Result<(), MachineError> {
    match policy::mac_call(feat) {
        0 => Ok(()),
        3 => Err(MachineError::Host(
            "mac.sleep: sleep is not supported".into(),
        )),
        4 => Err(MachineError::Host("mac.wake: wake is not supported".into())),
        5 => Err(MachineError::Host(
            "mac.screen: the screen is not supported".into(),
        )),
        _ => Err(MachineError::Host(
            "mac.feature: this call is not supported".into(),
        )),
    }
}

impl Drop for HvfMachine {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.power_off();
        }
    }
}

impl Engine for HvfMachine {
    fn boot(cfg: Config, base: &Base) -> Result<Self, MachineError> {
        HvfMachine::boot(cfg, base)
    }
    fn wake(_cfg: Config, _snapshot: &Snapshot, _disk_path: &Path) -> Result<Self, MachineError> {
        refuse_call(2)?;
        Err(MachineError::Host("mac.wake: wake is not supported".into()))
    }
    fn run_cmd(&mut self, cmd: &str, cwd: &str, timeout: Duration) -> Result<Output, MachineError> {
        HvfMachine::run_cmd(self, cmd, cwd, timeout)
    }
    fn type_bytes(&self, bytes: &[u8]) {
        HvfMachine::type_bytes(self, bytes);
    }
    fn console_tail(&self) -> Vec<u8> {
        HvfMachine::console_tail(self)
    }
    fn workspace(&self) -> Workspace {
        self.workspace.clone()
    }
    fn adopt_workspace(&self, saved: &[u8]) {
        if let Ok(fs) = hologram_emulator::emulator::ninep::from_snapshot(saved) {
            if let Ok(mut w) = self.workspace.lock() {
                *w = fs;
            }
        }
    }
    fn sleep_now(&mut self) -> Result<(Snapshot, Stats), MachineError> {
        refuse_call(1)?;
        Err(MachineError::Host(
            "mac.sleep: sleep is not supported".into(),
        ))
    }
    fn power_off(&mut self) {
        HvfMachine::power_off(self);
    }
    fn halted(&self) -> Option<String> {
        self.bus.why.lock().ok().and_then(|w| w.clone())
    }
    fn ended(&self) -> bool {
        self.bus.stop.load(Ordering::SeqCst)
    }
    fn display(&self) -> Display {
        self.display.clone()
    }
    fn look(&self, _whole: bool) -> Frame {
        Frame::default()
    }
    fn look_tiles(&self, _whole: bool, _out: &mut Vec<u8>) -> Frame {
        Frame::default()
    }
    fn resize(&self, _width: u32, _height: u32) {}
    fn send_input(&self, _input: crate::virtio::input::Input) -> bool {
        false
    }
    fn forwards(&self) -> Forwards {
        Forwards::default()
    }
}

const _: () = assert!(layout_arm::PAGE == 4096);
