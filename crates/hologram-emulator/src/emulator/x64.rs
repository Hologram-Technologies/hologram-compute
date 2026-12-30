//! **The x86-64 (AMD64 / Intel 64) core** — the system emulator's third ISA
//! target (`CC-43`), alongside the [RISC-V](super) `RV64GC` core and the
//! [`aarch64`] `ARMv8-A` core.
//!
//! x86-64 is the ubiquitous registry architecture: most container images publish
//! a `linux/amd64` variant, so this is the core that lets the browser peer boot
//! the largest share of real devcontainers. Like the other cores it is a CPU over
//! the **shared device bus** (`devbus` (`super::devbus`)) — the κ-disk (`virtio`), the
//! console, the userspace NAT — so the disk, networking, and workspace are not
//! re-implemented per ISA (Law L4). Deterministic: identical image + input yield
//! identical console output and final state (Law L1/L5), so a κ snapshot is
//! reproducible across peers.
//!
//! **Architectural authority.** This core is built to the published x86-64
//! specification — the *Intel® 64 and IA-32 Architectures Software Developer's
//! Manual* (instruction semantics from Vol 2; long-mode paging, the local APIC +
//! APIC timer, the IDT and interrupt/exception delivery, the 8259-via-LINT0
//! virtual-wire mode, and `IA32_TSC` from Vol 3A). The SDM is imported and pinned
//! under `vv/artifacts/intel-sdm/` and, per the V&V governance, paired with an
//! external validator: `qemu-system-x86_64` (an independent SDM implementation) is
//! the differential oracle `CC-44` witnesses the boot against — behaviour is
//! defined by the spec and checked against the reference, never self-referentially.
//!
//! This module is the **long-mode integer core + platform** it boots on: the
//! 64-bit register file and `RFLAGS`, a flat 64-bit address space over guest RAM,
//! the legacy `16550` serial console (port `0x3f8`, the boot console), and the
//! decode/execute of the x86-64 integer instruction set (REX-prefixed,
//! ModRM/SIB-addressed). Conformance is built up instruction-by-instruction (the
//! analogue of the RISC-V core's riscv-tests, `CC-9`); the full real-mode→long-mode
//! Linux boot path composes on this core.

extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Why the core stopped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Halt {
    /// The step budget was exhausted (the caller drives more).
    OutOfBudget,
    /// A `hlt` with interrupts disabled — the guest powered off / wedged.
    Halted,
    /// An unsupported or malformed instruction was hit (the core does not yet
    /// implement it) — carries the faulting `rip`.
    Undefined(u64),
    /// A machine resumed with its RAM by name reached a page it could not have,
    /// or one that was not what its name names — carries the page's index.
    PageMissing(u64),
}

/// `RFLAGS` bits the integer core maintains.
mod flag {
    pub const CF: u64 = 1 << 0;
    pub const PF: u64 = 1 << 2;
    pub const AF: u64 = 1 << 4;
    pub const ZF: u64 = 1 << 6;
    pub const SF: u64 = 1 << 7;
    pub const OF: u64 = 1 << 11;
}

/// The legacy `16550` UART (the PC serial console at I/O port `0x3f8`) — the
/// boot console (`console=ttyS0`). Output is buffered for [`Cpu::console`]; input
/// is the terminal channel ([`Cpu::feed_console`], `CC-11`).
struct Uart {
    output: Vec<u8>,
    input: Vec<u8>,
    in_cursor: usize,
    /// Line Control Register — bit 7 (`DLAB`) selects the divisor latch over the
    /// data/IER registers; the kernel sets the word length here too.
    lcr: u8,
    /// Interrupt Enable Register (the kernel enables/disables UART IRQs).
    ier: u8,
    /// Modem Control Register — bit 4 (`LOOP`) puts the UART in the loopback the
    /// 8250 autodetection drives; the FIFO/scratch probes also run.
    mcr: u8,
    /// Scratch register (`0x3ff`) — the 8250 detection writes then reads it back
    /// to confirm a real UART is present.
    scratch: u8,
    /// FIFO Control Register shadow (the detection reads it back via IIR).
    fcr: u8,
    /// The divisor latch (the configured baud rate; written when `DLAB` is set).
    divisor: u16,
    /// Transmit-holding-register-empty interrupt pending (16550 THRE). Set on a
    /// THR-empty transition (a `THR` write, or enabling `ETBEI` while empty),
    /// CLEARED when the IIR is read — a one-shot per transition, not a level held
    /// while `ETBEI` is set. (A level THRE re-fires the serial ISR forever.)
    thre_pending: bool,
    /// dev-only access counters: [THR-write, IER-write, IIR-read, LSR-read,
    /// IRQ4-raise]. Used to diagnose the interrupt-driven-TX path (a livelock shows
    /// up as one of these exploding relative to retired instructions).
    dbg: [u64; 5],
}

/// The shared platform the core drives: the console and the substrate devices —
/// the κ-disk, the shared workspace filesystem, and the userspace network — the
/// *same* [`VirtioBlk`](super::VirtioBlk) / [`Virtio9p`](super::Virtio9p) /
/// [`VirtioNet`](super::VirtioNet) the RISC-V and AArch64 machines boot, serviced
/// by the one shared `devbus` (Law L4: devices are shared, not per-ISA).
/// dev-only (`cc44-trace`): set while the CPU is executing inside `__text_poke`,
/// so the CR3-switch / aliased-write trace fires only for the poke sequence.
#[cfg(feature = "cc44-trace")]
static TP_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct Sys {
    uart: Uart,
    /// The `virtio-blk` κ-disk rootfs (`CC-7`), when a disk is attached. The
    /// shared `devbus` services its queue against the κ-disk; the full long-mode
    /// boot path (`#12`) advertises the device to the guest.
    virtio: Option<super::VirtioBlk>,
    /// The `virtio-9p` device serving the shared workspace filesystem, when
    /// attached (`CC-15` parity); `None` otherwise.
    virtio9p: Option<super::Virtio9p>,
    /// The `virtio-net` device + the userspace TCP/IP NAT, when networking is
    /// attached (`CC-16` parity); `None` for an offline machine.
    virtionet: Option<super::VirtioNet>,
    /// The display, when the machine was booted with one ([`Cpu::boot_linux_initrd_display`]).
    display: Option<Display>,
    /// Its keyboard and tablet (virtio-input), with the display.
    input: [Option<Input>; 2],
    /// The host side of the in-process loopback bridge (ADR-020, `CC-33`
    /// parity), when the workbench dials guest listeners; `None` until
    /// [`Cpu::enable_loopback`] attaches it.
    loopback: Option<super::net::LoopbackHandle>,
    /// The interrupt-descriptor table register (`IDTR`): `(base, limit)` of the
    /// 64-bit IDT the kernel installs with `LIDT` — the long-mode boot path's
    /// interrupt delivery (`#12`).
    idtr: (u64, u16),
    /// The global-descriptor table register (`GDTR`): `(base, limit)`. The loader
    /// installs the boot GDT; the kernel reloads its own with `LGDT`.
    gdtr: (u64, u16),
    /// The task register (`TR`) selector + the TSS base (loaded by `LTR`); the
    /// `RSP0` field of the TSS gives the kernel stack on a ring transition.
    tr_base: u64,
    /// The model-specific registers the boot path touches beyond `EFER`
    /// (`FS_BASE`, `GS_BASE`, `KERNEL_GS_BASE`, `STAR`/`LSTAR`/`SFMASK` for
    /// `syscall`, the APIC base, …), keyed by the MSR number.
    msr: BTreeMap<u32, u64>,
    /// The minimal interrupt controller (legacy 8259 PIC pair + the local APIC
    /// the kernel uses) — enough to vector the PIT timer tick and the `virtio`
    /// IRQs so the boot completes.
    pic: Pic,
    /// The 8254 PIT channel-0 timer: a free-running source whose terminal counts
    /// raise IRQ 0 (the boot time base the kernel calibrates against).
    pit: Pit,
    /// The local APIC: the kernel switches the timer/IPI path to it; only the
    /// registers a UP boot drives are modelled (`SVR`, `EOI`, the LVT timer, the
    /// timer initial/current count + divide).
    lapic: Lapic,
    /// The I/O APIC (MMIO at `0xFEC0_0000`). Advertised via the ACPI MADT so Linux
    /// takes the *symmetric I/O* path — device IRQs route through the redirection
    /// table to the local APIC (not the legacy PIC), which lets the kernel run the
    /// tickless LAPIC timer instead of storming the periodic PIT.
    ioapic: Ioapic,
    /// The architected timestamp counter (`RDTSC`) — advanced in lockstep with the
    /// PIT so the kernel's delay loops and the TSC clocksource make progress.
    tsc: u64,
    /// A free-running step counter that paces the platform timers: they advance
    /// `true` once the machine has halted (a `hlt` with interrupts masked, the
    /// guest power-off) — the run loop then returns [`Halt::Halted`].
    halted: bool,
    /// SplitMix64 state for the hardware RNG (`RDRAND`/`RDSEED`). Seeded from a
    /// constant; each draw also mixes in the TSC so the stream is non-constant
    /// across the boot (the kernel only requires a varying value + `CF=1`).
    rng: u64,
    /// Free-running step counter pacing the PIT/APIC down-counters once per
    /// [`TICK_DIV`] steps (see [`Cpu::sys_tick`]).
    tdiv: u64,
    /// PCI CONFIG_ADDRESS latch (port 0xcf8). Readable so the kernel detects PCI
    /// config mechanism #1; the config-data port then returns all-ones (an empty
    /// bus — this machine's devices are virtio-mmio, not PCI).
    pci_addr: u32,
    /// A legacy PC's board (VGA, keyboard controller, CMOS, disks, the host
    /// BIOS), when the machine was booted as one ([`Cpu::from_pc`]).
    pc: Option<Box<crate::emulator::pc::Board>>,
}

impl Sys {
    fn new() -> Self {
        Sys {
            uart: Uart {
                output: Vec::new(),
                input: Vec::new(),
                in_cursor: 0,
                lcr: 0,
                ier: 0,
                mcr: 0,
                scratch: 0,
                fcr: 0,
                divisor: 1,
                thre_pending: false,
                dbg: [0; 5],
            },
            virtio: None,
            virtio9p: None,
            virtionet: None,
            display: None,
            input: [None, None],
            loopback: None,
            idtr: (0, 0),
            gdtr: (0, 0),
            tr_base: 0,
            msr: BTreeMap::new(),
            pic: Pic::new(),
            pit: Pit::new(),
            lapic: Lapic::new(),
            ioapic: Ioapic::new(),
            tsc: 0,
            halted: false,
            rng: 0x9e37_79b9_7f4a_7c15,
            tdiv: 0,
            pci_addr: 0,
            pc: None,
        }
    }

    /// Assert an ISA IRQ line. Once Linux has programmed + unmasked the line's
    /// I/O APIC redirection entry (symmetric I/O mode), deliver its configured
    /// vector to the local APIC; until then (early boot, before `setup_IO_APIC`)
    /// fall through to the legacy 8259 PIC. Because Linux masks the PIC at the same
    /// time it unmasks the matching IOAPIC entry, a line is only ever deliverable
    /// through one path. The PIT (ISA IRQ0) maps to GSI 2 per the MADT interrupt
    /// source override; the old cascade IRQ2 swaps to GSI 0 (unused).
    fn raise_irq(&mut self, irq: u8) {
        let gsi = match irq {
            0 => 2,
            2 => 0,
            n => n as usize,
        };
        if gsi < 24 {
            let e = self.ioapic.redir[gsi];
            if e & (1 << 16) == 0 {
                // Unmasked: deliver this entry's vector to the local APIC.
                let level = e & (1 << 15) != 0;
                // A level line whose Remote IRR is still set (not yet EOI'd)
                // coalesces — no second delivery, exactly as the 82093AA.
                if level && e & (1 << 14) != 0 {
                    return;
                }
                self.lapic.set_irr((e & 0xff) as u8);
                if level {
                    self.ioapic.redir[gsi] |= 1 << 14; // latch Remote IRR
                }
                return;
            }
        }
        self.pic.raise(irq);
    }

    /// Acknowledge a local-APIC interrupt (write to the EOI register). Clears the
    /// highest in-service vector, then — for level-triggered I/O APIC sources —
    /// clears Remote IRR on every redirection entry carrying that vector, the
    /// LAPIC↔IOAPIC EOI broadcast a real chipset performs. Edge sources carry no
    /// Remote IRR, so this is a no-op for them.
    fn lapic_eoi(&mut self) {
        let v = Lapic::highest(&self.lapic.isr);
        self.lapic.eoi();
        if let Some(v) = v {
            for e in &mut self.ioapic.redir {
                if *e & ((1 << 15) | (1 << 14)) == ((1 << 15) | (1 << 14)) && (*e & 0xff) as u8 == v
                {
                    *e &= !(1 << 14);
                }
            }
        }
    }
}

/// A segment register's architectural cache: the selector plus the hidden base /
/// limit / attribute the descriptor loaded. In 64-bit mode `CS.L` selects long
/// mode and most bases are ignored (treated as 0) except `FS`/`GS`, whose bases
/// come from the `FS_BASE`/`GS_BASE` MSRs.
#[derive(Clone, Copy, Default)]
struct Seg {
    selector: u16,
    base: u64,
    /// Bit set from the descriptor's `L` (long-mode code) attribute — `CS.L`.
    long: bool,
}

/// The legacy 8259A PIC pair (master + slave). The boot path programs them
/// (ICW1..ICW4, the IRQ masks) before switching to the APIC; modelling the mask +
/// the in-service/request latches lets IRQ 0 (the PIT) and the `virtio` lines
/// vector through the IDT during early boot.
struct Pic {
    /// IRQ mask (1 = masked), master IRQs 0..8 in the low byte, slave 8..16 high.
    mask: u16,
    /// Pending (requested) IRQ lines.
    request: u16,
    /// The vector offset the master/slave were remapped to (ICW2).
    base_master: u8,
    base_slave: u8,
    /// ICW initialization sequence step per chip (0 = idle).
    init_master: u8,
    init_slave: u8,
    /// In-service levels (legacy PC only): set when an IRQ is taken, cleared by
    /// its end of interrupt, so a level blocks those of lower priority.
    in_service: u16,
    /// OCW3's read select per chip (bit 0 master, bit 1 slave): ISR, not IRR.
    read_isr: u8,
}

impl Pic {
    fn new() -> Self {
        Pic {
            mask: 0xffff,
            request: 0,
            base_master: 0x08,
            base_slave: 0x70,
            init_master: 0,
            init_slave: 0,
            in_service: 0,
            read_isr: 0,
        }
    }
    /// Raise IRQ line `n` (0..16) — latch it as requested.
    fn raise(&mut self, n: u8) {
        if n < 16 {
            self.request |= 1 << n;
        }
    }
    /// The highest-priority unmasked pending IRQ and its vector, or `None`.
    fn pending(&self) -> Option<(u8, u8)> {
        let active = self.request & !self.mask;
        if active == 0 {
            return None;
        }
        let irq = active.trailing_zeros() as u8;
        let vec = if irq < 8 {
            self.base_master.wrapping_add(irq)
        } else {
            self.base_slave.wrapping_add(irq - 8)
        };
        Some((irq, vec))
    }
    fn ack(&mut self, irq: u8) {
        self.request &= !(1 << irq);
    }
}

/// The 8254 PIT channel-0 timer. Only what the kernel's PIT clock-event needs is
/// modelled: the reload value and a step-driven down-counter that raises IRQ 0
/// each time it wraps (the periodic tick the scheduler/clocksource run on).
struct Pit {
    /// The count loaded on each period; a 0 written is 65536 (0x10000).
    reload: u32,
    counter: u32,
    /// The latched low/high write toggle (the PIT is two byte-wide accesses).
    write_hi: bool,
    enabled: bool,
    /// Channel-0 mode: `true` = periodic (mode 2/3 — auto-reload, the legacy
    /// `HZ` tick), `false` = one-shot (mode 0 — fire once, then idle until the
    /// kernel reprograms a new deadline). The kernel's `clockevent` driver uses
    /// the PIT in one-shot mode and reprograms it from the tick handler; modelling
    /// that (rather than always auto-reloading) is what stops the tick handler's
    /// catch-up loop from re-firing forever and drowning the boot (`#12`).
    ch0_periodic: bool,
    /// Channel 2 — the speaker timer the kernel repurposes to *calibrate the TSC*
    /// (`pit_hpet_ptimer_calibrate_cpu`/`pit_calibrate_tsc`): it is gated on through
    /// port `0x61` bit 0, counts down once, and raises OUT2 (port `0x61` bit 5)
    /// when it reaches zero. The calibration busy-polls that OUT2 bit, so this must
    /// advance for the boot to get past TSC calibration (`#12`).
    ch2_reload: u16,
    ch2_counter: u32,
    ch2_write_hi: bool,
    /// The channel-2 gate (port `0x61` bit 0): counting only runs while it is set.
    ch2_gate: bool,
    /// OUT2 has gone high (the one-shot count expired) — reflected in `IN 0x61`
    /// bit 5, which the calibration loop waits on.
    ch2_out: bool,
}

impl Pit {
    fn new() -> Self {
        Pit {
            reload: 0,
            counter: 0,
            write_hi: false,
            enabled: false,
            ch0_periodic: true,
            ch2_reload: 0,
            ch2_counter: 0,
            ch2_write_hi: false,
            ch2_gate: false,
            ch2_out: false,
        }
    }
}

/// The local APIC (memory-mapped at the default `0xFEE0_0000`). Only the
/// registers a uniprocessor boot drives: the spurious-vector register (enable),
/// `EOI`, and the LVT timer + its initial/current count and divide — enough to
/// deliver the APIC-timer tick once the kernel migrates off the PIT.
struct Lapic {
    /// Spurious-interrupt vector register; bit 8 is the APIC software-enable.
    svr: u32,
    /// LVT timer entry: the vector (low 8 bits), mask (bit 16), mode (bit 17 =
    /// periodic).
    lvt_timer: u32,
    initial_count: u32,
    current_count: u32,
    divide: u32,
    /// The task-priority register — interrupts at or below `TPR` are deferred.
    tpr: u32,
    /// Interrupt Request Register — the 256-bit pending-interrupt bitmap (the LVT
    /// timer, and IPIs delivered through the ICR). A real local-APIC IRR.
    irr: [u64; 4],
    /// In-Service Register — vectors currently being handled, cleared on `EOI`.
    /// Provides interrupt priority/nesting exactly as the hardware LAPIC (and the
    /// AArch64 GIC active-state) do.
    isr: [u64; 4],
}

impl Lapic {
    fn new() -> Self {
        Lapic {
            svr: 0xff, // disabled at reset; vector 0xff
            lvt_timer: 1 << 16,
            initial_count: 0,
            current_count: 0,
            divide: 1,
            tpr: 0,
            irr: [0; 4],
            isr: [0; 4],
        }
    }
    fn enabled(&self) -> bool {
        self.svr & (1 << 8) != 0
    }
    /// Set an Interrupt Request Register bit (a pending interrupt vector).
    fn set_irr(&mut self, vec: u8) {
        self.irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
    }
    /// The highest set vector in a 256-bit register, or `None`.
    fn highest(reg: &[u64; 4]) -> Option<u8> {
        for w in (0..4).rev() {
            if reg[w] != 0 {
                return Some((w as u32 * 64 + (63 - reg[w].leading_zeros())) as u8);
            }
        }
        None
    }
    /// The highest pending vector deliverable now: its priority class (`vec >> 4`)
    /// must exceed both the TPR class and any in-service vector's class.
    fn deliverable(&self) -> Option<u8> {
        let v = Self::highest(&self.irr)?;
        let isr_class = u32::from(Self::highest(&self.isr).map_or(0, |i| i >> 4));
        if u32::from(v >> 4) > isr_class && u32::from(v >> 4) > (self.tpr >> 4) {
            Some(v)
        } else {
            None
        }
    }
    /// Move a delivered vector IRR -> ISR (in-service until `EOI`).
    fn take(&mut self, vec: u8) {
        self.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
        self.isr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
    }
    /// End-of-interrupt: clear the highest in-service vector.
    fn eoi(&mut self) {
        if let Some(v) = Self::highest(&self.isr) {
            self.isr[(v >> 6) as usize] &= !(1u64 << (v & 63));
        }
    }
}

/// The I/O APIC (Intel 82093AA), MMIO at [`IOAPIC_BASE`]. A UP machine drives it
/// through the indirect IOREGSEL/IOWIN window: the 24-entry redirection table maps
/// each Global System Interrupt (GSI) to a destination vector, which we deliver to
/// the local APIC. Linux discovers it via the MADT and switches to symmetric I/O
/// mode — the path that arms the tickless LAPIC timer (no PIT storm).
struct Ioapic {
    /// IOAPIC ID (bits 27:24 of the ID register).
    id: u32,
    /// IOREGSEL latch — the indirect register index the next IOWIN access targets.
    ioregsel: u32,
    /// The 24 redirection-table entries (64-bit each). Reset masked (bit 16 set).
    redir: [u64; 24],
}

impl Ioapic {
    fn new() -> Self {
        Ioapic {
            id: 0,
            ioregsel: 0,
            // Every entry masked at reset (bit 16), as the 82093AA powers up.
            redir: [1 << 16; 24],
        }
    }
    /// Read the indirect register currently selected by IOREGSEL.
    fn read(&self) -> u32 {
        match self.ioregsel {
            0x00 => (self.id & 0xf) << 24, // ID
            // Version 0x20 in bits 7:0; "max redirection entry" = 23 (24 entries)
            // in bits 23:16 — Linux reads this to size the GSI space (GSI 0-23).
            0x01 => 0x0017_0020,
            0x02 => (self.id & 0xf) << 24, // arbitration ID
            i @ 0x10..=0x3f => {
                let n = ((i - 0x10) / 2) as usize;
                let e = self.redir[n];
                // Delivery Status (bit 12) is read-only-0; the rest reads back.
                let dword = if i & 1 == 0 {
                    e as u32
                } else {
                    (e >> 32) as u32
                };
                if i & 1 == 0 {
                    dword & !(1 << 12)
                } else {
                    dword
                }
            }
            _ => 0,
        }
    }
    /// Write the indirect register currently selected by IOREGSEL.
    fn write(&mut self, val: u32) {
        match self.ioregsel {
            0x00 => self.id = (val >> 24) & 0xf,
            i @ 0x10..=0x3f => {
                let n = ((i - 0x10) / 2) as usize;
                if i & 1 == 0 {
                    self.redir[n] = (self.redir[n] & 0xffff_ffff_0000_0000) | u64::from(val);
                } else {
                    self.redir[n] =
                        (self.redir[n] & 0x0000_0000_ffff_ffff) | (u64::from(val) << 32);
                }
            }
            _ => {} // version / arbitration are read-only
        }
    }
}

// The `virtio-mmio` transport slots the x86-64 core exposes. They sit in a
// dedicated high MMIO window (above any guest RAM the boot core sizes), so a
// physical access there is unambiguously a device, never RAM — the x86-64
// analogue of QEMU `microvm`'s `virtio-mmio` region. Each slot is the standard
// `virtio-mmio` register block; the devices behind them are the shared
// [`devbus`](super::devbus), identical to the other two cores (Law L4). Only the
// transport (this window + the interrupt path) is per-ISA.
const VIRTIO_BLK_BASE: u64 = 0xD000_0000;
const VIRTIO_BLK_END: u64 = 0xD000_0200;
/// The second `virtio-mmio` slot — the VirtIO **9P** device (the shared
/// workspace filesystem, `CC-15`), serviced by the shared `devbus`.
const VIRTIO_9P_BASE: u64 = 0xD000_0200;
const VIRTIO_9P_END: u64 = 0xD000_0400;
/// The third `virtio-mmio` slot — the VirtIO **network** device (`CC-16`): the
/// userspace TCP/IP NAT, serviced by the shared `devbus`.
const VIRTIO_NET_BASE: u64 = 0xD000_0400;
const VIRTIO_NET_END: u64 = 0xD000_0600;
/// The display's registers (bochs-display's MMIO BAR): the EDID block at 0,
/// the VGA ports at 0x400, the DISPI registers at 0x500, the QEMU extension at 0x600.
const DISPLAY_BASE: u64 = 0xD000_1000;
const DISPLAY_END: u64 = 0xD000_2000;
/// The keyboard and the tablet (virtio-mmio, virtio-input), and their lines.
const INPUT_BASE: [u64; 2] = [0xD000_0800, 0xD000_0A00];
const INPUT_IRQ: [u8; 2] = [13, 14];
/// The tablet's axes run 0 to this.
pub const TABLET_MAX: u32 = 0x7fff;

/// A **virtio-input** device (virtio 1.x, device 18) over virtio-mmio: a
/// keyboard (every key code) or a tablet (absolute X and Y, three buttons, a
/// wheel). Linux's `virtio_input` makes each an evdev device. The host hands it
/// events ([`Cpu::input_event`]); each goes into a buffer the guest posted on
/// the event queue, 8 bytes: type, code, value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Input {
    tablet: bool,
    status: u32,
    device_features_sel: u32,
    driver_features_sel: u32,
    driver_features: [u32; 2],
    queue_sel: u32,
    queue_num: [u32; 2],
    queue_ready: [u32; 2],
    desc_addr: [u64; 2],
    avail_addr: [u64; 2],
    used_addr: [u64; 2],
    last_avail: [u16; 2],
    interrupt_status: u32,
    /// The configuration query the driver selected (select, subsel).
    select: u8,
    subsel: u8,
    /// Events waiting for a buffer (not machine state: a snapshot drops them).
    pending: alloc::collections::VecDeque<[u8; 8]>,
}

impl Input {
    fn new(tablet: bool) -> Self {
        Input {
            tablet,
            status: 0,
            device_features_sel: 0,
            driver_features_sel: 0,
            driver_features: [0; 2],
            queue_sel: 0,
            queue_num: [0; 2],
            queue_ready: [0; 2],
            desc_addr: [0; 2],
            avail_addr: [0; 2],
            used_addr: [0; 2],
            last_avail: [0; 2],
            interrupt_status: 0,
            select: 0,
            subsel: 0,
            pending: alloc::collections::VecDeque::new(),
        }
    }

    /// The answer to the selected configuration query (virtio 1.2, 5.8.4).
    fn config(&self) -> Vec<u8> {
        let bits = |codes: &[u16]| {
            let mut b = vec![
                0u8;
                codes
                    .iter()
                    .map(|c| usize::from(*c) / 8 + 1)
                    .max()
                    .unwrap_or(0)
            ];
            for c in codes {
                b[usize::from(*c) / 8] |= 1 << (c % 8);
            }
            b
        };
        match (self.select, self.subsel, self.tablet) {
            (0x01, _, false) => b"holospace keyboard".to_vec(),
            (0x01, _, true) => b"holospace tablet".to_vec(),
            // ID_DEVIDS: bus virtual (6), vendor, product, version.
            (0x03, _, t) => [6u16, 0x1af4, 0x0001 + u16::from(t), 1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            // EV_BITS
            (0x11, 0x01, false) => bits(&(1..=248).collect::<Vec<u16>>()), // EV_KEY: every key
            (0x11, 0x01, true) => bits(&[0x110, 0x111, 0x112]), // BTN_LEFT, RIGHT, MIDDLE
            (0x11, 0x02, true) => bits(&[0x08]),                // EV_REL: REL_WHEEL
            (0x11, 0x03, true) => bits(&[0x00, 0x01]),          // EV_ABS: X, Y
            // ABS_INFO for X and Y: min, max, fuzz, flat, res.
            (0x12, 0x00 | 0x01, true) => [0u32, TABLET_MAX, 0, 0, 0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            _ => Vec::new(),
        }
    }

    /// A register, or `width` bytes of the configuration space, little-endian: the
    /// driver reads ABS_INFO's 32-bit `min`/`max` whole, and a byte-wide answer to
    /// that would leave the tablet's range 0..255.
    fn read(&self, off: u64, width: usize) -> u64 {
        if (0x108..0x188).contains(&off) {
            let config = self.config();
            let at = (off - 0x108) as usize;
            return (0..width.clamp(1, 8)).fold(0u64, |v, k| {
                v | u64::from(*config.get(at + k).unwrap_or(&0)) << (8 * k)
            });
        }
        let q = self.queue_sel.min(1) as usize;
        match off {
            0x000 => 0x7472_6976,
            0x004 => 2,
            0x008 => 18, // input
            0x00c => 0x554d_4551,
            0x010 => u64::from(self.device_features_sel == 1), // VERSION_1
            0x034 => 64,
            0x044 => u64::from(self.queue_ready[q]),
            0x060 => u64::from(self.interrupt_status),
            0x070 => u64::from(self.status),
            0x0fc => 0,
            0x100 => u64::from(self.select),
            0x101 => u64::from(self.subsel),
            0x102 => self.config().len().min(128) as u64,
            _ => 0,
        }
    }

    /// A register written; `true` when the event queue was notified.
    fn write(&mut self, off: u64, value: u32) -> bool {
        let q = self.queue_sel.min(1) as usize;
        match off {
            0x014 => self.device_features_sel = value,
            0x020 => self.driver_features[self.driver_features_sel.min(1) as usize] = value,
            0x024 => self.driver_features_sel = value,
            0x030 => self.queue_sel = value,
            0x038 => self.queue_num[q] = value,
            0x044 => self.queue_ready[q] = value,
            0x050 => return value == 0,
            0x064 => self.interrupt_status &= !value,
            0x070 => {
                self.status = value;
                if value == 0 {
                    // A reset.
                    *self = Input {
                        tablet: self.tablet,
                        ..Input::new(self.tablet)
                    };
                }
            }
            0x080 => self.desc_addr[q] = (self.desc_addr[q] & !0xffff_ffff) | u64::from(value),
            0x084 => {
                self.desc_addr[q] = (self.desc_addr[q] & 0xffff_ffff) | (u64::from(value) << 32)
            }
            0x090 => self.avail_addr[q] = (self.avail_addr[q] & !0xffff_ffff) | u64::from(value),
            0x094 => {
                self.avail_addr[q] = (self.avail_addr[q] & 0xffff_ffff) | (u64::from(value) << 32)
            }
            0x0a0 => self.used_addr[q] = (self.used_addr[q] & !0xffff_ffff) | u64::from(value),
            0x0a4 => {
                self.used_addr[q] = (self.used_addr[q] & 0xffff_ffff) | (u64::from(value) << 32)
            }
            0x100 => self.select = value as u8,
            0x101 => self.subsel = value as u8,
            _ => {}
        }
        false
    }

    /// Put waiting events in buffers the guest posted; `true` when any went.
    fn deliver(&mut self, mem: &mut super::devbus::GuestRam) -> bool {
        let qsz = self.queue_num[0] as u16;
        if self.queue_ready[0] == 0 || qsz == 0 {
            return false;
        }
        let mut sent = false;
        while let Some(ev) = self.pending.front().copied() {
            let avail_idx = mem.rd16(self.avail_addr[0] + 2);
            if self.last_avail[0] == avail_idx {
                break; // no buffer: the event waits
            }
            let slot = self.last_avail[0] % qsz;
            let head = mem.rd16(self.avail_addr[0] + 4 + 2 * u64::from(slot));
            let addr = mem.rd64(self.desc_addr[0] + 16 * u64::from(head));
            mem.write_bytes(addr, &ev);
            let used_idx = mem.rd16(self.used_addr[0] + 2);
            let ring = self.used_addr[0] + 4 + 8 * u64::from(used_idx % qsz);
            mem.wr32(ring, u32::from(head));
            mem.wr32(ring + 4, 8);
            mem.wr16(self.used_addr[0] + 2, used_idx.wrapping_add(1));
            self.last_avail[0] = self.last_avail[0].wrapping_add(1);
            self.pending.pop_front();
            sent = true;
        }
        if sent {
            self.interrupt_status |= 1;
        }
        sent
    }

    fn snapshot_into(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.tablet));
        for v in [
            self.status,
            self.device_features_sel,
            self.driver_features_sel,
            self.driver_features[0],
            self.driver_features[1],
            self.queue_sel,
            self.interrupt_status,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for q in 0..2 {
            out.extend_from_slice(&self.queue_num[q].to_le_bytes());
            out.extend_from_slice(&self.queue_ready[q].to_le_bytes());
            out.extend_from_slice(&self.desc_addr[q].to_le_bytes());
            out.extend_from_slice(&self.avail_addr[q].to_le_bytes());
            out.extend_from_slice(&self.used_addr[q].to_le_bytes());
            out.extend_from_slice(&self.last_avail[q].to_le_bytes());
        }
        out.push(self.select);
        out.push(self.subsel);
    }

    fn restore(r: &mut super::SnapshotReader) -> Result<Self, super::SnapshotError> {
        let mut d = Input::new(r.u8()? != 0);
        d.status = r.u32()?;
        d.device_features_sel = r.u32()?;
        d.driver_features_sel = r.u32()?;
        d.driver_features = [r.u32()?, r.u32()?];
        d.queue_sel = r.u32()?;
        d.interrupt_status = r.u32()?;
        for q in 0..2 {
            d.queue_num[q] = r.u32()?;
            d.queue_ready[q] = r.u32()?;
            d.desc_addr[q] = r.u64()?;
            d.avail_addr[q] = r.u64()?;
            d.used_addr[q] = r.u64()?;
            d.last_avail[q] = r.u16()?;
        }
        d.select = r.u8()?;
        d.subsel = r.u8()?;
        Ok(d)
    }
}

/// The end of every device window under `VIRTIO_BLK_BASE`.
const DEVICES_END: u64 = DISPLAY_END;
/// The display's framebuffer when the host names no size: this much at the top
/// of RAM below the device window, a power of two, so its BAR is aligned to its
/// size.
pub const FB_DEFAULT: usize = 8 << 20;
/// The largest framebuffer a machine may have: room for 3840x2160 at 32 bits
/// with a second page, as Linux 6.12's `bochs` driver wants (see
/// [`Cpu::set_display_preferred`]).
pub const FB_MAX: usize = 64 << 20;

/// Whether `bytes` can be a display's framebuffer: a power of two from
/// [`FB_DEFAULT`] to [`FB_MAX`].
#[must_use]
pub const fn fb_size_ok(bytes: usize) -> bool {
    bytes.is_power_of_two() && bytes >= FB_DEFAULT && bytes <= FB_MAX
}

/// The EDID block a host's monitor is described by: 128 bytes.
const EDID_LEN: usize = 128;

/// A **bochs-display** (QEMU's `-device bochs-display`, PCI 1234:1111): the
/// device Linux's `bochs` DRM driver drives. Its framebuffer is ordinary RAM,
/// so the guest draws with plain stores and a host reads the pixels straight
/// from `Cpu::ram`; its mode is the VBE DISPI registers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Display {
    /// Where the framebuffer is in RAM (and so in guest-physical memory).
    fb_base: u64,
    /// The DISPI registers, by index (ID, XRES, YRES, BPP, ENABLE, BANK,
    /// VIRT_WIDTH, VIRT_HEIGHT, X_OFFSET, Y_OFFSET, VIDEO_MEMORY_64K). The last
    /// is the framebuffer's size, in 64 KiB.
    regs: [u16; 16],
    /// PCI command register, and the BARs as the guest last wrote them.
    command: u16,
    bar0: u32,
    bar2: u32,
    /// The monitor: an EDID block at offset 0 of the registers, once the host
    /// names a mode ([`Cpu::set_display_preferred`]). The monitor is the host's,
    /// not the machine's, so a snapshot does not carry it: a resumed machine has
    /// none until the host names a mode again.
    edid: Option<[u8; EDID_LEN]>,
}

impl Display {
    fn new(fb_base: u64, fb_size: u64) -> Self {
        debug_assert!(fb_size_ok(fb_size as usize));
        let mut regs = [0u16; 16];
        regs[0] = 0xB0C5; // VBE_DISPI_ID5
        regs[0xa] = (fb_size >> 16) as u16; // VIDEO_MEMORY_64K
        Display {
            fb_base,
            regs,
            command: 0,
            bar0: fb_base as u32 | 0x8,
            bar2: DISPLAY_BASE as u32,
            edid: None,
        }
    }

    /// The framebuffer's size in bytes, as VIDEO_MEMORY_64K tells it.
    fn fb_size(&self) -> u64 {
        u64::from(self.regs[0xa]) << 16
    }

    /// A configuration dword of PCI 0:1.0.
    fn config(&self, reg: u32) -> u32 {
        match reg {
            0x00 => 0x1111_1234,             // vendor 1234, device 1111
            0x04 => u32::from(self.command), // command; status 0
            0x08 => 0x0380_0002,             // display controller, other; revision 2
            0x10 => self.bar0,               // framebuffer (prefetchable, 32-bit)
            0x18 => self.bar2,               // registers
            0x2c => 0x1100_1af4,             // subsystem: QEMU's
            _ => 0,
        }
    }

    /// A configuration dword written. A BAR answers its size when written all
    /// ones, as BARs do; an address written elsewhere is kept.
    fn set_config(&mut self, reg: u32, value: u32) {
        match reg {
            0x04 => self.command = value as u16,
            0x10 => self.bar0 = (value & !(self.fb_size() as u32 - 1)) | 0x8,
            0x18 => self.bar2 = value & !0xfff,
            _ => {}
        }
    }

    /// A register of the MMIO window.
    fn read(&self, off: u64, width: usize) -> u64 {
        match off {
            // The EDID block, when the host named a mode; else nothing there,
            // and the guest's driver finds no EDID header.
            0..=0x7f => self.edid.map_or(0, |e| {
                (0..width.min(8)).fold(0, |v, i| {
                    let b = e.get(off as usize + i).copied().unwrap_or(0);
                    v | u64::from(b) << (8 * i)
                })
            }),
            0x500..=0x51f => u64::from(self.regs[((off - 0x500) / 2) as usize]),
            0x600 => 8,                          // the QEMU extension's size
            0x604 => 0x1e1e_1e1e,                // little-endian framebuffer
            _ if width == 1 || off < 0x500 => 0, // the VGA ports read 0
            _ => 0,
        }
    }

    fn write(&mut self, off: u64, value: u64) {
        if let 0x500..=0x51f = off {
            let i = ((off - 0x500) / 2) as usize;
            // ID and the memory size are the device's own.
            if i != 0 && i != 0xa {
                self.regs[i] = value as u16;
            }
        }
    }

    /// The mode the guest set: (width, height, bits per pixel, the width of a
    /// line in pixels, the first line shown), or `None` while the display is off.
    fn mode(&self) -> Option<(u32, u32, u32, u32, u32)> {
        (self.regs[4] & 1 != 0).then(|| {
            let (x, y, bpp) = (
                u32::from(self.regs[1]),
                u32::from(self.regs[2]),
                u32::from(self.regs[3]),
            );
            let line = u32::from(self.regs[6]).max(x);
            (x, y, bpp, line, u32::from(self.regs[9]))
        })
    }

    /// Whether the monitor may prefer `width` x `height`: at least 640x480,
    /// both multiples of 8, no more than an EDID detailed timing holds (4095),
    /// and two 32-bit pages of it in the framebuffer. Linux 6.12's `bochs`
    /// driver checks modes with `drm_vram_helper_mode_valid`, which refuses a
    /// mode larger than half the video memory; a preferred mode it refuses
    /// would be dropped in the guest without a word.
    fn mode_fits(&self, width: u32, height: u32) -> bool {
        width >= 640
            && height >= 480
            && width.is_multiple_of(8)
            && height.is_multiple_of(8)
            && width <= 0xfff
            && height <= 0xfff
            && u64::from(width) * u64::from(height) * 4 <= self.fb_size() / 2
    }

    fn snapshot_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.fb_base.to_le_bytes());
        for r in self.regs {
            out.extend_from_slice(&r.to_le_bytes());
        }
        out.extend_from_slice(&self.command.to_le_bytes());
        out.extend_from_slice(&self.bar0.to_le_bytes());
        out.extend_from_slice(&self.bar2.to_le_bytes());
    }

    fn restore(r: &mut super::SnapshotReader) -> Result<Self, super::SnapshotError> {
        let fb_base = r.u64()?;
        let mut regs = [0u16; 16];
        for v in &mut regs {
            *v = r.u16()?;
        }
        // The framebuffer's size is VIDEO_MEMORY_64K's; it is one a boot gives.
        // (A legacy PC's framebuffer is the top 8 MiB of its RAM, which need not
        // be aligned to its size, so the base is not checked.)
        if !fb_size_ok((u64::from(regs[0xa]) << 16) as usize) {
            return Err(super::SnapshotError::Malformed);
        }
        Ok(Display {
            fb_base,
            regs,
            command: r.u16()?,
            bar0: r.u32()?,
            bar2: r.u32()?,
            edid: None,
        })
    }
}

/// An EDID 1.4 block describing a monitor whose preferred mode is `width` x
/// `height` at about 60 Hz, with 640x480, 800x600 and 1024x768 at 60 Hz as
/// established timings. The caller has checked the mode ([`Display::mode_fits`]).
///
/// Layout (VESA E-EDID 1.4): 0-7 header; 8-17 vendor and product; 18-19
/// version 1.4; 20-24 basic display parameters; 25-34 colour (sRGB); 35-37
/// established timings; 38-53 standard timings (none); 54-125 four 18-byte
/// descriptors (the preferred detailed timing, the name, two dummies); 126
/// extensions (none); 127 checksum.
fn edid(width: u32, height: u32) -> [u8; EDID_LEN] {
    let mut e = [0u8; EDID_LEN];
    e[0..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
    // Manufacturer "HLG" (three 5-bit letters, big-endian), product 1, no serial.
    let id = |c: u8| u16::from(c - b'@');
    let vendor = id(b'H') << 10 | id(b'L') << 5 | id(b'G');
    e[8..10].copy_from_slice(&vendor.to_be_bytes());
    e[10..12].copy_from_slice(&1u16.to_le_bytes());
    e[17] = (2026 - 1990) as u8; // year of manufacture
    e[18] = 1; // EDID 1.4
    e[19] = 4;
    e[20] = 0xa0; // digital input, 8 bits a colour, interface not named
    e[21] = 0; // size not given: a window has no fixed size
    e[22] = 0;
    e[23] = 120; // gamma 2.2
    e[24] = 0x06; // RGB 4:4:4; sRGB the default; the preferred mode is native

    // sRGB's primaries and D65 white, 10 bits each (x 1024).
    let c: [u16; 8] = [655, 338, 307, 614, 154, 61, 320, 337];
    e[25] = ((c[0] & 3) << 6 | (c[1] & 3) << 4 | (c[2] & 3) << 2 | (c[3] & 3)) as u8;
    e[26] = ((c[4] & 3) << 6 | (c[5] & 3) << 4 | (c[6] & 3) << 2 | (c[7] & 3)) as u8;
    for (i, v) in c.iter().enumerate() {
        e[27 + i] = (v >> 2) as u8;
    }
    e[35] = 0x21; // 640x480 and 800x600 at 60 Hz
    e[36] = 0x08; // 1024x768 at 60 Hz
    e[37] = 0x00;
    e[38..54].fill(0x01); // no standard timings

    // The preferred detailed timing: reduced blanking (CVT-RB's horizontal
    // 48/32/80), a vertical blank of at least 460 us, about 60 Hz.
    let (hblank, hfront, hsync) = (160u32, 48u32, 32u32);
    let vblank = height.div_ceil(32).max(23);
    let (vfront, vsync) = (3u32, 5u32);
    let total = u64::from(width + hblank) * u64::from(height + vblank) * 60;
    let clock = total.div_ceil(10_000).min(0xffff) as u16; // in 10 kHz
    let d = &mut e[54..72];
    d[0..2].copy_from_slice(&clock.to_le_bytes());
    d[2] = width as u8;
    d[3] = hblank as u8;
    d[4] = ((width >> 8 & 0xf) << 4 | (hblank >> 8 & 0xf)) as u8;
    d[5] = height as u8;
    d[6] = vblank as u8;
    d[7] = ((height >> 8 & 0xf) << 4 | (vblank >> 8 & 0xf)) as u8;
    d[8] = hfront as u8;
    d[9] = hsync as u8;
    d[10] = ((vfront & 0xf) << 4 | (vsync & 0xf)) as u8;
    d[11] = ((hfront >> 8 & 3) << 6
        | (hsync >> 8 & 3) << 4
        | (vfront >> 4 & 3) << 2
        | (vsync >> 4 & 3)) as u8;
    // 12-14: image size not given; 15-16: no border.
    d[17] = 0x1e; // digital separate sync, both positive; not interlaced, no stereo

    // The monitor's name; then two dummy descriptors.
    let name = &mut e[72..90];
    name[3] = 0xfc;
    name[5..18].copy_from_slice(b"Hologram\n    ");
    e[93] = 0x10;
    e[111] = 0x10;

    e[126] = 0; // no extension blocks
    e[127] = 0u8.wrapping_sub(e[..127].iter().fold(0u8, |s, b| s.wrapping_add(*b)));
    e
}

/// The base of guest RAM (a flat physical address space; the boot core runs with
/// paging off / identity-mapped until the kernel installs its own page tables).
const RAM_BASE: u64 = 0x0;

// The legacy ISA IRQ lines the `virtio-mmio` devices vector through (the values
// the kernel learns from the `virtio_mmio.device=<size>@<base>:<irq>` command
// line). They sit on the slave 8259 so the boot path's IRQ delivery reaches the
// device drivers (`CC-45`).
const VIRTIO_BLK_IRQ: u8 = 11;
const VIRTIO_9P_IRQ: u8 = 10;
const VIRTIO_NET_IRQ: u8 = 12;

/// Emulator-steps per PIT/APIC down-counter decrement — one shared rate for every
/// platform timer. With the PIT at its architectural 1.193182 MHz, this fixes the
/// guest-time granularity at `TICK_DIV × 1.193182` steps per microsecond, which is
/// what bounds the cost of a busy-wait delay (`udelay`/`delay_tsc` and absent-device
/// poll timeouts spin in emulator steps proportional to it). Kept small so those
/// delays — and a long device-probe timeout — do not burn billions of steps, while
/// still large enough that the tick period (`reload × TICK_DIV` steps) far exceeds
/// the tick handler (no "timer storm"). One coherent rate keeps the kernel's
/// calibration and its tick in step. (See [`TSC_PER_STEP`] for `cpu_khz`.)
const TICK_DIV: u64 = 16;

/// TSC ticks advanced per emulator step. With [`TICK_DIV`] this sets the frequency
/// the kernel calibrates: `cpu_khz = TSC_PER_STEP × TICK_DIV × 1.193182 MHz`
/// (≈ 2.44 GHz here — a realistic CPU, so `udelay`'s cycle budget is sane). The TSC
/// advances every step for fine `sched_clock` resolution; only the down-counters
/// are paced by `TICK_DIV`, so this factor sets `cpu_khz` independently of the
/// delay-cost granularity above.
///
/// The TSC advances at this constant rate **per step** and nothing else perturbs
/// it — the core models an **invariant TSC** (a constant-rate counter independent
/// of cache misses / CPU frequency), which modern x86-64 provides and which Linux
/// **requires** when it selects the TSC as its clocksource. A previous model
/// charged extra TSC cycles on a data-cache miss (to fake the timing jitter
/// `jitterentropy` harvests); that made the TSC rate address-dependent, so it
/// drifted against the PIT-paced tick the kernel calibrated its TSC→ns conversion
/// against, and after ~24 minutes of guest time the accumulated timekeeping error
/// corrupted guest memory (`malloc(): unsorted double linked list corrupted` →
/// PID-1 panic — the defect that made a long-running amd64 devcontainer unusable).
/// The entropy that fake jitter fed is unnecessary here: every holospace boot
/// passes `random.trust_cpu=on` and the core provides `RDRAND`, so the crng seeds
/// from the hardware RNG and never falls back to `jitterentropy`.
const TSC_PER_STEP: u64 = 128;

/// A direct-mapped software TLB entry: caches a virtual-page → physical-frame
/// translation so a hot loop does not re-walk the 4-level page table on every
/// access. An entry is live when its `gen` matches [`Cpu::tlb_gen`] (the global
/// flush counter, bumped on a `CR0`/`CR4` write), its `pgen` matches
/// [`Cpu::pcid_gen`]`[pcid]` (the per-PCID flush counter, bumped on a flushing
/// `CR3` load / `INVLPG`), and its `pcid` matches the active PCID — so a `CR3`
/// switch between address spaces (the kernel's ASID scheme, and `text_poke`'s
/// poking-mm ping-pong) keeps every PCID's translations instead of cold-flushing.
#[derive(Clone, Copy)]
struct TlbEntry {
    tag: u64,
    frame: u64,
    /// The effective page permissions (the AND of the R/W and U/S bits across the
    /// walked levels), cached so the fast path enforces write-protection (COW) and
    /// user/supervisor access exactly as a fresh walk would.
    writable: bool,
    user_ok: bool,
    /// Cleared by a single-page `INVLPG` (a precise invalidation) without disturbing
    /// the rest of the TLB — so a COW/unmap flush of one page does not cold-flush the
    /// whole address space, which is the difference between a warm and a perpetually
    /// cold TLB under a `fork`+`exec`-heavy userspace.
    valid: bool,
    /// Bit 63 was set at some level of the walk (meaningful under `EFER.NXE`).
    no_exec: bool,
    pcid: u16,
    gen: u64,
    pgen: u64,
}

/// Direct-mapped TLB sets, indexed by the virtual page number.
const TLB_SETS: usize = 1024;

/// MMU instrumentation for the x86-64 core — pure counters, no architected effect.
/// Boot/perf diagnostics: a fault *storm* (a copy-on-write loop from a stale
/// software-TLB entry, a demand-paging loop) is otherwise invisible — the boot is
/// just "slow". These turn it into a number: compare against retired instructions
/// (`Cpu::insns`) to see whether the core is making progress or thrashing the MMU.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct MmuStats {
    /// `#PF` with P=1: a write to a read-only page, or a user access to a supervisor
    /// page — copy-on-write, write-protect, and the user/supervisor boundary.
    pub protection_faults: u64,
    /// `#PF` with P=0: demand paging — a level of the walk was not-present.
    pub not_present_faults: u64,
    /// Software-TLB permission re-validations that resolved a stale denial (the
    /// coherence re-walk firing) — high counts mean the kernel is upgrading page
    /// permissions without a flush our TLB sees, which the re-walk then repairs.
    pub tlb_revalidations: u64,
    /// Page-table walks that filled a TLB entry (i.e. a software-TLB miss). If this
    /// approaches the retired-instruction count, the working set is thrashing the
    /// direct-mapped TLB and every access is paying a 4-level walk.
    pub tlb_fills: u64,
}

#[path = "x64_fpu.rs"]
mod fpu;
#[path = "x64_legacy.rs"]
mod legacy;
#[path = "x64_pager.rs"]
mod pager;
#[path = "x64_probe.rs"]
mod probe;
pub use super::BlkRecord;
pub use super::DiskImage;
pub use pager::PageSource;
pub use probe::{UnitCall, UnitMemory, UnitRecord, UnitWatch};

/// The x86-64 long-mode integer core.
pub struct Cpu {
    /// The 16 general-purpose registers (`rax`,`rcx`,`rdx`,`rbx`,`rsp`,`rbp`,
    /// `rsi`,`rdi`,`r8`..`r15`).
    r: [u64; 16],
    /// The instruction pointer.
    rip: u64,
    /// The flags register (`RFLAGS`).
    rflags: u64,
    /// Where a compiled block is handed the value it read from memory.
    jit_val: u64,
    /// Compiled code's own translation cache (`x64_jit`): per TLB set, a read
    /// and a write entry of (page tag, host offset). Empty without compiled code.
    jtlb: Vec<u64>,
    /// Where `jtlb` starts in memory, for compiled code to read; 0 without it.
    jtlb_ptr: u64,
    /// The jtlb's current epoch, odd; an entry is live only while its tag
    /// carries it. Bumping it drops every entry at once.
    jtlb_epoch: u64,
    /// What the jtlb's entries were made under (`x64_jit`): when it changes,
    /// the epoch moves.
    jtlb_key: (u64, u16, u64, u8, u64),
    /// Compiled code's dispatch table (`x64_jit`): addresses compiled pages
    /// are entered at, so one page goes on into the next without the run loop.
    /// Four words a slot; empty without compiled code.
    dispatch: Vec<u64>,
    /// Where `dispatch` starts in memory; 0 without it.
    dispatch_ptr: u64,
    /// The dispatch table's epoch, odd: a slot is live only while it carries it.
    dispatch_epoch: u64,
    /// The code generation the dispatch table was filled at.
    dispatch_code_gen: u64,
    /// What the dispatch table's slots were made under: when it changes, its
    /// epoch moves. (Not the CPL or the address space: each slot carries its
    /// own, in `dispatch_ctx`'s form.)
    dispatch_key: (u64, u16, u64, bool),
    /// The context a dispatch slot is filled in and taken only in: the CPL,
    /// the active PCID, and that PCID's flush generation (low 44 bits); and
    /// whether paging is on.
    dispatch_ctx: u64,
    /// Where `tlb` starts in memory, for compiled code to check a dispatch
    /// slot's page against the TLB entry it was filled under.
    tlb_ptr: u64,
    /// A count per TLB set, moved whenever that set is filled or dropped: the
    /// key of a dispatch slot's cached check of its page's TLB entry.
    tlb_ver: Vec<u32>,
    /// Where `tlb_ver` starts in memory; 0 without it.
    tlb_ver_ptr: u64,
    /// Where compiled code that goes on into another page leaves which: its
    /// piece in the low half, its function in the high.
    jit_chain: u64,
    /// Retired-instruction counter — a monotonic count of guest instructions the
    /// core has executed (informational; the x86-64 analogue of the RISC-V
    /// `INSTRET` CSR).
    insns: u64,
    /// The kernel unit a lockstep run watches, if any (`x64_probe.rs`).
    probe: Option<Box<probe::UnitProbe>>,
    /// Every `virtio-blk` request answered, when a lockstep run asked for them.
    blk_trace: Option<Vec<BlkRecord>>,
    /// A lockstep run is holding the guest's clocks still (`x64_probe.rs`).
    clock_held: bool,
    /// Delivered-interrupt histogram, indexed by vector — a dev differential
    /// against qemu's `-d int` (e.g. v=0xec LAPIC timer, v=0x24 COM1/IRQ4, v=0x0e
    /// `#PF`). A starved timer count means the scheduler is not ticking.
    int_counts: Box<[u64; 256]>,
    /// MMU instrumentation (counters only — no effect on the architected state).
    /// Permanent boot/perf diagnostics: a fault *storm* (e.g. a copy-on-write loop
    /// from a stale software-TLB entry, or a demand-paging loop) shows up as one of
    /// these counters exploding relative to retired instructions — turning
    /// "the boot is mysteriously slow" into a measured number, not a guess.
    mmu_stats: MmuStats,
    /// Control registers: `cr0` (paging/protection), `cr2` (page-fault address),
    /// `cr3` (the PML4 physical base), `cr4` (PAE et al.).
    cr0: u64,
    cr2: u64,
    cr3: u64,
    cr4: u64,
    /// `IA32_EFER` — `LME`/`LMA` (long mode enabled/active) live here.
    efer: u64,
    /// The debug registers `DR0..DR7`. `cpu_init` zeroes them on every CPU bring-up
    /// (`MOV DRn, r` / `MOV r, DRn` — opcodes `0F 23` / `0F 21`); no hardware
    /// breakpoints are armed during the boot, so they are plain storage that reads
    /// back what was written (DR4/DR5 alias DR6/DR7 architecturally, immaterial here).
    dr: [u64; 8],
    /// The 16 **SSE** registers `XMM0..XMM15` (128-bit each). The x86-64 baseline
    /// ISA mandates SSE2, so every stock `linux-amd64` binary uses them: glibc's
    /// IFUNC-selected string/memory routines (`memcpy`/`memset`/`strlen`/`memchr`
    /// …) are SSE2, and `movd`/`movq`/`movdqa` appear from process startup. The
    /// integer + data-movement SSE/SSE2 instructions operate on these (`sse_0f`).
    xmm: [u128; 16],
    /// The x87 floating-point unit (`x64_fpu.rs`).
    fpu: fpu::Fpu,
    /// The pages a machine resumed by name is still waiting for (`x64_pager.rs`).
    pager: Option<Box<pager::Pager>>,
    /// Tests only: which physical pages the processor reached, when sized.
    #[cfg(test)]
    touched: core::cell::RefCell<Vec<u8>>,
    /// The six segment registers (`ES,CS,SS,DS,FS,GS` — indexed by [`SegId`]).
    /// In long mode the bases are 0 except `FS`/`GS`; `CS.long` selects 64-bit.
    seg: [Seg; 6],
    /// The current privilege level (`CPL`, `CS.RPL`): 0 in the kernel, 3 in
    /// userspace — selects the syscall/interrupt stack switch.
    cpl: u8,
    /// The segment override in effect for the instruction being decoded (an `FS`
    /// (`0x64`) / `GS` (`0x65`) prefix), so a memory operand adds that segment's
    /// base — the kernel's per-CPU `%gs:` and the userspace `%fs:` accesses.
    /// Reset at the start of every instruction.
    cur_seg: Option<SegId>,
    /// Whether a `REX` prefix is present on the instruction being decoded. With
    /// no `REX`, a byte register operand `4..=7` selects the **high byte**
    /// (`AH`/`CH`/`DH`/`BH`); with `REX` it selects the low byte of
    /// `RSP`/`RBP`/`RSI`/`RDI` (`SPL`/`BPL`/`SIL`/`DIL`).
    rex_present: bool,
    /// `STI` set `IF` in the instruction just executed: interrupts stay held for
    /// one more instruction (SDM Vol 2, STI), so `sti; hlt` and `sti; ret` cannot
    /// be split by an interrupt.
    sti_shadow: bool,
    /// The decode-once fast path is in use ([`Cpu::set_fast_path`]).
    fast: bool,
    /// Its cache of decoded instructions; allocated when first used. Not machine
    /// state: a record is checked against guest memory every time it is used.
    fast_cache: Vec<Fast>,
    /// What runs compiled blocks, when something does; see [`jit`].
    blocks: Option<Box<dyn jit::BlockHost>>,
    jit_cache: Vec<jit::Slot>,
    /// Compiled pages of guest code, and where each is by guest page and frame.
    jit_pages: Vec<jit::PageCode>,
    jit_page_index: BTreeMap<(u64, usize), Vec<u32>>,
    /// Every live compiled piece by its start and frame: its page and piece number.
    jit_entries: BTreeMap<(u64, usize), (u32, u16)>,
    /// One byte a page of RAM: compiled code was made from this page and it
    /// has not been stored to since. A store to such a page moves `code_gen`.
    code_bits: Vec<u8>,
    /// Moves whenever RAM compiled code came from may have changed; a compiled
    /// page checked at the current generation needs no checking again.
    code_gen: u64,
    /// Instructions compiled blocks have run.
    jit_insns: u64,
    /// How often an address is reached before it is compiled.
    jit_hot: u32,
    /// The block host takes tail calls: compiled code goes on into another
    /// page's code by `return_call_indirect`, without coming back.
    jit_tail: bool,
    /// Times compiled code went on into another page by a tail call; counted
    /// by the code itself. Not machine state.
    jit_tails: u64,
    /// What the compiled blocks did, counted; not machine state.
    jit_stats: jit::BlockStats,
    /// `jit_stats.module_bytes` at the last flush ([`Cpu::flush_compiled`]).
    jit_flushed_bytes: u64,
    /// When asked for: the instructions run outside compiled blocks in quiet
    /// stretches, by opcode and why no block took them. Not machine state.
    jit_census: Option<BTreeMap<(u8, u16), u64>>,
    /// Why the last [`Cpu::run_block`] that ran nothing did not, for the
    /// census (see [`Cpu::block_census`]). Not machine state.
    jit_why: u8,
    /// [`Cpu::run_until_idle`] is running: an idle `HLT` ends the run.
    stop_on_idle: bool,
    /// An idle `HLT` happened while `stop_on_idle` was set.
    idle_hit: bool,
    /// The instruction now running touched a device. Set by the MMIO paths,
    /// cleared by the fast path before each instruction; see [`Cpu::run_quiet`].
    noisy: bool,
    /// Guest RAM (physical, based at [`RAM_BASE`]).
    ram: Vec<u8>,
    /// A page fault latched mid-instruction by the MMU (a not-present page-table
    /// walk while paging is on). The faulting linear address and the `#PF` error
    /// code; [`Cpu::step`] restores the pre-instruction register state and
    /// vectors `#PF` (the kernel's early `do_early_exception` → `early_make_pgtable`
    /// lazily maps boot data through `early_top_pgt` exactly as on real hardware).
    fault: Option<PageFault>,
    /// A direct-mapped software TLB over [`Cpu::translate_acc`] (see [`TlbEntry`]).
    tlb: Vec<TlbEntry>,
    tlb_gen: u64,
    /// Inline instruction-fetch translation cache. A single instruction decodes
    /// through several `fetch_u8` calls (prefixes, opcode, ModRM/SIB, displacement,
    /// immediate) — almost always on one code page — and every byte would otherwise
    /// re-run [`translate_acc`]'s TLB lookup. This caches the *current code page's*
    /// VA→frame translation so the bytes after the first are a direct RAM read. It is
    /// validated against `tlb_gen` + the active PCID's `pcid_gen` (so any TLB/paging
    /// flush invalidates it for free) and is purely a read-through accelerator over
    /// `translate_acc` — portable (no JIT/`std` dependency). `ifetch_gen == 0` (the
    /// reserved pre-flush generation, real generations start at 1) means "empty".
    ifetch_tag: u64,
    ifetch_frame: u64,
    ifetch_gen: u64,
    ifetch_pgen: u64,
    ifetch_pcid: u16,
    /// Per-PCID TLB generations (`CR4.PCIDE`). A `CR3` load without the no-flush
    /// hint bumps only the loaded PCID's generation, so the other address spaces'
    /// cached translations survive — the kernel reuses a handful of ASIDs and
    /// `text_poke` ping-pongs between the kernel mm and a temporary poking-mm.
    /// Indexed by the 12-bit PCID.
    pcid_gen: Vec<u64>,
    sys: Option<Box<Sys>>,
    /// The machine is a legacy PC ([`Cpu::from_pc`]): outside long mode it runs
    /// the legacy decoder (`x64_legacy.rs`).
    legacy: bool,
    /// Each segment's limit and default size, which only legacy modes use.
    lseg: [legacy::LSeg; 6],
    /// The A20 line (legacy PC): when clear, physical bit 20 reads as zero.
    a20: bool,
    /// The legacy processor is halted, waiting for an interrupt.
    halted_legacy: bool,
    /// The 8254 channel-0 read state (legacy PC): a latched count, and whether
    /// the next read returns the high byte.
    lpit: (Option<u16>, bool),
    /// The task register's selector (legacy `LTR`/`STR`).
    l_tr: u16,
    /// The last fault the legacy decoder delivered (vector, CS, IP); diagnosis.
    l_last_fault: Option<(u8, u16, u32)>,
    /// The drive a legacy PC boots from.
    pc_boot: crate::emulator::pc::BootDrive,
    /// The host's tablet as a legacy PC's mouse sees it: the last position
    /// reported (in screen pixels), the position being reported, the buttons
    /// last sent and the buttons now.
    tablet: Tablet,
}

/// A legacy PC's mouse, as [`Cpu`] keeps it: last position reported, position
/// being reported, buttons last sent, buttons now.
type Tablet = (Option<(i32, i32)>, (u32, u32), u8, u8);

/// A page fault latched by the MMU during an instruction's memory access (`#12`):
/// the faulting linear address (→ `CR2`) and the architectural error code.
#[derive(Clone, Copy)]
struct PageFault {
    addr: u64,
    error: u64,
}

/// `#PF` (page fault) — IDT vector 14.
const VEC_PAGE_FAULT: u8 = 14;
/// `#PF` error-code bits: P (the fault was a protection violation, not
/// not-present), W/R (write), U/S (user-mode access).
const PF_ERR_PRESENT: u64 = 1 << 0;
const PF_ERR_WRITE: u64 = 1 << 1;
const PF_ERR_USER: u64 = 1 << 2;
/// I/D: the fault was an instruction fetch. Reported only while no-execute is
/// enabled (SDM Vol 3A, 4.7; this core has no SMEP).
const PF_ERR_FETCH: u64 = 1 << 4;
/// `EFER.NXE` — bit 63 of a paging entry forbids fetching from the page.
const EFER_NXE: u64 = 1 << 11;

// Register indices.
const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSP: usize = 4;
const RBP: usize = 5;
const RSI: usize = 6;
const RDI: usize = 7;

/// Segment-register indices (the SReg field encoding: ES,CS,SS,DS,FS,GS).
#[derive(Clone, Copy)]
enum SegId {
    Es = 0,
    Cs = 1,
    Ss = 2,
    Ds = 3,
    Fs = 4,
    Gs = 5,
}

/// `RFLAGS.IF` — the interrupt-enable flag (`STI`/`CLI`).
const RFLAGS_IF: u64 = 1 << 9;
/// `CR4.PCIDE` — process-context identifiers enable.
const CR4_PCIDE: u64 = 1 << 17;
/// `CR0.WP` — write protect. When set, even a supervisor (CPL 0) write to a
/// read-only page faults; the kernel sets it so copy-on-write is enforced for its
/// own `copy_*_user` accesses to user pages, not only for CPL 3.
const CR0_WP: u64 = 1 << 16;
/// `RFLAGS.DF` — the direction flag (string-op increment/decrement).
const RFLAGS_DF: u64 = 1 << 10;
/// `RFLAGS.AC` — the alignment-check / access-control flag. Under `CR4.SMAP`, a
/// supervisor-mode access to a user page is permitted only while `AC = 1`; the
/// kernel sets it with `STAC` around deliberate user accesses (`copy_*_user`,
/// `clear_user`/`padzero`, …) and clears it with `CLAC`. Honouring `STAC`/`CLAC`
/// is required for any SMAP-enabled kernel to load and run a userspace binary.
const RFLAGS_AC: u64 = 1 << 18;

// The model-specific registers the long-mode boot path drives.
const MSR_EFER: u32 = 0xC000_0080;
const MSR_STAR: u32 = 0xC000_0081;
const MSR_LSTAR: u32 = 0xC000_0082;
const MSR_SFMASK: u32 = 0xC000_0084;
const MSR_FS_BASE: u32 = 0xC000_0100;
const MSR_GS_BASE: u32 = 0xC000_0101;
const MSR_KERNEL_GS_BASE: u32 = 0xC000_0102;
const MSR_APIC_BASE: u32 = 0x1B;
/// `IA32_ARCH_CAPABILITIES` — the read-only MSR reporting which speculative-execution
/// vulnerability classes the CPU is immune to. A faithful, non-speculative emulator
/// is immune to all of them; reporting that lets the kernel skip the mitigations
/// (notably PTI), matching the qemu oracle.
const MSR_IA32_ARCH_CAPABILITIES: u32 = 0x10A;
const RDCL_NO: u64 = 1 << 0; // not vulnerable to Rogue Data Cache Load (Meltdown) → no PTI
const IBRS_ALL: u64 = 1 << 1; // enhanced IBRS always on (no retpoline needed)
const SSB_NO: u64 = 1 << 4; // not vulnerable to Speculative Store Bypass
const MDS_NO: u64 = 1 << 5; // not vulnerable to Microarchitectural Data Sampling
const IF_PSCHANGE_MC_NO: u64 = 1 << 6; // no instruction-fetch page-size-change MCE
const TAA_NO: u64 = 1 << 8; // not vulnerable to TSX Async Abort

// The local-APIC MMIO window (the architectural default base).
const LAPIC_BASE: u64 = 0xFEE0_0000;
const LAPIC_END: u64 = 0xFEE0_1000;
/// The I/O APIC MMIO page (IOREGSEL at +0x00, IOWIN at +0x10).
const IOAPIC_BASE: u64 = 0xFEC0_0000;
const IOAPIC_END: u64 = 0xFEC0_1000;

impl Cpu {
    /// A fresh core with `ram_bytes` of zeroed RAM and `rip`/`rsp` reset.
    #[must_use]
    pub fn new(ram_bytes: usize) -> Self {
        Cpu {
            r: [0; 16],
            rip: RAM_BASE,
            rflags: 0x2, // bit 1 is reserved-1
            jit_val: 0,
            jtlb: Vec::new(),
            jtlb_ptr: 0,
            jtlb_epoch: 1,
            jtlb_key: (u64::MAX, 0, 0, 0, 0),
            dispatch: Vec::new(),
            dispatch_ptr: 0,
            dispatch_epoch: 1,
            dispatch_code_gen: 0,
            dispatch_key: (u64::MAX, 0, 0, false),
            dispatch_ctx: 0,
            tlb_ptr: 0,
            tlb_ver: Vec::new(),
            tlb_ver_ptr: 0,
            jit_chain: 0,
            insns: 0,
            probe: None,
            blk_trace: None,
            clock_held: false,
            int_counts: Box::new([0; 256]),
            mmu_stats: MmuStats::default(),
            dr: [0; 8],
            xmm: [0; 16],
            fpu: fpu::Fpu::default(),
            pager: None,
            #[cfg(test)]
            touched: core::cell::RefCell::new(Vec::new()),
            cr0: 0,
            cr2: 0,
            cr3: 0,
            cr4: 0,
            efer: 0,
            seg: [Seg::default(); 6],
            cpl: 0,
            cur_seg: None,
            rex_present: false,
            sti_shadow: false,
            fast: true,
            fast_cache: Vec::new(),
            blocks: None,
            jit_cache: Vec::new(),
            jit_pages: Vec::new(),
            jit_page_index: BTreeMap::new(),
            jit_entries: BTreeMap::new(),
            code_bits: Vec::new(),
            code_gen: 0,
            jit_insns: 0,
            jit_hot: jit::HOT,
            jit_tail: false,
            jit_tails: 0,
            jit_stats: jit::BlockStats::default(),
            jit_flushed_bytes: 0,
            jit_census: None,
            jit_why: 0,
            stop_on_idle: false,
            idle_hit: false,
            noisy: false,
            ram: vec![0u8; ram_bytes],
            fault: None,
            tlb: vec![
                TlbEntry {
                    tag: 0,
                    frame: 0,
                    writable: false,
                    user_ok: false,
                    valid: false,
                    no_exec: false,
                    pcid: 0,
                    gen: 0,
                    pgen: 0,
                };
                TLB_SETS
            ],
            tlb_gen: 1,
            ifetch_tag: 0,
            ifetch_frame: 0,
            ifetch_gen: 0,
            ifetch_pgen: 0,
            ifetch_pcid: 0,
            pcid_gen: vec![1; 4096],
            sys: Some(Box::new(Sys::new())),
            legacy: false,
            lseg: [legacy::LSeg::default(); 6],
            a20: true,
            halted_legacy: false,
            lpit: (None, false),
            l_tr: 0,
            l_last_fault: None,
            pc_boot: crate::emulator::pc::BootDrive::Floppy,
            tablet: (None, (0, 0), 0, 0),
        }
    }

    /// Whether 4-level paging is active (long mode: `CR0.PG` & `CR4.PAE` &
    /// `EFER.LME`). When off, virtual addresses are physical (the boot core runs
    /// identity-mapped until the kernel installs `CR3`).
    fn paging(&self) -> bool {
        const PG: u64 = 1 << 31;
        const PAE: u64 = 1 << 5;
        const LME: u64 = 1 << 8;
        self.cr0 & PG != 0
            && (self.cr4 & PAE != 0 && self.efer & LME != 0 || self.legacy && self.efer & LME == 0)
    }

    /// Translate a linear address to a physical one through the 4-level page
    /// tables (`PML4 → PDPT → PD → PT`), honouring 2 MiB and 1 GiB large pages.
    /// Returns the linear address unchanged when paging is off; a not-present
    /// entry falls back to the linear address. A non-faulting view for tooling
    /// and tests ([`Cpu::vv_dbg`], the paging unit test); the executing core
    /// translates through [`Cpu::translate_acc`], which delivers a `#PF` instead.
    fn translate(&self, vaddr: u64) -> u64 {
        if !self.paging() {
            return vaddr;
        }
        self.walk(vaddr).map_or(vaddr, |(pa, _, _, _, _)| pa)
    }

    /// Walk the 4-level page tables for `vaddr`, returning the physical address or
    /// the `#PF` error code for the first not-present level (the page-fault path a
    /// real long-mode boot takes — the kernel maps boot data lazily on `#PF`).
    /// `write`/`user` shape the error code; when paging is off the address is
    /// physical (the identity-mapped boot core before it installs `CR3`).
    fn walk(&self, vaddr: u64) -> Result<(u64, bool, bool, u64, bool), ()> {
        if self.legacy && self.efer & (1 << 8) == 0 {
            return self.walk_legacy(vaddr);
        }
        // The caller (`translate_acc`/`translate`) checks paging is on. The returned
        // tuple is `(physical address, writable, user-accessible, leaf-entry phys
        // addr)` — the effective R/W and U/S permissions are the AND of those bits
        // across every walked level (so the caller can enforce write-protection and
        // the user/supervisor boundary), and the leaf address lets it set the
        // Accessed/Dirty bits like real hardware. `Err(())` means a level was
        // not-present.
        let pml4 = self.cr3 & 0x000f_ffff_ffff_f000;
        let idx = |lvl: u32| ((vaddr >> (12 + 9 * lvl)) & 0x1ff) * 8;
        let ent = |base: u64, i: u64| self.rd_phys(base + i, 8);
        let present = |e: u64| e & 1 != 0;
        let next = |e: u64| e & 0x000f_ffff_ffff_f000;
        let rw = |e: u64| (e >> 1) & 1 != 0;
        let us = |e: u64| (e >> 2) & 1 != 0;
        // No-execute is the OR of bit 63 across the walked levels.
        let nx = |e: u64| e >> 63 != 0;

        let e4 = ent(pml4, idx(3));
        if !present(e4) {
            return Err(());
        }
        let (mut w, mut u, mut x) = (rw(e4), us(e4), nx(e4));
        let a3 = next(e4) + idx(2);
        let e3 = ent(next(e4), idx(2));
        if !present(e3) {
            return Err(());
        }
        w &= rw(e3);
        u &= us(e3);
        x |= nx(e3);
        if e3 & (1 << 7) != 0 {
            // 1 GiB page
            return Ok((
                (e3 & 0x000f_ffff_c000_0000) | (vaddr & 0x3fff_ffff),
                w,
                u,
                a3,
                x,
            ));
        }
        let a2 = next(e3) + idx(1);
        let e2 = ent(next(e3), idx(1));
        if !present(e2) {
            return Err(());
        }
        w &= rw(e2);
        u &= us(e2);
        x |= nx(e2);
        if e2 & (1 << 7) != 0 {
            // 2 MiB page
            return Ok((
                (e2 & 0x000f_ffff_ffe0_0000) | (vaddr & 0x1f_ffff),
                w,
                u,
                a2,
                x,
            ));
        }
        let a1 = next(e2) + idx(0);
        let e1 = ent(next(e2), idx(0));
        if !present(e1) {
            return Err(());
        }
        w &= rw(e1);
        u &= us(e1);
        x |= nx(e1);
        Ok(((e1 & 0x000f_ffff_ffff_f000) | (vaddr & 0xfff), w, u, a1, x))
    }

    /// Set the Accessed (and, for a write, Dirty) bit in a leaf paging-structure
    /// entry at physical `leaf` — what x86 hardware does on a translation. Linux
    /// depends on the Dirty bit; without it, it falls back to write-protect dirty
    /// tracking (re-marking a page read-only after each write to catch the next),
    /// which makes every write a `#PF` — a fault storm that stalls a real boot. Done
    /// only when a translation fills the TLB (not per access), so it adds no
    /// hot-path cost: a physical read + conditional 8-byte write.
    fn set_accessed_dirty(&mut self, leaf: u64, write: bool) {
        let pte = self.rd_phys(leaf, 8);
        let want = pte | (1 << 5) | if write { 1 << 6 } else { 0 };
        if want != pte {
            let a = leaf as usize;
            if a + 8 <= self.ram.len() {
                self.note_write(a);
                self.ram[a..a + 8].copy_from_slice(&want.to_le_bytes());
            }
        }
    }

    /// Translate a linear address for the executing core, latching a [`PageFault`]
    /// (the first level that was not-present) when the walk fails so [`Cpu::step`]
    /// can roll the instruction back and vector `#PF`. Until the fault is taken,
    /// returns a benign physical address (`0`) so the in-flight access reads/writes
    /// harmlessly; the instruction is discarded and restarted after the handler
    /// maps the page. `write` and `user` set the error-code bits.
    ///
    /// Physical `0` is deliberately below every device MMIO window
    /// (`VIRTIO_BLK_BASE` = `0xD000_0000`, the local APIC at `0xFEE0_0000`), so a
    /// faulting access never resolves to a device — `rd`/`wr` take no MMIO side
    /// effect on a fault, only a harmless phys-0 scratch read/write that the
    /// instruction restart overwrites. This phys-0 scratch is load-bearing for the
    /// early boot's demand-paging: removing it (returning early from `rd`/`wr`)
    /// regresses the boot to a hang, so the scratch access is kept, not elided.
    /// The scratch physical address a faulting access resolves to while its
    /// `#PF` is latched (before `step` rolls the instruction back and vectors the
    /// fault). It sits **one byte past guest RAM** — so `rd` reads `0` (its
    /// `.get().unwrap_or(&0)`) and `wr` skips the store (its `pa + size <= len`
    /// bound) — and below every device MMIO window, so the faulting access takes
    /// no device side effect either. This must NOT be guest-physical `0`: frame 0
    /// is usable RAM in the e820 map, so a faulting *write* scribbling it silently
    /// corrupts whatever the kernel later allocates there (the "malloc(): unsorted
    /// double linked list corrupted" a fork/exec-heavy guest hit after minutes).
    #[inline]
    fn fault_scratch_pa(&self) -> u64 {
        self.ram.len() as u64
    }

    fn translate_acc(&mut self, vaddr: u64, write: bool, user: bool) -> u64 {
        self.translate_kind(vaddr, write, user, false)
    }

    /// Translate the address of an instruction byte: [`Cpu::translate_acc`] for
    /// a fetch, which a no-execute page refuses while `EFER.NXE` is set.
    fn translate_fetch(&mut self, vaddr: u64, user: bool) -> u64 {
        self.translate_kind(vaddr, false, user, true)
    }

    fn translate_kind(&mut self, vaddr: u64, write: bool, user: bool, fetch: bool) -> u64 {
        if self.fault.is_some() {
            return self.fault_scratch_pa(); // a fault is already pending; don't double-latch
        }
        // Fast path: the software TLB caches present translations so a hot loop
        // does not re-walk the 4-level page table on every access (the dominant
        // interpreter cost). It holds only successful (present) walks; a miss or a
        // not-present page falls through to the full walk below.
        if !self.paging() {
            self.ensure_page(vaddr);
            return vaddr;
        }
        let pcid = self.active_pcid();
        let page = vaddr & !0xfff;
        let set = (page >> 12) as usize & (TLB_SETS - 1);
        let wp = self.cr0 & CR0_WP != 0;
        // The access is denied if a user access hits a supervisor page, or a write
        // hits a read-only page (when CPL=3 or CR0.WP=1). This is what makes
        // copy-on-write (and so `fork`) work.
        let nxe = self.efer & EFER_NXE != 0;
        let denied = |writable: bool, user_ok: bool, no_exec: bool| {
            (user && !user_ok) || (write && !writable && (user || wp)) || (fetch && nxe && no_exec)
        };
        let fetch_bit = if fetch && nxe { PF_ERR_FETCH } else { 0 };
        // Resolve the frame + its effective permissions, from the TLB or a walk. A
        // fresh walk also yields the leaf-entry address; a TLB hit yields `None`, so
        // the A/D bits are touched only when a translation *fills* the TLB (the hot
        // path adds no cost).
        let mut from_tlb = false;
        let (frame, writable, user_ok, no_exec, walk_leaf) = {
            let e = self.tlb[set];
            if e.valid
                && e.gen == self.tlb_gen
                && e.pcid as usize == pcid
                && e.pgen == self.pcid_gen[pcid]
                && e.tag == page
            {
                from_tlb = true;
                (e.frame, e.writable, e.user_ok, e.no_exec, None)
            } else {
                self.ensure_walk(vaddr);
                match self.walk(vaddr) {
                    Ok((pa, w, u, lf, x)) => {
                        self.mmu_stats.tlb_fills += 1;
                        self.jtlb_drop(set);
                        self.tlb[set] = TlbEntry {
                            tag: page,
                            frame: pa & !0xfff,
                            writable: w,
                            user_ok: u,
                            valid: true,
                            no_exec: x,
                            pcid: pcid as u16,
                            gen: self.tlb_gen,
                            pgen: self.pcid_gen[pcid],
                        };
                        (pa & !0xfff, w, u, x, Some(lf))
                    }
                    Err(()) => {
                        // Not-present (P=0): the kernel's #PF handler maps the page.
                        self.mmu_stats.not_present_faults += 1;
                        let error = (if write { PF_ERR_WRITE } else { 0 })
                            | (if user { PF_ERR_USER } else { 0 })
                            | fetch_bit;
                        self.fault = Some(PageFault { addr: vaddr, error });
                        return self.fault_scratch_pa();
                    }
                }
            }
        };
        if denied(writable, user_ok, no_exec) {
            // A TLB-cached permission can be stale: the kernel may upgrade a page
            // RO→RW (COW / dirty-bit / access-flag set) and then — seeing the live
            // PTE already permits the access — never re-flush, so a stale software-TLB
            // entry would fault forever. The page tables are the source of truth: on a
            // denial sourced from the TLB, re-walk to confirm before faulting (qemu's
            // hardware TLB is always coherent; ours must be made so on the fault edge).
            if from_tlb {
                self.ensure_walk(vaddr);
                if let Ok((pa, w, u, lf, x)) = self.walk(vaddr) {
                    self.jtlb_drop(set);
                    self.tlb[set] = TlbEntry {
                        tag: page,
                        frame: pa & !0xfff,
                        writable: w,
                        user_ok: u,
                        valid: true,
                        no_exec: x,
                        pcid: pcid as u16,
                        gen: self.tlb_gen,
                        pgen: self.pcid_gen[pcid],
                    };
                    if !denied(w, u, x) {
                        self.mmu_stats.tlb_revalidations += 1;
                        self.set_accessed_dirty(lf, write);
                        #[cfg(test)]
                        self.touch(pa);
                        return (pa & !0xfff) | (vaddr & 0xfff);
                    }
                }
            }
            self.mmu_stats.protection_faults += 1;
            let error = PF_ERR_PRESENT
                | (if write { PF_ERR_WRITE } else { 0 })
                | (if user { PF_ERR_USER } else { 0 })
                | fetch_bit;
            self.fault = Some(PageFault { addr: vaddr, error });
            return self.fault_scratch_pa();
        }
        // The access is permitted. On a TLB fill (a fresh walk), set the Accessed
        // (and Dirty, for a write) bit in the leaf entry — like real hardware — so
        // Linux's dirty/aging machinery works and it does not fall back to the
        // write-protect dirty-tracking fault storm. TLB hits skip this (no cost).
        if let Some(lf) = walk_leaf {
            self.set_accessed_dirty(lf, write);
        }
        #[cfg(test)]
        self.touch(frame);
        frame | (vaddr & 0xfff)
    }

    #[cfg(test)]
    fn touch(&self, pa: u64) {
        if let Some(t) = self.touched.borrow_mut().get_mut((pa >> 12) as usize) {
            *t = 1;
        }
    }

    /// Flush the whole software TLB (bump the global generation) — the architected
    /// flush on a `CR0`/`CR4` write (a change of paging regime).
    fn flush_tlb(&mut self) {
        self.tlb_gen = self.tlb_gen.wrapping_add(1);
    }

    /// Flush the software TLB entries for a single PCID — a `CR3` load without the
    /// no-flush hint, or `INVLPG` for the active address space.
    fn flush_pcid(&mut self, pcid: usize) {
        self.pcid_gen[pcid] = self.pcid_gen[pcid].wrapping_add(1);
    }

    /// The active PCID: `CR3[11:0]` when `CR4.PCIDE` is enabled, else 0.
    fn active_pcid(&self) -> usize {
        if self.cr4 & CR4_PCIDE != 0 {
            (self.cr3 & 0xfff) as usize
        } else {
            0
        }
    }

    /// Read control register `idx` (0/2/3/4; others read 0).
    fn cr(&self, idx: usize) -> u64 {
        match idx {
            0 => self.cr0,
            2 => self.cr2,
            3 => self.cr3,
            4 => self.cr4,
            _ => 0,
        }
    }

    /// Write control register `idx`.
    fn set_cr(&mut self, idx: usize, val: u64) {
        #[cfg(feature = "cc44-trace")]
        if idx == 3 && self.cr3 != val && TP_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
            use std::io::Write as _;
            let _ = writeln!(
                std::io::stderr(),
                "[cc44-trace] CR3-SWITCH {:#x} -> {val:#x} rip={:#x}",
                self.cr3,
                self.rip,
            );
        }
        match idx {
            0 => self.cr0 = val,
            2 => self.cr2 = val,
            // Bit 63 of a CR3 load is the transient no-flush hint, not retained.
            3 => self.cr3 = val & !(1u64 << 63),
            4 => self.cr4 = val,
            _ => {}
        }
        match idx {
            // CR0 (PG/WP) and CR4 (PAE/PGE/PCIDE/LA57) change the paging regime.
            0 | 4 => self.flush_tlb(),
            // CR3: with PCID a no-flush load (bit 63) keeps every PCID's entries;
            // otherwise it flushes only the PCID being loaded. Without PCIDE a CR3
            // load flushes the whole TLB, as on real hardware.
            3 => {
                if self.cr4 & CR4_PCIDE != 0 {
                    if val & (1u64 << 63) == 0 {
                        self.flush_pcid((val & 0xfff) as usize);
                    }
                } else {
                    self.flush_tlb();
                }
            }
            _ => {}
        }
    }

    /// A raw physical read (the page-table walk reads physical memory directly).
    fn rd_phys(&self, addr: u64, size: u8) -> u64 {
        #[cfg(test)]
        self.touch(addr);
        let a = addr as usize;
        let mut v = 0u64;
        for i in 0..size as usize {
            v |= u64::from(*self.ram.get(a + i).unwrap_or(&0)) << (8 * i);
        }
        v
    }

    /// Read `size` bytes from a *linear* (virtual) address, walking the page
    /// tables — the descriptor-table reads (`IDT`, `TSS`) the CPU does on its own
    /// behalf during interrupt delivery. The `IDTR`/`GDTR`/`TR` bases the kernel
    /// loads are kernel virtual addresses (e.g. `0xffffffff8347e000`), so reading
    /// them as raw physical offsets would return zero and vector every fault to
    /// `RIP 0`. A non-faulting walk (the CPU's own table access never page-faults
    /// against the kernel's permanently-mapped descriptor tables).
    fn rd_virt(&mut self, vaddr: u64, size: u8) -> u64 {
        if self.sys.is_some() {
            self.ensure_walk(vaddr);
        }
        let pa = self.sys.as_ref().map_or(vaddr, |_| self.translate(vaddr));
        self.ensure_page(pa);
        self.rd_phys(pa, size)
    }

    /// Load a flat code/image blob at guest physical `addr` and set `rip` to it —
    /// the instruction-conformance entry (the analogue of loading a riscv-test).
    pub fn load_at(&mut self, addr: u64, image: &[u8]) {
        let a = addr as usize;
        let n = image.len().min(self.ram.len().saturating_sub(a));
        self.ram[a..a + n].copy_from_slice(&image[..n]);
        self.note_ram_changed();
        self.rip = addr;
        self.r[RSP] = self.ram.len() as u64; // a stack at the top of RAM
    }

    /// The console bytes the guest has written to the serial port.
    #[must_use]
    pub fn console(&self) -> &[u8] {
        self.sys.as_ref().map_or(&[], |s| &s.uart.output)
    }

    /// Feed terminal input to the guest's serial console (readable at `0x3f8`).
    pub fn feed_console(&mut self, bytes: &[u8]) {
        if let Some(sys) = self.sys.as_mut() {
            sys.uart.input.extend_from_slice(bytes);
            // Raise the receive interrupt if the driver runs input interrupt-driven.
            if sys.uart.ier & 0x01 != 0 {
                sys.raise_irq(4);
            }
        }
    }

    /// Read a general-purpose register (for tests / introspection).
    #[must_use]
    pub fn reg(&self, i: usize) -> u64 {
        self.r[i & 15]
    }

    /// `RFLAGS` (for tests / introspection).
    #[must_use]
    pub fn rflags(&self) -> u64 {
        self.rflags
    }

    /// MMU instrumentation snapshot (protection / not-present faults, TLB
    /// re-validations) — boot/perf diagnostics; see [`MmuStats`].
    #[must_use]
    pub fn mmu_stats(&self) -> MmuStats {
        self.mmu_stats
    }

    /// dev-only UART access counters `[THR-write, IER-write, IIR-read, LSR-read,
    /// IRQ4-raise]` — diagnoses the interrupt-driven console TX path.
    #[must_use]
    pub fn uart_dbg(&self) -> [u64; 5] {
        self.sys.as_ref().map_or([0; 5], |s| s.uart.dbg)
    }

    /// Count of interrupts/exceptions delivered for a given IDT vector — a
    /// differential against qemu's `-d int` histogram, read from the per-vector
    /// `int_counts` table.
    #[must_use]
    pub fn int_count(&self, vector: u8) -> u64 {
        self.int_counts[vector as usize]
    }

    /// `rip` (for tests / introspection).
    #[must_use]
    pub fn rip(&self) -> u64 {
        self.rip
    }

    /// Read `n` bytes of guest virtual memory — a debug peek (e.g. to dump the bytes
    /// of a faulting instruction during emulator bring-up).
    #[must_use]
    pub fn peek(&self, vaddr: u64, n: usize) -> Vec<u8> {
        (0..n as u64)
            .map(|i| {
                self.rd_phys(
                    self.sys
                        .as_ref()
                        .map_or(vaddr + i, |_| self.translate(vaddr + i)),
                    1,
                ) as u8
            })
            .collect()
    }

    /// Retired guest-instruction count — a monotonic tally of executed
    /// instructions (the x86-64 analogue of RISC-V `INSTRET`); informational.
    #[must_use]
    pub fn insns(&self) -> u64 {
        self.insns
    }

    /// The guest's own elapsed time in nanoseconds: its TSC at the rate the kernel
    /// calibrates (`TSC_PER_STEP × TICK_DIV × 1.193182 MHz`). It runs ahead of the
    /// host's clock while an idle `HLT` jumps to the next timer deadline, and behind
    /// it while the host is slower than that rate; a host that paces the machine
    /// against its own clock reads it here. Zero for a machine without the platform.
    #[must_use]
    pub fn guest_nanos(&self) -> u64 {
        const TSC_HZ: u128 = (TSC_PER_STEP * TICK_DIV) as u128 * 1_193_182;
        self.sys.as_ref().map_or(0, |sys| {
            (u128::from(sys.tsc) * 1_000_000_000 / TSC_HZ) as u64
        })
    }

    /// Advance the PIT (channel 0 + the channel-2 calibration gate) and the LAPIC
    /// timer down-counters by one tick, raising the PIC/LAPIC interrupt when a
    /// counter expires (reloading periodic timers). The per-`TICK_DIV` body of
    /// [`sys_tick`](Self::sys_tick) — the platform timer cadence a real Linux boot
    /// calibrates against and uses for jiffies.
    fn tick_down_counters(&mut self) {
        let Some(sys) = self.sys.as_mut() else {
            return;
        };
        if sys.pit.ch2_gate && !sys.pit.ch2_out && sys.pit.ch2_counter > 0 {
            sys.pit.ch2_counter = sys.pit.ch2_counter.saturating_sub(1);
            if sys.pit.ch2_counter == 0 {
                sys.pit.ch2_out = true;
            }
        }
        if sys.pit.enabled && sys.pit.reload != 0 {
            if sys.pit.counter == 0 {
                sys.pit.counter = sys.pit.reload;
            }
            sys.pit.counter = sys.pit.counter.saturating_sub(1);
            if sys.pit.counter == 0 {
                sys.raise_irq(0);
                if sys.pit.ch0_periodic {
                    sys.pit.counter = sys.pit.reload;
                } else {
                    sys.pit.enabled = false;
                }
            }
        }
        // The local-APIC timer counts down whenever it is armed (current_count !=
        // 0), independent of the LVT mask — Linux calibrates it MASKED (arms a
        // count, masks the LVT to suppress interrupts, then measures the decrement),
        // so gating the counter on the mask made calibration read zero counts and
        // print "APIC frequency too slow, disabling apic timer", forcing the PIT.
        // The mask gates only interrupt DELIVERY. Reload on expiry only in periodic
        // mode (bit 17); one-shot stays stopped until the kernel re-arms it (0x380),
        // which is the tickless regime that replaces the periodic PIT tick.
        if sys.lapic.enabled() && sys.lapic.current_count != 0 {
            sys.lapic.current_count -= 1;
            if sys.lapic.current_count == 0 {
                if sys.lapic.lvt_timer & (1 << 16) == 0 {
                    sys.lapic.set_irr((sys.lapic.lvt_timer & 0xff) as u8);
                }
                if sys.lapic.lvt_timer & (1 << 17) != 0 {
                    sys.lapic.current_count = sys.lapic.initial_count;
                }
            }
        }
    }

    // ── Memory ───────────────────────────────────────────────────────────────
    fn rd(&mut self, addr: u64, size: u8) -> u64 {
        let user = self.cpl == 3;
        let pa = self.translate_acc(addr, false, user);
        if (VIRTIO_BLK_BASE..DEVICES_END).contains(&pa) {
            return self.mmio_read(pa, size as usize);
        }
        if (LAPIC_BASE..LAPIC_END).contains(&pa) {
            return u64::from(self.lapic_read((pa - LAPIC_BASE) as u32));
        }
        if (IOAPIC_BASE..IOAPIC_END).contains(&pa) {
            return u64::from(self.ioapic_read((pa - IOAPIC_BASE) as u32));
        }
        // Same-page accesses (the common case) map to contiguous physical bytes
        // `pa..pa+size`; the first-byte translate above filled the TLB + A/D bits, so
        // the rest need no re-translation — byte-identical to the per-byte loop, one
        // translation instead of `size`. Only a page crossing falls back to per-byte.
        let last = addr.wrapping_add(u64::from(size).saturating_sub(1));
        let same_page = (addr >> 12) == (last >> 12);
        // Ordinary RAM, all of the access inside it: one load, not a byte loop.
        // (The device windows were answered above, and lie above any RAM that
        // reaches here only when RAM is smaller than their base.)
        if same_page && pa < VIRTIO_BLK_BASE {
            let at = pa as usize;
            if let Some(bytes) = self.ram.get(at..at + size as usize) {
                return match size {
                    1 => u64::from(bytes[0]),
                    2 => u64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
                    4 => u64::from(u32::from_le_bytes(bytes.try_into().unwrap())),
                    8 => u64::from_le_bytes(bytes.try_into().unwrap()),
                    _ => bytes
                        .iter()
                        .enumerate()
                        .fold(0, |v, (i, b)| v | u64::from(*b) << (8 * i)),
                };
            }
        }
        let mut v = 0u64;
        if same_page {
            for i in 0..u64::from(size) {
                v |= u64::from(*self.ram.get((pa + i) as usize).unwrap_or(&0)) << (8 * i);
            }
        } else {
            for i in 0..u64::from(size) {
                let p = self.translate_acc(addr.wrapping_add(i), false, user) as usize;
                v |= u64::from(*self.ram.get(p).unwrap_or(&0)) << (8 * i);
            }
        }
        #[cfg(feature = "cc44-trace")]
        if addr == 0xffff_ffff_827b_b1e8 && TP_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
            use std::io::Write as _;
            let _ = writeln!(
                std::io::stderr(),
                "[cc44-trace] RD vmemmap_base va={addr:#x} -> pa={pa:#x} val={v:#x} rip={:#x}",
                self.rip,
            );
        }
        v
    }

    fn wr(&mut self, addr: u64, size: u8, val: u64) {
        let user = self.cpl == 3;
        let pa = self.translate_acc(addr, true, user);
        if (VIRTIO_BLK_BASE..DEVICES_END).contains(&pa) {
            self.mmio_write(pa, size as usize, val);
            return;
        }
        if (LAPIC_BASE..LAPIC_END).contains(&pa) {
            self.lapic_write((pa - LAPIC_BASE) as u32, val as u32);
            return;
        }
        if (IOAPIC_BASE..IOAPIC_END).contains(&pa) {
            self.ioapic_write((pa - IOAPIC_BASE) as u32, val as u32);
            return;
        }
        #[cfg(feature = "cc44-trace")]
        if TP_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
            && (0xffff_ffff_82a0_3e38..=0xffff_ffff_82a0_3e48).contains(&addr)
        {
            use std::io::Write as _;
            let _ = writeln!(
                std::io::stderr(),
                "[cc44-trace] POKE-WR va={addr:#x} -> pa={pa:#x} size={size} val={val:#x} cr3={:#x} rip={:#x}",
                self.cr3,
                self.rip,
            );
            let _ = std::io::stderr().flush();
        }
        let last = addr.wrapping_add(u64::from(size).saturating_sub(1));
        // Ordinary RAM, all of the access inside it: one store, not a byte loop.
        if (addr >> 12) == (last >> 12) && pa < VIRTIO_BLK_BASE {
            let at = pa as usize;
            self.note_write(at);
            if let Some(bytes) = self.ram.get_mut(at..at + size as usize) {
                bytes.copy_from_slice(&val.to_le_bytes()[..size as usize]);
                return;
            }
        }
        if (addr >> 12) == (last >> 12) {
            self.note_write(pa as usize);
            for i in 0..u64::from(size) {
                if let Some(b) = self.ram.get_mut((pa + i) as usize) {
                    *b = (val >> (8 * i)) as u8;
                }
            }
        } else {
            for i in 0..u64::from(size) {
                let p = self.translate_acc(addr.wrapping_add(i), true, user) as usize;
                self.note_write(p);
                if let Some(b) = self.ram.get_mut(p) {
                    *b = (val >> (8 * i)) as u8;
                }
            }
        }
    }

    fn fetch_u8(&mut self) -> u8 {
        let vaddr = self.rip;
        // Inline code-page cache: the bytes after the first in an instruction are on
        // the same code page, so reuse its VA→frame translation (validated against the
        // TLB/PCID generations) instead of re-running `translate_acc` per byte. A
        // pending fault disables it (don't read past a fault). Byte-identical to
        // `translate_acc` on a hit (same frame the TLB holds), and any flush bumps a
        // generation so a stale entry can never be used.
        if self.fault.is_none() {
            let page = vaddr & !0xfff;
            let pcid = self.active_pcid();
            if self.ifetch_gen == self.tlb_gen
                && self.ifetch_tag == page
                && self.ifetch_pcid as usize == pcid
                && self.ifetch_pgen == self.pcid_gen[pcid]
            {
                let p = (self.ifetch_frame | (vaddr & 0xfff)) as usize;
                let b = *self.ram.get(p).unwrap_or(&0);
                self.rip = vaddr.wrapping_add(1);
                return b;
            }
        }
        let user = self.cpl == 3;
        let pa = self.translate_fetch(vaddr, user);
        // Refresh the cache only on a successful (present) paged translation — exactly
        // the condition under which `translate_acc` filled the TLB.
        if self.fault.is_none() && self.paging() {
            self.ifetch_tag = vaddr & !0xfff;
            self.ifetch_frame = pa & !0xfff;
            self.ifetch_gen = self.tlb_gen;
            let pcid = self.active_pcid();
            self.ifetch_pcid = pcid as u16;
            self.ifetch_pgen = self.pcid_gen[pcid];
        }
        let b = *self.ram.get(pa as usize).unwrap_or(&0);
        self.rip = vaddr.wrapping_add(1);
        b
    }

    fn fetch(&mut self, n: u8) -> u64 {
        let mut v = 0u64;
        for i in 0..n {
            v |= u64::from(self.fetch_u8()) << (8 * i);
        }
        v
    }

    /// Fetch the operand-size immediate (`imm16`/`imm32`, sign-extended to the
    /// operand `size`): 2 bytes under a `0x66` prefix, otherwise 4 bytes (a
    /// 64-bit operand takes a sign-extended `imm32`). The common immediate form of
    /// `MOV`/`ADD`/`TEST`/… r/m, imm.
    fn fetch_imm_z(&mut self, size: u8) -> u64 {
        if size == 2 {
            self.fetch(2)
        } else {
            let i = self.fetch(4);
            if size == 8 {
                i as i32 as i64 as u64
            } else {
                i
            }
        }
    }

    // ── Flags ────────────────────────────────────────────────────────────────
    fn set(&mut self, bit: u64, on: bool) {
        if on {
            self.rflags |= bit;
        } else {
            self.rflags &= !bit;
        }
    }

    fn mask(size: u8) -> u64 {
        if size >= 8 {
            u64::MAX
        } else {
            (1u64 << (8 * size as u32)) - 1
        }
    }

    fn sign(v: u64, size: u8) -> bool {
        (v >> (8 * size as u32 - 1)) & 1 == 1
    }

    /// Set ZF/SF/PF (and clear CF/OF) from a logical result.
    fn flags_logic(&mut self, res: u64, size: u8) {
        let m = Self::mask(size);
        let r = res & m;
        self.set(flag::ZF, r == 0);
        self.set(flag::SF, Self::sign(r, size));
        self.set(flag::PF, (r as u8).count_ones().is_multiple_of(2));
        self.set(flag::CF, false);
        self.set(flag::OF, false);
    }

    /// Set all arithmetic flags for `a (+/-) b = res` (`sub` selects subtraction).
    fn flags_arith(&mut self, a: u64, b: u64, res: u64, size: u8, sub: bool) {
        let m = Self::mask(size);
        let r = res & m;
        self.set(flag::ZF, r == 0);
        self.set(flag::SF, Self::sign(r, size));
        self.set(flag::PF, (r as u8).count_ones().is_multiple_of(2));
        // AF (auxiliary carry) = carry/borrow into bit 4 = (a ^ b ^ result) bit 4,
        // the same identity for add and subtract.
        self.set(flag::AF, (a ^ b ^ res) & 0x10 != 0);
        if sub {
            self.set(flag::CF, (a & m) < (b & m));
            let of = (Self::sign(a, size) != Self::sign(b, size))
                && (Self::sign(a, size) != Self::sign(r, size));
            self.set(flag::OF, of);
        } else {
            self.set(flag::CF, r < (a & m));
            let of = (Self::sign(a, size) == Self::sign(b, size))
                && (Self::sign(a, size) != Self::sign(r, size));
            self.set(flag::OF, of);
        }
    }

    /// Run up to `max_steps` instructions; returns why it stopped.
    pub fn run(&mut self, max_steps: u64) -> Halt {
        let mut i = 0u64;
        // Steps run while a lockstep run holds the clocks: they take no guest
        // time, so they are counted apart, only to give the caller its turn.
        let mut held = 0u64;
        while i < max_steps && held < max_steps {
            #[cfg(feature = "cc44-trace")]
            if i & 0x3ff_ffff == 0 {
                use std::io::Write as _;
                let tsc = self.sys.as_ref().map(|s| s.tsc).unwrap_or(0);
                let _ = writeln!(
                    std::io::stderr(),
                    "\n[cc44-trace] step={i} rip={:#x} tsc={tsc} if={}",
                    self.rip,
                    self.rflags & RFLAGS_IF != 0
                );
            }
            // Pump the network periodically so host-side data and connection
            // events reach the guest without it having to transmit first (the
            // `virtio-net` receive path; `CC-16` parity, `CC-46`) — the same
            // shared `devbus` pump the other cores drive from their run loops.
            if i & 0x3ff == 0 && self.sys.as_ref().is_some_and(|s| s.virtionet.is_some()) {
                self.virtio_net_pump();
            }
            // Advance the platform timers (PIT + APIC timer + TSC) and latch a
            // tick when one expires, then deliver any pending interrupt through
            // the IDT — the interrupt path a real Linux boot needs (`#12`). The
            // periodic timers advance unconditionally (like the riscv64/aarch64
            // cores); a latched tick is delivered only when `RFLAGS.IF` is set.
            //
            // A probed unit's instructions take no guest time and none of this
            // run's budget (`x64_probe.rs`): the clocks stand still for them.
            // The same holds for every instruction while the clocks are held.
            let in_unit = self.probe.is_some() && self.probe_step();
            let still = in_unit || self.clock_held;
            if !still {
                self.sys_tick();
            }
            if self.sys.as_ref().is_some_and(|s| s.halted) {
                return Halt::Halted;
            }
            // THRE is a LEVEL condition: while the TX-empty interrupt is enabled
            // (ETBEI) and the holding register is empty (always — we emit instantly),
            // a real 16550 keeps asserting IRQ4 so the driver is re-interrupted to
            // send the NEXT FIFO batch. Without re-asserting, a write longer than the
            // FIFO's `tx_loadsz` (16) deadlocks: the driver writes one FIFO-full,
            // exits with data still queued, and waits for a drained-FIFO interrupt
            // that a one-shot THRE never delivers (observed: console froze after
            // exactly 16 chars). The driver clears ETBEI once its ring empties, so
            // this cannot re-fire forever. `thre_pending` gates it to one in-flight
            // interrupt at a time (re-armed after the driver reads the IIR).
            if let Some(sys) = self.sys.as_mut() {
                if sys.uart.ier & 0x02 != 0 && !sys.uart.thre_pending {
                    sys.uart.thre_pending = true;
                    sys.uart.dbg[4] += 1;
                    sys.raise_irq(4);
                }
                // Received-data-available is a LEVEL condition too: a 16550 holds
                // IRQ4 for as long as a byte waits and ERBFI is set. Raising it only
                // at the moment the byte arrives loses it whenever the kernel has the
                // line masked just then (it masks an edge line while its handler
                // runs), and the byte then sits unread until more input arrives: a
                // typed line that is never answered. Reading the byte ends it.
                if sys.uart.ier & 0x01 != 0 && sys.uart.in_cursor < sys.uart.input.len() {
                    sys.raise_irq(4);
                }
            }
            // Whether this step looked for an interrupt: after `STI` it does not.
            let looked = !self.sti_shadow;
            if self.sti_shadow {
                self.sti_shadow = false;
            } else {
                self.take_pending_interrupt();
            }
            #[cfg(feature = "cc44-trace")]
            let prev_rip = self.rip;
            #[cfg(feature = "cc44-trace")]
            if (0xffff_ffff_8103_6970..0xffff_ffff_8103_6e00).contains(&self.rip) {
                TP_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "cc44-trace")]
            if matches!(
                self.rip,
                0xffff_ffff_8103_69fe
                    | 0xffff_ffff_8103_6a04
                    | 0xffff_ffff_8103_6a53
                    | 0xffff_ffff_8103_6a65
                    | 0xffff_ffff_8103_6a7d
                    | 0xffff_ffff_8103_6a82
                    | 0xffff_ffff_8103_6a92
            ) {
                use std::io::Write as _;
                let _ = writeln!(
                    std::io::stderr(),
                    "[cc44-trace] BR rip={:#x} rax={:#x} rcx={:#x} rsp={:#x}",
                    self.rip,
                    self.r[RAX],
                    self.r[RCX],
                    self.r[RSP],
                );
            }
            let quiet = match self.step_fast() {
                Ok(quiet) => {
                    self.insns = self.insns.wrapping_add(1);
                    quiet
                }
                Err(h) => return h,
            };
            if let Some(page) = self.pager.as_ref().and_then(|p| p.failed) {
                return Halt::PageMissing(page);
            }
            // After a quiet instruction that followed an interrupt check, nothing
            // the checks above look at has changed: the stretch of quiet
            // instructions that follows runs without them.
            let stretch = if quiet && looked && self.probe.is_none() && !self.clock_held {
                match self.run_quiet(i + 1, max_steps) {
                    Ok(n) => n,
                    Err(h) => return h,
                }
            } else {
                0
            };
            if let Some(page) = self.pager.as_ref().and_then(|p| p.failed) {
                return Halt::PageMissing(page);
            }
            #[cfg(feature = "cc44-trace")]
            if self.rip < 0x1000 && prev_rip >= 0x1000 {
                use std::io::Write as _;
                let _ = writeln!(
                    std::io::stderr(),
                    "\n[cc44-trace] CONTROL→{:#x} from rip={prev_rip:#x} at step={i} \
                     cr2={:#x} regs: rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} \
                     rdi={:#x} rbp={:#x} rsp={:#x} cpl={} if={}",
                    self.rip,
                    self.cr2,
                    self.r[0],
                    self.r[3],
                    self.r[1],
                    self.r[2],
                    self.r[6],
                    self.r[7],
                    self.r[RBP],
                    self.r[RSP],
                    self.cpl,
                    self.rflags & RFLAGS_IF != 0,
                );
                let idtr = self.sys.as_ref().map(|s| s.idtr).unwrap_or((0, 0));
                let _ = writeln!(
                    std::io::stderr(),
                    "[cc44-trace] idtr.base={:#x} idtr.limit={:#x} cr3={:#x}",
                    idtr.0,
                    idtr.1,
                    self.cr3,
                );
                panic!("[cc44-trace] control transferred to low memory (rip<0x1000)");
            }
            i += u64::from(!still) + stretch;
            held += u64::from(self.clock_held);
            // Only under `run_until_idle`: the guest has nothing to do until
            // time passes or input arrives, so this run ends here.
            if self.idle_hit {
                break;
            }
        }
        Halt::OutOfBudget
    }

    /// [`Cpu::run`], but it also stops after an idle `HLT`: one with
    /// interrupts enabled and no console input waiting, where the guest has
    /// nothing to do until a timer or input wakes it. Returns why it stopped
    /// and whether that was an idle `HLT`.
    ///
    /// Stopping changes nothing in the machine: the `HLT` has run as it would
    /// have, and the next run continues from it. A host uses this to run a
    /// busy guest back to back and to rest while it waits. Run in chunks, a
    /// machine with a network device pumps it at different instructions than
    /// one run in a single call, as with any chunking of [`Cpu::run`].
    pub fn run_until_idle(&mut self, max_steps: u64) -> (Halt, bool) {
        self.stop_on_idle = true;
        self.idle_hit = false;
        let halt = self.run(max_steps);
        self.stop_on_idle = false;
        let idle = core::mem::take(&mut self.idle_hit);
        (halt, idle && halt == Halt::OutOfBudget)
    }

    /// Console input the guest has not read yet.
    fn input_waiting(&self) -> bool {
        self.sys
            .as_ref()
            .is_some_and(|s| s.uart.in_cursor < s.uart.input.len())
    }

    /// Run quiet instructions from step `i` until one is not quiet or one of
    /// the per-step checks of [`Cpu::run`] would have something to do; returns
    /// how many it ran.
    ///
    /// [`Cpu::run`] does five things before every instruction: pumps the
    /// network every 1024th step, advances the clocks, raises the serial port's
    /// interrupts, and looks for an interrupt to deliver. A quiet instruction is
    /// one the fast path ran that touched no device and raised nothing, so after
    /// it the interrupt controllers, the serial port and `IF` are as they were.
    /// Then only the clocks still have work, and only every sixteenth step. This
    /// advances the clocks, and stops before any step where one of the other four
    /// would act, leaving that step to `run`.
    fn run_quiet(&mut self, mut i: u64, max_steps: u64) -> Result<u64, Halt> {
        let from = i;
        // Compiled code is looked for only where a piece of it can begin: where
        // the stretch starts, where a block left off, after the instruction a
        // block stopped before, and after a jump (`rip` moved back, or further
        // than one instruction's length). Elsewhere the lookup costs more than
        // it finds. Where it looks changes nothing the machine does.
        let mut look = true;
        let mut after_block = false;
        // Lookups in a row that found code not hot yet, or no room.
        let mut misses = 0u32;
        while i < max_steps {
            // A compiled block for the code here, when it fits in what may run
            // before the next step with something to check.
            if self.blocks.is_some() && look {
                let n = self.run_block(self.quiet_room(i, max_steps));
                if n > 0 {
                    self.skip_quiet(n);
                    i += n;
                    after_block = true;
                    misses = 0;
                    continue;
                }
                // Nothing ran here: look again after this one. Where the code
                // is only not hot yet, or the room short, not for long: a run
                // of cold straight-line code would otherwise pay a lookup for
                // every instruction (it is looked up again where entered).
                if !self.look_after_miss() {
                    misses += 1;
                }
                after_block = misses < 3;
                if self.jit_census.is_some() {
                    self.census();
                }
            }
            let before = self.rip;
            let Some(sys) = self.sys.as_mut() else { break };
            if sys.tdiv.wrapping_add(1) % TICK_DIV == 0
                || (i & 0x3ff == 0 && sys.virtionet.is_some())
                || (sys.uart.ier & 0x02 != 0 && !sys.uart.thre_pending)
                || (sys.uart.ier & 0x01 != 0 && sys.uart.in_cursor < sys.uart.input.len())
            {
                break;
            }
            sys.tsc = sys.tsc.wrapping_add(TSC_PER_STEP);
            sys.tdiv = sys.tdiv.wrapping_add(1);
            let quiet = self.step_fast()?;
            self.insns = self.insns.wrapping_add(1);
            i += 1;
            let jumped = self.rip.wrapping_sub(before) > 15;
            look = after_block || jumped;
            if jumped {
                misses = 0;
            }
            after_block = false;
            if !quiet {
                break;
            }
        }
        Ok(i - from)
    }

    // ── ModRM / effective-address decode ──────────────────────────────────────
    /// Decode the ModRM (and SIB/displacement), returning `(reg, rm)` where `reg`
    /// is the register field (REX.R-extended) and `rm` is the operand location.
    fn modrm(&mut self, rex: u8) -> (usize, Rm) {
        let modrm = self.fetch_u8();
        let md = modrm >> 6;
        let reg = ((modrm >> 3) & 7) as usize | (((rex >> 2) & 1) as usize) << 3; // REX.R
        let rm_field = (modrm & 7) as usize;
        if md == 3 {
            let r = rm_field | (((rex & 1) as usize) << 3); // REX.B
            return (reg, Rm::Reg(r));
        }
        // Memory operand.
        let mut base_disp: i64;
        let mut addr: u64;
        if rm_field == 4 {
            // SIB.
            let sib = self.fetch_u8();
            let scale = sib >> 6;
            let index = ((sib >> 3) & 7) as usize | (((rex >> 1) & 1) as usize) << 3; // REX.X
            let base = (sib & 7) as usize | (((rex & 1) as usize) << 3); // REX.B
            let idx_val = if index == 4 {
                0
            } else {
                self.r[index] << scale
            };
            if (sib & 7) == 5 && md == 0 {
                addr = idx_val; // disp32, no base
                base_disp = i64::from(self.fetch(4) as i32);
            } else {
                addr = self.r[base].wrapping_add(idx_val);
                base_disp = 0;
            }
        } else if rm_field == 5 && md == 0 {
            // RIP-relative: disp32 relative to the address of the *next*
            // instruction. The end-of-instruction rip is only known once any
            // trailing immediate is consumed, so this is resolved lazily (the
            // operand is accessed after the full instruction has decoded).
            let disp = i64::from(self.fetch(4) as i32);
            let seg = self.seg_base();
            return (reg, Rm::RipRel(disp, seg));
        } else {
            addr = self.r[rm_field | (((rex & 1) as usize) << 3)];
            base_disp = 0;
        }
        match md {
            1 => base_disp = base_disp.wrapping_add(i64::from(self.fetch(1) as i8)),
            2 => base_disp = base_disp.wrapping_add(i64::from(self.fetch(4) as i32)),
            _ => {}
        }
        addr = addr
            .wrapping_add(base_disp as u64)
            .wrapping_add(self.seg_base());
        (reg, Rm::Mem(addr))
    }

    /// The base of the segment overriding this instruction's memory operand (the
    /// `FS`/`GS` base from the corresponding MSR), or 0 with no override / in the
    /// flat segments. The kernel's per-CPU `%gs:` and userspace `%fs:` accesses
    /// need this; every other segment is flat (base 0) in long mode.
    fn seg_base(&self) -> u64 {
        match self.cur_seg {
            Some(SegId::Fs) => self.seg[SegId::Fs as usize].base,
            Some(SegId::Gs) => self.seg[SegId::Gs as usize].base,
            _ => 0,
        }
    }

    /// Resolve a decoded r/m operand to its effective address (for memory forms);
    /// `None` for a register operand. Used by `LEA` and the string/atomic ops.
    fn rm_addr(&self, rm: Rm) -> Option<u64> {
        match rm {
            Rm::Reg(_) => None,
            Rm::Mem(a) => Some(a),
            Rm::RipRel(disp, seg) => Some(self.rip.wrapping_add(disp as u64).wrapping_add(seg)),
        }
    }

    /// Read an 8-bit register operand named by the ModRM `reg` field, honouring
    /// the AH/CH/DH/BH high-byte encoding when no `REX` prefix is present.
    fn reg8(&self, reg: usize) -> u64 {
        if !self.rex_present && (4..8).contains(&reg) {
            (self.r[reg - 4] >> 8) & 0xff
        } else {
            self.r[reg] & 0xff
        }
    }

    fn load_rm(&mut self, rm: Rm, size: u8) -> u64 {
        match rm {
            Rm::Reg(i) => {
                if size == 1 && !self.rex_present && (4..8).contains(&i) {
                    // AH/CH/DH/BH — bits[15:8] of RAX/RCX/RDX/RBX.
                    (self.r[i - 4] >> 8) & 0xff
                } else {
                    self.r[i] & Self::mask(size)
                }
            }
            Rm::Mem(a) => self.rd(a, size),
            Rm::RipRel(disp, seg) => {
                let a = self.rip.wrapping_add(disp as u64).wrapping_add(seg);
                self.rd(a, size)
            }
        }
    }

    fn store_rm(&mut self, rm: Rm, size: u8, val: u64) {
        match rm {
            Rm::Reg(i) => {
                if size == 1 && !self.rex_present && (4..8).contains(&i) {
                    // AH/CH/DH/BH — bits[15:8] of RAX/RCX/RDX/RBX.
                    let r = i - 4;
                    self.r[r] = (self.r[r] & !0xff00) | ((val & 0xff) << 8);
                } else if size >= 4 {
                    // 32-bit writes zero the upper 32 bits; 64-bit is full.
                    self.r[i] = val & Self::mask(size);
                } else {
                    let m = Self::mask(size);
                    self.r[i] = (self.r[i] & !m) | (val & m);
                }
            }
            Rm::Mem(a) => self.wr(a, size, val),
            Rm::RipRel(disp, seg) => {
                let a = self.rip.wrapping_add(disp as u64).wrapping_add(seg);
                self.wr(a, size, val);
            }
        }
    }

    fn push(&mut self, val: u64) {
        self.r[RSP] = self.r[RSP].wrapping_sub(8);
        let sp = self.r[RSP];
        self.wr(sp, 8, val);
    }

    fn pop(&mut self) -> u64 {
        let sp = self.r[RSP];
        let v = self.rd(sp, 8);
        self.r[RSP] = sp.wrapping_add(8);
        v
    }

    /// Pop `size` bytes off the stack (the far-return slot width).
    fn pop_sized(&mut self, size: u8) -> u64 {
        let sp = self.r[RSP];
        let v = self.rd(sp, size);
        self.r[RSP] = sp.wrapping_add(u64::from(size));
        v
    }

    /// One of the eight ALU group-1 operations on `(a, b)` → result, setting flags.
    fn alu(&mut self, op: u8, a: u64, b: u64, size: u8) -> u64 {
        let m = Self::mask(size);
        match op {
            0 => {
                let r = a.wrapping_add(b);
                self.flags_arith(a, b, r, size, false);
                r & m
            } // ADD
            1 => {
                let r = a | b;
                self.flags_logic(r, size);
                r & m
            } // OR
            4 => {
                let r = a & b;
                self.flags_logic(r, size);
                r & m
            } // AND
            5 => {
                let r = a.wrapping_sub(b);
                self.flags_arith(a, b, r, size, true);
                r & m
            } // SUB
            6 => {
                let r = a ^ b;
                self.flags_logic(r, size);
                r & m
            } // XOR
            7 => {
                let r = a.wrapping_sub(b);
                self.flags_arith(a, b, r, size, true);
                a & m
            } // CMP (discards result)
            2 => {
                // ADC: a + b + CF, with carry/overflow accounting for the carry-in.
                let cin = u64::from(self.rflags & flag::CF != 0);
                let r = a.wrapping_add(b).wrapping_add(cin);
                let rm = r & m;
                self.set(flag::ZF, rm == 0);
                self.set(flag::SF, Self::sign(rm, size));
                self.set(flag::PF, (rm as u8).count_ones().is_multiple_of(2));
                self.set(flag::AF, (a ^ b ^ r) & 0x10 != 0);
                self.set(flag::CF, rm < (a & m) || (cin == 1 && rm == (a & m)));
                let of = (Self::sign(a, size) == Self::sign(b, size))
                    && (Self::sign(a, size) != Self::sign(rm, size));
                self.set(flag::OF, of);
                rm
            }
            3 => {
                // SBB: a - b - CF.
                let cin = u64::from(self.rflags & flag::CF != 0);
                let r = a.wrapping_sub(b).wrapping_sub(cin);
                let rm = r & m;
                self.set(flag::ZF, rm == 0);
                self.set(flag::SF, Self::sign(rm, size));
                self.set(flag::PF, (rm as u8).count_ones().is_multiple_of(2));
                self.set(flag::AF, (a ^ b ^ r) & 0x10 != 0);
                self.set(
                    flag::CF,
                    (a & m) < (b & m).wrapping_add(cin) || (b & m) == m && cin == 1,
                );
                let of = (Self::sign(a, size) != Self::sign(b, size))
                    && (Self::sign(a, size) != Self::sign(rm, size));
                self.set(flag::OF, of);
                rm
            }
            _ => unreachable!("alu op {op} out of range"),
        }
    }

    /// Evaluate a condition code (the low nibble of a `Jcc`/`SETcc` opcode).
    fn cond(&self, cc: u8) -> bool {
        let f = self.rflags;
        let zf = f & flag::ZF != 0;
        let cf = f & flag::CF != 0;
        let sf = f & flag::SF != 0;
        let of = f & flag::OF != 0;
        let pf = f & flag::PF != 0;
        let base = match cc >> 1 {
            0 => of,               // O
            1 => cf,               // B/C
            2 => zf,               // E/Z
            3 => cf || zf,         // BE
            4 => sf,               // S
            5 => pf,               // P
            6 => sf != of,         // L
            _ => (sf != of) || zf, // LE
        };
        if cc & 1 == 1 {
            !base
        } else {
            base
        }
    }

    /// Port output. The boot path drives the `16550` serial console (`0x3f8`),
    /// the 8259 PIC pair (`0x20`/`0x21`, `0xa0`/`0xa1`), and the 8254 PIT
    /// (`0x40`/`0x43`); other ports are ignored (the kernel probes many).
    fn port_out(&mut self, port: u16, val: u8) {
        let Some(sys) = self.sys.as_mut() else {
            return;
        };
        let dlab = sys.uart.lcr & 0x80 != 0;
        match port {
            0x3f8 if dlab => sys.uart.divisor = (sys.uart.divisor & 0xff00) | u16::from(val),
            0x3f8 if sys.uart.mcr & 0x10 != 0 => {
                // Loopback (the 8250 autodetection): the transmitted byte loops
                // back to the receive register rather than reaching the console.
                sys.uart.input.push(val);
            }
            0x3f8 => {
                sys.uart.dbg[0] += 1;
                sys.uart.output.push(val);
                #[cfg(feature = "cc44-trace")]
                {
                    use std::io::Write as _;
                    let mut o = std::io::stderr();
                    let _ = o.write_all(&[val]);
                    let _ = o.flush();
                }
                // The TX holding register is empty again immediately (we emit at
                // once); if the driver runs the console interrupt-driven (THRE
                // enabled, IER bit 1), signal it can send the next byte. COM1 =
                // IRQ4. Without this an interrupt-driven userspace tty write blocks
                // forever waiting to transmit (the idle<->init boot livelock).
                //
                // COALESCE the THRE interrupt: raise IRQ4 only on the false→true
                // transition of `thre_pending`, never on every byte. A real 16550
                // raises THRE once when the FIFO drains, and the driver's
                // `serial8250_tx_chars` loop — gated on our always-set LSR THRE —
                // then writes a whole batch (`tx_loadsz` bytes) under that single
                // interrupt. Pulsing IRQ4 per byte instead makes each character
                // cost a full interrupt entry/IRET round-trip (~1000× slowdown:
                // the boot crawls in `serial8250_tx_chars`). Once the kernel reads
                // the IIR (clearing `thre_pending`), the next byte re-arms it.
                if sys.uart.ier & 0x02 != 0 && !sys.uart.thre_pending {
                    sys.uart.thre_pending = true;
                    sys.uart.dbg[4] += 1;
                    sys.raise_irq(4);
                }
            }
            0x3f9 if dlab => {
                sys.uart.divisor = (sys.uart.divisor & 0x00ff) | (u16::from(val) << 8);
            }
            0x3f9 => {
                sys.uart.dbg[1] += 1;
                sys.uart.ier = val;
                // Enabling ETBEI (bit 1) with an empty THR (always — we emit at
                // once) asserts the one-shot THRE interrupt; enabling ERBFI (bit 0)
                // with a byte waiting asserts RX. COM1 = IRQ4.
                let dr = sys.uart.in_cursor < sys.uart.input.len();
                if val & 0x02 != 0 {
                    sys.uart.thre_pending = true;
                }
                if val & 0x02 != 0 || (val & 0x01 != 0 && dr) {
                    sys.raise_irq(4);
                }
            }
            0x3fa => sys.uart.fcr = val, // FCR (write side of IIR/FCR)
            0x3fb => sys.uart.lcr = val,
            0x3fc => sys.uart.mcr = val,
            0x3ff => sys.uart.scratch = val,
            // 8259 master/slave command + data ports (ICW/OCW programming).
            0x20 | 0xa0 => Self::pic_command(&mut sys.pic, port == 0xa0, val),
            0x21 | 0xa1 => Self::pic_data(&mut sys.pic, port == 0xa1, val),
            // 8254 PIT: 0x43 = mode/command, 0x40 = channel-0, 0x42 = channel-2.
            0x43 => {
                // bits 7:6 select the channel: 00 = ch0 (periodic tick), 10 = ch2
                // (the TSC-calibration one-shot). A new mode/command resets that
                // channel's byte toggle (and re-arms channel 2).
                match val >> 6 {
                    0 => {
                        sys.pit.write_hi = false;
                        // bits 3:1 = mode. Mode 2/3 = periodic (rate generator /
                        // square wave); anything else (mode 0) = one-shot.
                        let mode = (val >> 1) & 0x7;
                        sys.pit.ch0_periodic = mode == 2 || mode == 3 || mode == 6 || mode == 7;
                    }
                    2 => {
                        sys.pit.ch2_write_hi = false;
                        sys.pit.ch2_out = false;
                    }
                    _ => {}
                }
            }
            0x40 => {
                if sys.pit.write_hi {
                    // A count of 0 is the 8254's largest, 65536.
                    let r = (sys.pit.reload & 0x00ff) | (u32::from(val) << 8);
                    sys.pit.reload = if r == 0 { 0x10000 } else { r };
                    sys.pit.enabled = true;
                    // The high byte completes the count — (re)arm the down-counter.
                    // For one-shot this is the new deadline the tick handler set.
                    sys.pit.counter = sys.pit.reload;
                } else {
                    sys.pit.reload = (sys.pit.reload & 0xff00) | u32::from(val);
                }
                sys.pit.write_hi = !sys.pit.write_hi;
            }
            0x42 => {
                if sys.pit.ch2_write_hi {
                    sys.pit.ch2_reload = (sys.pit.ch2_reload & 0x00ff) | (u16::from(val) << 8);
                } else {
                    sys.pit.ch2_reload = (sys.pit.ch2_reload & 0xff00) | u16::from(val);
                }
                sys.pit.ch2_write_hi = !sys.pit.ch2_write_hi;
                // The high byte completes the reload → (re)load the one-shot.
                if !sys.pit.ch2_write_hi {
                    sys.pit.ch2_counter = u32::from(sys.pit.ch2_reload);
                    sys.pit.ch2_out = false;
                }
            }
            // NMI status/control (port 0x61): bit 0 gates channel 2, bit 1 the
            // speaker. A gate rising edge re-arms the one-shot from its reload.
            0x61 => {
                let gate = val & 1 != 0;
                if gate && !sys.pit.ch2_gate {
                    sys.pit.ch2_counter = u32::from(sys.pit.ch2_reload);
                    sys.pit.ch2_out = false;
                }
                sys.pit.ch2_gate = gate;
            }
            _ => {}
        }
    }

    /// Program an 8259 command port (`0x20`/`0xa0`): ICW1 begins init; an `EOI`
    /// (`0x20`) ends the in-service interrupt.
    fn pic_command(pic: &mut Pic, slave: bool, val: u8) {
        if val & 0x10 != 0 {
            // ICW1 — start the init sequence (ICW2 next).
            if slave {
                pic.init_slave = 1;
            } else {
                pic.init_master = 1;
            }
        }
        // 0x20 = non-specific EOI (handled by the ack in take_pending_interrupt).
    }

    /// Program an 8259 data port (`0x21`/`0xa1`): ICW2 (vector base), ICW3/ICW4
    /// during init, otherwise the IRQ mask (OCW1).
    fn pic_data(pic: &mut Pic, slave: bool, val: u8) {
        let init = if slave {
            &mut pic.init_slave
        } else {
            &mut pic.init_master
        };
        if *init == 1 {
            // ICW2: the vector base (the IRQ → vector remap).
            if slave {
                pic.base_slave = val & 0xf8;
            } else {
                pic.base_master = val & 0xf8;
            }
            *init = 2; // ICW3 next
        } else if *init >= 2 && *init <= 3 {
            *init += 1;
            if *init > 3 {
                *init = 0; // ICW4 consumed → init done
            }
        } else {
            // OCW1: the IRQ mask.
            if slave {
                pic.mask = (pic.mask & 0x00ff) | (u16::from(val) << 8);
            } else {
                pic.mask = (pic.mask & 0xff00) | u16::from(val);
            }
        }
    }

    fn port_in(&mut self, port: u16) -> u8 {
        // The PM1 blocks a FADT names (`describe_devices_in_acpi`): every status and
        // enable bit clear, and the control block's `SCI_EN` set, so ACPI finds the
        // machine already in ACPI mode. No other guest reads these ports.
        if (PM1A_EVT_PORT..PM1A_CNT_PORT + 2).contains(&port) {
            return u8::from(port == PM1A_CNT_PORT);
        }
        if let Some(sys) = self.sys.as_mut() {
            let dlab = sys.uart.lcr & 0x80 != 0;
            match port {
                0x3f8 if dlab => return (sys.uart.divisor & 0xff) as u8, // DLL
                0x3f8 if sys.uart.in_cursor < sys.uart.input.len() => {
                    let b = sys.uart.input[sys.uart.in_cursor];
                    sys.uart.in_cursor += 1;
                    return b;
                }
                0x3f8 => return 0, // RBR, no data
                0x3f9 if dlab => return (sys.uart.divisor >> 8) as u8, // DLM
                0x3f9 => return sys.uart.ier,
                0x3fa => {
                    sys.uart.dbg[2] += 1;
                    // IIR: report the pending UART interrupt by priority — RX-data
                    // (id 0x04) when receive ints are enabled and a byte waits,
                    // else transmit-holding-empty (id 0x02) while THRE ints are
                    // enabled (the TX register is always empty — we emit at once),
                    // else none (bit0 = 1). FIFO bits reflect FCR.
                    let dr = sys.uart.in_cursor < sys.uart.input.len();
                    let id = if sys.uart.ier & 0x01 != 0 && dr {
                        0x04
                    } else if sys.uart.ier & 0x02 != 0 && sys.uart.thre_pending {
                        // Reading the IIR clears the THRE interrupt (16550): it is a
                        // one-shot per THR-empty transition, NOT a level held while
                        // ETBEI is set — otherwise the serial ISR re-fires forever.
                        sys.uart.thre_pending = false;
                        0x02
                    } else {
                        0x01
                    };
                    return id | (sys.uart.fcr & 0xc0);
                }
                0x3fb => return sys.uart.lcr,
                0x3fc => return sys.uart.mcr,
                0x3fd => {
                    sys.uart.dbg[3] += 1;
                    // Line Status Register: THR-empty (0x20) + transmitter-empty
                    // (0x40) always set; data-ready (0x01) when input is pending.
                    let dr = u8::from(sys.uart.in_cursor < sys.uart.input.len());
                    return 0x60 | dr;
                }
                0x3fe => {
                    // Modem Status Register. In loopback (MCR bit4) the modem
                    // inputs reflect the MCR outputs — the 8250 autodetection test.
                    if sys.uart.mcr & 0x10 != 0 {
                        let m = sys.uart.mcr;
                        // CTS<-RTS(bit1->4), DSR<-DTR(bit0->5), RI<-OUT1(bit2->6),
                        // DCD<-OUT2(bit3->7).
                        return ((m & 0x02) << 3)
                            | ((m & 0x01) << 5)
                            | ((m & 0x04) << 4)
                            | ((m & 0x08) << 4);
                    }
                    return 0xb0; // CTS|DSR|DCD asserted (a present, ready line)
                }
                0x3ff => return sys.uart.scratch,
                0x21 => return (sys.pic.mask & 0xff) as u8,
                0xa1 => return (sys.pic.mask >> 8) as u8,
                // NMI status/control: bit 5 mirrors OUT2 (channel-2 expiry) — the
                // bit the TSC-calibration loop spins on; the low bits echo the
                // gate/speaker state we were last told to set.
                0x61 => {
                    let mut v = 0u8;
                    if sys.pit.ch2_gate {
                        v |= 0x01;
                    }
                    if sys.pit.ch2_out {
                        v |= 0x20;
                    }
                    return v;
                }
                // Channel-2 counter readback (latched low-then-high) — some
                // calibration paths read the residual count.
                0x42 => {
                    let lo = sys.pit.ch2_write_hi;
                    sys.pit.ch2_write_hi = !sys.pit.ch2_write_hi;
                    return if lo {
                        (sys.pit.ch2_counter & 0xff) as u8
                    } else {
                        (sys.pit.ch2_counter >> 8) as u8
                    };
                }
                _ => {}
            }
        }
        0
    }

    /// The 32-bit PCI configuration register addressed by `pci_addr` (mechanism
    /// #1). Only bus 0 / device 0 / function 0 exists — a minimal Intel i440FX-style
    /// host bridge, so the kernel's type-1 sanity check finds a host bridge and uses
    /// mechanism #1; every other function reads all-ones (absent). The machine's
    /// real devices are virtio-mmio, not PCI.
    fn pci_config_dword(&self, pci_addr: u32) -> u32 {
        let bus = (pci_addr >> 16) & 0xff;
        let dev = (pci_addr >> 11) & 0x1f;
        let func = (pci_addr >> 8) & 0x7;
        if bus == 0 && dev == 1 && func == 0 {
            if let Some(d) = self.sys().display.as_ref() {
                return d.config(pci_addr & 0xfc);
            }
        }
        if bus != 0 || dev != 0 || func != 0 {
            return 0xffff_ffff; // no device
        }
        match pci_addr & 0xfc {
            0x00 => 0x7190_8086, // vendor 0x8086 (Intel), device 0x7190 (i440FX)
            0x08 => 0x0600_0000, // class 0x06 host bridge, subclass 0x00, rev 0
            _ => 0,
        }
    }

    /// A word/dword (`size` 2/4) port read. The PCI config-data port
    /// (`0xcfc`..`0xcff`) returns all-ones — no PCI host bridge is present, so the
    /// kernel's PCI scan finds no devices (it uses `virtio-mmio`, not PCI).
    /// Other ports compose from byte reads.
    fn port_in_wide(&mut self, port: u16, size: u8) -> u64 {
        if port == 0xcf8 {
            return u64::from(self.sys().pci_addr); // CONFIG_ADDRESS read-back
        }
        if (0xcfc..=0xcff).contains(&port) {
            // Config-data read (mechanism #1): the latched address selects the
            // device/register; the port offset within 0xcfc..0xcff selects the byte
            // within the register dword.
            let dword = self.pci_config_dword(self.sys().pci_addr);
            let shift = 8 * u32::from(port - 0xcfc);
            return u64::from(dword >> shift) & Self::mask(size);
        }
        let mut v = 0u64;
        for i in 0..u64::from(size) {
            v |= u64::from(self.port_in(port.wrapping_add(i as u16))) << (8 * i);
        }
        v
    }

    /// A word/dword port write. The PCI config-address port (`0xcf8`) and config
    /// data are accepted and discarded (no PCI bridge); other ports compose into
    /// byte writes.
    fn port_out_wide(&mut self, port: u16, size: u8, val: u64) {
        if port == 0xcf8 {
            // CONFIG_ADDRESS — latch it so the kernel's mechanism-#1 detection
            // (write 0x80000000, read it back) succeeds; the config-data scan then
            // returns all-ones (no devices) and completes, instead of falling back
            // to the unhandled mechanism #2 (which wedged the boot).
            self.sys_mut().pci_addr = val as u32;
            return;
        }
        if (0xcfc..=0xcff).contains(&port) {
            // PCI config data: only the display's registers take writes (a
            // whole dword, as Linux writes them).
            let a = self.sys().pci_addr;
            if port == 0xcfc && size == 4 && (a >> 8) & 0xffff == 1 << 3 {
                if let Some(d) = self.sys_mut().display.as_mut() {
                    d.set_config(a & 0xfc, val as u32);
                }
            }
            return;
        }
        for i in 0..u64::from(size) {
            self.port_out(port.wrapping_add(i as u16), (val >> (8 * i)) as u8);
        }
    }

    // ── local APIC MMIO (the long-mode boot path; #12) ─────────────────────────

    /// Read a local-APIC register at byte offset `off` (the MMIO window at
    /// [`LAPIC_BASE`]). Only the registers a UP boot reads are modelled.
    fn lapic_read(&mut self, off: u32) -> u32 {
        self.noisy = true;
        let l = &self.sys().lapic;
        match off {
            0x020 => 0,               // APIC ID (CPU 0)
            0x030 => 0x0005_0014,     // version
            0x080 => l.tpr,           // TPR
            0x0f0 => l.svr,           // spurious vector
            0x320 => l.lvt_timer,     // LVT timer
            0x380 => l.initial_count, // timer initial count
            0x390 => l.current_count, // timer current count
            0x3e0 => l.divide,        // divide config
            0x100..=0x170 if off & 0xf == 0 => {
                let r = ((off - 0x100) / 0x10) as usize; // 8 x 32-bit ISR regs
                (l.isr[r / 2] >> (32 * (r & 1))) as u32
            }
            0x200..=0x270 if off & 0xf == 0 => {
                let r = ((off - 0x200) / 0x10) as usize; // 8 x 32-bit IRR regs
                (l.irr[r / 2] >> (32 * (r & 1))) as u32
            }
            _ => 0,
        }
    }

    /// Write a local-APIC register. Drives the spurious-vector (enable), the LVT
    /// timer, the timer count/divide, the TPR, and `EOI` (offset `0xb0`).
    /// IOREGSEL (`+0x00`) / IOWIN (`+0x10`) — the I/O APIC's indirect register
    /// window (see [`Ioapic`]).
    fn ioapic_read(&mut self, off: u32) -> u32 {
        self.noisy = true;
        match off {
            0x00 => self.sys().ioapic.ioregsel,
            0x10 => self.sys().ioapic.read(),
            _ => 0,
        }
    }
    fn ioapic_write(&mut self, off: u32, val: u32) {
        self.noisy = true;
        match off {
            0x00 => self.sys_mut().ioapic.ioregsel = val & 0xff,
            0x10 => self.sys_mut().ioapic.write(val),
            _ => {}
        }
    }

    fn lapic_write(&mut self, off: u32, val: u32) {
        self.noisy = true;
        // EOI must reach the I/O APIC (Remote IRR), so it can't borrow only `lapic`.
        if off == 0x0b0 {
            self.sys_mut().lapic_eoi();
            return;
        }
        let l = &mut self.sys_mut().lapic;
        match off {
            0x080 => l.tpr = val,
            0x0f0 => l.svr = val,
            0x320 => {
                l.lvt_timer = val;
            }
            0x380 => {
                l.initial_count = val;
                l.current_count = val;
            }
            0x3e0 => l.divide = val,
            0x300 => {
                // Interrupt Command Register (low): send an IPI. Bits 8-10 =
                // delivery mode (0 = fixed), bits 18-19 = destination shorthand
                // (1 = self, 2 = all-incl-self, 3 = all-excl-self). On this
                // uniprocessor the only target is CPU 0, so a fixed IPI to self,
                // all-incl-self, or a directed destination all deliver the vector
                // locally — the path the kernel's reschedule and `irq_work`
                // self-IPIs take. (NMI/INIT/SIPI and all-excl-self: no local
                // effect here.)
                let fixed = (val >> 8) & 7 == 0;
                let not_excl_self = (val >> 18) & 3 != 3;
                if fixed && not_excl_self {
                    l.set_irr((val & 0xff) as u8);
                }
            }
            _ => {}
        }
    }

    // ── shared device bus (virtio-mmio transport; CC-46) ─────────────────────

    /// Read a `virtio-mmio` register of one of the shared `devbus` devices at
    /// guest-physical `pa` — the x86-64 transport's side of the *same* devbus the
    /// RISC-V and AArch64 cores drive (Law L4; only the MMIO window differs).
    fn mmio_read(&mut self, pa: u64, _width: usize) -> u64 {
        self.noisy = true;
        if (VIRTIO_BLK_BASE..VIRTIO_BLK_END).contains(&pa) {
            return super::devbus::blk_mmio_read(self.sys().virtio.as_ref(), pa - VIRTIO_BLK_BASE);
        }
        if (VIRTIO_9P_BASE..VIRTIO_9P_END).contains(&pa) {
            return super::devbus::p9_mmio_read(self.sys().virtio9p.as_ref(), pa - VIRTIO_9P_BASE);
        }
        if (VIRTIO_NET_BASE..VIRTIO_NET_END).contains(&pa) {
            return super::devbus::net_mmio_read(
                self.sys().virtionet.as_ref(),
                pa - VIRTIO_NET_BASE,
            );
        }
        if (DISPLAY_BASE..DISPLAY_END).contains(&pa) {
            return self
                .sys()
                .display
                .as_ref()
                .map_or(0, |d| d.read(pa - DISPLAY_BASE, _width));
        }
        for (i, base) in INPUT_BASE.iter().enumerate() {
            if (*base..base + 0x200).contains(&pa) {
                return self.sys().input[i]
                    .as_ref()
                    .map_or(0, |d| d.read(pa - base, _width));
            }
        }
        0
    }

    /// Write a `virtio-mmio` register of one of the shared `devbus` devices. A
    /// `QueueNotify` services the queue through the shared `devbus` over a
    /// [`GuestRam`](super::devbus::GuestRam) view of x86-64 RAM. Interrupt
    /// delivery is deferred to the long-mode boot path (`#12`, the APIC); the
    /// device-level witness drains the used ring directly (the same way the
    /// AArch64 witness reads the device's reply without taking the SPI).
    fn mmio_write(&mut self, pa: u64, _width: usize, value: u64) {
        self.noisy = true;
        if (VIRTIO_BLK_BASE..VIRTIO_BLK_END).contains(&pa) {
            self.virtio_blk_write(pa - VIRTIO_BLK_BASE, value as u32);
        } else if (VIRTIO_9P_BASE..VIRTIO_9P_END).contains(&pa) {
            self.virtio_9p_write(pa - VIRTIO_9P_BASE, value as u32);
        } else if (VIRTIO_NET_BASE..VIRTIO_NET_END).contains(&pa) {
            self.virtio_net_write(pa - VIRTIO_NET_BASE, value as u32);
        } else if (DISPLAY_BASE..DISPLAY_END).contains(&pa) {
            if let Some(d) = self.sys_mut().display.as_mut() {
                d.write(pa - DISPLAY_BASE, value);
            }
        } else if let Some(i) = INPUT_BASE
            .iter()
            .position(|b| (*b..b + 0x200).contains(&pa))
        {
            let notified = self.sys_mut().input[i]
                .as_mut()
                .is_some_and(|d| d.write(pa - INPUT_BASE[i], value as u32));
            if notified {
                self.deliver_input(i);
            }
        }
    }

    #[cfg(feature = "std")]
    #[doc(hidden)]
    pub fn vv_dbg(&self, vaddr: u64) {
        let pml4 = self.cr3 & 0x000f_ffff_ffff_f000;
        let idx = |lvl: u32| ((vaddr >> (12 + 9 * lvl)) & 0x1ff) * 8;
        let e4 = self.rd_phys(pml4 + idx(3), 8);
        std::eprintln!(
            "cr3={:#x} PML4[{}]={:#x}",
            self.cr3,
            (vaddr >> 39) & 0x1ff,
            e4
        );
        if e4 & 1 == 0 {
            std::eprintln!("  PML4 not present");
            return;
        }
        let e3 = self.rd_phys((e4 & 0x000f_ffff_ffff_f000) + idx(2), 8);
        std::eprintln!("  PDPT[{}]={:#x}", (vaddr >> 30) & 0x1ff, e3);
    }

    /// A guest-RAM view for the shared devbus to walk virtqueues over (x86-64 RAM
    /// is based at [`RAM_BASE`] = 0).
    fn guest_ram(&mut self) -> super::devbus::GuestRam<'_> {
        // A device's stores to pages compiled code came from move the code
        // generation, as the guest's own do.
        let watch =
            (!self.code_bits.is_empty()).then_some((&mut self.code_bits[..], &mut self.code_gen));
        super::devbus::GuestRam {
            ram: &mut self.ram,
            base: RAM_BASE,
            present: self
                .pager
                .as_deref_mut()
                .map(|p| p as &mut dyn super::devbus::Present),
            watch,
        }
    }

    /// A `virtio-blk` MMIO register write; a `QueueNotify` services the queue
    /// against the κ-disk through the shared `devbus` and raises the device's IRQ
    /// (`VIRTIO_BLK_IRQ`) so the guest's driver completes the request (`CC-45`).
    fn virtio_blk_write(&mut self, off: u64, value: u32) {
        let Some(mut dev) = self.sys_mut().virtio.take() else {
            return;
        };
        let mut raise = false;
        let mut trace = self.blk_trace.take();
        if super::devbus::blk_mmio_write(&mut dev, off, value) {
            let mut mem = self.guest_ram();
            raise = super::devbus::blk_service_queue_traced(&mut mem, &mut dev, trace.as_mut());
        }
        self.blk_trace = trace;
        self.sys_mut().virtio = Some(dev);
        if raise {
            self.sys_mut().raise_irq(VIRTIO_BLK_IRQ);
        }
    }

    /// A `virtio-9p` MMIO register write; a `QueueNotify` services the workspace
    /// filesystem queue through the shared `devbus` — the same servicing the
    /// other cores drive (`CC-46`).
    fn virtio_9p_write(&mut self, off: u64, value: u32) {
        let Some(mut dev) = self.sys_mut().virtio9p.take() else {
            return;
        };
        let mut raise = false;
        if super::devbus::p9_mmio_write(&mut dev, off, value) {
            let mut mem = self.guest_ram();
            raise = super::devbus::p9_service_queue(&mut mem, &mut dev);
        }
        self.sys_mut().virtio9p = Some(dev);
        if raise {
            self.sys_mut().raise_irq(VIRTIO_9P_IRQ);
        }
    }

    /// A `virtio-net` MMIO register write; a `QueueNotify` services the transmit
    /// queue or pumps the NAT through the shared `devbus` (`CC-46`).
    fn virtio_net_write(&mut self, off: u64, value: u32) {
        let Some(mut dev) = self.sys_mut().virtionet.take() else {
            return;
        };
        let mut raise = false;
        match super::devbus::net_mmio_write(&mut dev, off, value) {
            super::devbus::NetNotify::Transmit => {
                let mut mem = self.guest_ram();
                raise |= super::devbus::net_service_tx(&mut mem, &mut dev);
                raise |= super::devbus::net_pump(&mut mem, &mut dev);
            }
            super::devbus::NetNotify::Receive => {
                let mut mem = self.guest_ram();
                raise |= super::devbus::net_pump(&mut mem, &mut dev);
            }
            super::devbus::NetNotify::None => {}
        }
        self.sys_mut().virtionet = Some(dev);
        if raise {
            self.sys_mut().raise_irq(VIRTIO_NET_IRQ);
        }
    }

    /// Pump the NAT and deliver pending receive frames into the guest's receive
    /// queue — called periodically from the run loop so host-side data arrives
    /// without the guest having to transmit first (the same shared `devbus` pump
    /// the other cores drive).
    fn virtio_net_pump(&mut self) {
        let Some(mut dev) = self.sys_mut().virtionet.take() else {
            return;
        };
        let mut mem = self.guest_ram();
        let raise = super::devbus::net_pump(&mut mem, &mut dev);
        self.sys_mut().virtionet = Some(dev);
        if raise {
            self.sys_mut().raise_irq(VIRTIO_NET_IRQ);
        }
    }

    #[inline]
    fn sys(&self) -> &Sys {
        self.sys.as_ref().expect("system mode")
    }
    #[inline]
    fn sys_mut(&mut self) -> &mut Sys {
        self.sys.as_mut().expect("system mode")
    }

    // ── device attach + the shared workspace / network surface (CC-46) ───────

    /// Attach a `virtio-blk` κ-disk rootfs (`CC-7`) — the same κ-disk the other
    /// cores boot, serviced by the shared `devbus`.
    pub fn attach_disk(&mut self, rootfs: Vec<u8>) {
        if let Some(sys) = self.sys.as_mut() {
            sys.virtio = Some(super::VirtioBlk::new(rootfs));
        }
    }

    /// [`Cpu::attach_disk`] over an image the host keeps: the machine holds the
    /// names of its blocks and what the guest writes, not the image
    /// ([`Cpu::boot_linux_initrd_image`]).
    pub fn attach_disk_image(&mut self, rootfs: Box<dyn DiskImage>) {
        if let Some(sys) = self.sys.as_mut() {
            sys.virtio = Some(super::VirtioBlk::over_image(rootfs));
        }
    }

    /// Attach a shared **workspace filesystem** to the `virtio-9p` device
    /// (`CC-15` parity). `seed` is the files holospaces places on the share; the
    /// guest mounts it (tag `hsworkspace`) and the editor and the running OS read
    /// and write the *same* files over the shared `devbus`.
    pub fn attach_workspace(&mut self, seed: &[(&str, &[u8])]) {
        let Some(sys) = self.sys.as_mut() else {
            return;
        };
        let mut fs = super::ninep::Fs9p::new();
        for (name, data) in seed {
            fs.seed_file(name, data);
        }
        sys.virtio9p = Some(super::Virtio9p::new(fs, super::WORKSPACE_TAG));
    }

    /// Read a file from the shared workspace filesystem — how holospaces observes
    /// the edits the guest made over 9P (`CC-15`).
    #[must_use]
    pub fn workspace_file(&self, name: &str) -> Option<&[u8]> {
        self.sys
            .as_ref()
            .and_then(|s| s.virtio9p.as_ref())
            .and_then(|d| d.fs.read_file(name))
    }

    /// Write a file into the shared workspace — the editor saving content the
    /// running OS reads over `virtio-9p` (one content, Law L1; `CC-17`).
    pub fn workspace_write(&mut self, name: &str, data: &[u8]) {
        if let Some(d) = self.sys.as_mut().and_then(|s| s.virtio9p.as_mut()) {
            d.fs.write_file(name, data);
        }
    }

    /// List the shared workspace's root entries — `(name, is_dir, size)` — the
    /// editor's directory view over the running holospace (`CC-17`).
    #[must_use]
    pub fn workspace_list(&self) -> Vec<(String, bool, usize)> {
        self.sys
            .as_ref()
            .and_then(|s| s.virtio9p.as_ref())
            .map(|d| d.fs.list_root())
            .unwrap_or_default()
    }

    /// Delete a file or folder at the share root (the editor's delete, `CC-17`).
    /// `true` if it existed.
    pub fn workspace_delete(&mut self, name: &str) -> bool {
        self.sys
            .as_mut()
            .and_then(|s| s.virtio9p.as_mut())
            .map(|d| d.fs.delete_file(name))
            .unwrap_or(false)
    }

    /// Rename a file or folder at the share root (the editor's rename, `CC-17`).
    /// `true` if the source existed.
    pub fn workspace_rename(&mut self, from: &str, to: &str) -> bool {
        self.sys
            .as_mut()
            .and_then(|s| s.virtio9p.as_mut())
            .map(|d| d.fs.rename(from, to))
            .unwrap_or(false)
    }

    /// Create a folder at the share root (the editor's new-folder, `CC-17`).
    pub fn workspace_mkdir(&mut self, name: &str) {
        if let Some(d) = self.sys.as_mut().and_then(|s| s.virtio9p.as_mut()) {
            d.fs.make_dir(name);
        }
    }

    // ── Nested-path workspace access (`CC-51` parity with the riscv64 core) ──
    // The full tree the guest sees over `virtio-9p` — `src/…`, `.vscode/…`, a
    // `.git` object store — addressed by nested path, so the workbench file
    // explorer and the Git/tasks engines drive a real repository on every core.

    /// Read a file by nested path. `None` if absent, a directory, or no share.
    #[must_use]
    pub fn workspace_file_path(&self, path: &str) -> Option<&[u8]> {
        self.sys
            .as_ref()
            .and_then(|s| s.virtio9p.as_ref())
            .and_then(|d| d.fs.read_path(path))
    }

    /// Stat a nested path: `(is_dir, size)`. `None` if absent / no share.
    #[must_use]
    pub fn workspace_stat_path(&self, path: &str) -> Option<(bool, usize)> {
        self.sys
            .as_ref()
            .and_then(|s| s.virtio9p.as_ref())
            .and_then(|d| d.fs.stat_path(path))
    }

    /// List a directory by nested path — `(name, is_dir, size)` per entry.
    /// `None` if the path is absent or not a directory.
    #[must_use]
    pub fn workspace_list_path(&self, path: &str) -> Option<Vec<(String, bool, usize)>> {
        self.sys
            .as_ref()
            .and_then(|s| s.virtio9p.as_ref())
            .and_then(|d| d.fs.list_path(path))
    }

    /// Write a file at a nested path, creating parent directories.
    pub fn workspace_write_path(&mut self, path: &str, data: &[u8]) {
        if let Some(d) = self.sys.as_mut().and_then(|s| s.virtio9p.as_mut()) {
            d.fs.write_path(path, data);
        }
    }

    /// `mkdir -p` at a nested path.
    pub fn workspace_mkdir_path(&mut self, path: &str) {
        if let Some(d) = self.sys.as_mut().and_then(|s| s.virtio9p.as_mut()) {
            d.fs.make_dir_path(path);
        }
    }

    /// Delete a file or folder (recursively) at a nested path. `true` if it existed.
    pub fn workspace_delete_path(&mut self, path: &str) -> bool {
        self.sys
            .as_mut()
            .and_then(|s| s.virtio9p.as_mut())
            .map(|d| d.fs.delete_path(path))
            .unwrap_or(false)
    }

    /// Rename/move a file or folder at a nested path. `true` if the source existed.
    pub fn workspace_rename_path(&mut self, from: &str, to: &str) -> bool {
        self.sys
            .as_mut()
            .and_then(|s| s.virtio9p.as_mut())
            .map(|d| d.fs.rename_path(from, to))
            .unwrap_or(false)
    }

    /// Attach the **VirtIO network device** + the userspace TCP/IP NAT (`CC-16`
    /// parity): the guest drives a real NIC, its frames terminate in the shared
    /// [`net`](super::net) NAT and stream out over `egress`. A resumed machine
    /// whose card the guest already drives keeps it, and takes `egress`.
    pub fn attach_net(&mut self, egress: Box<dyn super::net::Egress>) {
        if let Some(sys) = self.sys.as_mut() {
            match sys.virtionet.as_mut() {
                Some(dev) => dev.egress = egress,
                None => {
                    sys.virtionet = Some(super::VirtioNet::new(
                        egress,
                        Box::new(super::net::NoIngress),
                    ));
                }
            }
        }
    }

    /// The mode the guest set on its display: (width, height, bits per pixel,
    /// pixels a line, first line shown); `None` without a display, or while it
    /// is off.
    #[must_use]
    pub fn display_mode(&self) -> Option<(u32, u32, u32, u32, u32)> {
        if self.legacy {
            return self.legacy_display_mode();
        }
        self.sys.as_ref()?.display.as_ref()?.mode()
    }

    /// An input event from the host: `device` 0 the keyboard, 1 the tablet;
    /// `kind`, `code` and `value` as Linux's evdev has them (EV_KEY 1, EV_REL 2,
    /// EV_ABS 3; a report ends with EV_SYN 0, SYN_REPORT 0, which the host sends).
    /// It reaches the guest at once if the guest has a buffer posted, else when
    /// it posts one. `false` when the machine has no such device.
    pub fn input_event(&mut self, device: usize, kind: u16, code: u16, value: u32) -> bool {
        if self.legacy {
            return self.legacy_input(device, kind, code, value);
        }
        let Some(dev) = self
            .sys_mut()
            .input
            .get_mut(device)
            .and_then(Option::as_mut)
        else {
            return false;
        };
        let mut ev = [0u8; 8];
        ev[0..2].copy_from_slice(&kind.to_le_bytes());
        ev[2..4].copy_from_slice(&code.to_le_bytes());
        ev[4..8].copy_from_slice(&value.to_le_bytes());
        // A guest that does not read its events does not make them pile up.
        if dev.pending.len() < 4096 {
            dev.pending.push_back(ev);
        }
        self.deliver_input(device);
        true
    }

    fn deliver_input(&mut self, device: usize) {
        let Some(mut dev) = self.sys_mut().input[device].take() else {
            return;
        };
        let sent = {
            let mut mem = self.guest_ram();
            dev.deliver(&mut mem)
        };
        self.sys_mut().input[device] = Some(dev);
        if sent {
            self.sys_mut().raise_irq(INPUT_IRQ[device]);
        }
    }

    /// The display's framebuffer: the RAM the guest draws in (32-bit pixels,
    /// B, G, R, unused, a line every `pixels a line` of [`Cpu::display_mode`]).
    #[must_use]
    pub fn framebuffer(&self) -> Option<&[u8]> {
        if self.legacy {
            return self.legacy_framebuffer();
        }
        let d = self.sys.as_ref()?.display.as_ref()?;
        self.ram
            .get(d.fb_base as usize..(d.fb_base + d.fb_size()) as usize)
    }

    /// Describe the display's monitor as preferring `width` x `height`: the
    /// display's EDID block (at offset 0 of its registers) becomes one whose
    /// preferred detailed timing is that mode, so a guest that reads it draws at
    /// the host's own size. Rebuilding the EDID is all it does; the guest sees
    /// it when its driver next reads it. Linux 6.12's `bochs` driver reads it
    /// once, when it binds (so name the mode before the guest loads it); from
    /// 6.13 the driver reads it on every probe of the connector (`xrandr`, or
    /// `detect` written to the connector's `status` in sysfs).
    ///
    /// `false`, and the EDID as it was, when the machine has no display or the
    /// mode does not fit: below 640x480, not multiples of 8, over 4095 either
    /// way, or more than half the framebuffer at 32 bits a pixel (Linux 6.12
    /// keeps room for a second page).
    pub fn set_display_preferred(&mut self, width: u32, height: u32) -> bool {
        let Some(d) = self.sys.as_mut().and_then(|s| s.display.as_mut()) else {
            return false;
        };
        if !d.mode_fits(width, height) {
            return false;
        }
        d.edid = Some(edid(width, height));
        true
    }

    /// The display's framebuffer size in bytes (what its VIDEO_MEMORY register
    /// and PCI BAR report); `None` without a display.
    #[must_use]
    pub fn display_memory(&self) -> Option<u64> {
        Some(self.sys.as_ref()?.display.as_ref()?.fb_size())
    }

    /// Whether the machine has a network card (one its guest may already drive).
    #[must_use]
    pub fn has_net(&self) -> bool {
        self.sys.as_ref().is_some_and(|s| s.virtionet.is_some())
    }

    /// Enable the **in-process loopback bridge** (ADR-020, `CC-33` parity) on the
    /// already-attached network device: the workbench (same process) can
    /// `dial`/`send`/`recv`/`close` a connection to a server *inside* the guest.
    /// Returns `false` if no network device is attached.
    pub fn enable_loopback(&mut self) -> bool {
        let Some(net) = self.sys.as_mut().and_then(|s| s.virtionet.as_mut()) else {
            return false;
        };
        let (ingress, handle) = super::net::LoopbackIngress::new();
        net.ingress = Box::new(ingress);
        self.sys_mut().loopback = Some(handle);
        true
    }

    /// Dial an in-process connection to the guest's listening `guest_port` over
    /// the loopback bridge (`CC-33`). Returns the connection id, or `None` if the
    /// loopback ingress is not enabled.
    pub fn dial_guest(&mut self, guest_port: u16) -> Option<u32> {
        self.sys
            .as_ref()
            .and_then(|s| s.loopback.as_ref())
            .map(|h| h.dial(guest_port))
    }

    /// Write host bytes toward the guest server on a loopback connection.
    pub fn guest_send(&mut self, id: u32, data: &[u8]) {
        if let Some(h) = self.sys.as_ref().and_then(|s| s.loopback.as_ref()) {
            h.send(id, data);
        }
    }

    /// Drain the guest server's reply bytes on a loopback connection.
    #[must_use]
    pub fn guest_recv(&mut self, id: u32) -> Vec<u8> {
        self.sys
            .as_ref()
            .and_then(|s| s.loopback.as_ref())
            .map(|h| h.recv(id))
            .unwrap_or_default()
    }

    /// Close the host side of a loopback connection.
    pub fn guest_close(&mut self, id: u32) {
        if let Some(h) = self.sys.as_ref().and_then(|s| s.loopback.as_ref()) {
            h.close(id);
        }
    }

    /// Whether a loopback connection is still usable.
    #[must_use]
    pub fn guest_is_open(&self, id: u32) -> bool {
        self.sys
            .as_ref()
            .and_then(|s| s.loopback.as_ref())
            .is_some_and(|h| h.is_open(id))
    }

    // ── V&V device-driver hooks (CC-46) ──────────────────────────────────────

    /// **V&V device-driver hook** (`CC-46`): perform a device-MMIO store at the
    /// guest-physical address `pa`, exactly as a guest's `virtio` driver would —
    /// the same `mmio_write` the executing CPU routes device stores through. A
    /// conformance witness uses it to drive the shared `devbus` devices over the
    /// x86-64 MMIO transport without booting a full guest kernel.
    #[doc(hidden)]
    pub fn vv_mmio_write(&mut self, pa: u64, width: usize, value: u64) {
        self.mmio_write(pa, width, value);
    }

    /// **V&V device-driver hook** (`CC-46`): perform a device-MMIO load at `pa` —
    /// the same path the executing CPU routes device loads through.
    #[doc(hidden)]
    pub fn vv_mmio_read(&mut self, pa: u64, width: usize) -> u64 {
        self.mmio_read(pa, width)
    }

    /// **V&V hook** (`CC-46`): write `bytes` into guest RAM at guest-physical
    /// `pa` — a witness lays out the virtqueue and the T-message buffers a guest
    /// driver would build in RAM.
    #[doc(hidden)]
    pub fn vv_ram_write(&mut self, pa: u64, bytes: &[u8]) {
        if let Some(pager) = self.pager.as_mut() {
            pager.ensure_range(&mut self.ram, pa - RAM_BASE, bytes.len() as u64);
        }
        let o = (pa - RAM_BASE) as usize;
        self.ram[o..o + bytes.len()].copy_from_slice(bytes);
        self.note_ram_changed();
    }

    /// **V&V hook** (`CC-46`): read `len` bytes of guest RAM at guest-physical
    /// `pa` — a witness reads back the R-message the device scattered and the
    /// used-ring the device updated.
    #[doc(hidden)]
    #[must_use]
    pub fn vv_ram_read(&self, pa: u64, len: usize) -> Vec<u8> {
        let o = (pa - RAM_BASE) as usize;
        self.ram[o..o + len].to_vec()
    }

    /// **V&V hook** (`CC-46`): the guest-physical base of the `virtio-9p` MMIO
    /// slot — a witness drives the device at the same address the x86-64 platform
    /// advertises.
    #[doc(hidden)]
    #[must_use]
    pub fn vv_virtio_9p_base() -> u64 {
        VIRTIO_9P_BASE
    }

    /// **V&V hook** (`CC-46`): the guest-physical base of the `virtio-net` slot.
    #[doc(hidden)]
    #[must_use]
    pub fn vv_virtio_net_base() -> u64 {
        VIRTIO_NET_BASE
    }

    /// **V&V hook** (`CC-46`): the guest-physical base of the `virtio-blk` slot.
    #[doc(hidden)]
    #[must_use]
    pub fn vv_virtio_blk_base() -> u64 {
        VIRTIO_BLK_BASE
    }

    /// Decode + execute one instruction.
    #[allow(clippy::too_many_lines)]
    fn step(&mut self) -> Result<(), Halt> {
        let start = self.rip;
        // Snapshot the architectural register state so a `#PF` latched mid-access
        // can discard this instruction's partial effects and restart it after the
        // handler maps the page (RAM is not snapshotted — early boot's faulting
        // accesses touch a fresh page, so any bytes written before the fault are
        // re-written identically on restart).
        let snap = self.reg_snapshot();
        let mut rex = 0u8;
        let mut opsz = false; // 0x66 operand-size override
        let mut rep = RepKind::None; // F3 (REP/REPE) / F2 (REPNE)
        self.cur_seg = None;
        self.rex_present = false;
        // An x86 instruction is at most 15 bytes. Bounding the prefix scan is a
        // hard correctness/robustness limit: without it, executing a region of
        // repeated prefix bytes (e.g. a wild jump into garbage) spins this loop
        // forever inside one step() — wedging the whole emulator with no interrupt
        // or budget escape. Past the limit, stop consuming prefixes and let the
        // opcode decode (which raises #UD on the over-long encoding, surfacing the
        // problem) — exactly as a real CPU's #GP(0) on a >15-byte instruction.
        for _ in 0..15 {
            let user = self.cpl == 3;
            let p = self.translate_fetch(self.rip, user) as usize;
            let b = *self.ram.get(p).unwrap_or(&0);
            match b {
                0x66 => opsz = true,
                0xf3 => rep = RepKind::Rep,
                0xf2 => rep = RepKind::Repne,
                0x64 => self.cur_seg = Some(SegId::Fs),
                0x65 => self.cur_seg = Some(SegId::Gs),
                0x67 | 0xf0 | 0x2e | 0x36 | 0x3e | 0x26 => {}
                0x40..=0x4f => {
                    rex = b; // REX (last prefix)
                    self.rex_present = true;
                }
                _ => break,
            }
            self.rip = self.rip.wrapping_add(1);
            if (0x40..=0x4f).contains(&b) {
                break; // REX must be the final prefix
            }
        }
        let op = self.fetch_u8();
        // The XMM registers are a quarter of a kilobyte, and only the two-byte
        // opcode map writes them: they are kept for a rollback only then, not
        // copied on every instruction.
        let snap_xmm = (op == 0x0f).then_some(self.xmm);
        let size: u8 = if rex & 8 != 0 {
            8
        } else if opsz {
            2
        } else {
            4
        };
        // If a prefix/opcode fetch itself faulted (a demand-paged *code* page — the
        // common case once a real userspace binary runs from disk), `translate_acc`
        // has latched the `#PF` and the fetch returned a fallback byte. Do NOT decode
        // that garbage: it can spuriously be an "undefined" opcode and abort the
        // machine. Vector the page fault now and restart the instruction once the
        // kernel maps the code page (operand faults *inside* an arm are handled by
        // the end-of-step vectoring below, which restores the snapshot).
        if let Some(pf) = self.fault.take() {
            self.restore_snapshot(snap);
            self.rip = start;
            self.cr2 = pf.addr;
            self.raise_exception(VEC_PAGE_FAULT, pf.error, true);
            return Ok(());
        }
        match op {
            // ── ALU group (add/or/adc/sbb/and/sub/xor/cmp), all six forms ──
            0x00 | 0x08 | 0x10 | 0x18 | 0x20 | 0x28 | 0x30 | 0x38 => {
                let (reg, rm) = self.modrm(rex);
                let (a, b) = (self.load_rm(rm, 1), self.reg8(reg));
                let res = self.alu(op >> 3, a, b, 1);
                if op >> 3 != 7 {
                    self.store_rm(rm, 1, res);
                }
            }
            0x01 | 0x09 | 0x11 | 0x19 | 0x21 | 0x29 | 0x31 | 0x39 => {
                let (reg, rm) = self.modrm(rex);
                let (a, b) = (self.load_rm(rm, size), self.r[reg] & Self::mask(size));
                let res = self.alu(op >> 3, a, b, size);
                if op >> 3 != 7 {
                    self.store_rm(rm, size, res);
                }
            }
            0x02 | 0x0a | 0x12 | 0x1a | 0x22 | 0x2a | 0x32 | 0x3a => {
                let (reg, rm) = self.modrm(rex);
                let (a, b) = (self.reg8(reg), self.load_rm(rm, 1));
                let res = self.alu(op >> 3, a, b, 1);
                if op >> 3 != 7 {
                    self.store_rm(Rm::Reg(reg), 1, res);
                }
            }
            0x03 | 0x0b | 0x13 | 0x1b | 0x23 | 0x2b | 0x33 | 0x3b => {
                let (reg, rm) = self.modrm(rex);
                let (a, b) = (self.r[reg] & Self::mask(size), self.load_rm(rm, size));
                let res = self.alu(op >> 3, a, b, size);
                if op >> 3 != 7 {
                    self.store_rm(Rm::Reg(reg), size, res);
                }
            }
            0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x34 | 0x3c => {
                let (a, b) = (self.r[0] & 0xff, self.fetch(1));
                let res = self.alu(op >> 3, a, b, 1);
                if op >> 3 != 7 {
                    self.store_rm(Rm::Reg(0), 1, res);
                }
            }
            0x05 | 0x0d | 0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d => {
                let b = self.fetch_imm_z(size);
                let a = self.r[0] & Self::mask(size);
                let res = self.alu(op >> 3, a, b, size);
                if op >> 3 != 7 {
                    self.store_rm(Rm::Reg(0), size, res);
                }
            }
            0x50..=0x57 => {
                let r = (op - 0x50) as usize | (((rex & 1) as usize) << 3);
                let v = self.r[r];
                self.push(v);
            }
            0x58..=0x5f => {
                let r = (op - 0x58) as usize | (((rex & 1) as usize) << 3);
                let v = self.pop();
                self.r[r] = v;
            }
            0x68 => {
                let imm = self.fetch(4) as i32 as i64 as u64;
                self.push(imm);
            }
            0x6a => {
                let imm = self.fetch(1) as i8 as i64 as u64;
                self.push(imm);
            }
            0x70..=0x7f => {
                let rel = self.fetch(1) as i8 as i64;
                if self.cond(op - 0x70) {
                    self.rip = self.rip.wrapping_add(rel as u64);
                }
            }
            0x80 => {
                // The immediate is fetched *before* the operand is touched so a
                // RIP-relative `rm` resolves against the instruction-end `rip`
                // (the same address for the load and the store).
                let (ext, rm) = self.modrm(rex);
                let b = self.fetch(1);
                let a = self.load_rm(rm, 1);
                let res = self.alu((ext & 7) as u8, a, b, 1);
                if ext & 7 != 7 {
                    self.store_rm(rm, 1, res);
                }
            }
            0x81 => {
                let (ext, rm) = self.modrm(rex);
                let b = self.fetch_imm_z(size);
                let a = self.load_rm(rm, size);
                let res = self.alu((ext & 7) as u8, a, b, size);
                if ext & 7 != 7 {
                    self.store_rm(rm, size, res);
                }
            }
            0x83 => {
                let (ext, rm) = self.modrm(rex);
                let b = self.fetch(1) as i8 as i64 as u64;
                let a = self.load_rm(rm, size);
                let res = self.alu((ext & 7) as u8, a, b, size);
                if ext & 7 != 7 {
                    self.store_rm(rm, size, res);
                }
            }
            0x84 => {
                let (reg, rm) = self.modrm(rex);
                let (a, b) = (self.load_rm(rm, 1), self.reg8(reg));
                self.flags_logic(a & b, 1);
            }
            0x85 => {
                let (reg, rm) = self.modrm(rex);
                let (a, b) = (self.load_rm(rm, size), self.r[reg] & Self::mask(size));
                self.flags_logic(a & b, size);
            }
            0x88 => {
                let (reg, rm) = self.modrm(rex);
                let v = self.reg8(reg);
                self.store_rm(rm, 1, v);
            }
            0x89 => {
                let (reg, rm) = self.modrm(rex);
                let v = self.r[reg] & Self::mask(size);
                self.store_rm(rm, size, v);
            }
            0x8a => {
                let (reg, rm) = self.modrm(rex);
                let v = self.load_rm(rm, 1);
                self.store_rm(Rm::Reg(reg), 1, v);
            }
            0x8b => {
                let (reg, rm) = self.modrm(rex);
                let v = self.load_rm(rm, size);
                self.store_rm(Rm::Reg(reg), size, v);
            }
            0x8c => {
                // MOV r/m16, Sreg — store a segment selector.
                let (reg, rm) = self.modrm(rex);
                let sel = u64::from(self.seg.get(reg).map_or(0, |s| s.selector));
                self.store_rm(rm, 2, sel);
            }
            0x8d => {
                let (reg, rm) = self.modrm(rex);
                if let Some(a) = self.rm_addr(rm) {
                    self.store_rm(Rm::Reg(reg), size, a & Self::mask(size));
                }
            }
            0x8e => {
                // MOV Sreg, r/m16 — load a segment selector. In long mode the
                // descriptor base/limit are ignored for DS/ES/SS/CS (flat); only
                // the selector is recorded (FS/GS bases come from their MSRs).
                let (reg, rm) = self.modrm(rex);
                let sel = self.load_rm(rm, 2) as u16;
                if let Some(s) = self.seg.get_mut(reg) {
                    s.selector = sel;
                }
            }
            0x90..=0x97 => {
                // XCHG rAX, r (0x90 with no REX.B is the canonical NOP). REX.B
                // extends the register; the swap is at the operand size.
                let g = (op as usize - 0x90) | (((rex & 1) as usize) << 3);
                if g != RAX {
                    let a = self.r[RAX] & Self::mask(size);
                    let b = self.r[g] & Self::mask(size);
                    self.store_rm(Rm::Reg(RAX), size, b);
                    self.store_rm(Rm::Reg(g), size, a);
                }
            }
            0xa8 => {
                let (a, b) = (self.r[0] & 0xff, self.fetch(1));
                self.flags_logic(a & b, 1);
            }
            0xa9 => {
                let a = self.r[0] & Self::mask(size);
                let b = self.fetch_imm_z(size);
                self.flags_logic(a & b, size);
            }
            0xb0..=0xb7 => {
                let r = (op - 0xb0) as usize | (((rex & 1) as usize) << 3);
                let imm = self.fetch(1);
                self.store_rm(Rm::Reg(r), 1, imm);
            }
            0xb8..=0xbf => {
                let r = (op - 0xb8) as usize | (((rex & 1) as usize) << 3);
                let imm = self.fetch(size); // imm16 / imm32 / imm64 by operand size
                self.store_rm(Rm::Reg(r), size, imm);
            }
            0x63 => {
                // MOVSXD r64, r/m32 — sign-extend a 32-bit operand into 64 bits.
                let (reg, rm) = self.modrm(rex);
                let v = self.load_rm(rm, 4) as u32 as i32 as i64 as u64;
                self.store_rm(Rm::Reg(reg), size, v & Self::mask(size));
            }
            0x69 => {
                // IMUL r, r/m, imm (imm16 under 0x66, else imm32 sign-extended).
                let (reg, rm) = self.modrm(rex);
                let imm = if size == 2 {
                    self.fetch(2) as i16 as i64
                } else {
                    self.fetch(4) as i32 as i64
                };
                let a = i128::from(sign_extend(self.load_rm(rm, size), size));
                let full = a * i128::from(imm);
                let r = full as u64;
                self.store_rm(Rm::Reg(reg), size, r & Self::mask(size));
                self.set_imul_flags(full, r, size);
            }
            0x6b => {
                // IMUL r, r/m, imm8.
                let (reg, rm) = self.modrm(rex);
                let imm = self.fetch(1) as i8 as i64;
                let a = i128::from(sign_extend(self.load_rm(rm, size), size));
                let full = a * i128::from(imm);
                let r = full as u64;
                self.store_rm(Rm::Reg(reg), size, r & Self::mask(size));
                self.set_imul_flags(full, r, size);
            }
            0x86 => {
                // XCHG r/m8, r8.
                let (reg, rm) = self.modrm(rex);
                let a = self.load_rm(rm, 1);
                let b = self.reg8(reg);
                self.store_rm(rm, 1, b);
                self.store_rm(Rm::Reg(reg), 1, a);
            }
            0x87 => {
                // XCHG r/m, r.
                let (reg, rm) = self.modrm(rex);
                let a = self.load_rm(rm, size);
                let b = self.r[reg] & Self::mask(size);
                self.store_rm(rm, size, b);
                self.store_rm(Rm::Reg(reg), size, a);
            }
            0x8f => {
                // POP r/m64. Per the SDM, when rSP is the base of the
                // destination's effective address, the address is computed
                // *after* rSP is incremented by the pop — so pop first, then
                // decode the ModRM address (e.g. `pop 0x20(%rsp)`).
                let v = self.pop();
                let (_e, rm) = self.modrm(rex);
                self.store_rm(rm, 8, v);
            }
            0x98 => {
                // CBW/CWDE/CDQE — sign-extend AL/AX/EAX to the operand size.
                let v = match size {
                    8 => self.r[RAX] as i32 as i64 as u64,
                    2 => (self.r[RAX] as i8 as i16 as u16) as u64,
                    _ => self.r[RAX] as i16 as i32 as u32 as u64,
                };
                self.store_rm(Rm::Reg(RAX), size, v);
            }
            0x99 => {
                // CWD/CDQ/CQO — sign-extend rax into rdx:rax.
                let neg = Self::sign(self.r[RAX], size);
                let ext = if neg { Self::mask(size) } else { 0 };
                self.store_rm(Rm::Reg(RDX), size, ext);
            }
            0x9e => {
                // SAHF — SF, ZF, AF, PF and CF from AH.
                let low = flag::SF | flag::ZF | flag::AF | flag::PF | flag::CF;
                self.rflags = (self.rflags & !low) | ((self.r[RAX] >> 8) & low);
            }
            0x9f => {
                // LAHF — AH from the low byte of the flags (bit 1 reads as 1).
                let low = flag::SF | flag::ZF | flag::AF | flag::PF | flag::CF;
                self.r[RAX] = (self.r[RAX] & !0xff00) | (((self.rflags & low) | 0x2) << 8);
            }
            0x9c => {
                // PUSHFQ.
                self.push(self.rflags);
            }
            0x9d => {
                // POPFQ — restore the settable flags (CF/PF/AF/ZF/SF/TF/IF/DF/
                // OF/NT/AC/ID). The mask must include IF (bit 9, 0x200): the
                // kernel's `local_irq_restore` is `push; popfq`, so dropping IF
                // here would leave interrupts disabled across every
                // `local_irq_save/restore` region (the `irqs disabled` WARNs).
                // Same settable mask as IRETQ below.
                self.rflags = (self.pop() & 0x0024_4fd5) | 0x2;
            }
            0xa4 => self.string_op(StringOp::Movs, 1, rep, start),
            0xa5 => self.string_op(StringOp::Movs, size, rep, start),
            0xa6 => self.string_op(StringOp::Cmps, 1, rep, start),
            0xa7 => self.string_op(StringOp::Cmps, size, rep, start),
            0xaa => self.string_op(StringOp::Stos, 1, rep, start),
            0xab => self.string_op(StringOp::Stos, size, rep, start),
            0xac => self.string_op(StringOp::Lods, 1, rep, start),
            0xad => self.string_op(StringOp::Lods, size, rep, start),
            0xae => self.string_op(StringOp::Scas, 1, rep, start),
            0xaf => self.string_op(StringOp::Scas, size, rep, start),
            0xc0 => {
                let (ext, rm) = self.modrm(rex);
                let cnt = self.fetch(1) as u8;
                self.shift_rotate((ext & 7) as u8, rm, 1, cnt);
            }
            0xc1 => {
                let (ext, rm) = self.modrm(rex);
                let cnt = self.fetch(1) as u8;
                self.shift_rotate((ext & 7) as u8, rm, size, cnt);
            }
            0xd0 => {
                let (ext, rm) = self.modrm(rex);
                self.shift_rotate((ext & 7) as u8, rm, 1, 1);
            }
            0xd1 => {
                let (ext, rm) = self.modrm(rex);
                self.shift_rotate((ext & 7) as u8, rm, size, 1);
            }
            0xd2 => {
                let (ext, rm) = self.modrm(rex);
                let cnt = (self.r[RCX] & 0xff) as u8;
                self.shift_rotate((ext & 7) as u8, rm, 1, cnt);
            }
            0xd3 => {
                let (ext, rm) = self.modrm(rex);
                let cnt = (self.r[RCX] & 0xff) as u8;
                self.shift_rotate((ext & 7) as u8, rm, size, cnt);
            }
            0xc2 => {
                // RET imm16 — pop the return address, then pop `imm16` arg bytes.
                let n = self.fetch(2);
                let v = self.pop();
                self.rip = v;
                self.r[RSP] = self.r[RSP].wrapping_add(n);
            }
            0xc9 => {
                // LEAVE: rsp = rbp; rbp = pop().
                self.r[RSP] = self.r[RBP];
                let v = self.pop();
                self.r[RBP] = v;
            }
            0xcf => {
                // IRETQ — return from an interrupt: pop RIP, CS, RFLAGS, RSP, SS.
                let rip = self.pop();
                let cs = self.pop();
                let rflags = self.pop();
                let rsp = self.pop();
                let ss = self.pop();
                self.rip = rip;
                self.seg[SegId::Cs as usize].selector = cs as u16;
                self.seg[SegId::Cs as usize].long = true;
                self.cpl = (cs & 3) as u8;
                // Restore the saved RFLAGS. The mask keeps the user-settable
                // status/control bits — crucially `IF` (bit 9): the timer/`virtio`
                // IRQ handlers `IRETQ` back into code that must run with interrupts
                // *enabled* (e.g. `calibrate_delay` waiting on `jiffies`), so
                // dropping `IF` here would wedge the boot in that wait. Bit 1 is the
                // architecturally-always-set reserved bit.
                self.rflags = (rflags & 0x0024_4fd5) | 0x2;
                self.r[RSP] = rsp;
                self.seg[SegId::Ss as usize].selector = ss as u16;
            }
            0xe3 => {
                // JRCXZ rel8.
                let rel = self.fetch(1) as i8 as i64;
                if self.r[RCX] == 0 {
                    self.rip = self.rip.wrapping_add(rel as u64);
                }
            }
            0xf5 => self.set(flag::CF, self.rflags & flag::CF == 0), // CMC
            0xf6 | 0xf7 => {
                let osz = if op == 0xf6 { 1 } else { size };
                self.group3(rex, osz, start)?;
            }
            0xf8 => self.set(flag::CF, false), // CLC
            0xf9 => self.set(flag::CF, true),  // STC
            0xfa => self.rflags &= !RFLAGS_IF, // CLI
            0xfb => {
                // STI: when it turns interrupts on, they are held until after the
                // next instruction.
                if self.rflags & RFLAGS_IF == 0 {
                    self.sti_shadow = true;
                }
                self.rflags |= RFLAGS_IF;
            }
            0xfc => self.rflags &= !RFLAGS_DF, // CLD
            0xfd => self.rflags |= RFLAGS_DF,  // STD
            0xc3 => {
                let v = self.pop();
                self.rip = v;
            }
            0xcb => {
                // LRET (far return): pop RIP then CS. The operand size (REX.W /
                // default) sets the slot width; the selector is the low 16 bits.
                let osz = if rex & 8 != 0 { 8 } else { 4 };
                let rip = self.pop_sized(osz);
                let cs = self.pop_sized(osz);
                self.rip = rip;
                self.seg[SegId::Cs as usize].selector = cs as u16;
                self.seg[SegId::Cs as usize].long = true;
                self.cpl = (cs & 3) as u8;
            }
            0xca => {
                // LRET imm16 (far return, freeing imm16 stack bytes).
                let n = self.fetch(2);
                let osz = if rex & 8 != 0 { 8 } else { 4 };
                let rip = self.pop_sized(osz);
                let cs = self.pop_sized(osz);
                self.rip = rip;
                self.seg[SegId::Cs as usize].selector = cs as u16;
                self.seg[SegId::Cs as usize].long = true;
                self.r[RSP] = self.r[RSP].wrapping_add(n);
            }
            0xc6 => {
                let (_e, rm) = self.modrm(rex);
                let imm = self.fetch(1);
                self.store_rm(rm, 1, imm);
            }
            0xc7 => {
                let (_e, rm) = self.modrm(rex);
                let v = self.fetch_imm_z(size);
                self.store_rm(rm, size, v);
            }
            0xe4 => {
                let port = self.fetch(1) as u16;
                let v = self.port_in(port);
                self.store_rm(Rm::Reg(0), 1, u64::from(v));
            }
            0xe6 => {
                let port = self.fetch(1) as u16;
                let v = (self.r[0] & 0xff) as u8;
                self.port_out(port, v);
            }
            0xe5 => {
                // IN eAX, imm8 — a word/dword port read (operand size).
                let port = self.fetch(1) as u16;
                let v = self.port_in_wide(port, size);
                self.store_rm(Rm::Reg(0), size, v);
            }
            0xe7 => {
                // OUT imm8, eAX — a word/dword port write.
                let port = self.fetch(1) as u16;
                let v = self.r[0] & Self::mask(size);
                self.port_out_wide(port, size, v);
            }
            0xed => {
                // IN eAX, dx — a word/dword port read.
                let port = (self.r[RDX] & 0xffff) as u16;
                let v = self.port_in_wide(port, size);
                self.store_rm(Rm::Reg(0), size, v);
            }
            0xef => {
                // OUT dx, eAX — a word/dword port write.
                let port = (self.r[RDX] & 0xffff) as u16;
                let v = self.r[0] & Self::mask(size);
                self.port_out_wide(port, size, v);
            }
            0xe8 => {
                let rel = self.fetch(4) as i32 as i64;
                let ret = self.rip;
                self.push(ret);
                self.rip = self.rip.wrapping_add(rel as u64);
            }
            0xe9 => {
                let rel = self.fetch(4) as i32 as i64;
                self.rip = self.rip.wrapping_add(rel as u64);
            }
            0xeb => {
                let rel = self.fetch(1) as i8 as i64;
                self.rip = self.rip.wrapping_add(rel as u64);
            }
            0xec => {
                let port = (self.r[2] & 0xffff) as u16;
                let v = self.port_in(port);
                self.store_rm(Rm::Reg(0), 1, u64::from(v));
            }
            0xee => {
                let port = (self.r[2] & 0xffff) as u16;
                let v = (self.r[0] & 0xff) as u8;
                self.port_out(port, v);
            }
            0xf4 => {
                // HLT: with interrupts enabled the CPU idles until the next
                // interrupt — fast-forward the platform timers so a tick is
                // delivered rather than busy-spinning a step at a time. With
                // interrupts masked it is a true stop (the guest power-off).
                if self.rflags & RFLAGS_IF == 0 {
                    if let Some(sys) = self.sys.as_mut() {
                        sys.halted = true;
                    }
                    return Err(Halt::Halted);
                }
                // Leave `rip` *past* the HLT — the architectural state a wakeup
                // interrupt resumes from. The interrupt that ends the halt pushes
                // this address, so `IRET` returns to the instruction after HLT
                // (e.g. the `cli; ret` tail of `default_idle`), letting the idle
                // loop re-check `need_resched` and run a task woken by the timer
                // IRQ. Resetting `rip` back onto HLT would make `IRET` re-enter the
                // halt forever, stranding the woken task — the NO_HZ idle deadlock.
                if self.stop_on_idle && !self.input_waiting() {
                    self.idle_hit = true;
                }
                // With the clocks held no time passes for the halt to wait
                // through: it returns at once, as a halt may, and the idle
                // loop comes round to it again.
                if !self.clock_held {
                    self.idle_until_interrupt();
                }
            }
            0xfe => {
                let (ext, rm) = self.modrm(rex);
                let a = self.load_rm(rm, 1);
                let sub = ext & 7 == 1;
                let r = if sub {
                    a.wrapping_sub(1)
                } else {
                    a.wrapping_add(1)
                };
                let cf = self.rflags & flag::CF;
                self.flags_arith(a, 1, r, 1, sub);
                self.rflags = (self.rflags & !flag::CF) | cf; // inc/dec preserve CF
                self.store_rm(rm, 1, r);
            }
            0xff => {
                let (ext, rm) = self.modrm(rex);
                match ext & 7 {
                    0 | 1 => {
                        let a = self.load_rm(rm, size);
                        let sub = ext & 7 == 1;
                        let r = if sub {
                            a.wrapping_sub(1)
                        } else {
                            a.wrapping_add(1)
                        };
                        let cf = self.rflags & flag::CF;
                        self.flags_arith(a, 1, r, size, sub);
                        self.rflags = (self.rflags & !flag::CF) | cf;
                        self.store_rm(rm, size, r);
                    }
                    2 => {
                        let t = self.load_rm(rm, 8);
                        let ret = self.rip;
                        self.push(ret);
                        self.rip = t;
                    }
                    4 => self.rip = self.load_rm(rm, 8),
                    6 => {
                        let v = self.load_rm(rm, 8);
                        self.push(v);
                    }
                    _ => return Err(Halt::Undefined(start)),
                }
            }
            0x0f => {
                let op2 = self.fetch_u8();
                match op2 {
                    0x80..=0x8f => {
                        let rel = self.fetch(4) as i32 as i64;
                        if self.cond(op2 - 0x80) {
                            self.rip = self.rip.wrapping_add(rel as u64);
                        }
                    }
                    0x90..=0x9f => {
                        let cc = op2 - 0x90;
                        let (_e, rm) = self.modrm(rex);
                        let v = u64::from(self.cond(cc));
                        self.store_rm(rm, 1, v);
                    }
                    0xb6 => {
                        let (reg, rm) = self.modrm(rex);
                        let v = self.load_rm(rm, 1);
                        self.store_rm(Rm::Reg(reg), size, v);
                    }
                    0xb7 => {
                        let (reg, rm) = self.modrm(rex);
                        let v = self.load_rm(rm, 2);
                        self.store_rm(Rm::Reg(reg), size, v);
                    }
                    0xbe => {
                        // MOVSX r, r/m8.
                        let (reg, rm) = self.modrm(rex);
                        let v = self.load_rm(rm, 1) as i8 as i64 as u64;
                        self.store_rm(Rm::Reg(reg), size, v & Self::mask(size));
                    }
                    0xbf => {
                        // MOVSX r, r/m16.
                        let (reg, rm) = self.modrm(rex);
                        let v = self.load_rm(rm, 2) as i16 as i64 as u64;
                        self.store_rm(Rm::Reg(reg), size, v & Self::mask(size));
                    }
                    0xaf => {
                        // IMUL r, r/m (signed two-operand).
                        let (reg, rm) = self.modrm(rex);
                        let a = i128::from(sign_extend(self.r[reg] & Self::mask(size), size));
                        let b = i128::from(sign_extend(self.load_rm(rm, size), size));
                        let full = a * b;
                        let r = full as u64;
                        self.store_rm(Rm::Reg(reg), size, r & Self::mask(size));
                        self.set_imul_flags(full, r, size);
                    }
                    0x20 => {
                        // MOV r64, CRn (mod is ignored — rm is a register).
                        let (cr_idx, rm) = self.modrm(rex);
                        if let Rm::Reg(g) = rm {
                            self.r[g] = self.cr(cr_idx);
                        }
                    }
                    0x22 => {
                        // MOV CRn, r64 — install paging (CR3), enable PG/PAE, etc.
                        let (cr_idx, rm) = self.modrm(rex);
                        if let Rm::Reg(g) = rm {
                            let v = self.r[g];
                            self.set_cr(cr_idx, v);
                        }
                    }
                    0x21 => {
                        // MOV r64, DRn — read a debug register (cpu_init reads DR6/DR7).
                        let (dr_idx, rm) = self.modrm(rex);
                        if let Rm::Reg(g) = rm {
                            self.r[g] = self.dr[dr_idx & 7];
                        }
                    }
                    0x23 => {
                        // MOV DRn, r64 — write a debug register (cpu_init clears them).
                        let (dr_idx, rm) = self.modrm(rex);
                        if let Rm::Reg(g) = rm {
                            self.dr[dr_idx & 7] = self.r[g];
                        }
                    }
                    0x30 => {
                        // WRMSR: MSR[ecx] = edx:eax.
                        let ecx = (self.r[RCX] & 0xffff_ffff) as u32;
                        let val = ((self.r[RDX] & 0xffff_ffff) << 32) | (self.r[RAX] & 0xffff_ffff);
                        self.wrmsr(ecx, val);
                    }
                    0x32 => {
                        // RDMSR: edx:eax = MSR[ecx].
                        let ecx = (self.r[RCX] & 0xffff_ffff) as u32;
                        let val = self.rdmsr(ecx);
                        self.r[RAX] = val & 0xffff_ffff;
                        self.r[RDX] = val >> 32;
                    }
                    0x05 => self.syscall_enter(),
                    0x07 => self.sysret(),
                    0x01 => self.group7(rex, start)?,
                    0x00 => {
                        // Group 6: LLDT(/2), LTR(/3), VERR/VERW — load the task
                        // register from the GDT descriptor `LTR` selects.
                        let (ext, rm) = self.modrm(rex);
                        let sel = self.load_rm(rm, 2);
                        if ext & 7 == 3 {
                            self.load_tr(sel as u16);
                        }
                    }
                    0xa2 => self.cpuid(),
                    0x31 => {
                        let tsc = self.read_tsc();
                        self.r[RAX] = tsc & 0xffff_ffff;
                        self.r[RDX] = tsc >> 32;
                    }
                    0x09 | 0x0d | 0x0e | 0x18..=0x1f | 0x77 => {
                        // WBINVD/PREFETCHW/FEMMS/NOP(prefetch/hint)/EMMS — no
                        // architectural effect the integer boot path observes.
                        // 0x0d (PREFETCHW — the kernel patches SLUB's prefetcht0 to it
                        // for the write-prefetch of the freelist) and 0x18..0x1f take a
                        // ModRM.
                        //
                        // 0F AE is NOT here. It was, as a no-op, which hid the real
                        // FXSAVE/FXRSTOR below: the kernel's context switch then saved
                        // and restored nothing, and one task's XMM registers were
                        // another's ("malloc(): unsorted double linked list corrupted",
                        // at whatever moment a preemption fell inside SSE code).
                        if matches!(op2, 0x0d | 0x18..=0x1f) {
                            let _ = self.modrm(rex);
                        }
                    }
                    0x0b => {
                        #[cfg(feature = "cc44-trace")]
                        {
                            use std::io::Write as _;
                            // Dump the bytes around the operands at a UD2 site
                            // (e.g. __text_poke's BUG() after a failed verify):
                            // rdi=dest, rsi=src, rdx=len.
                            let (dst, src, len) = (self.r[7], self.r[6], self.r[2]);
                            let mut dh = [0u8; 32];
                            let mut sh = [0u8; 32];
                            for i in 0..32u64 {
                                dh[i as usize] = self.rd_virt(dst.wrapping_add(i), 1) as u8;
                                sh[i as usize] = self.rd_virt(src.wrapping_add(i), 1) as u8;
                            }
                            let dpa = self.translate(dst);
                            let _ = writeln!(
                                std::io::stderr(),
                                "\n[cc44-trace] UD2 at {start:#x} rdi(dst)={dst:#x} -> pa={dpa:#x} \
                                 rsi(src)={src:#x} rdx(len)={len} cr3={:#x}\n  dst={dh:02x?}\n  src={sh:02x?}",
                                self.cr3,
                            );
                        }
                        // UD2 (`0F 0B`). On real x86-64 this raises `#UD`, which
                        // the kernel's `exc_invalid_op` → `handle_bug` decodes
                        // against `__bug_table`: a `WARN` prints and *resumes*
                        // (the handler advances past the `ud2`), a `BUG` panics.
                        // So vector `#UD` through the IDT (rip at the faulting
                        // `ud2`, a fault) rather than halting — the boot path hits
                        // `WARN`s (e.g. an initcall returning with IRQs off) that
                        // must be survivable. Only halt if no IDT is installed yet
                        // (the earliest boot, before the kernel's traps exist).
                        if self.sys.as_ref().is_some_and(|s| s.idtr.1 != 0) {
                            self.rip = start;
                            self.raise_exception(6, 0, false);
                            return Ok(());
                        }
                        return Err(Halt::Undefined(start)); // UD2, no handler yet
                    }
                    0x40..=0x4f => {
                        // CMOVcc r, r/m.
                        let cc = op2 - 0x40;
                        let (reg, rm) = self.modrm(rex);
                        let v = self.load_rm(rm, size);
                        // The destination is written either way: a false
                        // condition writes it back, which for a 32-bit
                        // operand clears the upper half (SDM Vol 1, 3.4.1.1).
                        let v = if self.cond(cc) {
                            v
                        } else {
                            self.r[reg] & Self::mask(size)
                        };
                        self.store_rm(Rm::Reg(reg), size, v);
                    }
                    0xa3 | 0xab | 0xb3 | 0xbb => {
                        // BT / BTS / BTR / BTC r/m, r.
                        let (reg, rm) = self.modrm(rex);
                        let bit = self.r[reg] & Self::mask(size);
                        self.bit_test(rm, size, bit, (op2 >> 3) & 3);
                    }
                    0xba => {
                        // Group 8: BT/BTS/BTR/BTC r/m, imm8.
                        let (ext, rm) = self.modrm(rex);
                        // An immediate offset is taken mod the operand width,
                        // for a memory operand too (SDM Vol 2, BT).
                        let bit = u64::from(self.fetch(1) as u8) % (u64::from(size) * 8);
                        self.bit_test(rm, size, bit, ((ext & 7).wrapping_sub(4) & 3) as u8);
                    }
                    0xb8 if rep == RepKind::Rep => {
                        // POPCNT r, r/m (F3 0F B8) — population count. ZF=(src==0);
                        // CF/OF/SF/AF/PF cleared.
                        let (reg, rm) = self.modrm(rex);
                        let v = self.load_rm(rm, size) & Self::mask(size);
                        self.store_rm(Rm::Reg(reg), size, u64::from(v.count_ones()));
                        self.set(flag::ZF, v == 0);
                        for f in [flag::CF, flag::OF, flag::SF, flag::AF, flag::PF] {
                            self.set(f, false);
                        }
                    }
                    0xbc => {
                        let (reg, rm) = self.modrm(rex);
                        let v = self.load_rm(rm, size) & Self::mask(size);
                        let bits = u32::from(size) * 8;
                        if rep == RepKind::Rep {
                            // TZCNT (F3 0F BC) — trailing zeros, = width if src==0.
                            let r = if v == 0 { bits } else { v.trailing_zeros() };
                            self.store_rm(Rm::Reg(reg), size, u64::from(r));
                            self.set(flag::CF, v == 0);
                            self.set(flag::ZF, r == 0);
                        } else {
                            // BSF r, r/m — index of the lowest set bit; ZF if zero.
                            self.set(flag::ZF, v == 0);
                            if v != 0 {
                                self.store_rm(Rm::Reg(reg), size, u64::from(v.trailing_zeros()));
                            }
                        }
                    }
                    0xbd => {
                        let (reg, rm) = self.modrm(rex);
                        let v = self.load_rm(rm, size) & Self::mask(size);
                        let bits = u32::from(size) * 8;
                        if rep == RepKind::Rep {
                            // LZCNT (F3 0F BD) — leading zeros within the width.
                            let r = if v == 0 {
                                bits
                            } else {
                                v.leading_zeros() - (64 - bits)
                            };
                            self.store_rm(Rm::Reg(reg), size, u64::from(r));
                            self.set(flag::CF, v == 0);
                            self.set(flag::ZF, r == 0);
                        } else {
                            // BSR r, r/m — index of the highest set bit.
                            self.set(flag::ZF, v == 0);
                            if v != 0 {
                                let idx = 63 - v.leading_zeros();
                                self.store_rm(Rm::Reg(reg), size, u64::from(idx));
                            }
                        }
                    }
                    0xb0 => self.cmpxchg(rex, 1),
                    0xb1 => self.cmpxchg(rex, size),
                    0xc0 => self.xadd(rex, 1),
                    0xc1 => self.xadd(rex, size),
                    0xa4 | 0xac => {
                        // SHLD/SHRD r/m, r, imm8.
                        let (reg, rm) = self.modrm(rex);
                        let cnt = self.fetch(1) as u8;
                        self.shld_shrd(rm, reg, size, cnt, op2 == 0xac);
                    }
                    0xa5 | 0xad => {
                        // SHLD/SHRD r/m, r, CL.
                        let (reg, rm) = self.modrm(rex);
                        let cnt = (self.r[RCX] & 0xff) as u8;
                        self.shld_shrd(rm, reg, size, cnt, op2 == 0xad);
                    }
                    0xc7 => {
                        // Group 9. Memory form (/1) = CMPXCHG8B/16B; the
                        // register forms /6, /7 (mod==3) are RDRAND/RDSEED —
                        // the core's hardware RNG (advertised via CPUID).
                        let (ext, rm) = self.modrm(rex);
                        match (ext & 7, rm) {
                            (6, Rm::Reg(g)) | (7, Rm::Reg(g)) => self.rdrand(g, size),
                            (1, _) => self.cmpxchg16b(rm, rex & 8 != 0),
                            _ => {}
                        }
                    }
                    0xc8..=0xcf => {
                        // BSWAP r32/r64 — reverse the operand's byte order (the
                        // kernel's RNG/entropy + endian helpers use it). The
                        // register is the low 3 opcode bits, REX.B-extended.
                        let g = (op2 as usize - 0xc8) | (((rex & 1) as usize) << 3);
                        let v = self.r[g] & Self::mask(size);
                        let swapped = if size == 8 {
                            v.swap_bytes()
                        } else {
                            u64::from((v as u32).swap_bytes())
                        };
                        self.store_rm(Rm::Reg(g), size, swapped);
                    }
                    // Everything else in the `0F` map is an SSE/SSE2 (or related)
                    // instruction — the x86-64 baseline vector ISA every stock glibc
                    // binary uses. Dispatch on the mandatory prefix (66/F3/F2/none).
                    other => self.sse_0f(other, rex, opsz, rep, start)?,
                }
            }
            0xcc => {
                // INT3 — the software breakpoint. The kernel's boot-time
                // self-test (`int3_selftest`) and the alternatives/kprobe machinery
                // execute a real `int3` and expect to vector through IDT[3]. `rip`
                // already points past the byte (the trap returns to the next insn).
                self.deliver_interrupt(3, 0, false);
            }
            0xcd => {
                // INT imm8 — software interrupt through IDT[imm8].
                let vec = self.fetch_u8();
                self.deliver_interrupt(vec, 0, false);
            }
            0x9b => {} // FWAIT/WAIT — no pending unmasked FP exception to service.
            // x87: the floating-point unit (x64_fpu.rs).
            0xd8..=0xdf => self.x87(op, rex),
            _ => return Err(Halt::Undefined(start)),
        }
        // A page fault latched while executing this instruction: discard its
        // partial effects (restore the pre-instruction registers, `rip = start`),
        // set `CR2`, and vector `#PF` so the kernel's early page-fault handler maps
        // the page; the instruction re-runs on return (the real long-mode boot's
        // demand-paging of boot data through `early_top_pgt`).
        if let Some(pf) = self.fault.take() {
            self.restore_snapshot(snap);
            if let Some(xmm) = snap_xmm {
                self.xmm = xmm;
            }
            self.rip = start;
            self.cr2 = pf.addr;
            self.raise_exception(VEC_PAGE_FAULT, pf.error, true);
        }
        Ok(())
    }

    /// Capture the architectural register state restored on a mid-instruction
    /// `#PF` (general registers, `rip`, `rflags`, segments, `cpl`). RAM and the
    /// device/`sys` state are not snapshotted (see [`Cpu::step`]).
    fn reg_snapshot(&self) -> RegSnapshot {
        RegSnapshot {
            r: self.r,
            rip: self.rip,
            rflags: self.rflags,
            seg: self.seg,
            cpl: self.cpl,
        }
    }

    /// Restore a [`RegSnapshot`] taken at the start of an instruction.
    fn restore_snapshot(&mut self, s: RegSnapshot) {
        self.r = s.r;
        self.rip = s.rip;
        self.rflags = s.rflags;
        self.seg = s.seg;
        self.cpl = s.cpl;
    }
}

/// The pre-instruction architectural state restored when a `#PF` is latched
/// mid-instruction, so the faulting instruction restarts cleanly after the
/// handler maps the page ([`Cpu::step`]).
#[derive(Clone, Copy)]
struct RegSnapshot {
    r: [u64; 16],
    rip: u64,
    rflags: u64,
    seg: [Seg; 6],
    cpl: u8,
}

// The guest-physical layout the 64-bit boot protocol uses (a low region below
// the kernel's 16 MiB load address, mirroring the firecracker/kvmtool loaders).
const ZERO_PAGE: u64 = 0x7000; // struct boot_params (the "zero page")
const CMDLINE_ADDR: u64 = 0x20000; // the kernel command line
                                   // ACPI tables in the e820-reserved 0xF0000 block (16-byte-aligned RSDP).
const RSDP_PHYS: u64 = 0x000F_0000;
const RSDT_PHYS: u64 = 0x000F_0040;
const MADT_PHYS: u64 = 0x000F_0080;
// The FADT, FACS and DSDT a machine gets when it describes its devices in ACPI
// (`describe_devices_in_acpi`), in the same reserved block; the FACS 64-byte aligned.
const FADT_PHYS: u64 = 0x000F_0100;
const FACS_PHYS: u64 = 0x000F_0240;
const DSDT_PHYS: u64 = 0x000F_0300;
/// The PM1a event block (status, enable: 2 + 2 bytes) and control block (2 bytes)
/// that FADT names. The machine is always in ACPI mode: the control block reads
/// `SCI_EN`, and nothing raises an SCI.
const PM1A_EVT_PORT: u16 = 0x600;
const PM1A_CNT_PORT: u16 = 0x604;
const LAPIC_BASE_PHYS: u32 = 0xFEE0_0000;
const IOAPIC_BASE_PHYS: u32 = 0xFEC0_0000;
const BOOT_GDT: u64 = 0x500; // the boot GDT (3 flat descriptors)
const BOOT_PML4: u64 = 0x9000; // the loader's identity page tables
const BOOT_PDPT: u64 = 0xa000;

impl Cpu {
    /// Boot a real, unmodified x86-64 Linux `vmlinux` ELF to userspace via the
    /// 64-bit Linux boot protocol (`#12`, the x86-64 realization of `CC-36`).
    /// `kernel` is the *uncompressed* ELF; the loader lays out its `PT_LOAD`
    /// segments at their physical addresses, builds `boot_params` (the zero page,
    /// with an e820 map + the command line), a flat GDT, and identity page tables,
    /// enables long mode, and enters `startup_64` with `rsi` = the zero page —
    /// no real-mode setup, no in-guest decompressor. Drive it with [`Cpu::run`].
    #[must_use]
    pub fn boot_linux(ram_bytes: usize, kernel: &[u8], cmdline: &str) -> Self {
        Self::boot_linux_inner(ram_bytes, kernel, cmdline, None)
    }

    /// Boot like [`Cpu::boot_linux_disk`] (or with no disk), and hand the kernel
    /// an **initramfs**: `initrd` is placed at the top of low RAM, page-aligned,
    /// and named in `boot_params` (`ramdisk_image` / `ramdisk_size`), as a boot
    /// loader does. This is how a distribution's own kernel boots: Alpine's
    /// `vmlinuz-virt` carries its disk and network drivers as modules in its
    /// initramfs, and its `/init` finds the root and switches to it.
    #[must_use]
    pub fn boot_linux_initrd(
        ram_bytes: usize,
        kernel: &[u8],
        initrd: &[u8],
        rootfs: Option<Vec<u8>>,
        cmdline: &str,
    ) -> Self {
        let disk = rootfs.map(super::VirtioBlk::new);
        Self::boot_linux_initrd_with(ram_bytes, kernel, initrd, disk, cmdline, None)
    }

    /// [`Cpu::boot_linux_initrd`] over a disk image the host keeps: the image
    /// is read once to name its 4 KiB blocks, and after that a block is read
    /// from it only when the guest reads it, so the machine's memory holds the
    /// names and what the guest wrote, not the image. It runs, snapshots and
    /// suspends exactly as the machine booted with the same bytes in a `Vec`.
    #[must_use]
    pub fn boot_linux_initrd_image(
        ram_bytes: usize,
        kernel: &[u8],
        initrd: &[u8],
        rootfs: Box<dyn super::DiskImage>,
        cmdline: &str,
    ) -> Self {
        let disk = Some(super::VirtioBlk::over_image(rootfs));
        Self::boot_linux_initrd_with(ram_bytes, kernel, initrd, disk, cmdline, None)
    }

    /// [`Cpu::boot_linux_initrd`], with a display: a bochs-display PCI device
    /// (0:1.0) whose framebuffer is the top `fb_bytes` of RAM below the device
    /// window (aligned to its size), kept out of the kernel's memory map.
    /// `fb_bytes` is a power of two from [`FB_DEFAULT`] (8 MiB, what `None`
    /// gives) to [`FB_MAX`]. Linux's `bochs` driver drives it;
    /// [`Cpu::display_mode`] and [`Cpu::framebuffer`] give a host what to show,
    /// and [`Cpu::set_display_preferred`] the mode its monitor prefers.
    ///
    /// # Panics
    ///
    /// When `fb_bytes` is not such a size ([`fb_size_ok`]).
    #[must_use]
    pub fn boot_linux_initrd_display(
        ram_bytes: usize,
        kernel: &[u8],
        initrd: &[u8],
        rootfs: Option<Vec<u8>>,
        cmdline: &str,
        fb_bytes: Option<usize>,
    ) -> Self {
        let disk = rootfs.map(super::VirtioBlk::new);
        Self::boot_linux_initrd_display_with(ram_bytes, kernel, initrd, disk, cmdline, fb_bytes)
    }

    /// [`Cpu::boot_linux_initrd_display`] over a disk image the host keeps, as
    /// [`Cpu::boot_linux_initrd_image`] boots one.
    ///
    /// # Panics
    ///
    /// When `fb_bytes` is not a framebuffer's size ([`fb_size_ok`]).
    #[must_use]
    pub fn boot_linux_initrd_display_image(
        ram_bytes: usize,
        kernel: &[u8],
        initrd: &[u8],
        rootfs: Box<dyn super::DiskImage>,
        cmdline: &str,
        fb_bytes: Option<usize>,
    ) -> Self {
        let disk = Some(super::VirtioBlk::over_image(rootfs));
        Self::boot_linux_initrd_display_with(ram_bytes, kernel, initrd, disk, cmdline, fb_bytes)
    }

    fn boot_linux_initrd_display_with(
        ram_bytes: usize,
        kernel: &[u8],
        initrd: &[u8],
        disk: Option<super::VirtioBlk>,
        cmdline: &str,
        fb_bytes: Option<usize>,
    ) -> Self {
        let fb_bytes = fb_bytes.unwrap_or(FB_DEFAULT);
        assert!(
            fb_size_ok(fb_bytes),
            "a display's framebuffer is a power of two from {FB_DEFAULT:#x} to {FB_MAX:#x}, not {fb_bytes:#x}"
        );
        // The keyboard and the tablet, told to the kernel as virtio-mmio devices.
        let cmdline = alloc::format!(
            "{cmdline} virtio_mmio.device=0x200@{:#x}:{} virtio_mmio.device=0x200@{:#x}:{}",
            INPUT_BASE[0],
            INPUT_IRQ[0],
            INPUT_BASE[1],
            INPUT_IRQ[1]
        );
        Self::boot_linux_initrd_with(ram_bytes, kernel, initrd, disk, &cmdline, Some(fb_bytes))
    }

    fn boot_linux_initrd_with(
        ram_bytes: usize,
        kernel: &[u8],
        initrd: &[u8],
        disk: Option<super::VirtioBlk>,
        cmdline: &str,
        display: Option<usize>,
    ) -> Self {
        let mut cpu = Self::boot_linux_at(ram_bytes, kernel, cmdline, disk, display);
        // The top of the RAM below the device window (and below a display's
        // framebuffer), less a page of slack.
        let top = cpu
            .sys()
            .display
            .as_ref()
            .map_or(VIRTIO_BLK_BASE, |d| d.fb_base);
        let low_end = (ram_bytes as u64).min(top) - 0x1000;
        let at = (low_end - initrd.len() as u64) & !0xfff;
        assert!(
            at >= 0x0400_0000,
            "an initramfs of {} bytes does not fit above the kernel in {ram_bytes} bytes of RAM",
            initrd.len()
        );
        cpu.ram[at as usize..at as usize + initrd.len()].copy_from_slice(initrd);
        let zp = ZERO_PAGE as usize;
        cpu.ram[zp + 0x218..zp + 0x21c].copy_from_slice(&(at as u32).to_le_bytes());
        cpu.ram[zp + 0x21c..zp + 0x220].copy_from_slice(&(initrd.len() as u32).to_le_bytes());
        cpu
    }

    /// Boot like [`Cpu::boot_linux`], additionally attaching a **`virtio-blk`
    /// root filesystem** (`CC-45`): `rootfs` is the assembled image taken as
    /// κ-addressed content into the κ-disk (`CC-7`); the guest mounts it over
    /// `/dev/vda`. The shared `devbus` services the device — the same κ-disk the
    /// other cores boot. Use a `cmdline` with `root=/dev/vda`.
    #[must_use]
    pub fn boot_linux_disk(
        ram_bytes: usize,
        kernel: &[u8],
        rootfs: Vec<u8>,
        cmdline: &str,
    ) -> Self {
        Self::boot_linux_inner(
            ram_bytes,
            kernel,
            cmdline,
            Some(super::VirtioBlk::new(rootfs)),
        )
    }

    /// Boot like [`Cpu::boot_linux_disk`], but page the κ-disk from a supplied
    /// [`KappaStore`](hologram_space::KappaStore) by **streaming**
    /// `sector_count` sectors from `read` (no full image in RAM) — the x86-64
    /// analogue of [`aarch64::Cpu::boot_linux_disk_streamed`](super::aarch64::Cpu::boot_linux_disk_streamed):
    /// the browser peer reads each sector from the OPFS rootfs into the OPFS-backed
    /// store, so a real amd64 image boots without ever materializing the whole
    /// `Vec` (the paged κ-disk, the same `KappaBacking` every core uses, `CC-7`).
    #[must_use]
    pub fn boot_linux_disk_streamed<R: FnMut(u64, &mut [u8])>(
        ram_bytes: usize,
        kernel: &[u8],
        cmdline: &str,
        store: alloc::boxed::Box<dyn hologram_space::KappaStore>,
        sector_count: u64,
        read: R,
    ) -> Self {
        let backing = super::KappaBacking::from_sectors(store, sector_count, read);
        Self::boot_linux_inner(
            ram_bytes,
            kernel,
            cmdline,
            Some(super::VirtioBlk::with_backing(backing)),
        )
    }

    /// Boot like [`Cpu::boot_linux_disk_streamed`], but page the κ-disk by its
    /// **occupancy** — the *build-capable* boot path (`CC-45`). The guest sees a
    /// `sector_count`-sector disk (declare it multi-GiB, room to compile in-guest),
    /// yet only the sectors `occupied` yields as `(index, bytes)` — the non-zero
    /// blocks the sparse assembler actually wrote — are indexed and paged. Boot
    /// setup is therefore **O(content), not O(disk)**: an 8 GiB disk holding a few
    /// hundred MiB boots as fast as its content, because the holes are skipped
    /// entirely (Laws L3/L4). Parametric in the image — any devcontainer / OCI
    /// rootfs of any declared size, the same `KappaBacking` every core uses.
    #[must_use]
    pub fn boot_linux_disk_occupancy<I: IntoIterator<Item = (u64, [u8; super::DISK_SECTOR])>>(
        ram_bytes: usize,
        kernel: &[u8],
        cmdline: &str,
        store: alloc::boxed::Box<dyn hologram_space::KappaStore>,
        sector_count: u64,
        occupied: I,
    ) -> Self {
        let backing = super::KappaBacking::from_occupancy(store, sector_count, occupied);
        Self::boot_linux_inner(
            ram_bytes,
            kernel,
            cmdline,
            Some(super::VirtioBlk::with_backing(backing)),
        )
    }

    /// Boot by occupancy from a **streamed** medium — the deployed browser path for
    /// an arbitrarily large devcontainer disk (`CC-45`). The κ-disk is declared at
    /// `sector_count` sectors but paged **O(content)**: only the `occupied_blocks`
    /// the sparse assembler wrote are read (each `sectors_per_block` sectors) through
    /// the `read` callback (the OPFS file), so a multi-GiB build-capable disk boots
    /// in proportion to its content, never reading the holes or holding the image.
    /// The streaming union of [`boot_linux_disk_streamed`](Self::boot_linux_disk_streamed)
    /// and [`boot_linux_disk_occupancy`](Self::boot_linux_disk_occupancy).
    #[allow(clippy::too_many_arguments)] // the κ-disk's full descriptor: store, geometry, occupancy, medium
    pub fn boot_linux_disk_occupancy_streamed<R: FnMut(u64, &mut [u8])>(
        ram_bytes: usize,
        kernel: &[u8],
        cmdline: &str,
        store: alloc::boxed::Box<dyn hologram_space::KappaStore>,
        sector_count: u64,
        occupied_blocks: &[u64],
        sectors_per_block: u64,
        read: R,
    ) -> Self {
        let backing = super::KappaBacking::from_occupancy_streamed(
            store,
            sector_count,
            occupied_blocks,
            sectors_per_block,
            read,
        );
        Self::boot_linux_inner(
            ram_bytes,
            kernel,
            cmdline,
            Some(super::VirtioBlk::with_backing(backing)),
        )
    }

    fn boot_linux_inner(
        ram_bytes: usize,
        kernel: &[u8],
        cmdline: &str,
        disk: Option<super::VirtioBlk>,
    ) -> Self {
        Self::boot_linux_at(ram_bytes, kernel, cmdline, disk, None)
    }

    fn boot_linux_at(
        ram_bytes: usize,
        kernel: &[u8],
        cmdline: &str,
        disk: Option<super::VirtioBlk>,
        display: Option<usize>,
    ) -> Self {
        // Validate the guest sizing up front so callers of the public
        // `boot_linux*` APIs get a clear message rather than a slice OOB / e820
        // underflow deep inside. The boot needs the legacy 1 MiB region plus room
        // for the NUL-terminated command line at CMDLINE_ADDR.
        let cl = cmdline.as_bytes();
        let cmdline_end = CMDLINE_ADDR as usize + cl.len() + 1;
        assert!(
            ram_bytes > 0x0010_0000 && ram_bytes >= cmdline_end,
            "boot_linux: ram_bytes={ram_bytes:#x} too small — need > 1 MiB and \
             ≥ {cmdline_end:#x} for the command line at {CMDLINE_ADDR:#x}",
        );

        let mut cpu = Cpu::new(ram_bytes);
        if let Some(fb_size) = display {
            // The framebuffer: the top `fb_size` of RAM below the device window,
            // aligned to its size as its BAR must be.
            let fb_size = fb_size as u64;
            let top = (ram_bytes as u64).min(VIRTIO_BLK_BASE);
            assert!(
                top > fb_size,
                "a {fb_size:#x}-byte framebuffer does not fit in {ram_bytes:#x} bytes of RAM"
            );
            let fb_base = (top - fb_size) & !(fb_size - 1);
            cpu.sys_mut().display = Some(Display::new(fb_base, fb_size));
            cpu.sys_mut().input = [Some(Input::new(false)), Some(Input::new(true))];
        }
        let entry = cpu.load_elf64(kernel);

        // The command line + the zero page (boot_params).
        cpu.ram[CMDLINE_ADDR as usize..CMDLINE_ADDR as usize + cl.len()].copy_from_slice(cl);
        cpu.ram[CMDLINE_ADDR as usize + cl.len()] = 0;
        cpu.build_boot_params(cmdline, ram_bytes as u64, disk.is_some());
        // ACPI RSDP/RSDT/MADT so Linux uses the I/O APIC (symmetric I/O mode).
        cpu.build_acpi_tables();

        // The boot GDT: a null descriptor, a 64-bit code segment (__BOOT_CS,
        // selector 0x10), and a flat data segment (__BOOT_DS, selector 0x18) —
        // the segments the 64-bit boot protocol requires.
        cpu.build_boot_gdt();

        // Identity page tables: a single PML4 → PDPT mapping the low 512 GiB via
        // 1 GiB pages, so the entered kernel (and the zero page / command line /
        // its own code at 16 MiB) is reachable until startup_64 installs its own.
        cpu.build_boot_paging();

        // Enter long mode: PAE + PG + EFER.LME/LMA, CS = the long-mode code
        // segment, the data segments flat, rsi = the zero page, rip = startup_64.
        cpu.cr3 = BOOT_PML4;
        cpu.cr4 = 1 << 5; // PAE
        cpu.efer = (1 << 8) | (1 << 10); // LME | LMA
        cpu.cr0 = (1 << 0) | (1 << 31); // PE | PG
        cpu.seg[SegId::Cs as usize] = Seg {
            selector: 0x10,
            base: 0,
            long: true,
        };
        for s in [SegId::Ds, SegId::Es, SegId::Ss, SegId::Fs, SegId::Gs] {
            cpu.seg[s as usize] = Seg {
                selector: 0x18,
                base: 0,
                long: false,
            };
        }
        cpu.sys_mut().gdtr = (BOOT_GDT, 0x17);
        cpu.r[RSI] = ZERO_PAGE;
        cpu.rip = entry;
        cpu.rflags = 0x2; // interrupts off, as on entry
        cpu.cpl = 0;
        cpu.sys_mut().virtio = disk;
        // Every devcontainer machine carries the shared virtio-9p workspace
        // (`CC-15` parity across the cores): the editor reads/writes it host-side
        // from the moment of boot, and the guest mounts it when the command line
        // declares the slot (`virtio_mmio.device=0x200@0xd0000200:10`). An
        // undeclared slot is simply never probed.
        cpu.attach_workspace(&[]);
        cpu
    }

    /// Load an ELF64 executable's `PT_LOAD` segments at their physical addresses
    /// (zeroing `bss` up to `p_memsz`) and return the entry point. The kernel's
    /// `vmlinux` is `ET_EXEC`; its segments load at the physical column of each
    /// program header.
    fn load_elf64(&mut self, elf: &[u8]) -> u64 {
        let rd16 = |o: usize| u16::from_le_bytes([elf[o], elf[o + 1]]);
        let rd32 = |o: usize| u32::from_le_bytes([elf[o], elf[o + 1], elf[o + 2], elf[o + 3]]);
        let rd64 = |o: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&elf[o..o + 8]);
            u64::from_le_bytes(b)
        };
        assert_eq!(&elf[0..4], b"\x7fELF", "vmlinux is an ELF");
        let entry = rd64(24);
        let phoff = rd64(32) as usize;
        let phentsize = rd16(54) as usize;
        let phnum = rd16(56) as usize;
        for i in 0..phnum {
            let ph = phoff + i * phentsize;
            if rd32(ph) != 1 {
                continue; // PT_LOAD only
            }
            let offset = rd64(ph + 8) as usize;
            let paddr = rd64(ph + 24);
            let filesz = rd64(ph + 32) as usize;
            let memsz = rd64(ph + 40) as usize;
            let dst = paddr as usize;
            let n = filesz.min(elf.len().saturating_sub(offset));
            // Fail fast on a malformed/oversized image rather than silently
            // skipping the segment (which would leave a partially-loaded kernel
            // that executes into undefined behavior). This is a public boot API.
            assert!(
                dst.checked_add(memsz)
                    .is_some_and(|end| end <= self.ram.len()),
                "load_elf64: PT_LOAD segment [{dst:#x}, {:#x}) does not fit in {} bytes \
                 of guest RAM — increase ram_bytes or check the kernel image",
                dst.saturating_add(memsz),
                self.ram.len(),
            );
            assert!(
                offset + n <= elf.len(),
                "load_elf64: PT_LOAD file range exceeds the image"
            );
            self.ram[dst..dst + n].copy_from_slice(&elf[offset..offset + n]);
            for b in &mut self.ram[dst + n..dst + memsz] {
                *b = 0;
            }
        }
        entry
    }

    /// Build the boot GDT in low RAM: null, `__BOOT_CS` (0x10, 64-bit code), and
    /// `__BOOT_DS` (0x18, flat data) — the descriptors the entered kernel runs on
    /// until it reloads its own with `LGDT`.
    fn build_boot_gdt(&mut self) {
        let put = |ram: &mut [u8], sel: u64, desc: u64| {
            ram[BOOT_GDT as usize + sel as usize..BOOT_GDT as usize + sel as usize + 8]
                .copy_from_slice(&desc.to_le_bytes());
        };
        put(&mut self.ram, 0x00, 0);
        // 64-bit code: present, ring 0, code, executable/readable, L=1 (long).
        put(&mut self.ram, 0x10, 0x00af_9b00_0000_ffff);
        // Flat data: present, ring 0, data, read/write.
        put(&mut self.ram, 0x18, 0x00cf_9300_0000_ffff);
    }

    /// Build identity page tables: one PML4 entry → one PDPT whose first 512
    /// entries are 1 GiB pages mapping the low 512 GiB linearly. Enough that the
    /// entered kernel, the zero page, the command line, and the kernel's own load
    /// region are all reachable until `startup_64` installs its own tables.
    fn build_boot_paging(&mut self) {
        // PML4[0] → PDPT.
        self.ram[BOOT_PML4 as usize..BOOT_PML4 as usize + 8]
            .copy_from_slice(&(BOOT_PDPT | 0x3).to_le_bytes());
        for i in 0..512u64 {
            // 1 GiB pages: present | rw | page-size (bit 7).
            let e = (i << 30) | 0x83;
            let off = BOOT_PDPT as usize + i as usize * 8;
            self.ram[off..off + 8].copy_from_slice(&e.to_le_bytes());
        }
    }

    /// Build `struct boot_params` (the zero page): the setup-header fields the
    /// 64-bit protocol requires (`type_of_loader`, `loadflags`, `cmd_line_ptr`,
    /// the heap/ramdisk fields) and an **e820 memory map** so the kernel discovers
    /// RAM, the MMIO/APIC holes, and reserved low memory.
    fn build_boot_params(&mut self, _cmdline: &str, ram_bytes: u64, _has_disk: bool) {
        // A display's framebuffer is RAM the kernel must not take for its own.
        let ram_bytes = self
            .sys()
            .display
            .as_ref()
            .map_or(ram_bytes, |d| d.fb_base.min(ram_bytes));
        let zp = ZERO_PAGE as usize;
        let put32 = |ram: &mut [u8], off: usize, v: u32| {
            ram[zp + off..zp + off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put16 = |ram: &mut [u8], off: usize, v: u16| {
            ram[zp + off..zp + off + 2].copy_from_slice(&v.to_le_bytes());
        };
        let put8 = |ram: &mut [u8], off: usize, v: u8| ram[zp + off] = v;
        // struct setup_header (within boot_params at 0x1f1). The boot-protocol
        // signature + version the kernel checks before honouring cmd_line_ptr.
        put8(&mut self.ram, 0x1f1, 0); // setup_sects (unused on the 64-bit entry)
                                       // "HdrS" header magic at 0x202; boot-protocol version 2.15 at 0x206.
        self.ram[zp + 0x202..zp + 0x206].copy_from_slice(b"HdrS");
        put16(&mut self.ram, 0x206, 0x020f);
        // type_of_loader (0x210): 0xFF = undefined/unknown loader (accepted).
        put8(&mut self.ram, 0x210, 0xff);
        // loadflags (0x211): LOADED_HIGH (bit0) | CAN_USE_HEAP (bit7).
        put8(&mut self.ram, 0x211, 0x81);
        // cmd_line_ptr (0x228) — the 32-bit physical address of the command line.
        put32(&mut self.ram, 0x228, CMDLINE_ADDR as u32);
        // cmdline_size (0x238) — the maximum command-line length.
        put32(&mut self.ram, 0x238, 0x800);
        // ramdisk_image / ramdisk_size (0x218 / 0x21c): none (initramfs embedded).
        put32(&mut self.ram, 0x218, 0);
        put32(&mut self.ram, 0x21c, 0);

        // The e820 map (boot_params.e820_entries at 0x1e8, e820_table at 0x2d0;
        // each entry is 20 bytes: u64 addr, u64 size, u32 type). type 1 = RAM,
        // type 2 = reserved.
        let mut entries: Vec<(u64, u64, u32)> = Vec::new();
        // Low RAM below the legacy 640 KiB / 1 MiB region: usable up to 0x9fc00,
        // reserved EBDA/BIOS to 1 MiB.
        entries.push((0x0000_0000, 0x0009_fc00, 1));
        entries.push((0x0009_fc00, 0x0000_0400, 2));
        entries.push((0x000f_0000, 0x0001_0000, 2));
        // Main RAM from 1 MiB up to the MMIO window (kept below 0xD000_0000).
        let main_end = ram_bytes.min(VIRTIO_BLK_BASE);
        // `saturating_sub`: `main_end ≥ 1 MiB` is guaranteed by the sizing assert
        // in `boot_linux_inner`, but stay underflow-safe regardless of caller.
        entries.push((0x0010_0000, main_end.saturating_sub(0x0010_0000), 1));
        // The virtio-mmio + APIC windows are reserved (not RAM).
        entries.push((VIRTIO_BLK_BASE, LAPIC_END - VIRTIO_BLK_BASE, 2));
        // Any RAM above 4 GiB (if sized that large) is usable.
        if ram_bytes > 0x1_0000_0000 {
            entries.push((0x1_0000_0000, ram_bytes - 0x1_0000_0000, 1));
        }
        let n = entries.len().min(128) as u8;
        self.ram[zp + 0x1e8] = n;
        for (i, (addr, size, ty)) in entries.iter().take(128).enumerate() {
            let off = zp + 0x2d0 + i * 20;
            self.ram[off..off + 8].copy_from_slice(&addr.to_le_bytes());
            self.ram[off + 8..off + 16].copy_from_slice(&size.to_le_bytes());
            self.ram[off + 16..off + 20].copy_from_slice(&ty.to_le_bytes());
        }
        // The RSDP physical address handed to the kernel via boot_params (0x070);
        // built by `build_acpi_tables`. Without it (no BIOS to scan) Linux finds no
        // MADT and falls back to virtual-wire/PIC mode.
        self.ram[zp + 0x070..zp + 0x078].copy_from_slice(&RSDP_PHYS.to_le_bytes());
    }

    /// Write the ACPI tables (RSDP → RSDT → MADT) into low reserved memory so Linux
    /// discovers the local + I/O APIC and takes the *symmetric I/O* interrupt path
    /// (the tickless LAPIC-timer regime), instead of legacy virtual-wire/PIC mode.
    /// The MADT advertises one enabled CPU, the I/O APIC at `0xFEC0_0000` with 24
    /// GSIs, and the ISA IRQ0→GSI2 source override (the PIT pin the kernel's
    /// `check_timer` expects). Tables live in the e820-reserved `0xF0000` block.
    fn build_acpi_tables(&mut self) {
        // 8-bit checksum: the byte that makes the sum of all `Length` bytes == 0.
        fn checksum(t: &[u8]) -> u8 {
            0u8.wrapping_sub(t.iter().fold(0u8, |a, &b| a.wrapping_add(b)))
        }
        const OEMID: &[u8; 6] = b"HOLOS\0";
        const OEM_TABLE: &[u8; 8] = b"HOLOSPCS";

        // Common 36-byte ACPI table header (signature, length back-filled, rev,
        // checksum back-filled, OEM fields). Returns the header bytes.
        let header = |sig: &[u8; 4], revision: u8| -> Vec<u8> {
            let mut h = Vec::new();
            h.extend_from_slice(sig);
            h.extend_from_slice(&0u32.to_le_bytes()); // length (back-filled)
            h.push(revision);
            h.push(0); // checksum (back-filled)
            h.extend_from_slice(OEMID);
            h.extend_from_slice(OEM_TABLE);
            h.extend_from_slice(&1u32.to_le_bytes()); // OEM revision
            h.extend_from_slice(&0u32.to_le_bytes()); // creator id
            h.extend_from_slice(&1u32.to_le_bytes()); // creator revision
            h
        };
        let finalize = |t: &mut Vec<u8>| {
            let len = t.len() as u32;
            t[4..8].copy_from_slice(&len.to_le_bytes());
            t[9] = 0;
            t[9] = checksum(t);
        };

        // ── MADT (APIC) ──────────────────────────────────────────────────────
        let mut madt = header(b"APIC", 4);
        madt.extend_from_slice(&LAPIC_BASE_PHYS.to_le_bytes()); // local APIC addr
        madt.extend_from_slice(&1u32.to_le_bytes()); // Flags: PCAT_COMPAT (8259 present)
                                                     // Type 0 — Processor Local APIC (UID 0, APIC ID 0, enabled).
        madt.extend_from_slice(&[0, 8, 0, 0]);
        madt.extend_from_slice(&1u32.to_le_bytes());
        // Type 1 — I/O APIC (ID 0, addr 0xFEC00000, GSI base 0).
        madt.extend_from_slice(&[1, 12, 0, 0]);
        madt.extend_from_slice(&IOAPIC_BASE_PHYS.to_le_bytes());
        madt.extend_from_slice(&0u32.to_le_bytes());
        // Type 2 — Interrupt Source Override: ISA IRQ0 → GSI 2, bus-conforming.
        madt.extend_from_slice(&[2, 10, 0, 0]);
        madt.extend_from_slice(&2u32.to_le_bytes());
        madt.extend_from_slice(&0u16.to_le_bytes());
        // Type 4 — Local APIC NMI: all CPUs (UID 0xFF), LINT1.
        madt.extend_from_slice(&[4, 6, 0xff, 0, 0, 1]);
        finalize(&mut madt);

        // ── RSDT (one entry → MADT) ──────────────────────────────────────────
        let mut rsdt = header(b"RSDT", 1);
        rsdt.extend_from_slice(&(MADT_PHYS as u32).to_le_bytes());
        finalize(&mut rsdt);

        // ── RSDP (ACPI 1.0, 20 bytes) ────────────────────────────────────────
        let mut rsdp = Vec::new();
        rsdp.extend_from_slice(b"RSD PTR ");
        rsdp.push(0); // checksum (back-filled)
        rsdp.extend_from_slice(OEMID);
        rsdp.push(0); // revision (ACPI 1.0)
        rsdp.extend_from_slice(&(RSDT_PHYS as u32).to_le_bytes());
        rsdp[8] = checksum(&rsdp);

        let write = |ram: &mut [u8], at: u64, bytes: &[u8]| {
            let a = at as usize;
            ram[a..a + bytes.len()].copy_from_slice(bytes);
        };
        write(&mut self.ram, RSDP_PHYS, &rsdp);
        write(&mut self.ram, RSDT_PHYS, &rsdt);
        write(&mut self.ram, MADT_PHYS, &madt);
    }

    /// Describe the machine's virtio-mmio devices in ACPI, as firmware does: a DSDT
    /// with one `LNRO0005` device (Linux's `virtio_mmio` ACPI match) per window, its
    /// registers and its interrupt, reached from a FADT the RSDT now lists beside the
    /// MADT. For a distribution's own kernel built without
    /// `CONFIG_VIRTIO_MMIO_CMDLINE_DEVICES` (Debian's, every flavour), which ignores
    /// `virtio_mmio.device=` and so would find no disk. Called once, after a
    /// `boot_linux*` and before the guest runs; a machine that is not asked keeps
    /// the RSDP → RSDT → MADT of `build_acpi_tables`, byte for byte.
    ///
    /// The FADT is a full (not hardware-reduced) one, so Linux keeps the PIT and
    /// the 8259 it calibrates against: SCI on IRQ 9 (never raised), `SMI_CMD` 0
    /// (always in ACPI mode), the PM1 blocks at `PM1A_EVT_PORT`/`PM1A_CNT_PORT`,
    /// no 8042 and no fixed power or sleep button. Its DSDT declares no PCI host
    /// bridge, so such a guest is booted with `pci=noacpi` to scan PCI as before.
    pub fn describe_devices_in_acpi(&mut self) {
        // The length of an AML PkgLength-prefixed body, its own bytes included.
        fn pkg_length(body: usize) -> Vec<u8> {
            if body + 1 < 0x40 {
                return alloc::vec![(body + 1) as u8];
            }
            let total = body + 2;
            assert!(
                total < 0x1000,
                "an AML package this large needs a longer PkgLength"
            );
            alloc::vec![0x40 | (total & 0xf) as u8, (total >> 4) as u8]
        }
        // Device(<name>) { _HID "LNRO0005", _UID, _CRS: its 512-byte register window
        // (Memory32Fixed, read-write) and its interrupt (edge, active high, as the
        // ISA-numbered GSIs these devices raise).
        fn device(name: &[u8; 4], uid: u8, base: u64, irq: u8) -> Vec<u8> {
            let mut crs = alloc::vec![0x86, 0x09, 0x00, 0x01];
            crs.extend_from_slice(&(base as u32).to_le_bytes());
            crs.extend_from_slice(&0x200u32.to_le_bytes());
            crs.extend_from_slice(&[0x89, 0x06, 0x00, 0x03, 0x01]);
            crs.extend_from_slice(&u32::from(irq).to_le_bytes());
            crs.extend_from_slice(&[0x79, 0x00]);
            let mut buffer = alloc::vec![0x0a, crs.len() as u8];
            buffer.extend_from_slice(&crs);
            let mut body = name.to_vec();
            body.extend_from_slice(b"\x08_HID\x0dLNRO0005\x00");
            body.extend_from_slice(b"\x08_UID\x0a");
            body.push(uid);
            body.extend_from_slice(b"\x08_CRS\x11");
            body.extend_from_slice(&pkg_length(buffer.len()));
            body.extend_from_slice(&buffer);
            let mut dev = alloc::vec![0x5b, 0x82];
            dev.extend_from_slice(&pkg_length(body.len()));
            dev.extend_from_slice(&body);
            dev
        }
        fn checksum(t: &[u8]) -> u8 {
            0u8.wrapping_sub(t.iter().fold(0u8, |a, &b| a.wrapping_add(b)))
        }
        let header = |sig: &[u8; 4], revision: u8| -> Vec<u8> {
            let mut h = Vec::new();
            h.extend_from_slice(sig);
            h.extend_from_slice(&0u32.to_le_bytes());
            h.push(revision);
            h.push(0);
            h.extend_from_slice(b"HOLOS\0");
            h.extend_from_slice(b"HOLOSPCS");
            h.extend_from_slice(&1u32.to_le_bytes());
            h.extend_from_slice(&0u32.to_le_bytes());
            h.extend_from_slice(&1u32.to_le_bytes());
            h
        };
        let finalize = |t: &mut Vec<u8>| {
            let len = t.len() as u32;
            t[4..8].copy_from_slice(&len.to_le_bytes());
            t[9] = 0;
            t[9] = checksum(t);
        };

        // ── DSDT: Scope(\_SB) { the devices } ───────────────────────────────
        let mut windows = alloc::vec![
            (*b"VBLK", VIRTIO_BLK_BASE, VIRTIO_BLK_IRQ),
            (*b"V9PF", VIRTIO_9P_BASE, VIRTIO_9P_IRQ),
            (*b"VNET", VIRTIO_NET_BASE, VIRTIO_NET_IRQ),
        ];
        if self.sys().display.is_some() {
            windows.push((*b"VKBD", INPUT_BASE[0], INPUT_IRQ[0]));
            windows.push((*b"VTAB", INPUT_BASE[1], INPUT_IRQ[1]));
        }
        let mut scope = b"\\_SB_".to_vec();
        for (uid, (name, base, irq)) in windows.iter().enumerate() {
            scope.extend_from_slice(&device(name, uid as u8, *base, *irq));
        }
        let mut dsdt = header(b"DSDT", 2);
        dsdt.push(0x10); // ScopeOp
        dsdt.extend_from_slice(&pkg_length(scope.len()));
        dsdt.extend_from_slice(&scope);
        finalize(&mut dsdt);

        // ── FACS (64 bytes, no checksum) ────────────────────────────────────
        let mut facs = alloc::vec![0u8; 64];
        facs[0..4].copy_from_slice(b"FACS");
        facs[4..8].copy_from_slice(&64u32.to_le_bytes());
        facs[32] = 2; // version

        // ── FADT (revision 6, 276 bytes) ────────────────────────────────────
        let mut fadt = header(b"FACP", 6);
        fadt.resize(276, 0);
        let put32 =
            |t: &mut Vec<u8>, at: usize, v: u32| t[at..at + 4].copy_from_slice(&v.to_le_bytes());
        let gas = |t: &mut Vec<u8>, at: usize, bits: u8, port: u16| {
            // Generic Address Structure: system I/O, `bits` wide, word access.
            t[at..at + 4].copy_from_slice(&[1, bits, 0, 2]);
            t[at + 4..at + 12].copy_from_slice(&u64::from(port).to_le_bytes());
        };
        put32(&mut fadt, 36, FACS_PHYS as u32); // FIRMWARE_CTRL
        put32(&mut fadt, 40, DSDT_PHYS as u32); // DSDT
        fadt[46..48].copy_from_slice(&9u16.to_le_bytes()); // SCI_INT
        put32(&mut fadt, 56, u32::from(PM1A_EVT_PORT)); // PM1a_EVT_BLK
        put32(&mut fadt, 64, u32::from(PM1A_CNT_PORT)); // PM1a_CNT_BLK
        fadt[88] = 4; // PM1_EVT_LEN
        fadt[89] = 2; // PM1_CNT_LEN
                      // IAPC_BOOT_ARCH (109) 0: no 8042, no legacy devices to probe.
                      // Flags: WBINVD, no fixed power button, no fixed sleep button.
        put32(&mut fadt, 112, (1 << 0) | (1 << 4) | (1 << 5));
        fadt[132..140].copy_from_slice(&FACS_PHYS.to_le_bytes()); // X_FIRMWARE_CTRL
        fadt[140..148].copy_from_slice(&DSDT_PHYS.to_le_bytes()); // X_DSDT
        gas(&mut fadt, 148, 32, PM1A_EVT_PORT); // X_PM1a_EVT_BLK
        gas(&mut fadt, 172, 16, PM1A_CNT_PORT); // X_PM1a_CNT_BLK
        finalize(&mut fadt);

        // ── RSDT: the MADT and the FADT ─────────────────────────────────────
        let mut rsdt = header(b"RSDT", 1);
        rsdt.extend_from_slice(&(MADT_PHYS as u32).to_le_bytes());
        rsdt.extend_from_slice(&(FADT_PHYS as u32).to_le_bytes());
        finalize(&mut rsdt);
        assert!(
            RSDT_PHYS + rsdt.len() as u64 <= MADT_PHYS,
            "the RSDT overruns the MADT"
        );
        assert!(
            FADT_PHYS + fadt.len() as u64 <= FACS_PHYS,
            "the FADT overruns the FACS"
        );
        assert!(
            DSDT_PHYS + dsdt.len() as u64 <= 0x0010_0000,
            "the DSDT overruns the reserved block"
        );

        for (at, bytes) in [
            (RSDT_PHYS, &rsdt),
            (FADT_PHYS, &fadt),
            (FACS_PHYS, &facs),
            (DSDT_PHYS, &dsdt),
        ] {
            let a = at as usize;
            self.ram[a..a + bytes.len()].copy_from_slice(bytes);
        }
    }

    // ── platform timers + interrupt delivery (the long-mode boot path; #12) ────

    /// Advance the architected timestamp counter and the platform timers one
    /// step; latch a timer interrupt (PIT IRQ 0 or the APIC-timer LVT vector)
    /// when one expires. The kernel calibrates against these and runs its
    /// periodic tick on them.
    ///
    /// The periodic IRQ sources (PIT channel-0, the APIC-timer LVT) count down
    /// every step *unconditionally* — the same model the riscv64 (`mtime`) and
    /// aarch64 (`counter`) cores use, where the timer advances regardless of the
    /// interrupt-acceptance state and only *delivery* of the latched interrupt is
    /// gated on `RFLAGS.IF`. The TSC and the channel-2 calibration one-shot
    /// advance at the same rate (one coherent time-base).
    fn sys_tick(&mut self) {
        let at_boundary = {
            let Some(sys) = self.sys.as_mut() else {
                return;
            };
            // The TSC advances every step (fine `sched_clock` resolution).
            sys.tsc = sys.tsc.wrapping_add(TSC_PER_STEP);
            // The PIT/APIC down-counters advance at ONE shared rate — once per
            // `TICK_DIV` steps. A single rate keeps the calibration reference (PIT
            // channel 2) and the tick sources (PIT channel 0, the APIC-timer) in
            // lockstep, so the LAPIC clockevent the kernel calibrates against the PIT
            // fires at exactly the rate the kernel expects — jiffies advance correctly
            // (no crawl). The period (`reload × TICK_DIV` steps) is far longer than the
            // handler (no storm) while channel 2 still expires inside
            // `quick_pit_calibrate`'s poll budget. One coherent time-base, like the
            // riscv64 (`mtime`) / aarch64 (`counter`) cores.
            sys.tdiv = sys.tdiv.wrapping_add(1);
            sys.tdiv % TICK_DIV == 0
        };
        if at_boundary {
            // The per-`TICK_DIV` PIT/APIC down-counter body.
            self.tick_down_counters();
        }
    }

    /// Advance the timers to the next armed deadline and latch its interrupt —
    /// called from `HLT` with interrupts enabled. The wake time is computed from
    /// the guest's *own* programmed timer counters (PIT channel-0, APIC-timer),
    /// so it scales to any guest/HZ with no fixed iteration cap — the same O(1)
    /// deadline-jump the riscv64 (`mtime = mtimecmp - 1`) and aarch64
    /// (`counter = deadline - 1`) WFI paths use. No loop, no arbitrary bound.
    fn idle_until_interrupt(&mut self) {
        let Some(sys) = self.sys.as_mut() else {
            return;
        };
        // Decrements remaining until each armed periodic source fires (each source
        // decrements once per `TICK_DIV` steps in `sys_tick`).
        let pit = (sys.pit.enabled && sys.pit.reload != 0).then(|| {
            u64::from(if sys.pit.counter == 0 {
                sys.pit.reload
            } else {
                sys.pit.counter
            })
        });
        // Fast-forward to the local-APIC timer's deadline only when it is armed
        // (current_count != 0) and will actually fire (LVT unmasked) — matching the
        // run-loop counter, which now runs whenever armed and stops after a one-shot
        // expiry until re-armed.
        let apic = (sys.lapic.enabled()
            && sys.lapic.current_count != 0
            && sys.lapic.lvt_timer & (1 << 16) == 0)
            .then(|| u64::from(sys.lapic.current_count));
        // No armed timer → nothing to fast-forward to; leave the CPU halted (the
        // run loop keeps pumping devices/network and an external IRQ still wakes
        // it), exactly as hardware idles until an interrupt.
        let Some(ticks) = [pit, apic].into_iter().flatten().min() else {
            return;
        };
        // Jump to the nearest deadline: `ticks` down-counter decrements =
        // `ticks × TICK_DIV` steps. Advance the (every-step) TSC and the divisor
        // phase by the step count; the down-counters advance by `ticks`. Then fire
        // the source(s) that reached the deadline and advance the rest.
        let steps = ticks.saturating_mul(TICK_DIV);
        sys.tsc = sys.tsc.wrapping_add(steps.saturating_mul(TSC_PER_STEP));
        sys.tdiv = sys.tdiv.wrapping_add(steps);
        if sys.pit.ch2_gate && !sys.pit.ch2_out && sys.pit.ch2_counter > 0 {
            if u64::from(sys.pit.ch2_counter) <= ticks {
                sys.pit.ch2_counter = 0;
                sys.pit.ch2_out = true;
            } else {
                sys.pit.ch2_counter -= ticks as u32;
            }
        }
        if let Some(pt) = pit {
            if pt == ticks {
                sys.raise_irq(0);
                if sys.pit.ch0_periodic {
                    sys.pit.counter = sys.pit.reload;
                } else {
                    sys.pit.counter = 0;
                    sys.pit.enabled = false;
                }
            } else {
                sys.pit.counter = (pt - ticks) as u32;
            }
        }
        if let Some(at) = apic {
            if at == ticks {
                sys.lapic.current_count = if sys.lapic.lvt_timer & (1 << 17) != 0 {
                    sys.lapic.initial_count
                } else {
                    0
                };
                sys.lapic.set_irr((sys.lapic.lvt_timer & 0xff) as u8);
            } else {
                sys.lapic.current_count = (at - ticks) as u32;
            }
        }
    }

    /// Deliver a pending external interrupt through the IDT if `RFLAGS.IF` is set
    /// and the kernel has installed an IDT. Returns `true` if an interrupt was
    /// taken (the caller then re-enters the run loop at the handler).
    fn take_pending_interrupt(&mut self) -> bool {
        if self.in_legacy() {
            return self.take_pending_legacy();
        }
        if self.rflags & RFLAGS_IF == 0 {
            return false;
        }
        let (vector, irq) = {
            let Some(sys) = self.sys.as_ref() else {
                return false;
            };
            if sys.idtr.1 == 0 {
                return false;
            }
            if let Some(v) = sys.lapic.deliverable() {
                (v, None)
            } else if let Some((irq, vec)) = sys.pic.pending() {
                (vec, Some(irq))
            } else {
                return false;
            }
        };
        // Acknowledge the source.
        if let Some(sys) = self.sys.as_mut() {
            if let Some(irq) = irq {
                sys.pic.ack(irq);
            } else {
                sys.lapic.take(vector);
            }
        }
        self.deliver_interrupt(vector, 0, false);
        true
    }

    /// Vector through the 64-bit IDT: push the interrupt frame (`SS,RSP,RFLAGS,
    /// CS,RIP`, and the error code for the faults that carry one), switch to the
    /// gate's stack on a ring change, clear `IF`, and jump to the handler.
    fn deliver_interrupt(&mut self, vector: u8, error: u64, has_error: bool) {
        self.int_counts[vector as usize] = self.int_counts[vector as usize].wrapping_add(1);
        let (idt_base, _) = self.sys().idtr;
        let desc = idt_base + u64::from(vector) * 16;
        let lo = self.rd_virt(desc, 8);
        let hi = self.rd_virt(desc + 8, 8);
        let off = (lo & 0xffff) | ((lo >> 32) & 0xffff_0000) | ((hi & 0xffff_ffff) << 32);
        let ist = (lo >> 32) & 0x7;
        // dev-only (`cc44-trace`): log CPU-exception vectors (< 32) as they vector
        // through the IDT — the fault type + faulting RIP + CR2 + target handler.
        // External IRQs (≥ 32) are omitted: they fire thousands of times per boot.
        #[cfg(feature = "cc44-trace")]
        if vector < 32 {
            use std::io::Write as _;
            let _ = writeln!(
                std::io::stderr(),
                "\n[cc44-trace] VECTOR={vector} err={error:#x} from rip={:#x} cr2={:#x} -> handler={off:#x} ist={ist} rsp={:#x} if={}",
                self.rip,
                self.cr2,
                self.r[RSP],
                self.rflags & RFLAGS_IF != 0,
            );
        }
        let old_cs = self.seg[SegId::Cs as usize].selector;
        let old_ss = self.seg[SegId::Ss as usize].selector;
        let old_rsp = self.r[RSP];
        let old_cpl = self.cpl;

        // A ring transition (CPL 3 → 0) loads RSP0 from the TSS; an IST index
        // selects an IST stack. For the kernel's own interrupts (CPL 0) the stack
        // is unchanged unless an IST is set.
        if old_cpl != 0 || ist != 0 {
            let rsp0 = self.tss_stack(ist);
            if rsp0 != 0 {
                self.r[RSP] = rsp0;
            }
            self.cpl = 0;
            self.seg[SegId::Cs as usize].selector = 0x10;
            self.seg[SegId::Cs as usize].long = true;
            self.seg[SegId::Ss as usize].selector = 0x18;
        }
        let rflags = self.rflags;
        self.push(u64::from(old_ss));
        self.push(old_rsp);
        self.push(rflags);
        self.push(u64::from(old_cs));
        self.push(self.rip);
        if has_error {
            self.push(error);
        }
        self.rflags &= !RFLAGS_IF; // an interrupt gate clears IF
        self.rip = off;
    }

    /// The kernel stack for a ring transition: `RSP0` (IST 0) or the indexed IST
    /// entry from the TSS the kernel loaded with `LTR`.
    fn tss_stack(&mut self, ist: u64) -> u64 {
        let base = self.sys().tr_base;
        if base == 0 {
            return 0;
        }
        if ist == 0 {
            self.rd_virt(base + 4, 8) // RSP0 at TSS offset 4
        } else {
            self.rd_virt(base + 0x24 + (ist - 1) * 8, 8) // IST1.. at offset 0x24
        }
    }

    /// Deliver a CPU exception (a fault/abort) through the IDT — `#GP`, `#PF`
    /// (with `CR2` already set), `#UD`, etc. Mirrors the AArch64 core taking an
    /// EL1 exception instead of halting the flat core.
    fn raise_exception(&mut self, vector: u8, error: u64, has_error: bool) {
        if self.sys.as_ref().is_some_and(|s| s.idtr.1 != 0) {
            self.deliver_interrupt(vector, error, has_error);
        }
    }

    // ── the instruction tail the boot path hits (#12) ──────────────────────────

    /// Execute a string instruction (`MOVS`/`STOS`/`LODS`/`SCAS`/`CMPS`) of
    /// element size `osz`, honouring a `REP`/`REPE`/`REPNE` prefix and the
    /// direction flag. `RSI`/`RDI` advance by ±`osz`; `RCX` counts the repeats.
    fn string_op(&mut self, kind: StringOp, osz: u8, rep: RepKind, start: u64) {
        let step: i64 = if self.rflags & RFLAGS_DF != 0 {
            -i64::from(osz)
        } else {
            i64::from(osz)
        };
        let mut count = if rep == RepKind::None { 1 } else { self.r[RCX] };
        // A `REP` is interruptible/restartable: the hardware checks for a pending
        // interrupt between iterations, leaving RCX/RSI/RDI at the partial position
        // with RIP on the prefix so it resumes. We bound the iterations executed per
        // `step()` and, if the count is not exhausted, rewind RIP to `start` so the
        // instruction re-executes — both yielding to interrupts/the run budget and
        // preventing a pathologically large RCX from wedging the emulator in one step.
        let budget: u64 = 1 << 16;
        let mut done: u64 = 0;
        while count != 0 {
            if rep != RepKind::None && done >= budget {
                self.r[RCX] = count;
                self.rip = start;
                return;
            }
            done += 1;
            match kind {
                StringOp::Movs => {
                    let v = self.rd(self.r[RSI], osz);
                    if self.fault.is_some() {
                        break;
                    }
                    self.wr(self.r[RDI], osz, v);
                    if self.fault.is_some() {
                        break;
                    }
                    self.r[RSI] = self.r[RSI].wrapping_add(step as u64);
                    self.r[RDI] = self.r[RDI].wrapping_add(step as u64);
                }
                StringOp::Stos => {
                    self.wr(self.r[RDI], osz, self.r[RAX] & Self::mask(osz));
                    if self.fault.is_some() {
                        break;
                    }
                    self.r[RDI] = self.r[RDI].wrapping_add(step as u64);
                }
                StringOp::Lods => {
                    let v = self.rd(self.r[RSI], osz);
                    if self.fault.is_some() {
                        break;
                    }
                    self.store_rm(Rm::Reg(RAX), osz, v);
                    self.r[RSI] = self.r[RSI].wrapping_add(step as u64);
                }
                StringOp::Scas => {
                    let a = self.r[RAX] & Self::mask(osz);
                    let b = self.rd(self.r[RDI], osz);
                    if self.fault.is_some() {
                        break;
                    }
                    let r = a.wrapping_sub(b);
                    self.flags_arith(a, b, r, osz, true);
                    self.r[RDI] = self.r[RDI].wrapping_add(step as u64);
                }
                StringOp::Cmps => {
                    let a = self.rd(self.r[RSI], osz);
                    if self.fault.is_some() {
                        break;
                    }
                    let b = self.rd(self.r[RDI], osz);
                    if self.fault.is_some() {
                        break;
                    }
                    let r = a.wrapping_sub(b);
                    self.flags_arith(a, b, r, osz, true);
                    self.r[RSI] = self.r[RSI].wrapping_add(step as u64);
                    self.r[RDI] = self.r[RDI].wrapping_add(step as u64);
                }
            }
            if rep != RepKind::None {
                count -= 1;
                self.r[RCX] = count;
                // REPE/REPNE on SCAS/CMPS also terminate on the ZF condition.
                if matches!(kind, StringOp::Scas | StringOp::Cmps) {
                    let zf = self.rflags & flag::ZF != 0;
                    if (rep == RepKind::Rep && !zf) || (rep == RepKind::Repne && zf) {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    /// Execute a shift/rotate (`ROL`/`ROR`/`RCL`/`RCR`/`SHL`/`SHR`/`SAR`) on a
    /// decoded operand, masking the count to 6 bits (5 for sub-64-bit) and setting
    /// the carry/zero/sign flags as the architecture defines.
    /// A shift whose masked count is zero changes no flag and no value, but a
    /// 32-bit register destination is still written, which clears its upper
    /// half (SDM Vol 1, 3.4.1.1).
    fn rewrite_dword(&mut self, rm: Rm, size: u8) {
        if let (4, Rm::Reg(i)) = (size, rm) {
            self.r[i] &= 0xffff_ffff;
        }
    }

    fn shift_rotate(&mut self, ext: u8, rm: Rm, size: u8, cnt: u8) {
        let bits = u32::from(size) * 8;
        let cnt = u32::from(cnt) & if size == 8 { 63 } else { 31 };
        if cnt == 0 {
            self.rewrite_dword(rm, size);
            return;
        }
        let m = Self::mask(size);
        let a = self.load_rm(rm, size) & m;
        let (res, cf) = match ext {
            0 => {
                // ROL — the count reduces mod the width (8/16-bit counts reach 31).
                let n = cnt % bits;
                let r = if n == 0 {
                    a
                } else {
                    ((a << n) | (a >> (bits - n))) & m
                };
                (r, r & 1)
            }
            1 => {
                // ROR — the count reduces mod the width.
                let n = cnt % bits;
                let r = if n == 0 {
                    a
                } else {
                    ((a >> n) | (a << (bits - n))) & m
                };
                (r, (r >> (bits - 1)) & 1)
            }
            4 | 6 => {
                // SHL / SAL — an 8/16-bit count can exceed the width; the last
                // bit out is then a zero.
                let r = (a << cnt) & m;
                (
                    r,
                    if cnt <= bits {
                        (a >> (bits - cnt)) & 1
                    } else {
                        0
                    },
                )
            }
            5 => {
                // SHR
                let r = a >> cnt;
                (r, (a >> (cnt - 1)) & 1)
            }
            7 => {
                // SAR (arithmetic)
                let sa = (a as i64) << (64 - bits) >> (64 - bits); // sign-extend
                let r = ((sa >> cnt) as u64) & m;
                // Past the width, every bit shifted out is the sign.
                (r, ((sa >> (cnt - 1)) as u64) & 1)
            }
            2 | 3 => {
                // RCL / RCR — a true rotate of `a` THROUGH CF, i.e. a (bits+1)-bit
                // rotation (the carry is the extra bit). The count reduces mod
                // (bits+1) (mod 9/17 for 8/16-bit; 32/64-bit counts are already < the
                // width from the 5/6-bit mask above). Used by multi-precision
                // carry propagation — the ROL/ROR approximation gave wrong results.
                let width = bits + 1;
                let n = match size {
                    1 => cnt % 9,
                    2 => cnt % 17,
                    _ => cnt % width,
                };
                if n == 0 {
                    (a, u64::from(self.rflags & flag::CF != 0))
                } else {
                    let cf_in = u128::from(self.rflags & flag::CF != 0);
                    let v = (cf_in << bits) | u128::from(a);
                    let fm = (1u128 << width) - 1;
                    let rot = if ext == 2 {
                        (v.wrapping_shl(n) | v.wrapping_shr(width - n)) & fm
                    } else {
                        (v.wrapping_shr(n) | v.wrapping_shl(width - n)) & fm
                    };
                    ((rot as u64) & m, u64::from((rot >> bits) & 1 != 0))
                }
            }
            _ => (a, 0),
        };
        self.store_rm(rm, size, res);
        self.set(flag::CF, cf != 0);
        if ext >= 4 {
            // The logical/arithmetic shifts update SF/ZF/PF.
            self.set(flag::ZF, res == 0);
            self.set(flag::SF, Self::sign(res, size));
            self.set(flag::PF, (res as u8).count_ones().is_multiple_of(2));
        }
        // OF is architecturally defined only for a 1-bit shift/rotate (undefined,
        // hence left unmodified, for counts > 1). It reflects whether the sign bit
        // changed: for SHL/RCL/ROL it is msb(result) XOR CF-out; for SHR it is the
        // original msb; for SAR it is 0; for ROR/RCR it is the XOR of the result's
        // top two bits.
        if cnt == 1 {
            let msb = Self::sign(res, size);
            let of = match ext {
                4 | 6 => msb ^ (cf != 0),                        // SHL/SAL
                5 => Self::sign(a, size),                        // SHR
                7 => false,                                      // SAR
                0 | 2 => msb ^ (cf != 0),                        // ROL / RCL
                1 | 3 => msb ^ (((res >> (bits - 2)) & 1) != 0), // ROR / RCR
                _ => false,
            };
            self.set(flag::OF, of);
        }
    }

    /// `SHLD`/`SHRD` — a double-precision shift of `dst` with bits shifted in from
    /// `src`.
    fn shld_shrd(&mut self, rm: Rm, reg: usize, size: u8, cnt: u8, right: bool) {
        let bits = u32::from(size) * 8;
        let cnt = u32::from(cnt) & if size == 8 { 63 } else { 31 };
        if cnt == 0 {
            self.rewrite_dword(rm, size);
            return;
        }
        let m = Self::mask(size);
        let dst = self.load_rm(rm, size) & m;
        let src = self.r[reg] & m;
        let res = if right {
            ((dst >> cnt) | (src << (bits - cnt))) & m
        } else {
            ((dst << cnt) | (src >> (bits - cnt))) & m
        };
        // CF = the last bit shifted out of `dst`.
        let cf = if right {
            (dst >> (cnt - 1)) & 1
        } else {
            (dst >> (bits - cnt)) & 1
        };
        self.store_rm(rm, size, res);
        self.set(flag::CF, cf != 0);
        self.set(flag::ZF, res == 0);
        self.set(flag::SF, Self::sign(res, size));
        self.set(flag::PF, (res as u8).count_ones().is_multiple_of(2));
        // OF (1-bit shifts only): set when the sign bit changed.
        if cnt == 1 {
            self.set(flag::OF, Self::sign(res, size) != Self::sign(dst, size));
        }
    }

    /// Group 3 (`0xf6`/`0xf7`): `TEST`/`NOT`/`NEG`/`MUL`/`IMUL`/`DIV`/`IDIV`.
    fn group3(&mut self, rex: u8, size: u8, start: u64) -> Result<(), Halt> {
        let (ext, rm) = self.modrm(rex);
        let m = Self::mask(size);
        match ext & 7 {
            0 | 1 => {
                // TEST r/m, imm. The immediate is fetched first so a RIP-relative
                // `rm` resolves against the instruction-end `rip`.
                let imm = if size == 1 {
                    self.fetch(1)
                } else {
                    self.fetch_imm_z(size)
                };
                let a = self.load_rm(rm, size);
                self.flags_logic(a & imm, size);
            }
            2 => {
                // NOT (no flags).
                let a = self.load_rm(rm, size);
                self.store_rm(rm, size, !a & m);
            }
            3 => {
                // NEG.
                let a = self.load_rm(rm, size) & m;
                let r = a.wrapping_neg() & m;
                self.flags_arith(0, a, r, size, true);
                self.set(flag::CF, a != 0);
                self.store_rm(rm, size, r);
            }
            4 => {
                // MUL (unsigned): rdx:rax = rax * r/m.
                let a = self.r[RAX] & m;
                let b = self.load_rm(rm, size) & m;
                let prod = u128::from(a) * u128::from(b);
                self.store_mul_result(prod, size);
            }
            5 => {
                // IMUL (signed): rdx:rax = rax * r/m.
                let a = sign_extend(self.r[RAX] & m, size) as i128;
                let b = sign_extend(self.load_rm(rm, size) & m, size) as i128;
                let prod = a * b;
                self.store_imul_result(prod, size);
            }
            6 => {
                // DIV (unsigned).
                let divisor = self.load_rm(rm, size) & m;
                if divisor == 0 {
                    self.raise_exception(0, 0, false); // #DE
                    return Ok(());
                }
                let dividend = self.dividend(size);
                let q = dividend / u128::from(divisor);
                let r = dividend % u128::from(divisor);
                // #DE on quotient overflow — the quotient must fit the operand width
                // (else AL/AX/EAX/RAX cannot hold it). The architecture faults here
                // exactly as for divide-by-zero.
                if q > u128::from(m) {
                    self.raise_exception(0, 0, false);
                    return Ok(());
                }
                self.store_div_result(q as u64, r as u64, size);
            }
            7 => {
                // IDIV (signed).
                let divisor = sign_extend(self.load_rm(rm, size) & m, size);
                if divisor == 0 {
                    self.raise_exception(0, 0, false);
                    return Ok(());
                }
                let dividend = self.dividend_signed(size);
                let q = dividend / i128::from(divisor);
                let r = dividend % i128::from(divisor);
                // #DE on signed quotient overflow (includes INT_MIN / -1): the
                // quotient must fit `[-2^(n-1), 2^(n-1)-1]`.
                let bits = u32::from(size) * 8;
                let lo = -(1i128 << (bits - 1));
                let hi = (1i128 << (bits - 1)) - 1;
                if q < lo || q > hi {
                    self.raise_exception(0, 0, false);
                    return Ok(());
                }
                self.store_div_result(q as u64, r as u64, size);
            }
            _ => return Err(Halt::Undefined(start)),
        }
        Ok(())
    }

    fn store_mul_result(&mut self, prod: u128, size: u8) {
        let m = Self::mask(size);
        if size == 1 {
            self.r[RAX] = (self.r[RAX] & !0xffff) | (prod as u64 & 0xffff);
        } else {
            self.store_rm(Rm::Reg(RAX), size, prod as u64 & m);
            self.store_rm(
                Rm::Reg(RDX),
                size,
                (prod >> (u32::from(size) * 8)) as u64 & m,
            );
        }
        let hi = prod >> (u32::from(size) * 8);
        let overflow = hi != 0;
        self.set(flag::CF, overflow);
        self.set(flag::OF, overflow);
    }

    /// One-operand `IMUL` (`RDX:RAX = RAX * r/m`, signed). CF=OF=1 iff the full
    /// signed product does not fit the low operand width (i.e. the high half is not
    /// merely the sign extension of the low half) — unlike unsigned `MUL`, which
    /// keys overflow on a non-zero high half.
    fn store_imul_result(&mut self, prod: i128, size: u8) {
        let m = Self::mask(size);
        let bits = u32::from(size) * 8;
        let pu = prod as u128;
        if size == 1 {
            self.r[RAX] = (self.r[RAX] & !0xffff) | (pu as u64 & 0xffff);
        } else {
            self.store_rm(Rm::Reg(RAX), size, pu as u64 & m);
            self.store_rm(Rm::Reg(RDX), size, (pu >> bits) as u64 & m);
        }
        let overflow = i128::from(sign_extend(pu as u64 & m, size)) != prod;
        self.set(flag::CF, overflow);
        self.set(flag::OF, overflow);
    }

    /// CF=OF for the two/three-operand `IMUL` forms: set iff the truncated result
    /// (`result`, the low operand-width bits stored back) differs from the full
    /// signed product `full` — i.e. the product overflowed the destination. The
    /// other arithmetic flags are architecturally undefined and left unchanged.
    fn set_imul_flags(&mut self, full: i128, result: u64, size: u8) {
        let overflow = i128::from(sign_extend(result & Self::mask(size), size)) != full;
        self.set(flag::CF, overflow);
        self.set(flag::OF, overflow);
    }

    fn dividend(&self, size: u8) -> u128 {
        let m = Self::mask(size);
        if size == 1 {
            u128::from(self.r[RAX] & 0xffff)
        } else {
            (u128::from(self.r[RDX] & m) << (u32::from(size) * 8)) | u128::from(self.r[RAX] & m)
        }
    }

    fn dividend_signed(&self, size: u8) -> i128 {
        if size == 1 {
            i128::from(self.r[RAX] as i16)
        } else {
            let m = Self::mask(size);
            let hi = sign_extend(self.r[RDX] & m, size) as i128;
            let lo = (self.r[RAX] & m) as i128;
            (hi << (u32::from(size) * 8)) | lo
        }
    }

    fn store_div_result(&mut self, q: u64, r: u64, size: u8) {
        if size == 1 {
            self.r[RAX] = (self.r[RAX] & !0xffff) | (q & 0xff) | ((r & 0xff) << 8);
        } else {
            self.store_rm(Rm::Reg(RAX), size, q & Self::mask(size));
            self.store_rm(Rm::Reg(RDX), size, r & Self::mask(size));
        }
    }

    /// `BT`/`BTS`/`BTR`/`BTC` — test (and optionally set/reset/complement) bit
    /// `bit` of the operand; the prior bit value goes to `CF`. `op` selects the
    /// variant (0=BT, 1=BTS, 2=BTR, 3=BTC).
    fn bit_test(&mut self, rm: Rm, size: u8, bit: u64, op: u8) {
        let nbits = u64::from(size) * 8;
        // For a memory operand the bit index addresses beyond the operand; for a
        // register it wraps to the operand width.
        match rm {
            Rm::Reg(_) => {
                let b = bit % nbits;
                let v = self.load_rm(rm, size);
                self.set(flag::CF, (v >> b) & 1 != 0);
                let nv = match op {
                    1 => v | (1 << b),
                    2 => v & !(1 << b),
                    3 => v ^ (1 << b),
                    _ => v,
                };
                if op != 0 {
                    self.store_rm(rm, size, nv);
                }
            }
            _ => {
                let base = self.rm_addr(rm).unwrap();
                // A register offset is signed: a negative one addresses bytes
                // below the operand.
                let shift = 64 - u32::from(size) * 8;
                let offset = ((bit << shift) as i64) >> shift;
                let byte = base.wrapping_add((offset >> 3) as u64);
                let b = (offset & 7) as u64;
                let v = self.rd(byte, 1);
                self.set(flag::CF, (v >> b) & 1 != 0);
                let nv = match op {
                    1 => v | (1 << b),
                    2 => v & !(1 << b),
                    3 => v ^ (1 << b),
                    _ => v,
                };
                if op != 0 {
                    self.wr(byte, 1, nv);
                }
            }
        }
    }

    /// `CMPXCHG`: compare `RAX` with the destination; if equal, store the source,
    /// else load the destination into `RAX`. Sets `ZF` on success.
    fn cmpxchg(&mut self, rex: u8, size: u8) {
        let (reg, rm) = self.modrm(rex);
        let dst = self.load_rm(rm, size) & Self::mask(size);
        let acc = self.r[RAX] & Self::mask(size);
        let r = acc.wrapping_sub(dst);
        self.flags_arith(acc, dst, r, size, true);
        if acc == dst {
            let src = if size == 1 {
                self.reg8(reg)
            } else {
                self.r[reg] & Self::mask(size)
            };
            self.store_rm(rm, size, src);
        } else {
            self.store_rm(Rm::Reg(RAX), size, dst);
        }
    }

    /// `CMPXCHG8B`/`CMPXCHG16B`: compare `EDX:EAX`/`RDX:RAX` with the 8/16-byte
    /// destination; swap in `ECX:EBX`/`RCX:RBX` on a match. Sets `ZF`.
    fn cmpxchg16b(&mut self, rm: Rm, wide: bool) {
        let Some(addr) = self.rm_addr(rm) else {
            return;
        };
        if wide {
            let lo = self.rd(addr, 8);
            let hi = self.rd(addr + 8, 8);
            if lo == self.r[RAX] && hi == self.r[RDX] {
                self.wr(addr, 8, self.r[RBX]); // RBX:RCX swapped in (RBX = low)
                self.wr(addr + 8, 8, self.r[RCX]);
                self.set(flag::ZF, true);
            } else {
                self.r[RAX] = lo;
                self.r[RDX] = hi;
                self.set(flag::ZF, false);
            }
        } else {
            let lo = self.rd(addr, 4);
            let hi = self.rd(addr + 4, 4);
            if lo == (self.r[RAX] & 0xffff_ffff) && hi == (self.r[RDX] & 0xffff_ffff) {
                self.wr(addr, 4, self.r[RBX] & 0xffff_ffff); // ECX:EBX swapped in (EBX = low)
                self.wr(addr + 4, 4, self.r[RCX] & 0xffff_ffff);
                self.set(flag::ZF, true);
            } else {
                self.r[RAX] = lo;
                self.r[RDX] = hi;
                self.set(flag::ZF, false);
            }
        }
    }

    /// `RDRAND`/`RDSEED` (`0F C7 /6`, `/7`): write a fresh non-constant value to
    /// the destination register (size per the operand) and report success
    /// (`CF=1`, other arithmetic flags cleared). A deterministic SplitMix64
    /// stream, perturbed by the TSC, suffices for a boot witness — it only has
    /// to vary so the kernel's crng accepts hardware entropy instead of
    /// spinning on jitterentropy.
    fn rdrand(&mut self, reg: usize, size: u8) {
        let s = self.sys_mut();
        s.rng = s.rng.wrapping_add(0x9e37_79b9_7f4a_7c15 ^ s.tsc);
        let mut z = s.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // 16-bit RDRAND zero-extends like an 8/16-bit GPR write; 32/64-bit
        // follow the usual write semantics (store_rm masks per `size`).
        self.store_rm(Rm::Reg(reg), size, z);
        self.set(flag::CF, true);
        self.set(flag::OF, false);
        self.set(flag::SF, false);
        self.set(flag::ZF, false);
        self.set(flag::PF, false);
        // AF (bit 4) — not in the `flag` module; clear it directly.
        self.rflags &= !(1u64 << 4);
    }

    /// The architected timestamp counter as `RDTSC`/`RDTSCP` observe it: the
    /// monotonic platform `tsc`, advancing at the fixed calibrated rate
    /// (the TSC:PIT lockstep in `sys_tick`). Monotonic and jitter-free.
    fn read_tsc(&self) -> u64 {
        self.sys().tsc
    }

    /// `XADD`: exchange-and-add — the destination and source swap, then their sum
    /// is stored to the destination, setting the arithmetic flags.
    fn xadd(&mut self, rex: u8, size: u8) {
        let (reg, rm) = self.modrm(rex);
        let dst = self.load_rm(rm, size) & Self::mask(size);
        let src = if size == 1 {
            self.reg8(reg)
        } else {
            self.r[reg] & Self::mask(size)
        };
        let sum = dst.wrapping_add(src);
        self.flags_arith(dst, src, sum, size, false);
        self.store_rm(Rm::Reg(reg), size, dst);
        self.store_rm(rm, size, sum & Self::mask(size));
    }

    /// `CPUID` — report the minimal feature set the kernel's early boot checks
    /// require: long mode, the standard feature bits, and a vendor string.
    fn cpuid(&mut self) {
        let leaf = (self.r[RAX] & 0xffff_ffff) as u32;
        let (a, b, c, d): (u32, u32, u32, u32) = match leaf {
            0 => (0x10, 0x6874_7541, 0x444d_4163, 0x6974_6e65), // max leaf, "AuthenticAMD"
            1 => {
                // Family/model in EAX; EDX features: FPU,TSC,MSR,PAE,CX8,APIC,
                // SEP,MTRR,PGE,CMOV,PAT,PSE36,CLFSH,MMX,FXSR,SSE,SSE2.
                // ECX bit 30 = RDRAND — the core's hardware RNG (the kernel's
                // crng/jitterentropy path needs it to avoid spinning on the
                // deterministic TSC entropy source). ECX bit 17 = PCID, so the
                // kernel tags address spaces and `CR3` switches (its ASID reuse and
                // text_poke's poking-mm) need not flush the (software) TLB.
                //
                // EBX[15:8] = CLFLUSH line size in 8-byte units. The kernel computes
                // `x86_clflush_size = field * 8` and steps a range by it in
                // `clflush_cache_range` (cpa_flush / set_memory_*); a zero there makes
                // that loop never advance — an infinite hang. Report 8 (→ the 64-byte
                // line every x86-64 has). The CLFSH feature is advertised in EDX b19.
                (0x0000_0600, 0x0000_0800, (1 << 30) | (1 << 17), 0x078b_fbff)
            }
            // Leaf 7 sub-leaf 0: EBX bit 18 = RDSEED (the seeding RNG the kernel
            // pairs with RDRAND). EDX bit 29 = ARCH_CAPABILITIES — the core exposes
            // `IA32_ARCH_CAPABILITIES` (MSR 0x10A) so the kernel reads its truthful
            // security properties: this deterministic emulator has no speculative
            // execution, so it is immune to Meltdown/MDS/SSB/etc. and the kernel must
            // not enable the (costly, and here un-needed) PTI/MDS mitigations — which
            // also avoids the KPTI user-page-table W+X walk. Matches the qemu oracle,
            // whose boot likewise runs without PTI.
            7 => (0, 1 << 18, 0, 1 << 29),
            0x8000_0000 => (0x8000_0008, 0x6874_7541, 0x444d_4163, 0x6974_6e65),
            0x8000_0001 => {
                // EDX: SYSCALL (bit 11), NX (bit 20), Long Mode (bit 29), …
                (0, 0, 0x0000_0001, 0x2010_0800)
            }
            0x8000_0002..=0x8000_0004 => (0x6f6c_6f48, 0x6170_7373, 0x2d65_7363, 0x3436_7858),
            0x8000_0008 => (0x0000_3028, 0, 0, 0), // 48-bit virt, 40-bit phys
            _ => (0, 0, 0, 0),
        };
        self.r[RAX] = u64::from(a);
        self.r[RBX] = u64::from(b); // EBX — register index 3, NOT 1 (which is RCX)
        self.r[RCX] = u64::from(c);
        self.r[RDX] = u64::from(d);
    }

    /// Read a model-specific register the boot path uses.
    fn rdmsr(&self, ecx: u32) -> u64 {
        match ecx {
            MSR_EFER => self.efer,
            MSR_FS_BASE => self.seg[SegId::Fs as usize].base,
            MSR_GS_BASE => self.seg[SegId::Gs as usize].base,
            MSR_APIC_BASE => LAPIC_BASE | 0x900, // enabled, BSP
            // IA32_ARCH_CAPABILITIES — the core's truthful security posture. With no
            // speculative execution it is immune to the side-channel classes, so it
            // reports RDCL_NO (Meltdown), IBRS_ALL, SSB_NO, MDS_NO, IF_PSCHANGE_MC_NO,
            // TAA_NO, MMIO_STALE_DATA_NO, FB_CLEAR. RDCL_NO is what makes the kernel
            // skip PTI (and so the KPTI user-page-table W+X walk).
            MSR_IA32_ARCH_CAPABILITIES => {
                RDCL_NO | IBRS_ALL | SSB_NO | MDS_NO | IF_PSCHANGE_MC_NO | TAA_NO
            }
            _ => self.sys().msr.get(&ecx).copied().unwrap_or(0),
        }
    }

    /// Write a model-specific register, applying the architectural side effects
    /// (`EFER` long-mode bits, the `FS`/`GS` bases).
    fn wrmsr(&mut self, ecx: u32, val: u64) {
        match ecx {
            MSR_EFER => self.efer = val,
            MSR_FS_BASE => self.seg[SegId::Fs as usize].base = val,
            MSR_GS_BASE => self.seg[SegId::Gs as usize].base = val,
            _ => {
                self.sys_mut().msr.insert(ecx, val);
            }
        }
    }

    /// `SWAPGS` — exchange `GS.base` with the `KERNEL_GS_BASE` MSR (the kernel's
    /// per-CPU base swap on a ring transition).
    fn swapgs(&mut self) {
        let cur = self.seg[SegId::Gs as usize].base;
        let kern = self
            .sys()
            .msr
            .get(&MSR_KERNEL_GS_BASE)
            .copied()
            .unwrap_or(0);
        self.seg[SegId::Gs as usize].base = kern;
        self.sys_mut().msr.insert(MSR_KERNEL_GS_BASE, cur);
    }

    /// Group 7 (`0F 01`): `LGDT`/`LIDT`/`SGDT`/`SIDT`/`LMSW`/`SWAPGS`/`RDTSCP`.
    fn group7(&mut self, rex: u8, _start: u64) -> Result<(), Halt> {
        // Peek the ModRM to distinguish the memory forms (LGDT/LIDT, mod != 3)
        // from the register-encoded ones (SWAPGS = 0F 01 F8, etc.).
        let modrm = *self
            .ram
            .get(self.translate(self.rip) as usize)
            .unwrap_or(&0);
        let md = modrm >> 6;
        let ext = (modrm >> 3) & 7;
        if md == 3 {
            // Register forms keyed by the full ModRM byte.
            self.rip = self.rip.wrapping_add(1);
            match modrm {
                0xf8 => self.swapgs(),
                0xf9 => {
                    // RDTSCP — like RDTSC plus the CPU id in ECX.
                    let tsc = self.read_tsc();
                    self.r[RAX] = tsc & 0xffff_ffff;
                    self.r[RDX] = tsc >> 32;
                    self.r[RCX] = 0;
                }
                // CLAC / STAC — clear/set RFLAGS.AC (the SMAP override the kernel
                // wraps every deliberate user access in). Without these the kernel's
                // `copy_*_user`/`clear_user` (e.g. `padzero` zeroing a BSS tail
                // during `execve`) runs with AC=0, and its SMAP check faults the
                // supervisor access to the user page — killing the first userspace
                // binary. (`0F 01 CA` = CLAC, `0F 01 CB` = STAC.)
                0xca => self.rflags &= !RFLAGS_AC,
                0xcb => self.rflags |= RFLAGS_AC,
                _ => {} // MONITOR/MWAIT/etc. — no boot-path effect
            }
            return Ok(());
        }
        let (_e, rm) = self.modrm(rex);
        let addr = self.rm_addr(rm).unwrap_or(0);
        match ext {
            2 => {
                // LGDT: limit (u16) then base (u64).
                let limit = self.rd(addr, 2) as u16;
                let base = self.rd(addr + 2, 8);
                self.sys_mut().gdtr = (base, limit);
            }
            3 => {
                // LIDT.
                let limit = self.rd(addr, 2) as u16;
                let base = self.rd(addr + 2, 8);
                self.sys_mut().idtr = (base, limit);
            }
            0 => {
                // SGDT.
                let (base, limit) = self.sys().gdtr;
                self.wr(addr, 2, u64::from(limit));
                self.wr(addr + 2, 8, base);
            }
            1 => {
                // SIDT.
                let (base, limit) = self.sys().idtr;
                self.wr(addr, 2, u64::from(limit));
                self.wr(addr + 2, 8, base);
            }
            7 => {
                // INVLPG — invalidate the TLB entry for *this page only*. A precise
                // single-page invalidation (not a whole-PCID flush) keeps the rest of
                // the address space warm; the kernel issues INVLPG on every COW/unmap,
                // so over-flushing here cold-flushes the TLB constantly and makes a
                // fork+exec-heavy userspace boot ~80× slower. (Stale-permission
                // coherence is handled on the fault edge by `translate_acc`'s re-walk.)
                let page = addr & !0xfff;
                let set = (page >> 12) as usize & (TLB_SETS - 1);
                self.tlb[set].valid = false;
                self.jtlb_drop(set);
            }
            _ => {}
        }
        Ok(())
    }

    // ── SSE / SSE2 (the x86-64 baseline vector ISA) ──────────────────────────

    /// Read a 128-bit value from an SSE r/m operand — an `XMM` register or 16
    /// bytes of memory (little-endian: low qword first). A `#PF` on the memory
    /// form is latched and the instruction restarts (`reg_snapshot` includes the
    /// XMM file).
    fn xmm_load_rm(&mut self, rm: Rm) -> u128 {
        match rm {
            Rm::Reg(i) => self.xmm[i],
            _ => {
                let a = self.rm_addr(rm).unwrap_or(0);
                let lo = u128::from(self.rd(a, 8));
                let hi = u128::from(self.rd(a.wrapping_add(8), 8));
                lo | (hi << 64)
            }
        }
    }

    /// Write a 128-bit value to an SSE r/m operand (XMM register or 16 bytes).
    fn xmm_store_rm(&mut self, rm: Rm, val: u128) {
        match rm {
            Rm::Reg(i) => self.xmm[i] = val,
            _ => {
                let a = self.rm_addr(rm).unwrap_or(0);
                self.wr(a, 8, val as u64);
                self.wr(a.wrapping_add(8), 8, (val >> 64) as u64);
            }
        }
    }

    /// Read up to 64 bits from an SSE r/m operand's *low* lanes (an XMM register's
    /// low bits, or `size` bytes of memory) — for `MOVSS`/`MOVSD`/`MOVQ`/`MOVD`.
    fn xmm_load_rm_lo(&mut self, rm: Rm, size: u8) -> u64 {
        match rm {
            Rm::Reg(i) => (self.xmm[i] as u64) & Self::mask(size),
            _ => {
                let a = self.rm_addr(rm).unwrap_or(0);
                self.rd(a, size)
            }
        }
    }

    /// Execute an SSE/SSE2 instruction `0F <op2>` whose mandatory prefix is given
    /// by (`p66` = `66`, the `rep` kind = `F3`/`F2`, or none). These are the
    /// integer + data-movement vector instructions a stock `linux-amd64` glibc
    /// binary uses (its IFUNC string/memory routines, and `movd`/`movq`/`movdqa`
    /// from process startup). The XMM register file is [`Cpu::xmm`]. Returns
    /// [`Halt::Undefined`] for an opcode not modelled.
    #[allow(clippy::too_many_lines)]
    fn sse_0f(
        &mut self,
        op2: u8,
        rex: u8,
        p66: bool,
        rep: RepKind,
        start: u64,
    ) -> Result<(), Halt> {
        let f3 = rep == RepKind::Rep;
        let f2 = rep == RepKind::Repne;
        match op2 {
            // Multi-byte NOP / PREFETCH*/HINT_NOP (0F 18..0F 1F): consume the ModRM.
            0x18..=0x1f => {
                let _ = self.modrm(rex);
            }
            // Group 15 (0F AE): LFENCE/MFENCE/SFENCE (register form, no-ops on this
            // in-order core), and the memory forms FXSAVE/FXRSTOR/LDMXCSR/STMXCSR.
            0xae => {
                let modrm_peek = *self
                    .ram
                    .get(self.translate(self.rip) as usize)
                    .unwrap_or(&0);
                if modrm_peek >> 6 == 3 {
                    let _ = self.modrm(rex); // fence (register form) — no-op
                } else {
                    let (ext, rm) = self.modrm(rex);
                    let addr = self.rm_addr(rm).unwrap_or(0);
                    match ext & 7 {
                        0 => {
                            // FXSAVE — write the 512-byte FPU/SSE save area. We model
                            // the SSE state (16 XMM + MXCSR); the x87 region is a sane
                            // default (this guest's userspace is SSE, not x87). Saving
                            // the XMM state is REQUIRED: the kernel FXSAVE/FXRSTORs it
                            // around a context switch, so without it a preempted SSE
                            // task's XMM registers are silently corrupted.
                            self.fxsave_x87(addr);
                            self.wr(addr + 24, 8, 0xffff_0000_0000_1f80); // MXCSR|MASK
                            for i in 0..16u64 {
                                let x = self.xmm[i as usize];
                                self.wr(addr + 160 + i * 16, 8, x as u64);
                                self.wr(addr + 168 + i * 16, 8, (x >> 64) as u64);
                            }
                        }
                        1 => {
                            // FXRSTOR — reload the x87 unit and the 16 XMM registers.
                            self.fxrstor_x87(addr);
                            for i in 0..16u64 {
                                let lo = self.rd(addr + 160 + i * 16, 8);
                                let hi = self.rd(addr + 168 + i * 16, 8);
                                self.xmm[i as usize] = u128::from(lo) | (u128::from(hi) << 64);
                            }
                        }
                        2 => {} // LDMXCSR — accepted (a fixed default MXCSR is modelled)
                        3 => self.xmm_store_lo32(rm, 0x1f80), // STMXCSR
                        _ => {} // fences (memory form)
                    }
                }
            }
            0x77 => {} // EMMS — no MMX state to clear
            // MOVUPS/MOVUPD/MOVSS/MOVSD — reg ← r/m.
            0x10 => {
                let (reg, rm) = self.modrm(rex);
                if f3 {
                    // MOVSS: reg←mem zero-extends to 128; reg←reg keeps [127:32].
                    let v = self.xmm_load_rm_lo(rm, 4);
                    self.xmm[reg] = if matches!(rm, Rm::Reg(_)) {
                        (self.xmm[reg] & !0xffff_ffff) | u128::from(v)
                    } else {
                        u128::from(v)
                    };
                } else if f2 {
                    let v = self.xmm_load_rm_lo(rm, 8);
                    self.xmm[reg] = if matches!(rm, Rm::Reg(_)) {
                        (self.xmm[reg] & !u128::from(u64::MAX)) | u128::from(v)
                    } else {
                        u128::from(v)
                    };
                } else {
                    self.xmm[reg] = self.xmm_load_rm(rm); // MOVUPS/MOVUPD
                }
            }
            // store form — r/m ← reg.
            0x11 => {
                let (reg, rm) = self.modrm(rex);
                if f3 {
                    self.xmm_store_lo(rm, self.xmm[reg] as u64, 4);
                } else if f2 {
                    self.xmm_store_lo(rm, self.xmm[reg] as u64, 8);
                } else {
                    self.xmm_store_rm(rm, self.xmm[reg]);
                }
            }
            // MOVLPS/MOVLPD (m64→low) or MOVHLPS (reg: src high→dst low).
            0x12 => {
                let (reg, rm) = self.modrm(rex);
                let lo = if matches!(rm, Rm::Reg(_)) {
                    (self.xmm_load_rm(rm) >> 64) as u64 // MOVHLPS
                } else {
                    self.xmm_load_rm_lo(rm, 8) // MOVLPS/MOVLPD
                };
                self.xmm[reg] = (self.xmm[reg] & !u128::from(u64::MAX)) | u128::from(lo);
            }
            0x13 => {
                let (reg, rm) = self.modrm(rex); // MOVLPS store low64
                self.xmm_store_lo(rm, self.xmm[reg] as u64, 8);
            }
            // MOVHPS/MOVHPD (m64→high) or MOVLHPS (reg: src low→dst high).
            0x16 => {
                let (reg, rm) = self.modrm(rex);
                let hi = if matches!(rm, Rm::Reg(_)) {
                    self.xmm_load_rm(rm) as u64 // MOVLHPS
                } else {
                    self.xmm_load_rm_lo(rm, 8) // MOVHPS/MOVHPD
                };
                self.xmm[reg] = (self.xmm[reg] & u128::from(u64::MAX)) | (u128::from(hi) << 64);
            }
            0x17 => {
                let (reg, rm) = self.modrm(rex); // MOVHPS store high64
                self.xmm_store_lo(rm, (self.xmm[reg] >> 64) as u64, 8);
            }
            0x14 => {
                let (reg, rm) = self.modrm(rex); // UNPCKLPS/PD
                let s = self.xmm_load_rm(rm);
                self.xmm[reg] = if p66 {
                    unpckl_qwords(self.xmm[reg], s)
                } else {
                    unpckl_dwords(self.xmm[reg], s)
                };
            }
            0x15 => {
                let (reg, rm) = self.modrm(rex); // UNPCKHPS/PD
                let s = self.xmm_load_rm(rm);
                self.xmm[reg] = if p66 {
                    unpckh_qwords(self.xmm[reg], s)
                } else {
                    unpckh_dwords(self.xmm[reg], s)
                };
            }
            // Packed-FLOAT bitwise logicals — 128-bit (the 66 prefix only selects the
            // PS/PD mnemonic; the result is identical). `xorps %xmm,%xmm` (register
            // zeroing) is pervasive in compiled code + glibc. The packed-INT forms
            // (PAND/PANDN/POR/PXOR, DB/DF/EB/EF) are handled by `sse_bin` below.
            //   54 ANDPS/ANDPD · 55 ANDNPS/ANDNPD · 56 ORPS/ORPD · 57 XORPS/XORPD
            0x54..=0x57 => {
                let (reg, rm) = self.modrm(rex);
                let a = self.xmm[reg];
                let b = self.xmm_load_rm(rm);
                self.xmm[reg] = match op2 {
                    0x54 => a & b,  // ANDPS
                    0x55 => !a & b, // ANDNPS — (NOT dst) AND src
                    0x56 => a | b,  // ORPS
                    _ => a ^ b,     // 0x57 XORPS
                };
            }
            // ── SSE/SSE2 scalar + packed floating point ─────────────────────────
            // Prefix selects the form: F2 = scalar double, F3 = scalar single, 66 =
            // packed double (2 lanes), none = packed single (4 lanes). gcc/cc1 and
            // glibc use these throughout; a real in-guest compile traps without them.
            //
            // CVTSI2SD/SS — integer r/m (32/64 by REX.W) → scalar float, low lane.
            0x2a => {
                let (reg, rm) = self.modrm(rex);
                let bits: u128 = if rex & 0x8 != 0 {
                    let i = self.load_rm(rm, 8) as i64;
                    if f3 {
                        u128::from((i as f32).to_bits())
                    } else {
                        u128::from((i as f64).to_bits())
                    }
                } else {
                    let i = self.load_rm(rm, 4) as u32 as i32;
                    if f3 {
                        u128::from((i as f32).to_bits())
                    } else {
                        u128::from((i as f64).to_bits())
                    }
                };
                if f3 {
                    self.xmm[reg] = (self.xmm[reg] & !0xffff_ffffu128) | bits;
                } else {
                    self.xmm[reg] = (self.xmm[reg] & !u128::from(u64::MAX)) | bits;
                }
            }
            // CVTTSD2SI/SS (truncate) · CVTSD2SI/SS (round) — scalar float → GPR int.
            0x2c | 0x2d => {
                let (reg, rm) = self.modrm(rex);
                let v = if f3 {
                    f64::from(f32::from_bits(self.xmm_load_rm_lo(rm, 4) as u32))
                } else {
                    f64::from_bits(self.xmm_load_rm_lo(rm, 8))
                };
                // libm (not the std f64 methods) so the core stays no_std — the same
                // float foundation the riscv/aarch64 FPU emulation uses. rint rounds
                // to nearest, ties-to-even (the default SSE rounding mode).
                let r = if op2 == 0x2c {
                    libm::trunc(v)
                } else {
                    libm::rint(v)
                };
                self.r[reg] = if rex & 0x8 != 0 {
                    r as i64 as u64
                } else {
                    (r as i32 as u64) & 0xffff_ffff
                };
            }
            // UCOMISD/SS · COMISD/SS — compare low lanes → EFLAGS (ZF/PF/CF).
            0x2e | 0x2f => {
                let (reg, rm) = self.modrm(rex);
                let (a, b) = if p66 {
                    (
                        f64::from_bits(self.xmm[reg] as u64),
                        f64::from_bits(self.xmm_load_rm_lo(rm, 8)),
                    )
                } else {
                    (
                        f64::from(f32::from_bits(self.xmm[reg] as u32)),
                        f64::from(f32::from_bits(self.xmm_load_rm_lo(rm, 4) as u32)),
                    )
                };
                self.set(flag::OF, false);
                self.set(flag::SF, false);
                self.set(flag::AF, false);
                let unordered = a.is_nan() || b.is_nan();
                self.set(flag::ZF, unordered || a == b);
                self.set(flag::PF, unordered);
                self.set(flag::CF, unordered || a < b);
            }
            // SQRT · ADD · MUL · SUB · MIN · DIV · MAX — scalar or packed.
            0x51 | 0x58 | 0x59 | 0x5c | 0x5d | 0x5e | 0x5f => {
                let (reg, rm) = self.modrm(rex);
                let f64op = |op: u8, a: f64, b: f64| -> f64 {
                    match op {
                        0x58 => a + b,
                        0x59 => a * b,
                        0x5c => a - b,
                        0x5e => a / b,
                        0x5d => {
                            if a < b {
                                a
                            } else {
                                b
                            }
                        }
                        0x5f => {
                            if a > b {
                                a
                            } else {
                                b
                            }
                        }
                        _ => libm::sqrt(b), // 0x51 SQRT — libm keeps the core no_std
                    }
                };
                let f32op = |op: u8, a: f32, b: f32| -> f32 {
                    match op {
                        0x58 => a + b,
                        0x59 => a * b,
                        0x5c => a - b,
                        0x5e => a / b,
                        0x5d => {
                            if a < b {
                                a
                            } else {
                                b
                            }
                        }
                        0x5f => {
                            if a > b {
                                a
                            } else {
                                b
                            }
                        }
                        _ => libm::sqrtf(b), // 0x51 SQRT (single)
                    }
                };
                let dst = self.xmm[reg];
                if f2 {
                    let b = f64::from_bits(self.xmm_load_rm_lo(rm, 8));
                    let r = f64op(op2, f64::from_bits(dst as u64), b);
                    self.xmm[reg] = (dst & !u128::from(u64::MAX)) | u128::from(r.to_bits());
                } else if f3 {
                    let b = f32::from_bits(self.xmm_load_rm_lo(rm, 4) as u32);
                    let r = f32op(op2, f32::from_bits(dst as u32), b);
                    self.xmm[reg] = (dst & !0xffff_ffffu128) | u128::from(r.to_bits());
                } else if p66 {
                    let src = self.xmm_load_rm(rm);
                    let mut out = 0u128;
                    for l in 0..2 {
                        let a = f64::from_bits((dst >> (l * 64)) as u64);
                        let b = f64::from_bits((src >> (l * 64)) as u64);
                        out |= u128::from(f64op(op2, a, b).to_bits()) << (l * 64);
                    }
                    self.xmm[reg] = out;
                } else {
                    let src = self.xmm_load_rm(rm);
                    let mut out = 0u128;
                    for l in 0..4 {
                        let a = f32::from_bits((dst >> (l * 32)) as u32);
                        let b = f32::from_bits((src >> (l * 32)) as u32);
                        out |= u128::from(f32op(op2, a, b).to_bits()) << (l * 32);
                    }
                    self.xmm[reg] = out;
                }
            }
            // CVTSS2SD/CVTSD2SS (scalar) · CVTPS2PD/CVTPD2PS (packed) — float precision.
            0x5a => {
                let (reg, rm) = self.modrm(rex);
                if f2 {
                    let v = f64::from_bits(self.xmm_load_rm_lo(rm, 8)) as f32;
                    self.xmm[reg] = (self.xmm[reg] & !0xffff_ffffu128) | u128::from(v.to_bits());
                } else if f3 {
                    let v = f64::from(f32::from_bits(self.xmm_load_rm_lo(rm, 4) as u32));
                    self.xmm[reg] =
                        (self.xmm[reg] & !u128::from(u64::MAX)) | u128::from(v.to_bits());
                } else if p66 {
                    let src = self.xmm_load_rm(rm);
                    let lo = (f64::from_bits(src as u64) as f32).to_bits();
                    let hi = (f64::from_bits((src >> 64) as u64) as f32).to_bits();
                    self.xmm[reg] = u128::from(lo) | (u128::from(hi) << 32);
                } else {
                    let src = self.xmm_load_rm_lo(rm, 8);
                    let lo = f64::from(f32::from_bits(src as u32)).to_bits();
                    let hi = f64::from(f32::from_bits((src >> 32) as u32)).to_bits();
                    self.xmm[reg] = u128::from(lo) | (u128::from(hi) << 64);
                }
            }
            // CVTDQ2PS (none) · CVTPS2DQ (66, round) · CVTTPS2DQ (F3, truncate).
            0x5b => {
                let (reg, rm) = self.modrm(rex);
                let src = self.xmm_load_rm(rm);
                let mut out = 0u128;
                for l in 0..4u32 {
                    if p66 || f3 {
                        let f = f32::from_bits((src >> (l * 32)) as u32);
                        let i = (if f3 { libm::truncf(f) } else { libm::rintf(f) }) as i32 as u32;
                        out |= u128::from(i) << (l * 32);
                    } else {
                        let i = (src >> (l * 32)) as u32 as i32;
                        out |= u128::from((i as f32).to_bits()) << (l * 32);
                    }
                }
                self.xmm[reg] = out;
            }
            // MOVAPS/MOVAPD — reg ← r/m (128, alignment not enforced).
            0x28 => {
                let (reg, rm) = self.modrm(rex);
                self.xmm[reg] = self.xmm_load_rm(rm);
            }
            0x29 => {
                let (reg, rm) = self.modrm(rex);
                self.xmm_store_rm(rm, self.xmm[reg]);
            }
            // MOVMSKPS/PD — gpr ← the sign bits of the 4 floats / 2 doubles.
            0x50 => {
                let (reg, rm) = self.modrm(rex);
                let v = self.xmm_load_rm(rm);
                let m = if p66 {
                    (((v >> 63) & 1) | (((v >> 127) & 1) << 1)) as u64
                } else {
                    let b = v.to_le_bytes();
                    let mut m = 0u64;
                    for i in 0..4 {
                        m |= u64::from(b[i * 4 + 3] >> 7) << i;
                    }
                    m
                };
                self.store_rm(Rm::Reg(reg), 4, m);
            }
            // MOVD/MOVQ — xmm ← r/m (gpr or mem); REX.W ⇒ 64-bit, zero-extended.
            0x6e => {
                let (reg, rm) = self.modrm(rex);
                let sz = if rex & 8 != 0 { 8 } else { 4 };
                let v = self.load_rm(rm, sz);
                self.xmm[reg] = u128::from(v);
            }
            // MOVDQA (66) / MOVDQU (F3) — reg ← r/m (128).
            0x6f => {
                let (reg, rm) = self.modrm(rex);
                self.xmm[reg] = self.xmm_load_rm(rm);
                let _ = (p66, f3); // both forms move 128 bits
            }
            0x7f => {
                let (reg, rm) = self.modrm(rex);
                self.xmm_store_rm(rm, self.xmm[reg]);
            }
            0x7e => {
                let (reg, rm) = self.modrm(rex);
                if f3 {
                    // MOVQ xmm ← xmm/m64 (low 64, zero upper).
                    let v = self.xmm_load_rm_lo(rm, 8);
                    self.xmm[reg] = u128::from(v);
                } else {
                    // MOVD/MOVQ r/m ← xmm (REX.W ⇒ 64).
                    let sz = if rex & 8 != 0 { 8 } else { 4 };
                    self.store_rm(rm, sz, self.xmm[reg] as u64);
                }
            }
            // MOVQ — r/m ← xmm (store low 64; 66 0F D6).
            0xd6 => {
                let (reg, rm) = self.modrm(rex);
                self.xmm_store_lo(rm, self.xmm[reg] as u64, 8);
            }
            // CMPPS/CMPPD/CMPSS/CMPSD imm8: each lane compared by the predicate
            // (EQ, LT, LE, UNORD, NEQ, NLT, NLE, ORD) becomes all ones or zero.
            // Scalar forms change the low lane only.
            0xc2 => {
                let (reg, rm) = self.modrm(rex);
                let imm = self.fetch_u8();
                let holds = |a: f64, b: f64| -> bool {
                    let unordered = a.is_nan() || b.is_nan();
                    match imm & 7 {
                        0 => a == b,
                        1 => a < b,
                        2 => a <= b,
                        3 => unordered,
                        4 => a != b || unordered,
                        5 => a >= b || unordered,
                        6 => a > b || unordered,
                        _ => !unordered,
                    }
                };
                let d = self.xmm[reg];
                if f2 {
                    let b = f64::from_bits(self.xmm_load_rm_lo(rm, 8));
                    let r = if holds(f64::from_bits(d as u64), b) {
                        u64::MAX
                    } else {
                        0
                    };
                    self.xmm[reg] = (d & !u128::from(u64::MAX)) | u128::from(r);
                } else if f3 {
                    let b = f32::from_bits(self.xmm_load_rm_lo(rm, 4) as u32);
                    let a = f32::from_bits(d as u32);
                    let r = if holds(f64::from(a), f64::from(b)) {
                        u32::MAX
                    } else {
                        0
                    };
                    self.xmm[reg] = (d & !0xffff_ffffu128) | u128::from(r);
                } else if p66 {
                    let s = self.xmm_load_rm(rm);
                    let mut out = 0u128;
                    for l in 0..2 {
                        let a = f64::from_bits((d >> (l * 64)) as u64);
                        let b = f64::from_bits((s >> (l * 64)) as u64);
                        if holds(a, b) {
                            out |= u128::from(u64::MAX) << (l * 64);
                        }
                    }
                    self.xmm[reg] = out;
                } else {
                    let s = self.xmm_load_rm(rm);
                    let mut out = 0u128;
                    for l in 0..4 {
                        let a = f32::from_bits((d >> (l * 32)) as u32);
                        let b = f32::from_bits((s >> (l * 32)) as u32);
                        if holds(f64::from(a), f64::from(b)) {
                            out |= u128::from(u32::MAX) << (l * 32);
                        }
                    }
                    self.xmm[reg] = out;
                }
            }
            // CVTDQ2PD (F3) · CVTTPD2DQ (66, truncate) · CVTPD2DQ (F2, round): two
            // int32 lanes and two doubles, either way; a double out of range (or
            // NaN) gives the "integer indefinite", 0x8000_0000.
            0xe6 => {
                let (reg, rm) = self.modrm(rex);
                if f3 {
                    let src = self.xmm_load_rm_lo(rm, 8);
                    let lo = f64::from(src as u32 as i32).to_bits();
                    let hi = f64::from((src >> 32) as u32 as i32).to_bits();
                    self.xmm[reg] = u128::from(lo) | (u128::from(hi) << 64);
                } else if p66 || f2 {
                    let src = self.xmm_load_rm(rm);
                    let int = |d: f64| -> u32 {
                        let r = if f2 { libm::rint(d) } else { libm::trunc(d) };
                        if (-2_147_483_648.0..2_147_483_648.0).contains(&r) {
                            r as i32 as u32
                        } else {
                            0x8000_0000
                        }
                    };
                    let lo = int(f64::from_bits(src as u64));
                    let hi = int(f64::from_bits((src >> 64) as u64));
                    self.xmm[reg] = u128::from(lo) | (u128::from(hi) << 32);
                } else {
                    return Err(Halt::Undefined(start));
                }
            }
            // RSQRTPS/SS · RCPPS/SS: approximations on hardware (12 bits); exact here,
            // which is within what they promise.
            0x52 | 0x53 => {
                let (reg, rm) = self.modrm(rex);
                let f = |x: f32| -> f32 {
                    if op2 == 0x52 {
                        1.0 / libm::sqrtf(x)
                    } else {
                        1.0 / x
                    }
                };
                let d = self.xmm[reg];
                if f3 {
                    let b = f32::from_bits(self.xmm_load_rm_lo(rm, 4) as u32);
                    self.xmm[reg] = (d & !0xffff_ffffu128) | u128::from(f(b).to_bits());
                } else {
                    let s = self.xmm_load_rm(rm);
                    let mut out = 0u128;
                    for l in 0..4 {
                        let b = f32::from_bits((s >> (l * 32)) as u32);
                        out |= u128::from(f(b).to_bits()) << (l * 32);
                    }
                    self.xmm[reg] = out;
                }
            }
            // MOVNTPS/MOVNTPD (2B) · MOVNTDQ (66 E7): stores that skip the cache,
            // which this core does not have.
            0x2b | 0xe7 => {
                let (reg, rm) = self.modrm(rex);
                if matches!(rm, Rm::Reg(_)) {
                    return Err(Halt::Undefined(start));
                }
                self.xmm_store_rm(rm, self.xmm[reg]);
            }
            // MOVNTI m32/m64, r: a plain store here.
            0xc3 => {
                let (reg, rm) = self.modrm(rex);
                if matches!(rm, Rm::Reg(_)) {
                    return Err(Halt::Undefined(start));
                }
                let size = if rex & 0x8 != 0 { 8 } else { 4 };
                self.store_rm(rm, size, self.r[reg]);
            }
            // MASKMOVDQU (66): the bytes of reg whose mask byte has its top bit set,
            // stored at [rdi].
            0xf7 => {
                let (reg, rm) = self.modrm(rex);
                let mask = self.xmm_load_rm(rm).to_le_bytes();
                let bytes = self.xmm[reg].to_le_bytes();
                let at = self.r[RDI];
                for i in 0..16 {
                    if mask[i] & 0x80 != 0 {
                        self.wr(at.wrapping_add(i as u64), 1, u64::from(bytes[i]));
                    }
                }
            }
            // PACKSSWB (63) · PACKSSDW (6B): signed saturation to half the width.
            0x63 => {
                let (reg, rm) = self.modrm(rex);
                let a = to_words(self.xmm[reg]);
                let b = to_words(self.xmm_load_rm(rm));
                let sat = |w: u16| -> u8 { (w as i16).clamp(-128, 127) as i8 as u8 };
                let mut o = [0u8; 16];
                for i in 0..8 {
                    o[i] = sat(a[i]);
                    o[8 + i] = sat(b[i]);
                }
                self.xmm[reg] = u128::from_le_bytes(o);
            }
            0x6b => {
                let (reg, rm) = self.modrm(rex);
                let a = to_dwords(self.xmm[reg]);
                let b = to_dwords(self.xmm_load_rm(rm));
                let sat = |d: u32| -> u16 { (d as i32).clamp(-32768, 32767) as i16 as u16 };
                let mut o = [0u16; 8];
                for i in 0..4 {
                    o[i] = sat(a[i]);
                    o[4 + i] = sat(b[i]);
                }
                let mut v = 0u128;
                for (i, w) in o.iter().enumerate() {
                    v |= u128::from(*w) << (i * 16);
                }
                self.xmm[reg] = v;
            }
            // SHUFPS/SHUFPD imm8.
            0xc6 => {
                let (reg, rm) = self.modrm(rex);
                let imm = self.fetch_u8();
                let s = self.xmm_load_rm(rm);
                let d = self.xmm[reg];
                self.xmm[reg] = if p66 {
                    let dq = [d as u64, (d >> 64) as u64];
                    let sq = [s as u64, (s >> 64) as u64];
                    u128::from(dq[(imm & 1) as usize])
                        | (u128::from(sq[((imm >> 1) & 1) as usize]) << 64)
                } else {
                    let dd = to_dwords(d);
                    let sd = to_dwords(s);
                    from_dwords([
                        dd[(imm & 3) as usize],
                        dd[((imm >> 2) & 3) as usize],
                        sd[((imm >> 4) & 3) as usize],
                        sd[((imm >> 6) & 3) as usize],
                    ])
                };
            }
            // PSHUFD (66) / PSHUFLW (F2) / PSHUFHW (F3) imm8.
            0x70 => {
                let (reg, rm) = self.modrm(rex);
                let imm = self.fetch_u8();
                let s = self.xmm_load_rm(rm);
                self.xmm[reg] = if f2 {
                    let w = to_words(s);
                    let mut o = w;
                    for i in 0..4 {
                        o[i] = w[((imm >> (2 * i)) & 3) as usize];
                    }
                    from_words(o)
                } else if f3 {
                    let w = to_words(s);
                    let mut o = w;
                    for i in 0..4 {
                        o[4 + i] = w[4 + ((imm >> (2 * i)) & 3) as usize];
                    }
                    from_words(o)
                } else {
                    let dw = to_dwords(s);
                    from_dwords([
                        dw[(imm & 3) as usize],
                        dw[((imm >> 2) & 3) as usize],
                        dw[((imm >> 4) & 3) as usize],
                        dw[((imm >> 6) & 3) as usize],
                    ])
                };
            }
            // PINSRW imm8 — insert a 16-bit lane from a gpr/m16.
            0xc4 => {
                let (reg, rm) = self.modrm(rex);
                let v = self.load_rm(rm, 2) as u16;
                let imm = self.fetch_u8();
                let mut w = to_words(self.xmm[reg]);
                w[(imm & 7) as usize] = v;
                self.xmm[reg] = from_words(w);
            }
            // PEXTRW imm8 — extract a 16-bit lane into a gpr.
            0xc5 => {
                let (reg, rm) = self.modrm(rex);
                let imm = self.fetch_u8();
                let w = to_words(self.xmm_load_rm(rm));
                self.store_rm(Rm::Reg(reg), 4, u64::from(w[(imm & 7) as usize]));
            }
            // PMOVMSKB — gpr ← the sign bit of each of the 16 bytes.
            0xd7 => {
                let (reg, rm) = self.modrm(rex);
                let b = self.xmm_load_rm(rm).to_le_bytes();
                let mut m = 0u64;
                for (i, &byte) in b.iter().enumerate() {
                    m |= u64::from(byte >> 7) << i;
                }
                self.store_rm(Rm::Reg(reg), 4, m);
            }
            // Bitwise: PAND/PANDN/POR/PXOR.
            0xdb => self.sse_bin(rex, |a, b| a & b),
            0xdf => self.sse_bin(rex, |a, b| !a & b),
            0xeb => self.sse_bin(rex, |a, b| a | b),
            0xef => self.sse_bin(rex, |a, b| a ^ b),
            // PCMPEQB/W/D.
            0x74 => self.sse_packed_b(rex, |a, b| if a == b { 0xff } else { 0 }),
            0x75 => self.sse_packed_w(rex, |a, b| if a == b { 0xffff } else { 0 }),
            0x76 => self.sse_packed_d(rex, |a, b| if a == b { 0xffff_ffff } else { 0 }),
            // PCMPGTB/W/D (signed).
            0x64 => self.sse_packed_b(rex, |a, b| if (a as i8) > (b as i8) { 0xff } else { 0 }),
            0x65 => self.sse_packed_w(rex, |a, b| if (a as i16) > (b as i16) { 0xffff } else { 0 }),
            0x66 => self.sse_packed_d(rex, |a, b| {
                if (a as i32) > (b as i32) {
                    0xffff_ffff
                } else {
                    0
                }
            }),
            // PADDB/W/D/Q and PSUBB/W/D/Q.
            0xfc => self.sse_packed_b(rex, |a, b| a.wrapping_add(b)),
            0xfd => self.sse_packed_w(rex, |a, b| a.wrapping_add(b)),
            0xfe => self.sse_packed_d(rex, |a, b| a.wrapping_add(b)),
            0xd4 => self.sse_packed_q(rex, |a, b| a.wrapping_add(b)),
            0xf8 => self.sse_packed_b(rex, |a, b| a.wrapping_sub(b)),
            0xf9 => self.sse_packed_w(rex, |a, b| a.wrapping_sub(b)),
            0xfa => self.sse_packed_d(rex, |a, b| a.wrapping_sub(b)),
            0xfb => self.sse_packed_q(rex, |a, b| a.wrapping_sub(b)),
            // PMINUB/PMAXUB (unsigned bytes), PMINSW/PMAXSW (signed words).
            0xda => self.sse_packed_b(rex, |a, b| a.min(b)),
            0xde => self.sse_packed_b(rex, |a, b| a.max(b)),
            0xea => self.sse_packed_w(rex, |a, b| (a as i16).min(b as i16) as u16),
            0xee => self.sse_packed_w(rex, |a, b| (a as i16).max(b as i16) as u16),
            // PADDUSB/PSUBUSB/PADDUSW/PSUBUSW (saturating unsigned).
            0xdc => self.sse_packed_b(rex, |a, b| a.saturating_add(b)),
            0xd8 => self.sse_packed_b(rex, |a, b| a.saturating_sub(b)),
            0xdd => self.sse_packed_w(rex, |a, b| a.saturating_add(b)),
            0xd9 => self.sse_packed_w(rex, |a, b| a.saturating_sub(b)),
            // PMULLW (low 16 of the product).
            0xd5 => self.sse_packed_w(rex, |a, b| a.wrapping_mul(b)),
            // PMULHW/PMULHUW — high 16 of the signed/unsigned word product.
            0xe5 => self.sse_packed_w(rex, |a, b| {
                (((a as i16 as i32) * (b as i16 as i32)) >> 16) as u16
            }),
            0xe4 => self.sse_packed_w(rex, |a, b| ((u32::from(a) * u32::from(b)) >> 16) as u16),
            // PMULUDQ — unsigned 32×32→64 of the low dword of each 64-bit lane.
            0xf4 => self.sse_packed_q(rex, |a, b| (a & 0xffff_ffff) * (b & 0xffff_ffff)),
            // PAVGB/PAVGW — rounded unsigned average.
            0xe0 => self.sse_packed_b(rex, |a, b| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8),
            0xe3 => self.sse_packed_w(rex, |a, b| ((u32::from(a) + u32::from(b) + 1) >> 1) as u16),
            // Saturating signed add/sub (bytes + words).
            0xec => self.sse_packed_b(rex, |a, b| (a as i8).saturating_add(b as i8) as u8),
            0xed => self.sse_packed_w(rex, |a, b| (a as i16).saturating_add(b as i16) as u16),
            0xe8 => self.sse_packed_b(rex, |a, b| (a as i8).saturating_sub(b as i8) as u8),
            0xe9 => self.sse_packed_w(rex, |a, b| (a as i16).saturating_sub(b as i16) as u16),
            // PMADDWD — signed word multiply, adjacent pairs summed into dwords.
            0xf5 => {
                let (reg, rm) = self.modrm(rex);
                let a = to_words(self.xmm[reg]);
                let b = to_words(self.xmm_load_rm(rm));
                let mut o = [0u32; 4];
                for i in 0..4 {
                    let p0 = i32::from(a[2 * i] as i16) * i32::from(b[2 * i] as i16);
                    let p1 = i32::from(a[2 * i + 1] as i16) * i32::from(b[2 * i + 1] as i16);
                    o[i] = p0.wrapping_add(p1) as u32;
                }
                let mut v = 0u128;
                for (i, &word) in o.iter().enumerate() {
                    v |= u128::from(word) << (i * 32);
                }
                self.xmm[reg] = v;
            }
            // PUNPCKL/H BW/WD/DQ/QDQ.
            0x60 => self.sse_unpack(rex, Unpack::LoB),
            0x61 => self.sse_unpack(rex, Unpack::LoW),
            0x62 => self.sse_unpack(rex, Unpack::LoD),
            0x6c => self.sse_unpack(rex, Unpack::LoQ),
            0x68 => self.sse_unpack(rex, Unpack::HiB),
            0x69 => self.sse_unpack(rex, Unpack::HiW),
            0x6a => self.sse_unpack(rex, Unpack::HiD),
            0x6d => self.sse_unpack(rex, Unpack::HiQ),
            // PACKUSWB/PACKSSWB/PACKSSDW (saturating pack).
            0x67 => self.sse_packus_wb(rex),
            // PSLLW/D/Q & PSRLW/D/Q & PSRAW/D by imm8 (group 0F 71/72/73).
            0x71..=0x73 => {
                let (ext, rm) = self.modrm(rex);
                let imm = u32::from(self.fetch_u8());
                let Rm::Reg(i) = rm else { return Ok(()) };
                self.xmm[i] = shift_imm(op2, (ext & 7) as u8, self.xmm[i], imm);
            }
            // PSRLW/D/Q, PSLLW/D/Q, PSRAW/D by an XMM/m count.
            0xd1 => self.sse_shift_var(rex, ShiftKind::SrlW),
            0xd2 => self.sse_shift_var(rex, ShiftKind::SrlD),
            0xd3 => self.sse_shift_var(rex, ShiftKind::SrlQ),
            0xf1 => self.sse_shift_var(rex, ShiftKind::SllW),
            0xf2 => self.sse_shift_var(rex, ShiftKind::SllD),
            0xf3 => self.sse_shift_var(rex, ShiftKind::SllQ),
            0xe1 => self.sse_shift_var(rex, ShiftKind::SraW),
            0xe2 => self.sse_shift_var(rex, ShiftKind::SraD),
            // PSADBW — sum of absolute byte differences into two word lanes.
            0xf6 => {
                let (reg, rm) = self.modrm(rex);
                let a = self.xmm[reg].to_le_bytes();
                let b = self.xmm_load_rm(rm).to_le_bytes();
                let mut lo = 0u64;
                let mut hi = 0u64;
                for i in 0..8 {
                    lo += u64::from(a[i].abs_diff(b[i]));
                    hi += u64::from(a[8 + i].abs_diff(b[8 + i]));
                }
                self.xmm[reg] = u128::from(lo) | (u128::from(hi) << 64);
            }
            _ => {
                #[cfg(feature = "cc44-trace")]
                {
                    let b = self.translate(start);
                    eprintln!(
                        "[sse] UNDEF op2={op2:#04x} p66={p66} f3={f3} f2={f2} @ {start:#x}  bytes={:02x?}",
                        (0..8).map(|k| *self.ram.get(b as usize + k).unwrap_or(&0)).collect::<Vec<_>>()
                    );
                }
                return Err(Halt::Undefined(start));
            }
        }
        Ok(())
    }

    /// Store the low `size` bytes of an SSE value to an r/m operand — the
    /// store-form moves (`MOVSS`/`MOVSD`/`MOVLPS`/`MOVHPS`/`MOVQ`). For a register
    /// destination only the low `size` bytes are replaced.
    fn xmm_store_lo(&mut self, rm: Rm, val: u64, size: u8) {
        match rm {
            Rm::Reg(i) => {
                let m = u128::from(Self::mask(size));
                self.xmm[i] = (self.xmm[i] & !m) | (u128::from(val) & m);
            }
            _ => {
                let a = self.rm_addr(rm).unwrap_or(0);
                self.wr(a, size, val);
            }
        }
    }

    /// Store a 32-bit value to a memory r/m operand (STMXCSR); register form ignored.
    fn xmm_store_lo32(&mut self, rm: Rm, val: u32) {
        if let Some(a) = self.rm_addr(rm) {
            self.wr(a, 4, u64::from(val));
        }
    }

    /// `dst = f(dst, src)` over the whole 128-bit value (the bitwise SSE ops).
    fn sse_bin(&mut self, rex: u8, f: impl Fn(u128, u128) -> u128) {
        let (reg, rm) = self.modrm(rex);
        let s = self.xmm_load_rm(rm);
        self.xmm[reg] = f(self.xmm[reg], s);
    }

    /// Per-byte packed op `dst[i] = f(dst[i], src[i])`.
    fn sse_packed_b(&mut self, rex: u8, f: impl Fn(u8, u8) -> u8) {
        let (reg, rm) = self.modrm(rex);
        let a = self.xmm[reg].to_le_bytes();
        let b = self.xmm_load_rm(rm).to_le_bytes();
        let mut o = [0u8; 16];
        for i in 0..16 {
            o[i] = f(a[i], b[i]);
        }
        self.xmm[reg] = u128::from_le_bytes(o);
    }

    /// Per-word (16-bit) packed op.
    fn sse_packed_w(&mut self, rex: u8, f: impl Fn(u16, u16) -> u16) {
        let (reg, rm) = self.modrm(rex);
        let a = to_words(self.xmm[reg]);
        let b = to_words(self.xmm_load_rm(rm));
        let mut o = [0u16; 8];
        for i in 0..8 {
            o[i] = f(a[i], b[i]);
        }
        self.xmm[reg] = from_words(o);
    }

    /// Per-dword (32-bit) packed op.
    fn sse_packed_d(&mut self, rex: u8, f: impl Fn(u32, u32) -> u32) {
        let (reg, rm) = self.modrm(rex);
        let a = to_dwords(self.xmm[reg]);
        let b = to_dwords(self.xmm_load_rm(rm));
        let mut o = [0u32; 4];
        for i in 0..4 {
            o[i] = f(a[i], b[i]);
        }
        self.xmm[reg] = from_dwords(o);
    }

    /// Per-qword (64-bit) packed op.
    fn sse_packed_q(&mut self, rex: u8, f: impl Fn(u64, u64) -> u64) {
        let (reg, rm) = self.modrm(rex);
        let d = self.xmm[reg];
        let s = self.xmm_load_rm(rm);
        let lo = f(d as u64, s as u64);
        let hi = f((d >> 64) as u64, (s >> 64) as u64);
        self.xmm[reg] = u128::from(lo) | (u128::from(hi) << 64);
    }

    /// `PUNPCKL/H` interleave of `dst` and `src` at the byte/word/dword/qword
    /// granularity, from the low or high half.
    fn sse_unpack(&mut self, rex: u8, kind: Unpack) {
        let (reg, rm) = self.modrm(rex);
        let d = self.xmm[reg];
        let s = self.xmm_load_rm(rm);
        self.xmm[reg] = match kind {
            Unpack::LoB => unpack_bytes(d, s, false),
            Unpack::HiB => unpack_bytes(d, s, true),
            Unpack::LoW => unpack_words(d, s, false),
            Unpack::HiW => unpack_words(d, s, true),
            Unpack::LoD => unpckl_dwords(d, s),
            Unpack::HiD => unpckh_dwords(d, s),
            Unpack::LoQ => unpckl_qwords(d, s),
            Unpack::HiQ => unpckh_qwords(d, s),
        };
    }

    /// `PACKUSWB` — pack 8+8 signed words into 16 unsigned-saturated bytes.
    fn sse_packus_wb(&mut self, rex: u8) {
        let (reg, rm) = self.modrm(rex);
        let a = to_words(self.xmm[reg]);
        let b = to_words(self.xmm_load_rm(rm));
        let sat = |w: u16| -> u8 { (w as i16).clamp(0, 255) as u8 };
        let mut o = [0u8; 16];
        for i in 0..8 {
            o[i] = sat(a[i]);
            o[8 + i] = sat(b[i]);
        }
        self.xmm[reg] = u128::from_le_bytes(o);
    }

    /// Variable (by an XMM/m count) packed shift.
    fn sse_shift_var(&mut self, rex: u8, kind: ShiftKind) {
        let (reg, rm) = self.modrm(rex);
        let cnt = (self.xmm_load_rm(rm) as u64).min(255) as u32;
        self.xmm[reg] = shift_lanes(kind, self.xmm[reg], cnt);
    }

    /// `LTR` — load the task register: read the 64-bit TSS descriptor `sel`
    /// selects from the GDT and latch the TSS base (for the ring-transition stack
    /// switch).
    fn load_tr(&mut self, sel: u16) {
        let (gdt, _) = self.sys().gdtr;
        let desc = gdt + u64::from(sel & 0xfff8);
        let lo = self.rd_virt(desc, 8);
        let hi = self.rd_virt(desc + 8, 8);
        let base =
            ((lo >> 16) & 0xff_ffff) | (((lo >> 56) & 0xff) << 24) | ((hi & 0xffff_ffff) << 32);
        self.sys_mut().tr_base = base;
    }

    /// `SYSCALL` — the fast system-call entry: save `RIP→RCX`, `RFLAGS→R11`, mask
    /// `RFLAGS` with `SFMASK`, load `RIP` from `LSTAR`, and switch `CS`/`SS` to the
    /// kernel selectors from `STAR`. The userspace PID-1 enters the kernel here.
    fn syscall_enter(&mut self) {
        let star = self.sys().msr.get(&MSR_STAR).copied().unwrap_or(0);
        let lstar = self.sys().msr.get(&MSR_LSTAR).copied().unwrap_or(0);
        let sfmask = self.sys().msr.get(&MSR_SFMASK).copied().unwrap_or(0);
        self.r[RCX] = self.rip;
        self.r[11] = self.rflags;
        self.rflags &= !sfmask;
        self.rflags &= !RFLAGS_IF;
        let kcs = ((star >> 32) & 0xffff) as u16;
        self.seg[SegId::Cs as usize].selector = kcs;
        self.seg[SegId::Cs as usize].long = true;
        self.seg[SegId::Ss as usize].selector = kcs.wrapping_add(8);
        self.cpl = 0;
        self.rip = lstar;
    }

    /// `SYSRET` — the fast system-call return: restore `RIP←RCX`, `RFLAGS←R11`,
    /// and the userspace `CS`/`SS` from `STAR`, returning to CPL 3.
    fn sysret(&mut self) {
        let star = self.sys().msr.get(&MSR_STAR).copied().unwrap_or(0);
        self.rip = self.r[RCX];
        // Restore RFLAGS from R11 (the value SYSCALL saved). The mask MUST keep IF
        // (bit 9, 0x200): SYSRET restores the interrupt flag from R11 — dropping it
        // left userspace running with interrupts permanently disabled after any
        // syscall (no timer preemption, no device IRQs, until the next — impossible
        // — interrupt), wedging the boot once a task needed to be woken.
        self.rflags = (self.r[11] & 0x0024_4fd5) | 0x2;
        let ucs = (((star >> 48) & 0xffff) as u16).wrapping_add(16) | 3;
        self.seg[SegId::Cs as usize].selector = ucs;
        self.seg[SegId::Cs as usize].long = true;
        self.seg[SegId::Ss as usize].selector =
            (((star >> 48) & 0xffff) as u16).wrapping_add(8) | 3;
        self.cpl = 3;
    }
}

/// Sign-extend the low `size` bytes of `v` to a full `i64`.
fn sign_extend(v: u64, size: u8) -> i64 {
    match size {
        1 => v as u8 as i8 as i64,
        2 => v as u16 as i16 as i64,
        4 => v as u32 as i32 as i64,
        _ => v as i64,
    }
}

// ── SSE packed-lane helpers (little-endian lane order) ───────────────────────

fn to_words(v: u128) -> [u16; 8] {
    let b = v.to_le_bytes();
    core::array::from_fn(|i| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]))
}
fn from_words(w: [u16; 8]) -> u128 {
    let mut b = [0u8; 16];
    for i in 0..8 {
        b[2 * i..2 * i + 2].copy_from_slice(&w[i].to_le_bytes());
    }
    u128::from_le_bytes(b)
}
fn to_dwords(v: u128) -> [u32; 4] {
    let b = v.to_le_bytes();
    core::array::from_fn(|i| {
        u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
    })
}
fn from_dwords(d: [u32; 4]) -> u128 {
    let mut b = [0u8; 16];
    for i in 0..4 {
        b[4 * i..4 * i + 4].copy_from_slice(&d[i].to_le_bytes());
    }
    u128::from_le_bytes(b)
}

/// `PUNPCKL/HBW` — interleave bytes of `a` (even result lanes) and `b` (odd) from
/// the low (`hi=false`) or high (`hi=true`) half.
fn unpack_bytes(a: u128, b: u128, hi: bool) -> u128 {
    let (ab, bb) = (a.to_le_bytes(), b.to_le_bytes());
    let base = if hi { 8 } else { 0 };
    let mut o = [0u8; 16];
    for i in 0..8 {
        o[2 * i] = ab[base + i];
        o[2 * i + 1] = bb[base + i];
    }
    u128::from_le_bytes(o)
}
fn unpack_words(a: u128, b: u128, hi: bool) -> u128 {
    let (aw, bw) = (to_words(a), to_words(b));
    let base = if hi { 4 } else { 0 };
    let mut o = [0u16; 8];
    for i in 0..4 {
        o[2 * i] = aw[base + i];
        o[2 * i + 1] = bw[base + i];
    }
    from_words(o)
}
fn unpckl_dwords(a: u128, b: u128) -> u128 {
    let (ad, bd) = (to_dwords(a), to_dwords(b));
    from_dwords([ad[0], bd[0], ad[1], bd[1]])
}
fn unpckh_dwords(a: u128, b: u128) -> u128 {
    let (ad, bd) = (to_dwords(a), to_dwords(b));
    from_dwords([ad[2], bd[2], ad[3], bd[3]])
}
fn unpckl_qwords(a: u128, b: u128) -> u128 {
    (a & u128::from(u64::MAX)) | (b << 64)
}
fn unpckh_qwords(a: u128, b: u128) -> u128 {
    (a >> 64) | ((b >> 64) << 64)
}

/// The granularity + direction of a packed shift selected by the `0F 71/72/73`
/// group's ModRM.reg field.
fn shift_imm(op2: u8, ext: u8, v: u128, cnt: u32) -> u128 {
    // 0x73 /3 = PSRLDQ, /7 = PSLLDQ — whole-register *byte* shifts.
    if op2 == 0x73 && ext == 3 {
        return if cnt >= 16 { 0 } else { v >> (cnt * 8) };
    }
    if op2 == 0x73 && ext == 7 {
        return if cnt >= 16 { 0 } else { v << (cnt * 8) };
    }
    let kind = match (op2, ext) {
        (0x71, 2) => ShiftKind::SrlW,
        (0x71, 4) => ShiftKind::SraW,
        (0x71, 6) => ShiftKind::SllW,
        (0x72, 2) => ShiftKind::SrlD,
        (0x72, 4) => ShiftKind::SraD,
        (0x72, 6) => ShiftKind::SllD,
        (0x73, 2) => ShiftKind::SrlQ,
        (0x73, 6) => ShiftKind::SllQ,
        _ => return v,
    };
    shift_lanes(kind, v, cnt)
}

/// Apply a per-lane logical/arithmetic shift by `cnt` (a count ≥ the lane width
/// produces 0, or a full sign-fill for the arithmetic forms).
fn shift_lanes(kind: ShiftKind, v: u128, cnt: u32) -> u128 {
    match kind {
        ShiftKind::SrlW => from_words(to_words(v).map(|x| if cnt >= 16 { 0 } else { x >> cnt })),
        ShiftKind::SllW => from_words(to_words(v).map(|x| if cnt >= 16 { 0 } else { x << cnt })),
        ShiftKind::SraW => from_words(to_words(v).map(|x| {
            let s = cnt.min(15);
            ((x as i16) >> s) as u16
        })),
        ShiftKind::SrlD => from_dwords(to_dwords(v).map(|x| if cnt >= 32 { 0 } else { x >> cnt })),
        ShiftKind::SllD => from_dwords(to_dwords(v).map(|x| if cnt >= 32 { 0 } else { x << cnt })),
        ShiftKind::SraD => from_dwords(to_dwords(v).map(|x| {
            let s = cnt.min(31);
            ((x as i32) >> s) as u32
        })),
        ShiftKind::SrlQ => {
            let lo = if cnt >= 64 { 0 } else { (v as u64) >> cnt };
            let hi = if cnt >= 64 {
                0
            } else {
                ((v >> 64) as u64) >> cnt
            };
            u128::from(lo) | (u128::from(hi) << 64)
        }
        ShiftKind::SllQ => {
            let lo = if cnt >= 64 { 0 } else { (v as u64) << cnt };
            let hi = if cnt >= 64 {
                0
            } else {
                ((v >> 64) as u64) << cnt
            };
            u128::from(lo) | (u128::from(hi) << 64)
        }
    }
}

/// The interleave selector for `PUNPCKL/H {BW,WD,DQ,QDQ}`.
#[derive(Clone, Copy)]
enum Unpack {
    LoB,
    HiB,
    LoW,
    HiW,
    LoD,
    HiD,
    LoQ,
    HiQ,
}

/// A packed-shift lane width + direction.
#[derive(Clone, Copy)]
enum ShiftKind {
    SrlW,
    SllW,
    SraW,
    SrlD,
    SllD,
    SraD,
    SrlQ,
    SllQ,
}

/// A decoded ModRM r/m operand: a register index, a resolved effective address,
/// or a RIP-relative operand (`disp`, `segment base`) resolved lazily once the
/// full instruction — including any trailing immediate — has decoded.
#[derive(Clone, Copy)]
enum Rm {
    Reg(usize),
    Mem(u64),
    RipRel(i64, u64),
}

/// A string-instruction repeat prefix (`REP`/`REPE` = `F3`, `REPNE` = `F2`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum RepKind {
    None,
    Rep,
    Repne,
}

/// The string instruction family (`MOVS`/`STOS`/`LODS`/`SCAS`/`CMPS`).
#[derive(Clone, Copy)]
enum StringOp {
    Movs,
    Stos,
    Lods,
    Scas,
    Cmps,
}

// ── The decode-once fast path ────────────────────────────────────────────────
//
// `step` decodes an instruction every time it runs: prefixes, opcode, ModRM,
// SIB, displacement and immediate, a byte at a time. Most of what a guest runs
// it has run before. The fast path decodes an instruction once into a `Fast`
// record and keeps it; the next time the same bytes are at the same address it
// goes straight to the work.
//
// A record is trusted only against the bytes it was made from: every use
// compares the instruction's bytes in guest memory with the record's. Nothing
// has to tell the cache that code changed — a guest that rewrites its code, a
// page reused for other code, a device writing into RAM all simply stop
// matching. The cache cannot run stale code.
//
// The fast path does the same thing `step` does, through the same helpers
// (`alu`, `load_rm`, `store_rm`, `push`, `pop`, `cond`), and covers only the
// commonest instructions. Anything else is recorded as "not here" and goes to
// `step`. It is a cache and nothing more: a machine runs the same with it off.

#[path = "x64_jit.rs"]
mod jit;
#[cfg(any(test, feature = "jit-wasmi"))]
pub use jit::wasmi_host::WasmiBlocks;
pub use jit::{BlockHost, BlockStats, BLOCK_STATE_BYTES, BLOCK_STATE_WORDS};

/// Records in the cache; a power of two.
const FAST_SLOTS: usize = 1 << 14;

const K_SLOW: u8 = 0;
const K_ALU_RM_R: u8 = 1;
const K_ALU_R_RM: u8 = 2;
const K_ALU_RM_IMM: u8 = 3;
const K_ALU_ACC_IMM: u8 = 4;
const K_TEST_RM_R: u8 = 5;
const K_MOV_RM_R: u8 = 6;
const K_MOV_R_RM: u8 = 7;
const K_LEA: u8 = 8;
const K_MOV_R_IMM: u8 = 9;
const K_MOV_RM_IMM: u8 = 10;
const K_MOVSXD: u8 = 11;
const K_MOVZX: u8 = 12;
const K_MOVSX: u8 = 13;
const K_JCC: u8 = 14;
const K_JMP: u8 = 15;
const K_CALL: u8 = 16;
const K_RET: u8 = 17;
const K_PUSH: u8 = 18;
const K_POP: u8 = 19;
const K_NOP: u8 = 20;
/// `INC` / `DEC` r/m (`FF /0`, `/1`); `sub` is 0 or 1.
const K_INCDEC: u8 = 21;
/// `CALL` / `JMP` / `PUSH` r/m64 (`FF /2`, `/4`, `/6`).
const K_CALL_RM: u8 = 22;
const K_JMP_RM: u8 = 23;
const K_PUSH_RM: u8 = 24;
/// `XCHG r/m, r` (`86`, `87`), and `XCHG rAX, r` (`91`..`97`) as `XCHG r, rAX`.
const K_XCHG: u8 = 25;
/// `TEST r/m, imm`, `NOT`, `NEG`, `MUL`, `IMUL`, `DIV`, `IDIV` (`F6`/`F7`);
/// `sub` is the `/` digit. `TEST AL/eAX, imm` (`A8`, `A9`) is `/0` on register 0.
const K_GROUP3: u8 = 26;
/// The shifts and rotates (`C0`, `C1`, `D0`..`D3`); `sub` is the `/` digit and
/// `imm` the count, or [`SHIFT_BY_CL`].
const K_SHIFT: u8 = 27;
/// A shift's count is `CL`'s.
const SHIFT_BY_CL: u64 = 0x100;
/// `SETcc r/m8` (`0F 90`..`9F`); `sub` is the condition.
const K_SETCC: u8 = 28;
/// `CMOVcc r, r/m` (`0F 40`..`4F`); `sub` is the condition.
const K_CMOV: u8 = 29;
/// `IMUL r, r/m` (`0F AF`, `sub` 0) and `IMUL r, r/m, imm` (`69`, `6B`, `sub`
/// 1, `imm` the immediate sign-extended).
const K_IMUL: u8 = 30;
/// `CBW`/`CWDE`/`CDQE` (`98`, `sub` 0) and `CWD`/`CDQ`/`CQO` (`99`, `sub` 1).
const K_CVT: u8 = 31;
/// `BSF` (`sub` 0), `BSR` (1), `TZCNT` (2) and `LZCNT` (3): `0F BC`, `0F BD`,
/// the last two with `F3`.
const K_BITSCAN: u8 = 32;
/// The SSE moves and `PXOR`, `reg` an XMM register. `sub`: 0 `MOVDQA`/`MOVDQU`/
/// `MOVAPS` load (`0F 6F`, `0F 28`), 1 their store (`0F 7F`, `0F 29`), 2
/// `MOVD`/`MOVQ` xmm, r/m (`0F 6E`), 3 `MOVD`/`MOVQ` r/m, xmm (`0F 7E`), 4
/// `MOVQ` xmm, xmm/m64 (`F3 0F 7E`), 5 `MOVQ` xmm/m64, xmm (`0F D6`), 6 `PXOR`
/// (`0F EF`). `size` is the general operand's for 2 and 3. As `sse_0f`, the
/// prefix chooses only between 3 and 4.
const K_XMM: u8 = 33;
/// `PUSH imm8` / `PUSH imm32` (`6A`, `68`): `imm` sign-extended to 64 bits,
/// pushed as eight bytes whatever the prefixes, as `step` pushes it.
const K_PUSH_IMM: u8 = 34;

/// The operand is a register.
const M_REG: u8 = 0;
/// The operand is memory at `base + (index << scale) + disp`.
const M_MEM: u8 = 1;
/// The operand is memory at an address fixed when the instruction was decoded
/// (RIP-relative), in `target`.
const M_ABS: u8 = 2;
/// No register in this position.
const NONE: u8 = 0xff;

/// Which of sixteen bytes belong to an instruction of each length.
const KEEP: [[u64; 2]; 17] = {
    let mut t = [[0u64; 2]; 17];
    let mut n = 0;
    while n <= 16 {
        t[n][0] = if n >= 8 {
            u64::MAX
        } else {
            (1u64 << (8 * n)) - 1
        };
        t[n][1] = if n >= 16 {
            u64::MAX
        } else if n > 8 {
            (1u64 << (8 * (n - 8))) - 1
        } else {
            0
        };
        n += 1;
    }
    t
};

/// One decoded instruction: one cache line, so a lookup touches one.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Fast {
    /// The address it was decoded at; `u64::MAX` in an empty slot.
    tag: u64,
    /// Its bytes; [`KEEP`] says which of the sixteen are its own.
    raw: [u64; 2],
    /// A branch target, or a RIP-relative operand's address.
    target: u64,
    imm: u64,
    disp: i32,
    len: u8,
    kind: u8,
    /// Operand size in bytes.
    size: u8,
    /// The ALU operation, the condition code, or the source size of an extension.
    sub: u8,
    reg: u8,
    mode: u8,
    /// The register operand, or the base of a memory operand.
    rm: u8,
    index: u8,
    scale: u8,
    /// 0 none, 1 FS, 2 GS.
    seg: u8,
    rex: bool,
    /// The one general register it may write, to put back if it faults.
    dst: u8,
}

impl Fast {
    const EMPTY: Fast = Fast {
        tag: u64::MAX,
        raw: [0; 2],
        target: 0,
        imm: 0,
        disp: 0,
        len: 0,
        kind: K_SLOW,
        size: 0,
        sub: 0,
        reg: 0,
        mode: M_REG,
        rm: 0,
        index: NONE,
        scale: 0,
        seg: 0,
        rex: false,
        dst: 0,
    };

    /// Decode the instruction at `rip` from its first sixteen bytes. Follows
    /// `Cpu::step` and `Cpu::modrm` exactly, for the instructions it knows;
    /// anything else comes back as `K_SLOW`.
    fn decode(rip: u64, b: &[u8; 16]) -> Fast {
        let mut f = Fast::EMPTY;
        f.tag = rip;
        Self::fill(&mut f, rip, b);
        if f.kind == K_SLOW {
            // Bound to the opcode alone is not enough to refuse it again safely,
            // so the whole window is kept: any change sends it back to decode.
            f.len = 16;
        }
        let keep = KEEP[f.len as usize];
        f.raw = [
            u64::from_le_bytes(b[..8].try_into().unwrap()) & keep[0],
            u64::from_le_bytes(b[8..].try_into().unwrap()) & keep[1],
        ];
        f
    }

    fn fill(f: &mut Fast, rip: u64, b: &[u8; 16]) {
        let mut i = 0usize;
        let mut rex = 0u8;
        let mut opsz = false;
        // The last of `F3` and `F2` was `F3` (`step`'s `RepKind::Rep`).
        let mut f3 = false;
        // The same prefix loop as `step`: REX ends it.
        for _ in 0..15 {
            if i >= 15 {
                return;
            }
            match b[i] {
                0x66 => opsz = true,
                0xf3 => f3 = true,
                0xf2 => f3 = false,
                0x67 | 0xf0 | 0x2e | 0x36 | 0x3e | 0x26 => {}
                0x64 => f.seg = 1,
                0x65 => f.seg = 2,
                0x40..=0x4f => {
                    rex = b[i];
                    f.rex = true;
                }
                _ => break,
            }
            i += 1;
            if f.rex {
                break;
            }
        }
        let size: u8 = if rex & 8 != 0 {
            8
        } else if opsz {
            2
        } else {
            4
        };
        let op = b[i];
        i += 1;
        let rex_b = (rex & 1) << 3;

        // The pieces `fetch` gives, off the byte window; `None` past its end.
        let take = |at: usize, n: usize| -> Option<u64> {
            if at + n > 16 {
                return None;
            }
            let mut v = 0u64;
            for k in 0..n {
                v |= u64::from(b[at + k]) << (8 * k);
            }
            Some(v)
        };
        let imm_z = |at: usize, size: u8| -> Option<(u64, usize)> {
            if size == 2 {
                Some((take(at, 2)?, 2))
            } else {
                let v = take(at, 4)?;
                Some((if size == 8 { v as i32 as i64 as u64 } else { v }, 4))
            }
        };

        // ModRM, as `Cpu::modrm` reads it. Returns the index past it, and
        // whether the operand is RIP-relative (its address is fixed up below).
        let modrm = |f: &mut Fast, at: usize| -> Option<(usize, bool)> {
            let m = *b.get(at)?;
            let mut at = at + 1;
            let md = m >> 6;
            f.reg = ((m >> 3) & 7) | ((rex >> 2) & 1) << 3;
            let rm_field = m & 7;
            if md == 3 {
                f.mode = M_REG;
                f.rm = rm_field | rex_b;
                return Some((at, false));
            }
            f.mode = M_MEM;
            f.index = NONE;
            f.disp = 0;
            if rm_field == 4 {
                let sib = *b.get(at)?;
                at += 1;
                f.scale = sib >> 6;
                let index = ((sib >> 3) & 7) | ((rex >> 1) & 1) << 3;
                if index != 4 {
                    f.index = index;
                }
                if sib & 7 == 5 && md == 0 {
                    f.rm = NONE;
                    f.disp = take(at, 4)? as i32;
                    at += 4;
                } else {
                    f.rm = (sib & 7) | rex_b;
                }
            } else if rm_field == 5 && md == 0 {
                f.mode = M_ABS;
                f.disp = take(at, 4)? as i32;
                return Some((at + 4, true));
            } else {
                f.rm = rm_field | rex_b;
            }
            match md {
                1 => {
                    f.disp = f.disp.wrapping_add(i32::from(take(at, 1)? as i8));
                    at += 1;
                }
                2 => {
                    f.disp = f.disp.wrapping_add(take(at, 4)? as i32);
                    at += 4;
                }
                _ => {}
            }
            Some((at, false))
        };
        // The register a byte-sized register operand really lives in.
        let backing = |f: &Fast, n: u8, size: u8| -> u8 {
            if size == 1 && !f.rex && (4..8).contains(&n) {
                n - 4
            } else {
                n
            }
        };

        let mut riprel = false;
        let kind;
        let end;
        match op {
            0x00..=0x3f if op & 7 < 4 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                end = at;
                f.sub = op >> 3;
                f.size = if op & 1 == 0 { 1 } else { size };
                if op & 2 == 0 {
                    kind = K_ALU_RM_R;
                    f.dst = if f.mode == M_REG {
                        backing(f, f.rm, f.size)
                    } else {
                        0
                    };
                } else {
                    kind = K_ALU_R_RM;
                    f.dst = backing(f, f.reg, f.size);
                }
            }
            0x00..=0x3f if op & 7 < 6 => {
                f.sub = op >> 3;
                if op & 1 == 0 {
                    f.size = 1;
                    let Some(v) = take(i, 1) else { return };
                    f.imm = v;
                    end = i + 1;
                } else {
                    f.size = size;
                    let Some((v, n)) = imm_z(i, size) else { return };
                    f.imm = v;
                    end = i + n;
                }
                kind = K_ALU_ACC_IMM;
            }
            0x50..=0x57 => {
                f.reg = (op - 0x50) | rex_b;
                kind = K_PUSH;
                end = i;
            }
            0x58..=0x5f => {
                f.reg = (op - 0x58) | rex_b;
                f.dst = f.reg;
                kind = K_POP;
                end = i;
            }
            0x68 => {
                let Some(v) = take(i, 4) else { return };
                f.imm = v as i32 as i64 as u64;
                kind = K_PUSH_IMM;
                end = i + 4;
            }
            0x6a => {
                let Some(v) = take(i, 1) else { return };
                f.imm = v as i8 as i64 as u64;
                kind = K_PUSH_IMM;
                end = i + 1;
            }
            0x63 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                end = at;
                f.size = size;
                f.dst = f.reg;
                kind = K_MOVSXD;
            }
            0x70..=0x7f => {
                let Some(v) = take(i, 1) else { return };
                end = i + 1;
                f.sub = op - 0x70;
                f.target = rip
                    .wrapping_add(end as u64)
                    .wrapping_add(v as i8 as i64 as u64);
                kind = K_JCC;
            }
            0x80 | 0x81 | 0x83 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                f.sub = f.reg & 7;
                f.size = if op == 0x80 { 1 } else { size };
                match op {
                    0x80 => {
                        let Some(v) = take(at, 1) else { return };
                        f.imm = v;
                        end = at + 1;
                    }
                    0x81 => {
                        let Some((v, n)) = imm_z(at, size) else {
                            return;
                        };
                        f.imm = v;
                        end = at + n;
                    }
                    _ => {
                        let Some(v) = take(at, 1) else { return };
                        f.imm = v as i8 as i64 as u64;
                        end = at + 1;
                    }
                }
                f.dst = if f.mode == M_REG {
                    backing(f, f.rm, f.size)
                } else {
                    0
                };
                kind = K_ALU_RM_IMM;
            }
            0x84 | 0x85 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                end = at;
                f.size = if op == 0x84 { 1 } else { size };
                kind = K_TEST_RM_R;
            }
            0x88 | 0x89 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                end = at;
                f.size = if op == 0x88 { 1 } else { size };
                f.dst = if f.mode == M_REG {
                    backing(f, f.rm, f.size)
                } else {
                    0
                };
                kind = K_MOV_RM_R;
            }
            0x8a | 0x8b => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                end = at;
                f.size = if op == 0x8a { 1 } else { size };
                f.dst = backing(f, f.reg, f.size);
                kind = K_MOV_R_RM;
            }
            0x8d => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                end = at;
                f.size = size;
                f.dst = f.reg;
                kind = K_LEA;
            }
            0x90 if rex_b == 0 => {
                kind = K_NOP;
                end = i;
            }
            0xb0..=0xb7 => {
                f.reg = (op - 0xb0) | rex_b;
                f.size = 1;
                let Some(v) = take(i, 1) else { return };
                f.imm = v;
                end = i + 1;
                f.dst = backing(f, f.reg, 1);
                kind = K_MOV_R_IMM;
            }
            0xb8..=0xbf => {
                f.reg = (op - 0xb8) | rex_b;
                f.size = size;
                let Some(v) = take(i, size as usize) else {
                    return;
                };
                f.imm = v;
                end = i + size as usize;
                f.dst = f.reg;
                kind = K_MOV_R_IMM;
            }
            0xc3 => {
                kind = K_RET;
                end = i;
            }
            0xc6 | 0xc7 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                if op == 0xc6 {
                    f.size = 1;
                    let Some(v) = take(at, 1) else { return };
                    f.imm = v;
                    end = at + 1;
                } else {
                    f.size = size;
                    let Some((v, n)) = imm_z(at, size) else {
                        return;
                    };
                    f.imm = v;
                    end = at + n;
                }
                f.dst = if f.mode == M_REG {
                    backing(f, f.rm, f.size)
                } else {
                    0
                };
                kind = K_MOV_RM_IMM;
            }
            0xe8 | 0xe9 => {
                let Some(v) = take(i, 4) else { return };
                end = i + 4;
                f.target = rip
                    .wrapping_add(end as u64)
                    .wrapping_add(v as i32 as i64 as u64);
                kind = if op == 0xe8 { K_CALL } else { K_JMP };
            }
            0xeb => {
                let Some(v) = take(i, 1) else { return };
                end = i + 1;
                f.target = rip
                    .wrapping_add(end as u64)
                    .wrapping_add(v as i8 as i64 as u64);
                kind = K_JMP;
            }
            0x86 | 0x87 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                end = at;
                f.size = if op == 0x86 { 1 } else { size };
                f.dst = backing(f, f.reg, f.size);
                kind = K_XCHG;
            }
            // 0x90 without REX.B is NOP, above.
            0x90..=0x97 => {
                f.mode = M_REG;
                f.rm = (op - 0x90) | rex_b;
                f.reg = RAX as u8;
                f.size = size;
                f.dst = RAX as u8;
                end = i;
                kind = K_XCHG;
            }
            0xa8 | 0xa9 => {
                // TEST AL/eAX, imm: group 3's TEST on register 0.
                f.mode = M_REG;
                f.rm = RAX as u8;
                f.sub = 0;
                if op == 0xa8 {
                    f.size = 1;
                    let Some(v) = take(i, 1) else { return };
                    f.imm = v;
                    end = i + 1;
                } else {
                    f.size = size;
                    let Some((v, n)) = imm_z(i, size) else { return };
                    f.imm = v;
                    end = i + n;
                }
                f.dst = RAX as u8;
                kind = K_GROUP3;
            }
            0x69 | 0x6b => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                f.size = size;
                if op == 0x6b {
                    let Some(v) = take(at, 1) else { return };
                    f.imm = v as i8 as i64 as u64;
                    end = at + 1;
                } else if size == 2 {
                    let Some(v) = take(at, 2) else { return };
                    f.imm = v as i16 as i64 as u64;
                    end = at + 2;
                } else {
                    let Some(v) = take(at, 4) else { return };
                    f.imm = v as i32 as i64 as u64;
                    end = at + 4;
                }
                f.sub = 1;
                f.dst = f.reg;
                kind = K_IMUL;
            }
            0x98 | 0x99 => {
                f.size = size;
                f.sub = op - 0x98;
                f.dst = if op == 0x98 { RAX as u8 } else { RDX as u8 };
                end = i;
                kind = K_CVT;
            }
            0xf6 | 0xf7 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                f.size = if op == 0xf6 { 1 } else { size };
                f.sub = f.reg & 7;
                match f.sub {
                    0 | 1 => {
                        let (v, n) = if f.size == 1 {
                            let Some(v) = take(at, 1) else { return };
                            (v, 1)
                        } else {
                            let Some(vn) = imm_z(at, f.size) else { return };
                            vn
                        };
                        f.imm = v;
                        end = at + n;
                    }
                    _ => end = at,
                }
                f.dst = if f.mode == M_REG {
                    backing(f, f.rm, f.size)
                } else {
                    0
                };
                kind = K_GROUP3;
            }
            0xc0 | 0xc1 | 0xd0..=0xd3 => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                f.size = if op & 1 == 0 { 1 } else { size };
                f.sub = f.reg & 7;
                match op {
                    0xc0 | 0xc1 => {
                        let Some(v) = take(at, 1) else { return };
                        f.imm = v;
                        end = at + 1;
                    }
                    0xd0 | 0xd1 => {
                        f.imm = 1;
                        end = at;
                    }
                    _ => {
                        f.imm = SHIFT_BY_CL;
                        end = at;
                    }
                }
                f.dst = if f.mode == M_REG {
                    backing(f, f.rm, f.size)
                } else {
                    0
                };
                kind = K_SHIFT;
            }
            0xff => {
                let Some((at, rr)) = modrm(f, i) else { return };
                riprel = rr;
                end = at;
                // As `step`: CALL, JMP and PUSH take 64 bits whatever the prefixes.
                match f.reg & 7 {
                    0 | 1 => {
                        f.sub = f.reg & 7;
                        f.size = size;
                        f.dst = if f.mode == M_REG {
                            backing(f, f.rm, size)
                        } else {
                            0
                        };
                        kind = K_INCDEC;
                    }
                    2 => {
                        f.size = 8;
                        f.dst = RSP as u8;
                        kind = K_CALL_RM;
                    }
                    4 => {
                        f.size = 8;
                        kind = K_JMP_RM;
                    }
                    6 => {
                        f.size = 8;
                        f.dst = RSP as u8;
                        kind = K_PUSH_RM;
                    }
                    _ => return,
                }
            }
            0x0f => {
                let Some(&op2) = b.get(i) else { return };
                i += 1;
                match op2 {
                    0x80..=0x8f => {
                        let Some(v) = take(i, 4) else { return };
                        end = i + 4;
                        f.sub = op2 - 0x80;
                        f.target = rip
                            .wrapping_add(end as u64)
                            .wrapping_add(v as i32 as i64 as u64);
                        kind = K_JCC;
                    }
                    0xb6 | 0xb7 | 0xbe | 0xbf => {
                        let Some((at, rr)) = modrm(f, i) else { return };
                        riprel = rr;
                        end = at;
                        f.size = size;
                        f.sub = if op2 & 1 == 0 { 1 } else { 2 };
                        f.dst = f.reg;
                        kind = if op2 < 0xbe { K_MOVZX } else { K_MOVSX };
                    }
                    0x40..=0x4f | 0xaf | 0xbc | 0xbd => {
                        let Some((at, rr)) = modrm(f, i) else { return };
                        riprel = rr;
                        end = at;
                        f.size = size;
                        f.dst = f.reg;
                        (kind, f.sub) = match op2 {
                            0xaf => (K_IMUL, 0),
                            0xbc | 0xbd => (K_BITSCAN, (op2 - 0xbc) | u8::from(f3) << 1),
                            _ => (K_CMOV, op2 - 0x40),
                        };
                    }
                    0x28 | 0x29 | 0x6e | 0x6f | 0x7e | 0x7f | 0xd6 | 0xef => {
                        let Some((at, rr)) = modrm(f, i) else { return };
                        riprel = rr;
                        end = at;
                        f.size = if rex & 8 != 0 { 8 } else { 4 };
                        f.sub = match op2 {
                            0x28 | 0x6f => 0,
                            0x29 | 0x7f => 1,
                            0x6e => 2,
                            0x7e if f3 => 4,
                            0x7e => 3,
                            0xd6 => 5,
                            _ => 6,
                        };
                        // Only MOVD/MOVQ r/m, xmm writes a general register.
                        f.dst = if f.sub == 3 && f.mode == M_REG {
                            f.rm
                        } else {
                            0
                        };
                        kind = K_XMM;
                    }
                    0x90..=0x9f => {
                        let Some((at, rr)) = modrm(f, i) else { return };
                        riprel = rr;
                        end = at;
                        f.size = 1;
                        f.sub = op2 - 0x90;
                        f.dst = if f.mode == M_REG {
                            backing(f, f.rm, 1)
                        } else {
                            0
                        };
                        kind = K_SETCC;
                    }
                    // Multi-byte NOP and the hint NOPs (ENDBR64 is F3 0F 1E FA):
                    // `step` reads the ModRM and does nothing else.
                    0x18..=0x1f if f.seg == 0 => {
                        let Some((at, rr)) = modrm(f, i) else { return };
                        riprel = rr;
                        end = at;
                        kind = K_NOP;
                    }
                    _ => return,
                }
            }
            _ => return,
        }
        if end > 15 {
            return;
        }
        if riprel {
            f.target = rip
                .wrapping_add(end as u64)
                .wrapping_add(f.disp as i64 as u64);
        }
        f.len = end as u8;
        f.kind = kind;
    }
}

impl Cpu {
    /// Turn the decode-once fast path on or off. It is a cache: a machine runs
    /// the same either way, which is what the tests of it check.
    pub fn set_fast_path(&mut self, on: bool) {
        self.fast = on;
    }

    /// One instruction, by the fast path when its record is in the cache and
    /// still matches the bytes in memory; by [`Cpu::step`] otherwise.
    ///
    /// `Ok(true)` says the instruction was a quiet one: it took the fast path,
    /// touched no device and raised nothing. [`Cpu::run`] uses that to know
    /// nothing an interrupt check looks at can have changed.
    fn step_fast(&mut self) -> Result<bool, Halt> {
        if self.in_legacy() {
            return self.step_legacy();
        }
        if !self.fast {
            return self.step().map(|()| false);
        }
        self.noisy = false;
        let start = self.rip;
        let user = self.cpl == 3;
        let page = start & !0xfff;
        let paging = self.paging();
        // The translation `step` makes for its first byte. A TLB hit that
        // permits the fetch changes nothing, so it is answered here; anything
        // else — a miss to fill, a fault to latch — goes through the one
        // translator, and the TLB is left as `step` would leave it.
        let mut p = usize::MAX;
        if paging && self.fault.is_none() {
            let pcid = self.active_pcid();
            let t = &self.tlb[(page >> 12) as usize & (TLB_SETS - 1)];
            if t.valid
                && t.tag == page
                && t.gen == self.tlb_gen
                && t.pcid as usize == pcid
                && t.pgen == self.pcid_gen[pcid]
                && !(user && !t.user_ok)
                && !(t.no_exec && self.efer & EFER_NXE != 0)
            {
                p = (t.frame | (start & 0xfff)) as usize;
            }
        }
        if p == usize::MAX {
            p = self.translate_fetch(start, user) as usize;
        }
        if self.fault.is_some() || start & 0xfff > 0xff0 || p + 16 > self.ram.len() {
            // A fault, an instruction that may cross its page, or code outside
            // RAM: `step` does those.
            return self.step().map(|()| false);
        }
        // The code-page cache, refreshed as `fetch_u8` refreshes it.
        if paging {
            let pcid = self.active_pcid();
            if !(self.ifetch_gen == self.tlb_gen
                && self.ifetch_tag == page
                && self.ifetch_pcid as usize == pcid
                && self.ifetch_pgen == self.pcid_gen[pcid])
            {
                self.ifetch_tag = page;
                self.ifetch_frame = p as u64 & !0xfff;
                self.ifetch_gen = self.tlb_gen;
                self.ifetch_pcid = pcid as u16;
                self.ifetch_pgen = self.pcid_gen[pcid];
            }
        }
        let bytes: &[u8; 16] = self.ram[p..p + 16].try_into().unwrap();
        let w0 = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        if self.fast_cache.is_empty() {
            self.fast_cache = vec![Fast::EMPTY; FAST_SLOTS];
        }
        let slot = ((start ^ (start >> 14)) as usize) & (FAST_SLOTS - 1);
        let mut e = self.fast_cache[slot];
        let keep = KEEP[e.len as usize];
        if !(e.tag == start && w0 & keep[0] == e.raw[0] && w1 & keep[1] == e.raw[1]) {
            e = Fast::decode(start, bytes);
            self.fast_cache[slot] = e;
        }
        if e.kind == K_SLOW {
            return self.step().map(|()| false);
        }

        // What `step` leaves set, and what its helpers read.
        self.cur_seg = match e.seg {
            1 => Some(SegId::Fs),
            2 => Some(SegId::Gs),
            _ => None,
        };
        self.rex_present = e.rex;
        // All of this instruction that a fault would have to put back.
        let old_flags = self.rflags;
        let old_rsp = self.r[RSP];
        let old_dst = self.r[e.dst as usize];
        let next = start.wrapping_add(u64::from(e.len));
        self.rip = next;

        let size = e.size;
        let reg = e.reg as usize;
        let rm = match e.mode {
            M_REG => Rm::Reg(e.rm as usize),
            M_MEM => {
                let base = if e.rm == NONE {
                    0
                } else {
                    self.r[e.rm as usize]
                };
                let index = if e.index == NONE {
                    0
                } else {
                    self.r[e.index as usize] << e.scale
                };
                Rm::Mem(
                    base.wrapping_add(index)
                        .wrapping_add(e.disp as i64 as u64)
                        .wrapping_add(self.seg_base()),
                )
            }
            _ => Rm::Mem(e.target.wrapping_add(self.seg_base())),
        };
        let reg_value = |cpu: &Cpu| {
            if size == 1 {
                cpu.reg8(reg)
            } else {
                cpu.r[reg] & Self::mask(size)
            }
        };
        match e.kind {
            K_ALU_RM_R => {
                let (a, b) = (self.load_rm(rm, size), reg_value(self));
                let res = self.alu(e.sub, a, b, size);
                if e.sub != 7 {
                    self.store_rm(rm, size, res);
                }
            }
            K_ALU_R_RM => {
                let (a, b) = (reg_value(self), self.load_rm(rm, size));
                let res = self.alu(e.sub, a, b, size);
                if e.sub != 7 {
                    self.store_rm(Rm::Reg(reg), size, res);
                }
            }
            K_ALU_RM_IMM => {
                let a = self.load_rm(rm, size);
                let res = self.alu(e.sub, a, e.imm, size);
                if e.sub != 7 {
                    self.store_rm(rm, size, res);
                }
            }
            K_ALU_ACC_IMM => {
                let a = self.r[RAX] & Self::mask(size);
                let res = self.alu(e.sub, a, e.imm, size);
                if e.sub != 7 {
                    self.store_rm(Rm::Reg(RAX), size, res);
                }
            }
            K_TEST_RM_R => {
                let (a, b) = (self.load_rm(rm, size), reg_value(self));
                self.flags_logic(a & b, size);
            }
            K_MOV_RM_R => {
                let v = reg_value(self);
                self.store_rm(rm, size, v);
            }
            K_MOV_R_RM => {
                let v = self.load_rm(rm, size);
                self.store_rm(Rm::Reg(reg), size, v);
            }
            K_LEA => {
                if let Rm::Mem(a) = rm {
                    self.store_rm(Rm::Reg(reg), size, a & Self::mask(size));
                }
            }
            K_MOV_R_IMM => self.store_rm(Rm::Reg(reg), size, e.imm),
            K_MOV_RM_IMM => self.store_rm(rm, size, e.imm),
            K_MOVSXD => {
                let v = self.load_rm(rm, 4) as u32 as i32 as i64 as u64;
                self.store_rm(Rm::Reg(reg), size, v & Self::mask(size));
            }
            K_MOVZX => {
                let v = self.load_rm(rm, e.sub);
                self.store_rm(Rm::Reg(reg), size, v);
            }
            K_MOVSX => {
                let v = self.load_rm(rm, e.sub);
                let v = if e.sub == 1 {
                    v as i8 as i64 as u64
                } else {
                    v as i16 as i64 as u64
                };
                self.store_rm(Rm::Reg(reg), size, v & Self::mask(size));
            }
            K_JCC => {
                if self.cond(e.sub) {
                    self.rip = e.target;
                }
            }
            K_JMP => self.rip = e.target,
            K_CALL => {
                self.push(next);
                self.rip = e.target;
            }
            K_RET => {
                let v = self.pop();
                self.rip = v;
            }
            K_PUSH => {
                let v = self.r[reg];
                self.push(v);
            }
            K_PUSH_IMM => self.push(e.imm),
            K_POP => {
                let v = self.pop();
                self.r[reg] = v;
            }
            K_INCDEC => {
                let a = self.load_rm(rm, size);
                let sub = e.sub == 1;
                let r = if sub {
                    a.wrapping_sub(1)
                } else {
                    a.wrapping_add(1)
                };
                let cf = self.rflags & flag::CF;
                self.flags_arith(a, 1, r, size, sub);
                self.rflags = (self.rflags & !flag::CF) | cf;
                self.store_rm(rm, size, r);
            }
            K_CALL_RM => {
                let t = self.load_rm(rm, 8);
                self.push(next);
                self.rip = t;
            }
            K_JMP_RM => self.rip = self.load_rm(rm, 8),
            K_PUSH_RM => {
                let v = self.load_rm(rm, 8);
                self.push(v);
            }
            K_XCHG => {
                let a = self.load_rm(rm, size);
                let b = reg_value(self);
                self.store_rm(rm, size, b);
                self.store_rm(Rm::Reg(reg), size, a);
            }
            K_GROUP3 => {
                let m = Self::mask(size);
                match e.sub {
                    0 | 1 => {
                        let a = self.load_rm(rm, size);
                        self.flags_logic(a & e.imm, size);
                    }
                    2 => {
                        let a = self.load_rm(rm, size);
                        self.store_rm(rm, size, !a & m);
                    }
                    3 => {
                        let a = self.load_rm(rm, size) & m;
                        let r = a.wrapping_neg() & m;
                        self.flags_arith(0, a, r, size, true);
                        self.set(flag::CF, a != 0);
                        self.store_rm(rm, size, r);
                    }
                    // MUL, IMUL, DIV, IDIV, as `group3`: they write RAX and
                    // RDX, so nothing is written when the operand faulted.
                    sub => {
                        let a = self.r[RAX] & m;
                        let b = self.load_rm(rm, size) & m;
                        if self.fault.is_none() {
                            match sub {
                                4 => self.store_mul_result(u128::from(a) * u128::from(b), size),
                                5 => {
                                    let p = i128::from(sign_extend(a, size))
                                        * i128::from(sign_extend(b, size));
                                    self.store_imul_result(p, size);
                                }
                                6 => {
                                    let dividend = self.dividend(size);
                                    let q = dividend.checked_div(u128::from(b));
                                    match q {
                                        Some(q) if q <= u128::from(m) => {
                                            let r = dividend % u128::from(b);
                                            self.store_div_result(q as u64, r as u64, size);
                                        }
                                        // #DE: `step` raises it, reading the
                                        // operand again.
                                        _ => {
                                            self.rip = start;
                                            return self.step().map(|()| false);
                                        }
                                    }
                                }
                                _ => {
                                    let divisor = i128::from(sign_extend(b, size));
                                    let dividend = self.dividend_signed(size);
                                    let bits = u32::from(size) * 8;
                                    let q = dividend.checked_div(divisor);
                                    match q {
                                        Some(q)
                                            if q >= -(1i128 << (bits - 1))
                                                && q < (1i128 << (bits - 1)) =>
                                        {
                                            let r = dividend % divisor;
                                            self.store_div_result(q as u64, r as u64, size);
                                        }
                                        // #DE: `step` raises it, reading the
                                        // operand again.
                                        _ => {
                                            self.rip = start;
                                            return self.step().map(|()| false);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            K_SETCC => {
                let v = u64::from(self.cond(e.sub));
                self.store_rm(rm, 1, v);
            }
            K_XMM => {
                // As `sse_0f`; an XMM register is written only when the
                // operand read did not fault.
                let x = reg;
                match e.sub {
                    0 | 6 => {
                        let v = self.xmm_load_rm(rm);
                        if self.fault.is_none() {
                            self.xmm[x] = if e.sub == 0 { v } else { self.xmm[x] ^ v };
                        }
                    }
                    1 => self.xmm_store_rm(rm, self.xmm[x]),
                    2 | 4 => {
                        let v = if e.sub == 2 {
                            self.load_rm(rm, size)
                        } else {
                            self.xmm_load_rm_lo(rm, 8)
                        };
                        if self.fault.is_none() {
                            self.xmm[x] = u128::from(v);
                        }
                    }
                    3 => self.store_rm(rm, size, self.xmm[x] as u64),
                    _ => self.xmm_store_lo(rm, self.xmm[x] as u64, 8),
                }
            }
            K_CMOV => {
                let v = self.load_rm(rm, size);
                let v = if self.cond(e.sub) {
                    v
                } else {
                    self.r[reg] & Self::mask(size)
                };
                self.store_rm(Rm::Reg(reg), size, v);
            }
            K_IMUL => {
                let m = Self::mask(size);
                let (a, b) = if e.sub == 0 {
                    (self.r[reg] & m, self.load_rm(rm, size))
                } else {
                    (self.load_rm(rm, size), e.imm)
                };
                let full = i128::from(sign_extend(a, size)) * i128::from(sign_extend(b & m, size));
                let r = full as u64;
                self.store_rm(Rm::Reg(reg), size, r & m);
                self.set_imul_flags(full, r, size);
            }
            K_CVT => {
                if e.sub == 0 {
                    let v = match size {
                        8 => self.r[RAX] as i32 as i64 as u64,
                        2 => (self.r[RAX] as i8 as i16 as u16) as u64,
                        _ => self.r[RAX] as i16 as i32 as u32 as u64,
                    };
                    self.store_rm(Rm::Reg(RAX), size, v);
                } else {
                    let ext = if Self::sign(self.r[RAX], size) {
                        Self::mask(size)
                    } else {
                        0
                    };
                    self.store_rm(Rm::Reg(RDX), size, ext);
                }
            }
            K_BITSCAN => {
                let v = self.load_rm(rm, size) & Self::mask(size);
                let bits = u32::from(size) * 8;
                match e.sub {
                    0 | 1 => {
                        self.set(flag::ZF, v == 0);
                        if v != 0 {
                            let idx = if e.sub == 0 {
                                v.trailing_zeros()
                            } else {
                                63 - v.leading_zeros()
                            };
                            self.store_rm(Rm::Reg(reg), size, u64::from(idx));
                        }
                    }
                    _ => {
                        let r = if v == 0 {
                            bits
                        } else if e.sub == 2 {
                            v.trailing_zeros()
                        } else {
                            v.leading_zeros() - (64 - bits)
                        };
                        self.store_rm(Rm::Reg(reg), size, u64::from(r));
                        self.set(flag::CF, v == 0);
                        self.set(flag::ZF, r == 0);
                    }
                }
            }
            K_SHIFT => {
                let cnt = if e.imm == SHIFT_BY_CL {
                    (self.r[RCX] & 0xff) as u8
                } else {
                    e.imm as u8
                };
                self.shift_rotate(e.sub, rm, size, cnt);
            }
            _ => {}
        }
        // A page fault inside it: put back what it changed and vector the
        // fault, as `step` does from its snapshot.
        if let Some(pf) = self.fault.take() {
            self.rflags = old_flags;
            self.r[RSP] = old_rsp;
            self.r[e.dst as usize] = old_dst;
            self.rip = start;
            self.cr2 = pf.addr;
            self.raise_exception(VEC_PAGE_FAULT, pf.error, true);
            return Ok(false);
        }
        Ok(!self.noisy)
    }
}

/// `len` bytes of zeroed RAM, or `None` when there is not that much memory.
///
/// The memory is asked for as zeroed, not filled: a resume by name reads no page, and an
/// allocator that knows its memory is zero already (fresh pages, as the browser build's is told
/// in `holospaces-browser`) then touches none of it, so RAM the guest never reaches costs
/// neither time nor memory.
fn zeroed_ram(len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let layout = core::alloc::Layout::array::<u8>(len).ok()?;
    // SAFETY: `layout` has a non-zero size; a non-null result is `len` initialised (zero) bytes
    // from the global allocator with `u8`'s layout, which is what a `Vec<u8>` of that length
    // and capacity owns.
    unsafe {
        let p = alloc::alloc::alloc_zeroed(layout);
        (!p.is_null()).then(|| Vec::from_raw_parts(p, len, len))
    }
}

/// The first bytes of an x86-64 snapshot, and the version of its layout.
const SNAPSHOT_MAGIC: &[u8; 4] = b"HX64";
/// 2: the x87 unit's state follows the XMM registers. 6: the PIT's reload is
/// 32 bits (0 written is 65536), and a legacy PC's section may follow RAM.
const SNAPSHOT_VERSION: u32 = 6;
/// The first bytes of a manifest: a snapshot whose RAM and disk are names.
const MANIFEST_MAGIC: &[u8; 4] = b"HX6M";
/// The manifest's own version: 3 names the disk per 4 KiB block and writes
/// each index as its gap from the one before; 4 carries the network card; 5 the display; 6 its input;
/// 7 the PIT's 32-bit reload, and a legacy PC's section after RAM.
const MANIFEST_VERSION: u32 = 7;
/// RAM is written a page at a time, and a page of zeros is not written.
const SNAPSHOT_PAGE: usize = 4096;
/// The `PCID` generation table has one entry per 12-bit PCID.
const PCID_SLOTS: usize = 4096;

fn put8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}
fn put16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_bytes(out: &mut Vec<u8>, v: &[u8]) {
    put64(out, v.len() as u64);
    out.extend_from_slice(v);
}

impl Cpu {
    /// The whole machine as bytes — suspend. Every field that decides what the
    /// machine does next is here, the software TLB and the code-page cache
    /// included: they are caches, but a guest can observe a stale translation
    /// and the Accessed/Dirty bits a refill sets, so a machine resumed without
    /// them would not run as the suspended one would have (Law L1).
    ///
    /// RAM is written as its non-zero 4 KiB pages. The κ-disk and the workspace
    /// are written by the shared devices, as the RISC-V machine writes them. The
    /// network is not: its transports are live and outside the machine, so a
    /// resumed machine has none until one is attached again.
    ///
    /// The same machine state always gives the same bytes.
    #[must_use]
    pub fn snapshot(&self) -> Vec<u8> {
        // Measured first and allocated once: a growing buffer holds its old and
        // new copies together, which for a snapshot of a gibibyte or more is
        // more than a wasm32 machine's memory can spare.
        let mut len = 0usize;
        self.snapshot_to(&mut |b| len += b.len());
        let mut out = Vec::with_capacity(len);
        self.snapshot_to(&mut |b| out.extend_from_slice(b));
        out
    }

    /// [`Cpu::snapshot`], handed to `out` a piece at a time (a mebibyte or so)
    /// as it is written: the same bytes, in order, without the whole snapshot
    /// ever being held, so a machine whose RAM and disk together are most of
    /// the memory it may have can still be suspended.
    pub fn snapshot_to(&self, out: &mut dyn FnMut(&[u8])) {
        let mut s = super::Spill::to(out);
        self.snapshot_spill(&mut s);
        s.flush();
    }

    fn snapshot_spill(&self, s: &mut super::Spill) {
        assert!(
            self.pager.is_none(),
            "a machine resumed by name is snapshotted after Cpu::materialize"
        );
        let sys = self.sys();
        {
            let o = &mut s.buf;
            o.extend_from_slice(SNAPSHOT_MAGIC);
            put32(o, SNAPSHOT_VERSION);
            self.state_into(o);
        }
        match &sys.virtio {
            None => put8(&mut s.buf, 0),
            Some(dev) => {
                put8(&mut s.buf, 1);
                dev.snapshot_to(s);
            }
        }
        let o = &mut s.buf;
        match &sys.virtio9p {
            None => put8(o, 0),
            Some(dev) => {
                put8(o, 1);
                dev.snapshot_into(o);
            }
        }
        match &sys.virtionet {
            None => put8(o, 0),
            Some(dev) => {
                put8(o, 1);
                dev.registers_into(o);
            }
        }
        match &sys.display {
            None => put8(o, 0),
            Some(d) => {
                put8(o, 1);
                d.snapshot_into(o);
            }
        }
        for dev in &sys.input {
            match dev {
                None => put8(o, 0),
                Some(d) => {
                    put8(o, 1);
                    d.snapshot_into(o);
                }
            }
        }

        put64(o, self.ram.len() as u64);
        let live = self
            .ram
            .chunks(SNAPSHOT_PAGE)
            .filter(|p| p.iter().any(|b| *b != 0))
            .count();
        put64(o, live as u64);
        for (i, page) in self.ram.chunks(SNAPSHOT_PAGE).enumerate() {
            if page.iter().any(|b| *b != 0) {
                put64(&mut s.buf, i as u64);
                s.buf.extend_from_slice(page);
                s.spill();
            }
        }
        self.legacy_into(&mut s.buf);
    }

    /// A machine from the bytes [`Cpu::snapshot`] gave — resume. It snapshots to
    /// the same bytes, and from there runs as the suspended machine would have.
    ///
    /// # Errors
    ///
    /// [`SnapshotError`](super::SnapshotError) when the bytes are not a snapshot
    /// of this version, are cut short, or do not agree with themselves. Nothing
    /// is allocated from a length the bytes merely claim.
    pub fn restore(bytes: &[u8]) -> Result<Self, super::SnapshotError> {
        use super::SnapshotError::{Malformed, Truncated};
        let mut r = super::SnapshotReader::new(bytes);
        if r.bytes(4)? != SNAPSHOT_MAGIC || r.u32()? != SNAPSHOT_VERSION {
            return Err(Malformed);
        }
        let flag = |v: u8| match v {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Malformed),
        };
        let (mut cpu, mut sys) = Self::state_from(&mut r)?;

        sys.virtio = if flag(r.u8()?)? {
            Some(super::VirtioBlk::restore(&mut r)?)
        } else {
            None
        };
        sys.virtio9p = if flag(r.u8()?)? {
            Some(super::Virtio9p::restore(&mut r)?)
        } else {
            None
        };
        sys.virtionet = if flag(r.u8()?)? {
            Some(super::VirtioNet::restore(&mut r)?)
        } else {
            None
        };
        sys.display = if flag(r.u8()?)? {
            Some(Display::restore(&mut r)?)
        } else {
            None
        };
        for dev in &mut sys.input {
            *dev = if flag(r.u8()?)? {
                Some(Input::restore(&mut r)?)
            } else {
                None
            };
        }
        cpu.sys = Some(Box::new(sys));

        let len = usize::try_from(r.u64()?).map_err(|_| Malformed)?;
        let live = r.u64()?;
        let pages = len.div_ceil(SNAPSHOT_PAGE) as u64;
        // Every live page is still to be read, so a claim of more pages than
        // the bytes that are left can hold is refused before any RAM exists.
        if live > pages || live > (r.rest().len() / 8) as u64 {
            return Err(Truncated);
        }
        let mut ram = zeroed_ram(len).ok_or(Malformed)?;
        let mut next = 0u64;
        for _ in 0..live {
            let i = r.u64()?;
            // Pages ascend and none is all zeros, as `snapshot` writes them.
            if i < next || i >= pages {
                return Err(Malformed);
            }
            next = i + 1;
            let at = i as usize * SNAPSHOT_PAGE;
            let n = SNAPSHOT_PAGE.min(len - at);
            let page = r.bytes(n)?;
            if page.iter().all(|b| *b == 0) {
                return Err(Malformed);
            }
            ram[at..at + n].copy_from_slice(page);
        }
        let mut sys = cpu.sys.take().expect("the devices were read");
        cpu.legacy_from(&mut sys, &mut r, None)?;
        cpu.sys = Some(sys);
        if !r.rest().is_empty() {
            return Err(Malformed);
        }
        cpu.ram = ram;
        Ok(cpu)
    }

    /// Everything but the devices' media and RAM, in the order both snapshot
    /// forms share.
    fn state_into(&self, o: &mut Vec<u8>) {
        let sys = self.sys();
        for v in self.r {
            put64(o, v);
        }
        put64(o, self.rip);
        put64(o, self.rflags);
        put64(o, self.insns);
        for v in self.int_counts.iter() {
            put64(o, *v);
        }
        put64(o, self.mmu_stats.protection_faults);
        put64(o, self.mmu_stats.not_present_faults);
        put64(o, self.mmu_stats.tlb_revalidations);
        put64(o, self.mmu_stats.tlb_fills);
        for v in [self.cr0, self.cr2, self.cr3, self.cr4, self.efer] {
            put64(o, v);
        }
        for v in self.dr {
            put64(o, v);
        }
        for v in self.xmm {
            o.extend_from_slice(&v.to_le_bytes());
        }
        self.fpu.snapshot_into(o);
        for s in &self.seg {
            put16(o, s.selector);
            put64(o, s.base);
            put8(o, u8::from(s.long));
        }
        put8(o, self.cpl);
        put8(o, self.cur_seg.map_or(0xff, |s| s as u8));
        put8(o, u8::from(self.rex_present));
        put8(o, u8::from(self.sti_shadow));
        match self.fault {
            None => put8(o, 0),
            Some(f) => {
                put8(o, 1);
                put64(o, f.addr);
                put64(o, f.error);
            }
        }

        put64(o, self.tlb.len() as u64);
        for e in &self.tlb {
            put64(o, e.tag);
            put64(o, e.frame);
            put8(
                o,
                u8::from(e.writable)
                    | u8::from(e.user_ok) << 1
                    | u8::from(e.valid) << 2
                    | u8::from(e.no_exec) << 3,
            );
            put16(o, e.pcid);
            put64(o, e.gen);
            put64(o, e.pgen);
        }
        put64(o, self.tlb_gen);
        put64(o, self.ifetch_tag);
        put64(o, self.ifetch_frame);
        put64(o, self.ifetch_gen);
        put64(o, self.ifetch_pgen);
        put16(o, self.ifetch_pcid);
        put64(o, self.pcid_gen.len() as u64);
        for v in &self.pcid_gen {
            put64(o, *v);
        }

        put_bytes(o, &sys.uart.output);
        put_bytes(o, &sys.uart.input);
        put64(o, sys.uart.in_cursor as u64);
        for v in [
            sys.uart.lcr,
            sys.uart.ier,
            sys.uart.mcr,
            sys.uart.scratch,
            sys.uart.fcr,
        ] {
            put8(o, v);
        }
        put16(o, sys.uart.divisor);
        put8(o, u8::from(sys.uart.thre_pending));
        for v in sys.uart.dbg {
            put64(o, v);
        }

        put64(o, sys.idtr.0);
        put16(o, sys.idtr.1);
        put64(o, sys.gdtr.0);
        put16(o, sys.gdtr.1);
        put64(o, sys.tr_base);
        // A BTreeMap iterates in key order, so the bytes do not depend on the
        // order the guest wrote its MSRs in.
        put32(o, sys.msr.len() as u32);
        for (k, v) in &sys.msr {
            put32(o, *k);
            put64(o, *v);
        }

        put16(o, sys.pic.mask);
        put16(o, sys.pic.request);
        for v in [
            sys.pic.base_master,
            sys.pic.base_slave,
            sys.pic.init_master,
            sys.pic.init_slave,
        ] {
            put8(o, v);
        }

        put32(o, sys.pit.reload);
        put32(o, sys.pit.counter);
        put8(o, u8::from(sys.pit.write_hi));
        put8(o, u8::from(sys.pit.enabled));
        put8(o, u8::from(sys.pit.ch0_periodic));
        put16(o, sys.pit.ch2_reload);
        put32(o, sys.pit.ch2_counter);
        put8(o, u8::from(sys.pit.ch2_write_hi));
        put8(o, u8::from(sys.pit.ch2_gate));
        put8(o, u8::from(sys.pit.ch2_out));

        for v in [
            sys.lapic.svr,
            sys.lapic.lvt_timer,
            sys.lapic.initial_count,
            sys.lapic.current_count,
            sys.lapic.divide,
            sys.lapic.tpr,
        ] {
            put32(o, v);
        }
        for v in sys.lapic.irr.iter().chain(&sys.lapic.isr) {
            put64(o, *v);
        }

        put32(o, sys.ioapic.id);
        put32(o, sys.ioapic.ioregsel);
        for v in sys.ioapic.redir {
            put64(o, v);
        }

        put64(o, sys.tsc);
        put8(o, u8::from(sys.halted));
        put64(o, sys.rng);
        put64(o, sys.tdiv);
        put32(o, sys.pci_addr);
    }

    /// The dual of [`Cpu::state_into`]: a machine with no RAM and no devices yet.
    fn state_from(r: &mut super::SnapshotReader) -> Result<(Self, Sys), super::SnapshotError> {
        use super::SnapshotError::{Malformed, Truncated};
        let flag = |v: u8| match v {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Malformed),
        };
        let mut cpu = Cpu::new(0);

        for v in &mut cpu.r {
            *v = r.u64()?;
        }
        cpu.rip = r.u64()?;
        cpu.rflags = r.u64()?;
        cpu.insns = r.u64()?;
        for v in cpu.int_counts.iter_mut() {
            *v = r.u64()?;
        }
        cpu.mmu_stats.protection_faults = r.u64()?;
        cpu.mmu_stats.not_present_faults = r.u64()?;
        cpu.mmu_stats.tlb_revalidations = r.u64()?;
        cpu.mmu_stats.tlb_fills = r.u64()?;
        cpu.cr0 = r.u64()?;
        cpu.cr2 = r.u64()?;
        cpu.cr3 = r.u64()?;
        cpu.cr4 = r.u64()?;
        cpu.efer = r.u64()?;
        for v in &mut cpu.dr {
            *v = r.u64()?;
        }
        for v in &mut cpu.xmm {
            *v = u128::from_le_bytes(r.bytes(16)?.try_into().map_err(|_| Truncated)?);
        }
        cpu.fpu = fpu::Fpu::restore(r)?;
        for s in &mut cpu.seg {
            s.selector = r.u16()?;
            s.base = r.u64()?;
            s.long = flag(r.u8()?)?;
        }
        cpu.cpl = r.u8()?;
        cpu.cur_seg = match r.u8()? {
            0xff => None,
            0 => Some(SegId::Es),
            1 => Some(SegId::Cs),
            2 => Some(SegId::Ss),
            3 => Some(SegId::Ds),
            4 => Some(SegId::Fs),
            5 => Some(SegId::Gs),
            _ => return Err(Malformed),
        };
        cpu.rex_present = flag(r.u8()?)?;
        cpu.sti_shadow = flag(r.u8()?)?;
        cpu.fault = if flag(r.u8()?)? {
            Some(PageFault {
                addr: r.u64()?,
                error: r.u64()?,
            })
        } else {
            None
        };

        if r.u64()? != TLB_SETS as u64 {
            return Err(Malformed);
        }
        for e in &mut cpu.tlb {
            e.tag = r.u64()?;
            e.frame = r.u64()?;
            let bits = r.u8()?;
            if bits > 0xf {
                return Err(Malformed);
            }
            e.writable = bits & 1 != 0;
            e.user_ok = bits & 2 != 0;
            e.valid = bits & 4 != 0;
            e.no_exec = bits & 8 != 0;
            e.pcid = r.u16()?;
            e.gen = r.u64()?;
            e.pgen = r.u64()?;
        }
        cpu.tlb_gen = r.u64()?;
        cpu.ifetch_tag = r.u64()?;
        cpu.ifetch_frame = r.u64()?;
        cpu.ifetch_gen = r.u64()?;
        cpu.ifetch_pgen = r.u64()?;
        cpu.ifetch_pcid = r.u16()?;
        if r.u64()? != PCID_SLOTS as u64 || cpu.pcid_gen.len() != PCID_SLOTS {
            return Err(Malformed);
        }
        for v in &mut cpu.pcid_gen {
            *v = r.u64()?;
        }

        let mut sys = Sys::new();
        let take = |r: &mut super::SnapshotReader| -> Result<Vec<u8>, super::SnapshotError> {
            let n = usize::try_from(r.u64()?).map_err(|_| Malformed)?;
            Ok(r.bytes(n)?.to_vec())
        };
        sys.uart.output = take(r)?;
        sys.uart.input = take(r)?;
        sys.uart.in_cursor = usize::try_from(r.u64()?).map_err(|_| Malformed)?;
        if sys.uart.in_cursor > sys.uart.input.len() {
            return Err(Malformed);
        }
        sys.uart.lcr = r.u8()?;
        sys.uart.ier = r.u8()?;
        sys.uart.mcr = r.u8()?;
        sys.uart.scratch = r.u8()?;
        sys.uart.fcr = r.u8()?;
        sys.uart.divisor = r.u16()?;
        sys.uart.thre_pending = flag(r.u8()?)?;
        for v in &mut sys.uart.dbg {
            *v = r.u64()?;
        }

        sys.idtr = (r.u64()?, r.u16()?);
        sys.gdtr = (r.u64()?, r.u16()?);
        sys.tr_base = r.u64()?;
        sys.msr.clear();
        let mut last = None;
        for _ in 0..r.u32()? {
            let k = r.u32()?;
            // Keys ascend, as `snapshot` writes them: one machine, one encoding.
            if last.is_some_and(|l| k <= l) {
                return Err(Malformed);
            }
            last = Some(k);
            sys.msr.insert(k, r.u64()?);
        }

        sys.pic.mask = r.u16()?;
        sys.pic.request = r.u16()?;
        sys.pic.base_master = r.u8()?;
        sys.pic.base_slave = r.u8()?;
        sys.pic.init_master = r.u8()?;
        sys.pic.init_slave = r.u8()?;

        sys.pit.reload = r.u32()?;
        sys.pit.counter = r.u32()?;
        sys.pit.write_hi = flag(r.u8()?)?;
        sys.pit.enabled = flag(r.u8()?)?;
        sys.pit.ch0_periodic = flag(r.u8()?)?;
        sys.pit.ch2_reload = r.u16()?;
        sys.pit.ch2_counter = r.u32()?;
        sys.pit.ch2_write_hi = flag(r.u8()?)?;
        sys.pit.ch2_gate = flag(r.u8()?)?;
        sys.pit.ch2_out = flag(r.u8()?)?;

        sys.lapic.svr = r.u32()?;
        sys.lapic.lvt_timer = r.u32()?;
        sys.lapic.initial_count = r.u32()?;
        sys.lapic.current_count = r.u32()?;
        sys.lapic.divide = r.u32()?;
        sys.lapic.tpr = r.u32()?;
        for v in &mut sys.lapic.irr {
            *v = r.u64()?;
        }
        for v in &mut sys.lapic.isr {
            *v = r.u64()?;
        }

        sys.ioapic.id = r.u32()?;
        sys.ioapic.ioregsel = r.u32()?;
        for v in &mut sys.ioapic.redir {
            *v = r.u64()?;
        }

        sys.tsc = r.u64()?;
        sys.halted = flag(r.u8()?)?;
        sys.rng = r.u64()?;
        sys.tdiv = r.u64()?;
        sys.pci_addr = r.u32()?;
        Ok((cpu, sys))
    }

    /// Suspend to names. The manifest this returns holds the machine's state and,
    /// in place of RAM and the disk, the BLAKE3 name of each non-zero 4 KiB page
    /// and each occupied sector; the pages and sectors themselves are put in
    /// `store`. Content the store already holds costs nothing more, so a second
    /// suspend of the same machine — or of another machine booted from the same
    /// image — stores only what differs.
    ///
    /// The same machine state always gives the same manifest.
    ///
    /// # Errors
    ///
    /// The store's error, if a page or sector could not be put.
    pub fn suspend_into(
        &self,
        store: &dyn hologram_space::KappaStore,
    ) -> Result<Vec<u8>, hologram_space::StoreError> {
        use hologram_space::StoreError;
        assert!(
            self.pager.is_none(),
            "a machine resumed by name is suspended after Cpu::materialize"
        );
        let sys = self.sys();
        let mut out = Vec::new();
        let o = &mut out;
        o.extend_from_slice(MANIFEST_MAGIC);
        put32(o, MANIFEST_VERSION);
        self.state_into(o);
        match &sys.virtio {
            None => put8(o, 0),
            Some(dev) => {
                put8(o, 1);
                dev.names_into(store, o)?;
            }
        }
        match &sys.virtio9p {
            None => put8(o, 0),
            Some(dev) => {
                put8(o, 1);
                dev.snapshot_into(o);
            }
        }
        match &sys.virtionet {
            None => put8(o, 0),
            Some(dev) => {
                put8(o, 1);
                dev.registers_into(o);
            }
        }
        match &sys.display {
            None => put8(o, 0),
            Some(d) => {
                put8(o, 1);
                d.snapshot_into(o);
            }
        }
        for dev in &sys.input {
            match dev {
                None => put8(o, 0),
                Some(d) => {
                    put8(o, 1);
                    d.snapshot_into(o);
                }
            }
        }
        put64(o, self.ram.len() as u64);
        let live = self
            .ram
            .chunks(SNAPSHOT_PAGE)
            .filter(|p| p.iter().any(|b| *b != 0))
            .count();
        put64(o, live as u64);
        let mut next = 0u64;
        for (i, page) in self.ram.chunks(SNAPSHOT_PAGE).enumerate() {
            if page.iter().any(|b| *b != 0) {
                let k = store.put("blake3", page)?;
                let digest = hologram_space::piece::blake3_digest(&k)
                    .map_err(|_| StoreError::UnknownAxis)?;
                super::put_leb(o, i as u64 - next);
                o.extend_from_slice(&digest);
                next = i as u64 + 1;
            }
        }
        self.legacy_names_into(store, o)?;
        Ok(out)
    }

    /// Suspend to names, each piece handed to `emit` (its name, its bytes) the
    /// first time it is reached, instead of being put in a store: the manifest
    /// is [`Cpu::suspend_into`]'s, byte for byte, and `emit` sees exactly the
    /// pieces that store would hold, each once, in the order the manifest is
    /// written. Nothing of RAM or the disk is copied on the way, so a machine
    /// whose RAM and disk are most of the memory it may have can be suspended.
    /// A legacy PC's disks are named first ([`Cpu::pc_name_disks`]).
    ///
    /// # Errors
    ///
    /// What `emit` returned, if it failed.
    pub fn suspend_named_to<F>(&mut self, emit: F) -> Result<Vec<u8>, hologram_space::StoreError>
    where
        F: FnMut(&hologram_space::KappaLabel71, &[u8]) -> Result<(), hologram_space::StoreError>
            + Send,
    {
        self.suspend_named_missing_to(emit, |_| false)
    }

    /// [`Cpu::suspend_named_to`] toward a place that already holds some
    /// pieces: `held(name)` says whether it holds the piece of that name. A
    /// piece it holds is not handed to `emit`, and a disk block the guest has
    /// not written since the disk was named (a machine resumed by name: every
    /// block it has not written) is named from its name alone, so its bytes
    /// are never fetched. The manifest is [`Cpu::suspend_named_to`]'s, byte
    /// for byte; `emit` sees exactly the pieces of that suspend `held` denies,
    /// each once, in the same order.
    ///
    /// # Errors
    ///
    /// What `emit` returned, if it failed.
    pub fn suspend_named_missing_to<F, H>(
        &mut self,
        emit: F,
        held: H,
    ) -> Result<Vec<u8>, hologram_space::StoreError>
    where
        F: FnMut(&hologram_space::KappaLabel71, &[u8]) -> Result<(), hologram_space::StoreError>
            + Send,
        H: FnMut(&hologram_space::KappaLabel71) -> bool + Send,
    {
        let sink = Sink {
            seen: spin::Mutex::new(alloc::collections::BTreeSet::new()),
            emit: spin::Mutex::new(emit),
            held: spin::Mutex::new(held),
        };
        self.pc_name_disks(&sink)?;
        self.suspend_into(&sink)
    }

    /// Resume from the manifest [`Cpu::suspend_into`] gave, over the store it
    /// suspended into. RAM is read from the store, and every page is hashed again
    /// and refused unless it is what its name names (Law L5). The disk is not
    /// read: it is rebuilt as names over the store, which the machine then owns,
    /// and a sector is fetched when the guest first reads it.
    ///
    /// # Errors
    ///
    /// [`ResumeError`](super::ResumeError): the manifest is not one this
    /// emulator wrote, or named content is missing, or is not what its name
    /// names, or the store failed.
    pub fn resume_from(
        manifest: &[u8],
        store: Box<dyn hologram_space::KappaStore>,
    ) -> Result<Self, super::ResumeError> {
        Ok(Self::resume_named(manifest, store, true)?.0)
    }

    /// The manifest read back: the machine, and the names of the RAM pages it
    /// did not read (all of them when `eager` is false, none when true).
    fn resume_named(
        manifest: &[u8],
        store: Box<dyn hologram_space::KappaStore>,
        eager: bool,
    ) -> Result<(Self, BTreeMap<u64, [u8; 32]>), super::ResumeError> {
        use super::ResumeError;
        let mut names = BTreeMap::new();
        use super::SnapshotError::{Malformed, Truncated};
        let mut r = super::SnapshotReader::new(manifest);
        if r.bytes(4)? != MANIFEST_MAGIC || r.u32()? != MANIFEST_VERSION {
            return Err(Malformed.into());
        }
        let flag = |v: u8| match v {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Malformed),
        };
        let (mut cpu, mut sys) = Self::state_from(&mut r)?;
        // The disk takes the store; a machine with no disk leaves it here. Either
        // way the pages are read from that one store.
        let mut spare = Some(store);
        sys.virtio = if flag(r.u8()?)? {
            let store = spare.take().expect("the store is taken once");
            Some(super::VirtioBlk::restore_named(&mut r, store)?)
        } else {
            None
        };
        sys.virtio9p = if flag(r.u8()?)? {
            Some(super::Virtio9p::restore(&mut r)?)
        } else {
            None
        };
        sys.virtionet = if flag(r.u8()?)? {
            Some(super::VirtioNet::restore(&mut r)?)
        } else {
            None
        };
        sys.display = if flag(r.u8()?)? {
            Some(Display::restore(&mut r)?)
        } else {
            None
        };
        for dev in &mut sys.input {
            *dev = if flag(r.u8()?)? {
                Some(Input::restore(&mut r)?)
            } else {
                None
            };
        }
        let pages: &dyn hologram_space::KappaStore = match (&sys.virtio, &spare) {
            (Some(dev), _) => dev.disk.store.as_ref(),
            (None, Some(store)) => store.as_ref(),
            (None, None) => unreachable!("the store is taken only by a disk"),
        };

        let len = usize::try_from(r.u64()?).map_err(|_| Malformed)?;
        let live = r.u64()?;
        let pages_total = len.div_ceil(SNAPSHOT_PAGE) as u64;
        if live > pages_total || live > (r.rest().len() / 33) as u64 {
            return Err(Truncated.into());
        }
        let mut ram = zeroed_ram(len).ok_or(Malformed)?;
        let mut next = 0u64;
        for _ in 0..live {
            let i = next.checked_add(r.leb()?).ok_or(Malformed)?;
            if i >= pages_total {
                return Err(Malformed.into());
            }
            next = i + 1;
            let digest: [u8; 32] = r.bytes(32)?.try_into().map_err(|_| Truncated)?;
            if !eager {
                names.insert(i, digest);
                continue;
            }
            let k = hologram_space::piece::blake3_kappa(&digest);
            let bytes = pages
                .get(&k)
                .map_err(ResumeError::Store)?
                .ok_or(ResumeError::Missing)?;
            let page: &[u8] = bytes.as_ref();
            let at = i as usize * SNAPSHOT_PAGE;
            let n = SNAPSHOT_PAGE.min(len - at);
            if page.len() != n || hologram_space::kappa::address_bytes(page) != k {
                return Err(ResumeError::Mismatch);
            }
            if page.iter().all(|b| *b == 0) {
                return Err(Malformed.into());
            }
            ram[at..at + n].copy_from_slice(page);
        }
        cpu.legacy_from(&mut sys, &mut r, spare.take())?;
        if !r.rest().is_empty() {
            return Err(Malformed.into());
        }
        cpu.ram = ram;
        cpu.sys = Some(Box::new(sys));
        Ok((cpu, names))
    }
}

/// A store that keeps nothing: each piece put in it the first time is handed
/// to `emit`, unless `held` says the place it goes holds it already, and only
/// its name is remembered ([`Cpu::suspend_named_missing_to`]). It contains
/// what it was given and what `held` holds, so a named disk block either
/// holds is not read to be named.
struct Sink<F, H> {
    seen: spin::Mutex<alloc::collections::BTreeSet<[u8; 32]>>,
    emit: spin::Mutex<F>,
    held: spin::Mutex<H>,
}

impl<F, H> hologram_space::KappaStore for Sink<F, H>
where
    F: FnMut(&hologram_space::KappaLabel71, &[u8]) -> Result<(), hologram_space::StoreError> + Send,
    H: FnMut(&hologram_space::KappaLabel71) -> bool + Send,
{
    fn put(
        &self,
        axis: &str,
        bytes: &[u8],
    ) -> Result<hologram_space::KappaLabel71, hologram_space::StoreError> {
        if axis != "blake3" {
            return Err(hologram_space::StoreError::UnknownAxis);
        }
        let k = hologram_space::kappa::address_bytes(bytes);
        let digest = hologram_space::piece::blake3_digest(&k)
            .map_err(|_| hologram_space::StoreError::UnknownAxis)?;
        if self.seen.lock().insert(digest) && !(self.held.lock())(&k) {
            (self.emit.lock())(&k, bytes)?;
        }
        Ok(k)
    }
    fn get(
        &self,
        _kappa: &hologram_space::KappaLabel71,
    ) -> Result<Option<hologram_space::Bytes>, hologram_space::StoreError> {
        Ok(None)
    }
    fn contains(&self, kappa: &hologram_space::KappaLabel71) -> bool {
        hologram_space::piece::blake3_digest(kappa).is_ok_and(|d| self.seen.lock().contains(&d))
            || (self.held.lock())(kappa)
    }
    fn pin(&self, _kappa: &hologram_space::KappaLabel71) -> Result<(), hologram_space::StoreError> {
        Ok(())
    }
    fn unpin(
        &self,
        _kappa: &hologram_space::KappaLabel71,
    ) -> Result<(), hologram_space::StoreError> {
        Ok(())
    }
    fn iterate(&self) -> Vec<hologram_space::KappaLabel71> {
        self.seen
            .lock()
            .iter()
            .map(hologram_space::piece::blake3_kappa)
            .collect()
    }
    fn pinned_roots(&self) -> Vec<hologram_space::KappaLabel71> {
        Vec::new()
    }
    fn approximate_count(&self) -> usize {
        self.seen.lock().len()
    }
    fn approximate_bytes(&self) -> u64 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Load + run a flat x86-64 code blob; assert it stopped cleanly.
    fn run(code: &[u8]) -> Cpu {
        let mut cpu = Cpu::new(64 * 1024);
        cpu.load_at(0, code);
        let h = cpu.run(100_000);
        assert!(
            matches!(h, Halt::Halted | Halt::OutOfBudget),
            "unexpected halt: {h:?}"
        );
        cpu
    }

    /// The tablet's range read as the driver reads it, a 32-bit field at a time:
    /// 0..TABLET_MAX, not the low byte of each.
    #[test]
    fn the_tablet_range_reads_whole() {
        let mut tablet = Input::new(true);
        assert!(!tablet.write(0x100, 0x12)); // select ABS_INFO
        assert!(!tablet.write(0x101, 0x00)); // ABS_X
        assert_eq!(tablet.read(0x102, 1), 20);
        assert_eq!(tablet.read(0x108, 4), 0);
        assert_eq!(tablet.read(0x10c, 4), u64::from(TABLET_MAX));
        assert_eq!(tablet.read(0x10c, 1), u64::from(TABLET_MAX & 0xff));
        assert!(!tablet.write(0x100, 0x01)); // ID_NAME, byte by byte
        assert_eq!(tablet.read(0x108, 1), u64::from(b'h'));
    }

    /// A machine run in pieces that end at each idle `HLT` is the machine
    /// run in one piece: stopping there changes nothing.
    #[test]
    fn stopping_at_an_idle_halt_changes_nothing() {
        // sti ; top: inc rax ; hlt ; jmp top
        let code = [0xfb, 0x48, 0xff, 0xc0, 0xf4, 0xeb, 0xfa];
        let build = || {
            let mut cpu = Cpu::new(64 * 1024);
            cpu.load_at(0, &code);
            cpu
        };
        const STEPS: u64 = 1000;
        let mut whole = build();
        assert_eq!(whole.run(STEPS), Halt::OutOfBudget);
        let mut pieces = build();
        let mut idles = 0;
        while pieces.insns < STEPS {
            let (halt, idle) = pieces.run_until_idle(STEPS - pieces.insns);
            assert_eq!(halt, Halt::OutOfBudget);
            if idle {
                idles += 1;
            }
        }
        assert!(idles > 300, "it stopped at the halts: {idles}");
        assert_eq!(pieces.insns, whole.insns);
        assert_eq!(pieces.r, whole.r);
        assert_eq!(pieces.rip, whole.rip);
        assert_eq!(pieces.rflags, whole.rflags);
        assert!(pieces.ram == whole.ram);
        // And `run` itself never stops early.
        let mut plain = build();
        assert_eq!(plain.run(STEPS), Halt::OutOfBudget);
        assert_eq!(plain.insns, STEPS);
    }

    #[test]
    fn adds_two_registers() {
        // mov rax,5 ; mov rbx,7 ; add rax,rbx ; hlt
        let code = [
            0x48, 0xc7, 0xc0, 0x05, 0, 0, 0, // mov rax, 5
            0x48, 0xc7, 0xc3, 0x07, 0, 0, 0, // mov rbx, 7
            0x48, 0x01, 0xd8, // add rax, rbx
            0xf4, // hlt
        ];
        assert_eq!(run(&code).reg(0), 12);
    }

    #[test]
    fn countdown_loop_sets_the_zero_flag() {
        // mov rcx,3 ; (dec rcx ; jnz -5) ; hlt  — a real branch loop
        let code = [
            0x48, 0xc7, 0xc1, 0x03, 0, 0, 0, // mov rcx, 3
            0x48, 0xff, 0xc9, // dec rcx
            0x75, 0xfb, // jnz -5 (back to dec)
            0xf4, // hlt
        ];
        let cpu = run(&code);
        assert_eq!(cpu.reg(1), 0, "the loop ran to zero");
        assert!(cpu.rflags() & flag::ZF != 0, "ZF set at zero");
    }

    #[test]
    fn writes_to_the_serial_console() {
        // mov dx,0x3f8 ; mov al,'h' ; out dx,al ; mov al,'i' ; out dx,al ; hlt
        let code = [
            0x66, 0xba, 0xf8, 0x03, // mov dx, 0x3f8 (the 16550 THR port)
            0xb0, b'h', 0xee, // mov al,'h' ; out dx,al
            0xb0, b'i', 0xee, // mov al,'i' ; out dx,al
            0xf4, // hlt
        ];
        assert_eq!(run(&code).console(), b"hi");
    }

    #[test]
    fn long_mode_paging_translates_through_four_levels() {
        // Build a 4 KiB-page mapping VA 0 → PA 0x5000 through PML4→PDPT→PD→PT
        // (entry 0 of each table, the tables at 0x1000/0x2000/0x3000/0x4000), then
        // enable long-mode paging and check translation honours it.
        let mut cpu = Cpu::new(64 * 1024);
        let put = |cpu: &mut Cpu, at: usize, e: u64| {
            cpu.ram[at..at + 8].copy_from_slice(&e.to_le_bytes());
        };
        put(&mut cpu, 0x1000, 0x2000 | 1); // PML4[0] → PDPT, present
        put(&mut cpu, 0x2000, 0x3000 | 1); // PDPT[0] → PD
        put(&mut cpu, 0x3000, 0x4000 | 1); // PD[0]   → PT
        put(&mut cpu, 0x4000, 0x5000 | 1); // PT[0]   → frame 0x5000
        cpu.cr3 = 0x1000;
        cpu.cr4 = 1 << 5; // PAE
        cpu.efer = 1 << 8; // LME
        assert_eq!(cpu.translate(0x123), 0x123, "paging off → identity");
        cpu.cr0 = 1 << 31; // PG → paging on
        assert_eq!(cpu.translate(0x123), 0x5123, "VA 0x123 maps to PA 0x5123");
        // A write through the VA lands at the physical frame (rd/wr translate).
        cpu.wr(0x40, 4, 0xdead_beef);
        assert_eq!(
            cpu.rd_phys(0x5040, 4),
            0xdead_beef,
            "the write hit frame 0x5000"
        );
    }

    /// The software TLB caches a page's R/W permission, but the kernel can upgrade
    /// a page RO→RW (COW / dirty / access-flag set) and — seeing the live PTE
    /// already permits the access — never re-flush. A naive cache would then fault
    /// forever on that stale `writable=false` (the `fork`/exec COW storm that
    /// stalls a real busybox boot). The MMU must re-validate a TLB-sourced
    /// permission denial against the live page tables before faulting, exactly as
    /// qemu's hardware TLB stays coherent. This reproduces the upgrade-without-flush
    /// and asserts the write then succeeds (no infinite fault loop).
    #[test]
    fn software_tlb_revalidates_stale_write_permission() {
        let mut cpu = Cpu::new(256 * 1024);
        let put = |cpu: &mut Cpu, at: usize, e: u64| {
            cpu.ram[at..at + 8].copy_from_slice(&e.to_le_bytes());
        };
        // VA 0 → frame 0x6000 through PML4→PDPT→PD→PT; upper entries present+RW,
        // the leaf present but **read-only** (RW=0) — a supervisor page.
        put(&mut cpu, 0x1000, 0x2000 | 0b11);
        put(&mut cpu, 0x2000, 0x3000 | 0b11);
        put(&mut cpu, 0x3000, 0x4000 | 0b11);
        put(&mut cpu, 0x4000, 0x6000 | 0b001); // leaf: present, RW=0
        cpu.cr3 = 0x1000;
        cpu.cr4 = 1 << 5; // PAE
        cpu.efer = 1 << 8; // LME
        cpu.cr0 = (1 << 31) | CR0_WP; // PG | WP (enforce RW for supervisor too)
        cpu.cpl = 0;

        // A read caches the translation with writable=false.
        let _ = cpu.rd(0x10, 4);
        assert!(cpu.fault.is_none(), "reading a present page does not fault");

        // A write to the read-only page faults (the COW edge), as on real hardware.
        cpu.wr(0x10, 4, 0x1111_2222);
        assert!(
            cpu.fault.is_some(),
            "a write to a read-only page faults (COW)"
        );
        cpu.fault = None; // ...the kernel's #PF handler runs.

        // The kernel upgrades the leaf RO→RW but does NOT flush our software TLB
        // (it relies on the spurious-fault path; the live PTE now permits the write).
        put(&mut cpu, 0x4000, 0x6000 | 0b011); // leaf: present, RW=1

        // The write must now succeed — the MMU re-walks on the stale denial and sees
        // the live PTE permits it — instead of faulting forever on the stale entry.
        cpu.wr(0x10, 4, 0x1111_2222);
        assert!(
            cpu.fault.is_none(),
            "after RO→RW upgrade the write succeeds (no stale-TLB COW fault storm)"
        );
        assert_eq!(
            cpu.rd_phys(0x6010, 4),
            0x1111_2222,
            "the write landed at the frame, not the phys-0 fault scratch"
        );
    }

    #[test]
    fn mov_cr_and_wrmsr_set_up_long_mode() {
        // mov rax, 0x1000 ; mov cr3, rax ; mov rax, 0x20 ; mov cr4, rax ;
        // mov ecx,0xC0000080 ; mov eax,0x100 ; xor edx,edx ; wrmsr ; rdmsr ; hlt
        let code = [
            0x48, 0xc7, 0xc0, 0x00, 0x10, 0, 0, // mov rax, 0x1000
            0x0f, 0x22, 0xd8, // mov cr3, rax
            0xb9, 0x80, 0x00, 0x00, 0xc0, // mov ecx, 0xC0000080
            0xb8, 0x00, 0x01, 0x00, 0x00, // mov eax, 0x100 (LME)
            0x31, 0xd2, // xor edx, edx
            0x0f, 0x30, // wrmsr → EFER = 0x100
            0x0f, 0x32, // rdmsr → eax = EFER low
            0xf4, // hlt
        ];
        let cpu = run(&code);
        assert_eq!(cpu.cr3, 0x1000, "mov cr3 installed the PML4 base");
        assert_eq!(cpu.efer, 0x100, "wrmsr set EFER.LME");
        assert_eq!(
            cpu.reg(0) & 0xffff_ffff,
            0x100,
            "rdmsr read EFER back into eax"
        );
    }

    #[test]
    fn call_and_ret_use_the_stack() {
        // call +1 (push ret, jump over) ; hlt ; (target:) ret would pop — instead
        // verify push/pop directly: mov rax,0x1234 ; push rax ; pop rbx ; hlt
        let code = [
            0x48, 0xc7, 0xc0, 0x34, 0x12, 0, 0,    // mov rax, 0x1234
            0x50, // push rax
            0x5b, // pop rbx
            0xf4, // hlt
        ];
        assert_eq!(run(&code).reg(3), 0x1234);
    }

    // The tests below pin behaviour measured against a host processor (issue
    // #162): each expected value is what an x86-64 processor produced for the
    // same bytes, and each failed before its fix.

    #[test]
    fn a_false_32_bit_cmov_clears_the_upper_half() {
        let code = [
            0x48, 0xba, 0x01, 0, 0, 0, 0, 0, 0, 0x80, // mov rdx, 0x8000000000000001
            0x31, 0xc0, // xor eax, eax (ZF = 1)
            0x0f, 0x45, 0xd0, // cmovne edx, eax (not taken)
            0xf4,
        ];
        assert_eq!(run(&code).reg(2), 1);
    }

    #[test]
    fn a_32_bit_shift_by_zero_clears_the_upper_half() {
        let code = [
            0x48, 0xc7, 0xc0, 0x00, 0x00, 0x00, 0x80, // mov rax, 0xffffffff80000000
            0x48, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x80, // mov rbx, 0xffffffff80000000
            0xc1, 0xe8, 0x00, // shr eax, 0
            0x0f, 0xa4, 0xc3, 0x20, // shld ebx, eax, 32 (the count masks to 0)
            0xf4,
        ];
        let cpu = run(&code);
        assert_eq!(cpu.reg(0), 0x8000_0000);
        assert_eq!(cpu.reg(3), 0x8000_0000);
    }

    #[test]
    fn adc_and_sbb_carry_into_the_auxiliary_flag() {
        // stc ; mov al,0x0f ; adc al,0 ; hlt
        let cpu = run(&[0xf9, 0xb0, 0x0f, 0x14, 0x00, 0xf4]);
        assert_eq!(cpu.reg(0) & 0xff, 0x10);
        assert!(
            cpu.rflags() & flag::AF != 0,
            "0x0f + 0 + carry carries out of bit 3"
        );
        // stc ; mov al,0x10 ; sbb al,0 ; hlt
        let cpu = run(&[0xf9, 0xb0, 0x10, 0x1c, 0x00, 0xf4]);
        assert_eq!(cpu.reg(0) & 0xff, 0x0f);
        assert!(
            cpu.rflags() & flag::AF != 0,
            "0x10 - 0 - borrow borrows from bit 4"
        );
    }

    #[test]
    fn popcnt_clears_the_auxiliary_flag() {
        // mov al,0x0f ; add al,1 (AF = 1) ; popcnt eax,eax ; hlt
        let cpu = run(&[0xb0, 0x0f, 0x04, 0x01, 0xf3, 0x0f, 0xb8, 0xc0, 0xf4]);
        assert_eq!(cpu.reg(0), 1);
        assert!(cpu.rflags() & flag::AF == 0);
    }

    #[test]
    fn narrow_rotates_and_shifts_take_counts_past_the_width() {
        // mov al,0x81 ; rol al,9 ; hlt — nine is one, mod eight.
        let cpu = run(&[0xb0, 0x81, 0xc0, 0xc0, 0x09, 0xf4]);
        assert_eq!(cpu.reg(0) & 0xff, 0x03);
        assert!(cpu.rflags() & flag::CF != 0);
        // mov ax,0x8001 ; ror ax,17 ; hlt
        let cpu = run(&[0x66, 0xb8, 0x01, 0x80, 0x66, 0xc1, 0xc8, 0x11, 0xf4]);
        assert_eq!(cpu.reg(0) & 0xffff, 0xc000);
        assert!(cpu.rflags() & flag::CF != 0);
        // mov al,0xff ; rol al,8 ; hlt — a full turn leaves the value.
        let cpu = run(&[0xb0, 0xff, 0xc0, 0xc0, 0x08, 0xf4]);
        assert_eq!(cpu.reg(0) & 0xff, 0xff);
        // mov al,0x80 ; sar al,9 ; hlt — every bit out is the sign.
        let cpu = run(&[0xb0, 0x80, 0xc0, 0xf8, 0x09, 0xf4]);
        assert_eq!(cpu.reg(0) & 0xff, 0xff);
        assert!(cpu.rflags() & flag::CF != 0);
        // mov al,0xff ; shl al,9 ; hlt — nothing is left, and nothing overflows.
        let cpu = run(&[0xb0, 0xff, 0xc0, 0xe0, 0x09, 0xf4]);
        assert_eq!(cpu.reg(0) & 0xff, 0);
        assert!(cpu.rflags() & flag::CF == 0);
    }

    #[test]
    fn bit_test_offsets_wrap_and_reach_backwards() {
        let code = [
            0x66, 0xc7, 0x04, 0x25, 0x00, 0x08, 0, 0, 0x10, 0x00, // mov word [0x800], 0x10
            0x66, 0x0f, 0xba, 0x24, 0x25, 0x00, 0x08, 0, 0, 0x24, // bt word [0x800], 36
            0xf4,
        ];
        assert!(
            run(&code).rflags() & flag::CF != 0,
            "36 is bit 4 of a 16-bit operand"
        );
        let code = [
            0xc6, 0x04, 0x25, 0xff, 0x07, 0, 0, 0x80, // mov byte [0x7ff], 0x80
            0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, // mov rax, -1
            0x48, 0x0f, 0xa3, 0x04, 0x25, 0x00, 0x08, 0, 0, // bt [0x800], rax
            0xf4,
        ];
        assert!(
            run(&code).rflags() & flag::CF != 0,
            "bit -1 is the top bit of the byte below"
        );
    }

    #[test]
    fn byte_xadd_and_cmpxchg_read_the_high_byte_registers() {
        let code = [
            0xb9, 0x00, 0x01, 0, 0, // mov ecx, 0x100 (ch = 1)
            0xba, 0x80, 0, 0, 0, // mov edx, 0x80
            0xbd, 0x52, 0, 0, 0, // mov ebp, 0x52 (bpl, which is not the operand)
            0x0f, 0xc0, 0xea, // xadd dl, ch
            0xf4,
        ];
        let cpu = run(&code);
        assert_eq!(cpu.reg(2) & 0xff, 0x81);
        assert_eq!(cpu.reg(1), 0x8000, "ch takes the old dl");
        let code = [
            0x31, 0xc0, // xor eax, eax
            0x31, 0xc9, // xor ecx, ecx
            0xbd, 0xff, 0, 0, 0, // mov ebp, 0xff
            0x0f, 0xb0, 0xed, // cmpxchg ch, ch
            0xf4,
        ];
        assert_eq!(run(&code).reg(1), 0, "ch is stored to ch, not bpl");
    }

    #[test]
    fn sahf_and_lahf_move_the_low_flags_through_ah() {
        // mov ah,0xd5 ; sahf ; mov ah,0 ; lahf ; hlt
        let cpu = run(&[0xb4, 0xd5, 0x9e, 0xb4, 0x00, 0x9f, 0xf4]);
        assert_eq!(cpu.rflags() & 0xd5, 0xd5);
        assert_eq!((cpu.reg(0) >> 8) & 0xff, 0xd7, "bit 1 reads as 1");
    }

    /// No-execute (SDM Vol 3A, 4.6): with `EFER.NXE` set, a fetch from a page
    /// with bit 63 set faults, and the error code carries I/D (4.7). Data access
    /// to the same page is untouched, and so is a fetch with NXE clear.
    #[test]
    fn a_no_execute_page_refuses_a_fetch() {
        let mut cpu = Cpu::new(256 * 1024);
        let put = |cpu: &mut Cpu, at: usize, e: u64| {
            cpu.ram[at..at + 8].copy_from_slice(&e.to_le_bytes());
        };
        put(&mut cpu, 0x1000, 0x2000 | 0b11);
        put(&mut cpu, 0x2000, 0x3000 | 0b11);
        put(&mut cpu, 0x3000, 0x4000 | 0b11);
        put(&mut cpu, 0x4000, 0x6000 | 0b11 | 1 << 63); // VA 0: present, no-execute
        cpu.cr3 = 0x1000;
        cpu.cr4 = 1 << 5;
        cpu.efer = 1 << 8 | EFER_NXE;
        cpu.cr0 = 1 << 31;
        cpu.cpl = 0;

        let _ = cpu.rd(0x10, 4);
        assert!(cpu.fault.is_none(), "reading a no-execute page is allowed");
        let _ = cpu.translate_fetch(0x10, false);
        let fault = cpu
            .fault
            .take()
            .expect("a fetch from a no-execute page faults");
        assert_eq!(fault.error, PF_ERR_PRESENT | PF_ERR_FETCH);

        let _ = cpu.translate_fetch(0x1010, false);
        let fault = cpu
            .fault
            .take()
            .expect("a fetch from an unmapped page faults");
        assert_eq!(fault.error, PF_ERR_FETCH, "not present, and a fetch");

        cpu.efer = 1 << 8;
        let _ = cpu.translate_fetch(0x10, false);
        assert!(
            cpu.fault.is_none(),
            "with NXE clear the bit forbids nothing"
        );
    }

    /// A program that keeps computing for a while: a counted loop over memory,
    /// so a snapshot taken partway holds registers, flags and RAM in motion.
    fn busy_program() -> Vec<u8> {
        vec![
            0x48, 0xc7, 0xc1, 0x00, 0x04, 0, 0, // mov rcx, 1024
            0x48, 0xc7, 0xc3, 0x00, 0x40, 0, 0, // mov rbx, 0x4000
            0x31, 0xc0, // xor eax, eax
            // loop:
            0x48, 0x01, 0xc8, // add rax, rcx
            0x48, 0x89, 0x03, // mov [rbx], rax
            0x48, 0x83, 0xc3, 0x08, // add rbx, 8
            0x48, 0xff, 0xc9, // dec rcx
            0x75, 0xf1, // jnz loop
            0xf4, // hlt
        ]
    }

    #[test]
    fn a_suspended_machine_resumes_and_runs_as_it_would_have() {
        let mut straight = Cpu::new(1 << 20);
        straight.load_at(0, &busy_program());
        let mut paused = Cpu::new(1 << 20);
        paused.load_at(0, &busy_program());

        assert_eq!(paused.run(1500), Halt::OutOfBudget, "stopped mid-loop");
        let bytes = paused.snapshot();
        let mut resumed = Cpu::restore(&bytes).expect("a snapshot restores");
        assert_eq!(
            resumed.snapshot(),
            bytes,
            "restore then snapshot is the same bytes"
        );

        assert_eq!(straight.run(1500), Halt::OutOfBudget);
        assert_eq!(straight.run(100_000), Halt::Halted);
        assert_eq!(resumed.run(100_000), Halt::Halted);
        assert_eq!(resumed.reg(0), 1024 * 1025 / 2, "the loop finished its sum");
        assert_eq!(
            resumed.snapshot(),
            straight.snapshot(),
            "the resumed machine ends exactly where the uninterrupted one does"
        );
    }

    #[test]
    fn a_snapshot_leaves_out_pages_of_zeros() {
        let mut cpu = Cpu::new(64 << 20);
        cpu.load_at(0, &busy_program());
        let _ = cpu.run(100_000);
        let bytes = cpu.snapshot();
        assert!(
            bytes.len() < 1 << 20,
            "64 MiB of RAM with three live pages is {} bytes",
            bytes.len()
        );
        let back = Cpu::restore(&bytes).expect("restores");
        assert_eq!(back.ram.len(), 64 << 20);
        assert_eq!(back.ram, cpu.ram);
    }

    /// What a snapshot is made of: RAM's non-zero pages, the disk's occupied
    /// sectors as 4 KiB blocks, how many of each are repeats, and how many RAM
    /// pages are byte for byte a block of the disk (a page cache holding the
    /// disk). A measurement, printed; `SNAPSHOT` names an uncompressed snapshot.
    #[test]
    #[ignore = "measures a snapshot file named by SNAPSHOT"]
    fn what_a_snapshot_is_made_of() {
        use std::collections::HashMap;
        let path = std::env::var("SNAPSHOT").expect("SNAPSHOT names a snapshot file");
        let bytes = std::fs::read(path).expect("read the snapshot");
        let cpu = Cpu::restore(&bytes).expect("a snapshot");
        let fnv = |b: &[u8]| {
            b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
                (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3)
            })
        };
        let pages: Vec<&[u8]> = cpu
            .ram
            .chunks(4096)
            .filter(|p| p.iter().any(|&b| b != 0))
            .collect();
        let mut ram: HashMap<u64, usize> = HashMap::new();
        for p in &pages {
            *ram.entry(fnv(p)).or_default() += 1;
        }
        let (sectors, occ) = cpu
            .sys()
            .virtio
            .as_ref()
            .map(|d| d.disk.occupied())
            .unwrap_or((0, Vec::new()));
        let mut blocks: HashMap<u64, Vec<u8>> = HashMap::new();
        for (i, s) in &occ {
            blocks.entry(i / 8).or_insert_with(|| vec![0; 4096])[(*i as usize % 8) * 512..][..512]
                .copy_from_slice(s);
        }
        let disk: HashMap<u64, usize> = blocks.values().fold(HashMap::new(), |mut m, b| {
            *m.entry(fnv(b)).or_default() += 1;
            m
        });
        let in_disk = pages.iter().filter(|p| disk.contains_key(&fnv(p))).count();
        eprintln!(
            "snapshot {} bytes\nRAM {} MiB: {} non-zero pages ({} MiB), {} distinct\ndisk {} sectors declared: {} occupied 4 KiB blocks ({} MiB), {} distinct\nRAM pages that are a disk block: {} ({} MiB)",
            bytes.len(),
            cpu.ram.len() >> 20,
            pages.len(),
            pages.len() >> 8,
            ram.len(),
            sectors,
            blocks.len(),
            blocks.len() >> 8,
            disk.len(),
            in_disk,
            in_disk >> 8,
        );
    }

    /// How much of a snapshot's RAM a first session reaches: resume it, flush the
    /// TLB so every page is reached through a translation, idle at the prompt,
    /// then run a few commands. A measurement, printed; `SNAPSHOT` names an
    /// uncompressed snapshot.
    #[test]
    #[ignore = "measures a snapshot file named by SNAPSHOT"]
    fn what_a_first_session_touches() {
        let path = std::env::var("SNAPSHOT").expect("SNAPSHOT names a snapshot file");
        let mut cpu = Cpu::restore(&std::fs::read(path).expect("read")).expect("a snapshot");
        cpu.flush_tlb();
        let pages = cpu.ram.len() / 4096;
        *cpu.touched.borrow_mut() = vec![0; pages];
        let live: Vec<bool> = cpu
            .ram
            .chunks(4096)
            .map(|p| p.iter().any(|&b| b != 0))
            .collect();
        let count = |cpu: &Cpu| {
            let t = cpu.touched.borrow();
            let all = t.iter().filter(|&&x| x == 1).count();
            let nonzero = t.iter().zip(&live).filter(|(&x, &l)| x == 1 && l).count();
            (all, nonzero)
        };
        let report = |what: &str, cpu: &Cpu| {
            let (all, nonzero) = count(cpu);
            eprintln!("{what}: {all} pages reached, {nonzero} of them non-zero in the snapshot ({} MiB of {} MiB non-zero)", nonzero >> 8, live.iter().filter(|&&l| l).count() >> 8);
        };
        let _ = cpu.run(50_000_000);
        report("idle at the prompt, 50 M instructions", &cpu);
        for line in [
            "ls /",
            "cat /etc/alpine-release; uname -a",
            "apk --version; apk info | head -3",
            "echo $((6*7)) > /tmp/x; cat /tmp/x; ps | head -5",
        ] {
            cpu.feed_console(format!("{line}\n").as_bytes());
            let _ = cpu.run(400_000_000);
            report(&format!("after {line:?}"), &cpu);
        }
        let console = String::from_utf8_lossy(cpu.console()).into_owned();
        eprintln!(
            "--- console tail:\n{}",
            &console[console.len().saturating_sub(700)..]
        );
    }

    /// A machine resumed with its RAM by name runs exactly as one resumed with
    /// all of it: the same first session (idle at the prompt, then commands)
    /// from the same manifest ends in the same registers, flags, instruction
    /// count, console and, once the rest is fetched, the same RAM. Prints how
    /// many pages the lazy one fetched. `SNAPSHOT` names an uncompressed snapshot.
    #[test]
    #[ignore = "resumes a snapshot file named by SNAPSHOT twice"]
    fn a_machine_resumed_by_name_runs_as_one_resumed_whole() {
        use hologram_space::{KappaStore, MemKappaStore};
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Arc;
        struct Source(MemKappaStore, Arc<AtomicU64>);
        impl PageSource for Source {
            fn page(&mut self, _index: u64, digest: &[u8; 32]) -> Option<Vec<u8>> {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0
                    .get(&hologram_space::piece::blake3_kappa(digest))
                    .ok()
                    .flatten()
                    .map(|b| b.as_ref().to_vec())
            }
        }
        let path = std::env::var("SNAPSHOT").expect("SNAPSHOT names a snapshot file");
        let whole = Cpu::restore(&std::fs::read(path).expect("read")).expect("a snapshot");
        let stores: Vec<MemKappaStore> = (0..3).map(|_| MemKappaStore::new()).collect();
        let manifest = whole.suspend_into(&stores[0]).expect("names");
        assert_eq!(whole.suspend_into(&stores[1]).expect("names"), manifest);
        assert_eq!(whole.suspend_into(&stores[2]).expect("names"), manifest);
        let mut stores = stores.into_iter();
        let mut eager =
            Cpu::resume_from(&manifest, Box::new(stores.next().unwrap())).expect("eager");
        let fetched = Arc::new(AtomicU64::new(0));
        let mut lazy = Cpu::resume_lazy(
            &manifest,
            Box::new(stores.next().unwrap()),
            Box::new(Source(stores.next().unwrap(), fetched.clone())),
        )
        .expect("lazy");
        // The lazy resume flushed its TLB; so does the eager one here, so both walk the same.
        eager.flush_tlb();
        let total = lazy.absent_pages();
        let session = |cpu: &mut Cpu| {
            let mut halts = vec![cpu.run(50_000_000)];
            for line in [
                "ls /",
                "cat /etc/alpine-release; uname -a",
                "echo $((6*7)) > /tmp/x; cat /tmp/x; ls /workspace",
            ] {
                cpu.feed_console(format!("{line}\n").as_bytes());
                halts.push(cpu.run(400_000_000));
            }
            halts
        };
        let (he, hl) = (session(&mut eager), session(&mut lazy));
        let used = fetched.load(Ordering::Relaxed);
        eprintln!(
            "lazy: {used} of {total} pages fetched in the session ({} MiB of {} MiB)",
            used >> 8,
            total >> 8
        );
        assert_eq!(he, hl);
        assert_eq!(lazy.missing_page(), None);
        assert_eq!(eager.insns, lazy.insns);
        assert_eq!(eager.r, lazy.r);
        assert_eq!((eager.rip, eager.rflags), (lazy.rip, lazy.rflags));
        assert_eq!(eager.console(), lazy.console());
        assert!(lazy.materialize());
        assert_eq!(lazy.absent_pages(), 0);
        assert!(eager.ram == lazy.ram, "the same RAM, byte for byte");
        assert_eq!(eager.snapshot(), lazy.snapshot(), "the same machine");
    }

    #[test]
    fn a_snapshot_that_is_not_one_is_refused() {
        let mut cpu = Cpu::new(1 << 16);
        cpu.load_at(0, &busy_program());
        let _ = cpu.run(200);
        let good = cpu.snapshot();
        assert!(Cpu::restore(&good).is_ok());

        // Cut short anywhere: refused, never a panic and never a partial machine.
        for cut in [0, 3, 4, 8, 100, good.len() / 2, good.len() - 1] {
            assert!(Cpu::restore(&good[..cut]).is_err(), "cut at {cut}");
        }
        // Another magic, another version.
        let mut other = good.clone();
        other[0] = b'R';
        assert_eq!(
            Cpu::restore(&other).err(),
            Some(crate::emulator::SnapshotError::Malformed)
        );
        let mut newer = good.clone();
        newer[4] = SNAPSHOT_VERSION as u8 + 1;
        assert!(Cpu::restore(&newer).is_err());
        // Bytes after the last page.
        let mut longer = good.clone();
        longer.push(0);
        assert!(Cpu::restore(&longer).is_err());
        // A page of zeros written out: one machine has one encoding.
        let ram_at = good.len() - (8 + SNAPSHOT_PAGE);
        let mut zeroed = good.clone();
        zeroed[ram_at + 8..].fill(0);
        assert!(Cpu::restore(&zeroed).is_err());
    }

    #[test]
    fn a_snapshot_claiming_more_ram_than_it_carries_is_refused_before_allocating() {
        let cpu = Cpu::new(0);
        let mut bytes = cpu.snapshot();
        // The last sixteen bytes are the RAM length and the live page count.
        let n = bytes.len();
        bytes[n - 16..n - 8].copy_from_slice(&(1u64 << 46).to_le_bytes());
        bytes[n - 8..].copy_from_slice(&(1u64 << 30).to_le_bytes());
        assert!(Cpu::restore(&bytes).is_err());
    }

    #[test]
    fn the_display_answers_as_a_bochs_display_and_survives_a_snapshot() {
        let mut cpu = Cpu::new(64 << 20);
        let fb_size = FB_DEFAULT as u64;
        let fb_base = (64 << 20) - fb_size;
        cpu.sys_mut().display = Some(Display::new(fb_base, fb_size));
        let config = |cpu: &mut Cpu, reg: u32| {
            cpu.port_out_wide(0xcf8, 4, u64::from(0x8000_0000 | 1 << 11 | reg));
            cpu.port_in_wide(0xcfc, 4) as u32
        };
        // PCI 0:1.0 is a bochs-display; 0:2.0 is nothing.
        assert_eq!(config(&mut cpu, 0x00), 0x1111_1234);
        assert_eq!(config(&mut cpu, 0x08) >> 16, 0x0380);
        cpu.port_out_wide(0xcf8, 4, 0x8000_0000 | 2 << 11);
        assert_eq!(cpu.port_in_wide(0xcfc, 4), 0xffff_ffff);
        // A BAR written all ones answers its size; an address written is kept.
        assert_eq!(config(&mut cpu, 0x10), fb_base as u32 | 0x8);
        cpu.port_out_wide(0xcf8, 4, u64::from(0x8000_0000u32 | 1 << 11 | 0x10));
        cpu.port_out_wide(0xcfc, 4, 0xffff_ffff);
        assert_eq!(config(&mut cpu, 0x10), !(fb_size as u32 - 1) | 0x8);
        cpu.port_out_wide(0xcf8, 4, u64::from(0x8000_0000u32 | 1 << 11 | 0x10));
        cpu.port_out_wide(0xcfc, 4, fb_base);
        assert_eq!(config(&mut cpu, 0x10), fb_base as u32 | 0x8);
        assert_eq!(config(&mut cpu, 0x18), DISPLAY_BASE as u32);

        // The DISPI registers: its ID and memory are its own; a mode, once enabled.
        let dispi = |i: u64| DISPLAY_BASE + 0x500 + i * 2;
        assert_eq!(cpu.mmio_read(dispi(0), 2), 0xB0C5);
        assert_eq!(cpu.mmio_read(dispi(0xa), 2), fb_size >> 16);
        assert_eq!(cpu.display_mode(), None, "off until enabled");
        for (i, v) in [(1, 1024), (2, 768), (3, 32), (4, 0x41)] {
            cpu.mmio_write(dispi(i), 2, v);
        }
        cpu.mmio_write(dispi(0), 2, 0);
        assert_eq!(
            cpu.mmio_read(dispi(0), 2),
            0xB0C5,
            "the ID cannot be written"
        );
        assert_eq!(cpu.display_mode(), Some((1024, 768, 32, 1024, 0)));
        // What the guest draws is RAM, where a host reads it.
        cpu.ram[fb_base as usize] = 0x7f;
        assert_eq!(cpu.framebuffer().unwrap()[0], 0x7f);

        // A snapshot keeps it.
        let back = Cpu::restore(&cpu.snapshot()).expect("restores");
        assert_eq!(back.display_mode(), cpu.display_mode());
        assert_eq!(back.sys().display, cpu.sys().display);
    }

    /// A machine with a display of `fb_size` bytes at the top of 128 MiB.
    fn machine_with_display(fb_size: u64) -> Cpu {
        let mut cpu = Cpu::new(128 << 20);
        let fb_base = (128 << 20) - fb_size;
        cpu.sys_mut().display = Some(Display::new(fb_base, fb_size));
        cpu
    }

    /// The 128 bytes at offset 0 of the display's registers, read a byte at a
    /// time as Linux's `bochs_get_edid_block` reads them.
    fn edid_read(cpu: &mut Cpu) -> [u8; 128] {
        core::array::from_fn(|i| cpu.mmio_read(DISPLAY_BASE + i as u64, 1) as u8)
    }

    /// The preferred detailed timing's active width and height, as Linux's
    /// `drm_mode_detailed` decodes them, and its refresh in Hz.
    fn preferred_timing(e: &[u8; 128]) -> (u32, u32, u32) {
        let d = &e[54..72];
        let w = u32::from(d[4] & 0xf0) << 4 | u32::from(d[2]);
        let hblank = u32::from(d[4] & 0xf) << 8 | u32::from(d[3]);
        let h = u32::from(d[7] & 0xf0) << 4 | u32::from(d[5]);
        let vblank = u32::from(d[7] & 0xf) << 8 | u32::from(d[6]);
        let clock = u32::from(u16::from_le_bytes([d[0], d[1]])) * 10_000;
        (w, h, clock / ((w + hblank) * (h + vblank)))
    }

    #[test]
    fn the_display_has_no_edid_until_the_host_names_a_mode() {
        let mut cpu = machine_with_display(FB_DEFAULT as u64);
        assert_eq!(edid_read(&mut cpu), [0; 128]);
        assert_eq!(cpu.mmio_read(DISPLAY_BASE, 4), 0);
        assert_eq!(cpu.mmio_read(DISPLAY_BASE, 8), 0);
    }

    #[test]
    fn the_edid_names_the_hosts_mode_and_sums_to_zero() {
        let mut cpu = machine_with_display(FB_MAX as u64);
        for (w, h) in [
            (640, 480),
            (1024, 768),
            (1920, 1080),
            (2560, 1600),
            (3840, 2160),
            (4088, 2048),
        ] {
            assert!(cpu.set_display_preferred(w, h), "{w}x{h}");
            let e = edid_read(&mut cpu);
            assert_eq!(e[..8], [0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0]);
            assert_eq!((e[18], e[19]), (1, 4), "EDID 1.4");
            assert_eq!(e.iter().fold(0u8, |s, b| s.wrapping_add(*b)), 0, "checksum");
            assert_eq!(e[126], 0, "no extensions");
            let (pw, ph, hz) = preferred_timing(&e);
            assert_eq!((pw, ph), (w, h));
            assert!((59..=60).contains(&hz), "{w}x{h} at {hz} Hz");
            // Separate digital sync, nonzero sync widths (drm_mode_detailed's checks).
            assert_eq!(e[54 + 17] & 0x18, 0x18);
            assert_ne!(e[54 + 9], 0);
            assert_ne!(e[54 + 10] & 0xf, 0);
            // The established timings: 640x480, 800x600, 1024x768 at 60 Hz.
            assert_eq!(e[35..38], [0x21, 0x08, 0x00]);
            // Wider reads give the same bytes, little-endian.
            assert_eq!(
                cpu.mmio_read(DISPLAY_BASE, 4),
                u64::from(u32::from_le_bytes([e[0], e[1], e[2], e[3]]))
            );
        }
        // An EDID's detailed timing holds no more than 4095 either way.
        assert!(!cpu.set_display_preferred(4096, 1024));
        let (w, h, _) = preferred_timing(&edid_read(&mut cpu));
        assert_eq!((w, h), (4088, 2048), "the refused mode left the last one");
        // Past the block, nothing.
        assert_eq!(cpu.mmio_read(DISPLAY_BASE + 0x80, 1), 0);
    }

    #[test]
    fn a_mode_the_display_cannot_hold_leaves_the_edid_as_it_was() {
        let mut cpu = machine_with_display(FB_DEFAULT as u64);
        assert!(cpu.set_display_preferred(1280, 800));
        let before = edid_read(&mut cpu);
        // 1920x1080 at 32 bits is more than half of 8 MiB.
        for (w, h) in [
            (1920, 1080),
            (632, 480),
            (640, 472),
            (1284, 800),
            (1280, 804),
        ] {
            assert!(!cpu.set_display_preferred(w, h), "{w}x{h}");
            assert_eq!(edid_read(&mut cpu), before, "{w}x{h}");
        }
        // Nor does a machine without a display take one.
        assert!(!Cpu::new(1 << 20).set_display_preferred(1024, 768));
        // A refused mode on a display with no EDID leaves it with none.
        let mut bare = machine_with_display(FB_DEFAULT as u64);
        assert!(!bare.set_display_preferred(1920, 1080));
        assert_eq!(edid_read(&mut bare), [0; 128]);
    }

    #[test]
    fn the_display_reports_the_framebuffer_the_boot_chose() {
        for fb_size in [FB_DEFAULT as u64, 16 << 20, 32 << 20, FB_MAX as u64] {
            let mut cpu = machine_with_display(fb_size);
            assert_eq!(
                cpu.mmio_read(DISPLAY_BASE + 0x500 + 0xa * 2, 2),
                fb_size >> 16
            );
            assert_eq!(cpu.display_memory(), Some(fb_size));
            assert_eq!(cpu.framebuffer().map(<[u8]>::len), Some(fb_size as usize));
            // The BAR sized by writing all ones answers this size.
            cpu.port_out_wide(0xcf8, 4, u64::from(0x8000_0000u32 | 1 << 11 | 0x10));
            cpu.port_out_wide(0xcfc, 4, 0xffff_ffff);
            assert_eq!(
                cpu.port_in_wide(0xcfc, 4) as u32,
                !(fb_size as u32 - 1) | 0x8
            );
            // A snapshot keeps the size, and the bytes the default always gave.
            let back = Cpu::restore(&cpu.snapshot()).expect("restores");
            assert_eq!(back.display_memory(), Some(fb_size));
        }
        assert!(fb_size_ok(FB_DEFAULT) && fb_size_ok(FB_MAX));
        assert!(!fb_size_ok(FB_MAX * 2) && !fb_size_ok(4 << 20) && !fb_size_ok(24 << 20));
        // The host's monitor is not the machine's: a snapshot leaves it out.
        let mut cpu = machine_with_display(FB_DEFAULT as u64);
        let plain = cpu.snapshot();
        assert!(cpu.set_display_preferred(1024, 768));
        assert_eq!(cpu.snapshot(), plain);
    }

    #[test]
    fn a_machine_suspended_to_names_resumes_as_the_same_machine() {
        use hologram_space::{KappaStore, MemKappaStore};
        let mut cpu = Cpu::new(1 << 20);
        cpu.load_at(0, &busy_program());
        assert_eq!(cpu.run(1500), Halt::OutOfBudget);

        let store = MemKappaStore::new();
        let manifest = cpu.suspend_into(&store).expect("suspends");
        assert!(
            manifest.len() < cpu.snapshot().len(),
            "names are smaller than content"
        );
        // A second suspend of the same machine puts nothing new in the store.
        let held = store.approximate_count();
        assert_eq!(cpu.suspend_into(&store).expect("suspends"), manifest);
        assert_eq!(store.approximate_count(), held);

        let resumed = Cpu::resume_from(&manifest, Box::new(store)).expect("resumes from its names");
        assert_eq!(
            resumed.snapshot(),
            cpu.snapshot(),
            "the machine named is the machine suspended"
        );
    }

    /// A disk image of `len` bytes: distinct blocks, a run of zero blocks, a
    /// block that repeats, a sector of zeros inside a block, and a tail that
    /// ends inside a sector.
    fn image(len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for b in &mut v {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = x as u8 | 1;
        }
        v[4 * 4096..7 * 4096].fill(0); // three blocks of zeros
        let (a, b) = v.split_at_mut(9 * 4096);
        b[..4096].copy_from_slice(&a[8 * 4096..]); // block 9 repeats block 8
        v[10 * 4096 + 1024..10 * 4096 + 1536].fill(0); // a zero sector in a block
        v
    }

    /// Two machines running the same program, one with `img` loaded into its
    /// disk and one with its disk over `img`, after the same writes.
    fn the_two_disks(img: &[u8]) -> (Cpu, Cpu) {
        let mut loaded = Cpu::new(4 << 20);
        loaded.attach_disk(img.to_vec());
        let mut over = Cpu::new(4 << 20);
        over.attach_disk_image(Box::new(img.to_vec()));
        for cpu in [&mut loaded, &mut over] {
            cpu.load_at(0, &busy_program());
            assert_eq!(cpu.run(1500), Halt::OutOfBudget);
            let disk = &mut cpu.sys_mut().virtio.as_mut().expect("a disk").disk;
            disk.write_from(3, b"written into a named block");
            disk.write_from(5 * 4096 + 100, b"into a block of zeros");
            disk.write_from(12 * 4096 + 512, &[0u8; 512]); // a sector zeroed
            disk.write_from(img.len() as u64 - 3, b"ab"); // in the tail
        }
        (loaded, over)
    }

    #[test]
    fn a_disk_over_an_image_is_the_disk_loaded_from_it() {
        use hologram_space::{KappaStore, MemKappaStore};
        let img = image(40 * 4096 + 700);
        let (loaded, over) = the_two_disks(&img);
        let read = |cpu: &Cpu| {
            let mut all = vec![0u8; img.len().div_ceil(512) * 512];
            cpu.sys()
                .virtio
                .as_ref()
                .expect("a disk")
                .disk
                .read_into(0, &mut all);
            all
        };
        assert_eq!(read(&over), read(&loaded), "they read the same");
        assert_eq!(over.snapshot(), loaded.snapshot(), "they snapshot the same");
        let (a, b) = (MemKappaStore::new(), MemKappaStore::new());
        assert_eq!(
            over.suspend_into(&a).expect("suspends"),
            loaded.suspend_into(&b).expect("suspends"),
            "they name the same"
        );
        let (mut la, mut lb) = (a.iterate(), b.iterate());
        la.sort();
        lb.sort();
        assert_eq!(la, lb, "and give the same pieces");
        // Resumed from its names, it is still the same machine.
        let resumed = Cpu::resume_from(&over.suspend_into(&a).expect("suspends"), Box::new(a))
            .expect("resumes");
        assert_eq!(resumed.snapshot(), loaded.snapshot());
    }

    #[test]
    fn a_snapshot_handed_on_in_pieces_is_the_snapshot() {
        let img = image(600 * 4096 + 700);
        let (_, mut cpu) = the_two_disks(&img);
        // RAM of distinct pages, more than one piece's worth.
        for p in 0..600u64 {
            cpu.load_at(0x10_0000 + p * 4096, &(p + 1).to_le_bytes());
        }
        let whole = cpu.snapshot();
        let mut pieces = 0;
        let mut joined = Vec::new();
        cpu.snapshot_to(&mut |b: &[u8]| {
            pieces += 1;
            joined.extend_from_slice(b);
        });
        assert_eq!(joined, whole);
        assert!(pieces > 2, "{pieces} pieces");
        // The disk writes itself as it always has, whatever its form.
        let dev = cpu.sys().virtio.as_ref().expect("a disk");
        let (mut now, mut then) = (Vec::new(), Vec::new());
        dev.snapshot_into(&mut now);
        dev.snapshot_into_whole(&mut then);
        assert_eq!(now, then);
        let (resumed, _) = {
            let store = hologram_space::MemKappaStore::new();
            let manifest = cpu.suspend_into(&store).expect("suspends");
            Cpu::resume_named(&manifest, Box::new(store), true).expect("resumes")
        };
        let dev = resumed.sys().virtio.as_ref().expect("a disk");
        let (mut now, mut then) = (Vec::new(), Vec::new());
        dev.snapshot_into(&mut now);
        dev.snapshot_into_whole(&mut then);
        assert_eq!(now, then, "a disk of named blocks too");
        assert_eq!(resumed.snapshot(), whole);
    }

    #[test]
    fn a_machine_suspended_to_a_callback_is_the_one_suspended_to_a_store() {
        use hologram_space::{KappaStore, MemKappaStore};
        let img = image(64 * 4096 + 700);
        let (_, mut cpu) = the_two_disks(&img);
        for p in 0..40u64 {
            cpu.load_at(0x10_0000 + p * 4096, &(p % 7 + 1).to_le_bytes()); // repeats
        }
        let store = MemKappaStore::new();
        let manifest = cpu.suspend_into(&store).expect("suspends");
        let mut emitted = Vec::new();
        let streamed = cpu
            .suspend_named_to(|k, bytes| {
                assert_eq!(hologram_space::kappa::address_bytes(bytes), *k);
                emitted.push((*k, bytes.to_vec()));
                Ok(())
            })
            .expect("suspends");
        assert_eq!(streamed, manifest, "the same manifest");
        let mut names: Vec<_> = emitted.iter().map(|(k, _)| *k).collect();
        names.sort();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "each piece once");
        let mut held = store.iterate();
        held.sort();
        assert_eq!(names, held, "the pieces the store holds");
        // Twice, the same: the order is the manifest's.
        let mut again = Vec::new();
        cpu.suspend_named_to(|k, _| {
            again.push(*k);
            Ok(())
        })
        .expect("suspends");
        assert_eq!(again, emitted.iter().map(|(k, _)| *k).collect::<Vec<_>>());
        // A failure stops it.
        let refused =
            cpu.suspend_named_to(|_, _| Err(hologram_space::StoreError::BackendFailure("full")));
        assert!(refused.is_err());
        // What was emitted resumes the machine.
        let fresh = MemKappaStore::new();
        for (_, b) in &emitted {
            fresh.put("blake3", b).expect("puts");
        }
        let resumed = Cpu::resume_from(&manifest, Box::new(fresh)).expect("resumes");
        assert_eq!(resumed.snapshot(), cpu.snapshot());
    }

    /// A store over a [`hologram_space::MemKappaStore`] that counts each read
    /// of a name in `watch`: the disk fetch of a machine resumed by name.
    struct Counted {
        inner: hologram_space::MemKappaStore,
        watch: alloc::collections::BTreeSet<hologram_space::KappaLabel71>,
        reads: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }

    impl hologram_space::KappaStore for Counted {
        fn put(
            &self,
            a: &str,
            b: &[u8],
        ) -> Result<hologram_space::KappaLabel71, hologram_space::StoreError> {
            self.inner.put(a, b)
        }
        fn get(
            &self,
            k: &hologram_space::KappaLabel71,
        ) -> Result<Option<hologram_space::Bytes>, hologram_space::StoreError> {
            if self.watch.contains(k) {
                self.reads
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.inner.get(k)
        }
        fn contains(&self, k: &hologram_space::KappaLabel71) -> bool {
            self.inner.contains(k)
        }
        fn pin(&self, k: &hologram_space::KappaLabel71) -> Result<(), hologram_space::StoreError> {
            self.inner.pin(k)
        }
        fn unpin(
            &self,
            k: &hologram_space::KappaLabel71,
        ) -> Result<(), hologram_space::StoreError> {
            self.inner.unpin(k)
        }
        fn iterate(&self) -> Vec<hologram_space::KappaLabel71> {
            self.inner.iterate()
        }
        fn pinned_roots(&self) -> Vec<hologram_space::KappaLabel71> {
            self.inner.pinned_roots()
        }
        fn approximate_count(&self) -> usize {
            self.inner.approximate_count()
        }
        fn approximate_bytes(&self) -> u64 {
            self.inner.approximate_bytes()
        }
    }

    /// RAM pages of a machine resumed by name, from a store.
    struct StorePages(hologram_space::MemKappaStore);

    impl PageSource for StorePages {
        fn page(&mut self, _index: u64, digest: &[u8; 32]) -> Option<Vec<u8>> {
            use hologram_space::KappaStore;
            self.0
                .get(&hologram_space::piece::blake3_kappa(digest))
                .ok()
                .flatten()
                .map(|b| b.as_ref().to_vec())
        }
    }

    /// A store holding every piece of the manifest `cpu` suspends to.
    fn holding(cpu: &Cpu) -> (Vec<u8>, hologram_space::MemKappaStore) {
        let store = hologram_space::MemKappaStore::new();
        let manifest = cpu.suspend_into(&store).expect("suspends");
        (manifest, store)
    }

    /// The machine `manifest` names, resumed by name over `held`'s pieces,
    /// after it runs, reads one block and writes three (a named block, one of
    /// zeros, and one beyond what it held), with what its disk fetch read of
    /// the blocks it named counted.
    fn resumed_and_changed(
        manifest: &[u8],
        held: impl Fn() -> hologram_space::MemKappaStore,
    ) -> (Cpu, std::sync::Arc<std::sync::atomic::AtomicU64>) {
        let named = Cpu::resume_lazy(manifest, Box::new(held()), Box::new(StorePages(held())))
            .expect("resumes")
            .disk_block_names();
        let reads = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let store = Counted {
            inner: held(),
            watch: named
                .iter()
                .map(|(_, d)| hologram_space::piece::blake3_kappa(d))
                .collect(),
            reads: reads.clone(),
        };
        let mut cpu = Cpu::resume_lazy(manifest, Box::new(store), Box::new(StorePages(held())))
            .expect("resumes");
        let _ = cpu.run(1500);
        cpu.load_at(0x30_0000, b"a page written after the resume");
        let disk = &mut cpu.sys_mut().virtio.as_mut().expect("a disk").disk;
        let mut sector = [0u8; 512];
        disk.read_into(20 * 4096, &mut sector);
        disk.write_from(2 * 4096 + 7, b"written after the resume");
        disk.write_from(5 * 4096 + 900, b"into zeros after the resume");
        disk.write_from(30 * 4096, b"a block it did not hold");
        assert!(cpu.materialize());
        (cpu, reads)
    }

    #[test]
    fn a_machine_resumed_by_name_suspends_without_reading_its_unread_blocks() {
        use hologram_space::KappaStore;
        use std::sync::atomic::Ordering;
        let img = image(48 * 4096 + 700);
        let (_, mut booted) = the_two_disks(&img);
        for p in 0..24u64 {
            booted.load_at(0x10_0000 + p * 4096, &(p + 1).to_le_bytes());
        }
        let (manifest, _) = holding(&booted);
        let held = || holding(&booted).1;

        // Today's suspend: every block is read to be named.
        let (mut before, reads) = resumed_and_changed(&manifest, held);
        let unread = before.disk_block_names();
        assert!(unread.len() > 30, "{} blocks never written", unread.len());
        let reads_then = reads.load(Ordering::Relaxed);
        let mut all = Vec::new();
        let expected = before
            .suspend_named_to(|k, b| {
                all.push((*k, b.to_vec()));
                Ok(())
            })
            .expect("suspends");
        let distinct: alloc::collections::BTreeSet<_> = unread.iter().map(|(_, d)| d).collect();
        assert_eq!(
            reads.load(Ordering::Relaxed) - reads_then,
            distinct.len() as u64,
            "today's suspend reads every unread block"
        );

        // Toward a place that holds what the machine resumed from: no block
        // it never wrote is read, and the manifest is the same bytes.
        let (mut after, reads) = resumed_and_changed(&manifest, held);
        assert_eq!(after.disk_block_names(), unread);
        let reads_then = reads.load(Ordering::Relaxed);
        let there = held();
        let mut emitted = Vec::new();
        let named = after
            .suspend_named_missing_to(
                |k, b| {
                    emitted.push((*k, b.to_vec()));
                    Ok(())
                },
                |k| there.contains(k),
            )
            .expect("suspends");
        assert_eq!(reads.load(Ordering::Relaxed), reads_then, "no block read");
        assert_eq!(named, expected, "the same manifest, byte for byte");
        // Exactly the pieces of today's suspend the place lacked, in its order.
        let lacked: Vec<_> = all.iter().filter(|(k, _)| !there.contains(k)).collect();
        assert!(!lacked.is_empty() && lacked.len() < all.len());
        assert!(lacked
            .iter()
            .map(|p| (&p.0, &p.1))
            .eq(emitted.iter().map(|p| (&p.0, &p.1))));
        for (_, d) in &unread {
            let k = hologram_space::piece::blake3_kappa(d);
            assert!(
                emitted.iter().all(|(e, _)| *e != k),
                "an unread block emitted"
            );
        }

        // What the place then holds resumes the machine, whole and by name.
        for (_, b) in &emitted {
            there.put("blake3", b).expect("puts");
        }
        let whole = before.snapshot();
        assert!(
            after.snapshot() == whole,
            "the two suspended the same machine"
        );
        let mut resumed = Cpu::resume_from(&named, Box::new(there)).expect("resumes");
        assert!(resumed.snapshot() == whole, "resumed whole: the machine");
        let mut lazy = Cpu::resume_lazy(
            &named,
            Box::new(held_with(&held, &emitted)),
            Box::new(StorePages(held_with(&held, &emitted))),
        )
        .expect("resumes by name");
        assert!(lazy.materialize());
        // A lazy resume flushes its TLB; with the eager one's flushed, the same.
        resumed.flush_tlb();
        assert!(
            lazy.snapshot() == resumed.snapshot(),
            "resumed by name: the machine"
        );
        // Nothing held: every piece emitted, as today.
        let mut every = Vec::new();
        after
            .suspend_named_missing_to(
                |k, _| {
                    every.push(*k);
                    Ok(())
                },
                |_| false,
            )
            .expect("suspends");
        assert!(every.iter().eq(all.iter().map(|(k, _)| k)));
    }

    /// How long a named suspend of a machine resumed by name takes, today's
    /// and toward a place that holds what it resumed from: 64 MiB of RAM and
    /// a 256 MiB disk of distinct blocks, none of them written since. Prints
    /// both, with how many blocks each read.
    #[test]
    #[ignore = "a timing, best run with --release"]
    fn a_named_suspend_of_a_large_disk_resumed_by_name_is_quick() {
        use hologram_space::KappaStore;
        use std::sync::atomic::Ordering;
        let mut booted = Cpu::new(64 << 20);
        booted.attach_disk_image(Box::new(image(256 << 20)));
        for p in 0..4096u64 {
            booted.load_at(0x10_0000 + p * 4096, &(p + 1).to_le_bytes());
        }
        let (manifest, _) = holding(&booted);
        let held = || holding(&booted).1;
        let resumed = || {
            let named = Cpu::resume_lazy(&manifest, Box::new(held()), Box::new(StorePages(held())))
                .expect("resumes")
                .disk_block_names();
            let reads = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let store = Counted {
                inner: held(),
                watch: named
                    .iter()
                    .map(|(_, d)| hologram_space::piece::blake3_kappa(d))
                    .collect(),
                reads: reads.clone(),
            };
            let mut cpu =
                Cpu::resume_lazy(&manifest, Box::new(store), Box::new(StorePages(held())))
                    .expect("resumes");
            assert!(cpu.materialize());
            (cpu, reads, named.len())
        };
        let (mut before, reads, blocks) = resumed();
        let (mut emitted, t) = (0u64, std::time::Instant::now());
        let expected = before
            .suspend_named_to(|_, _| {
                emitted += 1;
                Ok(())
            })
            .expect("suspends");
        let today = t.elapsed();
        eprintln!(
            "today: {today:?}, {} of {blocks} blocks read, {emitted} pieces emitted",
            reads.load(Ordering::Relaxed)
        );
        let (mut after, reads, _) = resumed();
        let there = held();
        let (mut emitted, t) = (0u64, std::time::Instant::now());
        let named = after
            .suspend_named_missing_to(
                |_, _| {
                    emitted += 1;
                    Ok(())
                },
                |k| there.contains(k),
            )
            .expect("suspends");
        let now = t.elapsed();
        eprintln!(
            "held: {now:?}, {} of {blocks} blocks read, {emitted} pieces emitted",
            reads.load(Ordering::Relaxed)
        );
        assert_eq!(named, expected);
        assert_eq!(reads.load(Ordering::Relaxed), 0);
    }

    /// `held()` and the pieces `emitted`.
    fn held_with(
        held: &impl Fn() -> hologram_space::MemKappaStore,
        emitted: &[(hologram_space::KappaLabel71, Vec<u8>)],
    ) -> hologram_space::MemKappaStore {
        use hologram_space::KappaStore;
        let store = held();
        for (_, b) in emitted {
            store.put("blake3", b).expect("puts");
        }
        store
    }

    #[test]
    fn a_manifest_is_refused_when_its_content_is_missing_or_wrong() {
        use crate::emulator::ResumeError;
        use hologram_space::{KappaStore, MemKappaStore, StoreError};
        let mut cpu = Cpu::new(1 << 16);
        cpu.load_at(0, &busy_program());
        let _ = cpu.run(1500);
        let filled = || {
            let store = MemKappaStore::new();
            let manifest = cpu.suspend_into(&store).expect("suspends");
            (manifest, Box::new(store) as Box<dyn KappaStore>)
        };
        let (manifest, _) = filled();

        // The pages are somewhere else.
        assert_eq!(
            Cpu::resume_from(&manifest, Box::new(MemKappaStore::new())).err(),
            Some(ResumeError::Missing)
        );
        // A full snapshot is not a manifest, and a manifest is not a snapshot.
        assert!(Cpu::resume_from(&cpu.snapshot(), filled().1).is_err());
        assert!(Cpu::restore(&manifest).is_err());
        for cut in [0, 7, manifest.len() / 2, manifest.len() - 1] {
            assert!(
                Cpu::resume_from(&manifest[..cut], filled().1).is_err(),
                "cut at {cut}"
            );
        }

        /// A store that answers every name with the same wrong bytes.
        struct Liar(MemKappaStore);
        impl KappaStore for Liar {
            fn put(&self, a: &str, b: &[u8]) -> Result<hologram_space::KappaLabel71, StoreError> {
                self.0.put(a, b)
            }
            fn get(
                &self,
                k: &hologram_space::KappaLabel71,
            ) -> Result<Option<hologram_space::Bytes>, StoreError> {
                Ok(self.0.get(k)?.map(|b| {
                    let mut v = b.as_ref().to_vec();
                    v[0] ^= 1;
                    v.into()
                }))
            }
            fn contains(&self, k: &hologram_space::KappaLabel71) -> bool {
                self.0.contains(k)
            }
            fn pin(&self, k: &hologram_space::KappaLabel71) -> Result<(), StoreError> {
                self.0.pin(k)
            }
            fn unpin(&self, k: &hologram_space::KappaLabel71) -> Result<(), StoreError> {
                self.0.unpin(k)
            }
            fn iterate(&self) -> Vec<hologram_space::KappaLabel71> {
                self.0.iterate()
            }
            fn pinned_roots(&self) -> Vec<hologram_space::KappaLabel71> {
                self.0.pinned_roots()
            }
            fn approximate_count(&self) -> usize {
                self.0.approximate_count()
            }
            fn approximate_bytes(&self) -> u64 {
                self.0.approximate_bytes()
            }
        }
        let liar = Liar(MemKappaStore::new());
        let manifest = cpu.suspend_into(&liar).expect("suspends");
        assert_eq!(
            Cpu::resume_from(&manifest, Box::new(liar)).err(),
            Some(ResumeError::Mismatch),
            "a page that is not what its name names is refused"
        );
    }

    /// FXSAVE writes the XMM registers to its save area and FXRSTOR reads them
    /// back (SDM Vol 2). A kernel that sees FXSR in CPUID saves and restores every
    /// task's SSE state with them at a context switch. The core decoded 0F AE as
    /// a no-op, so nothing was saved: one task's XMM registers became another's,
    /// and a guest's heap was corrupted at whatever moment a preemption fell.
    #[test]
    fn fxsave_and_fxrstor_carry_the_xmm_registers() {
        let code = [
            0x48, 0xc7, 0xc0, 0x05, 0, 0, 0, // mov rax, 5
            0x66, 0x48, 0x0f, 0x6e, 0xc0, // movq xmm0, rax
            0x0f, 0xae, 0x04, 0x25, 0x00, 0x08, 0, 0, // fxsave [0x800]
            0x66, 0x0f, 0xef, 0xc0, // pxor xmm0, xmm0
            0x0f, 0xae, 0x0c, 0x25, 0x00, 0x08, 0, 0, // fxrstor [0x800]
            0x66, 0x48, 0x0f, 0x7e, 0xc3, // movq rbx, xmm0
            0x0f, 0xae, 0xe8, // lfence (the register form is still a fence)
            0xf4,
        ];
        let cpu = run(&code);
        assert_eq!(cpu.rd_phys(0x800 + 160, 8), 5, "XMM0 is in the save area");
        assert_eq!(cpu.rd_phys(0x800 + 24, 4), 0x1f80, "and MXCSR");
        assert_eq!(cpu.reg(3), 5, "FXRSTOR brought XMM0 back");
    }

    /// SDM Vol 2, STI: when `STI` sets `IF`, interrupts stay held until after the
    /// next instruction. A kernel relies on it (`sti; hlt`, `sti; ret`). Found when
    /// a serial interrupt landing right after an `sti` crashed the guest's shell.
    #[test]
    fn sti_holds_interrupts_for_one_more_instruction() {
        let mut cpu = Cpu::new(64 * 1024);
        // IDT at 0x2000: vector 0x40 is an interrupt gate to the handler at 0x100.
        let gate: u64 = 0x100 | 0x08 << 16 | 0x8e << 40;
        cpu.ram[0x2000 + 0x40 * 16..][..8].copy_from_slice(&gate.to_le_bytes());
        cpu.ram[0x100..0x103].copy_from_slice(&[0x89, 0xc3, 0xf4]); // mov ebx, eax ; hlt
                                                                    // sti ; mov eax, 7 ; nop ; hlt
        cpu.load_at(0, &[0xfb, 0xb8, 7, 0, 0, 0, 0x90, 0xf4]);
        cpu.sys_mut().idtr = (0x2000, 0xfff);
        cpu.sys_mut().lapic.set_irr(0x40);
        assert_eq!(cpu.run(100), Halt::Halted);
        assert_eq!(
            cpu.reg(3),
            7,
            "the instruction after STI ran before the interrupt was taken"
        );
    }

    /// A 16550 holds its interrupt line for as long as a received byte waits and
    /// receive interrupts are enabled. Raising it only as the byte arrives loses
    /// it when the line is masked at that moment, and the byte is never read.
    #[test]
    fn a_waiting_serial_byte_keeps_its_interrupt_asserted() {
        let mut cpu = Cpu::new(64 * 1024);
        cpu.load_at(0, &[0x90, 0x90, 0x90, 0xf4]);
        cpu.sys_mut().uart.ier = 0x01;
        cpu.sys_mut().ioapic.redir[4] = 0x35 | 1 << 16; // IRQ4 to vector 0x35, masked
        cpu.feed_console(b"x");
        let pending = |cpu: &Cpu| cpu.sys().lapic.irr[0] & (1 << 0x35) != 0;
        assert!(!pending(&cpu), "a masked line delivers nothing");
        cpu.sys_mut().ioapic.redir[4] = 0x35; // the kernel unmasks it
        let _ = cpu.run(1);
        assert!(
            pending(&cpu),
            "the byte still waits, so the line is still asserted"
        );
    }

    /// A program that rewrites one of its own instructions and runs it again.
    /// The fast path decoded the first form; it must run the second, because a
    /// decoded record is only ever used against the bytes now in memory.
    fn self_rewriting_program() -> Vec<u8> {
        vec![
            0xb8, 0x01, 0, 0, 0, // 0x00: mov eax, 1 (its immediate is rewritten below)
            0x83, 0xfb, 0x01, // 0x05: cmp ebx, 1
            0x74, 0x0f, // 0x08: je 0x19
            0xc6, 0x04, 0x25, 0x01, 0, 0, 0, 0x02, // 0x0a: mov byte [1], 2
            0xbb, 0x01, 0, 0, 0, // 0x12: mov ebx, 1
            0xeb, 0xe7, // 0x17: jmp 0x00
            0xf4, // 0x19: hlt
        ]
    }

    #[test]
    fn the_fast_path_runs_code_as_it_is_now_not_as_it_was_decoded() {
        for fast in [false, true] {
            let mut cpu = Cpu::new(64 * 1024);
            cpu.set_fast_path(fast);
            cpu.load_at(0, &self_rewriting_program());
            assert_eq!(cpu.run(1000), Halt::Halted);
            assert_eq!(
                cpu.reg(0),
                2,
                "fast path {fast}: the rewritten instruction ran"
            );
            assert_eq!(cpu.insns(), 9, "fast path {fast}");
        }
    }

    /// The same program, by the fast path and by `step`, leaves the same
    /// registers and flags: here over every kind of instruction the fast path
    /// takes, with byte, word and high-byte registers and each addressing form.
    #[test]
    fn the_fast_path_runs_the_ff_group_as_step_does() {
        let mut code = vec![0x90u8; 0x60];
        let mut put = |at: usize, bytes: &[u8]| code[at..at + bytes.len()].copy_from_slice(bytes);
        put(0x00, &[0x48, 0xc7, 0xc4, 0x00, 0x10, 0, 0]); // mov rsp, 0x1000
        put(0x07, &[0x48, 0xc7, 0xc3, 0x00, 0x08, 0, 0]); // mov rbx, 0x800
        put(0x0e, &[0x48, 0xc7, 0x03, 0x40, 0, 0, 0]); // mov qword [rbx], 0x40
        put(0x15, &[0xff, 0x43, 0x08]); // inc dword [rbx+8]
        put(0x18, &[0x48, 0xff, 0xc9]); // dec rcx
        put(0x1b, &[0x66, 0xff, 0xc0]); // inc ax
        put(0x1e, &[0xff, 0x33]); // push qword [rbx]
        put(0x20, &[0x5a]); // pop rdx
        put(0x21, &[0xb8, 0x50, 0, 0, 0]); // mov eax, 0x50
        put(0x26, &[0xff, 0xd0]); // call rax
        put(0x28, &[0xff, 0x23]); // jmp qword [rbx]
        put(0x2a, &[0xf4]); // hlt (not reached)
        put(0x40, &[0xff, 0x4b, 0x08]); // dec dword [rbx+8]
        put(0x43, &[0x41, 0xff, 0xc0]); // inc r8d
        put(0x46, &[0xff, 0x74, 0x24, 0xf8]); // push qword [rsp-8]
        put(0x4a, &[0xf4]); // hlt
        put(0x50, &[0x48, 0xff, 0xc6]); // inc rsi
        put(0x53, &[0xc3]); // ret
        let run = |fast: bool| {
            let mut cpu = Cpu::new(64 * 1024);
            cpu.set_fast_path(fast);
            cpu.load_at(0, &code);
            cpu.r[1] = 0x8000_0000;
            cpu.r[8] = 0xffff_ffff;
            assert_eq!(cpu.run(1000), Halt::Halted, "fast path {fast}");
            let regs: Vec<u64> = (0..16).map(|n| cpu.reg(n)).collect();
            (
                regs,
                cpu.rflags(),
                cpu.insns(),
                cpu.ram[0x800..0x810].to_vec(),
                cpu.ram[0xfe0..0x1000].to_vec(),
            )
        };
        let fast = run(true);
        assert_eq!(fast, run(false));
        assert_eq!(fast.0[6], 1, "the indirect call ran");
        assert_eq!(fast.0[2], 0x40, "PUSH [rbx] pushed the target");
    }

    #[test]
    fn the_fast_path_runs_xchg_group3_and_shifts_as_step_does() {
        let code: Vec<u8> = [
            &[0x48, 0xc7, 0xc4, 0x00, 0x10, 0, 0][..], // mov rsp, 0x1000
            &[0x48, 0xc7, 0xc3, 0x00, 0x08, 0, 0],     // mov rbx, 0x800
            &[0x48, 0xb8, 0xf1, 0xde, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x92], // mov rax, imm64
            &[0x48, 0x89, 0x03],                       // mov [rbx], rax
            &[0x48, 0x87, 0xca],                       // xchg rdx, rcx
            &[0x87, 0x43, 0x04],                       // xchg [rbx+4], eax
            &[0x86, 0xe3],                             // xchg bl, ah
            &[0x80, 0xc3, 0x00],                       // add bl, 0 (rbx back to a pointer below)
            &[0x48, 0xc7, 0xc3, 0x00, 0x08, 0, 0],     // mov rbx, 0x800
            &[0x41, 0x96],                             // xchg eax, r14d
            &[0x66, 0x97],                             // xchg ax, di
            &[0xf7, 0xc6, 0x0f, 0x00, 0xf0, 0x00],     // test esi, 0xf0000f
            &[0xf6, 0x43, 0x01, 0x80],                 // test byte [rbx+1], 0x80
            &[0x48, 0xf7, 0xd1],                       // not rcx
            &[0xf6, 0x13],                             // not byte [rbx]
            &[0x48, 0xf7, 0xda],                       // neg rdx
            &[0xf7, 0x5b, 0x08],                       // neg dword [rbx+8]
            &[0x66, 0xf7, 0xdf],                       // neg di
            &[0x48, 0xc1, 0xe0, 0x05],                 // shl rax, 5
            &[0xc1, 0xfe, 0x03],                       // sar esi, 3
            &[0x48, 0xd1, 0xea],                       // shr rdx, 1
            &[0xd0, 0xc4],                             // rol ah, 1
            &[0xb1, 0x0d],                             // mov cl, 13
            &[0x48, 0xd3, 0xc7],                       // rol rdi, cl
            &[0xd3, 0x63, 0x0c],                       // shl dword [rbx+12], cl
            &[0xc0, 0x4b, 0x02, 0x03],                 // ror byte [rbx+2], 3
            &[0x66, 0xc1, 0xd7, 0x04],                 // rcl di, 4
            &[0x41, 0xc1, 0xd8, 0x07],                 // rcr r8d, 7
            &[0xf4],                                   // hlt
        ]
        .concat();
        let run = |fast: bool| {
            let mut cpu = Cpu::new(64 * 1024);
            cpu.set_fast_path(fast);
            cpu.load_at(0, &code);
            for (n, v) in [
                (1, 0x1234_5678_9abc_def0u64),
                (2, 7),
                (6, 0xfff0_0f0f),
                (7, 0x8001),
                (8, 0xdead_beef),
                (14, 0x55),
            ] {
                cpu.r[n] = v;
            }
            // One instruction at a time: every state on the way, not only the last.
            let mut trace = Vec::new();
            loop {
                let halt = cpu.run(1);
                let regs: Vec<u64> = (0..16).map(|n| cpu.reg(n)).collect();
                trace.push((regs, cpu.rflags(), cpu.ram[0x800..0x810].to_vec()));
                if halt != Halt::OutOfBudget {
                    assert_eq!(halt, Halt::Halted, "fast path {fast}");
                    break trace;
                }
            }
        };
        assert_eq!(run(true), run(false));
    }

    #[test]
    fn the_fast_path_leaves_what_step_leaves() {
        let code = [
            0x48, 0xc7, 0xc3, 0x00, 0x08, 0, 0, // mov rbx, 0x800
            0x48, 0xb8, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23,
            0x01, // mov rax, 0x0123456789abcdef
            0x48, 0x89, 0x03, // mov [rbx], rax
            0x66, 0x81, 0x43, 0x02, 0x34, 0x12, // add word [rbx+2], 0x1234
            0x8a, 0x63, 0x01, // mov ah, [rbx+1]
            0x00, 0xe0, // add al, ah
            0x48, 0x8d, 0x4c, 0x43, 0x10, // lea rcx, [rbx+rax*2+0x10]
            0x48, 0x0f, 0xbe, 0x13, // movsx rdx, byte [rbx]
            0x0f, 0xb7, 0x73, 0x02, // movzx esi, word [rbx+2]
            0x48, 0x63, 0x3b, // movsxd rdi, dword [rbx]
            0xf3, 0x0f, 0x1e, 0xfa, // endbr64
            0x0f, 0x1f, 0x44, 0x00, 0x00, // nop dword [rax+rax+0]
            0x66, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0, // nop word [rax+rax+0]
            0x0f, 0x1f, 0x05, 0, 0, 0, 0, // nop dword [rip+0]
            0x4c, 0x8b, 0x05, 0x00, 0x00, 0x00, 0x00, // mov r8, [rip+0]
            0x50, // push rax
            0x41, 0x59, // pop r9
            0x48, 0x39, 0xc8, // cmp rax, rcx
            0x72, 0x02, // jb +2
            0x31, 0xc0, // xor eax, eax (skipped when the branch is taken)
            0xe8, 0x01, 0, 0, 0,    // call +1
            0xf4, // hlt
            0x48, 0x85, 0xd2, // test rdx, rdx
            0x34, 0x5a, // xor al, 0x5a
            0xc3, // ret
        ];
        let run = |fast: bool| {
            let mut cpu = Cpu::new(64 * 1024);
            cpu.set_fast_path(fast);
            cpu.load_at(0, &code);
            assert_eq!(cpu.run(1000), Halt::Halted, "fast path {fast}");
            let regs: Vec<u64> = (0..16).map(|n| cpu.reg(n)).collect();
            (
                regs,
                cpu.rflags(),
                cpu.insns(),
                cpu.ram[0x800..0x810].to_vec(),
            )
        };
        assert_eq!(run(true), run(false));
    }

    /// A machine suspended between an `STI` and the instruction after it resumes
    /// still holding interrupts for that one instruction.
    #[test]
    fn a_snapshot_keeps_the_hold_sti_places_on_interrupts() {
        let mut cpu = Cpu::new(64 * 1024);
        let gate: u64 = 0x100 | 0x08 << 16 | 0x8e << 40;
        cpu.ram[0x2000 + 0x40 * 16..][..8].copy_from_slice(&gate.to_le_bytes());
        cpu.ram[0x100..0x103].copy_from_slice(&[0x89, 0xc3, 0xf4]); // mov ebx, eax ; hlt
        cpu.load_at(0, &[0xfb, 0xb8, 7, 0, 0, 0, 0x90, 0xf4]); // sti ; mov eax, 7 ; nop ; hlt
        cpu.sys_mut().idtr = (0x2000, 0xfff);
        cpu.sys_mut().lapic.set_irr(0x40);
        assert_eq!(cpu.run(1), Halt::OutOfBudget, "stopped just after STI");
        let mut resumed = Cpu::restore(&cpu.snapshot()).expect("restores");
        assert_eq!(resumed.run(100), Halt::Halted);
        assert_eq!(
            resumed.reg(3),
            7,
            "the instruction after STI still ran first"
        );
    }

    /// A machine that describes its devices in ACPI: every table sums to zero, the
    /// RSDT lists the MADT and the FADT, the FADT names the DSDT, the FACS and the
    /// PM1 blocks (whose control block reads `SCI_EN`), and the DSDT declares one
    /// `LNRO0005` device per virtio-mmio window with that window's base and IRQ.
    /// A machine not asked keeps the one-entry RSDT.
    #[test]
    fn devices_described_in_acpi_are_well_formed() {
        let read32 = |cpu: &Cpu, at: u64| {
            u32::from_le_bytes(cpu.ram[at as usize..at as usize + 4].try_into().unwrap())
        };
        let table = |cpu: &Cpu, at: u64| -> Vec<u8> {
            let len = read32(cpu, at + 4) as usize;
            cpu.ram[at as usize..at as usize + len].to_vec()
        };
        let sums_to_zero = |t: &[u8]| t.iter().fold(0u8, |a, &b| a.wrapping_add(b)) == 0;

        let mut plain = Cpu::new(2 * 1024 * 1024);
        plain.build_acpi_tables();
        assert_eq!(
            table(&plain, RSDT_PHYS).len(),
            36 + 4,
            "a machine not asked lists only the MADT"
        );

        let mut cpu = Cpu::new(2 * 1024 * 1024);
        cpu.build_acpi_tables();
        cpu.describe_devices_in_acpi();
        let rsdt = table(&cpu, RSDT_PHYS);
        assert!(sums_to_zero(&rsdt) && &rsdt[0..4] == b"RSDT");
        assert_eq!(
            rsdt[36..44],
            [
                (MADT_PHYS as u32).to_le_bytes(),
                (FADT_PHYS as u32).to_le_bytes()
            ]
            .concat()[..]
        );
        let fadt = table(&cpu, FADT_PHYS);
        assert!(sums_to_zero(&fadt) && &fadt[0..4] == b"FACP" && fadt.len() == 276 && fadt[8] == 6);
        assert_eq!(read32(&cpu, FADT_PHYS + 40), DSDT_PHYS as u32);
        assert_eq!(read32(&cpu, FADT_PHYS + 36), FACS_PHYS as u32);
        assert_eq!(read32(&cpu, FADT_PHYS + 64), u32::from(PM1A_CNT_PORT));
        assert_eq!(
            &cpu.ram[FACS_PHYS as usize..FACS_PHYS as usize + 4],
            b"FACS"
        );
        assert_eq!(
            cpu.port_in(PM1A_CNT_PORT) & 1,
            1,
            "the control block reads SCI_EN"
        );
        assert_eq!(cpu.port_in(PM1A_EVT_PORT), 0);
        let dsdt = table(&cpu, DSDT_PHYS);
        assert!(sums_to_zero(&dsdt) && &dsdt[0..4] == b"DSDT");
        let body = &dsdt[36..];
        let hids = body.windows(8).filter(|w| w == b"LNRO0005").count();
        assert_eq!(hids, 3, "block, 9p and net, with no display");
        for (base, irq) in [
            (VIRTIO_BLK_BASE, VIRTIO_BLK_IRQ),
            (VIRTIO_9P_BASE, VIRTIO_9P_IRQ),
            (VIRTIO_NET_BASE, VIRTIO_NET_IRQ),
        ] {
            // Memory32Fixed (read-write) at the window, then the extended interrupt.
            let mut crs = vec![0x86, 0x09, 0x00, 0x01];
            crs.extend_from_slice(&(base as u32).to_le_bytes());
            crs.extend_from_slice(&0x200u32.to_le_bytes());
            crs.extend_from_slice(&[0x89, 0x06, 0x00, 0x03, 0x01, irq, 0, 0, 0, 0x79, 0x00]);
            assert!(
                body.windows(crs.len()).any(|w| w == &crs[..]),
                "the window at {base:#x} with IRQ {irq}"
            );
        }
        // The Scope's PkgLength spans exactly the rest of the table.
        assert_eq!(body[0], 0x10);
        let scope_len = usize::from(body[1] & 0x0f) | (usize::from(body[2]) << 4);
        assert_eq!(body[1] >> 6, 1, "a two-byte PkgLength");
        assert_eq!(1 + scope_len, body.len());
    }
}
