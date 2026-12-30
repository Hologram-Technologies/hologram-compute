//! **The legacy PC** — an IA-32 machine of the kind the 105 v86 images of the
//! Hologram app shelf were made for: a 16/32-bit processor ([`cpu`]), the AT
//! motherboard devices ([`dev`]), a BIOS the host implements ([`bios`]), and
//! disks fetched in named 4 KiB blocks ([`disk`]).
//!
//! It sits beside the long-mode [`x64`](super::x64) core rather than inside it:
//! real mode, segmentation and the PC's legacy devices are a different machine,
//! and a guest of one never runs on the other.
//!
//! **Deterministic.** Time is virtual: every instruction is
//! [`NS_PER_INSN`] nanoseconds (or what [`Machine::set_speed`] chooses), every
//! I/O access [`NS_PER_IO`], and a halted
//! processor skips straight to the next timer event. The same image and the
//! same inputs give the same screen, the same RAM and the same state.
//!
//! **No boot to wait for.** The BIOS is not code the guest runs but the host
//! answering `INT 10h`, `13h`, `16h` and the rest through a trap in a tiny ROM,
//! so a machine reaches its boot sector in zero instructions.

pub mod bios;
pub mod cpu;
pub mod dev;
pub mod disk;
pub mod named;
mod regs;
pub mod snapshot;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cpu::{fl, Bus};
pub use cpu::{Cpu, Stop};
pub use disk::{BlockSource, Disk, Geometry, BLOCK};
pub use regs::Regs;

/// Virtual nanoseconds per instruction by default: a 100 MIPS processor.
pub const NS_PER_INSN: u64 = 10;
/// Virtual nanoseconds per I/O port access, as on the ISA bus.
pub const NS_PER_IO: u64 = 1_000;
/// The most instructions run between two looks at the devices.
const SLICE: u64 = 20_000;

/// Which drive the machine boots from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootDrive {
    Floppy,
    Hard,
    /// A CD-ROM, booted by El Torito.
    Cdrom,
}

/// Everything on the processor's bus: memory, devices and disks.
pub struct Board {
    /// The pages it reads in guest RAM directly (the first 1 MiB and above, the
    /// display's frame) are present: a machine resumed by name has fetched them.
    /// Not machine state.
    pub paged_in: bool,
    pub ram: Vec<u8>,
    pub pics: dev::Pics,
    pub pit: dev::Pit,
    pub kbc: dev::Kbc,
    pub cmos: dev::Cmos,
    pub vga: dev::Vga,
    pub fda: Option<Disk>,
    pub hda: Option<Disk>,
    /// The CD-ROM drive, `E0h` to the BIOS.
    pub cd: Option<Disk>,
    pub port61: u8,
    pub port92: u8,
    /// Virtual time, in nanoseconds.
    pub clock_ns: u64,
    /// Bytes the guest wrote to the debug port `0xE9`.
    pub debug_out: Vec<u8>,
    /// The int 09 handler's state: an `E0` prefix was seen.
    pub(crate) kbd_e0: bool,
    /// The guest asked for a reset.
    pub reset: bool,
    /// Log every BIOS call (vector and AX) to `debug_out`, for diagnosis.
    pub trace_bios: bool,
    /// Virtual nanoseconds per instruction.
    pub ns_per_insn: u64,
    /// The processor has an x87 unit: the equipment word and CMOS say so.
    pub fpu: bool,
    /// The El Torito boot entry the machine booted: media type, load segment,
    /// 512-byte sector count and the image's first 2048-byte block.
    pub el_torito: Option<(u8, u16, u16, u32)>,
    /// RAM the BIOS reports, when less than all of it (a display's frame
    /// buffer takes the top).
    pub mem_limit: Option<usize>,
    /// The Bochs DISPI index port's value (`01CEh`).
    pub dispi_index: u16,
    /// The VBE mode number last set through the BIOS.
    pub vbe_mode: u16,
    /// The screen as 32-bit BGRX pixels, for hosts that draw a frame buffer:
    /// width, height, pixels.
    pub scanout: (u32, u32, Vec<u8>),
    /// Disk blocks a resumed snapshot changed, by drive and block, waiting for
    /// their disk to be attached.
    pub parked: alloc::collections::BTreeMap<(u8, u64), Vec<u8>>,
    /// IRQ 0 raised, and taken by the BIOS's timer handler (diagnosis).
    pub irq0_counts: (u64, u64),
}

impl Board {
    fn a20_mask(&self) -> u32 {
        if self.kbc.a20 || self.port92 & 2 != 0 {
            0xffff_ffff
        } else {
            !(1 << 20)
        }
    }

    /// The PIT tick count at the current virtual time.
    pub fn pit_now(&self) -> u64 {
        (self.clock_ns as u128 * dev::PIT_HZ as u128 / 1_000_000_000) as u64
    }

    fn pit_to_ns(ticks: u64) -> u64 {
        (ticks as u128 * 1_000_000_000 / dev::PIT_HZ as u128) as u64
    }

    /// Physical memory read without side effects, for the host.
    pub fn peek(&self, addr: u32) -> u8 {
        self.ram.get(addr as usize).copied().unwrap_or(0xff)
    }

    /// Physical memory write from the host (the BIOS), ROM included.
    pub fn poke(&mut self, addr: u32, v: u8) {
        if let Some(b) = self.ram.get_mut(addr as usize) {
            *b = v;
        }
    }
    pub fn peek16(&self, a: u32) -> u16 {
        self.peek(a) as u16 | (self.peek(a + 1) as u16) << 8
    }
    pub fn poke16(&mut self, a: u32, v: u16) {
        self.poke(a, v as u8);
        self.poke(a + 1, (v >> 8) as u8);
    }

    fn retrace(&self) -> (bool, bool) {
        // 70 Hz frames of 449 lines; the last 49 lines are vertical blank.
        let frame_ns = 14_268_000u64;
        let t = self.clock_ns % frame_ns;
        let line = t * 449 / frame_ns;
        let in_line = (t * 449 % frame_ns) * 100 / frame_ns;
        (line >= 400, in_line >= 80)
    }
}

impl Bus for Board {
    #[inline]
    fn rd8(&mut self, addr: u32) -> u8 {
        let a = (addr & self.a20_mask()) as usize;
        if (0xa0000..0xb0000).contains(&a) && self.vga.planar_window() {
            return self.vga.mem_read(a as u32 - 0xa0000);
        }
        match self.ram.get(a) {
            Some(v) => *v,
            None => {
                // The BIOS ROM is also at the top of the 4 GiB space.
                if addr >= 0xffff_0000 {
                    self.ram[0xf0000 + (addr & 0xffff) as usize]
                } else {
                    0xff
                }
            }
        }
    }
    #[inline]
    fn wr8(&mut self, addr: u32, v: u8) {
        let a = (addr & self.a20_mask()) as usize;
        if (0xa0000..0x100000).contains(&a) {
            if a < 0xb0000 && self.vga.planar_window() {
                self.vga.mem_write(a as u32 - 0xa0000, v);
                return;
            }
            if a >= 0xc0000 {
                return; // ROM
            }
        }
        if let Some(b) = self.ram.get_mut(a) {
            *b = v;
        }
    }
    fn rd16(&mut self, addr: u32) -> u16 {
        let a = (addr & self.a20_mask()) as usize;
        if a + 1 < self.ram.len() && !(0x9_ffff..0xb_0000).contains(&a) {
            return u16::from_le_bytes([self.ram[a], self.ram[a + 1]]);
        }
        self.rd8(addr) as u16 | (self.rd8(addr.wrapping_add(1)) as u16) << 8
    }
    fn rd32(&mut self, addr: u32) -> u32 {
        let a = (addr & self.a20_mask()) as usize;
        if a + 3 < self.ram.len() && !(0x9_fffd..0xb_0000).contains(&a) {
            return u32::from_le_bytes([
                self.ram[a],
                self.ram[a + 1],
                self.ram[a + 2],
                self.ram[a + 3],
            ]);
        }
        self.rd16(addr) as u32 | (self.rd16(addr.wrapping_add(2)) as u32) << 16
    }

    fn io_in(&mut self, port: u16, size: u8) -> u32 {
        self.clock_ns += NS_PER_IO;
        if size > 1 {
            let lo = self.io_in(port, 1);
            let hi = self.io_in(port + 1, 1);
            let v = lo | hi << 8;
            if size == 4 {
                return v | self.io_in(port + 2, 2) << 16;
            }
            return v;
        }
        let now = self.pit_now();
        (match port {
            0x20 | 0x21 | 0xa0 | 0xa1 => self.pics.io_in(port),
            0x40..=0x42 => self.pit.io_in(port, now),
            0x60 => self.kbc.read_data(),
            0x61 => {
                let refresh = ((self.clock_ns / 15_085) & 1) as u8;
                let out2 = self.pit.ch[2].out(now) as u8;
                (self.port61 & 0x0f) | refresh << 4 | out2 << 5
            }
            0x64 => self.kbc.status(),
            0x71 => self.cmos.read(self.clock_ns / 1_000_000_000),
            0x92 => self.port92,
            0x3b0..=0x3df => {
                let (r, d) = self.retrace();
                self.vga.io_in(port, r, d)
            }
            _ => 0xff,
        }) as u32
    }

    fn io_out(&mut self, port: u16, size: u8, v: u32) {
        self.clock_ns += NS_PER_IO;
        if size > 1 {
            self.io_out(port, 1, v & 0xff);
            self.io_out(port + 1, 1, (v >> 8) & 0xff);
            if size == 4 {
                self.io_out(port + 2, 2, v >> 16);
            }
            return;
        }
        let v8 = v as u8;
        let now = self.pit_now();
        match port {
            0x20 | 0x21 | 0xa0 | 0xa1 => self.pics.io_out(port, v8),
            0x40..=0x43 => {
                self.pit.io_out(port, v8, now);
            }
            0x60 => {
                self.kbc.write_data(v8);
                if self.kbc.reset {
                    self.note_reset("8042 output port", v8);
                }
            }
            0x61 => {
                self.port61 = v8;
                self.pit.ch[2].gate = v8 & 1 != 0;
            }
            0x64 => {
                self.kbc.write_cmd(v8);
                if self.kbc.reset {
                    self.note_reset("8042 command", v8);
                }
            }
            0x70 => self.cmos.index = v8,
            0x71 => {
                let i = self.cmos.index as usize & 0x7f;
                self.cmos.ram[i] = v8;
            }
            0x92 => {
                self.port92 = v8 & !1;
                if v8 & 1 != 0 {
                    self.note_reset("port 92h", v8);
                }
            }
            0xe9 => self.debug_out.push(v8),
            0x3b0..=0x3df => self.vga.io_out(port, v8),
            _ => {}
        }
    }

    fn bios(&mut self, cpu: &mut Cpu, func: u8) {
        self.bios_call(cpu, func);
    }

    #[inline]
    fn low_ram(&self) -> &[u8] {
        &self.ram[..0xa0000]
    }
    #[inline]
    fn low_ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram[..0xa0000]
    }
}

/// A legacy PC: one processor and its board.
pub struct Machine {
    pub cpu: Cpu,
    pub board: Board,
    pub boot: BootDrive,
}

impl Machine {
    /// A machine with `ram_mib` MiB of memory, the BIOS installed, and no disks.
    pub fn new(ram_mib: u32) -> Self {
        let mut board = Board::bare();
        board.ram = vec![0u8; (ram_mib.max(2) as usize) << 20];
        board.install_bios();
        Machine {
            cpu: Cpu::new(),
            board,
            boot: BootDrive::Floppy,
        }
    }
}

impl Board {
    /// A board with no RAM, no BIOS written and no disks: what a snapshot's
    /// board state is read into.
    pub fn bare() -> Self {
        Board {
            ram: Vec::new(),
            pics: dev::Pics::new(),
            pit: dev::Pit::new(),
            kbc: dev::Kbc::new(),
            // 2026-11-26 12:00:00 UTC until the host sets the wall clock. A clock
            // reading 00:00:00 looks unset to MS-DOS, which then ignores the date.
            cmos: dev::Cmos::new(1_795_694_400),
            vga: dev::Vga::new(),
            fda: None,
            hda: None,
            cd: None,
            port61: 0,
            port92: 0,
            clock_ns: 0,
            debug_out: Vec::new(),
            kbd_e0: false,
            reset: false,
            trace_bios: false,
            ns_per_insn: NS_PER_INSN,
            fpu: false,
            el_torito: None,
            mem_limit: None,
            paged_in: false,
            dispi_index: 0,
            vbe_mode: 0,
            scanout: (0, 0, Vec::new()),
            irq0_counts: (0, 0),
            parked: alloc::collections::BTreeMap::new(),
        }
    }

    /// Attach a disk image as `drive`, putting back any blocks a resumed
    /// snapshot changed on it.
    pub fn attach(&mut self, drive: BootDrive, len: u64, src: Box<dyn BlockSource>) {
        let mut d = match drive {
            BootDrive::Floppy => Disk::floppy(len, src),
            BootDrive::Hard => Disk::hard(len, src),
            BootDrive::Cdrom => Disk::cdrom(len, src),
        };
        let id = drive as u8;
        let keys: Vec<(u8, u64)> = self
            .parked
            .range((id, 0)..=(id, u64::MAX))
            .map(|(k, _)| *k)
            .collect();
        for k in keys {
            let b = self.parked.remove(&k).expect("parked");
            if let Ok(block) = <&[u8; BLOCK]>::try_from(b.as_slice()) {
                d.apply_block(k.1, block);
            }
        }
        match drive {
            BootDrive::Floppy => self.fda = Some(d),
            BootDrive::Hard => self.hda = Some(d),
            BootDrive::Cdrom => self.cd = Some(d),
        }
    }
}

impl Machine {
    /// Set the wall-clock time (Unix seconds) the machine's clock reads at
    /// virtual time zero. Part of a run's inputs: the same epoch, the same run.
    pub fn set_epoch(&mut self, unix_secs: u64) {
        self.board.cmos.epoch = unix_secs;
    }

    /// Set the processor's speed in millions of instructions per virtual second.
    /// Matching what the host sustains keeps a busy guest's clock in step with
    /// real time; like the epoch, it is one of a run's inputs.
    pub fn set_speed(&mut self, mips: u32) {
        self.board.ns_per_insn = (1000 / mips.clamp(1, 1000)) as u64;
    }

    /// Attach a floppy image as drive A.
    pub fn attach_floppy(&mut self, len: u64, src: Box<dyn BlockSource>) {
        self.board.fda = Some(Disk::floppy(len, src));
        self.board.update_equipment();
    }

    /// Attach a CD-ROM image.
    pub fn attach_cdrom(&mut self, len: u64, src: Box<dyn BlockSource>) {
        self.board.cd = Some(Disk::cdrom(len, src));
    }

    /// Attach a hard disk image as drive C.
    pub fn attach_hard(&mut self, len: u64, src: Box<dyn BlockSource>) {
        self.board.hda = Some(Disk::hard(len, src));
        self.board.update_equipment();
    }

    /// Load the VGA BIOS fonts the host supplies (8x8 and 8x16 glyphs), so text
    /// drawn in graphics modes and the guest's own font reads have glyphs.
    pub fn set_fonts(&mut self, font8: &[u8; 2048], font16: &[u8; 4096]) {
        self.board.install_fonts(font8, font16);
    }

    /// Start the machine: the BIOS loads the boot sector of `drive` and jumps to it.
    pub fn power_on(&mut self, drive: BootDrive) {
        self.boot = drive;
        self.cpu = Cpu::new();
        self.board.boot(&mut self.cpu, drive);
    }

    /// The processor was reset (keyboard controller, port 92h or a triple
    /// fault). As the AT BIOS does, CMOS shutdown codes 5 and 0Ah resume real
    /// mode at the far pointer in `0040:0067` with memory kept: the way 286-era
    /// software returns from protected mode. Any other code reboots, with the
    /// BIOS's vectors, data area and devices put back as at power-on.
    fn processor_reset(&mut self) {
        let code = self.board.cmos.ram[0x0f];
        self.board.cmos.ram[0x0f] = 0;
        self.board.kbc.a20 = false;
        self.board.port92 = 0;
        if code == 0x05 || code == 0x0a {
            let mut cpu = Cpu::new();
            cpu.insns = self.cpu.insns;
            cpu.r = self.cpu.r;
            let off = self.board.peek16(0x467);
            let seg = self.board.peek16(0x469);
            cpu.set_seg_real(cpu::CS, seg);
            cpu.ip = off as u32;
            if code == 0x05 {
                self.board.pics.io_out(0x20, 0x20);
            }
            self.cpu = cpu;
            return;
        }
        let insns = self.cpu.insns;
        self.board.reset_platform();
        let d = self.boot;
        self.power_on(d);
        self.cpu.insns = insns;
    }

    /// Run at most `max_insns` instructions, or until `ns` of virtual time pass,
    /// whichever is first. A halted processor waits for the next timer event
    /// without running instructions. Returns why it stopped.
    pub fn run_for(&mut self, ns: u64, max_insns: u64) -> Stop {
        let end_ns = self.board.clock_ns + ns;
        let end_insns = self.cpu.insns.saturating_add(max_insns);
        loop {
            if self.board.reset {
                self.board.reset = false;
                self.board.kbc.reset = false;
                self.processor_reset();
            }
            self.board.tick();
            if self.board.clock_ns >= end_ns {
                return Stop::Budget;
            }
            if self.cpu.insns >= end_insns {
                return Stop::Budget;
            }
            if self.cpu.halted {
                if self.cpu.flags & fl::IF == 0 {
                    return Stop::Halted;
                }
                // Sleep to the next event: a key already waiting, or IRQ 0.
                let wake = if !self.board.kbc.queue.is_empty() || self.board.kbc.out.is_some() {
                    self.board.clock_ns
                } else {
                    Board::pit_to_ns(self.board.pit.next_irq0).max(self.board.clock_ns + 1)
                };
                if wake >= end_ns {
                    self.board.clock_ns = end_ns;
                    return Stop::Budget;
                }
                self.board.clock_ns = wake;
                self.board.tick();
                if let Some(v) = self.board.pics.take() {
                    self.cpu.halted = false;
                    let _ = self.cpu.interrupt(&mut self.board, v, None);
                }
                continue;
            }
            // Run up to the next timer interrupt, the slice, or the end.
            let to_irq = Board::pit_to_ns(self.board.pit.next_irq0)
                .saturating_sub(self.board.clock_ns)
                / self.board.ns_per_insn;
            let to_end = (end_ns - self.board.clock_ns) / self.board.ns_per_insn;
            let n = to_irq
                .max(1)
                .min(to_end.max(1))
                .min(SLICE)
                .min(end_insns - self.cpu.insns);
            let before = self.cpu.insns;
            let stop = self.cpu.run(&mut self.board, n, |b: &mut Board| {
                if b.pics.m.irr | b.pics.s.irr == 0 {
                    None
                } else {
                    b.pics.take()
                }
            });
            self.board.clock_ns += (self.cpu.insns - before) * self.board.ns_per_insn;
            if stop == Stop::TripleFault {
                self.board.reset = true;
            }
        }
    }

    /// Queue a key: `scancode` in set 1, released when `down` is false.
    pub fn key(&mut self, scancode: u8, down: bool) {
        let code = if down { scancode } else { scancode | 0x80 };
        self.board.kbc.queue.push_back(code);
    }

    /// Type text as key presses and releases (US layout).
    pub fn type_text(&mut self, s: &str) {
        for c in s.chars() {
            if let Some((sc, shift)) = bios::scancode_of(c) {
                if shift {
                    self.key(0x2a, true);
                }
                self.key(sc, true);
                self.key(sc, false);
                if shift {
                    self.key(0x2a, false);
                }
            }
        }
    }

    /// The text screen as lines, trailing blanks trimmed; empty in graphics modes.
    pub fn screen_text(&self) -> String {
        self.board.screen_text()
    }

    /// The screen as RGB pixels and its size, for any mode the platform draws.
    pub fn framebuffer(&self) -> (u32, u32, Vec<u8>) {
        self.board.framebuffer()
    }
}

impl Board {
    /// The RAM the BIOS reports to the guest.
    pub fn mem_size(&self) -> usize {
        self.mem_limit.unwrap_or(self.ram.len())
    }

    /// The guest asked for a processor reset.
    fn note_reset(&mut self, by: &str, v: u8) {
        self.reset = true;
        self.kbc.reset = false;
        if self.trace_bios {
            let line = alloc::format!(
                "reset by {by} ({v:#04x})
"
            );
            self.debug_out.extend_from_slice(line.as_bytes());
        }
    }

    /// The devices and BIOS data as at power-on; RAM above the BIOS area is kept.
    pub(crate) fn reset_platform(&mut self) {
        let epoch = self.cmos.epoch;
        let cmos_ram = self.cmos.ram;
        self.pics = dev::Pics::new();
        self.pit = dev::Pit::new();
        let now = self.pit_now();
        self.pit.next_irq0 = now + 0x10000;
        self.kbc = dev::Kbc::new();
        self.cmos = dev::Cmos::new(epoch);
        self.cmos.ram = cmos_ram;
        let planes = core::mem::take(&mut self.vga.planes);
        self.vga = dev::Vga::new();
        self.vga.planes = planes;
        self.port61 = 0;
        self.port92 = 0;
        self.kbd_e0 = false;
        self.install_bios();
    }

    /// Bring the devices up to the current virtual time.
    fn tick(&mut self) {
        let now = self.pit_now();
        if now >= self.pit.next_irq0 {
            self.pics.raise(0);
            self.irq0_counts.0 += 1;
            let p = self.pit.irq0_period();
            // One interrupt per period; a long gap does not queue a burst.
            self.pit.next_irq0 += p * ((now - self.pit.next_irq0) / p + 1);
        }
        if let Some(irq) = self.kbc.pump() {
            self.pics.raise(irq);
        }
    }

    /// The text screen as lines.
    pub fn screen_text(&self) -> String {
        let mode = self.peek(0x449);
        if !matches!(mode, 0..=3 | 7) {
            return String::new();
        }
        let cols = self.peek16(0x44a).max(40) as u32;
        let rows = self.peek(0x484) as u32 + 1;
        let rows = if rows < 2 { 25 } else { rows };
        let base = if mode == 7 { 0xb0000 } else { 0xb8000 } + self.vga.start() as u32 * 2;
        let mut s = String::new();
        let mut lines: Vec<String> = Vec::new();
        for r in 0..rows {
            let mut line = String::new();
            for c in 0..cols {
                let ch = self.peek(base + (r * cols + c) * 2);
                line.push(if (32..127).contains(&ch) {
                    ch as char
                } else {
                    ' '
                });
            }
            lines.push(String::from(line.trim_end()));
        }
        while lines.last().is_some_and(|l| l.is_empty()) {
            lines.pop();
        }
        for (i, l) in lines.iter().enumerate() {
            if i > 0 {
                s.push('\n');
            }
            s.push_str(l);
        }
        s
    }

    /// The screen as RGB pixels.
    pub fn framebuffer(&self) -> (u32, u32, Vec<u8>) {
        let mode = self.peek(0x449);
        let rgb = |i: u8| {
            let c = self.vga.dac[i as usize];
            [
                c[0] << 2 | c[0] >> 4,
                c[1] << 2 | c[1] >> 4,
                c[2] << 2 | c[2] >> 4,
            ]
        };
        if let Some(f) = self.vga.render_planar() {
            return f;
        }
        match mode {
            4..=6 => {
                let (w, bpp) = if mode == 6 { (640u32, 1u32) } else { (320, 2) };
                let mut px = Vec::with_capacity((w * 200 * 3) as usize);
                const CGA: [u8; 4] = [0, 3, 5, 7];
                for y in 0..200u32 {
                    let row = 0xb8000 + (y & 1) * 0x2000 + (y >> 1) * 80;
                    for x in 0..w {
                        let byte = self.peek(row + x * bpp / 8);
                        let shift = 8 - bpp - (x * bpp % 8);
                        let v = (byte >> shift) & ((1 << bpp) - 1) as u8;
                        let idx = if mode == 6 {
                            if v != 0 {
                                15
                            } else {
                                0
                            }
                        } else if v == 0 {
                            0
                        } else {
                            CGA[v as usize] + 8
                        };
                        px.extend_from_slice(&rgb(self.vga.attr[(idx & 15) as usize]));
                    }
                }
                (w, 200, px)
            }
            _ => {
                // Text: draw the 8x16 glyphs from the font in video ROM.
                let cols = self.peek16(0x44a).max(40) as u32;
                let rows = (self.peek(0x484) as u32 + 1).max(25);
                let base = if mode == 7 { 0xb0000 } else { 0xb8000 } + self.vga.start() as u32 * 2;
                let (w, h) = (cols * 8, rows * 16);
                let mut px = vec![0u8; (w * h * 3) as usize];
                for r in 0..rows {
                    for c in 0..cols {
                        let a = base + (r * cols + c) * 2;
                        let ch = self.peek(a) as u32;
                        let at = self.peek(a + 1);
                        let fg = rgb(self.vga.attr[(at & 15) as usize]);
                        let bg = rgb(self.vga.attr[((at >> 4) & 7) as usize]);
                        for y in 0..16 {
                            let bits = self.peek(bios::FONT16 + ch * 16 + y);
                            for x in 0..8 {
                                let on = bits & (0x80 >> x) != 0;
                                let o = (((r * 16 + y) * w + c * 8 + x) * 3) as usize;
                                px[o..o + 3].copy_from_slice(if on { &fg } else { &bg });
                            }
                        }
                    }
                }
                (w, h, px)
            }
        }
    }
}
