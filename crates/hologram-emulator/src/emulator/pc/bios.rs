//! The PC BIOS, answered by the host. The ROM at `F000` holds only stubs: each
//! service vector traps with `0F FF nn` and the host does the work, so nothing
//! of the BIOS is fetched, verified or executed as guest code beyond a few
//! bytes, and there is no power-on self test to run.
//!
//! The interfaces follow the IBM PC/AT BIOS as later BIOSes extended it (Ralf
//! Brown's Interrupt List is the usual reference): video (`10h`), equipment
//! (`11h`), memory (`12h`), disk (`13h`), serial (`14h`), system (`15h`),
//! keyboard (`16h`), printer (`17h`), boot (`19h`) and time (`1Ah`), plus the
//! timer (`08h`) and keyboard (`09h`) interrupt handlers.

use super::cpu::{fl, CS, DS, EAX, EBX, ECX, EDI, EDX, ES, ESI, ESP, SS};
use super::{Board, BootDrive, Regs};

/// The ROM segment.
const ROM: u32 = 0xf0000;
/// Where the stubs start in the ROM.
const STUBS: u16 = 0xe000;
/// The 8x8 font (256 glyphs) in video ROM.
pub const FONT8: u32 = 0xc0100;
/// The 8x16 font (256 glyphs) in video ROM.
pub const FONT16: u32 = 0xc0900;
/// The diskette parameter table (`INT 1Eh`).
const DPT: u16 = 0xefc7;
/// The configuration table `INT 15h AH=C0h` returns.
const CONFIG: u16 = 0xe6f5;
/// The fixed disk parameter table (`INT 41h`).
const FDPT: u16 = 0xe401;
/// The default interrupt handler: a bare `IRET`.
const IRET: u16 = 0xff53;

const BDA: u32 = 0x400;

impl Board {
    /// Write the ROM, the interrupt vector table and the BIOS data area.
    pub(super) fn install_bios(&mut self) {
        let mut at = STUBS;
        let mut stub = |b: &mut Board, code: &[u8]| -> u16 {
            let off = at;
            for (i, &c) in code.iter().enumerate() {
                b.poke(ROM + off as u32 + i as u32, c);
            }
            at += code.len() as u16;
            off
        };
        // A service: trap, then return discarding the caller's flags (the host
        // set CF/ZF and restored IF itself).
        let svc = |n: u8| [0x0f, 0xff, n, 0xca, 0x02, 0x00];
        let mut vec = [IRET; 256];
        for n in [0x10u8, 0x11, 0x12, 0x13, 0x14, 0x15, 0x17, 0x1a] {
            vec[n as usize] = stub(self, &svc(n));
        }
        // INT 16h: a read with no key waits for one with interrupts on.
        vec[0x16] = stub(
            self,
            &[
                0x0f, 0xff, 0x16, 0x73, 0x04, 0xfb, 0xf4, 0xeb, 0xf7, 0xca, 0x02, 0x00,
            ],
        );
        // INT 18h / 19h: boot.
        vec[0x18] = stub(self, &[0x0f, 0xff, 0x18]);
        vec[0x19] = stub(self, &[0x0f, 0xff, 0x19]);
        // IRQ 0: count the tick, call the user hook, end of interrupt. Like
        // IBM's handler it keeps DS, AX and DX across INT 1Ch, which hooks rely on.
        vec[0x08] = stub(
            self,
            &[
                0x1e, 0x50, 0x52, 0x0f, 0xff, 0x08, 0xcd, 0x1c, 0xfa, 0xb0, 0x20, 0xe6, 0x20, 0x5a,
                0x58, 0x1f, 0xcf,
            ],
        );
        // IRQ 1: read the scan code, translate it, end of interrupt.
        vec[0x09] = stub(
            self,
            &[
                0x50, 0xe4, 0x60, 0x0f, 0xff, 0x09, 0xb0, 0x20, 0xe6, 0x20, 0x58, 0xcf,
            ],
        );
        // The other IRQs: just end the interrupt.
        let eoi_m = stub(self, &[0x50, 0xb0, 0x20, 0xe6, 0x20, 0x58, 0xcf]);
        let eoi_s = stub(
            self,
            &[0x50, 0xb0, 0x20, 0xe6, 0xa0, 0xe6, 0x20, 0x58, 0xcf],
        );
        vec[0x0a..=0x0f].fill(eoi_m);
        vec[0x70..=0x77].fill(eoi_s);
        self.poke(ROM + IRET as u32, 0xcf);
        for (i, v) in vec.iter().enumerate() {
            self.poke16(i as u32 * 4, *v);
            self.poke16(i as u32 * 4 + 2, 0xf000);
        }
        // Vectors 60h-66h are the user's, and 79h is left for copy protection:
        // the PC BIOS (and SeaBIOS) leave them 0000:0000. Loaders test them,
        // and ISOLINUX reads them as data.
        for v in (0x60..=0x66).chain([0x79]) {
            self.poke16(v * 4, 0);
            self.poke16(v * 4 + 2, 0);
        }
        // Data pointers in the vector table.
        let far = |b: &mut Board, v: u32, seg: u16, off: u16| {
            b.poke16(v * 4, off);
            b.poke16(v * 4 + 2, seg);
        };
        far(self, 0x1e, 0xf000, DPT);
        far(self, 0x41, 0xf000, FDPT);
        far(self, 0x46, 0xf000, FDPT);
        far(self, 0x1f, 0xc000, (FONT8 - 0xc0000 + 1024) as u16);
        far(self, 0x43, 0xc000, (FONT8 - 0xc0000) as u16);
        far(self, 0x1d, 0xf000, 0xf0a4);
        // Diskette parameters for a 1.44 MB drive.
        for (i, &b) in [
            0xdfu8, 0x02, 0x25, 0x02, 0x12, 0x1b, 0xff, 0x6c, 0xf6, 0x0f, 0x08,
        ]
        .iter()
        .enumerate()
        {
            self.poke(ROM + DPT as u32 + i as u32, b);
        }
        // Configuration table: 8 bytes, model FC (AT), feature byte 1 bit 6 = 2nd PIC.
        for (i, &b) in [0x08u8, 0x00, 0xfc, 0x00, 0x01, 0x70, 0x00, 0x00, 0x00, 0x00]
            .iter()
            .enumerate()
        {
            self.poke(ROM + CONFIG as u32 + i as u32, b);
        }
        // Reset vector: INT 19h. Date and model byte.
        for (i, &b) in [0xcdu8, 0x19].iter().enumerate() {
            self.poke(0xffff0 + i as u32, b);
        }
        for (i, &b) in b"11/26/26".iter().enumerate() {
            self.poke(0xffff5 + i as u32, b);
        }
        self.poke(0xffffe, 0xfc);
        // A video ROM signature, so probes find a VGA.
        self.poke(0xc0000, 0x55);
        self.poke(0xc0001, 0xaa);
        self.poke(0xc0002, 0x40);
        self.init_bda();
    }

    fn init_bda(&mut self) {
        for a in BDA..BDA + 0x100 {
            self.poke(a, 0);
        }
        self.poke16(BDA + 0x13, 640);
        self.poke16(BDA + 0x1a, 0x1e);
        self.poke16(BDA + 0x1c, 0x1e);
        self.poke16(BDA + 0x80, 0x1e);
        self.poke16(BDA + 0x82, 0x3e);
        self.poke16(BDA + 0x63, 0x3d4);
        self.poke(BDA + 0x96, 0x10); // 101/102-key keyboard
        self.poke(BDA + 0x87, 0x60);
        self.poke(BDA + 0x88, 0x09);
        self.poke(BDA + 0x89, 0x11);
        self.cmos.ram[0x15] = 0x80;
        self.cmos.ram[0x16] = 0x02;
        self.cmos.ram[0x10] = 0x40; // drive A: 1.44 MB
        self.update_equipment();
        self.set_mode(3);
    }

    pub(crate) fn update_equipment(&mut self) {
        // Bit 0 floppy present, bit 1 x87 present, bits 4-5 = 10 (80x25 colour),
        // bits 6-7 drives-1.
        let mut eq: u16 = 0x0020;
        if self.fda.is_some() {
            eq |= 1;
        }
        if self.fpu {
            eq |= 2;
        }
        self.cmos.ram[0x14] = if self.fpu { 0x0f } else { 0x0d };
        self.poke16(BDA + 0x10, eq);
        self.poke(BDA + 0x75, self.hda.is_some() as u8);
        // Extended memory size in CMOS, in KiB above 1 MiB.
        let ext = ((self.mem_size() as u64 >> 10) - 1024).min(0xffff) as u16;
        self.cmos.ram[0x17] = ext as u8;
        self.cmos.ram[0x18] = (ext >> 8) as u8;
        self.cmos.ram[0x30] = ext as u8;
        self.cmos.ram[0x31] = (ext >> 8) as u8;
    }

    pub(super) fn install_fonts(&mut self, f8: &[u8; 2048], f16: &[u8; 4096]) {
        for (i, &b) in f8.iter().enumerate() {
            self.poke(FONT8 + i as u32, b);
        }
        for (i, &b) in f16.iter().enumerate() {
            self.poke(FONT16 + i as u32, b);
        }
        // The first 128 8x8 glyphs at their traditional place in the system ROM.
        for (i, &b) in f8[..1024].iter().enumerate() {
            self.poke(0xffa6e + i as u32, b);
        }
    }

    /// Load the boot sector and hand it the processor, as `INT 19h` does.
    pub(crate) fn boot<C: Regs>(&mut self, cpu: &mut C, drive: BootDrive) {
        for s in 0..6 {
            cpu.set_seg_real(s, 0);
        }
        cpu.clear_regs();
        cpu.set_reg32(ESP, 0x7c00);
        cpu.set_ip(0x7c00);
        cpu.set_flags(0x202);
        if drive == BootDrive::Cdrom && self.boot_el_torito(cpu) {
            return;
        }
        let (dl, disk) = match drive {
            BootDrive::Floppy | BootDrive::Cdrom => (0x00u8, self.fda.as_mut()),
            BootDrive::Hard => (0x80, self.hda.as_mut()),
        };
        let mut sec = [0u8; 512];
        if let Some(d) = disk {
            d.read_sector(0, &mut sec);
        }
        for (i, &b) in sec.iter().enumerate() {
            self.poke(0x7c00 + i as u32, b);
        }
        cpu.set_reg32(EDX, dl as u32);
    }

    /// Boot a CD by the El Torito specification: an emulated floppy becomes
    /// drive A; a no-emulation image is loaded where its catalog says.
    fn boot_el_torito<C: Regs>(&mut self, cpu: &mut C) -> bool {
        let Some(cd) = self.cd.as_mut() else {
            return false;
        };
        let mut brvd = [0u8; 2048];
        if !cd.read_at(17 * 2048, &mut brvd)
            || &brvd[1..6] != b"CD001"
            || &brvd[7..30] != b"EL TORITO SPECIFICATION"
        {
            return false;
        }
        let cat = u32::from_le_bytes([brvd[0x47], brvd[0x48], brvd[0x49], brvd[0x4a]]) as u64;
        let mut c = [0u8; 2048];
        if !cd.read_at(cat * 2048, &mut c) || c[0] != 1 || c[0x20] != 0x88 {
            return false;
        }
        let e = &c[0x20..0x40];
        let media = e[1] & 0x0f;
        let load_seg = match u16::from_le_bytes([e[2], e[3]]) {
            0 => 0x07c0,
            s => s,
        };
        let count = u16::from_le_bytes([e[6], e[7]]) as usize;
        let rba = u32::from_le_bytes([e[8], e[9], e[10], e[11]]) as u64;
        self.el_torito = Some((media, load_seg, count as u16, rba as u32));
        if (1..=3).contains(&media) {
            let size = [0usize, 1_228_800, 1_474_560, 2_949_120][media as usize];
            let mut img = alloc::vec![0u8; size];
            if !cd.read_at(rba * 2048, &mut img) {
                return false;
            }
            self.fda = Some(super::Disk::floppy(
                size as u64,
                alloc::boxed::Box::new(img),
            ));
            self.update_equipment();
            let mut sec = [0u8; 512];
            self.fda.as_mut().unwrap().read_sector(0, &mut sec);
            for (i, &b) in sec.iter().enumerate() {
                self.poke(0x7c00 + i as u32, b);
            }
            cpu.set_reg32(EDX, 0);
            return true;
        }
        let mut img = alloc::vec![0u8; count.max(1) * 512];
        if !cd.read_at(rba * 2048, &mut img) {
            return false;
        }
        let at = (load_seg as u32) << 4;
        for (i, &b) in img.iter().enumerate() {
            self.poke(at + i as u32, b);
        }
        cpu.set_seg_real(CS, load_seg);
        cpu.set_ip(0);
        if load_seg == 0x07c0 {
            cpu.set_seg_real(CS, 0);
            cpu.set_ip(0x7c00);
        }
        cpu.set_reg32(EDX, 0xe0);
        true
    }

    /// The host side of the `0F FF nn` trap.
    pub(crate) fn bios_call<C: Regs>(&mut self, cpu: &mut C, func: u8) {
        // A service stub returns with RETF 2, discarding the caller's flags:
        // carry their IF and TF over so interrupts stay as the caller had them.
        if !matches!(func, 0x08 | 0x09 | 0x18 | 0x19) {
            let sp = cpu.reg32(ESP) & 0xffff;
            let stacked = self.peek16(cpu.seg_base(SS) + ((sp + 4) & 0xffff)) as u32;
            cpu.set_flags((cpu.flags() & !(fl::IF | fl::TF)) | (stacked & (fl::IF | fl::TF)));
        }
        if self.trace_bios && !matches!(func, 0x08 | 0x09 | 0x16) {
            let line = alloc::format!(
                "int{:02x} ax={:04x} bx={:04x} cx={:04x} dx={:04x}
",
                func,
                cpu.r16(EAX),
                cpu.r16(EBX),
                cpu.r16(ECX),
                cpu.r16(EDX)
            );
            self.debug_out.extend_from_slice(line.as_bytes());
        }
        match func {
            0x08 => self.irq0(),
            0x09 => self.irq1(cpu),
            0x10 => self.int10(cpu),
            0x11 => cpu.set_r16(EAX, self.peek16(BDA + 0x10)),
            0x12 => cpu.set_r16(EAX, self.peek16(BDA + 0x13)),
            0x13 => self.int13(cpu),
            0x14 => cpu.set_r8(4, 0x80),
            0x15 => self.int15(cpu),
            0x16 => self.int16(cpu),
            0x17 => cpu.set_r8(4, 0x00),
            0x18 | 0x19 => {
                let d = if self.fda.is_some() {
                    BootDrive::Floppy
                } else {
                    BootDrive::Hard
                };
                self.boot(cpu, d);
            }
            0x1a => self.int1a(cpu),
            _ => {}
        }
    }

    fn set_cf<C: Regs>(cpu: &mut C, on: bool) {
        if on {
            cpu.set_flags(cpu.flags() | fl::CF)
        } else {
            cpu.set_flags(cpu.flags() & !fl::CF)
        }
    }
    fn set_zf<C: Regs>(cpu: &mut C, on: bool) {
        if on {
            cpu.set_flags(cpu.flags() | fl::ZF)
        } else {
            cpu.set_flags(cpu.flags() & !fl::ZF)
        }
    }

    // ---- timer ---------------------------------------------------------------

    fn irq0(&mut self) {
        self.irq0_counts.1 += 1;
        let mut t = self.peek16(BDA + 0x6c) as u32 | (self.peek16(BDA + 0x6e) as u32) << 16;
        t += 1;
        if t >= 0x1800b0 {
            t = 0;
            self.poke(BDA + 0x70, 1);
        }
        self.poke16(BDA + 0x6c, t as u16);
        self.poke16(BDA + 0x6e, (t >> 16) as u16);
        let m = self.peek(BDA + 0x40);
        if m > 0 {
            self.poke(BDA + 0x40, m - 1);
        }
    }

    fn int1a<C: Regs>(&mut self, cpu: &mut C) {
        let ah = cpu.r8(4);
        let bcd = |v: u64| -> u8 { ((v / 10) << 4 | (v % 10)) as u8 };
        let secs = self.clock_ns / 1_000_000_000 + self.cmos.epoch;
        match ah {
            0x00 => {
                cpu.set_r16(ECX, self.peek16(BDA + 0x6e));
                cpu.set_r16(EDX, self.peek16(BDA + 0x6c));
                cpu.set_r8(0, self.peek(BDA + 0x70));
                self.poke(BDA + 0x70, 0);
            }
            0x01 => {
                self.poke16(BDA + 0x6e, cpu.r16(ECX));
                self.poke16(BDA + 0x6c, cpu.r16(EDX));
            }
            0x02 => {
                let s = secs % 86400;
                cpu.set_r8(5, bcd(s / 3600));
                cpu.set_r8(1, bcd(s / 60 % 60));
                cpu.set_r8(6, bcd(s % 60));
                cpu.set_r8(2, 0);
                Self::set_cf(cpu, false);
            }
            0x04 => {
                self.cmos.index = 0x09;
                let yy = self.cmos.read(self.clock_ns / 1_000_000_000);
                self.cmos.index = 0x32;
                let cc = self.cmos.read(self.clock_ns / 1_000_000_000);
                self.cmos.index = 0x08;
                let mm = self.cmos.read(self.clock_ns / 1_000_000_000);
                self.cmos.index = 0x07;
                let dd = self.cmos.read(self.clock_ns / 1_000_000_000);
                cpu.set_r8(5, cc);
                cpu.set_r8(1, yy);
                cpu.set_r8(6, mm);
                cpu.set_r8(2, dd);
                Self::set_cf(cpu, false);
            }
            0x03 | 0x05 => Self::set_cf(cpu, false),
            _ => Self::set_cf(cpu, true),
        }
    }

    // ---- keyboard --------------------------------------------------------------

    fn irq1<C: Regs>(&mut self, cpu: &mut C) {
        let sc = cpu.r8(0);
        if sc == 0xe0 {
            self.kbd_e0 = true;
            return;
        }
        let e0 = core::mem::take(&mut self.kbd_e0);
        let up = sc & 0x80 != 0;
        let code = sc & 0x7f;
        let mut f = self.peek(BDA + 0x17);
        let bit = match code {
            0x2a | 0x36 => Some(if code == 0x2a { 2 } else { 1 }),
            0x1d => Some(4),
            0x38 => Some(8),
            _ => None,
        };
        if let Some(bit) = bit {
            if up {
                f &= !bit
            } else {
                f |= bit
            }
            self.poke(BDA + 0x17, f);
            return;
        }
        if up {
            return;
        }
        match code {
            0x3a => {
                self.poke(BDA + 0x17, f ^ 0x40);
                return;
            }
            0x45 => {
                self.poke(BDA + 0x17, f ^ 0x20);
                return;
            }
            0x46 => {
                self.poke(BDA + 0x17, f ^ 0x10);
                return;
            }
            _ => {}
        }
        let shift = f & 3 != 0;
        let caps = f & 0x40 != 0;
        let ctrl = f & 4 != 0;
        let alt = f & 8 != 0;
        let Some(word) = translate(code, shift, caps, ctrl, alt, e0) else {
            return;
        };
        self.push_key(word);
    }

    fn push_key(&mut self, word: u16) -> bool {
        let start = self.peek16(BDA + 0x80);
        let end = self.peek16(BDA + 0x82);
        let head = self.peek16(BDA + 0x1a);
        let tail = self.peek16(BDA + 0x1c);
        let mut next = tail + 2;
        if next >= end {
            next = start;
        }
        if next == head {
            return false;
        }
        self.poke16(BDA + tail as u32, word);
        self.poke16(BDA + 0x1c, next);
        true
    }

    fn int16<C: Regs>(&mut self, cpu: &mut C) {
        let ah = cpu.r8(4);
        let start = self.peek16(BDA + 0x80);
        let end = self.peek16(BDA + 0x82);
        let head = self.peek16(BDA + 0x1a);
        let tail = self.peek16(BDA + 0x1c);
        let ext = ah & 0x10 != 0;
        let fix = |w: u16| -> u16 {
            // The non-extended calls never see E0 as the ASCII byte.
            if !ext && w & 0xff == 0xe0 && w >> 8 != 0 {
                w & 0xff00
            } else {
                w
            }
        };
        Self::set_cf(cpu, false);
        match ah & 0xef {
            0x00 => {
                if head == tail {
                    // The stub halts and asks again once a key arrives.
                    Self::set_cf(cpu, true);
                    return;
                }
                let w = self.peek16(BDA + head as u32);
                let mut n = head + 2;
                if n >= end {
                    n = start;
                }
                self.poke16(BDA + 0x1a, n);
                cpu.set_r16(EAX, fix(w));
            }
            0x01 => {
                if head == tail {
                    Self::set_zf(cpu, true);
                } else {
                    Self::set_zf(cpu, false);
                    cpu.set_r16(EAX, fix(self.peek16(BDA + head as u32)));
                }
            }
            0x02 => {
                cpu.set_r8(0, self.peek(BDA + 0x17));
                if ext {
                    cpu.set_r8(4, self.peek(BDA + 0x18));
                }
            }
            0x05 => {
                let ok = self.push_key(cpu.r16(ECX));
                cpu.set_r8(0, !ok as u8);
            }
            0x03 | 0x04 => {}
            _ => {}
        }
    }

    // ---- disk ------------------------------------------------------------------

    fn disk_for(&mut self, dl: u8) -> Option<&mut super::Disk> {
        match dl {
            0x00 => self.fda.as_mut(),
            0x80 => self.hda.as_mut(),
            0xe0 => self.cd.as_mut(),
            _ => None,
        }
    }

    fn int13<C: Regs>(&mut self, cpu: &mut C) {
        let ah = cpu.r8(4);
        let dl = cpu.r8(2);
        let status = |b: &mut Board, cpu: &mut C, st: u8| {
            cpu.set_r8(4, st);
            Self::set_cf(cpu, st != 0);
            if dl & 0x80 != 0 {
                b.poke(BDA + 0x74, st);
            } else {
                b.poke(BDA + 0x41, st);
            }
        };
        if self.disk_for(dl).is_none() {
            // DOS probes the second floppy and the second hard disk.
            if ah == 0x15 {
                cpu.set_r8(4, 0);
                Self::set_cf(cpu, false);
                return;
            }
            if ah == 0x08 && dl < 0x80 {
                // Report the drive count with no such drive.
                cpu.set_r16(EBX, 0);
                cpu.set_r16(ECX, 0);
                cpu.set_r8(6, 0);
                cpu.set_r8(2, self.fda.is_some() as u8);
                status(self, cpu, 0);
                return;
            }
            status(self, cpu, 0x01);
            return;
        }
        match ah {
            0x00 | 0x0d => status(self, cpu, 0),
            0x01 => {
                let st = if dl & 0x80 != 0 {
                    self.peek(BDA + 0x74)
                } else {
                    self.peek(BDA + 0x41)
                };
                cpu.set_r8(0, st);
                status(self, cpu, 0);
            }
            0x02..=0x04 => {
                let count = cpu.r8(0) as u32;
                let cx = cpu.r16(ECX);
                let cyl = (cx >> 8) as u32 | ((cx & 0xc0) as u32) << 2;
                let sec = (cx & 0x3f) as u32;
                let head = cpu.r8(6) as u32;
                let g = self.disk_for(dl).map(|d| d.geom).unwrap();
                if sec == 0 || sec > g.spt || head >= g.heads {
                    status(self, cpu, 0x04);
                    return;
                }
                let lba = ((cyl * g.heads + head) * g.spt + sec - 1) as u64;
                let buf = cpu.seg_base(ES).wrapping_add(cpu.r16(EBX) as u32);
                let (done, st) = self.transfer(dl, ah, lba, count, buf);
                cpu.set_r8(0, done as u8);
                status(self, cpu, st);
            }
            0x05 => status(self, cpu, 0),
            0x08 => {
                let d = self.disk_for(dl).unwrap();
                let g = d.geom;
                let floppy = d.floppy;
                let maxc = g.cyls - 1;
                cpu.set_r8(5, maxc as u8);
                cpu.set_r8(1, ((maxc >> 2) & 0xc0) as u8 | g.spt as u8);
                cpu.set_r8(6, (g.heads - 1) as u8);
                if floppy {
                    cpu.set_r8(2, 1);
                    cpu.set_r8(
                        3,
                        if g.spt >= 36 {
                            5
                        } else if g.spt >= 18 {
                            4
                        } else if g.spt == 15 {
                            2
                        } else {
                            3
                        },
                    );
                    cpu.set_seg_real(ES, 0xf000);
                    cpu.set_r16(EDI, DPT);
                } else {
                    cpu.set_r8(2, 1);
                }
                status(self, cpu, 0);
            }
            0x10 | 0x11 | 0x14 | 0x16 => status(self, cpu, 0),
            0x15 => {
                let d = self.disk_for(dl).unwrap();
                if d.floppy {
                    cpu.set_r8(4, 0x02);
                } else {
                    let n = d.sectors() as u32;
                    cpu.set_r8(4, 0x03);
                    cpu.set_r16(ECX, (n >> 16) as u16);
                    cpu.set_r16(EDX, n as u16);
                }
                Self::set_cf(cpu, false);
            }
            0x41 => {
                if cpu.r16(EBX) == 0x55aa && dl & 0x80 != 0 {
                    // Extensions on hard disks and the CD-ROM.
                    cpu.set_r16(EBX, 0xaa55);
                    cpu.set_r8(4, 0x21);
                    cpu.set_r16(ECX, 0x0001);
                    Self::set_cf(cpu, false);
                } else {
                    status(self, cpu, 0x01);
                }
            }
            0x42 | 0x43 => {
                let p = cpu.seg_base(DS).wrapping_add(cpu.r16(ESI) as u32);
                let count = self.peek16(p + 2) as u32;
                let off = self.peek16(p + 4) as u32;
                let seg = self.peek16(p + 6) as u32;
                let lba = self.peek16(p + 8) as u64
                    | (self.peek16(p + 10) as u64) << 16
                    | (self.peek16(p + 12) as u64) << 32;
                let (done, st) = self.transfer(
                    dl,
                    if ah == 0x42 { 2 } else { 3 },
                    lba,
                    count,
                    (seg << 4) + off,
                );
                self.poke16(p + 2, done as u16);
                status(self, cpu, st);
            }
            0x48 => {
                let p = cpu.seg_base(DS).wrapping_add(cpu.r16(ESI) as u32);
                let d = self.disk_for(dl).unwrap();
                let g = d.geom;
                let n = d.sectors();
                let ss = d.sector_size as u16;
                self.poke16(p, 0x1a);
                self.poke16(p + 2, 0x02);
                self.poke16(p + 4, g.cyls as u16);
                self.poke16(p + 6, 0);
                self.poke16(p + 8, g.heads as u16);
                self.poke16(p + 10, 0);
                self.poke16(p + 12, g.spt as u16);
                self.poke16(p + 14, 0);
                for i in 0..4 {
                    self.poke16(p + 16 + i * 2, (n >> (16 * i)) as u16);
                }
                self.poke16(p + 24, ss);
                status(self, cpu, 0);
            }
            0x4b => {
                // Terminate disk emulation (AL=0) or report its status (AL=1): the
                // El Torito specification packet of the entry the machine booted.
                let Some((media, load_seg, count, rba)) = self.el_torito else {
                    status(self, cpu, 0x01);
                    return;
                };
                let p = cpu.seg_base(DS).wrapping_add(cpu.r16(ESI) as u32);
                for k in 0..0x13 {
                    self.poke(p + k, 0);
                }
                self.poke(p, 0x13);
                self.poke(p + 1, media);
                self.poke(p + 2, if media == 0 { 0xe0 } else { 0x00 });
                self.poke16(p + 4, rba as u16);
                self.poke16(p + 6, (rba >> 16) as u16);
                self.poke16(p + 0x0c, load_seg);
                self.poke16(p + 0x0e, count);
                status(self, cpu, 0);
            }
            _ => status(self, cpu, 0x01),
        }
    }

    /// Move `count` sectors between the disk and physical memory at `buf`.
    /// Returns the sectors done and the BIOS status.
    fn transfer(&mut self, dl: u8, ah: u8, lba: u64, count: u32, buf: u32) -> (u32, u8) {
        let mut sec = [0u8; 512];
        let mut big = [0u8; 2048];
        let mask = if self.kbc.a20 || self.port92 & 2 != 0 {
            0xffff_ffff
        } else {
            !(1u32 << 20)
        };
        for i in 0..count {
            let n = lba + i as u64;
            let Some(d) = self.disk_for(dl) else {
                return (i, 0x01);
            };
            if n >= d.sectors() {
                return (i, 0x04);
            }
            let ss = d.sector_size;
            let a = buf.wrapping_add(i * ss);
            match ah {
                2 => {
                    let data: &[u8] = if ss == 2048 {
                        if !d.read_at(n * 2048, &mut big) {
                            return (i, 0x20);
                        }
                        &big
                    } else {
                        if !d.read_sector(n, &mut sec) {
                            return (i, 0x20);
                        }
                        &sec
                    };
                    for (j, &b) in data.to_vec().iter().enumerate() {
                        let p = a.wrapping_add(j as u32) & mask;
                        if !(0xc0000..0x100000).contains(&p) {
                            self.poke(p, b);
                        }
                    }
                }
                3 if ss == 2048 => return (i, 0x03),
                3 => {
                    for (j, s) in sec.iter_mut().enumerate() {
                        *s = self.peek(a.wrapping_add(j as u32) & mask);
                    }
                    let d = self.disk_for(dl).unwrap();
                    if !d.write_sector(n, &sec) {
                        return (i, 0x20);
                    }
                }
                _ => {}
            }
        }
        (count, 0)
    }

    // ---- system ------------------------------------------------------------------

    fn int15<C: Regs>(&mut self, cpu: &mut C) {
        let ah = cpu.r8(4);
        let ram = self.mem_size() as u32;
        Self::set_cf(cpu, false);
        match ah {
            0x24 => {
                match cpu.r8(0) {
                    0 => self.kbc.a20 = false,
                    1 => self.kbc.a20 = true,
                    2 => cpu.set_r8(0, (self.kbc.a20 || self.port92 & 2 != 0) as u8),
                    3 => cpu.set_r16(EBX, 3),
                    _ => {}
                }
                cpu.set_r8(4, 0);
            }
            0x4f => Self::set_cf(cpu, true),
            0x86 | 0x90 | 0x91 => cpu.set_r8(4, 0),
            0x87 => {
                // Block move between descriptors in the GDT at ES:SI.
                let g = cpu.seg_base(ES).wrapping_add(cpu.r16(ESI) as u32);
                let base = |b: &Board, d: u32| -> u32 {
                    b.peek16(d + 2) as u32
                        | (b.peek(d + 4) as u32) << 16
                        | (b.peek(d + 7) as u32) << 24
                };
                let src = base(self, g + 0x10);
                let dst = base(self, g + 0x18);
                let n = cpu.r16(ECX) as u32 * 2;
                for i in 0..n {
                    let v = self.peek(src + i);
                    self.poke(dst + i, v);
                }
                cpu.set_r8(4, 0);
            }
            0x88 => cpu.set_r16(EAX, ((ram >> 10) - 1024).min(0xfc00) as u16),
            0xc0 => {
                cpu.set_seg_real(ES, 0xf000);
                cpu.set_r16(EBX, CONFIG);
                cpu.set_r8(4, 0);
            }
            0xe8 if cpu.r8(0) == 0x01 => {
                let kb = ((ram >> 10) - 1024).min(15 * 1024);
                let above = ram.saturating_sub(16 << 20) >> 16;
                cpu.set_r16(EAX, kb as u16);
                cpu.set_r16(ECX, kb as u16);
                cpu.set_r16(EBX, above as u16);
                cpu.set_r16(EDX, above as u16);
            }
            0xe8 if cpu.r8(0) == 0x20 && cpu.reg32(EDX) == 0x534d_4150 => {
                let map: [(u64, u64, u32); 4] = [
                    (0, 0x9fc00, 1),
                    (0x9fc00, 0x400, 2),
                    (0xf0000, 0x10000, 2),
                    (0x100000, ram as u64 - 0x100000, 1),
                ];
                let i = cpu.reg32(EBX) as usize;
                if i >= map.len() {
                    Self::set_cf(cpu, true);
                    return;
                }
                let (b, l, t) = map[i];
                let p = cpu.seg_base(ES).wrapping_add(cpu.r16(EDI) as u32);
                for k in 0..4 {
                    self.poke16(p + k * 2, (b >> (16 * k)) as u16);
                    self.poke16(p + 8 + k * 2, (l >> (16 * k)) as u16);
                }
                self.poke16(p + 16, t as u16);
                self.poke16(p + 18, 0);
                cpu.set_reg32(EAX, 0x534d_4150);
                cpu.set_reg32(ECX, 20);
                cpu.set_reg32(EBX, if i + 1 < map.len() { i as u32 + 1 } else { 0 });
            }
            _ => {
                cpu.set_r8(4, 0x86);
                Self::set_cf(cpu, true);
            }
        }
    }

    // ---- video -------------------------------------------------------------------

    fn cols(&self) -> u32 {
        self.peek16(BDA + 0x4a).max(1) as u32
    }
    fn rows(&self) -> u32 {
        self.peek(BDA + 0x84) as u32 + 1
    }
    fn text_mode(&self) -> bool {
        matches!(self.peek(BDA + 0x49), 0..=3 | 7)
    }
    fn text_base(&self, page: u8) -> u32 {
        let base = if self.peek(BDA + 0x49) == 7 {
            0xb0000
        } else {
            0xb8000
        };
        base + page as u32 * self.peek16(BDA + 0x4c) as u32
    }
    fn cursor(&self, page: u8) -> (u32, u32) {
        let w = self.peek16(BDA + 0x50 + page as u32 * 2);
        ((w >> 8) as u32, (w & 0xff) as u32)
    }
    fn set_cursor(&mut self, page: u8, row: u32, col: u32) {
        self.poke16(BDA + 0x50 + page as u32 * 2, (row << 8 | col) as u16);
        if page == self.peek(BDA + 0x62) {
            let pos = (self.peek16(BDA + 0x4e) as u32 / 2 + row * self.cols() + col) as u16;
            self.vga.crtc[0x0e] = (pos >> 8) as u8;
            self.vga.crtc[0x0f] = pos as u8;
        }
    }

    pub(super) fn set_mode(&mut self, mode: u8) {
        let clear = mode & 0x80 == 0;
        let mode = mode & 0x7f;
        let (cols, rows, page_size) = match mode {
            0 | 1 => (40u16, 25u8, 0x800u16),
            2 | 3 | 7 => (80, 25, 0x1000),
            4 | 5 | 0x0d | 0x13 => (40, 25, 0x4000),
            _ => (80, 25, 0x8000),
        };
        self.poke(BDA + 0x49, mode);
        self.poke16(BDA + 0x4a, cols);
        self.poke16(BDA + 0x4c, page_size);
        self.poke16(BDA + 0x4e, 0);
        self.poke(BDA + 0x84, rows - 1);
        self.poke16(BDA + 0x85, if mode < 4 || mode == 7 { 16 } else { 8 });
        self.poke(BDA + 0x62, 0);
        for p in 0..8 {
            self.poke16(BDA + 0x50 + p * 2, 0);
        }
        self.poke16(BDA + 0x60, 0x0607);
        // Programming a graphics mode clears the planes; keep them on a no-clear set.
        let keep = (!clear).then(|| self.vga.planes.clone());
        self.vga.program_mode(mode);
        if let Some(p) = keep {
            self.vga.planes = p;
        }
        self.vga.crtc[0x0e] = 0;
        self.vga.crtc[0x0f] = 0;
        if mode == 0x13 {
            self.vga.reset_palette();
            for (i, a) in self.vga.attr.iter_mut().take(16).enumerate() {
                *a = i as u8;
            }
        } else {
            self.vga.load_ega_palette();
        }
        if clear {
            match mode {
                0..=3 => {
                    for i in 0..0x4000u32 {
                        self.poke(0xb8000 + i * 2, b' ');
                        self.poke(0xb8000 + i * 2 + 1, 0x07);
                    }
                }
                7 => {
                    for i in 0..0x4000u32 {
                        self.poke(0xb0000 + i * 2, b' ');
                        self.poke(0xb0000 + i * 2 + 1, 0x07);
                    }
                }
                4..=6 => {
                    for i in 0..0x8000u32 {
                        self.poke(0xb8000 + i, 0);
                    }
                }
                _ => {}
            }
        }
    }

    /// A byte of mode 13h's linear frame, as the processor sees it (chain 4).
    fn vram13(&self, off: u32) -> u8 {
        let o = off as usize & 0xffff;
        self.vga.planes[o & 3][o & !3]
    }
    fn set_vram13(&mut self, off: u32, v: u8) {
        let o = off as usize & 0xffff;
        self.vga.planes[o & 3][o & !3] = v;
    }

    /// Scroll a text window, as `INT 10h` functions 06h and 07h describe it.
    #[allow(clippy::too_many_arguments)]
    fn scroll(
        &mut self,
        up: bool,
        lines: u32,
        attr: u8,
        top: u32,
        left: u32,
        bottom: u32,
        right: u32,
    ) {
        let cols = self.cols();
        let rows = self.rows();
        let bottom = bottom.min(rows - 1);
        let right = right.min(cols - 1);
        if top > bottom || left > right {
            return;
        }
        let base = self.text_base(self.peek(BDA + 0x62));
        let h = bottom - top + 1;
        let n = if lines == 0 || lines > h { h } else { lines };
        let cell = |r: u32, c: u32| base + (r * cols + c) * 2;
        let rows_iter: alloc::vec::Vec<u32> = if up {
            (top..=bottom).collect()
        } else {
            (top..=bottom).rev().collect()
        };
        for r in rows_iter {
            let src = if up { r + n } else { r.wrapping_sub(n) };
            let inside = if up { src <= bottom } else { r >= top + n };
            for c in left..=right {
                if inside {
                    let ch = self.peek(cell(src, c));
                    let at = self.peek(cell(src, c) + 1);
                    self.poke(cell(r, c), ch);
                    self.poke(cell(r, c) + 1, at);
                } else {
                    self.poke(cell(r, c), b' ');
                    self.poke(cell(r, c) + 1, attr);
                }
            }
        }
    }

    /// Draw a glyph in a graphics mode with the 8x8 font.
    fn draw_glyph(&mut self, row: u32, col: u32, ch: u8, color: u8) {
        let mode = self.peek(BDA + 0x49);
        let h = 8u32;
        for y in 0..h {
            let bits = self.peek(FONT8 + ch as u32 * 8 + y);
            for x in 0..8u32 {
                let on = bits & (0x80 >> x) != 0;
                self.put_pixel(mode, col * 8 + x, row * h + y, if on { color } else { 0 });
            }
        }
    }

    fn put_pixel(&mut self, mode: u8, x: u32, y: u32, color: u8) {
        match mode {
            0x13 => {
                if x < 320 && y < 200 {
                    self.set_vram13(y * 320 + x, color);
                }
            }
            0x0d..=0x12 | 0x6a => {
                let pitch = self.vga.crtc[0x13] as u32 * 2;
                let o = (y * pitch + x / 8) as usize & 0xffff;
                let bit = 0x80u8 >> (x & 7);
                for (p, plane) in self.vga.planes.iter_mut().enumerate().take(4) {
                    let on = color & (1 << p) != 0;
                    let b = &mut plane[o];
                    if color & 0x80 != 0 {
                        if on {
                            *b ^= bit;
                        }
                    } else if on {
                        *b |= bit;
                    } else {
                        *b &= !bit;
                    }
                }
            }
            4..=6 => {
                let bpp = if mode == 6 { 1 } else { 2 };
                let w = if mode == 6 { 640 } else { 320 };
                if x >= w || y >= 200 {
                    return;
                }
                let a = 0xb8000 + (y & 1) * 0x2000 + (y >> 1) * 80 + x * bpp / 8;
                let shift = 8 - bpp - (x * bpp % 8);
                let m = (((1u32 << bpp) - 1) << shift) as u8;
                let old = self.peek(a);
                let v = ((color as u32 & ((1 << bpp) - 1)) << shift) as u8;
                let new = if color & 0x80 != 0 {
                    old ^ v
                } else {
                    (old & !m) | v
                };
                self.poke(a, new);
            }
            _ => {}
        }
    }

    fn get_pixel(&self, mode: u8, x: u32, y: u32) -> u8 {
        match mode {
            0x13 if x < 320 && y < 200 => self.vram13(y * 320 + x),
            0x0d..=0x12 | 0x6a => {
                let pitch = self.vga.crtc[0x13] as u32 * 2;
                let o = (y * pitch + x / 8) as usize & 0xffff;
                let bit = 7 - (x & 7);
                (0..4).fold(0u8, |c, p| c | ((self.vga.planes[p][o] >> bit) & 1) << p)
            }
            4..=6 if y < 200 => {
                let bpp = if mode == 6 { 1 } else { 2 };
                let a = 0xb8000 + (y & 1) * 0x2000 + (y >> 1) * 80 + x * bpp / 8;
                let shift = 8 - bpp - (x * bpp % 8);
                (self.peek(a) >> shift) & ((1 << bpp) - 1) as u8
            }
            _ => 0,
        }
    }

    fn write_char(&mut self, page: u8, row: u32, col: u32, ch: u8, attr: Option<u8>) {
        if self.text_mode() {
            let a = self.text_base(page) + (row * self.cols() + col) * 2;
            self.poke(a, ch);
            if let Some(at) = attr {
                self.poke(a + 1, at);
            }
        } else {
            self.draw_glyph(row, col, ch, attr.unwrap_or(0x0f));
        }
    }

    fn teletype(&mut self, ch: u8, page: u8, color: u8) {
        let (mut row, mut col) = self.cursor(page);
        let cols = self.cols();
        let rows = self.rows();
        match ch {
            0x07 => return,
            0x08 => col = col.saturating_sub(1),
            0x0a => row += 1,
            0x0d => col = 0,
            _ => {
                let attr = if self.text_mode() { None } else { Some(color) };
                self.write_char(page, row, col, ch, attr);
                col += 1;
                if col >= cols {
                    col = 0;
                    row += 1;
                }
            }
        }
        if row >= rows {
            if self.text_mode() {
                let at = self
                    .peek(self.text_base(page) + ((rows - 1) * cols + col.min(cols - 1)) * 2 + 1);
                self.scroll(true, 1, at, 0, 0, rows - 1, cols - 1);
            } else {
                self.scroll_graphics();
            }
            row = rows - 1;
        }
        self.set_cursor(page, row, col);
    }

    fn scroll_graphics(&mut self) {
        match self.peek(BDA + 0x49) {
            0x13 => {
                for i in 0..(320 * 192u32) {
                    let v = self.vram13(i + 320 * 8);
                    self.set_vram13(i, v);
                }
                for i in 320 * 192..64000u32 {
                    self.set_vram13(i, 0);
                }
            }
            4..=6 => {
                for bank in 0..2u32 {
                    let b = 0xb8000 + bank * 0x2000;
                    for i in 0..(80 * 96u32) {
                        let v = self.peek(b + i + 320);
                        self.poke(b + i, v);
                    }
                    for i in 80 * 96..8000u32 {
                        self.poke(b + i, 0);
                    }
                }
            }
            _ => {}
        }
    }

    fn int10<C: Regs>(&mut self, cpu: &mut C) {
        let ah = cpu.r8(4);
        let al = cpu.r8(0);
        let bh = cpu.r8(7);
        let bl = cpu.r8(3);
        match ah {
            0x00 => {
                self.set_mode(al);
                let m = al & 0x7f;
                cpu.set_r8(
                    0,
                    if m > 7 {
                        0x20
                    } else if m == 6 {
                        0x3f
                    } else {
                        0x30
                    },
                );
            }
            0x01 => {
                let cx = cpu.r16(ECX);
                self.poke16(BDA + 0x60, cx);
                self.vga.crtc[0x0a] = (cx >> 8) as u8;
                self.vga.crtc[0x0b] = cx as u8;
            }
            0x02 => {
                let dx = cpu.r16(EDX);
                self.set_cursor(bh & 7, (dx >> 8) as u32, (dx & 0xff) as u32);
            }
            0x03 => {
                let (r, c) = self.cursor(bh & 7);
                cpu.set_r16(EDX, (r << 8 | c) as u16);
                cpu.set_r16(ECX, self.peek16(BDA + 0x60));
                cpu.set_r16(EAX, 0);
            }
            0x05 => {
                let page = al & 7;
                self.poke(BDA + 0x62, page);
                let start = page as u16 * self.peek16(BDA + 0x4c);
                self.poke16(BDA + 0x4e, start);
                let cells = start / 2;
                self.vga.crtc[0x0c] = (cells >> 8) as u8;
                self.vga.crtc[0x0d] = cells as u8;
                let (r, c) = self.cursor(page);
                self.set_cursor(page, r, c);
            }
            0x06 | 0x07 => {
                let cx = cpu.r16(ECX);
                let dx = cpu.r16(EDX);
                if self.text_mode() {
                    self.scroll(
                        ah == 6,
                        al as u32,
                        bh,
                        (cx >> 8) as u32,
                        (cx & 0xff) as u32,
                        (dx >> 8) as u32,
                        (dx & 0xff) as u32,
                    );
                } else if al == 0 {
                    // Clear the whole graphics screen to the fill colour.
                    let m = self.peek(BDA + 0x49);
                    if m == 0x13 {
                        for i in 0..64000 {
                            self.set_vram13(i, bh);
                        }
                    } else if m >= 0x0d {
                        for (p, plane) in self.vga.planes.iter_mut().enumerate() {
                            plane.fill(if bh & (1 << p) != 0 { 0xff } else { 0 });
                        }
                    } else {
                        for i in 0..0x4000 {
                            self.poke(0xb8000 + i, 0);
                        }
                    }
                } else {
                    for _ in 0..al {
                        self.scroll_graphics();
                    }
                }
            }
            0x08 => {
                let (r, c) = self.cursor(bh & 7);
                if self.text_mode() {
                    let a = self.text_base(bh & 7) + (r * self.cols() + c) * 2;
                    cpu.set_r8(0, self.peek(a));
                    cpu.set_r8(4, self.peek(a + 1));
                } else {
                    cpu.set_r16(EAX, 0);
                }
            }
            0x09 | 0x0a => {
                let (r, c) = self.cursor(bh & 7);
                let n = cpu.r16(ECX) as u32;
                let cols = self.cols();
                for i in 0..n {
                    let cc = c + i;
                    if r * cols + cc >= cols * self.rows() {
                        break;
                    }
                    let attr = if ah == 9 || !self.text_mode() {
                        Some(bl)
                    } else {
                        None
                    };
                    self.write_char(bh & 7, r + cc / cols, cc % cols, al, attr);
                }
            }
            0x0b => {
                if bh == 0 {
                    self.vga.attr[0] = bl & 0x0f;
                }
            }
            0x0c => {
                let m = self.peek(BDA + 0x49);
                self.put_pixel(m, cpu.r16(ECX) as u32, cpu.r16(EDX) as u32, al);
            }
            0x0d => {
                let m = self.peek(BDA + 0x49);
                let v = self.get_pixel(m, cpu.r16(ECX) as u32, cpu.r16(EDX) as u32);
                cpu.set_r8(0, v);
            }
            0x0e => {
                let page = self.peek(BDA + 0x62);
                self.teletype(al, page, bl);
            }
            0x0f => {
                cpu.set_r8(0, self.peek(BDA + 0x49));
                cpu.set_r8(4, self.cols() as u8);
                cpu.set_r8(7, self.peek(BDA + 0x62));
            }
            0x10 => self.int10_palette(cpu),
            0x11 => {
                if al == 0x30 {
                    let (seg, off, h) = match bh {
                        0 => (cpu.seg_sel(ES), cpu.r16(cpu::EBP), self.peek(BDA + 0x85)),
                        1 => (0x0000, 0x010c, 8),
                        2 | 5 | 6 | 7 => (0xc000, (FONT16 - 0xc0000) as u16, 16),
                        3 => (0xc000, (FONT8 - 0xc0000) as u16, 8),
                        4 => (0xc000, (FONT8 - 0xc0000 + 1024) as u16, 8),
                        _ => (0xc000, (FONT16 - 0xc0000) as u16, 16),
                    };
                    cpu.set_seg_real(ES, seg);
                    cpu.set_r16(cpu::EBP, off);
                    cpu.set_r16(ECX, h as u16);
                    cpu.set_r8(2, self.rows() as u8 - 1);
                }
            }
            0x12 => match bl {
                0x10 => {
                    cpu.set_r8(7, 0);
                    cpu.set_r8(3, 3);
                    cpu.set_r16(ECX, 0x0009);
                }
                0x30..=0x36 => cpu.set_r8(0, 0x12),
                _ => {}
            },
            0x13 => {
                let page = bh & 7;
                let mut n = cpu.r16(ECX) as u32;
                let dx = cpu.r16(EDX);
                let mut src = cpu.seg_base(ES).wrapping_add(cpu.r16(cpu::EBP) as u32);
                let (save_r, save_c) = self.cursor(page);
                self.set_cursor(page, (dx >> 8) as u32, (dx & 0xff) as u32);
                let with_attr = al & 2 != 0;
                while n > 0 {
                    let ch = self.peek(src);
                    src += 1;
                    let attr = if with_attr {
                        let a = self.peek(src);
                        src += 1;
                        a
                    } else {
                        bl
                    };
                    if matches!(ch, 7 | 8 | 10 | 13) {
                        self.teletype(ch, page, attr);
                    } else {
                        let (r, c) = self.cursor(page);
                        self.write_char(page, r, c, ch, Some(attr));
                        self.teletype_advance(page);
                    }
                    n -= 1;
                }
                if al & 1 == 0 {
                    self.set_cursor(page, save_r, save_c);
                }
            }
            0x1a => {
                if al == 0 {
                    cpu.set_r8(0, 0x1a);
                    cpu.set_r16(EBX, 0x0008);
                }
            }
            0x4f => cpu.set_r16(EAX, 0x014f),
            _ => {}
        }
    }

    fn teletype_advance(&mut self, page: u8) {
        let (mut row, mut col) = self.cursor(page);
        col += 1;
        if col >= self.cols() {
            col = 0;
            row += 1;
        }
        if row >= self.rows() {
            let cols = self.cols();
            let rows = self.rows();
            if self.text_mode() {
                self.scroll(true, 1, 0x07, 0, 0, rows - 1, cols - 1);
            } else {
                self.scroll_graphics();
            }
            row = rows - 1;
        }
        self.set_cursor(page, row, col);
    }

    fn int10_palette<C: Regs>(&mut self, cpu: &mut C) {
        let al = cpu.r8(0);
        let bl = cpu.r8(3);
        let bh = cpu.r8(7);
        match al {
            0x00 => self.vga.attr[(bl & 0x1f) as usize] = bh,
            0x01 => self.vga.attr[0x11] = bh,
            0x02 => {
                let p = cpu.seg_base(ES).wrapping_add(cpu.r16(EDX) as u32);
                for i in 0..16 {
                    self.vga.attr[i] = self.peek(p + i as u32);
                }
                self.vga.attr[0x11] = self.peek(p + 16);
            }
            0x03 => {}
            0x07 => cpu.set_r8(7, self.vga.attr[(bl & 0x1f) as usize]),
            0x10 => {
                let i = cpu.r16(EBX) as usize & 0xff;
                self.vga.dac[i] = [cpu.r8(6) & 0x3f, cpu.r8(5) & 0x3f, cpu.r8(1) & 0x3f];
            }
            0x12 => {
                let start = cpu.r16(EBX) as usize;
                let n = cpu.r16(ECX) as usize;
                let p = cpu.seg_base(ES).wrapping_add(cpu.r16(EDX) as u32);
                for k in 0..n {
                    let i = (start + k) & 0xff;
                    for c in 0..3 {
                        self.vga.dac[i][c] = self.peek(p + (k * 3 + c) as u32) & 0x3f;
                    }
                }
            }
            0x15 => {
                let i = cpu.r16(EBX) as usize & 0xff;
                let [r, g, b] = self.vga.dac[i];
                cpu.set_r8(6, r);
                cpu.set_r8(5, g);
                cpu.set_r8(1, b);
            }
            0x17 => {
                let start = cpu.r16(EBX) as usize;
                let n = cpu.r16(ECX) as usize;
                let p = cpu.seg_base(ES).wrapping_add(cpu.r16(EDX) as u32);
                for k in 0..n {
                    let i = (start + k) & 0xff;
                    for c in 0..3 {
                        let v = self.vga.dac[i][c];
                        self.poke(p + (k * 3 + c) as u32, v);
                    }
                }
            }
            0x1a => {
                cpu.set_r8(3, 0);
                cpu.set_r8(7, 0);
            }
            _ => {}
        }
    }
}

use super::cpu;

/// Translate a set-1 make code to the BIOS keyboard word (scan << 8 | ASCII).
fn translate(code: u8, shift: bool, caps: bool, ctrl: bool, alt: bool, e0: bool) -> Option<u16> {
    const LOWER: &[u8; 0x3a] =
        b"\0\x1b1234567890-=\x08\tqwertyuiop[]\r\0asdfghjkl;'`\0\\zxcvbnm,./\0*\0 ";
    const UPPER: &[u8; 0x3a] =
        b"\0\x1b!@#$%^&*()_+\x08\0QWERTYUIOP{}\r\0ASDFGHJKL:\"~\0|ZXCVBNM<>?\0*\0 ";
    let sc = code as u16;
    if e0 {
        // Grey keys: arrows, Home/End/PgUp/PgDn, Insert/Delete, keypad Enter and /.
        return match code {
            0x1c => Some(0xe00d),
            0x35 => Some(0xe02f),
            0x47..=0x53 => Some(sc << 8 | 0xe0),
            _ => None,
        };
    }
    if (0x3b..=0x44).contains(&code) {
        // F1-F10.
        let s = if alt {
            sc + 0x2d
        } else if ctrl {
            sc + 0x23
        } else if shift {
            sc + 0x19
        } else {
            sc
        };
        return Some(s << 8);
    }
    if code == 0x57 || code == 0x58 {
        return Some((code as u16 + 0x2e) << 8);
    }
    if (0x47..=0x53).contains(&code) {
        const PAD: &[u8; 13] = b"789-456+1230.";
        let c = PAD[(code - 0x47) as usize];
        if shift || c == b'-' || c == b'+' {
            return Some(sc << 8 | c as u16);
        }
        return Some(sc << 8);
    }
    if code as usize >= LOWER.len() {
        return None;
    }
    let lo = LOWER[code as usize];
    if lo == 0 {
        if code == 0x0f && shift {
            return Some(0x0f00);
        }
        return None;
    }
    let letter = lo.is_ascii_lowercase();
    if alt {
        return Some(sc << 8);
    }
    if ctrl {
        if letter {
            return Some(sc << 8 | (lo - b'a' + 1) as u16);
        }
        return match lo {
            b'[' => Some(sc << 8 | 0x1b),
            b'\\' => Some(sc << 8 | 0x1c),
            b']' => Some(sc << 8 | 0x1d),
            b'\r' => Some(sc << 8 | 0x0a),
            b'\x08' => Some(sc << 8 | 0x7f),
            _ => Some(sc << 8),
        };
    }
    let up = if letter { shift ^ caps } else { shift };
    let c = if up { UPPER[code as usize] } else { lo };
    Some(sc << 8 | c as u16)
}

/// The set-1 scan code of an ASCII character, and whether it needs Shift.
pub fn scancode_of(c: char) -> Option<(u8, bool)> {
    const LOWER: &[u8; 0x3a] =
        b"\0\x1b1234567890-=\x08\tqwertyuiop[]\r\0asdfghjkl;'`\0\\zxcvbnm,./\0*\0 ";
    const UPPER: &[u8; 0x3a] =
        b"\0\x1b!@#$%^&*()_+\x08\0QWERTYUIOP{}\r\0ASDFGHJKL:\"~\0|ZXCVBNM<>?\0*\0 ";
    let c = if c == '\n' { '\r' } else { c };
    if !c.is_ascii() || c == '\0' {
        return None;
    }
    let b = c as u8;
    if let Some(i) = LOWER.iter().position(|&x| x == b) {
        return Some((i as u8, false));
    }
    UPPER.iter().position(|&x| x == b).map(|i| (i as u8, true))
}
