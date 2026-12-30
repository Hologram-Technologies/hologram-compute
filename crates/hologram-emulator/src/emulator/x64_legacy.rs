//! **The legacy modes of the canonical x86-64 core**: real mode, 16- and 32-bit
//! protected mode with segmentation, and 32-bit (and PAE) paging, the modes an
//! x86-64 processor starts in before long mode. They run the DOS, Windows and
//! hobby-OS images of the Hologram app shelf on the one engine.
//!
//! The legacy decoder is its own code path: [`Cpu::step_fast`] takes it only on a
//! machine booted as a PC ([`Cpu::from_pc`]) and only while `EFER.LMA` is clear.
//! It works on the canonical state: the same registers, flags, control
//! registers, RAM, MMU and TLB (the 32-bit walk is [`Cpu::walk_legacy`]), the
//! same timer and interrupt controllers, so the same machine can be suspended,
//! named and resumed. What only legacy modes have lives beside that state: each
//! segment's limit and default size (`lseg`), and the PC board (VGA, the 8042
//! keyboard controller, CMOS, the disks and the host-answered BIOS) in
//! [`Sys::pc`]. The long-mode decoder, fast path and compiled tier are untouched.
//!
//! Instruction semantics follow the *Intel® 64 and IA-32 Architectures Software
//! Developer's Manual*, Vol 2 and Vol 3A, as the long-mode core does. The oracle
//! these paths are checked against is [`crate::emulator::pc::cpu`].

use super::*;
use crate::emulator::pc::cpu::Bus;
use crate::emulator::pc::{self, Board, BootDrive, Regs};

/// A legacy PC's framebuffer: always the default size, which its VBE BIOS
/// and memory map are built around.
const FB_SIZE: u64 = FB_DEFAULT as u64;

/// A segment's legacy attributes: what long mode ignores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LSeg {
    pub(super) limit: u32,
    /// `D/B`: 32-bit default operand and address size (code), `ESP` (stack).
    pub(super) big: bool,
}

impl Default for LSeg {
    fn default() -> Self {
        LSeg {
            limit: 0xffff,
            big: false,
        }
    }
}

/// A fault raised by a legacy instruction, delivered through the IVT or IDT.
#[derive(Clone, Copy, Debug)]
struct LFault {
    vector: u8,
    code: Option<u16>,
}

type R<T> = Result<T, LFault>;

const fn lf(vector: u8) -> LFault {
    LFault { vector, code: None }
}
const UD: LFault = lf(6);
const DE: LFault = lf(0);
const fn gp(code: u16) -> LFault {
    LFault {
        vector: 13,
        code: Some(code),
    }
}

/// The decode state of one legacy instruction.
#[derive(Clone, Copy)]
struct Dec {
    os32: bool,
    as32: bool,
    seg: Option<usize>,
    rep: u8,
    start: u64,
}

#[derive(Clone, Copy)]
enum Lrm {
    Reg(usize),
    Mem(usize, u32),
}

const ES: usize = 0;
const CS: usize = 1;
const SS: usize = 2;
const DS: usize = 3;
const FS: usize = 4;
const GS: usize = 5;

const CR0_PE: u64 = 1;
const CR0_PG: u64 = 1 << 31;
const EFER_LMA: u64 = 1 << 10;

mod lfl {
    pub const CF: u32 = 1;
    pub const PF: u32 = 1 << 2;
    pub const AF: u32 = 1 << 4;
    pub const ZF: u32 = 1 << 6;
    pub const SF: u32 = 1 << 7;
    pub const TF: u32 = 1 << 8;
    pub const IF: u32 = 1 << 9;
    pub const DF: u32 = 1 << 10;
    pub const OF: u32 = 1 << 11;
    pub const IOPL: u32 = 3 << 12;
    pub const NT: u32 = 1 << 14;
    pub const RF: u32 = 1 << 16;
    pub const VM: u32 = 1 << 17;
    pub const AC: u32 = 1 << 18;
}

#[inline]
fn mask(v: u32, sz: u8) -> u32 {
    match sz {
        1 => v & 0xff,
        2 => v & 0xffff,
        _ => v,
    }
}
#[inline]
fn sign(sz: u8) -> u32 {
    match sz {
        1 => 0x80,
        2 => 0x8000,
        _ => 0x8000_0000,
    }
}
#[inline]
fn sext(v: u32, sz: u8) -> u32 {
    match sz {
        1 => v as u8 as i8 as i32 as u32,
        2 => v as u16 as i16 as i32 as u32,
        _ => v,
    }
}

fn desc_parts(d: u64) -> (u32, u32, bool) {
    let base = ((d >> 16) & 0xff_ffff) as u32 | (((d >> 56) & 0xff) as u32) << 24;
    let mut limit = (d & 0xffff) as u32 | (((d >> 48) & 0xf) as u32) << 16;
    if d & (1 << 55) != 0 {
        limit = (limit << 12) | 0xfff;
    }
    (base, limit, d & (1 << 54) != 0)
}

impl Regs for Cpu {
    fn reg32(&self, i: usize) -> u32 {
        self.r[i] as u32
    }
    fn set_reg32(&mut self, i: usize, v: u32) {
        self.r[i] = u64::from(v);
    }
    fn seg_base(&self, s: usize) -> u32 {
        self.seg[s].base as u32
    }
    fn seg_sel(&self, s: usize) -> u16 {
        self.seg[s].selector
    }
    fn set_seg_real(&mut self, s: usize, sel: u16) {
        self.seg[s].selector = sel;
        self.seg[s].base = u64::from(sel) << 4;
        if s == CS {
            self.lseg[s] = LSeg::default();
        }
    }
    fn flags(&self) -> u32 {
        self.rflags as u32
    }
    fn set_flags(&mut self, v: u32) {
        self.rflags = u64::from(v);
    }
    fn ip(&self) -> u32 {
        self.rip as u32
    }
    fn set_ip(&mut self, v: u32) {
        self.rip = u64::from(v);
    }
    fn clear_regs(&mut self) {
        self.r = [0; 16];
    }
}

impl Cpu {
    // ---- the machine -----------------------------------------------------------

    /// Take over a legacy PC built by [`pc::Machine`]: its RAM (BIOS, fonts and
    /// all), its disks and devices. The machine is then powered on from `drive`
    /// on this core, the canonical engine.
    #[must_use]
    pub fn from_pc(mut m: pc::Machine, drive: BootDrive) -> Self {
        let ram = core::mem::take(&mut m.board.ram);
        let mut cpu = Cpu::new(0);
        cpu.ram = ram;
        cpu.legacy = true;
        cpu.efer = 0;
        cpu.cr0 = 0x10;
        cpu.cpl = 0;
        cpu.lseg = [LSeg::default(); 6];
        {
            let sys = cpu.sys_mut();
            sys.idtr = (0, 0x3ff);
            sys.gdtr = (0, 0xffff);
            // The AT's interrupt controllers and timer as its BIOS leaves them.
            sys.pic.base_master = 0x08;
            sys.pic.base_slave = 0x70;
            sys.pic.mask = 0;
            sys.pit.enabled = true;
            sys.pit.reload = 0x10000;
            sys.pit.counter = 0x10000;
            sys.pit.ch0_periodic = true;
        }
        cpu.sys_mut().pc = Some(Box::new(m.board));
        cpu.pc_boot = drive;
        // The machine's display is the canonical bochs-display, its frame the
        // top 8 MiB of RAM, which the BIOS then leaves out of the memory map.
        let fb_base = (cpu.ram.len() as u64).saturating_sub(FB_SIZE);
        let with_display = fb_base >= 8 << 20;
        if with_display {
            cpu.sys_mut().display = Some(Display::new(fb_base, FB_SIZE));
            cpu.write_vbe_rom();
        }
        // This core has the x87 unit; the BIOS reports it.
        cpu.with_board(|b, _| {
            b.fpu = true;
            if with_display {
                b.mem_limit = Some(fb_base as usize);
            }
            b.update_equipment();
        });
        cpu.pc_power_on();
        cpu
    }

    /// Whether this core runs a legacy PC and is outside long mode now.
    #[inline]
    pub(super) fn in_legacy(&self) -> bool {
        self.legacy && self.efer & EFER_LMA == 0
    }

    /// Run `f` with the PC board, the canonical RAM lent to it for the call.
    fn with_board<T>(&mut self, f: impl FnOnce(&mut Board, &mut Cpu) -> T) -> T {
        let mut board = self.sys_mut().pc.take().expect("a PC board");
        // The board reads RAM itself, past the pager: on a machine resumed by
        // name, what it reads is fetched first, once.
        if !board.paged_in {
            let fb = self.sys().display.as_ref().map(|d| d.fb_base);
            if let Some(pager) = self.pager.as_mut() {
                pager.ensure_range(&mut self.ram, 0, 0x11_0000);
                if let Some(fb) = fb {
                    pager.ensure_range(&mut self.ram, fb, FB_SIZE);
                }
            }
            board.paged_in = true;
        }
        core::mem::swap(&mut board.ram, &mut self.ram);
        board.clock_ns = self.guest_nanos();
        let out = f(&mut board, self);
        core::mem::swap(&mut board.ram, &mut self.ram);
        self.a20 = board.kbc.a20 || board.port92 & 2 != 0;
        let reset = core::mem::take(&mut board.reset);
        self.sys_mut().pc = Some(board);
        self.note_ram_changed();
        if reset {
            self.pc_reset();
        }
        out
    }

    fn board(&self) -> &Board {
        self.sys().pc.as_deref().expect("a PC board")
    }
    fn board_mut(&mut self) -> &mut Board {
        self.sys_mut().pc.as_deref_mut().expect("a PC board")
    }

    /// The BIOS loads the boot sector of the machine's boot drive and jumps to it.
    fn pc_power_on(&mut self) {
        let drive = self.pc_boot;
        for s in 0..6 {
            self.seg[s] = Seg::default();
            self.lseg[s] = LSeg::default();
        }
        self.cr0 = 0x10;
        self.cpl = 0;
        self.a20 = false;
        self.with_board(|b, cpu| b.boot(cpu, drive));
    }

    /// The processor was reset. CMOS shutdown codes 5 and 0Ah resume real mode
    /// at the far pointer in `0040:0067`, memory kept, as the AT BIOS does; any
    /// other code reboots with the BIOS and devices as at power-on.
    fn pc_reset(&mut self) {
        let code = self.board().cmos.ram[0x0f];
        self.board_mut().cmos.ram[0x0f] = 0;
        self.board_mut().kbc.a20 = false;
        self.board_mut().port92 = 0;
        self.a20 = false;
        self.cr0 = 0x10;
        self.cr3 = 0;
        self.cr4 = 0;
        self.cpl = 0;
        self.flush_tlb();
        for s in 0..6 {
            self.set_seg_real(s, 0);
            self.lseg[s] = LSeg::default();
        }
        self.rflags = 2;
        if code == 0x05 || code == 0x0a {
            let off = self.rd_phys(0x467, 2);
            let seg = self.rd_phys(0x469, 2) as u16;
            self.set_seg_real(CS, seg);
            self.rip = off;
            if code == 0x05 {
                self.pic_eoi(false, None);
            }
            return;
        }
        self.with_board(|b, cpu| {
            b.reset_platform();
            let _ = cpu;
        });
        let sys = self.sys_mut();
        sys.pic.mask = 0;
        sys.pic.request = 0;
        sys.pic.in_service = 0;
        sys.pic.base_master = 0x08;
        sys.pic.base_slave = 0x70;
        self.pc_power_on();
    }

    /// Queue a key for the PC's keyboard: `scancode` in set 1.
    pub fn pc_key(&mut self, scancode: u8, down: bool) {
        let code = if down { scancode } else { scancode | 0x80 };
        self.board_mut().kbc.queue.push_back(code);
    }

    /// Type text as key presses and releases (US layout).
    pub fn pc_type_text(&mut self, s: &str) {
        for c in s.chars() {
            if let Some((sc, shift)) = pc::bios::scancode_of(c) {
                if shift {
                    self.pc_key(0x2a, true);
                }
                self.pc_key(sc, true);
                self.pc_key(sc, false);
                if shift {
                    self.pc_key(0x2a, false);
                }
            }
        }
    }

    /// The PC's text screen as lines; empty in graphics modes.
    pub fn pc_screen_text(&mut self) -> alloc::string::String {
        self.with_board(|b, _| b.screen_text())
    }

    /// The PC's screen as RGB pixels and its size.
    pub fn pc_framebuffer(&mut self) -> (u32, u32, Vec<u8>) {
        self.with_board(|b, _| b.framebuffer())
    }

    // ---- interrupts ------------------------------------------------------------

    /// An 8259 end of interrupt: non-specific, or for `level`.
    fn pic_eoi(&mut self, slave: bool, level: Option<u8>) {
        let pic = &mut self.sys_mut().pic;
        let (lo, hi) = if slave { (8, 16) } else { (0, 8) };
        let bit = match level {
            Some(l) => Some(lo + l as u32),
            None => (lo..hi).find(|b| pic.in_service & (1 << b) != 0),
        };
        if let Some(b) = bit {
            pic.in_service &= !(1 << b);
        }
    }

    /// The interrupt the 8259 pair would raise now, honouring the in-service
    /// priorities and the cascade on IRQ 2.
    fn pic_pending_legacy(&self) -> Option<(u8, u8)> {
        let pic = &self.sys().pic;
        let active = pic.request & !pic.mask;
        if active == 0 {
            return None;
        }
        let m_isr = pic.in_service & 0xff;
        let blocked = |p: u32| m_isr & ((2u16 << p) - 1) != 0;
        for p in 0..8u32 {
            if blocked(p) {
                return None;
            }
            if p == 2 {
                if pic.mask & 4 != 0 {
                    continue;
                }
                let s_isr = pic.in_service >> 8;
                for s in 0..8u32 {
                    if s_isr & ((2u16 << s) - 1) != 0 {
                        break;
                    }
                    if active & (1 << (8 + s)) != 0 {
                        return Some(((8 + s) as u8, pic.base_slave.wrapping_add(s as u8)));
                    }
                }
                continue;
            }
            if active & (1 << p) != 0 {
                return Some((p as u8, pic.base_master.wrapping_add(p as u8)));
            }
        }
        None
    }

    /// [`Cpu::take_pending_interrupt`] for a legacy PC.
    pub(super) fn take_pending_legacy(&mut self) -> bool {
        // The keyboard controller hands the next byte over when its buffer is empty.
        if let Some(irq) = self.board_mut().kbc.pump() {
            self.sys_mut().pic.raise(irq);
        }
        if self.rflags & RFLAGS_IF == 0 {
            return false;
        }
        let Some((irq, vector)) = self.pic_pending_legacy() else {
            return false;
        };
        {
            let pic = &mut self.sys_mut().pic;
            pic.request &= !(1 << irq);
            pic.in_service |= 1 << irq;
            if irq >= 8 {
                pic.in_service |= 1 << 2;
            }
        }
        self.halted_legacy = false;
        let start = self.rip;
        if let Err(f) = self.l_interrupt(vector, None, false) {
            self.rip = start;
            self.l_deliver_fault(f);
        }
        true
    }

    /// Deliver interrupt `vector`: through the IVT in real mode, through an
    /// interrupt or trap gate of the IDT in protected mode, switching to the
    /// TSS's ring-0 stack when the gate leads inward.
    fn l_interrupt(&mut self, vector: u8, code: Option<u16>, soft: bool) -> R<()> {
        self.int_counts[vector as usize] = self.int_counts[vector as usize].wrapping_add(1);
        if self.cr0 & CR0_PE == 0 {
            let a = u32::from(vector) * 4;
            let off = self.l_rd(a, 2)? as u16;
            let sel = self.l_rd(a + 2, 2)? as u16;
            let fl = self.rflags as u32 & 0xffff;
            let cs = u32::from(self.seg[CS].selector);
            let ip = self.rip as u32 & 0xffff;
            self.l_push(2, fl)?;
            self.l_push(2, cs)?;
            self.l_push(2, ip)?;
            self.rflags &= !u64::from(lfl::IF | lfl::TF | lfl::AC);
            self.set_seg_real(CS, sel);
            self.rip = u64::from(off);
            return Ok(());
        }
        let (idt_base, idt_lim) = self.sys().idtr;
        let idx = u32::from(vector) * 8;
        if idx + 7 > u32::from(idt_lim) {
            return Err(gp(idx as u16 + 2));
        }
        let a = (idt_base as u32).wrapping_add(idx);
        let lo = self.sys_rd(a, 4)?;
        let hi = self.sys_rd(a.wrapping_add(4), 4)?;
        let kind = (hi >> 8) & 0x1f;
        if hi & 0x8000 == 0 {
            return Err(LFault {
                vector: 11,
                code: Some(idx as u16 + 2),
            });
        }
        let gate_dpl = ((hi >> 13) & 3) as u8;
        if soft && gate_dpl < self.cpl {
            return Err(gp(idx as u16 + 2));
        }
        let sel = (lo >> 16) as u16;
        let off = (hi & 0xffff_0000) | (lo & 0xffff);
        let gate32 = kind & 8 != 0;
        let sz = if gate32 { 4 } else { 2 };
        let d = self.l_descriptor(sel)?;
        let (base, limit, big) = desc_parts(d);
        let dpl = ((d >> 45) & 3) as u8;
        let old_cpl = self.cpl;
        let fl = self.rflags as u32;
        let old_cs = u32::from(self.seg[CS].selector);
        let old_ip = self.rip as u32;
        if dpl < old_cpl {
            // Inward: the stack from the TSS for the new privilege level.
            let tss = self.sys().tr_base as u32;
            let esp = self.sys_rd(tss + 4 + 8 * u32::from(dpl), 4)?;
            let ss = self.sys_rd(tss + 8 + 8 * u32::from(dpl), 2)? as u16;
            let old_ss = u32::from(self.seg[SS].selector);
            let old_esp = self.r[RSP] as u32;
            self.cpl = dpl;
            self.l_load_seg(SS, ss)?;
            self.r[RSP] = u64::from(esp);
            self.l_push(sz, old_ss)?;
            self.l_push(sz, old_esp)?;
        }
        self.l_push(sz, fl)?;
        self.l_push(sz, old_cs)?;
        self.l_push(sz, old_ip)?;
        if let Some(c) = code {
            self.l_push(sz, u32::from(c))?;
        }
        if kind & 1 == 0 {
            self.rflags &= !u64::from(lfl::IF);
        }
        self.rflags &= !u64::from(lfl::TF | lfl::NT | lfl::RF | lfl::VM);
        self.cpl = dpl.min(old_cpl);
        self.seg[CS] = Seg {
            selector: (sel & !3) | u16::from(self.cpl),
            base: u64::from(base),
            long: false,
        };
        self.lseg[CS] = LSeg { limit, big };
        self.rip = u64::from(if gate32 { off } else { off & 0xffff });
        Ok(())
    }

    fn l_deliver_fault(&mut self, f: LFault) {
        self.l_last_fault = Some((f.vector, self.seg[CS].selector, self.rip as u32));
        if self.l_interrupt(f.vector, f.code, false).is_err()
            && self.l_interrupt(8, Some(0), false).is_err()
        {
            // Triple fault: the processor resets.
            self.pc_reset();
        }
    }

    // ---- memory ----------------------------------------------------------------

    #[inline]
    fn a20_phys(&self, pa: u64) -> u64 {
        if self.a20 {
            pa
        } else {
            pa & !(1 << 20)
        }
    }

    /// Linear to physical through the canonical MMU; a page fault becomes `#PF`.
    #[inline]
    fn l_phys(&mut self, lin: u32, write: bool, fetch: bool) -> R<u64> {
        if self.cr0 & CR0_PG == 0 {
            let pa = self.a20_phys(u64::from(lin));
            self.ensure_page(pa);
            return Ok(pa);
        }
        let pa = self.translate_kind(u64::from(lin), write, self.cpl == 3, fetch);
        if let Some(pf) = self.fault.take() {
            self.cr2 = pf.addr;
            return Err(LFault {
                vector: 14,
                code: Some(pf.error as u16),
            });
        }
        Ok(self.a20_phys(pa))
    }

    fn rd8_phys(&mut self, pa: u64) -> u8 {
        if (0xa0000..0xb0000).contains(&pa) {
            if let Some(a) = self.vbe_window(pa) {
                return *self.ram.get(a).unwrap_or(&0);
            }
            if let Some(b) = self.sys_mut().pc.as_deref_mut() {
                if b.vga.planar_window() {
                    return b.vga.mem_read((pa - 0xa0000) as u32);
                }
            }
        }
        if pa >= 0xffff_0000 {
            return *self
                .ram
                .get(0xf0000 + (pa & 0xffff) as usize)
                .unwrap_or(&0xff);
        }
        *self.ram.get(pa as usize).unwrap_or(&0xff)
    }

    fn wr8_phys(&mut self, pa: u64, v: u8) {
        if (0xa0000..0x100000).contains(&pa) {
            if let Some(a) = self.vbe_window(pa) {
                if a < self.ram.len() {
                    self.ram[a] = v;
                }
                return;
            }
            if pa < 0xb0000 {
                if let Some(b) = self.sys_mut().pc.as_deref_mut() {
                    if b.vga.planar_window() {
                        b.vga.mem_write((pa - 0xa0000) as u32, v);
                        return;
                    }
                }
            }
            if pa >= 0xc0000 {
                return; // ROM
            }
        }
        let a = pa as usize;
        if a < self.ram.len() {
            self.note_write(a);
            self.ram[a] = v;
        }
    }

    fn l_rd(&mut self, lin: u32, sz: u8) -> R<u32> {
        let n = u32::from(sz);
        // Plain RAM below the video window, paging off: one load (A20 does not
        // reach below 1 MiB).
        let a = lin as usize;
        if self.cr0 & CR0_PG == 0 && a + (n as usize) <= 0xa0000 && self.pager.is_none() {
            let s = &self.ram[a..a + n as usize];
            return Ok(match sz {
                1 => u32::from(s[0]),
                2 => u32::from(u16::from_le_bytes([s[0], s[1]])),
                _ => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            });
        }
        if (lin & 0xfff) + n > 0x1000 {
            let mut v = 0u32;
            for i in 0..n {
                let pa = self.l_phys(lin.wrapping_add(i), false, false)?;
                v |= u32::from(self.rd8_phys(pa)) << (8 * i);
            }
            return Ok(v);
        }
        let pa = self.l_phys(lin, false, false)?;
        if (VIRTIO_BLK_BASE..DEVICES_END).contains(&pa) {
            // A device's registers: one access of the width asked.
            return Ok(self.mmio_read(pa, n as usize) as u32);
        }
        let mut v = 0u32;
        for i in 0..n {
            v |= u32::from(self.rd8_phys(pa + u64::from(i))) << (8 * i);
        }
        Ok(v)
    }

    fn l_wr(&mut self, lin: u32, sz: u8, v: u32) -> R<()> {
        let n = u32::from(sz);
        if self.cr0 & CR0_PG == 0 && self.pager.is_none() {
            let a = lin as usize;
            if a + (n as usize) <= 0xa0000 {
                self.note_write(a);
                self.ram[a..a + n as usize].copy_from_slice(&v.to_le_bytes()[..n as usize]);
                return Ok(());
            }
        }
        if (lin & 0xfff) + n > 0x1000 {
            let mut ps = [0u64; 4];
            for (i, p) in ps.iter_mut().enumerate().take(n as usize) {
                *p = self.l_phys(lin.wrapping_add(i as u32), true, false)?;
            }
            for (i, &p) in ps.iter().enumerate().take(n as usize) {
                self.wr8_phys(p, (v >> (8 * i)) as u8);
            }
            return Ok(());
        }
        let pa = self.l_phys(lin, true, false)?;
        if (VIRTIO_BLK_BASE..DEVICES_END).contains(&pa) {
            self.mmio_write(pa, n as usize, u64::from(v));
            return Ok(());
        }
        for i in 0..n {
            self.wr8_phys(pa + u64::from(i), (v >> (8 * i)) as u8);
        }
        Ok(())
    }

    /// While a VBE mode is on, `A0000h`-`AFFFFh` is a 64 KiB window onto the
    /// frame buffer, at the bank the guest chose: the RAM offset it reaches.
    fn vbe_window(&self, pa: u64) -> Option<usize> {
        if pa >= 0xb0000 {
            return None;
        }
        let d = self.sys.as_ref()?.display.as_ref()?;
        if d.regs[4] & 1 == 0 {
            return None;
        }
        Some((d.fb_base + (u64::from(d.regs[5]) << 16) + (pa - 0xa0000)) as usize)
    }

    /// A read the processor itself makes of a system table (GDT, IDT, TSS):
    /// always a supervisor access, whatever the current privilege level.
    fn sys_rd(&mut self, lin: u32, sz: u8) -> R<u32> {
        let cpl = self.cpl;
        self.cpl = 0;
        let r = self.l_rd(lin, sz);
        self.cpl = cpl;
        r
    }

    #[inline]
    fn sbase(&self, s: usize) -> u32 {
        self.seg[s].base as u32
    }
    #[inline]
    fn srd(&mut self, s: usize, off: u32, sz: u8) -> R<u32> {
        let l = self.sbase(s).wrapping_add(off);
        self.l_rd(l, sz)
    }
    #[inline]
    fn swr(&mut self, s: usize, off: u32, sz: u8, v: u32) -> R<()> {
        let l = self.sbase(s).wrapping_add(off);
        self.l_wr(l, sz, v)
    }

    // ---- fetch -----------------------------------------------------------------

    #[inline]
    fn l_fetch8(&mut self) -> R<u8> {
        let lin = self.sbase(CS).wrapping_add(self.rip as u32);
        let v = if self.cr0 & CR0_PG == 0 && (lin as usize) < 0xa0000 && self.pager.is_none() {
            self.ram[lin as usize]
        } else {
            let pa = self.l_phys(lin, false, true)?;
            self.rd8_phys(pa)
        };
        let ip = (self.rip as u32).wrapping_add(1);
        self.rip = u64::from(if self.lseg[CS].big { ip } else { ip & 0xffff });
        Ok(v)
    }
    fn l_fetch16(&mut self) -> R<u16> {
        let lo = u16::from(self.l_fetch8()?);
        Ok(lo | u16::from(self.l_fetch8()?) << 8)
    }
    fn l_fetch32(&mut self) -> R<u32> {
        let lo = u32::from(self.l_fetch16()?);
        Ok(lo | u32::from(self.l_fetch16()?) << 16)
    }
    fn l_imm(&mut self, sz: u8) -> R<u32> {
        match sz {
            1 => Ok(u32::from(self.l_fetch8()?)),
            2 => Ok(u32::from(self.l_fetch16()?)),
            _ => self.l_fetch32(),
        }
    }

    // ---- registers and stack ---------------------------------------------------

    #[inline]
    fn get8(&self, i: usize) -> u8 {
        if i < 4 {
            self.r[i] as u8
        } else {
            (self.r[i - 4] >> 8) as u8
        }
    }
    #[inline]
    fn set8(&mut self, i: usize, v: u8) {
        if i < 4 {
            self.r[i] = (self.r[i] & !0xff) | u64::from(v);
        } else {
            self.r[i - 4] = (self.r[i - 4] & !0xff00) | u64::from(v) << 8;
        }
    }
    #[inline]
    fn getr(&self, i: usize, sz: u8) -> u32 {
        match sz {
            1 => u32::from(self.get8(i)),
            2 => self.r[i] as u32 & 0xffff,
            _ => self.r[i] as u32,
        }
    }
    #[inline]
    fn setr(&mut self, i: usize, sz: u8, v: u32) {
        match sz {
            1 => self.set8(i, v as u8),
            2 => self.r[i] = (self.r[i] & !0xffff) | u64::from(v & 0xffff),
            _ => self.r[i] = u64::from(v),
        }
    }
    #[inline]
    fn fl(&self) -> u32 {
        self.rflags as u32
    }
    #[inline]
    fn setf(&mut self, f: u32, on: bool) {
        if on {
            self.rflags |= u64::from(f);
        } else {
            self.rflags &= !u64::from(f);
        }
    }
    fn sp_mask(&self) -> u32 {
        if self.lseg[SS].big {
            0xffff_ffff
        } else {
            0xffff
        }
    }
    fn l_push(&mut self, sz: u8, v: u32) -> R<()> {
        let m = self.sp_mask();
        let sp = (self.r[RSP] as u32).wrapping_sub(u32::from(sz)) & m;
        self.swr(SS, sp, sz, v)?;
        self.r[RSP] = u64::from((self.r[RSP] as u32 & !m) | sp);
        Ok(())
    }
    fn l_pop(&mut self, sz: u8) -> R<u32> {
        let m = self.sp_mask();
        let sp = self.r[RSP] as u32 & m;
        let v = self.srd(SS, sp, sz)?;
        self.r[RSP] = u64::from((self.r[RSP] as u32 & !m) | (sp.wrapping_add(u32::from(sz)) & m));
        Ok(v)
    }
    fn adjust_sp(&mut self, n: u32) {
        let m = self.sp_mask();
        let sp = self.r[RSP] as u32;
        self.r[RSP] = u64::from((sp & !m) | (sp.wrapping_add(n) & m));
    }

    // ---- ModRM -------------------------------------------------------------------

    fn l_modrm(&mut self, d: &Dec) -> R<(usize, Lrm)> {
        let m = self.l_fetch8()?;
        let md = m >> 6;
        let reg = ((m >> 3) & 7) as usize;
        let rm = (m & 7) as usize;
        if md == 3 {
            return Ok((reg, Lrm::Reg(rm)));
        }
        let (seg, off) = if d.as32 {
            self.ea32(md, rm)?
        } else {
            self.ea16(md, rm)?
        };
        Ok((reg, Lrm::Mem(d.seg.unwrap_or(seg), off)))
    }

    fn ea16(&mut self, md: u8, rm: usize) -> R<(usize, u32)> {
        let r = |c: &Cpu, i: usize| c.r[i] as u32 & 0xffff;
        let (mut off, seg) = match rm {
            0 => (r(self, RBX) + r(self, RSI), DS),
            1 => (r(self, RBX) + r(self, RDI), DS),
            2 => (r(self, RBP) + r(self, RSI), SS),
            3 => (r(self, RBP) + r(self, RDI), SS),
            4 => (r(self, RSI), DS),
            5 => (r(self, RDI), DS),
            6 => {
                if md == 0 {
                    (u32::from(self.l_fetch16()?), DS)
                } else {
                    (r(self, RBP), SS)
                }
            }
            _ => (r(self, RBX), DS),
        };
        match md {
            1 => off = off.wrapping_add(self.l_fetch8()? as i8 as u32),
            2 => off = off.wrapping_add(u32::from(self.l_fetch16()?)),
            _ => {}
        }
        Ok((seg, off & 0xffff))
    }

    fn ea32(&mut self, md: u8, rm: usize) -> R<(usize, u32)> {
        let (mut off, seg);
        if rm == 4 {
            let sib = self.l_fetch8()?;
            let scale = sib >> 6;
            let idx = ((sib >> 3) & 7) as usize;
            let base = (sib & 7) as usize;
            if base == 5 && md == 0 {
                off = self.l_fetch32()?;
                seg = DS;
            } else {
                off = self.r[base] as u32;
                seg = if base == RSP || base == RBP { SS } else { DS };
            }
            if idx != 4 {
                off = off.wrapping_add((self.r[idx] as u32) << scale);
            }
        } else if rm == 5 && md == 0 {
            off = self.l_fetch32()?;
            seg = DS;
        } else {
            off = self.r[rm] as u32;
            seg = if rm == RBP { SS } else { DS };
        }
        match md {
            1 => off = off.wrapping_add(self.l_fetch8()? as i8 as u32),
            2 => off = off.wrapping_add(self.l_fetch32()?),
            _ => {}
        }
        Ok((seg, off))
    }

    fn rd_rm(&mut self, rm: Lrm, sz: u8) -> R<u32> {
        match rm {
            Lrm::Reg(i) => Ok(self.getr(i, sz)),
            Lrm::Mem(s, o) => self.srd(s, o, sz),
        }
    }
    fn wr_rm(&mut self, rm: Lrm, sz: u8, v: u32) -> R<()> {
        match rm {
            Lrm::Reg(i) => {
                self.setr(i, sz, v);
                Ok(())
            }
            Lrm::Mem(s, o) => self.swr(s, o, sz, v),
        }
    }

    // ---- flags and ALU -------------------------------------------------------------

    fn szp(&mut self, v: u32, sz: u8) {
        let v = mask(v, sz);
        self.setf(lfl::ZF, v == 0);
        self.setf(lfl::SF, v & sign(sz) != 0);
        self.setf(lfl::PF, (v as u8).count_ones().is_multiple_of(2));
    }

    fn l_alu(&mut self, op: usize, a: u32, b: u32, sz: u8) -> u32 {
        let m = mask(0xffff_ffff, sz);
        let s = sign(sz);
        let (a, b) = (a & m, b & m);
        let cf = self.fl() & lfl::CF != 0;
        let r;
        match op {
            0 | 2 => {
                let c = u64::from(op == 2 && cf);
                let full = u64::from(a) + u64::from(b) + c;
                r = (full as u32) & m;
                self.setf(lfl::CF, full > u64::from(m));
                self.setf(lfl::OF, (a ^ r) & (b ^ r) & s != 0);
                self.setf(lfl::AF, (a ^ b ^ r) & 0x10 != 0);
            }
            3 | 5 | 7 => {
                let c = u64::from(op == 3 && cf);
                r = a.wrapping_sub(b).wrapping_sub(c as u32) & m;
                self.setf(lfl::CF, u64::from(a) < u64::from(b) + c);
                self.setf(lfl::OF, (a ^ b) & (a ^ r) & s != 0);
                self.setf(lfl::AF, (a ^ b ^ r) & 0x10 != 0);
            }
            _ => {
                r = match op {
                    1 => a | b,
                    4 => a & b,
                    _ => a ^ b,
                };
                self.rflags &= !u64::from(lfl::CF | lfl::OF | lfl::AF);
            }
        }
        self.szp(r, sz);
        r
    }

    fn incdec(&mut self, v: u32, sz: u8, dec: bool) -> u32 {
        let cf = self.fl() & lfl::CF;
        let r = self.l_alu(if dec { 5 } else { 0 }, v, 1, sz);
        self.setf(lfl::CF, cf != 0);
        r
    }

    fn l_shift(&mut self, op: usize, v: u32, cnt: u32, sz: u8) -> u32 {
        let bits = u32::from(sz) * 8;
        let m = mask(0xffff_ffff, sz);
        let v = v & m;
        let cnt = cnt & 0x1f;
        if cnt == 0 {
            return v;
        }
        let s = sign(sz);
        let cf = self.fl() & lfl::CF != 0;
        let r;
        match op {
            0 => {
                let c = cnt % bits;
                r = if c == 0 {
                    v
                } else {
                    ((v << c) | (v >> (bits - c))) & m
                };
                self.setf(lfl::CF, r & 1 != 0);
                self.setf(lfl::OF, (r & s != 0) != (r & 1 != 0));
                return r;
            }
            1 => {
                let c = cnt % bits;
                r = if c == 0 {
                    v
                } else {
                    ((v >> c) | (v << (bits - c))) & m
                };
                self.setf(lfl::CF, r & s != 0);
                self.setf(lfl::OF, (r ^ (r << 1)) & s != 0);
                return r;
            }
            2 | 3 => {
                let c = cnt % (bits + 1);
                let mut x = u64::from(v) | u64::from(cf) << bits;
                let all = (1u64 << (bits + 1)) - 1;
                for _ in 0..c {
                    x = if op == 2 {
                        ((x << 1) | (x >> bits)) & all
                    } else {
                        ((x >> 1) | ((x & 1) << bits)) & all
                    };
                }
                r = (x as u32) & m;
                let ncf = (x >> bits) & 1 != 0;
                self.setf(lfl::CF, ncf);
                if op == 2 {
                    self.setf(lfl::OF, (r & s != 0) != ncf);
                } else {
                    self.setf(lfl::OF, (r ^ (r << 1)) & s != 0);
                }
                return r;
            }
            4 | 6 => {
                let full = u64::from(v) << cnt;
                r = (full as u32) & m;
                let ncf = cnt <= bits && (full >> bits) & 1 != 0;
                self.setf(lfl::CF, ncf);
                self.setf(lfl::OF, (r & s != 0) != ncf);
            }
            5 => {
                r = if cnt >= 32 { 0 } else { v >> cnt };
                self.setf(lfl::CF, cnt <= bits && (v >> (cnt - 1)) & 1 != 0);
                self.setf(lfl::OF, v & s != 0);
            }
            _ => {
                let sv = sext(v, sz) as i32;
                r = ((sv >> cnt.min(31)) as u32) & m;
                self.setf(lfl::CF, (sv >> (cnt - 1).min(31)) & 1 != 0);
                self.setf(lfl::OF, false);
            }
        }
        self.szp(r, sz);
        self.rflags &= !u64::from(lfl::AF);
        r
    }

    fn l_cond(&self, cc: u8) -> bool {
        let f = self.fl();
        let c = f & lfl::CF != 0;
        let z = f & lfl::ZF != 0;
        let s = f & lfl::SF != 0;
        let o = f & lfl::OF != 0;
        let p = f & lfl::PF != 0;
        let r = match cc >> 1 {
            0 => o,
            1 => c,
            2 => z,
            3 => c || z,
            4 => s,
            5 => p,
            6 => s != o,
            _ => z || s != o,
        };
        r ^ (cc & 1 != 0)
    }

    fn write_flags(&mut self, v: u32, sz: u8) {
        let mut keep = lfl::VM | 2;
        if self.cr0 & CR0_PE != 0 && self.cpl > 0 {
            keep |= lfl::IOPL;
            if u32::from(self.cpl) > (self.fl() & lfl::IOPL) >> 12 {
                keep |= lfl::IF;
            }
        }
        let writable = if sz == 2 { 0xffff } else { 0x003f_7fff };
        let cur = self.fl();
        let v = (v & writable & !keep) | (cur & keep & writable) | (cur & !writable);
        self.rflags = u64::from((v & 0x003f_7fd5) | 2);
    }

    // ---- segments -------------------------------------------------------------------

    fn l_descriptor(&mut self, sel: u16) -> R<u64> {
        if sel & 4 != 0 {
            return Err(gp(sel & !3)); // No LDT yet.
        }
        let idx = u32::from(sel & !7);
        let (base, lim) = self.sys().gdtr;
        if idx + 7 > u32::from(lim) {
            return Err(gp(sel & !3));
        }
        let a = (base as u32).wrapping_add(idx);
        let lo = u64::from(self.sys_rd(a, 4)?);
        let hi = u64::from(self.sys_rd(a.wrapping_add(4), 4)?);
        Ok(lo | hi << 32)
    }

    fn l_load_seg(&mut self, s: usize, sel: u16) -> R<()> {
        if self.cr0 & CR0_PE == 0 || self.fl() & lfl::VM != 0 {
            self.seg[s].selector = sel;
            self.seg[s].base = u64::from(sel) << 4;
            if s == CS || self.fl() & lfl::VM != 0 {
                self.lseg[s] = LSeg::default();
            }
            return Ok(());
        }
        if sel & !3 == 0 {
            if s == SS || s == CS {
                return Err(gp(0));
            }
            self.seg[s] = Seg {
                selector: sel,
                base: 0,
                long: false,
            };
            self.lseg[s] = LSeg {
                limit: 0,
                big: false,
            };
            return Ok(());
        }
        let d = self.l_descriptor(sel)?;
        if (d >> 47) & 1 == 0 {
            return Err(LFault {
                vector: if s == SS { 12 } else { 11 },
                code: Some(sel & !3),
            });
        }
        let (base, limit, big) = desc_parts(d);
        self.seg[s] = Seg {
            selector: sel,
            base: u64::from(base),
            long: false,
        };
        self.lseg[s] = LSeg { limit, big };
        if s == CS {
            self.cpl = (sel & 3) as u8;
        }
        Ok(())
    }

    fn far_jump(&mut self, sel: u16, off: u32) -> R<()> {
        self.l_load_seg(CS, sel)?;
        self.rip = u64::from(if self.lseg[CS].big { off } else { off & 0xffff });
        Ok(())
    }

    // ---- ports -----------------------------------------------------------------------

    fn board_port(port: u16) -> bool {
        matches!(
            port,
            0x60 | 0x64 | 0x70 | 0x71 | 0x92 | 0xe9 | 0x3b0..=0x3df
        )
    }

    fn l_in(&mut self, port: u16, sz: u8) -> u32 {
        if (port == 0x1ce || port == 0x1cf) && self.sys().display.is_some() {
            // The Bochs DISPI index and data ports, onto the display's registers.
            if port == 0x1ce {
                return u32::from(self.board().dispi_index);
            }
            let i = u64::from(self.board().dispi_index & 0xf);
            let d = self.sys().display.as_ref().expect("display");
            return d.read(0x500 + 2 * i, 2) as u32;
        }
        if sz > 1 && !(0xcf8..=0xcff).contains(&port) {
            let mut v = 0u32;
            for i in 0..u32::from(sz) {
                v |= self.l_in(port.wrapping_add(i as u16), 1) << (8 * i);
            }
            return v;
        }
        if Self::board_port(port) {
            let now = self.guest_nanos();
            let b = self.board_mut();
            b.clock_ns = now;
            return b.io_in(port, 1);
        }
        match port {
            0x20 | 0xa0 => {
                let pic = &self.sys().pic;
                let slave = port == 0xa0;
                let shift = if slave { 8 } else { 0 };
                let read_isr = pic.read_isr & if slave { 2 } else { 1 } != 0;
                let v = if read_isr {
                    pic.in_service
                } else {
                    pic.request
                };
                u32::from((v >> shift) as u8)
            }
            0x40 => {
                let tdiv = self.sys().tdiv;
                let (counter, latch, hi) = {
                    let p = &self.sys().pit;
                    (p.counter as u16, self.lpit.0, self.lpit.1)
                };
                let v = latch.unwrap_or(counter);
                self.lpit.1 = !hi;
                if hi {
                    self.lpit.0 = None;
                }
                let _ = tdiv;
                u32::from(if hi { (v >> 8) as u8 } else { v as u8 })
            }
            0x61 => {
                let refresh = ((self.sys().tdiv / 288) & 1) as u8;
                u32::from(self.port_in(0x61) | refresh << 4)
            }
            _ if sz > 1 => self.port_in_wide(port, sz) as u32,
            _ => u32::from(self.port_in(port)),
        }
    }

    fn l_out(&mut self, port: u16, sz: u8, v: u32) {
        if (port == 0x1ce || port == 0x1cf) && self.sys().display.is_some() {
            if port == 0x1ce {
                self.board_mut().dispi_index = v as u16;
            } else {
                let i = u64::from(self.board().dispi_index & 0xf);
                if let Some(d) = self.sys_mut().display.as_mut() {
                    d.write(0x500 + 2 * i, u64::from(v as u16));
                }
            }
            return;
        }
        if sz > 1 && !(0xcf8..=0xcff).contains(&port) {
            for i in 0..u32::from(sz) {
                self.l_out(port.wrapping_add(i as u16), 1, (v >> (8 * i)) & 0xff);
            }
            return;
        }
        if Self::board_port(port) {
            let now = self.guest_nanos();
            let reset = {
                let b = self.board_mut();
                b.clock_ns = now;
                b.io_out(port, 1, v);
                core::mem::take(&mut b.reset)
            };
            let b = self.board();
            self.a20 = b.kbc.a20 || b.port92 & 2 != 0;
            if reset {
                self.pc_reset();
            }
            return;
        }
        let v8 = v as u8;
        match port {
            0x20 | 0xa0 if v8 & 0x18 == 0 => {
                // OCW2: end of interrupt (non-specific, or specific with its level).
                let slave = port == 0xa0;
                match v8 >> 5 {
                    1 | 5 => self.pic_eoi(slave, None),
                    3 | 7 => self.pic_eoi(slave, Some(v8 & 7)),
                    _ => {}
                }
                return;
            }
            0x20 | 0xa0 if v8 & 0x18 == 0x08 => {
                // OCW3: which register a read of the command port returns.
                if v8 & 2 != 0 {
                    let bit = if port == 0xa0 { 2 } else { 1 };
                    let pic = &mut self.sys_mut().pic;
                    if v8 & 1 != 0 {
                        pic.read_isr |= bit;
                    } else {
                        pic.read_isr &= !bit;
                    }
                }
                return;
            }
            0x43 if v8 >> 6 == 0 && (v8 >> 4) & 3 == 0 => {
                // Counter latch for channel 0.
                self.lpit.0 = Some(self.sys().pit.counter as u16);
                self.lpit.1 = false;
                return;
            }
            0x43 if v8 >> 6 == 0 => {
                self.lpit = (None, false);
            }
            _ => {}
        }
        if sz > 1 {
            self.port_out_wide(port, sz, u64::from(v));
        } else {
            self.port_out(port, v8);
        }
    }

    // ---- paging ---------------------------------------------------------------------

    /// The 32-bit page walk (`CR4.PAE` clear: two levels, 4 MiB pages under
    /// `CR4.PSE`; `CR4.PAE` set: the three-level PAE walk), in the shape
    /// [`Cpu::walk`] returns.
    /// [`ensure_walk`](Cpu::ensure_walk) for the legacy formats: make each
    /// table [`walk_legacy`](Cpu::walk_legacy) will read, and the page it ends
    /// on, present, for a machine resumed by name.
    pub(super) fn ensure_walk_legacy(&mut self, vaddr: u64) {
        let va = vaddr & 0xffff_ffff;
        if self.cr4 & (1 << 5) == 0 {
            let pde_a = (self.cr3 & 0xffff_f000) + ((va >> 22) << 2);
            self.ensure_page(pde_a);
            let pde = self.rd_phys(pde_a, 4);
            if pde & 1 == 0 {
                return;
            }
            if pde & 0x80 != 0 && self.cr4 & (1 << 4) != 0 {
                self.ensure_page((pde & 0xffc0_0000) | (va & 0x003f_f000));
                return;
            }
            let pte_a = (pde & 0xffff_f000) + (((va >> 12) & 0x3ff) << 2);
            self.ensure_page(pte_a);
            let pte = self.rd_phys(pte_a, 4);
            if pte & 1 != 0 {
                self.ensure_page(pte & 0xffff_f000);
            }
            return;
        }
        // PAE: PDPT -> PD -> PT.
        let pdpte_a = (self.cr3 & 0xffff_ffe0) + ((va >> 30) << 3);
        self.ensure_page(pdpte_a);
        let pdpte = self.rd_phys(pdpte_a, 8);
        if pdpte & 1 == 0 {
            return;
        }
        let pde_a = (pdpte & 0x000f_ffff_ffff_f000) + (((va >> 21) & 0x1ff) << 3);
        self.ensure_page(pde_a);
        let pde = self.rd_phys(pde_a, 8);
        if pde & 1 == 0 {
            return;
        }
        if pde & 0x80 != 0 {
            self.ensure_page((pde & 0x000f_ffff_ffe0_0000) | (va & 0x001f_f000));
            return;
        }
        let pte_a = (pde & 0x000f_ffff_ffff_f000) + (((va >> 12) & 0x1ff) << 3);
        self.ensure_page(pte_a);
        let pte = self.rd_phys(pte_a, 8);
        if pte & 1 != 0 {
            self.ensure_page(pte & 0x000f_ffff_ffff_f000);
        }
    }

    pub(super) fn walk_legacy(&self, vaddr: u64) -> Result<(u64, bool, bool, u64, bool), ()> {
        let va = vaddr & 0xffff_ffff;
        if self.cr4 & (1 << 5) == 0 {
            let pde_a = (self.cr3 & 0xffff_f000) + ((va >> 22) << 2);
            let pde = self.rd_phys(pde_a, 4);
            if pde & 1 == 0 {
                return Err(());
            }
            let (w, u) = ((pde >> 1) & 1 != 0, (pde >> 2) & 1 != 0);
            if pde & 0x80 != 0 && self.cr4 & (1 << 4) != 0 {
                return Ok(((pde & 0xffc0_0000) | (va & 0x3f_ffff), w, u, pde_a, false));
            }
            let pte_a = (pde & 0xffff_f000) + (((va >> 12) & 0x3ff) << 2);
            let pte = self.rd_phys(pte_a, 4);
            if pte & 1 == 0 {
                return Err(());
            }
            let (w2, u2) = ((pte >> 1) & 1 != 0, (pte >> 2) & 1 != 0);
            return Ok((
                (pte & 0xffff_f000) | (va & 0xfff),
                w && w2,
                u && u2,
                pte_a,
                false,
            ));
        }
        // PAE: PDPT (4 entries) -> PD -> PT, 64-bit entries.
        let pdpte = self.rd_phys((self.cr3 & 0xffff_ffe0) + ((va >> 30) << 3), 8);
        if pdpte & 1 == 0 {
            return Err(());
        }
        let next = |e: u64| e & 0x000f_ffff_ffff_f000;
        let pde_a = next(pdpte) + (((va >> 21) & 0x1ff) << 3);
        let pde = self.rd_phys(pde_a, 8);
        if pde & 1 == 0 {
            return Err(());
        }
        let (w, u, x) = ((pde >> 1) & 1 != 0, (pde >> 2) & 1 != 0, pde >> 63 != 0);
        if pde & 0x80 != 0 {
            return Ok((
                (pde & 0x000f_ffff_ffe0_0000) | (va & 0x1f_ffff),
                w,
                u,
                pde_a,
                x,
            ));
        }
        let pte_a = next(pde) + (((va >> 12) & 0x1ff) << 3);
        let pte = self.rd_phys(pte_a, 8);
        if pte & 1 == 0 {
            return Err(());
        }
        Ok((
            next(pte) | (va & 0xfff),
            w && (pte >> 1) & 1 != 0,
            u && (pte >> 2) & 1 != 0,
            pte_a,
            x || pte >> 63 != 0,
        ))
    }

    // ---- execution ------------------------------------------------------------------

    /// One legacy instruction, for [`Cpu::step_fast`].
    pub(super) fn step_legacy(&mut self) -> Result<bool, Halt> {
        if self.halted_legacy {
            // HLT: wait for the next interrupt without running instructions.
            self.idle_until_interrupt();
            if self.stop_on_idle && !self.input_waiting() {
                self.idle_hit = true;
            }
            return Ok(false);
        }
        let snap = self.reg_snapshot();
        let lsnap = self.lseg;
        let start = self.rip;
        let big = self.lseg[CS].big;
        let mut d = Dec {
            os32: big,
            as32: big,
            seg: None,
            rep: 0,
            start,
        };
        let r = (|| -> R<()> {
            let mut op;
            let mut n = 0;
            loop {
                op = self.l_fetch8()?;
                match op {
                    0x26 => d.seg = Some(ES),
                    0x2e => d.seg = Some(CS),
                    0x36 => d.seg = Some(SS),
                    0x3e => d.seg = Some(DS),
                    0x64 => d.seg = Some(FS),
                    0x65 => d.seg = Some(GS),
                    0x66 => d.os32 = !big,
                    0x67 => d.as32 = !big,
                    0xf0 => {}
                    0xf2 | 0xf3 => d.rep = op,
                    _ => break,
                }
                n += 1;
                if n > 14 {
                    return Err(gp(0));
                }
            }
            self.l_exec(&mut d, op)
        })();
        if let Err(f) = r {
            self.restore_snapshot(snap);
            self.lseg = lsnap;
            self.rip = start;
            self.l_deliver_fault(f);
        }
        if self.sys.as_ref().is_some_and(|s| s.halted) {
            return Err(Halt::Halted);
        }
        Ok(false)
    }

    fn jump_rel(&mut self, d: &Dec, rel: u32) {
        let ip = (self.rip as u32).wrapping_add(rel);
        self.rip = u64::from(if d.os32 { ip } else { ip & 0xffff });
    }

    #[allow(clippy::too_many_lines)]
    fn l_exec(&mut self, d: &mut Dec, op: u8) -> R<()> {
        let osz: u8 = if d.os32 { 4 } else { 2 };
        match op {
            0x00..=0x3f if op & 7 < 6 => {
                let alu = (op >> 3) as usize;
                let sz = if op & 1 == 0 { 1 } else { osz };
                match op & 7 {
                    0 | 1 => {
                        let (reg, rm) = self.l_modrm(d)?;
                        let a = self.rd_rm(rm, sz)?;
                        let b = self.getr(reg, sz);
                        let r = self.l_alu(alu, a, b, sz);
                        if alu != 7 {
                            self.wr_rm(rm, sz, r)?;
                        }
                    }
                    2 | 3 => {
                        let (reg, rm) = self.l_modrm(d)?;
                        let v = self.rd_rm(rm, sz)?;
                        let a = self.getr(reg, sz);
                        let r = self.l_alu(alu, a, v, sz);
                        if alu != 7 {
                            self.setr(reg, sz, r);
                        }
                    }
                    _ => {
                        let v = self.l_imm(sz)?;
                        let a = self.getr(RAX, sz);
                        let r = self.l_alu(alu, a, v, sz);
                        if alu != 7 {
                            self.setr(RAX, sz, r);
                        }
                    }
                }
            }
            0x06 | 0x0e | 0x16 | 0x1e => {
                let s = (op >> 3) as usize;
                let v = u32::from(self.seg[s].selector);
                self.l_push(osz, v)?;
            }
            0x07 | 0x17 | 0x1f => {
                let s = (op >> 3) as usize;
                let v = self.l_pop(osz)? as u16;
                self.l_load_seg(s, v)?;
                if s == SS {
                    self.sti_shadow = true;
                }
            }
            0x0f => return self.l_exec0f(d),
            0x27 | 0x2f => self.daa_das(op == 0x2f),
            0x37 | 0x3f => self.aaa_aas(op == 0x3f),
            0x40..=0x4f => {
                let i = (op & 7) as usize;
                let v = self.getr(i, osz);
                let r = self.incdec(v, osz, op >= 0x48);
                self.setr(i, osz, r);
            }
            0x50..=0x57 => {
                let v = self.getr((op & 7) as usize, osz);
                self.l_push(osz, v)?;
            }
            0x58..=0x5f => {
                let v = self.l_pop(osz)?;
                self.setr((op & 7) as usize, osz, v);
            }
            0x60 => {
                let sp = self.getr(RSP, osz);
                for i in 0..8 {
                    let v = if i == RSP { sp } else { self.getr(i, osz) };
                    self.l_push(osz, v)?;
                }
            }
            0x61 => {
                for i in (0..8).rev() {
                    let v = self.l_pop(osz)?;
                    if i != RSP {
                        self.setr(i, osz, v);
                    }
                }
            }
            0x62 => {
                let (reg, rm) = self.l_modrm(d)?;
                let Lrm::Mem(s, o) = rm else { return Err(UD) };
                let lo = sext(self.srd(s, o, osz)?, osz) as i32;
                let hi = sext(self.srd(s, o.wrapping_add(u32::from(osz)), osz)?, osz) as i32;
                let v = sext(self.getr(reg, osz), osz) as i32;
                if v < lo || v > hi {
                    return Err(lf(5));
                }
            }
            0x63 => {
                // ARPL
                if self.cr0 & CR0_PE == 0 {
                    return Err(UD);
                }
                let (reg, rm) = self.l_modrm(d)?;
                let dst = self.rd_rm(rm, 2)?;
                let src = self.getr(reg, 2);
                if dst & 3 < src & 3 {
                    self.wr_rm(rm, 2, (dst & !3) | (src & 3))?;
                    self.setf(lfl::ZF, true);
                } else {
                    self.setf(lfl::ZF, false);
                }
            }
            0x68 => {
                let v = self.l_imm(osz)?;
                self.l_push(osz, v)?;
            }
            0x6a => {
                let v = self.l_fetch8()? as i8 as u32;
                self.l_push(osz, v)?;
            }
            0x69 | 0x6b => {
                let (reg, rm) = self.l_modrm(d)?;
                let a = self.rd_rm(rm, osz)?;
                let c = if op == 0x6b {
                    self.l_fetch8()? as i8 as u32
                } else {
                    self.l_imm(osz)?
                };
                let r = self.imul2(a, c, osz);
                self.setr(reg, osz, r);
            }
            0x6c..=0x6f => self.string_io(d, op)?,
            0x70..=0x7f => {
                let rel = self.l_fetch8()? as i8 as u32;
                if self.l_cond(op & 0xf) {
                    self.jump_rel(d, rel);
                }
            }
            0x80..=0x83 => {
                let sz = if op == 0x80 || op == 0x82 { 1 } else { osz };
                let (reg, rm) = self.l_modrm(d)?;
                let a = self.rd_rm(rm, sz)?;
                let v = if op == 0x83 {
                    self.l_fetch8()? as i8 as u32
                } else {
                    self.l_imm(sz)?
                };
                let r = self.l_alu(reg, a, v, sz);
                if reg != 7 {
                    self.wr_rm(rm, sz, r)?;
                }
            }
            0x84 | 0x85 => {
                let sz = if op == 0x84 { 1 } else { osz };
                let (reg, rm) = self.l_modrm(d)?;
                let a = self.rd_rm(rm, sz)?;
                let b = self.getr(reg, sz);
                self.l_alu(4, a, b, sz);
            }
            0x86 | 0x87 => {
                let sz = if op == 0x86 { 1 } else { osz };
                let (reg, rm) = self.l_modrm(d)?;
                let a = self.rd_rm(rm, sz)?;
                let r = self.getr(reg, sz);
                self.wr_rm(rm, sz, r)?;
                self.setr(reg, sz, a);
            }
            0x88..=0x8b => {
                let sz = if op & 1 == 0 { 1 } else { osz };
                let (reg, rm) = self.l_modrm(d)?;
                if op & 2 == 0 {
                    let v = self.getr(reg, sz);
                    self.wr_rm(rm, sz, v)?;
                } else {
                    let v = self.rd_rm(rm, sz)?;
                    self.setr(reg, sz, v);
                }
            }
            0x8c => {
                let (reg, rm) = self.l_modrm(d)?;
                if reg > 5 {
                    return Err(UD);
                }
                let v = u32::from(self.seg[reg].selector);
                let sz = if matches!(rm, Lrm::Reg(_)) { osz } else { 2 };
                self.wr_rm(rm, sz, v)?;
            }
            0x8d => {
                let (reg, rm) = self.l_modrm(d)?;
                let Lrm::Mem(_, o) = rm else { return Err(UD) };
                self.setr(reg, osz, o);
            }
            0x8e => {
                let (reg, rm) = self.l_modrm(d)?;
                if reg > 5 || reg == CS {
                    return Err(UD);
                }
                let v = self.rd_rm(rm, 2)? as u16;
                self.l_load_seg(reg, v)?;
                if reg == SS {
                    self.sti_shadow = true;
                }
            }
            0x8f => {
                let v = self.l_pop(osz)?;
                let (_, rm) = self.l_modrm(d)?;
                self.wr_rm(rm, osz, v)?;
            }
            0x90 => {}
            0x91..=0x97 => {
                let i = (op & 7) as usize;
                let a = self.getr(RAX, osz);
                let v = self.getr(i, osz);
                self.setr(RAX, osz, v);
                self.setr(i, osz, a);
            }
            0x98 => {
                if osz == 4 {
                    let v = self.r[RAX] as u16 as i16 as i32 as u32;
                    self.setr(RAX, 4, v);
                } else {
                    let v = self.r[RAX] as u8 as i8 as i16 as u16;
                    self.setr(RAX, 2, u32::from(v));
                }
            }
            0x99 => {
                if osz == 4 {
                    let v = if self.r[RAX] & 0x8000_0000 != 0 {
                        0xffff_ffff
                    } else {
                        0
                    };
                    self.setr(RDX, 4, v);
                } else {
                    let v = if self.r[RAX] & 0x8000 != 0 { 0xffff } else { 0 };
                    self.setr(RDX, 2, v);
                }
            }
            0x9a => {
                let off = self.l_imm(osz)?;
                let sel = self.l_fetch16()?;
                let cs = u32::from(self.seg[CS].selector);
                let ip = self.rip as u32;
                self.l_push(osz, cs)?;
                self.l_push(osz, ip)?;
                self.far_jump(sel, off)?;
            }
            0x9b => {}
            0x9c => {
                let v = self.fl() & !(lfl::VM | lfl::RF);
                self.l_push(osz, v)?;
            }
            0x9d => {
                let v = self.l_pop(osz)?;
                self.write_flags(v, osz);
            }
            0x9e => {
                let ah = u32::from(self.get8(4));
                self.rflags = u64::from((self.fl() & !0xd5) | (ah & 0xd5) | 2);
            }
            0x9f => {
                let v = (self.fl() & 0xd7) as u8 | 2;
                self.set8(4, v);
            }
            0xa0..=0xa3 => {
                let sz = if op & 1 == 0 { 1 } else { osz };
                let off = if d.as32 {
                    self.l_fetch32()?
                } else {
                    u32::from(self.l_fetch16()?)
                };
                let s = d.seg.unwrap_or(DS);
                if op & 2 == 0 {
                    let v = self.srd(s, off, sz)?;
                    self.setr(RAX, sz, v);
                } else {
                    let v = self.getr(RAX, sz);
                    self.swr(s, off, sz, v)?;
                }
            }
            0xa4..=0xa7 | 0xaa..=0xaf => self.l_string(d, op)?,
            0xa8 => {
                let v = u32::from(self.l_fetch8()?);
                let a = self.getr(RAX, 1);
                self.l_alu(4, a, v, 1);
            }
            0xa9 => {
                let v = self.l_imm(osz)?;
                let a = self.getr(RAX, osz);
                self.l_alu(4, a, v, osz);
            }
            0xb0..=0xb7 => {
                let v = self.l_fetch8()?;
                self.set8((op & 7) as usize, v);
            }
            0xb8..=0xbf => {
                let v = self.l_imm(osz)?;
                self.setr((op & 7) as usize, osz, v);
            }
            0xc0 | 0xc1 | 0xd0..=0xd3 => {
                let sz = if op & 1 == 0 { 1 } else { osz };
                let (reg, rm) = self.l_modrm(d)?;
                let v = self.rd_rm(rm, sz)?;
                let cnt = match op {
                    0xc0 | 0xc1 => u32::from(self.l_fetch8()?),
                    0xd0 | 0xd1 => 1,
                    _ => u32::from(self.get8(1)),
                };
                let r = self.l_shift(reg, v, cnt, sz);
                self.wr_rm(rm, sz, r)?;
            }
            0xc2 | 0xc3 => {
                let n = if op == 0xc2 {
                    u32::from(self.l_fetch16()?)
                } else {
                    0
                };
                let ip = self.l_pop(osz)?;
                self.rip = u64::from(if osz == 2 { ip & 0xffff } else { ip });
                self.adjust_sp(n);
            }
            0xc4 | 0xc5 => {
                let (reg, rm) = self.l_modrm(d)?;
                let Lrm::Mem(s, o) = rm else { return Err(UD) };
                let off = self.srd(s, o, osz)?;
                let sel = self.srd(s, o.wrapping_add(u32::from(osz)), 2)? as u16;
                self.l_load_seg(if op == 0xc4 { ES } else { DS }, sel)?;
                self.setr(reg, osz, off);
            }
            0xc6 | 0xc7 => {
                let sz = if op == 0xc6 { 1 } else { osz };
                let (_, rm) = self.l_modrm(d)?;
                let v = self.l_imm(sz)?;
                self.wr_rm(rm, sz, v)?;
            }
            0xc8 => {
                let size = u32::from(self.l_fetch16()?);
                let level = u32::from(self.l_fetch8()? & 31);
                let bp = self.getr(RBP, osz);
                self.l_push(osz, bp)?;
                let frame = self.getr(RSP, if self.lseg[SS].big { 4 } else { 2 });
                let mut bpv = bp;
                for _ in 1..level {
                    bpv = bpv.wrapping_sub(u32::from(osz));
                    let m = self.sp_mask();
                    let v = self.srd(SS, bpv & m, osz)?;
                    self.l_push(osz, v)?;
                }
                if level > 0 {
                    self.l_push(osz, frame)?;
                }
                self.setr(RBP, osz, frame);
                self.adjust_sp(0u32.wrapping_sub(size));
            }
            0xc9 => {
                let m = self.sp_mask();
                let bp = self.r[RBP] as u32;
                self.r[RSP] = u64::from((self.r[RSP] as u32 & !m) | (bp & m));
                let v = self.l_pop(osz)?;
                self.setr(RBP, osz, v);
            }
            0xca | 0xcb => {
                let n = if op == 0xca {
                    u32::from(self.l_fetch16()?)
                } else {
                    0
                };
                self.far_return(osz, n)?;
            }
            0xcc => self.l_interrupt(3, None, true)?,
            0xcd => {
                let v = self.l_fetch8()?;
                self.l_interrupt(v, None, true)?;
            }
            0xce => {
                if self.fl() & lfl::OF != 0 {
                    self.l_interrupt(4, None, true)?;
                }
            }
            0xcf => self.l_iret(osz)?,
            0xd4 => {
                let base = self.l_fetch8()?;
                if base == 0 {
                    return Err(DE);
                }
                let al = self.get8(0);
                self.set8(4, al / base);
                self.set8(0, al % base);
                let v = u32::from(self.get8(0));
                self.szp(v, 1);
            }
            0xd5 => {
                let base = self.l_fetch8()?;
                let v = self.get8(0).wrapping_add(self.get8(4).wrapping_mul(base));
                self.setr(RAX, 2, u32::from(v));
                self.szp(u32::from(v), 1);
            }
            0xd6 => {
                let v = if self.fl() & lfl::CF != 0 { 0xff } else { 0 };
                self.set8(0, v);
            }
            0xd7 => {
                let base = if d.as32 {
                    self.r[RBX] as u32
                } else {
                    self.r[RBX] as u32 & 0xffff
                };
                let off = base.wrapping_add(u32::from(self.get8(0)));
                let off = if d.as32 { off } else { off & 0xffff };
                let v = self.srd(d.seg.unwrap_or(DS), off, 1)? as u8;
                self.set8(0, v);
            }
            0xd8..=0xdf => {
                if self.cr0 & 0x4 != 0 {
                    return Err(lf(7));
                }
                // The canonical x87 unit, its memory operand addressed by legacy
                // segmentation and handed over as a linear address.
                let (reg, rm) = self.l_modrm(d)?;
                match rm {
                    Lrm::Reg(i) => self.x87_register(op, reg as u8, i),
                    Lrm::Mem(s, o) => {
                        let lin = u64::from(self.sbase(s).wrapping_add(o));
                        self.x87_memory(op, reg as u8, Rm::Mem(lin), lin);
                    }
                }
                self.fpu.commit();
                if let Some(pf) = self.fault.take() {
                    self.cr2 = pf.addr;
                    return Err(LFault {
                        vector: 14,
                        code: Some(pf.error as u16),
                    });
                }
            }
            0xe0..=0xe3 => {
                let rel = self.l_fetch8()? as i8 as u32;
                let csz = if d.as32 { 4 } else { 2 };
                let take = if op == 0xe3 {
                    self.getr(RCX, csz) == 0
                } else {
                    let c = self.getr(RCX, csz).wrapping_sub(1);
                    self.setr(RCX, csz, c);
                    let c = mask(c, csz) != 0;
                    let z = self.fl() & lfl::ZF != 0;
                    match op {
                        0xe0 => c && !z,
                        0xe1 => c && z,
                        _ => c,
                    }
                };
                if take {
                    self.jump_rel(d, rel);
                }
            }
            0xe4..=0xe7 | 0xec..=0xef => {
                let sz = if op & 1 == 0 { 1 } else { osz };
                let port = if op < 0xe8 {
                    u16::from(self.l_fetch8()?)
                } else {
                    self.r[RDX] as u16
                };
                if op & 2 == 0 {
                    let v = self.l_in(port, sz);
                    self.setr(RAX, sz, v);
                } else {
                    let v = self.getr(RAX, sz);
                    self.l_out(port, sz, v);
                }
            }
            0xe8 => {
                let rel = self.l_imm(osz)?;
                let rel = if osz == 2 {
                    rel as u16 as i16 as u32
                } else {
                    rel
                };
                let ip = self.rip as u32;
                self.l_push(osz, ip)?;
                self.jump_rel(d, rel);
            }
            0xe9 => {
                let rel = self.l_imm(osz)?;
                let rel = if osz == 2 {
                    rel as u16 as i16 as u32
                } else {
                    rel
                };
                self.jump_rel(d, rel);
            }
            0xea => {
                let off = self.l_imm(osz)?;
                let sel = self.l_fetch16()?;
                self.far_jump(sel, off)?;
            }
            0xeb => {
                let rel = self.l_fetch8()? as i8 as u32;
                self.jump_rel(d, rel);
            }
            0xf4 => {
                if self.cr0 & CR0_PE != 0 && self.cpl != 0 {
                    return Err(gp(0));
                }
                if self.fl() & lfl::IF == 0 {
                    if let Some(sys) = self.sys.as_mut() {
                        sys.halted = true;
                    }
                    return Ok(());
                }
                self.halted_legacy = true;
            }
            0xf5 => self.rflags ^= u64::from(lfl::CF),
            0xf6 | 0xf7 => {
                let sz = if op == 0xf6 { 1 } else { osz };
                let (reg, rm) = self.l_modrm(d)?;
                let v = self.rd_rm(rm, sz)?;
                match reg {
                    0 | 1 => {
                        let i = self.l_imm(sz)?;
                        self.l_alu(4, v, i, sz);
                    }
                    2 => self.wr_rm(rm, sz, !v)?,
                    3 => {
                        let r = self.l_alu(5, 0, v, sz);
                        self.wr_rm(rm, sz, r)?;
                    }
                    4 => self.mul(v, sz),
                    5 => self.imul1(v, sz),
                    6 => self.div(v, sz)?,
                    _ => self.idiv(v, sz)?,
                }
            }
            0xf8 => self.setf(lfl::CF, false),
            0xf9 => self.setf(lfl::CF, true),
            0xfa => {
                self.check_iopl()?;
                self.setf(lfl::IF, false);
            }
            0xfb => {
                self.check_iopl()?;
                if self.fl() & lfl::IF == 0 {
                    self.sti_shadow = true;
                }
                self.setf(lfl::IF, true);
            }
            0xfc => self.setf(lfl::DF, false),
            0xfd => self.setf(lfl::DF, true),
            0xfe => {
                let (reg, rm) = self.l_modrm(d)?;
                let v = self.rd_rm(rm, 1)?;
                let r = match reg {
                    0 => self.incdec(v, 1, false),
                    1 => self.incdec(v, 1, true),
                    _ => return Err(UD),
                };
                self.wr_rm(rm, 1, r)?;
            }
            0xff => {
                let (reg, rm) = self.l_modrm(d)?;
                match reg {
                    0 | 1 => {
                        let v = self.rd_rm(rm, osz)?;
                        let r = self.incdec(v, osz, reg == 1);
                        self.wr_rm(rm, osz, r)?;
                    }
                    2 => {
                        let t = self.rd_rm(rm, osz)?;
                        let ip = self.rip as u32;
                        self.l_push(osz, ip)?;
                        self.rip = u64::from(t);
                    }
                    3 | 5 => {
                        let Lrm::Mem(s, o) = rm else { return Err(UD) };
                        let off = self.srd(s, o, osz)?;
                        let sel = self.srd(s, o.wrapping_add(u32::from(osz)), 2)? as u16;
                        if reg == 3 {
                            let cs = u32::from(self.seg[CS].selector);
                            let ip = self.rip as u32;
                            self.l_push(osz, cs)?;
                            self.l_push(osz, ip)?;
                        }
                        self.far_jump(sel, off)?;
                    }
                    4 => self.rip = u64::from(self.rd_rm(rm, osz)?),
                    6 => {
                        let v = self.rd_rm(rm, osz)?;
                        self.l_push(osz, v)?;
                    }
                    _ => return Err(UD),
                }
            }
            _ => return Err(UD),
        }
        Ok(())
    }

    /// `RETF`: to the same privilege, or outward (popping the outer stack too).
    fn far_return(&mut self, osz: u8, n: u32) -> R<()> {
        let ip = self.l_pop(osz)?;
        let cs = self.l_pop(osz)? as u16;
        let outward =
            self.cr0 & CR0_PE != 0 && self.fl() & lfl::VM == 0 && (cs & 3) as u8 > self.cpl;
        // The outer stack is popped from the inner one, before the privilege drops.
        self.adjust_sp(n);
        let (esp, ss) = if outward {
            (self.l_pop(osz)?, self.l_pop(osz)? as u16)
        } else {
            (0, 0)
        };
        self.far_jump(cs, ip)?;
        if outward {
            self.l_load_seg(SS, ss)?;
            self.r[RSP] = u64::from(esp);
            self.adjust_sp(n);
        }
        Ok(())
    }

    /// `IRET`: to the same privilege, or outward (popping the outer stack too).
    fn l_iret(&mut self, osz: u8) -> R<()> {
        let ip = self.l_pop(osz)?;
        let cs = self.l_pop(osz)? as u16;
        let f = self.l_pop(osz)?;
        let pm = self.cr0 & CR0_PE != 0 && self.fl() & lfl::VM == 0;
        let outward = pm && (cs & 3) as u8 > self.cpl;
        let (esp, ss) = if outward {
            (self.l_pop(osz)?, self.l_pop(osz)? as u16)
        } else {
            (0, 0)
        };
        let old_cpl = self.cpl;
        self.far_jump(cs, ip)?;
        // The flags are written at the old privilege, so ring 0 may change IOPL and IF.
        let new_cpl = self.cpl;
        self.cpl = old_cpl;
        self.write_flags(f, osz);
        self.cpl = new_cpl;
        if outward {
            self.l_load_seg(SS, ss)?;
            self.r[RSP] = u64::from(esp);
            for s in [ES, DS, FS, GS] {
                // Data segments more privileged than the new level are nulled.
                let sel = self.seg[s].selector;
                if sel & !3 != 0 && (sel & 3) < u16::from(new_cpl) {
                    self.seg[s] = Seg::default();
                }
            }
        }
        Ok(())
    }

    fn check_iopl(&self) -> R<()> {
        if self.cr0 & CR0_PE != 0 && u32::from(self.cpl) > (self.fl() & lfl::IOPL) >> 12 {
            return Err(gp(0));
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn l_exec0f(&mut self, d: &mut Dec) -> R<()> {
        let osz: u8 = if d.os32 { 4 } else { 2 };
        let op = self.l_fetch8()?;
        match op {
            0x00 => {
                let (reg, rm) = self.l_modrm(d)?;
                match reg {
                    0 => self.wr_rm(rm, 2, 0)?,
                    1 => {
                        let v = u32::from(self.l_tr);
                        self.wr_rm(rm, 2, v)?;
                    }
                    2 => {
                        let _ = self.rd_rm(rm, 2)?;
                    }
                    3 => {
                        let sel = self.rd_rm(rm, 2)? as u16;
                        let desc = self.l_descriptor(sel)?;
                        let (base, _, _) = desc_parts(desc);
                        self.sys_mut().tr_base = u64::from(base);
                        self.l_tr = sel;
                    }
                    4 | 5 => {
                        let _ = self.rd_rm(rm, 2)?;
                        self.setf(lfl::ZF, false);
                    }
                    _ => return Err(UD),
                }
            }
            0x01 => {
                let (reg, rm) = self.l_modrm(d)?;
                match reg {
                    0 | 1 => {
                        let Lrm::Mem(s, o) = rm else { return Err(UD) };
                        let (base, lim) = if reg == 0 {
                            self.sys().gdtr
                        } else {
                            self.sys().idtr
                        };
                        self.swr(s, o, 2, u32::from(lim))?;
                        self.swr(s, o.wrapping_add(2), 4, base as u32)?;
                    }
                    2 | 3 => {
                        let Lrm::Mem(s, o) = rm else { return Err(UD) };
                        let lim = self.srd(s, o, 2)? as u16;
                        let mut base = self.srd(s, o.wrapping_add(2), 4)?;
                        if !d.os32 {
                            base &= 0x00ff_ffff;
                        }
                        if reg == 2 {
                            self.sys_mut().gdtr = (u64::from(base), lim);
                        } else {
                            self.sys_mut().idtr = (u64::from(base), lim);
                        }
                    }
                    4 => {
                        let v = self.cr0 as u32 & 0xffff;
                        self.wr_rm(rm, 2, v)?;
                    }
                    6 => {
                        let v = u64::from(self.rd_rm(rm, 2)?);
                        self.cr0 = (self.cr0 & !0xe) | (v & 0xf) | (self.cr0 & 1);
                    }
                    7 => self.flush_tlb(),
                    _ => return Err(UD),
                }
            }
            0x06 => self.cr0 &= !8,
            0x08 | 0x09 => {}
            0x0b => return Err(UD),
            0xff => {
                // The host BIOS trap `0F FF nn`, in the ROM in real mode only.
                if self.cr0 & CR0_PE == 0 && self.seg[CS].selector == 0xf000 {
                    let f = self.l_fetch8()?;
                    if f == 0x10 && self.sys().display.is_some() {
                        match self.get8(4) {
                            0x4f => {
                                self.vbe_bios()?;
                                return Ok(());
                            }
                            // A VGA mode set turns the high-resolution frame off.
                            0x00 => {
                                if let Some(d) = self.sys_mut().display.as_mut() {
                                    d.regs[4] = 0;
                                }
                            }
                            _ => {}
                        }
                    }
                    self.with_board(|b, cpu| b.bios_call(cpu, f));
                    return Ok(());
                }
                return Err(UD);
            }
            0x20 | 0x22 => {
                let m = self.l_fetch8()?;
                let cr = ((m >> 3) & 7) as usize;
                let r = (m & 7) as usize;
                if !matches!(cr, 0 | 2 | 3 | 4) {
                    return Err(UD);
                }
                if op == 0x20 {
                    self.r[r] = self.cr(cr) & 0xffff_ffff;
                } else {
                    let v = self.r[r] & 0xffff_ffff;
                    self.set_cr(cr, if cr == 0 { v | 0x10 } else { v });
                }
            }
            0x21 | 0x23 => {
                let m = self.l_fetch8()?;
                if op == 0x21 {
                    self.r[(m & 7) as usize] = self.dr[((m >> 3) & 7) as usize] & 0xffff_ffff;
                } else {
                    self.dr[((m >> 3) & 7) as usize] = self.r[(m & 7) as usize] & 0xffff_ffff;
                }
            }
            0x30 | 0x32 => {
                // WRMSR / RDMSR: EFER (long mode), the APIC base and the rest.
                let msr = self.r[RCX] as u32;
                if op == 0x32 {
                    let v = if msr == MSR_EFER {
                        self.efer
                    } else {
                        self.sys().msr.get(&msr).copied().unwrap_or(0)
                    };
                    self.r[RAX] = v & 0xffff_ffff;
                    self.r[RDX] = v >> 32;
                } else {
                    let v = (self.r[RDX] << 32) | (self.r[RAX] & 0xffff_ffff);
                    if msr == MSR_EFER {
                        self.efer = (self.efer & EFER_LMA) | (v & !EFER_LMA);
                    } else {
                        self.sys_mut().msr.insert(msr, v);
                    }
                }
            }
            0x31 => {
                let t = self.sys().tsc;
                self.r[RAX] = t & 0xffff_ffff;
                self.r[RDX] = t >> 32;
            }
            0x40..=0x4f => {
                // CMOVcc (i686)
                let (reg, rm) = self.l_modrm(d)?;
                let v = self.rd_rm(rm, osz)?;
                if self.l_cond(op & 0xf) {
                    self.setr(reg, osz, v);
                }
            }
            0x80..=0x8f => {
                let rel = self.l_imm(osz)?;
                let rel = if osz == 2 {
                    rel as u16 as i16 as u32
                } else {
                    rel
                };
                if self.l_cond(op & 0xf) {
                    self.jump_rel(d, rel);
                }
            }
            0x90..=0x9f => {
                let (_, rm) = self.l_modrm(d)?;
                let v = u32::from(self.l_cond(op & 0xf));
                self.wr_rm(rm, 1, v)?;
            }
            0xa0 | 0xa8 => {
                let s = if op == 0xa0 { FS } else { GS };
                let v = u32::from(self.seg[s].selector);
                self.l_push(osz, v)?;
            }
            0xa1 | 0xa9 => {
                let s = if op == 0xa1 { FS } else { GS };
                let v = self.l_pop(osz)? as u16;
                self.l_load_seg(s, v)?;
            }
            0xa2 => self.l_cpuid(),
            0xa3 | 0xab | 0xb3 | 0xbb => {
                let (reg, rm) = self.l_modrm(d)?;
                let bit = self.getr(reg, osz);
                self.bit_op(d, rm, bit, (op >> 3) & 3, true)?;
            }
            0xba => {
                let (reg, rm) = self.l_modrm(d)?;
                let bit = u32::from(self.l_fetch8()?);
                if reg < 4 {
                    return Err(UD);
                }
                self.bit_op(d, rm, bit, (reg & 3) as u8, false)?;
            }
            0xa4 | 0xa5 | 0xac | 0xad => {
                let (reg, rm) = self.l_modrm(d)?;
                let cnt = if op & 1 == 0 {
                    u32::from(self.l_fetch8()?)
                } else {
                    u32::from(self.get8(1))
                } & 31;
                let dv = self.rd_rm(rm, osz)?;
                let s = self.getr(reg, osz);
                if cnt != 0 {
                    let bits = u32::from(osz) * 8;
                    let r = if op < 0xa8 {
                        let wide = ((u128::from(dv) << bits) | u128::from(s)) << cnt;
                        self.setf(lfl::CF, (wide >> (2 * bits)) & 1 != 0);
                        (wide >> bits) as u32
                    } else {
                        let wide = (u64::from(s) << bits) | u64::from(dv);
                        self.setf(lfl::CF, (wide >> (cnt - 1)) & 1 != 0);
                        (wide >> cnt) as u32
                    };
                    let r = mask(r, osz);
                    self.setf(lfl::OF, (r ^ dv) & sign(osz) != 0);
                    self.szp(r, osz);
                    self.wr_rm(rm, osz, r)?;
                }
            }
            0xaf => {
                let (reg, rm) = self.l_modrm(d)?;
                let v = self.rd_rm(rm, osz)?;
                let a = self.getr(reg, osz);
                let r = self.imul2(a, v, osz);
                self.setr(reg, osz, r);
            }
            0xb0 | 0xb1 => {
                let sz = if op == 0xb0 { 1 } else { osz };
                let (reg, rm) = self.l_modrm(d)?;
                let dv = self.rd_rm(rm, sz)?;
                let a = self.getr(RAX, sz);
                self.l_alu(7, a, dv, sz);
                if self.fl() & lfl::ZF != 0 {
                    let v = self.getr(reg, sz);
                    self.wr_rm(rm, sz, v)?;
                } else {
                    self.wr_rm(rm, sz, dv)?;
                    self.setr(RAX, sz, dv);
                }
            }
            0xb2 | 0xb4 | 0xb5 => {
                let (reg, rm) = self.l_modrm(d)?;
                let Lrm::Mem(s, o) = rm else { return Err(UD) };
                let off = self.srd(s, o, osz)?;
                let sel = self.srd(s, o.wrapping_add(u32::from(osz)), 2)? as u16;
                let sr = match op {
                    0xb2 => SS,
                    0xb4 => FS,
                    _ => GS,
                };
                self.l_load_seg(sr, sel)?;
                self.setr(reg, osz, off);
            }
            0xb6 | 0xb7 | 0xbe | 0xbf => {
                let (reg, rm) = self.l_modrm(d)?;
                let sz = if op & 1 == 0 { 1 } else { 2 };
                let v = self.rd_rm(rm, sz)?;
                let v = if op >= 0xbe { sext(v, sz) } else { v };
                self.setr(reg, osz, v);
            }
            0xbc | 0xbd => {
                let (reg, rm) = self.l_modrm(d)?;
                let v = self.rd_rm(rm, osz)?;
                if v == 0 {
                    self.setf(lfl::ZF, true);
                } else {
                    self.setf(lfl::ZF, false);
                    let i = if op == 0xbc {
                        v.trailing_zeros()
                    } else {
                        31 - v.leading_zeros()
                    };
                    self.setr(reg, osz, i);
                }
            }
            0xc0 | 0xc1 => {
                let sz = if op == 0xc0 { 1 } else { osz };
                let (reg, rm) = self.l_modrm(d)?;
                let dv = self.rd_rm(rm, sz)?;
                let s = self.getr(reg, sz);
                let r = self.l_alu(0, dv, s, sz);
                self.setr(reg, sz, dv);
                self.wr_rm(rm, sz, r)?;
            }
            0xc7 => {
                // CMPXCHG8B m64: EDX:EAX against memory; equal stores ECX:EBX.
                let (reg, rm) = self.l_modrm(d)?;
                let Lrm::Mem(s, o) = rm else { return Err(UD) };
                if reg != 1 {
                    return Err(UD);
                }
                let lo = self.srd(s, o, 4)?;
                let hi = self.srd(s, o.wrapping_add(4), 4)?;
                if lo == self.r[RAX] as u32 && hi == self.r[RDX] as u32 {
                    let (b, c) = (self.r[RBX] as u32, self.r[RCX] as u32);
                    self.swr(s, o, 4, b)?;
                    self.swr(s, o.wrapping_add(4), 4, c)?;
                    self.setf(lfl::ZF, true);
                } else {
                    // The processor writes the operand back either way.
                    self.swr(s, o, 4, lo)?;
                    self.swr(s, o.wrapping_add(4), 4, hi)?;
                    self.setr(RAX, 4, lo);
                    self.setr(RDX, 4, hi);
                    self.setf(lfl::ZF, false);
                }
            }
            0xc8..=0xcf => {
                let i = (op & 7) as usize;
                let v = (self.r[i] as u32).swap_bytes();
                self.r[i] = u64::from(v);
            }
            _ => return Err(UD),
        }
        Ok(())
    }

    fn bit_op(&mut self, d: &Dec, rm: Lrm, bit: u32, kind: u8, reg_offset: bool) -> R<()> {
        let osz: u8 = if d.os32 { 4 } else { 2 };
        let bits = u32::from(osz) * 8;
        let (rm, bit) = match rm {
            Lrm::Mem(s, o) if reg_offset => {
                let sb = sext(bit, osz) as i32;
                let off = o
                    .wrapping_add(((sb >> (if osz == 4 { 5 } else { 4 })) * i32::from(osz)) as u32);
                (Lrm::Mem(s, off), bit & (bits - 1))
            }
            _ => (rm, bit & (bits - 1)),
        };
        let v = self.rd_rm(rm, osz)?;
        self.setf(lfl::CF, (v >> bit) & 1 != 0);
        let m = 1u32 << bit;
        let r = match kind {
            0 => return Ok(()),
            1 => v | m,
            2 => v & !m,
            _ => v ^ m,
        };
        self.wr_rm(rm, osz, r)
    }

    fn l_cpuid(&mut self) {
        // A Pentium Pro class processor (family 6): FPU, CMOV, TSC, PSE, PAE, CX8.
        match self.r[RAX] as u32 {
            0 => {
                self.r[RAX] = 1;
                self.r[RBX] = 0x756e_6547;
                self.r[RDX] = 0x4965_6e69;
                self.r[RCX] = 0x6c65_746e;
            }
            _ => {
                self.r[RAX] = 0x0000_0611;
                self.r[RBX] = 0;
                self.r[RCX] = 0;
                self.r[RDX] = 1 << 15 | 1 << 8 | 1 << 6 | 1 << 4 | 1 << 3 | 1;
            }
        }
    }

    fn mul(&mut self, v: u32, sz: u8) {
        match sz {
            1 => {
                let r = u32::from(self.get8(0)) * v;
                self.setr(RAX, 2, r);
                self.setf(lfl::CF | lfl::OF, r >> 8 != 0);
            }
            2 => {
                let r = (self.r[RAX] as u32 & 0xffff) * v;
                self.setr(RAX, 2, r);
                self.setr(RDX, 2, r >> 16);
                self.setf(lfl::CF | lfl::OF, r >> 16 != 0);
            }
            _ => {
                let r = u64::from(self.r[RAX] as u32) * u64::from(v);
                self.setr(RAX, 4, r as u32);
                self.setr(RDX, 4, (r >> 32) as u32);
                self.setf(lfl::CF | lfl::OF, r >> 32 != 0);
            }
        }
    }

    fn imul1(&mut self, v: u32, sz: u8) {
        match sz {
            1 => {
                let r = i16::from(self.get8(0) as i8) * i16::from(v as u8 as i8);
                self.setr(RAX, 2, r as u16 as u32);
                self.setf(lfl::CF | lfl::OF, r != i16::from(r as i8));
            }
            2 => {
                let r = i32::from(self.r[RAX] as i16) * i32::from(v as i16);
                self.setr(RAX, 2, r as u32);
                self.setr(RDX, 2, (r >> 16) as u32);
                self.setf(lfl::CF | lfl::OF, r != i32::from(r as i16));
            }
            _ => {
                let r = i64::from(self.r[RAX] as i32) * i64::from(v as i32);
                self.setr(RAX, 4, r as u32);
                self.setr(RDX, 4, (r >> 32) as u32);
                self.setf(lfl::CF | lfl::OF, r != i64::from(r as i32));
            }
        }
    }

    fn imul2(&mut self, a: u32, c: u32, sz: u8) -> u32 {
        let r = i64::from(sext(a, sz) as i32) * i64::from(sext(c, sz) as i32);
        let t = mask(r as u32, sz);
        self.setf(lfl::CF | lfl::OF, i64::from(sext(t, sz) as i32) != r);
        t
    }

    fn div(&mut self, v: u32, sz: u8) -> R<()> {
        if mask(v, sz) == 0 {
            return Err(DE);
        }
        match sz {
            1 => {
                let n = self.r[RAX] as u32 & 0xffff;
                let q = n / v;
                if q > 0xff {
                    return Err(DE);
                }
                self.set8(0, q as u8);
                self.set8(4, (n % v) as u8);
            }
            2 => {
                let n = (self.r[RDX] as u32 & 0xffff) << 16 | (self.r[RAX] as u32 & 0xffff);
                let q = n / v;
                if q > 0xffff {
                    return Err(DE);
                }
                self.setr(RAX, 2, q);
                self.setr(RDX, 2, n % v);
            }
            _ => {
                let n = u64::from(self.r[RDX] as u32) << 32 | u64::from(self.r[RAX] as u32);
                let q = n / u64::from(v);
                if q > 0xffff_ffff {
                    return Err(DE);
                }
                self.setr(RAX, 4, q as u32);
                self.setr(RDX, 4, (n % u64::from(v)) as u32);
            }
        }
        Ok(())
    }

    fn idiv(&mut self, v: u32, sz: u8) -> R<()> {
        let dv = i64::from(sext(v, sz) as i32);
        if dv == 0 {
            return Err(DE);
        }
        let (n, lim) = match sz {
            1 => (i64::from(self.r[RAX] as u16 as i16), 0x7f),
            2 => (
                i64::from(
                    ((self.r[RDX] as u32 & 0xffff) << 16 | (self.r[RAX] as u32 & 0xffff)) as i32,
                ),
                0x7fff,
            ),
            _ => (
                (u64::from(self.r[RDX] as u32) << 32 | u64::from(self.r[RAX] as u32)) as i64,
                0x7fff_ffff,
            ),
        };
        if n == i64::MIN && dv == -1 {
            return Err(DE);
        }
        let q = n / dv;
        let rem = n % dv;
        if q > lim || q < -lim - 1 {
            return Err(DE);
        }
        match sz {
            1 => {
                self.set8(0, q as u8);
                self.set8(4, rem as u8);
            }
            2 => {
                self.setr(RAX, 2, q as u32);
                self.setr(RDX, 2, rem as u32);
            }
            _ => {
                self.setr(RAX, 4, q as u32);
                self.setr(RDX, 4, rem as u32);
            }
        }
        Ok(())
    }

    fn daa_das(&mut self, sub: bool) {
        let al = self.get8(0);
        let cf = self.fl() & lfl::CF != 0;
        let mut v = al;
        let mut ncf = false;
        if al & 0xf > 9 || self.fl() & lfl::AF != 0 {
            v = if sub {
                v.wrapping_sub(6)
            } else {
                v.wrapping_add(6)
            };
            ncf = cf || if sub { al < 6 } else { al > 0xf9 };
            self.setf(lfl::AF, true);
        } else {
            self.setf(lfl::AF, false);
        }
        if al > 0x99 || cf {
            v = if sub {
                v.wrapping_sub(0x60)
            } else {
                v.wrapping_add(0x60)
            };
            ncf = true;
        }
        self.set8(0, v);
        self.setf(lfl::CF, ncf);
        self.szp(u32::from(v), 1);
    }

    fn aaa_aas(&mut self, sub: bool) {
        if self.get8(0) & 0xf > 9 || self.fl() & lfl::AF != 0 {
            let ax = self.r[RAX] as u16;
            let ax = if sub {
                let al = (ax as u8).wrapping_sub(6);
                let ah = ((ax >> 8) as u8).wrapping_sub(1);
                u16::from(ah) << 8 | u16::from(al)
            } else {
                ax.wrapping_add(0x106)
            };
            self.setr(RAX, 2, u32::from(ax));
            self.setf(lfl::AF | lfl::CF, true);
        } else {
            self.setf(lfl::AF | lfl::CF, false);
        }
        let al = self.get8(0) & 0xf;
        self.set8(0, al);
    }

    fn idx_mask(d: &Dec) -> u32 {
        if d.as32 {
            0xffff_ffff
        } else {
            0xffff
        }
    }
    fn step_idx(&mut self, d: &Dec, i: usize, sz: u8) {
        let m = Self::idx_mask(d);
        let step = if self.fl() & lfl::DF != 0 {
            u32::from(sz).wrapping_neg()
        } else {
            u32::from(sz)
        };
        let r = self.r[i] as u32;
        self.r[i] = u64::from((r & !m) | (r.wrapping_add(step) & m));
    }

    fn l_string(&mut self, d: &Dec, op: u8) -> R<()> {
        let sz = if op & 1 == 0 {
            1
        } else if d.os32 {
            4
        } else {
            2
        };
        let m = Self::idx_mask(d);
        let src = d.seg.unwrap_or(DS);
        let mut n = 0u32;
        loop {
            if d.rep != 0 && self.r[RCX] as u32 & m == 0 {
                return Ok(());
            }
            let si = self.r[RSI] as u32 & m;
            let di = self.r[RDI] as u32 & m;
            match op {
                0xa4 | 0xa5 => {
                    let v = self.srd(src, si, sz)?;
                    self.swr(ES, di, sz, v)?;
                    self.step_idx(d, RSI, sz);
                    self.step_idx(d, RDI, sz);
                }
                0xa6 | 0xa7 => {
                    let a = self.srd(src, si, sz)?;
                    let c = self.srd(ES, di, sz)?;
                    self.l_alu(7, a, c, sz);
                    self.step_idx(d, RSI, sz);
                    self.step_idx(d, RDI, sz);
                }
                0xaa | 0xab => {
                    let v = self.getr(RAX, sz);
                    self.swr(ES, di, sz, v)?;
                    self.step_idx(d, RDI, sz);
                }
                0xac | 0xad => {
                    let v = self.srd(src, si, sz)?;
                    self.setr(RAX, sz, v);
                    self.step_idx(d, RSI, sz);
                }
                _ => {
                    let c = self.srd(ES, di, sz)?;
                    let a = self.getr(RAX, sz);
                    self.l_alu(7, a, c, sz);
                    self.step_idx(d, RDI, sz);
                }
            }
            if d.rep == 0 {
                return Ok(());
            }
            let c = (self.r[RCX] as u32).wrapping_sub(1) & m;
            self.r[RCX] = u64::from((self.r[RCX] as u32 & !m) | c);
            if matches!(op, 0xa6 | 0xa7 | 0xae | 0xaf) {
                let z = self.fl() & lfl::ZF != 0;
                if (d.rep == 0xf3 && !z) || (d.rep == 0xf2 && z) {
                    return Ok(());
                }
            }
            if c == 0 {
                return Ok(());
            }
            n += 1;
            if n >= 4096 {
                // Resume the same instruction next step.
                self.rip = d.start;
                return Ok(());
            }
        }
    }

    fn string_io(&mut self, d: &Dec, op: u8) -> R<()> {
        let sz = if op & 1 == 0 {
            1
        } else if d.os32 {
            4
        } else {
            2
        };
        let m = Self::idx_mask(d);
        let port = self.r[RDX] as u16;
        loop {
            if d.rep != 0 && self.r[RCX] as u32 & m == 0 {
                return Ok(());
            }
            if op < 0x6e {
                let v = self.l_in(port, sz);
                let di = self.r[RDI] as u32 & m;
                self.swr(ES, di, sz, v)?;
                self.step_idx(d, RDI, sz);
            } else {
                let si = self.r[RSI] as u32 & m;
                let v = self.srd(d.seg.unwrap_or(DS), si, sz)?;
                self.l_out(port, sz, v);
                self.step_idx(d, RSI, sz);
            }
            if d.rep == 0 {
                return Ok(());
            }
            let c = (self.r[RCX] as u32).wrapping_sub(1) & m;
            self.r[RCX] = u64::from((self.r[RCX] as u32 & !m) | c);
            if c == 0 {
                return Ok(());
            }
        }
    }

    // ---- VBE on the canonical display ----------------------------------------

    /// The VBE modes offered: number, width, height, bits per pixel.
    const VBE_MODES: [(u16, u16, u16, u8); 12] = [
        (0x100, 640, 400, 8),
        (0x101, 640, 480, 8),
        (0x103, 800, 600, 8),
        (0x105, 1024, 768, 8),
        (0x111, 640, 480, 16),
        (0x114, 800, 600, 16),
        (0x117, 1024, 768, 16),
        (0x112, 640, 480, 32),
        (0x115, 800, 600, 32),
        (0x118, 1024, 768, 32),
        (0x10e, 320, 200, 16),
        (0x10f, 320, 200, 32),
    ];
    /// Where in the BIOS ROM the VBE mode list and OEM string are.
    const VBE_LIST: u32 = 0xff100;
    const VBE_OEM: u32 = 0xff180;

    /// Put the VBE mode list and OEM string into the BIOS ROM.
    fn write_vbe_rom(&mut self) {
        let mut a = Self::VBE_LIST as usize;
        for (n, ..) in Self::VBE_MODES {
            self.ram[a..a + 2].copy_from_slice(&n.to_le_bytes());
            a += 2;
        }
        self.ram[a..a + 2].copy_from_slice(&0xffffu16.to_le_bytes());
        let oem = b"Hologram canonical VBE\0";
        let o = Self::VBE_OEM as usize;
        self.ram[o..o + oem.len()].copy_from_slice(oem);
    }

    /// `INT 10h AX=4Fxxh`, the VESA BIOS Extensions, answered on the canonical
    /// display: a mode is its DISPI registers, and the linear frame is RAM.
    #[allow(clippy::too_many_lines)]
    fn vbe_bios(&mut self) -> R<()> {
        // The stub returns with RETF 2: carry the IF and TF of the caller over.
        let sp = self.r[RSP] as u32 & 0xffff;
        let stacked = self.srd(SS, (sp + 4) & 0xffff, 2)?;
        let keep = lfl::IF | lfl::TF;
        self.rflags = u64::from((self.fl() & !keep) | (stacked & keep));
        let al = self.get8(0);
        let fb_base = self.sys().display.as_ref().map_or(0, |d| d.fb_base) as u32;
        let es_di = self.sbase(ES).wrapping_add(self.r[RDI] as u32 & 0xffff);
        let ok = |c: &mut Cpu| c.setr(RAX, 2, 0x004f);
        match al {
            0x00 => {
                // Controller information (512 bytes for VBE 2.0 callers).
                for i in 0..512u32 {
                    self.l_wr(es_di + i, 1, 0)?;
                }
                for (i, b) in b"VESA".iter().enumerate() {
                    self.l_wr(es_di + i as u32, 1, u32::from(*b))?;
                }
                self.l_wr(es_di + 4, 2, 0x0200)?;
                self.l_wr(es_di + 6, 2, Self::VBE_OEM - 0xf0000)?;
                self.l_wr(es_di + 8, 2, 0xf000)?;
                self.l_wr(es_di + 10, 4, 0)?;
                self.l_wr(es_di + 14, 2, Self::VBE_LIST - 0xf0000)?;
                self.l_wr(es_di + 16, 2, 0xf000)?;
                self.l_wr(es_di + 18, 2, (FB_SIZE >> 16) as u32)?;
                ok(self);
            }
            0x01 => {
                let n = self.r[RCX] as u16 & 0x1ff;
                let Some(&(_, w, h, bpp)) = Self::VBE_MODES.iter().find(|m| m.0 == n) else {
                    self.setr(RAX, 2, 0x014f);
                    return Ok(());
                };
                for i in 0..256u32 {
                    self.l_wr(es_di + i, 1, 0)?;
                }
                let pitch = u32::from(w) * u32::from(bpp).div_ceil(8);
                let pages = (FB_SIZE as u32 / (pitch * u32::from(h)))
                    .saturating_sub(1)
                    .min(255);
                let fields: [(u32, u8, u32); 18] = [
                    (0x00, 2, 0x9b),
                    (0x02, 1, 7),
                    (0x04, 2, 64),
                    (0x06, 2, 64),
                    (0x08, 2, 0xa000),
                    (0x10, 2, pitch),
                    (0x12, 2, u32::from(w)),
                    (0x14, 2, u32::from(h)),
                    (0x16, 1, 8),
                    (0x17, 1, 16),
                    (0x18, 1, 1),
                    (0x19, 1, u32::from(bpp)),
                    (0x1a, 1, 1),
                    (0x1b, 1, if bpp == 8 { 4 } else { 6 }),
                    (0x1d, 1, pages),
                    (0x1e, 1, 1),
                    (0x28, 4, fb_base),
                    (0x32, 2, pitch),
                ];
                for (o, sz, v) in fields {
                    self.l_wr(es_di + o, sz, v)?;
                }
                // Direct colour: each mask size and position.
                let masks: [u8; 8] = match bpp {
                    16 => [5, 11, 6, 5, 5, 0, 0, 0],
                    32 => [8, 16, 8, 8, 8, 0, 8, 24],
                    _ => [0; 8],
                };
                for (i, m) in masks.iter().enumerate() {
                    self.l_wr(es_di + 0x1f + i as u32, 1, u32::from(*m))?;
                }
                ok(self);
            }
            0x02 => {
                let bx = self.r[RBX] as u16;
                let n = bx & 0x1ff;
                if n < 0x100 {
                    // A VGA mode through the VBE call.
                    self.set8(4, 0);
                    self.set8(0, n as u8);
                    if let Some(d) = self.sys_mut().display.as_mut() {
                        d.regs[4] = 0;
                    }
                    self.with_board(|b, cpu| b.bios_call(cpu, 0x10));
                    ok(self);
                    return Ok(());
                }
                let Some(&(_, w, h, bpp)) = Self::VBE_MODES.iter().find(|m| m.0 == n) else {
                    self.setr(RAX, 2, 0x014f);
                    return Ok(());
                };
                let clear = bx & 0x8000 == 0;
                if let Some(d) = self.sys_mut().display.as_mut() {
                    d.regs[1] = w;
                    d.regs[2] = h;
                    d.regs[3] = u16::from(bpp);
                    d.regs[5] = 0;
                    d.regs[6] = w;
                    d.regs[7] = h;
                    d.regs[8] = 0;
                    d.regs[9] = 0;
                    d.regs[4] = 0x41 | if clear { 0 } else { 0x80 };
                }
                if clear {
                    let a = fb_base as usize;
                    self.ram[a..a + FB_SIZE as usize].fill(0);
                }
                self.board_mut().vbe_mode = bx;
                ok(self);
            }
            0x03 => {
                let on = self
                    .sys()
                    .display
                    .as_ref()
                    .is_some_and(|d| d.regs[4] & 1 != 0);
                let n = if on {
                    self.board().vbe_mode
                } else {
                    u16::from(self.with_board(|b, _| b.peek(0x449)))
                };
                self.setr(RBX, 2, u32::from(n));
                ok(self);
            }
            0x05 => {
                if self.get8(7) == 0 {
                    let bank = self.r[RDX] as u16;
                    if let Some(d) = self.sys_mut().display.as_mut() {
                        d.regs[5] = bank;
                    }
                } else {
                    let bank = self.sys().display.as_ref().map_or(0, |d| d.regs[5]);
                    self.setr(RDX, 2, u32::from(bank));
                }
                ok(self);
            }
            0x06 => {
                let bl = self.get8(3);
                let cx = self.r[RCX] as u16;
                let (bpp, line) = {
                    let d = self.sys_mut().display.as_mut().expect("display");
                    if bl == 0 {
                        d.regs[6] = cx;
                    }
                    (d.regs[3], d.regs[6].max(d.regs[1]))
                };
                let pitch = u32::from(line) * u32::from(bpp).div_ceil(8);
                self.setr(RBX, 2, pitch);
                self.setr(RCX, 2, u32::from(line));
                self.setr(RDX, 2, FB_SIZE as u32 / pitch.max(1));
                ok(self);
            }
            0x07 => {
                let bl = self.get8(3);
                let (cx, dx) = (self.r[RCX] as u16, self.r[RDX] as u16);
                if bl & 1 == 0 {
                    if let Some(d) = self.sys_mut().display.as_mut() {
                        d.regs[8] = cx;
                        d.regs[9] = dx;
                    }
                } else {
                    let (x, y) = self
                        .sys()
                        .display
                        .as_ref()
                        .map_or((0, 0), |d| (d.regs[8], d.regs[9]));
                    self.setr(RCX, 2, u32::from(x));
                    self.setr(RDX, 2, u32::from(y));
                }
                ok(self);
            }
            0x08 => {
                self.set8(7, 6);
                ok(self);
            }
            0x09 => {
                // Palette entries as blue, green, red, padding; 6 bits each.
                let n = self.r[RCX] as u32 & 0xffff;
                let first = self.r[RDX] as u32 & 0xff;
                for k in 0..n.min(256) {
                    let e = self.l_rd(es_di + k * 4, 4)?;
                    let i = ((first + k) & 0xff) as usize;
                    self.board_mut().vga.dac[i] = [
                        (e >> 16) as u8 & 0x3f,
                        (e >> 8) as u8 & 0x3f,
                        e as u8 & 0x3f,
                    ];
                }
                ok(self);
            }
            _ => self.setr(RAX, 2, 0x014f),
        }
        Ok(())
    }

    /// Draw a legacy PC's screen for a host that reads [`Cpu::display_mode`] and
    /// [`Cpu::framebuffer`]: a 32-bit VBE mode is the frame in RAM already; any
    /// other mode (text, CGA, EGA, VGA, a VBE mode of fewer bits) is drawn here
    /// into 32-bit BGRX. Call it before reading a frame; the guest sees no change.
    pub fn refresh_display(&mut self) {
        if !self.legacy {
            return;
        }
        let mode = self.sys().display.as_ref().and_then(Display::mode);
        if let Some((_, _, 32, _, _)) = mode {
            return;
        }
        let (w, h, rgb) = if let Some((w, h, bpp, line, y0)) = mode {
            let base = self.sys().display.as_ref().map_or(0, |d| d.fb_base) as usize;
            let bytes = (bpp as usize).div_ceil(8);
            let pitch = line as usize * bytes;
            let mut px = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let o = base + (y + y0 as usize) * pitch + x * bytes;
                    let b = |i: usize| *self.ram.get(o + i).unwrap_or(&0);
                    let c = match bpp {
                        8 => self.board().vga.rgb(b(0)),
                        16 => {
                            let v = u16::from(b(0)) | u16::from(b(1)) << 8;
                            let (r, g, bl) = ((v >> 11) & 31, (v >> 5) & 63, v & 31);
                            [
                                (r << 3 | r >> 2) as u8,
                                (g << 2 | g >> 4) as u8,
                                (bl << 3 | bl >> 2) as u8,
                            ]
                        }
                        15 => {
                            let v = u16::from(b(0)) | u16::from(b(1)) << 8;
                            let (r, g, bl) = ((v >> 10) & 31, (v >> 5) & 31, v & 31);
                            [
                                (r << 3 | r >> 2) as u8,
                                (g << 3 | g >> 2) as u8,
                                (bl << 3 | bl >> 2) as u8,
                            ]
                        }
                        _ => [b(2), b(1), b(0)],
                    };
                    px.extend_from_slice(&c);
                }
            }
            (w, h, px)
        } else {
            self.with_board(|b, _| b.framebuffer())
        };
        let mut out = Vec::with_capacity(rgb.len() / 3 * 4);
        for p in rgb.as_chunks::<3>().0 {
            out.extend_from_slice(&[p[2], p[1], p[0], 0]);
        }
        self.board_mut().scanout = (w, h, out);
    }

    /// [`Cpu::display_mode`] for a legacy PC: the drawn screen, unless a
    /// 32-bit VBE mode is on.
    pub(super) fn legacy_display_mode(&self) -> Option<(u32, u32, u32, u32, u32)> {
        let m = self.sys.as_ref()?.display.as_ref().and_then(Display::mode);
        if let Some(m @ (_, _, 32, _, _)) = m {
            return Some(m);
        }
        let (w, h, _) = &self.sys.as_ref()?.pc.as_ref()?.scanout;
        (*w > 0).then_some((*w, *h, 32, *w, 0))
    }

    /// [`Cpu::framebuffer`] for a legacy PC: the drawn screen, unless a 32-bit
    /// VBE mode is on (then the frame in RAM).
    pub(super) fn legacy_framebuffer(&self) -> Option<&[u8]> {
        let d = self.sys.as_ref()?.display.as_ref();
        if d.and_then(Display::mode).is_some_and(|m| m.2 == 32) {
            let d = d?;
            return self
                .ram
                .get(d.fb_base as usize..(d.fb_base + FB_SIZE) as usize);
        }
        Some(&self.sys.as_ref()?.pc.as_ref()?.scanout.2)
    }

    // ---- snapshots ---------------------------------------------------------------

    /// The legacy PC's part of a snapshot, after RAM: `HXLG` and its length,
    /// then the segment limits and sizes, the legacy flags, the interrupt
    /// controller's in-service levels and the board. A long-mode machine writes
    /// nothing here.
    pub(super) fn legacy_into(&self, o: &mut Vec<u8>) {
        self.legacy_section(o, None)
            .expect("the byte form names nothing, so cannot fail");
    }

    /// [`Cpu::legacy_into`] for a manifest: the disks are written as the BLAKE3
    /// names of their occupied 4 KiB blocks (blocks the guest changed are put in
    /// `store`), each with its drive and length, as the virtio disk is named.
    /// The disks must have been named with [`Cpu::pc_name_disks`].
    pub(super) fn legacy_names_into(
        &self,
        store: &dyn hologram_space::KappaStore,
        o: &mut Vec<u8>,
    ) -> Result<(), hologram_space::StoreError> {
        self.legacy_section(o, Some(store))
    }

    fn legacy_section(
        &self,
        o: &mut Vec<u8>,
        store: Option<&dyn hologram_space::KappaStore>,
    ) -> Result<(), hologram_space::StoreError> {
        use hologram_space::StoreError;
        if !self.legacy {
            return Ok(());
        }
        let mut w = pc::snapshot::W::default();
        for s in self.lseg {
            w.u32(s.limit);
            w.b(s.big);
        }
        w.b(self.a20);
        w.b(self.halted_legacy);
        w.opt16(self.lpit.0);
        w.b(self.lpit.1);
        w.u16(self.l_tr);
        w.u8(self.pc_boot as u8);
        let sys = self.sys();
        w.u16(sys.pic.in_service);
        w.u8(sys.pic.read_isr);
        let board = sys.pc.as_deref().expect("a PC board");
        pc::snapshot::board_state_into(board, &mut w, store.is_none());
        if let Some(store) = store {
            for (tag, disk) in [(0u8, &board.fda), (1, &board.hda), (2, &board.cd)] {
                let Some(d) = disk else { continue };
                let mut names = d
                    .block_names()
                    .ok_or(StoreError::BackendFailure(
                        "a legacy disk is not named: call Cpu::pc_name_disks first",
                    ))?
                    .clone();
                for &i in d.dirty.keys() {
                    let b = d.block_bytes(i).expect("a changed block is held");
                    if b.iter().all(|&x| x == 0) {
                        names.remove(&i);
                    } else {
                        let k = store.put("blake3", b)?;
                        let digest = hologram_space::piece::blake3_digest(&k)
                            .map_err(|_| StoreError::UnknownAxis)?;
                        names.insert(i, digest);
                    }
                }
                w.u8(tag);
                w.u64(d.len);
                w.u64(names.len() as u64);
                let mut next = 0u64;
                for (i, digest) in &names {
                    let mut gap = i - next;
                    loop {
                        let byte = (gap & 0x7f) as u8;
                        gap >>= 7;
                        w.u8(if gap == 0 { byte } else { byte | 0x80 });
                        if gap == 0 {
                            break;
                        }
                    }
                    w.0.extend_from_slice(digest);
                    next = i + 1;
                }
            }
            w.u8(0xff);
        }
        o.extend_from_slice(b"HXLG");
        put_bytes(o, &w.0);
        Ok(())
    }

    /// Name a legacy PC's disks: put each occupied 4 KiB block in `store` under
    /// its BLAKE3 name and keep the names on the disk, so a manifest can name
    /// the disks as it names RAM. Run once before [`Cpu::suspend_into`]; the
    /// disks read as before.
    ///
    /// # Errors
    ///
    /// The store's error, or a block the disk's source could not give.
    pub fn pc_name_disks(
        &mut self,
        store: &dyn hologram_space::KappaStore,
    ) -> Result<(), hologram_space::StoreError> {
        use hologram_space::StoreError;
        // A machine with no legacy board has no legacy disks to name.
        let Some(mut board) = self.sys.as_mut().and_then(|s| s.pc.take()) else {
            return Ok(());
        };
        let mut out = Ok(());
        for disk in [&mut board.fda, &mut board.hda, &mut board.cd] {
            let Some(d) = disk.as_mut() else { continue };
            if d.block_names().is_some() {
                continue;
            }
            let mut names = BTreeMap::new();
            let mut block = [0u8; pc::BLOCK];
            for i in 0..d.len.div_ceil(pc::BLOCK as u64) {
                if !d.current_block(i, &mut block) {
                    out = Err(StoreError::BackendFailure(
                        "a legacy disk block could not be read",
                    ));
                    break;
                }
                if block.iter().any(|&x| x != 0) {
                    match store.put("blake3", &block).and_then(|k| {
                        hologram_space::piece::blake3_digest(&k)
                            .map_err(|_| StoreError::UnknownAxis)
                    }) {
                        Ok(digest) => {
                            names.insert(i, digest);
                        }
                        Err(e) => {
                            out = Err(e);
                            break;
                        }
                    }
                }
            }
            if out.is_err() {
                break;
            }
            // The names now cover what the guest wrote: nothing is left over.
            d.dirty.clear();
            let inner = d.take_source();
            d.set_source(Box::new(pc::disk::Named { inner, names }));
        }
        self.sys_mut().pc = Some(board);
        out
    }

    /// The dual of [`Cpu::legacy_into`]: nothing to read for a long-mode machine.
    /// The disks' media are not in a snapshot: [`Cpu::pc_attach`] puts them back.
    pub(super) fn legacy_from(
        &mut self,
        sys: &mut Sys,
        r: &mut crate::emulator::SnapshotReader,
        store: Option<Box<dyn hologram_space::KappaStore>>,
    ) -> Result<(), crate::emulator::SnapshotError> {
        use crate::emulator::SnapshotError::Malformed;
        if r.rest().is_empty() {
            return Ok(());
        }
        if r.bytes(4)? != b"HXLG" {
            return Err(Malformed);
        }
        let n = usize::try_from(r.u64()?).map_err(|_| Malformed)?;
        let body = r.bytes(n)?;
        let mut rd = pc::snapshot::Rd { b: body, at: 0 };
        let read = || -> Option<()> {
            for s in self.lseg.iter_mut() {
                *s = LSeg {
                    limit: rd.u32()?,
                    big: rd.b()?,
                };
            }
            self.a20 = rd.b()?;
            self.halted_legacy = rd.b()?;
            self.lpit = (rd.opt16()?, rd.b()?);
            self.l_tr = rd.u16()?;
            self.pc_boot = match rd.u8()? {
                0 => BootDrive::Floppy,
                1 => BootDrive::Hard,
                2 => BootDrive::Cdrom,
                _ => return None,
            };
            sys.pic.in_service = rd.u16()?;
            sys.pic.read_isr = rd.u8()?;
            let mut board = Board::bare();
            pc::snapshot::board_state_from(&mut board, &mut rd)?;
            if let Some(store) = store {
                // The named form: each disk over the store, by its blocks' names.
                let shared: alloc::rc::Rc<dyn hologram_space::KappaStore> =
                    alloc::rc::Rc::from(store);
                loop {
                    let tag = rd.u8()?;
                    if tag == 0xff {
                        break;
                    }
                    let drive = match tag {
                        0 => BootDrive::Floppy,
                        1 => BootDrive::Hard,
                        2 => BootDrive::Cdrom,
                        _ => return None,
                    };
                    let len = rd.u64()?;
                    let n = rd.u64()?;
                    if n > len.div_ceil(pc::BLOCK as u64) {
                        return None;
                    }
                    let mut names = BTreeMap::new();
                    let mut next = 0u64;
                    for _ in 0..n {
                        let mut gap = 0u64;
                        let mut shift = 0;
                        loop {
                            let b = rd.u8()?;
                            gap |= u64::from(b & 0x7f) << shift;
                            shift += 7;
                            if b & 0x80 == 0 || shift > 63 {
                                break;
                            }
                        }
                        let i = next.checked_add(gap)?;
                        names.insert(i, rd.name()?);
                        next = i + 1;
                    }
                    let src = pc::disk::StoreBlocks {
                        store: shared.clone(),
                        names,
                    };
                    board.attach(drive, len, Box::new(src));
                }
            }
            sys.pc = Some(Box::new(board));
            (rd.at == body.len()).then_some(())
        };
        read().ok_or(Malformed)?;
        self.legacy = true;
        Ok(())
    }

    /// Whether the machine is a legacy PC.
    #[must_use]
    pub fn is_legacy(&self) -> bool {
        self.legacy
    }

    /// The BLAKE3 names of a legacy PC's disk blocks, floppy, then hard disk,
    /// then CD, each in block order: after RAM's pages, the order in which a
    /// page and a build list a machine's pieces. Empty for other machines.
    #[must_use]
    pub fn pc_block_names(&self) -> Vec<(u64, [u8; 32])> {
        let Some(b) = self.sys.as_ref().and_then(|s| s.pc.as_deref()) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for d in [&b.fda, &b.hda, &b.cd].into_iter().flatten() {
            if let Some(names) = d.block_names() {
                out.extend(names.iter().map(|(i, k)| (*i, *k)));
            }
        }
        out
    }

    /// Attach a disk image to a legacy PC, as `drive`: after a resume, its
    /// media, with the blocks the snapshot changed put back on it.
    pub fn pc_attach(&mut self, drive: BootDrive, len: u64, src: Box<dyn pc::BlockSource>) {
        self.with_board(|b, _| {
            b.attach(drive, len, src);
            b.update_equipment();
        });
    }

    // ---- input from the host ------------------------------------------------------

    /// [`Cpu::input_event`] for a legacy PC: the keyboard (`device` 0) types on
    /// the 8042 in scan code set 1; the tablet (`device` 1) moves the PS/2
    /// mouse by the distance between the absolute positions it reports, so the
    /// guest's pointer follows the host's without drifting. evdev's codes are
    /// set 1 for the main keys; the rest carry an `E0h` prefix.
    pub(super) fn legacy_input(&mut self, device: usize, kind: u16, code: u16, value: u32) -> bool {
        const EV_SYN: u16 = 0;
        const EV_KEY: u16 = 1;
        const EV_REL: u16 = 2;
        const EV_ABS: u16 = 3;
        if self.sys.as_ref().and_then(|s| s.pc.as_ref()).is_none() {
            return false;
        }
        match (device, kind) {
            (0, EV_KEY) => {
                let (e0, sc) = match code {
                    1..=88 => (false, code as u8),
                    96 => (true, 0x1c),
                    97 => (true, 0x1d),
                    98 => (true, 0x35),
                    99 => (true, 0x37),
                    100 => (true, 0x38),
                    102 => (true, 0x47),
                    103 => (true, 0x48),
                    104 => (true, 0x49),
                    105 => (true, 0x4b),
                    106 => (true, 0x4d),
                    107 => (true, 0x4f),
                    108 => (true, 0x50),
                    109 => (true, 0x51),
                    110 => (true, 0x52),
                    111 => (true, 0x53),
                    125 => (true, 0x5b),
                    126 => (true, 0x5c),
                    127 => (true, 0x5d),
                    _ => return false,
                };
                let up = value == 0;
                let q = &mut self.board_mut().kbc.queue;
                if e0 {
                    q.push_back(0xe0);
                }
                q.push_back(if up { sc | 0x80 } else { sc });
                true
            }
            (1, EV_KEY) => {
                let bit = match code {
                    0x110 => 1,
                    0x111 => 2,
                    0x112 => 4,
                    _ => return false,
                };
                let t = &mut self.tablet;
                if value != 0 {
                    t.3 |= bit;
                } else {
                    t.3 &= !bit;
                }
                true
            }
            (1, EV_ABS) => {
                match code {
                    0 => self.tablet.1 = (value, self.tablet.1 .1),
                    1 => self.tablet.1 = (self.tablet.1 .0, value),
                    _ => return false,
                }
                true
            }
            (1, EV_REL) => {
                // A wheel or a relative pointer: passed on as movement.
                if code < 2 {
                    let v = value as i32;
                    let (dx, dy) = if code == 0 { (v, 0) } else { (0, -v) };
                    let b = self.tablet.3;
                    self.board_mut().kbc.mouse_move(dx, dy, b);
                }
                true
            }
            (_, EV_SYN) => {
                if device == 1 {
                    // A report ends: send the movement since the last one, in
                    // screen pixels (the tablet's axes run 0 to TABLET_MAX).
                    let (w, h) = self.display_mode().map_or((640, 480), |m| (m.0, m.1));
                    let (x, y) = self.tablet.1;
                    let (px, py) = (
                        (u64::from(x) * u64::from(w) / u64::from(TABLET_MAX + 1)) as i32,
                        (u64::from(y) * u64::from(h) / u64::from(TABLET_MAX + 1)) as i32,
                    );
                    let (lx, ly) = self.tablet.0.unwrap_or((px, py));
                    self.tablet.0 = Some((px, py));
                    let buttons = self.tablet.3;
                    let changed = buttons != self.tablet.2;
                    self.tablet.2 = buttons;
                    if px != lx || py != ly || changed {
                        self.board_mut().kbc.mouse_move(px - lx, ly - py, buttons);
                    }
                }
                true
            }
            _ => false,
        }
    }

    /// The last fault the legacy decoder delivered: vector, `CS`, `IP`.
    #[must_use]
    pub fn pc_last_fault(&self) -> Option<(u8, u16, u32)> {
        self.l_last_fault
    }
}
