//! The IA-32 processor of the legacy PC: real mode, 16- and 32-bit operand and
//! address sizes, and the protected-mode segment loading that DOS memory
//! managers and boot loaders rely on (unreal mode). Built to the *Intel® 64 and
//! IA-32 Architectures Software Developer's Manual*, Vol 2 (instruction
//! semantics) and Vol 3A (segmentation, interrupts), the same authority as the
//! x86-64 core.
//!
//! The processor sees the machine only through [`Bus`]: physical memory, I/O
//! ports, and the host BIOS trap. It is deterministic: the same memory, ports
//! and inputs give the same instruction stream and state.

/// What the processor needs from the machine around it.
pub trait Bus {
    /// Read a byte of physical memory (the machine applies the A20 gate).
    fn rd8(&mut self, addr: u32) -> u8;
    /// Write a byte of physical memory.
    fn wr8(&mut self, addr: u32, v: u8);
    /// Read an I/O port of `size` bytes (1, 2 or 4).
    fn io_in(&mut self, port: u16, size: u8) -> u32;
    /// Write an I/O port of `size` bytes.
    fn io_out(&mut self, port: u16, size: u8, v: u32);
    /// The host BIOS trap `0F FF nn`: the machine services function `nn`.
    fn bios(&mut self, cpu: &mut Cpu, func: u8);
    /// Plain RAM below 640 KiB, which instruction fetch may read directly.
    fn low_ram(&self) -> &[u8] {
        &[]
    }
    /// The same RAM, for direct data writes.
    fn low_ram_mut(&mut self) -> &mut [u8] {
        &mut []
    }
    /// Read a little-endian word; overridden by a machine with a faster path.
    fn rd16(&mut self, addr: u32) -> u16 {
        self.rd8(addr) as u16 | (self.rd8(addr.wrapping_add(1)) as u16) << 8
    }
    /// Read a little-endian doubleword.
    fn rd32(&mut self, addr: u32) -> u32 {
        self.rd16(addr) as u32 | (self.rd16(addr.wrapping_add(2)) as u32) << 16
    }
    /// Write a little-endian word.
    fn wr16(&mut self, addr: u32, v: u16) {
        self.wr8(addr, v as u8);
        self.wr8(addr.wrapping_add(1), (v >> 8) as u8);
    }
    /// Write a little-endian doubleword.
    fn wr32(&mut self, addr: u32, v: u32) {
        self.wr16(addr, v as u16);
        self.wr16(addr.wrapping_add(2), (v >> 16) as u16);
    }
}

/// Segment register indices, in the encoding order of the `sreg` ModRM field.
pub const ES: usize = 0;
pub const CS: usize = 1;
pub const SS: usize = 2;
pub const DS: usize = 3;
pub const FS: usize = 4;
pub const GS: usize = 5;

/// General register indices, in encoding order.
pub const EAX: usize = 0;
pub const ECX: usize = 1;
pub const EDX: usize = 2;
pub const EBX: usize = 3;
pub const ESP: usize = 4;
pub const EBP: usize = 5;
pub const ESI: usize = 6;
pub const EDI: usize = 7;

/// `EFLAGS` bits.
pub mod fl {
    pub const CF: u32 = 1 << 0;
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
    pub const ID: u32 = 1 << 21;
    /// The arithmetic flags an ALU result sets.
    pub const ARITH: u32 = CF | PF | AF | ZF | SF | OF;
}

/// A segment register with its hidden descriptor cache. In real mode the base
/// is `selector << 4` and the limit is whatever the cache last held, which is
/// what makes unreal mode work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Seg {
    pub sel: u16,
    pub base: u32,
    pub limit: u32,
    /// `D/B`: the default operand and address size is 32 bits (code), or the
    /// stack pointer is `ESP` (stack).
    pub big: bool,
}

impl Seg {
    fn real(sel: u16) -> Self {
        Seg {
            sel,
            base: (sel as u32) << 4,
            limit: 0xffff,
            big: false,
        }
    }
}

/// A fault raised by an instruction, delivered through the IVT or IDT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    pub vector: u8,
    pub code: Option<u16>,
}

type R<T> = Result<T, Fault>;

const fn fault(vector: u8) -> Fault {
    Fault { vector, code: None }
}
const fn fault_code(vector: u8, code: u16) -> Fault {
    Fault {
        vector,
        code: Some(code),
    }
}
const UD: Fault = fault(6);
const DE: Fault = fault(0);
const fn gp(code: u16) -> Fault {
    fault_code(13, code)
}

/// Why `run` returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The step budget ran out.
    Budget,
    /// The processor is halted waiting for an interrupt.
    Halted,
    /// A fault while delivering a fault: the machine would reset.
    TripleFault,
}

/// The processor's architectural state.
#[derive(Clone, Debug)]
pub struct Cpu {
    pub r: [u32; 8],
    pub ip: u32,
    pub flags: u32,
    pub seg: [Seg; 6],
    pub cr0: u32,
    pub cr2: u32,
    pub cr3: u32,
    pub cr4: u32,
    pub gdtr: (u32, u16),
    pub idtr: (u32, u16),
    pub halted: bool,
    /// Instructions retired.
    pub insns: u64,
    /// Interrupts are inhibited for one instruction after `STI`, `MOV SS` and `POP SS`.
    pub inhibit: bool,
    /// The last fault taken: vector, `CS` selector, `IP` of the faulting instruction.
    pub last_fault: Option<(u8, u16, u32)>,
    /// Faults taken so far.
    pub faults: u64,
    // Decode state of the current instruction.
    start_ip: u32,
    os32: bool,
    as32: bool,
    seg_ovr: Option<usize>,
    rep: u8,
}

const CR0_PE: u32 = 1;
const CR0_PG: u32 = 1 << 31;

/// A decoded ModRM operand: a register, or a memory address (segment + offset).
#[derive(Clone, Copy)]
enum Rm {
    Reg(usize),
    Mem(usize, u32),
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    /// A processor in real mode, as the BIOS hands it to a boot sector.
    pub fn new() -> Self {
        Cpu {
            r: [0; 8],
            ip: 0,
            flags: 2,
            seg: [Seg::real(0); 6],
            cr0: 0x10,
            cr2: 0,
            cr3: 0,
            cr4: 0,
            gdtr: (0, 0xffff),
            idtr: (0, 0x3ff),
            halted: false,
            insns: 0,
            inhibit: false,
            last_fault: None,
            faults: 0,
            start_ip: 0,
            os32: false,
            as32: false,
            seg_ovr: None,
            rep: 0,
        }
    }

    /// Protected mode is on.
    pub fn pmode(&self) -> bool {
        self.cr0 & CR0_PE != 0
    }

    /// The linear address of `CS:IP`.
    pub fn pc(&self) -> u32 {
        self.seg[CS].base.wrapping_add(self.ip)
    }

    /// Load a segment register in real mode (also used by the host BIOS).
    pub fn set_seg_real(&mut self, s: usize, sel: u16) {
        self.seg[s].sel = sel;
        self.seg[s].base = (sel as u32) << 4;
        if s == CS {
            self.seg[s].big = false;
            self.seg[s].limit = 0xffff;
        }
    }

    // ---- registers -------------------------------------------------------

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
            self.r[i] = (self.r[i] & !0xff) | v as u32;
        } else {
            self.r[i - 4] = (self.r[i - 4] & !0xff00) | (v as u32) << 8;
        }
    }
    #[inline]
    fn getr(&self, i: usize, sz: u8) -> u32 {
        match sz {
            1 => self.get8(i) as u32,
            2 => self.r[i] & 0xffff,
            _ => self.r[i],
        }
    }
    #[inline]
    fn setr(&mut self, i: usize, sz: u8, v: u32) {
        match sz {
            1 => self.set8(i, v as u8),
            2 => self.r[i] = (self.r[i] & 0xffff_0000) | (v & 0xffff),
            _ => self.r[i] = v,
        }
    }
    /// The low 16 bits of a register.
    pub fn r16(&self, i: usize) -> u16 {
        self.r[i] as u16
    }
    /// Set the low 16 bits of a register.
    pub fn set_r16(&mut self, i: usize, v: u16) {
        self.r[i] = (self.r[i] & 0xffff_0000) | v as u32;
    }
    /// Read an 8-bit register by encoding (AL, CL, DL, BL, AH, CH, DH, BH).
    pub fn r8(&self, i: usize) -> u8 {
        self.get8(i)
    }
    /// Write an 8-bit register by encoding.
    pub fn set_r8(&mut self, i: usize, v: u8) {
        self.set8(i, v)
    }

    #[inline]
    fn opsz(&self) -> u8 {
        if self.os32 {
            4
        } else {
            2
        }
    }

    // ---- memory ----------------------------------------------------------

    /// Linear to physical, through 32-bit paging when it is on.
    fn phys<B: Bus>(&mut self, b: &mut B, lin: u32, write: bool) -> R<u32> {
        if self.cr0 & CR0_PG == 0 {
            return Ok(lin);
        }
        let user = self.cpl() == 3;
        let pde_a = (self.cr3 & 0xffff_f000) | ((lin >> 20) & 0xffc);
        let pde = b.rd32(pde_a);
        let fault_pf = |cpu: &mut Cpu, present: bool| {
            cpu.cr2 = lin;
            let code = present as u16 | (write as u16) << 1 | (user as u16) << 2;
            fault_code(14, code)
        };
        if pde & 1 == 0 {
            return Err(fault_pf(self, false));
        }
        if pde & 0x80 != 0 && self.cr4 & 0x10 != 0 {
            // A 4 MiB page.
            if (user && pde & 4 == 0)
                || (write && pde & 2 == 0 && (user || self.cr0 & 0x1_0000 != 0))
            {
                return Err(fault_pf(self, true));
            }
            if pde & 0x20 == 0 || (write && pde & 0x40 == 0) {
                b.wr32(pde_a, pde | 0x20 | if write { 0x40 } else { 0 });
            }
            return Ok((pde & 0xffc0_0000) | (lin & 0x3f_ffff));
        }
        let pte_a = (pde & 0xffff_f000) | ((lin >> 10) & 0xffc);
        let pte = b.rd32(pte_a);
        if pte & 1 == 0 {
            return Err(fault_pf(self, false));
        }
        let uw = pde & pte;
        if (user && uw & 4 == 0) || (write && uw & 2 == 0 && (user || self.cr0 & 0x1_0000 != 0)) {
            return Err(fault_pf(self, true));
        }
        if pde & 0x20 == 0 {
            b.wr32(pde_a, pde | 0x20);
        }
        if pte & 0x20 == 0 || (write && pte & 0x40 == 0) {
            b.wr32(pte_a, pte | 0x20 | if write { 0x40 } else { 0 });
        }
        Ok((pte & 0xffff_f000) | (lin & 0xfff))
    }

    fn cpl(&self) -> u8 {
        if self.pmode() {
            (self.seg[CS].sel & 3) as u8
        } else {
            0
        }
    }

    #[inline]
    fn lin(&self, s: usize, off: u32) -> u32 {
        self.seg[s].base.wrapping_add(off)
    }

    fn rdl<B: Bus>(&mut self, b: &mut B, lin: u32, sz: u8) -> R<u32> {
        if self.cr0 & CR0_PG == 0 {
            let a = lin as usize;
            if let Some(s) = b.low_ram().get(a..a + sz as usize) {
                return Ok(match sz {
                    1 => s[0] as u32,
                    2 => u16::from_le_bytes([s[0], s[1]]) as u32,
                    _ => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                });
            }
            return Ok(match sz {
                1 => b.rd8(lin) as u32,
                2 => b.rd16(lin) as u32,
                _ => b.rd32(lin),
            });
        }
        if (lin & 0xfff) + sz as u32 > 0x1000 {
            let mut v = 0u32;
            for i in 0..sz as u32 {
                let p = self.phys(b, lin.wrapping_add(i), false)?;
                v |= (b.rd8(p) as u32) << (8 * i);
            }
            return Ok(v);
        }
        let p = self.phys(b, lin, false)?;
        Ok(match sz {
            1 => b.rd8(p) as u32,
            2 => b.rd16(p) as u32,
            _ => b.rd32(p),
        })
    }

    fn wrl<B: Bus>(&mut self, b: &mut B, lin: u32, sz: u8, v: u32) -> R<()> {
        if self.cr0 & CR0_PG == 0 {
            let a = lin as usize;
            if let Some(s) = b.low_ram_mut().get_mut(a..a + sz as usize) {
                s.copy_from_slice(&v.to_le_bytes()[..sz as usize]);
                return Ok(());
            }
            match sz {
                1 => b.wr8(lin, v as u8),
                2 => b.wr16(lin, v as u16),
                _ => b.wr32(lin, v),
            }
            return Ok(());
        }
        if (lin & 0xfff) + sz as u32 > 0x1000 {
            // Translate every byte first, so a fault leaves memory unchanged.
            let mut ps = [0u32; 4];
            for (i, p) in ps.iter_mut().enumerate().take(sz as usize) {
                *p = self.phys(b, lin.wrapping_add(i as u32), true)?;
            }
            for (i, &p) in ps.iter().enumerate().take(sz as usize) {
                b.wr8(p, (v >> (8 * i)) as u8);
            }
            return Ok(());
        }
        let p = self.phys(b, lin, true)?;
        match sz {
            1 => b.wr8(p, v as u8),
            2 => b.wr16(p, v as u16),
            _ => b.wr32(p, v),
        }
        Ok(())
    }

    #[inline]
    fn rd<B: Bus>(&mut self, b: &mut B, s: usize, off: u32, sz: u8) -> R<u32> {
        let l = self.lin(s, off);
        self.rdl(b, l, sz)
    }
    #[inline]
    fn wr<B: Bus>(&mut self, b: &mut B, s: usize, off: u32, sz: u8, v: u32) -> R<()> {
        let l = self.lin(s, off);
        self.wrl(b, l, sz, v)
    }

    // ---- instruction fetch -----------------------------------------------

    #[inline]
    fn fetch8<B: Bus>(&mut self, b: &mut B) -> R<u8> {
        let l = self.seg[CS].base.wrapping_add(self.ip);
        let v = match b.low_ram().get(l as usize) {
            Some(&v) if self.cr0 & CR0_PG == 0 => v,
            _ => self.rdl(b, l, 1)? as u8,
        };
        self.ip = self.ip.wrapping_add(1);
        if !self.seg[CS].big {
            self.ip &= 0xffff;
        }
        Ok(v)
    }
    fn fetch16<B: Bus>(&mut self, b: &mut B) -> R<u16> {
        let lo = self.fetch8(b)? as u16;
        Ok(lo | (self.fetch8(b)? as u16) << 8)
    }
    fn fetch32<B: Bus>(&mut self, b: &mut B) -> R<u32> {
        let lo = self.fetch16(b)? as u32;
        Ok(lo | (self.fetch16(b)? as u32) << 16)
    }
    /// An immediate of `sz` bytes.
    fn imm<B: Bus>(&mut self, b: &mut B, sz: u8) -> R<u32> {
        match sz {
            1 => Ok(self.fetch8(b)? as u32),
            2 => Ok(self.fetch16(b)? as u32),
            _ => self.fetch32(b),
        }
    }

    // ---- stack -------------------------------------------------------------

    fn sp_mask(&self) -> u32 {
        if self.seg[SS].big {
            0xffff_ffff
        } else {
            0xffff
        }
    }
    fn push<B: Bus>(&mut self, b: &mut B, sz: u8, v: u32) -> R<()> {
        let m = self.sp_mask();
        let sp = self.r[ESP].wrapping_sub(sz as u32) & m;
        self.wr(b, SS, sp, sz, v)?;
        self.r[ESP] = (self.r[ESP] & !m) | sp;
        Ok(())
    }
    fn pop<B: Bus>(&mut self, b: &mut B, sz: u8) -> R<u32> {
        let m = self.sp_mask();
        let sp = self.r[ESP] & m;
        let v = self.rd(b, SS, sp, sz)?;
        self.r[ESP] = (self.r[ESP] & !m) | (sp.wrapping_add(sz as u32) & m);
        Ok(v)
    }
    /// Push a word onto the guest stack (used by the host BIOS and interrupts).
    pub fn push16<B: Bus>(&mut self, b: &mut B, v: u16) {
        let _ = self.push(b, 2, v as u32);
    }

    // ---- ModRM -------------------------------------------------------------

    fn modrm<B: Bus>(&mut self, b: &mut B) -> R<(u8, usize, Rm)> {
        let m = self.fetch8(b)?;
        let md = m >> 6;
        let reg = ((m >> 3) & 7) as usize;
        let rm = (m & 7) as usize;
        if md == 3 {
            return Ok((m, reg, Rm::Reg(rm)));
        }
        let (seg, off) = if self.as32 {
            self.ea32(b, md, rm)?
        } else {
            self.ea16(b, md, rm)?
        };
        Ok((m, reg, Rm::Mem(self.seg_ovr.unwrap_or(seg), off)))
    }

    fn ea16<B: Bus>(&mut self, b: &mut B, md: u8, rm: usize) -> R<(usize, u32)> {
        let r = |c: &Cpu, i: usize| c.r[i] & 0xffff;
        let (mut off, seg) = match rm {
            0 => (r(self, EBX) + r(self, ESI), DS),
            1 => (r(self, EBX) + r(self, EDI), DS),
            2 => (r(self, EBP) + r(self, ESI), SS),
            3 => (r(self, EBP) + r(self, EDI), SS),
            4 => (r(self, ESI), DS),
            5 => (r(self, EDI), DS),
            6 => {
                if md == 0 {
                    (self.fetch16(b)? as u32, DS)
                } else {
                    (r(self, EBP), SS)
                }
            }
            _ => (r(self, EBX), DS),
        };
        match md {
            1 => off = off.wrapping_add(self.fetch8(b)? as i8 as u32),
            2 => off = off.wrapping_add(self.fetch16(b)? as u32),
            _ => {}
        }
        Ok((seg, off & 0xffff))
    }

    fn ea32<B: Bus>(&mut self, b: &mut B, md: u8, rm: usize) -> R<(usize, u32)> {
        let (mut off, mut seg);
        if rm == 4 {
            let sib = self.fetch8(b)?;
            let scale = sib >> 6;
            let idx = ((sib >> 3) & 7) as usize;
            let base = (sib & 7) as usize;
            if base == 5 && md == 0 {
                off = self.fetch32(b)?;
                seg = DS;
            } else {
                off = self.r[base];
                seg = if base == ESP || base == EBP { SS } else { DS };
            }
            if idx != 4 {
                off = off.wrapping_add(self.r[idx] << scale);
            }
        } else if rm == 5 && md == 0 {
            off = self.fetch32(b)?;
            seg = DS;
        } else {
            off = self.r[rm];
            seg = if rm == EBP { SS } else { DS };
        }
        match md {
            1 => off = off.wrapping_add(self.fetch8(b)? as i8 as u32),
            2 => off = off.wrapping_add(self.fetch32(b)?),
            _ => {}
        }
        let _ = &mut seg;
        Ok((seg, off))
    }

    fn rd_rm<B: Bus>(&mut self, b: &mut B, rm: Rm, sz: u8) -> R<u32> {
        match rm {
            Rm::Reg(i) => Ok(self.getr(i, sz)),
            Rm::Mem(s, o) => self.rd(b, s, o, sz),
        }
    }
    fn wr_rm<B: Bus>(&mut self, b: &mut B, rm: Rm, sz: u8, v: u32) -> R<()> {
        match rm {
            Rm::Reg(i) => {
                self.setr(i, sz, v);
                Ok(())
            }
            Rm::Mem(s, o) => self.wr(b, s, o, sz, v),
        }
    }

    // ---- flags -------------------------------------------------------------

    #[inline]
    fn setf(&mut self, f: u32, on: bool) {
        if on {
            self.flags |= f
        } else {
            self.flags &= !f
        }
    }
    #[inline]
    fn cf(&self) -> bool {
        self.flags & fl::CF != 0
    }

    fn szp(&mut self, v: u32, sz: u8) {
        let v = mask(v, sz);
        self.setf(fl::ZF, v == 0);
        self.setf(fl::SF, v & sign(sz) != 0);
        self.setf(fl::PF, (v as u8).count_ones().is_multiple_of(2));
    }

    /// The eight two-operand ALU operations, `op` in encoding order.
    fn alu(&mut self, op: usize, a: u32, b: u32, sz: u8) -> u32 {
        let m = mask(0xffff_ffff, sz);
        let s = sign(sz);
        let (a, b) = (a & m, b & m);
        let r;
        match op {
            0 | 2 => {
                let c = if op == 2 && self.cf() { 1 } else { 0 };
                let full = a as u64 + b as u64 + c as u64;
                r = (full as u32) & m;
                self.setf(fl::CF, full > m as u64);
                self.setf(fl::OF, (a ^ r) & (b ^ r) & s != 0);
                self.setf(fl::AF, (a ^ b ^ r) & 0x10 != 0);
            }
            3 | 5 | 7 => {
                let c = if op == 3 && self.cf() { 1 } else { 0 };
                r = a.wrapping_sub(b).wrapping_sub(c) & m;
                self.setf(fl::CF, (a as u64) < b as u64 + c as u64);
                self.setf(fl::OF, (a ^ b) & (a ^ r) & s != 0);
                self.setf(fl::AF, (a ^ b ^ r) & 0x10 != 0);
            }
            1 | 4 | 6 => {
                r = match op {
                    1 => a | b,
                    4 => a & b,
                    _ => a ^ b,
                };
                self.flags &= !(fl::CF | fl::OF | fl::AF);
            }
            _ => unreachable!(),
        }
        self.szp(r, sz);
        r
    }

    fn incdec(&mut self, v: u32, sz: u8, dec: bool) -> u32 {
        let cf = self.cf();
        let r = if dec {
            self.alu(5, v, 1, sz)
        } else {
            self.alu(0, v, 1, sz)
        };
        self.setf(fl::CF, cf);
        r
    }

    /// The rotate and shift group, `op` in encoding order.
    fn shift(&mut self, op: usize, v: u32, cnt: u32, sz: u8) -> u32 {
        let bits = sz as u32 * 8;
        let m = mask(0xffff_ffff, sz);
        let v = v & m;
        let cnt = cnt & 0x1f;
        if cnt == 0 {
            return v;
        }
        let s = sign(sz);
        let r;
        match op {
            0 => {
                // ROL
                let c = cnt % bits;
                r = if c == 0 {
                    v
                } else {
                    ((v << c) | (v >> (bits - c))) & m
                };
                self.setf(fl::CF, r & 1 != 0);
                self.setf(fl::OF, ((r & s != 0) as u32 ^ (r & 1)) != 0);
                return r;
            }
            1 => {
                // ROR
                let c = cnt % bits;
                r = if c == 0 {
                    v
                } else {
                    ((v >> c) | (v << (bits - c))) & m
                };
                self.setf(fl::CF, r & s != 0);
                self.setf(fl::OF, ((r ^ (r << 1)) & s) != 0);
                return r;
            }
            2 => {
                // RCL
                let c = cnt % (bits + 1);
                let mut x = v as u64 | (self.cf() as u64) << bits;
                for _ in 0..c {
                    x = ((x << 1) | (x >> bits)) & ((1u64 << (bits + 1)) - 1);
                }
                r = (x as u32) & m;
                self.setf(fl::CF, (x >> bits) & 1 != 0);
                self.setf(fl::OF, (r & s != 0) ^ self.cf());
                return r;
            }
            3 => {
                // RCR
                let c = cnt % (bits + 1);
                let mut x = v as u64 | (self.cf() as u64) << bits;
                for _ in 0..c {
                    x = ((x >> 1) | ((x & 1) << bits)) & ((1u64 << (bits + 1)) - 1);
                }
                r = (x as u32) & m;
                self.setf(fl::CF, (x >> bits) & 1 != 0);
                self.setf(fl::OF, ((r ^ (r << 1)) & s) != 0);
                return r;
            }
            4 | 6 => {
                // SHL / SAL
                let full = (v as u64) << cnt;
                r = (full as u32) & m;
                self.setf(fl::CF, cnt <= bits && (full >> bits) & 1 != 0);
                self.setf(fl::OF, (r & s != 0) ^ self.cf());
            }
            5 => {
                // SHR
                r = if cnt >= 32 { 0 } else { v >> cnt };
                self.setf(fl::CF, cnt <= bits && (v >> (cnt - 1)) & 1 != 0);
                self.setf(fl::OF, v & s != 0);
            }
            _ => {
                // SAR
                let sv = sext(v, sz) as i32;
                r = ((sv >> cnt.min(31)) as u32) & m;
                self.setf(fl::CF, (sv >> (cnt - 1).min(31)) & 1 != 0);
                self.setf(fl::OF, false);
            }
        }
        self.szp(r, sz);
        self.flags &= !fl::AF;
        r
    }

    fn cond(&self, cc: u8) -> bool {
        let f = self.flags;
        let c = f & fl::CF != 0;
        let z = f & fl::ZF != 0;
        let s = f & fl::SF != 0;
        let o = f & fl::OF != 0;
        let p = f & fl::PF != 0;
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

    /// The flags `POPF`/`IRET` may change at this privilege.
    fn write_flags(&mut self, v: u32, sz: u8) {
        let mut keep = fl::VM | 0x2;
        if self.pmode() && self.cpl() > 0 {
            keep |= fl::IOPL;
            if self.cpl() as u32 > (self.flags & fl::IOPL) >> 12 {
                keep |= fl::IF;
            }
        }
        let writable = if sz == 2 { 0xffff } else { 0x003f_7fd5 | 0x2a };
        let v = (v & writable & !keep) | (self.flags & keep & writable) | (self.flags & !writable);
        self.flags = (v & 0x003f_7fd5) | 2;
    }

    // ---- segments ----------------------------------------------------------

    /// Load a segment register: real mode by selector, protected mode by descriptor.
    fn load_seg<B: Bus>(&mut self, b: &mut B, s: usize, sel: u16) -> R<()> {
        if !self.pmode() || self.flags & fl::VM != 0 {
            self.seg[s].sel = sel;
            self.seg[s].base = (sel as u32) << 4;
            if s == CS || self.flags & fl::VM != 0 {
                self.seg[s].limit = 0xffff;
                self.seg[s].big = false;
            }
            return Ok(());
        }
        if sel & !3 == 0 {
            if s == SS || s == CS {
                return Err(gp(0));
            }
            self.seg[s] = Seg {
                sel,
                base: 0,
                limit: 0,
                big: false,
            };
            return Ok(());
        }
        let d = self.descriptor(b, sel)?;
        let access = (d >> 40) as u8;
        if access & 0x80 == 0 {
            return Err(fault_code(if s == SS { 12 } else { 11 }, sel & !3));
        }
        self.seg[s] = desc_seg(sel, d);
        Ok(())
    }

    fn descriptor<B: Bus>(&mut self, b: &mut B, sel: u16) -> R<u64> {
        if sel & 4 != 0 {
            // No LDT support yet.
            return Err(gp(sel & !3));
        }
        let idx = (sel & !7) as u32;
        if idx + 7 > self.gdtr.1 as u32 {
            return Err(gp(sel & !3));
        }
        let a = self.gdtr.0.wrapping_add(idx);
        let lo = self.rdl(b, a, 4)? as u64;
        let hi = self.rdl(b, a.wrapping_add(4), 4)? as u64;
        Ok(lo | hi << 32)
    }

    fn far_jump<B: Bus>(&mut self, b: &mut B, sel: u16, off: u32) -> R<()> {
        self.load_seg(b, CS, sel)?;
        self.ip = if self.seg[CS].big { off } else { off & 0xffff };
        Ok(())
    }

    // ---- interrupts ----------------------------------------------------------

    /// Deliver interrupt `vector` (a fault, `INT n`, or an external interrupt).
    pub fn interrupt<B: Bus>(&mut self, b: &mut B, vector: u8, code: Option<u16>) -> R<()> {
        self.halted = false;
        if !self.pmode() {
            let a = vector as u32 * 4;
            let off = b.rd16(a);
            let sel = b.rd16(a + 2);
            self.push(b, 2, self.flags & 0xffff)?;
            self.push(b, 2, self.seg[CS].sel as u32)?;
            self.push(b, 2, self.ip & 0xffff)?;
            self.flags &= !(fl::IF | fl::TF | fl::AC);
            self.set_seg_real(CS, sel);
            self.ip = off as u32;
            return Ok(());
        }
        // Protected mode: an interrupt or trap gate at the same privilege.
        let idx = vector as u32 * 8;
        if idx + 7 > self.idtr.1 as u32 {
            return Err(gp(idx as u16 + 2));
        }
        let a = self.idtr.0.wrapping_add(idx);
        let lo = self.rdl(b, a, 4)?;
        let hi = self.rdl(b, a.wrapping_add(4), 4)?;
        let kind = (hi >> 8) & 0x1f;
        if hi & 0x8000 == 0 {
            return Err(fault_code(11, idx as u16 + 2));
        }
        let sel = (lo >> 16) as u16;
        let off = (hi & 0xffff_0000) | (lo & 0xffff);
        let gate32 = kind & 8 != 0;
        let sz = if gate32 { 4 } else { 2 };
        let d = self.descriptor(b, sel)?;
        let target = desc_seg(sel, d);
        let target_dpl = ((d >> 45) & 3) as u8;
        if target_dpl < self.cpl() {
            // A privilege change needs the TSS stack: not yet modelled.
            return Err(gp(sel & !3));
        }
        self.push(b, sz, self.flags)?;
        self.push(b, sz, self.seg[CS].sel as u32)?;
        self.push(b, sz, self.ip)?;
        if let Some(c) = code {
            self.push(b, sz, c as u32)?;
        }
        if kind & 1 == 0 {
            self.flags &= !fl::IF;
        }
        self.flags &= !(fl::TF | fl::NT | fl::RF);
        self.seg[CS] = Seg {
            sel: (sel & !3) | self.cpl() as u16,
            ..target
        };
        self.ip = if gate32 { off } else { off & 0xffff };
        Ok(())
    }

    fn deliver_fault<B: Bus>(&mut self, b: &mut B, f: Fault) -> Option<Stop> {
        self.ip = self.start_ip;
        self.last_fault = Some((f.vector, self.seg[CS].sel, self.start_ip));
        self.faults += 1;
        if self.interrupt(b, f.vector, f.code).is_err() {
            // Double fault, and if that fails too, a triple fault.
            if self.interrupt(b, 8, Some(0)).is_err() {
                return Some(Stop::TripleFault);
            }
        }
        None
    }

    /// Run until `budget` instructions retire, the processor halts, or it
    /// triple-faults. `pending` is asked before each instruction whether an
    /// external interrupt is ready, and returns its vector when `IF` is set.
    pub fn run<B: Bus, P: FnMut(&mut B) -> Option<u8>>(
        &mut self,
        b: &mut B,
        budget: u64,
        mut pending: P,
    ) -> Stop {
        let end = self.insns + budget;
        while self.insns < end {
            if self.flags & fl::IF != 0 && !self.inhibit {
                if let Some(v) = pending(b) {
                    self.start_ip = self.ip;
                    if let Err(f) = self.interrupt(b, v, None) {
                        if let Some(s) = self.deliver_fault(b, f) {
                            return s;
                        }
                    }
                }
            }
            if self.halted {
                return Stop::Halted;
            }
            self.inhibit = false;
            if let Err(f) = self.step(b) {
                if let Some(s) = self.deliver_fault(b, f) {
                    return s;
                }
            }
            self.insns += 1;
        }
        Stop::Budget
    }

    // ---- execution -----------------------------------------------------------

    /// Decode and execute one instruction.
    pub fn step<B: Bus>(&mut self, b: &mut B) -> R<()> {
        self.start_ip = self.ip;
        let big = self.seg[CS].big;
        self.os32 = big;
        self.as32 = big;
        self.seg_ovr = None;
        self.rep = 0;
        let mut op;
        loop {
            op = self.fetch8(b)?;
            match op {
                0x26 => self.seg_ovr = Some(ES),
                0x2e => self.seg_ovr = Some(CS),
                0x36 => self.seg_ovr = Some(SS),
                0x3e => self.seg_ovr = Some(DS),
                0x64 => self.seg_ovr = Some(FS),
                0x65 => self.seg_ovr = Some(GS),
                0x66 => self.os32 = !big,
                0x67 => self.as32 = !big,
                0xf0 => {}
                0xf2 | 0xf3 => self.rep = op,
                _ => break,
            }
        }
        self.exec(b, op)
    }

    fn exec<B: Bus>(&mut self, b: &mut B, op: u8) -> R<()> {
        let osz = self.opsz();
        match op {
            // ALU r/m,r ; r,r/m ; acc,imm
            0x00..=0x3f if op & 7 < 6 => {
                let alu = (op >> 3) as usize;
                let sz = if op & 1 == 0 { 1 } else { osz };
                match op & 7 {
                    0 | 1 => {
                        let (_, reg, rm) = self.modrm(b)?;
                        let a = self.rd_rm(b, rm, sz)?;
                        let r = self.alu(alu, a, self.getr(reg, sz), sz);
                        if alu != 7 {
                            self.wr_rm(b, rm, sz, r)?;
                        }
                    }
                    2 | 3 => {
                        let (_, reg, rm) = self.modrm(b)?;
                        let v = self.rd_rm(b, rm, sz)?;
                        let r = self.alu(alu, self.getr(reg, sz), v, sz);
                        if alu != 7 {
                            self.setr(reg, sz, r);
                        }
                    }
                    _ => {
                        let v = self.imm(b, sz)?;
                        let r = self.alu(alu, self.getr(EAX, sz), v, sz);
                        if alu != 7 {
                            self.setr(EAX, sz, r);
                        }
                    }
                }
            }
            0x06 | 0x0e | 0x16 | 0x1e => {
                let s = (op >> 3) as usize;
                self.push(b, osz, self.seg[s].sel as u32)?;
            }
            0x07 | 0x17 | 0x1f => {
                let s = (op >> 3) as usize;
                let v = self.pop(b, osz)? as u16;
                self.load_seg(b, s, v)?;
                if s == SS {
                    self.inhibit = true;
                }
            }
            0x0f => return self.exec0f(b),
            0x27 | 0x2f => self.daa_das(op == 0x2f),
            0x37 | 0x3f => self.aaa_aas(op == 0x3f),
            0x40..=0x47 => {
                let i = (op & 7) as usize;
                let r = self.incdec(self.getr(i, osz), osz, false);
                self.setr(i, osz, r);
            }
            0x48..=0x4f => {
                let i = (op & 7) as usize;
                let r = self.incdec(self.getr(i, osz), osz, true);
                self.setr(i, osz, r);
            }
            0x50..=0x57 => {
                let v = self.getr((op & 7) as usize, osz);
                self.push(b, osz, v)?;
            }
            0x58..=0x5f => {
                let v = self.pop(b, osz)?;
                self.setr((op & 7) as usize, osz, v);
            }
            0x60 => {
                let sp = self.getr(ESP, osz);
                for i in 0..8 {
                    let v = if i == ESP { sp } else { self.getr(i, osz) };
                    self.push(b, osz, v)?;
                }
            }
            0x61 => {
                for i in (0..8).rev() {
                    let v = self.pop(b, osz)?;
                    if i != ESP {
                        self.setr(i, osz, v);
                    }
                }
            }
            0x62 => {
                // BOUND
                let (_, reg, rm) = self.modrm(b)?;
                let Rm::Mem(s, o) = rm else { return Err(UD) };
                let lo = sext(self.rd(b, s, o, osz)?, osz) as i32;
                let hi = sext(self.rd(b, s, o.wrapping_add(osz as u32), osz)?, osz) as i32;
                let v = sext(self.getr(reg, osz), osz) as i32;
                if v < lo || v > hi {
                    return Err(fault(5));
                }
            }
            0x63 => return Err(UD), // ARPL: protected mode only, not modelled
            0x68 => {
                let v = self.imm(b, osz)?;
                self.push(b, osz, v)?;
            }
            0x6a => {
                let v = self.fetch8(b)? as i8 as u32;
                self.push(b, osz, v)?;
            }
            0x69 | 0x6b => {
                let (_, reg, rm) = self.modrm(b)?;
                let a = self.rd_rm(b, rm, osz)?;
                let c = if op == 0x6b {
                    self.fetch8(b)? as i8 as u32
                } else {
                    self.imm(b, osz)?
                };
                let r = self.imul2(a, c, osz);
                self.setr(reg, osz, r);
            }
            0x6c..=0x6f => self.string_io(b, op)?,
            0x70..=0x7f => {
                let d = self.fetch8(b)? as i8 as u32;
                if self.cond(op & 0xf) {
                    self.jump_rel(d);
                }
            }
            0x80..=0x83 => {
                let sz = if op == 0x80 || op == 0x82 { 1 } else { osz };
                let (_, reg, rm) = self.modrm(b)?;
                let a = self.rd_rm(b, rm, sz)?;
                let v = if op == 0x83 {
                    self.fetch8(b)? as i8 as u32
                } else {
                    self.imm(b, sz)?
                };
                let r = self.alu(reg, a, v, sz);
                if reg != 7 {
                    self.wr_rm(b, rm, sz, r)?;
                }
            }
            0x84 | 0x85 => {
                let sz = if op == 0x84 { 1 } else { osz };
                let (_, reg, rm) = self.modrm(b)?;
                let a = self.rd_rm(b, rm, sz)?;
                self.alu(4, a, self.getr(reg, sz), sz);
            }
            0x86 | 0x87 => {
                let sz = if op == 0x86 { 1 } else { osz };
                let (_, reg, rm) = self.modrm(b)?;
                let a = self.rd_rm(b, rm, sz)?;
                let r = self.getr(reg, sz);
                self.wr_rm(b, rm, sz, r)?;
                self.setr(reg, sz, a);
            }
            0x88..=0x8b => {
                let sz = if op & 1 == 0 { 1 } else { osz };
                let (_, reg, rm) = self.modrm(b)?;
                if op & 2 == 0 {
                    let v = self.getr(reg, sz);
                    self.wr_rm(b, rm, sz, v)?;
                } else {
                    let v = self.rd_rm(b, rm, sz)?;
                    self.setr(reg, sz, v);
                }
            }
            0x8c => {
                let (_, reg, rm) = self.modrm(b)?;
                if reg > 5 {
                    return Err(UD);
                }
                let v = self.seg[reg].sel as u32;
                let sz = if matches!(rm, Rm::Reg(_)) { osz } else { 2 };
                self.wr_rm(b, rm, sz, v)?;
            }
            0x8d => {
                let (_, reg, rm) = self.modrm(b)?;
                let Rm::Mem(_, o) = rm else { return Err(UD) };
                self.setr(reg, osz, o);
            }
            0x8e => {
                let (_, reg, rm) = self.modrm(b)?;
                if reg > 5 || reg == CS {
                    return Err(UD);
                }
                let v = self.rd_rm(b, rm, 2)? as u16;
                self.load_seg(b, reg, v)?;
                if reg == SS {
                    self.inhibit = true;
                }
            }
            0x8f => {
                let v = self.pop(b, osz)?;
                let (_, _, rm) = self.modrm(b)?;
                self.wr_rm(b, rm, osz, v)?;
            }
            0x90 => {
                if self.rep == 0xf3 {
                    // PAUSE
                }
            }
            0x91..=0x97 => {
                let i = (op & 7) as usize;
                let a = self.getr(EAX, osz);
                let v = self.getr(i, osz);
                self.setr(EAX, osz, v);
                self.setr(i, osz, a);
            }
            0x98 => {
                if osz == 4 {
                    self.r[EAX] = self.r[EAX] as u16 as i16 as i32 as u32;
                } else {
                    let v = self.r[EAX] as u8 as i8 as i16 as u16;
                    self.set_r16(EAX, v);
                }
            }
            0x99 => {
                if osz == 4 {
                    self.r[EDX] = if self.r[EAX] & 0x8000_0000 != 0 {
                        0xffff_ffff
                    } else {
                        0
                    };
                } else {
                    let v = if self.r[EAX] & 0x8000 != 0 { 0xffff } else { 0 };
                    self.set_r16(EDX, v);
                }
            }
            0x9a => {
                let off = self.imm(b, osz)?;
                let sel = self.fetch16(b)?;
                self.push(b, osz, self.seg[CS].sel as u32)?;
                self.push(b, osz, self.ip)?;
                self.far_jump(b, sel, off)?;
            }
            0x9b => {} // WAIT
            0x9c => {
                let v = self.flags & !(fl::VM | fl::RF);
                self.push(b, osz, v)?;
            }
            0x9d => {
                let v = self.pop(b, osz)?;
                self.write_flags(v, osz);
            }
            0x9e => {
                let ah = self.get8(4) as u32;
                self.flags = (self.flags & !0xd5) | (ah & 0xd5) | 2;
            }
            0x9f => {
                let v = (self.flags & 0xd7) as u8 | 2;
                self.set8(4, v);
            }
            0xa0..=0xa3 => {
                let sz = if op & 1 == 0 { 1 } else { osz };
                let off = if self.as32 {
                    self.fetch32(b)?
                } else {
                    self.fetch16(b)? as u32
                };
                let s = self.seg_ovr.unwrap_or(DS);
                if op & 2 == 0 {
                    let v = self.rd(b, s, off, sz)?;
                    self.setr(EAX, sz, v);
                } else {
                    let v = self.getr(EAX, sz);
                    self.wr(b, s, off, sz, v)?;
                }
            }
            0xa4..=0xa7 | 0xaa..=0xaf => self.string(b, op)?,
            0xa8 => {
                let v = self.fetch8(b)? as u32;
                self.alu(4, self.getr(EAX, 1), v, 1);
            }
            0xa9 => {
                let v = self.imm(b, osz)?;
                self.alu(4, self.getr(EAX, osz), v, osz);
            }
            0xb0..=0xb7 => {
                let v = self.fetch8(b)?;
                self.set8((op & 7) as usize, v);
            }
            0xb8..=0xbf => {
                let v = self.imm(b, osz)?;
                self.setr((op & 7) as usize, osz, v);
            }
            0xc0 | 0xc1 | 0xd0..=0xd3 => {
                let sz = if op & 1 == 0 { 1 } else { osz };
                let (_, reg, rm) = self.modrm(b)?;
                let v = self.rd_rm(b, rm, sz)?;
                let cnt = match op {
                    0xc0 | 0xc1 => self.fetch8(b)? as u32,
                    0xd0 | 0xd1 => 1,
                    _ => self.get8(1) as u32,
                };
                let r = self.shift(reg, v, cnt, sz);
                self.wr_rm(b, rm, sz, r)?;
            }
            0xc2 | 0xc3 => {
                let n = if op == 0xc2 {
                    self.fetch16(b)? as u32
                } else {
                    0
                };
                let ip = self.pop(b, osz)?;
                self.ip = if osz == 2 { ip & 0xffff } else { ip };
                self.adjust_sp(n);
            }
            0xc4 | 0xc5 => {
                let (_, reg, rm) = self.modrm(b)?;
                let Rm::Mem(s, o) = rm else { return Err(UD) };
                let off = self.rd(b, s, o, osz)?;
                let sel = self.rd(b, s, o.wrapping_add(osz as u32), 2)? as u16;
                self.load_seg(b, if op == 0xc4 { ES } else { DS }, sel)?;
                self.setr(reg, osz, off);
            }
            0xc6 | 0xc7 => {
                let sz = if op == 0xc6 { 1 } else { osz };
                let (_, _, rm) = self.modrm(b)?;
                let v = self.imm(b, sz)?;
                self.wr_rm(b, rm, sz, v)?;
            }
            0xc8 => {
                let size = self.fetch16(b)? as u32;
                let level = (self.fetch8(b)? & 31) as u32;
                let bp = self.getr(EBP, osz);
                self.push(b, osz, bp)?;
                let frame = self.getr(ESP, if self.seg[SS].big { 4 } else { 2 });
                let mut bpv = bp;
                for _ in 1..level {
                    bpv = bpv.wrapping_sub(osz as u32);
                    let v = self.rd(b, SS, bpv & self.sp_mask(), osz)?;
                    self.push(b, osz, v)?;
                }
                if level > 0 {
                    self.push(b, osz, frame)?;
                }
                self.setr(EBP, osz, frame);
                self.adjust_sp(0u32.wrapping_sub(size));
            }
            0xc9 => {
                let m = self.sp_mask();
                self.r[ESP] = (self.r[ESP] & !m) | (self.r[EBP] & m);
                let v = self.pop(b, osz)?;
                self.setr(EBP, osz, v);
            }
            0xca | 0xcb => {
                let n = if op == 0xca {
                    self.fetch16(b)? as u32
                } else {
                    0
                };
                let ip = self.pop(b, osz)?;
                let cs = self.pop(b, osz)? as u16;
                self.far_jump(b, cs, ip)?;
                self.adjust_sp(n);
            }
            0xcc => self.interrupt(b, 3, None)?,
            0xcd => {
                let v = self.fetch8(b)?;
                self.interrupt(b, v, None)?;
            }
            0xce => {
                if self.flags & fl::OF != 0 {
                    self.interrupt(b, 4, None)?;
                }
            }
            0xcf => {
                let ip = self.pop(b, osz)?;
                let cs = self.pop(b, osz)? as u16;
                let f = self.pop(b, osz)?;
                self.far_jump(b, cs, ip)?;
                self.write_flags(f, osz);
            }
            0xd4 => {
                let base = self.fetch8(b)?;
                if base == 0 {
                    return Err(DE);
                }
                let al = self.get8(0);
                self.set8(4, al / base);
                self.set8(0, al % base);
                self.szp(self.get8(0) as u32, 1);
            }
            0xd5 => {
                let base = self.fetch8(b)?;
                let v = self.get8(0).wrapping_add(self.get8(4).wrapping_mul(base));
                self.set_r16(EAX, v as u16);
                self.szp(v as u32, 1);
            }
            0xd6 => {
                let v = if self.cf() { 0xff } else { 0 };
                self.set8(0, v);
            }
            0xd7 => {
                let base = if self.as32 {
                    self.r[EBX]
                } else {
                    self.r[EBX] & 0xffff
                };
                let off = base.wrapping_add(self.get8(0) as u32);
                let off = if self.as32 { off } else { off & 0xffff };
                let v = self.rd(b, self.seg_ovr.unwrap_or(DS), off, 1)? as u8;
                self.set8(0, v);
            }
            0xd8..=0xdf => self.fpu_absent(b, op)?,
            0xe0..=0xe3 => {
                let d = self.fetch8(b)? as i8 as u32;
                let csz = if self.as32 { 4 } else { 2 };
                let take = if op == 0xe3 {
                    self.getr(ECX, csz) == 0
                } else {
                    let c = self.getr(ECX, csz).wrapping_sub(1);
                    self.setr(ECX, csz, c);
                    let c = mask(c, csz) != 0;
                    let z = self.flags & fl::ZF != 0;
                    match op {
                        0xe0 => c && !z,
                        0xe1 => c && z,
                        _ => c,
                    }
                };
                if take {
                    self.jump_rel(d);
                }
            }
            0xe4..=0xe7 | 0xec..=0xef => {
                let sz = if op & 1 == 0 { 1 } else { osz };
                let port = if op < 0xe8 {
                    self.fetch8(b)? as u16
                } else {
                    self.r[EDX] as u16
                };
                if op & 2 == 0 {
                    let v = b.io_in(port, sz);
                    self.setr(EAX, sz, v);
                } else {
                    b.io_out(port, sz, self.getr(EAX, sz));
                }
            }
            0xe8 => {
                let d = self.imm(b, osz)?;
                let d = if osz == 2 { d as u16 as i16 as u32 } else { d };
                self.push(b, osz, self.ip)?;
                self.jump_rel(d);
            }
            0xe9 => {
                let d = self.imm(b, osz)?;
                let d = if osz == 2 { d as u16 as i16 as u32 } else { d };
                self.jump_rel(d);
            }
            0xea => {
                let off = self.imm(b, osz)?;
                let sel = self.fetch16(b)?;
                self.far_jump(b, sel, off)?;
            }
            0xeb => {
                let d = self.fetch8(b)? as i8 as u32;
                self.jump_rel(d);
            }
            0xf4 => {
                if self.cpl() != 0 {
                    return Err(gp(0));
                }
                self.halted = true;
            }
            0xf5 => self.flags ^= fl::CF,
            0xf6 | 0xf7 => {
                let sz = if op == 0xf6 { 1 } else { osz };
                let (_, reg, rm) = self.modrm(b)?;
                let v = self.rd_rm(b, rm, sz)?;
                match reg {
                    0 | 1 => {
                        let i = self.imm(b, sz)?;
                        self.alu(4, v, i, sz);
                    }
                    2 => self.wr_rm(b, rm, sz, !v)?,
                    3 => {
                        let r = self.alu(5, 0, v, sz);
                        self.wr_rm(b, rm, sz, r)?;
                    }
                    4 => self.mul(v, sz),
                    5 => self.imul1(v, sz),
                    6 => self.div(v, sz)?,
                    _ => self.idiv(v, sz)?,
                }
            }
            0xf8 => self.flags &= !fl::CF,
            0xf9 => self.flags |= fl::CF,
            0xfa => {
                self.check_iopl()?;
                self.flags &= !fl::IF;
            }
            0xfb => {
                self.check_iopl()?;
                if self.flags & fl::IF == 0 {
                    self.inhibit = true;
                }
                self.flags |= fl::IF;
            }
            0xfc => self.flags &= !fl::DF,
            0xfd => self.flags |= fl::DF,
            0xfe => {
                let (_, reg, rm) = self.modrm(b)?;
                let v = self.rd_rm(b, rm, 1)?;
                let r = match reg {
                    0 => self.incdec(v, 1, false),
                    1 => self.incdec(v, 1, true),
                    _ => return Err(UD),
                };
                self.wr_rm(b, rm, 1, r)?;
            }
            0xff => {
                let (_, reg, rm) = self.modrm(b)?;
                match reg {
                    0 | 1 => {
                        let v = self.rd_rm(b, rm, osz)?;
                        let r = self.incdec(v, osz, reg == 1);
                        self.wr_rm(b, rm, osz, r)?;
                    }
                    2 => {
                        let t = self.rd_rm(b, rm, osz)?;
                        self.push(b, osz, self.ip)?;
                        self.ip = t;
                    }
                    3 | 5 => {
                        let Rm::Mem(s, o) = rm else { return Err(UD) };
                        let off = self.rd(b, s, o, osz)?;
                        let sel = self.rd(b, s, o.wrapping_add(osz as u32), 2)? as u16;
                        if reg == 3 {
                            self.push(b, osz, self.seg[CS].sel as u32)?;
                            self.push(b, osz, self.ip)?;
                        }
                        self.far_jump(b, sel, off)?;
                    }
                    4 => self.ip = self.rd_rm(b, rm, osz)?,
                    6 => {
                        let v = self.rd_rm(b, rm, osz)?;
                        self.push(b, osz, v)?;
                    }
                    _ => return Err(UD),
                }
            }
            _ => return Err(UD),
        }
        Ok(())
    }

    fn check_iopl(&self) -> R<()> {
        if self.pmode() && self.cpl() as u32 > (self.flags & fl::IOPL) >> 12 {
            return Err(gp(0));
        }
        Ok(())
    }

    fn adjust_sp(&mut self, n: u32) {
        let m = self.sp_mask();
        self.r[ESP] = (self.r[ESP] & !m) | (self.r[ESP].wrapping_add(n) & m);
    }

    fn jump_rel(&mut self, d: u32) {
        self.ip = self.ip.wrapping_add(d);
        if !self.os32 {
            self.ip &= 0xffff;
        }
    }

    fn exec0f<B: Bus>(&mut self, b: &mut B) -> R<()> {
        let osz = self.opsz();
        let op = self.fetch8(b)?;
        match op {
            0x00 => {
                let (_, reg, rm) = self.modrm(b)?;
                match reg {
                    0 | 1 => self.wr_rm(b, rm, 2, 0)?, // SLDT / STR: none loaded
                    2 | 3 => {
                        let _ = self.rd_rm(b, rm, 2)?; // LLDT / LTR: accepted, not modelled
                    }
                    4 | 5 => {
                        let _ = self.rd_rm(b, rm, 2)?; // VERR / VERW
                        self.flags &= !fl::ZF;
                    }
                    _ => return Err(UD),
                }
            }
            0x01 => {
                let (_, reg, rm) = self.modrm(b)?;
                match reg {
                    0 | 1 => {
                        let Rm::Mem(s, o) = rm else { return Err(UD) };
                        let (base, lim) = if reg == 0 { self.gdtr } else { self.idtr };
                        self.wr(b, s, o, 2, lim as u32)?;
                        self.wr(b, s, o.wrapping_add(2), 4, base)?;
                    }
                    2 | 3 => {
                        let Rm::Mem(s, o) = rm else { return Err(UD) };
                        let lim = self.rd(b, s, o, 2)? as u16;
                        let mut base = self.rd(b, s, o.wrapping_add(2), 4)?;
                        if !self.os32 {
                            base &= 0x00ff_ffff;
                        }
                        if reg == 2 {
                            self.gdtr = (base, lim)
                        } else {
                            self.idtr = (base, lim)
                        }
                    }
                    4 => self.wr_rm(b, rm, 2, self.cr0 & 0xffff)?,
                    6 => {
                        let v = self.rd_rm(b, rm, 2)?;
                        // LMSW can set PE but never clear it.
                        self.cr0 = (self.cr0 & !0xe) | (v & 0xf) | (self.cr0 & 1);
                    }
                    7 => {} // INVLPG: no TLB yet
                    _ => return Err(UD),
                }
            }
            0x06 => self.cr0 &= !8, // CLTS
            0x08 | 0x09 => {}       // INVD / WBINVD
            0x0b | 0xff => {
                // UD2, or the host BIOS trap `0F FF nn`.
                if op == 0xff && !self.pmode() && self.seg[CS].sel == 0xf000 {
                    let f = self.fetch8(b)?;
                    b.bios(self, f);
                    return Ok(());
                }
                return Err(UD);
            }
            0x20 | 0x22 => {
                let m = self.fetch8(b)?;
                let cr = ((m >> 3) & 7) as usize;
                let r = (m & 7) as usize;
                if op == 0x20 {
                    self.r[r] = match cr {
                        0 => self.cr0,
                        2 => self.cr2,
                        3 => self.cr3,
                        4 => self.cr4,
                        _ => return Err(UD),
                    };
                } else {
                    let v = self.r[r];
                    match cr {
                        0 => self.cr0 = v | 0x10,
                        2 => self.cr2 = v,
                        3 => self.cr3 = v,
                        4 => self.cr4 = v,
                        _ => return Err(UD),
                    }
                }
            }
            0x21 | 0x23 => {
                // MOV to/from debug registers: accepted, read as zero.
                let m = self.fetch8(b)?;
                if op == 0x21 {
                    self.r[(m & 7) as usize] = 0;
                }
            }
            0x31 => {
                // RDTSC: the retired-instruction count, deterministic.
                self.r[EAX] = self.insns as u32;
                self.r[EDX] = (self.insns >> 32) as u32;
            }
            0x80..=0x8f => {
                let d = self.imm(b, osz)?;
                let d = if osz == 2 { d as u16 as i16 as u32 } else { d };
                if self.cond(op & 0xf) {
                    self.jump_rel(d);
                }
            }
            0x90..=0x9f => {
                let (_, _, rm) = self.modrm(b)?;
                let v = self.cond(op & 0xf) as u32;
                self.wr_rm(b, rm, 1, v)?;
            }
            0xa0 | 0xa8 => {
                let s = if op == 0xa0 { FS } else { GS };
                self.push(b, osz, self.seg[s].sel as u32)?;
            }
            0xa1 | 0xa9 => {
                let s = if op == 0xa1 { FS } else { GS };
                let v = self.pop(b, osz)? as u16;
                self.load_seg(b, s, v)?;
            }
            0xa2 => self.cpuid(),
            0xa3 | 0xab | 0xb3 | 0xbb => {
                let (_, reg, rm) = self.modrm(b)?;
                let bit = self.getr(reg, osz);
                self.bit_op(b, rm, bit, (op >> 3) & 3, true)?;
            }
            0xba => {
                let (_, reg, rm) = self.modrm(b)?;
                let bit = self.fetch8(b)? as u32;
                if reg < 4 {
                    return Err(UD);
                }
                self.bit_op(b, rm, bit, (reg & 3) as u8, false)?;
            }
            0xa4 | 0xa5 | 0xac | 0xad => {
                let (_, reg, rm) = self.modrm(b)?;
                let cnt = if op & 1 == 0 {
                    self.fetch8(b)? as u32
                } else {
                    self.get8(1) as u32
                } & 31;
                let d = self.rd_rm(b, rm, osz)?;
                let s = self.getr(reg, osz);
                if cnt != 0 {
                    let bits = osz as u32 * 8;
                    let r = if op < 0xa8 {
                        let wide = ((d as u128) << bits | s as u128) << cnt;
                        self.setf(fl::CF, (wide >> (2 * bits)) & 1 != 0);
                        (wide >> bits) as u32
                    } else {
                        let wide = (s as u64) << bits | d as u64;
                        self.setf(fl::CF, (wide >> (cnt - 1)) & 1 != 0);
                        (wide >> cnt) as u32
                    };
                    let r = mask(r, osz);
                    self.setf(fl::OF, (r ^ d) & sign(osz) != 0);
                    self.szp(r, osz);
                    self.wr_rm(b, rm, osz, r)?;
                }
            }
            0xaf => {
                let (_, reg, rm) = self.modrm(b)?;
                let v = self.rd_rm(b, rm, osz)?;
                let r = self.imul2(self.getr(reg, osz), v, osz);
                self.setr(reg, osz, r);
            }
            0xb0 | 0xb1 => {
                let sz = if op == 0xb0 { 1 } else { osz };
                let (_, reg, rm) = self.modrm(b)?;
                let d = self.rd_rm(b, rm, sz)?;
                let a = self.getr(EAX, sz);
                self.alu(7, a, d, sz);
                if self.flags & fl::ZF != 0 {
                    let v = self.getr(reg, sz);
                    self.wr_rm(b, rm, sz, v)?;
                } else {
                    self.wr_rm(b, rm, sz, d)?;
                    self.setr(EAX, sz, d);
                }
            }
            0xb2 | 0xb4 | 0xb5 => {
                let (_, reg, rm) = self.modrm(b)?;
                let Rm::Mem(s, o) = rm else { return Err(UD) };
                let off = self.rd(b, s, o, osz)?;
                let sel = self.rd(b, s, o.wrapping_add(osz as u32), 2)? as u16;
                let sr = match op {
                    0xb2 => SS,
                    0xb4 => FS,
                    _ => GS,
                };
                self.load_seg(b, sr, sel)?;
                self.setr(reg, osz, off);
            }
            0xb6 | 0xb7 | 0xbe | 0xbf => {
                let (_, reg, rm) = self.modrm(b)?;
                let sz = if op & 1 == 0 { 1 } else { 2 };
                let v = self.rd_rm(b, rm, sz)?;
                let v = if op >= 0xbe { sext(v, sz) } else { v };
                self.setr(reg, osz, v);
            }
            0xbc | 0xbd => {
                let (_, reg, rm) = self.modrm(b)?;
                let v = self.rd_rm(b, rm, osz)?;
                if v == 0 {
                    self.flags |= fl::ZF;
                } else {
                    self.flags &= !fl::ZF;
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
                let (_, reg, rm) = self.modrm(b)?;
                let d = self.rd_rm(b, rm, sz)?;
                let s = self.getr(reg, sz);
                let r = self.alu(0, d, s, sz);
                self.setr(reg, sz, d);
                self.wr_rm(b, rm, sz, r)?;
            }
            0xc8..=0xcf => {
                let i = (op & 7) as usize;
                self.r[i] = self.r[i].swap_bytes();
            }
            _ => return Err(UD),
        }
        Ok(())
    }

    fn bit_op<B: Bus>(&mut self, b: &mut B, rm: Rm, bit: u32, kind: u8, reg_offset: bool) -> R<()> {
        let osz = self.opsz();
        let bits = osz as u32 * 8;
        let (rm, bit) = match rm {
            Rm::Mem(s, o) if reg_offset => {
                let sb = sext(bit, osz) as i32;
                let off =
                    o.wrapping_add(((sb >> (if osz == 4 { 5 } else { 4 })) * osz as i32) as u32);
                (Rm::Mem(s, off), bit & (bits - 1))
            }
            _ => (rm, bit & (bits - 1)),
        };
        let v = self.rd_rm(b, rm, osz)?;
        self.setf(fl::CF, (v >> bit) & 1 != 0);
        let m = 1u32 << bit;
        let r = match kind {
            0 => return Ok(()),
            1 => v | m,
            2 => v & !m,
            _ => v ^ m,
        };
        self.wr_rm(b, rm, osz, r)
    }

    fn cpuid(&mut self) {
        // A 486-class processor: vendor "GenuineIntel", family 4, with the FPU
        // reported absent until the x87 unit is attached.
        match self.r[EAX] {
            0 => {
                self.r[EAX] = 1;
                self.r[EBX] = 0x756e_6547;
                self.r[EDX] = 0x4965_6e69;
                self.r[ECX] = 0x6c65_746e;
            }
            _ => {
                self.r[EAX] = 0x0000_0480;
                self.r[EBX] = 0;
                self.r[ECX] = 0;
                self.r[EDX] = 1 << 8 | 1 << 3; // TSC, PSE
            }
        }
    }

    /// No x87 unit: an escape instruction decodes its operand and does nothing,
    /// so the usual `FNINIT; FNSTSW` probe sees no coprocessor.
    fn fpu_absent<B: Bus>(&mut self, b: &mut B, _op: u8) -> R<()> {
        if self.cr0 & 0x4 != 0 {
            // CR0.EM: the guest emulates the FPU itself.
            return Err(fault(7));
        }
        let _ = self.modrm(b)?;
        Ok(())
    }

    fn mul(&mut self, v: u32, sz: u8) {
        match sz {
            1 => {
                let r = self.get8(0) as u32 * v;
                self.set_r16(EAX, r as u16);
                let hi = r >> 8 != 0;
                self.setf(fl::CF | fl::OF, hi);
            }
            2 => {
                let r = (self.r[EAX] & 0xffff) * v;
                self.set_r16(EAX, r as u16);
                self.set_r16(EDX, (r >> 16) as u16);
                self.setf(fl::CF | fl::OF, r >> 16 != 0);
            }
            _ => {
                let r = self.r[EAX] as u64 * v as u64;
                self.r[EAX] = r as u32;
                self.r[EDX] = (r >> 32) as u32;
                self.setf(fl::CF | fl::OF, r >> 32 != 0);
            }
        }
    }

    fn imul1(&mut self, v: u32, sz: u8) {
        match sz {
            1 => {
                let r = (self.get8(0) as i8 as i16) * (v as u8 as i8 as i16);
                self.set_r16(EAX, r as u16);
                self.setf(fl::CF | fl::OF, r != r as i8 as i16);
            }
            2 => {
                let r = (self.r[EAX] as i16 as i32) * (v as i16 as i32);
                self.set_r16(EAX, r as u16);
                self.set_r16(EDX, (r >> 16) as u16);
                self.setf(fl::CF | fl::OF, r != r as i16 as i32);
            }
            _ => {
                let r = (self.r[EAX] as i32 as i64) * (v as i32 as i64);
                self.r[EAX] = r as u32;
                self.r[EDX] = (r >> 32) as u32;
                self.setf(fl::CF | fl::OF, r != r as i32 as i64);
            }
        }
    }

    fn imul2(&mut self, a: u32, c: u32, sz: u8) -> u32 {
        let r = (sext(a, sz) as i32 as i64) * (sext(c, sz) as i32 as i64);
        let t = mask(r as u32, sz);
        self.setf(fl::CF | fl::OF, sext(t, sz) as i32 as i64 != r);
        t
    }

    fn div(&mut self, v: u32, sz: u8) -> R<()> {
        if mask(v, sz) == 0 {
            return Err(DE);
        }
        match sz {
            1 => {
                let n = self.r[EAX] & 0xffff;
                let q = n / v;
                if q > 0xff {
                    return Err(DE);
                }
                self.set8(0, q as u8);
                self.set8(4, (n % v) as u8);
            }
            2 => {
                let n = (self.r[EDX] & 0xffff) << 16 | (self.r[EAX] & 0xffff);
                let q = n / v;
                if q > 0xffff {
                    return Err(DE);
                }
                self.set_r16(EAX, q as u16);
                self.set_r16(EDX, (n % v) as u16);
            }
            _ => {
                let n = (self.r[EDX] as u64) << 32 | self.r[EAX] as u64;
                let q = n / v as u64;
                if q > 0xffff_ffff {
                    return Err(DE);
                }
                self.r[EAX] = q as u32;
                self.r[EDX] = (n % v as u64) as u32;
            }
        }
        Ok(())
    }

    fn idiv(&mut self, v: u32, sz: u8) -> R<()> {
        let d = sext(v, sz) as i32 as i64;
        if d == 0 {
            return Err(DE);
        }
        let (n, lim) = match sz {
            1 => (self.r[EAX] as u16 as i16 as i64, 0x7f),
            2 => (
                ((self.r[EDX] & 0xffff) << 16 | (self.r[EAX] & 0xffff)) as i32 as i64,
                0x7fff,
            ),
            _ => (
                ((self.r[EDX] as u64) << 32 | self.r[EAX] as u64) as i64,
                0x7fff_ffff,
            ),
        };
        if n == i64::MIN && d == -1 {
            return Err(DE);
        }
        let q = n / d;
        let rem = n % d;
        if q > lim || q < -lim - 1 {
            return Err(DE);
        }
        match sz {
            1 => {
                self.set8(0, q as u8);
                self.set8(4, rem as u8);
            }
            2 => {
                self.set_r16(EAX, q as u16);
                self.set_r16(EDX, rem as u16);
            }
            _ => {
                self.r[EAX] = q as u32;
                self.r[EDX] = rem as u32;
            }
        }
        Ok(())
    }

    fn daa_das(&mut self, sub: bool) {
        let al = self.get8(0);
        let cf = self.cf();
        let mut v = al;
        let mut ncf = false;
        if al & 0xf > 9 || self.flags & fl::AF != 0 {
            v = if sub {
                v.wrapping_sub(6)
            } else {
                v.wrapping_add(6)
            };
            ncf = cf || if sub { al < 6 } else { al > 0xf9 };
            self.flags |= fl::AF;
        } else {
            self.flags &= !fl::AF;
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
        self.setf(fl::CF, ncf);
        self.szp(v as u32, 1);
    }

    fn aaa_aas(&mut self, sub: bool) {
        if self.get8(0) & 0xf > 9 || self.flags & fl::AF != 0 {
            let ax = self.r[EAX] as u16;
            let ax = if sub {
                let al = (ax as u8).wrapping_sub(6);
                let ah = ((ax >> 8) as u8).wrapping_sub(1);
                (ah as u16) << 8 | al as u16
            } else {
                ax.wrapping_add(0x106)
            };
            self.set_r16(EAX, ax);
            self.flags |= fl::AF | fl::CF;
        } else {
            self.flags &= !(fl::AF | fl::CF);
        }
        let al = self.get8(0) & 0xf;
        self.set8(0, al);
    }

    // ---- string instructions ---------------------------------------------

    fn idx_mask(&self) -> u32 {
        if self.as32 {
            0xffff_ffff
        } else {
            0xffff
        }
    }
    fn step_idx(&mut self, i: usize, sz: u8) {
        let m = self.idx_mask();
        let d = if self.flags & fl::DF != 0 {
            (sz as u32).wrapping_neg()
        } else {
            sz as u32
        };
        self.r[i] = (self.r[i] & !m) | (self.r[i].wrapping_add(d) & m);
    }

    fn string<B: Bus>(&mut self, b: &mut B, op: u8) -> R<()> {
        let sz = if op & 1 == 0 { 1 } else { self.opsz() };
        let m = self.idx_mask();
        let src = self.seg_ovr.unwrap_or(DS);
        // Each pass is one element; a REP instruction loops here, bounded so
        // interrupts and the step budget are still honoured.
        let mut n = 0u32;
        loop {
            if self.rep != 0 && self.r[ECX] & m == 0 {
                return Ok(());
            }
            match op {
                0xa4 | 0xa5 => {
                    let v = self.rd(b, src, self.r[ESI] & m, sz)?;
                    self.wr(b, ES, self.r[EDI] & m, sz, v)?;
                    self.step_idx(ESI, sz);
                    self.step_idx(EDI, sz);
                }
                0xa6 | 0xa7 => {
                    let a = self.rd(b, src, self.r[ESI] & m, sz)?;
                    let c = self.rd(b, ES, self.r[EDI] & m, sz)?;
                    self.alu(7, a, c, sz);
                    self.step_idx(ESI, sz);
                    self.step_idx(EDI, sz);
                }
                0xaa | 0xab => {
                    let v = self.getr(EAX, sz);
                    self.wr(b, ES, self.r[EDI] & m, sz, v)?;
                    self.step_idx(EDI, sz);
                }
                0xac | 0xad => {
                    let v = self.rd(b, src, self.r[ESI] & m, sz)?;
                    self.setr(EAX, sz, v);
                    self.step_idx(ESI, sz);
                }
                _ => {
                    let c = self.rd(b, ES, self.r[EDI] & m, sz)?;
                    self.alu(7, self.getr(EAX, sz), c, sz);
                    self.step_idx(EDI, sz);
                }
            }
            if self.rep == 0 {
                return Ok(());
            }
            let c = self.r[ECX].wrapping_sub(1) & m;
            self.r[ECX] = (self.r[ECX] & !m) | c;
            if matches!(op, 0xa6 | 0xa7 | 0xae | 0xaf) {
                let z = self.flags & fl::ZF != 0;
                if (self.rep == 0xf3 && !z) || (self.rep == 0xf2 && z) {
                    return Ok(());
                }
            }
            if c == 0 {
                return Ok(());
            }
            n += 1;
            if n >= 4096 {
                // Resume the same instruction next step.
                self.ip = self.start_ip;
                return Ok(());
            }
        }
    }

    fn string_io<B: Bus>(&mut self, b: &mut B, op: u8) -> R<()> {
        let sz = if op & 1 == 0 { 1 } else { self.opsz() };
        let m = self.idx_mask();
        let port = self.r[EDX] as u16;
        loop {
            if self.rep != 0 && self.r[ECX] & m == 0 {
                return Ok(());
            }
            if op < 0x6e {
                let v = b.io_in(port, sz);
                self.wr(b, ES, self.r[EDI] & m, sz, v)?;
                self.step_idx(EDI, sz);
            } else {
                let v = self.rd(b, self.seg_ovr.unwrap_or(DS), self.r[ESI] & m, sz)?;
                b.io_out(port, sz, v);
                self.step_idx(ESI, sz);
            }
            if self.rep == 0 {
                return Ok(());
            }
            let c = self.r[ECX].wrapping_sub(1) & m;
            self.r[ECX] = (self.r[ECX] & !m) | c;
            if c == 0 {
                return Ok(());
            }
        }
    }
}

fn desc_seg(sel: u16, d: u64) -> Seg {
    let base = ((d >> 16) & 0xff_ffff) as u32 | (((d >> 56) & 0xff) as u32) << 24;
    let mut limit = (d & 0xffff) as u32 | (((d >> 48) & 0xf) as u32) << 16;
    if d & (1 << 55) != 0 {
        limit = (limit << 12) | 0xfff;
    }
    Seg {
        sel,
        base,
        limit,
        big: d & (1 << 54) != 0,
    }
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
