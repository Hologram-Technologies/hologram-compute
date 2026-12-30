//! The processor as the host BIOS sees it.
//!
//! The BIOS reads and writes the general registers, loads segment registers as
//! real mode does, and sets the flags and instruction pointer. It serves any
//! processor that offers this: the oracle core of this module, and the canonical
//! x86-64 core in its legacy modes.

use super::cpu::Cpu;

/// The registers the host BIOS works through.
pub trait Regs {
    /// A general register's low 32 bits, by encoding (EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI).
    fn reg32(&self, i: usize) -> u32;
    fn set_reg32(&mut self, i: usize, v: u32);
    fn seg_base(&self, s: usize) -> u32;
    fn seg_sel(&self, s: usize) -> u16;
    /// Load a segment register as real mode does: base = selector << 4.
    fn set_seg_real(&mut self, s: usize, sel: u16);
    fn flags(&self) -> u32;
    fn set_flags(&mut self, v: u32);
    fn ip(&self) -> u32;
    fn set_ip(&mut self, v: u32);
    /// Every general register to zero and the processor running, as a boot hands it over.
    fn clear_regs(&mut self);

    fn r16(&self, i: usize) -> u16 {
        self.reg32(i) as u16
    }
    fn set_r16(&mut self, i: usize, v: u16) {
        let r = self.reg32(i);
        self.set_reg32(i, (r & 0xffff_0000) | v as u32);
    }
    /// An 8-bit register by encoding (AL, CL, DL, BL, AH, CH, DH, BH).
    fn r8(&self, i: usize) -> u8 {
        if i < 4 {
            self.reg32(i) as u8
        } else {
            (self.reg32(i - 4) >> 8) as u8
        }
    }
    fn set_r8(&mut self, i: usize, v: u8) {
        if i < 4 {
            let r = self.reg32(i);
            self.set_reg32(i, (r & !0xff) | v as u32);
        } else {
            let r = self.reg32(i - 4);
            self.set_reg32(i - 4, (r & !0xff00) | (v as u32) << 8);
        }
    }
}

impl Regs for Cpu {
    fn reg32(&self, i: usize) -> u32 {
        self.r[i]
    }
    fn set_reg32(&mut self, i: usize, v: u32) {
        self.r[i] = v;
    }
    fn seg_base(&self, s: usize) -> u32 {
        self.seg[s].base
    }
    fn seg_sel(&self, s: usize) -> u16 {
        self.seg[s].sel
    }
    fn set_seg_real(&mut self, s: usize, sel: u16) {
        Cpu::set_seg_real(self, s, sel);
    }
    fn flags(&self) -> u32 {
        self.flags
    }
    fn set_flags(&mut self, v: u32) {
        self.flags = v;
    }
    fn ip(&self) -> u32 {
        self.ip
    }
    fn set_ip(&mut self, v: u32) {
        self.ip = v;
    }
    fn clear_regs(&mut self) {
        self.r = [0; 8];
        self.halted = false;
    }
}
