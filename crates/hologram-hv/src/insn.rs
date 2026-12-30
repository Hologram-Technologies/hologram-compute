//! The instructions a guest uses to read and write a device's registers, decoded.
//!
//! KVM decodes a faulting instruction itself and hands the monitor an address and bytes. The
//! Windows Hypervisor Platform hands over the instruction's bytes instead. Linux reaches every
//! device of this machine (virtio-mmio windows, the I/O APIC) through `readb`/`readw`/`readl`/
//! `readq` and their write duals, which compile to plain `mov` forms; those are what is decoded
//! here. Anything else is not guessed at: [`decode`] returns `None` and the backend stops the
//! machine with the bytes in its error.

/// A general register operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reg {
    /// 0 to 15: `rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8..r15`.
    pub index: u8,
    /// The second byte of the register (`ah, ch, dh, bh`) instead of the first.
    pub high8: bool,
}

/// What an instruction does with its memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Memory is written from a register.
    StoreReg(Reg),
    /// Memory is written with a constant.
    StoreImm(u64),
    /// Memory is read into a register of `width` bytes, sign-extended when `signed`.
    Load {
        /// The destination.
        reg: Reg,
        /// The destination's width in bytes (1, 2, 4 or 8).
        width: u8,
        /// `movsx` rather than `mov`/`movzx`.
        signed: bool,
    },
}

/// A decoded device access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    /// The instruction's length in bytes.
    pub len: u8,
    /// The memory operand's width in bytes (1, 2, 4 or 8).
    pub bytes: u8,
    /// What it does.
    pub kind: Kind,
}

/// Decode the instruction at the start of `b`. `long` is whether the processor is in 64-bit
/// mode; otherwise 32-bit protected mode is assumed (16-bit code is not decoded).
#[must_use]
pub fn decode(b: &[u8], long: bool) -> Option<Access> {
    let mut i = 0;
    let (mut opsize16, mut rex) = (false, 0u8);
    // Legacy prefixes. Segment overrides and the address-size prefix do not change the
    // instruction's length in 32- or 64-bit code; lock and rep make no sense on these forms.
    loop {
        match *b.get(i)? {
            0x66 => opsize16 = true,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67 => {}
            _ => break,
        }
        i += 1;
    }
    if long && (b.get(i)? & 0xf0) == 0x40 {
        rex = b[i];
        i += 1;
    }
    let (w, r) = (rex & 8 != 0, (rex & 4) >> 2);
    let wide = if w {
        8
    } else if opsize16 {
        2
    } else {
        4
    };
    let op = *b.get(i)?;
    i += 1;
    // (memory width, destination width, form)
    #[derive(PartialEq)]
    enum Form {
        Store,
        Load,
        Imm,
        Signed,
    }
    let (bytes, width, form) = match op {
        0x88 => (1, 1, Form::Store),
        0x89 => (wide, wide, Form::Store),
        0x8a => (1, 1, Form::Load),
        0x8b => (wide, wide, Form::Load),
        0xc6 => (1, 1, Form::Imm),
        0xc7 => (wide, wide, Form::Imm),
        0x0f => {
            let op2 = *b.get(i)?;
            i += 1;
            match op2 {
                0xb6 => (1, wide, Form::Load),
                0xb7 => (2, wide, Form::Load),
                0xbe => (1, wide, Form::Signed),
                0xbf => (2, wide, Form::Signed),
                _ => return None,
            }
        }
        _ => return None,
    };
    let modrm = *b.get(i)?;
    i += 1;
    let (md, reg, rm) = (modrm >> 6, (modrm >> 3) & 7, modrm & 7);
    if md == 3 {
        return None; // register to register: not a memory access
    }
    let mut disp = match md {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    if rm == 4 {
        let sib = *b.get(i)?;
        i += 1;
        if md == 0 && sib & 7 == 5 {
            disp = 4;
        }
    } else if md == 0 && rm == 5 {
        disp = 4;
    }
    i += disp;
    let reg = Reg {
        index: reg | (r << 3),
        // Without a REX prefix, byte registers 4 to 7 are ah, ch, dh, bh.
        high8: bytes == 1 && width == 1 && rex == 0 && reg >= 4,
    };
    let reg = if reg.high8 {
        Reg {
            index: reg.index - 4,
            high8: true,
        }
    } else {
        reg
    };
    let kind = match form {
        Form::Store => Kind::StoreReg(reg),
        Form::Load => Kind::Load {
            reg,
            width,
            signed: false,
        },
        Form::Signed => Kind::Load {
            reg,
            width,
            signed: true,
        },
        Form::Imm => {
            if (modrm >> 3) & 7 != 0 {
                return None;
            }
            // An immediate is at most four bytes, sign-extended to a 64-bit operand.
            let n = usize::from(bytes).min(4);
            let raw = b.get(i..i + n)?;
            i += n;
            let mut v = [0u8; 8];
            v[..n].copy_from_slice(raw);
            let mut imm = u64::from_le_bytes(v);
            if bytes == 8 && imm & 0x8000_0000 != 0 {
                imm |= 0xffff_ffff_0000_0000;
            }
            Kind::StoreImm(imm)
        }
    };
    if i > b.len() || i > 15 {
        return None;
    }
    Some(Access {
        len: i as u8,
        bytes,
        kind,
    })
}

/// The value a store writes, given the source register's full value.
#[must_use]
pub fn stored(kind: Kind, bytes: u8, reg_value: u64) -> u64 {
    let v = match kind {
        Kind::StoreImm(v) => v,
        Kind::StoreReg(r) if r.high8 => reg_value >> 8,
        _ => reg_value,
    };
    if bytes >= 8 {
        v
    } else {
        v & ((1u64 << (u32::from(bytes) * 8)) - 1)
    }
}

/// The destination register's new value after a load of `value` (`bytes` wide) from memory,
/// given its old value: a 32-bit destination clears the upper half, narrower ones keep the rest.
#[must_use]
pub fn loaded(old: u64, value: u64, bytes: u8, reg: Reg, width: u8, signed: bool) -> u64 {
    let bits = u32::from(bytes) * 8;
    let mut v = if bits >= 64 {
        value
    } else {
        value & ((1u64 << bits) - 1)
    };
    if signed && bits < 64 && v & (1 << (bits - 1)) != 0 {
        v |= !0u64 << bits;
    }
    match width {
        1 if reg.high8 => (old & !0xff00) | ((v & 0xff) << 8),
        1 => (old & !0xff) | (v & 0xff),
        2 => (old & !0xffff) | (v & 0xffff),
        4 => v & 0xffff_ffff,
        _ => v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readl_and_writel() {
        // mov eax, [rdi]  /  mov [rdi+0x10], esi
        let a = decode(&[0x8b, 0x07], true).unwrap();
        assert_eq!((a.len, a.bytes), (2, 4));
        assert_eq!(
            a.kind,
            Kind::Load {
                reg: Reg {
                    index: 0,
                    high8: false
                },
                width: 4,
                signed: false
            }
        );
        let a = decode(&[0x89, 0x77, 0x10], true).unwrap();
        assert_eq!((a.len, a.bytes), (3, 4));
        assert_eq!(
            a.kind,
            Kind::StoreReg(Reg {
                index: 6,
                high8: false
            })
        );
    }

    #[test]
    fn rex_sib_and_displacements_count() {
        // mov r9d, [r8+rcx*4+0x12345678]
        let a = decode(&[0x45, 0x8b, 0x8c, 0x88, 0x78, 0x56, 0x34, 0x12], true).unwrap();
        assert_eq!(a.len, 8);
        assert!(matches!(a.kind, Kind::Load { reg, width: 4, .. } if reg.index == 9));
        // mov rax, [rip+0x100]
        let a = decode(&[0x48, 0x8b, 0x05, 0, 1, 0, 0], true).unwrap();
        assert_eq!((a.len, a.bytes), (7, 8));
        // mov eax, [0xfec00010] through a SIB with no base
        let a = decode(&[0x8b, 0x04, 0x25, 0x10, 0, 0xc0, 0xfe], true).unwrap();
        assert_eq!(a.len, 7);
    }

    #[test]
    fn byte_word_and_immediate_forms() {
        // movzx eax, byte [rdi+1]
        let a = decode(&[0x0f, 0xb6, 0x47, 0x01], true).unwrap();
        assert_eq!((a.len, a.bytes), (4, 1));
        assert!(matches!(a.kind, Kind::Load { width: 4, .. }));
        // mov word [rdi], si
        let a = decode(&[0x66, 0x89, 0x37], true).unwrap();
        assert_eq!((a.len, a.bytes), (3, 2));
        // mov dword [rdi+0x70], 0
        let a = decode(&[0xc7, 0x47, 0x70, 0, 0, 0, 0], true).unwrap();
        assert_eq!((a.len, a.bytes, a.kind), (7, 4, Kind::StoreImm(0)));
        // mov byte [rax], 0x7f
        let a = decode(&[0xc6, 0x00, 0x7f], true).unwrap();
        assert_eq!((a.len, a.bytes, a.kind), (3, 1, Kind::StoreImm(0x7f)));
        // mov [rdi], ah (no REX) against mov [rdi], spl (REX)
        assert!(matches!(
            decode(&[0x88, 0x27], true).unwrap().kind,
            Kind::StoreReg(Reg {
                index: 0,
                high8: true
            })
        ));
        assert!(matches!(
            decode(&[0x40, 0x88, 0x27], true).unwrap().kind,
            Kind::StoreReg(Reg {
                index: 4,
                high8: false
            })
        ));
    }

    #[test]
    fn what_is_not_a_plain_move_is_refused() {
        assert_eq!(decode(&[0xf3, 0xa5], true), None); // rep movsd
        assert_eq!(decode(&[0x01, 0x07], true), None); // add [rdi], eax
        assert_eq!(decode(&[0x89, 0xc8], true), None); // mov eax, ecx
        assert_eq!(decode(&[0x8b], true), None); // cut short
        assert_eq!(decode(&[0xc7, 0x47, 0x70, 0, 0], true), None); // immediate cut short
    }

    #[test]
    fn values_move_as_the_processor_moves_them() {
        let r = Reg {
            index: 0,
            high8: false,
        };
        assert_eq!(loaded(u64::MAX, 0x1234_5678, 4, r, 4, false), 0x1234_5678);
        assert_eq!(loaded(u64::MAX, 0x80, 1, r, 4, false), 0x80);
        assert_eq!(loaded(0, 0x80, 1, r, 4, true), 0xffff_ff80);
        assert_eq!(loaded(0, 0x80, 1, r, 8, true), 0xffff_ffff_ffff_ff80);
        assert_eq!(
            loaded(0xaaaa_aaaa_aaaa_aaaa, 0x55, 1, r, 1, false),
            0xaaaa_aaaa_aaaa_aa55
        );
        assert_eq!(
            loaded(0xaaaa_aaaa_aaaa_aaaa, 0x1234, 2, r, 2, false),
            0xaaaa_aaaa_aaaa_1234
        );
        let ah = Reg {
            index: 0,
            high8: true,
        };
        assert_eq!(loaded(0, 0x7f, 1, ah, 1, false), 0x7f00);
        assert_eq!(stored(Kind::StoreReg(ah), 1, 0x1234), 0x12);
        assert_eq!(stored(Kind::StoreReg(r), 2, 0x1234_5678), 0x5678);
        assert_eq!(
            stored(Kind::StoreImm(0xffff_ffff_8000_0000), 8, 0),
            0xffff_ffff_8000_0000
        );
    }
}
