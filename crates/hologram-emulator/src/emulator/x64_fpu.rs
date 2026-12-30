//! **The x87 floating-point unit.**
//!
//! x86-64 programs mostly compute in SSE, but `long double` is the x87's 80-bit
//! extended format, and C libraries use it where precision matters: musl's
//! `strtod` (text to number) and its `printf` of floating point both work in
//! `long double`. With no x87 every musl program read `"2"` as 0: awk's `$2`
//! was `$0`, and Alpine's own boot could not find its boot device.
//!
//! The unit is the architected one: eight 80-bit registers used as a stack, the
//! control word (rounding, precision, exception masks), the status word (the
//! exception flags, the condition codes C0 to C3, the top of the stack) and a
//! tag per register. Arithmetic is IEEE arithmetic in the extended format, done
//! by `rustc_apfloat` (LLVM's APFloat), exactly rounded in the mode the control
//! word selects; the x87's own rules are applied around it: how a NaN
//! propagates, the "indefinite" values an invalid operation gives, stack
//! overflow and underflow, and how comparisons set flags.
//!
//! What is not exact: the transcendental instructions (`F2XM1`, `FYL2X`,
//! `FYL2XP1`, `FPTAN`, `FPATAN`, `FSIN`, `FCOS`, `FSINCOS`) compute in double
//! precision through `libm`; the precision-control field is not applied (results
//! are always extended, the Linux default); `C1` is not set on a result that
//! rounded up; and exceptions are recorded in the status word but never raise
//! `#MF`, as if every exception were masked (the Linux default).
//!
//! Every memory operand is read, or written, before any of the unit's state
//! changes, so an instruction that faults on its operand leaves the unit as it
//! was, as the core's rollback of the general registers expects.

use super::*;
use rustc_apfloat::ieee::{Double, Single, X87DoubleExtended as F80};
use rustc_apfloat::{Float, FloatConvert, Round, Status, StatusAnd};

// Status word bits.
const IE: u16 = 0x0001;
const DE: u16 = 0x0002;
const ZE: u16 = 0x0004;
const OE: u16 = 0x0008;
const UE: u16 = 0x0010;
const PE: u16 = 0x0020;
const SF: u16 = 0x0040;
const ES: u16 = 0x0080;
const C0: u16 = 0x0100;
const C1: u16 = 0x0200;
const C2: u16 = 0x0400;
const C3: u16 = 0x4000;
const B: u16 = 0x8000;
const CONDITIONS: u16 = C0 | C1 | C2 | C3;

/// The default control word: every exception masked, extended precision, round to nearest.
const CW_DEFAULT: u16 = 0x037f;
/// The "real indefinite": the quiet NaN an invalid operation gives.
const INDEFINITE: u128 = 0xffff_c000_0000_0000_0000;
const MANTISSA: u128 = (1 << 64) - 1;
const INTEGER_BIT: u128 = 1 << 63;
const QUIET_BIT: u128 = 1 << 62;

/// How two values compare, unordered when either is a NaN.
#[derive(Clone, Copy)]
enum Cmp {
    Less,
    Equal,
    Greater,
    Unordered,
}

/// The unit's state, as FXSAVE and FNSAVE see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fpu {
    /// The eight physical registers, each the 80 bits of an extended value.
    regs: [u128; 8],
    /// Which physical registers hold a value (bit `i`), the rest being empty.
    used: u8,
    top: u8,
    cw: u16,
    /// The status word without its top-of-stack field.
    sw: u16,
    /// The exceptions the instruction now running has raised, committed when it ends.
    pending: u16,
}

impl Default for Fpu {
    fn default() -> Self {
        Fpu {
            regs: [0; 8],
            used: 0,
            top: 0,
            cw: CW_DEFAULT,
            sw: 0,
            pending: 0,
        }
    }
}

fn f80(bits: u128) -> F80 {
    F80::from_bits(bits & ((1 << 80) - 1))
}
fn exp_of(bits: u128) -> u128 {
    (bits >> 64) & 0x7fff
}
fn is_nan(bits: u128) -> bool {
    exp_of(bits) == 0x7fff && bits & (MANTISSA >> 1) != 0
}
fn is_snan(bits: u128) -> bool {
    is_nan(bits) && bits & QUIET_BIT == 0
}
/// An encoding the 80387 and later refuse: an exponent other than zero with the integer bit clear.
fn is_unsupported(bits: u128) -> bool {
    exp_of(bits) != 0 && bits & INTEGER_BIT == 0
}
fn is_denormal(bits: u128) -> bool {
    exp_of(bits) == 0 && bits & MANTISSA != 0
}
fn quiet(bits: u128) -> u128 {
    bits | QUIET_BIT
}

impl Fpu {
    pub(super) fn snapshot_into(&self, o: &mut Vec<u8>) {
        for r in self.regs {
            o.extend_from_slice(&r.to_le_bytes()[..10]);
        }
        o.push(self.used);
        o.push(self.top);
        o.extend_from_slice(&self.cw.to_le_bytes());
        o.extend_from_slice(&self.sw.to_le_bytes());
    }

    pub(super) fn restore(
        r: &mut super::super::SnapshotReader,
    ) -> Result<Self, super::super::SnapshotError> {
        let mut regs = [0u128; 8];
        for reg in regs.iter_mut() {
            let mut b = [0u8; 16];
            b[..10].copy_from_slice(r.bytes(10)?);
            *reg = u128::from_le_bytes(b);
        }
        let used = r.u8()?;
        let top = r.u8()? & 7;
        let cw = r.u16()?;
        let sw = r.u16()?;
        Ok(Fpu {
            regs,
            used,
            top,
            cw,
            sw,
            pending: 0,
        })
    }

    /// The whole status word, the top of the stack in bits 11 to 13.
    pub(super) fn status_word(&self) -> u16 {
        (self.sw & !0x3800) | (u16::from(self.top) << 11)
    }
    fn set_status_word(&mut self, sw: u16) {
        self.top = ((sw >> 11) & 7) as u8;
        self.sw = sw & !0x3800;
    }
    fn round(&self) -> Round {
        match (self.cw >> 10) & 3 {
            0 => Round::NearestTiesToEven,
            1 => Round::TowardNegative,
            2 => Round::TowardPositive,
            _ => Round::TowardZero,
        }
    }
    fn phys(&self, i: usize) -> usize {
        (usize::from(self.top) + i) & 7
    }
    fn is_empty(&self, i: usize) -> bool {
        self.used & (1 << self.phys(i)) == 0
    }
    /// Record exceptions; an unmasked one also sets the summary and busy bits.
    fn raise(&mut self, flags: u16) {
        self.pending |= flags;
    }
    /// The end of an instruction: its exceptions join the status word. An invalid
    /// operation is reported alone: the processor does not also report a
    /// denormal operand it did not use. An unmasked one sets the summary bits.
    pub(super) fn commit(&mut self) {
        let mut flags = self.pending;
        self.pending = 0;
        if flags & (IE | ZE) != 0 {
            flags &= !DE;
        }
        self.sw |= flags;
        if flags & !self.cw & 0x3f != 0 {
            self.sw |= ES | B;
        }
    }
    fn raise_status(&mut self, status: Status) {
        let mut flags = 0;
        if status.contains(Status::INVALID_OP) {
            flags |= IE;
        }
        if status.contains(Status::DIV_BY_ZERO) {
            flags |= ZE;
        }
        if status.contains(Status::OVERFLOW) {
            flags |= OE;
        }
        if status.contains(Status::UNDERFLOW) {
            flags |= UE;
        }
        if status.contains(Status::INEXACT) {
            flags |= PE;
        }
        self.raise(flags);
    }
    /// `ST(i)`, or on an empty register the stack-underflow fault: `None`, with IE and SF set.
    fn st(&mut self, i: usize) -> Option<u128> {
        if self.is_empty(i) {
            self.sw &= !C1;
            self.raise(IE | SF);
            None
        } else {
            Some(self.regs[self.phys(i)])
        }
    }
    fn set_st(&mut self, i: usize, v: u128) {
        let p = self.phys(i);
        self.regs[p] = v;
        self.used |= 1 << p;
    }
    fn push(&mut self, v: u128) {
        let p = (usize::from(self.top) + 7) & 7;
        if self.used & (1 << p) != 0 {
            // Stack overflow: the masked response pushes the indefinite.
            self.sw |= C1;
            self.raise(IE | SF);
            self.top = p as u8;
            self.regs[p] = INDEFINITE;
            return;
        }
        self.top = p as u8;
        self.regs[p] = v;
        self.used |= 1 << p;
    }
    fn pop(&mut self) {
        self.used &= !(1 << self.top);
        self.top = (self.top + 1) & 7;
    }

    /// A value read from memory or a register as an operand: unsupported
    /// encodings and signaling NaNs raise IE, denormals raise DE.
    fn check(&mut self, v: u128) {
        if is_unsupported(v) || is_snan(v) {
            self.raise(IE);
        } else if is_denormal(v) {
            self.raise(DE);
        }
    }
    /// Two operands: an invalid one (an unsupported encoding or a signaling NaN)
    /// raises IE; only when both are numbers does a denormal raise DE.
    fn check2(&mut self, a: u128, b: u128) {
        let invalid = |v: u128| is_unsupported(v) || is_snan(v);
        if invalid(a) || invalid(b) {
            self.raise(IE);
        } else if !is_nan(a) && !is_nan(b) && (is_denormal(a) || is_denormal(b)) {
            self.raise(DE);
        }
    }
    /// A value being stored: only an invalid one raises an exception (IE).
    fn check_store(&mut self, v: u128) {
        if is_unsupported(v) || is_snan(v) {
            self.raise(IE);
        }
    }
    /// One operand for a function of ST0: `Err` with the result when it is not
    /// a number (the indefinite for an unsupported encoding, the quieted NaN).
    fn unary(&mut self, v: u128) -> Result<(), u128> {
        self.check(v);
        if is_unsupported(v) {
            return Err(INDEFINITE);
        }
        if is_nan(v) {
            return Err(quiet(v));
        }
        Ok(())
    }
    /// An arithmetic result, or the NaN or indefinite the x87 gives instead.
    fn arith(&mut self, a: u128, b: u128, f: impl Fn(F80, F80, Round) -> StatusAnd<F80>) -> u128 {
        self.check2(a, b);
        if is_unsupported(a) || is_unsupported(b) {
            return INDEFINITE;
        }
        match (is_nan(a), is_nan(b)) {
            (true, true) => {
                // The larger significand wins; on a tie, the one with the clear sign.
                let (ma, mb) = (a & MANTISSA, b & MANTISSA);
                let pick = if ma > mb || (ma == mb && a < b) { a } else { b };
                return quiet(pick);
            }
            (true, false) => return quiet(a),
            (false, true) => return quiet(b),
            _ => {}
        }
        let round = self.round();
        let StatusAnd { mut status, value } = f(f80(a), f80(b), round);
        if !status.contains(Status::OVERFLOW)
            && status.contains(Status::INEXACT)
            && !value.is_infinite()
            && value.abs() == F80::largest()
        {
            let away = if value.is_negative() {
                Round::TowardNegative
            } else {
                Round::TowardPositive
            };
            if f(f80(a), f80(b), away).value.is_infinite() {
                status |= Status::OVERFLOW;
            }
        }
        self.raise_status(status);
        if value.is_nan() {
            INDEFINITE
        } else {
            value.to_bits()
        }
    }
    fn apply(&mut self, op: u8, a: u128, b: u128) -> u128 {
        match op {
            0 => self.arith(a, b, |x, y, r| x.add_r(y, r)),
            1 => self.arith(a, b, |x, y, r| x.mul_r(y, r)),
            4 => self.arith(a, b, |x, y, r| x.sub_r(y, r)),
            5 => self.arith(b, a, |x, y, r| x.sub_r(y, r)),
            6 => self.arith(a, b, |x, y, r| x.div_r(y, r)),
            _ => self.arith(b, a, |x, y, r| x.div_r(y, r)),
        }
    }
    /// Compare for FCOM/FUCOM: C3 C2 C0 = 000 greater, 001 less, 100 equal, 111 unordered.
    /// `quiet_ok`: FUCOM raises IE only for a signaling NaN, FCOM for any NaN.
    fn compare(&mut self, a: u128, b: u128, quiet_ok: bool) -> Cmp {
        let invalid = |v: u128| is_unsupported(v) || is_snan(v);
        if !invalid(a)
            && !invalid(b)
            && !is_nan(a)
            && !is_nan(b)
            && (is_denormal(a) || is_denormal(b))
        {
            self.raise(DE);
        }
        let unordered = is_nan(a) || is_nan(b) || is_unsupported(a) || is_unsupported(b);
        if unordered {
            if !quiet_ok || is_snan(a) || is_snan(b) || is_unsupported(a) || is_unsupported(b) {
                self.raise(IE);
            }
            return Cmp::Unordered;
        }
        match f80(a).partial_cmp(&f80(b)) {
            Some(core::cmp::Ordering::Less) => Cmp::Less,
            Some(core::cmp::Ordering::Greater) => Cmp::Greater,
            Some(core::cmp::Ordering::Equal) => Cmp::Equal,
            None => Cmp::Unordered,
        }
    }
    fn set_conditions(&mut self, c: Cmp) {
        self.sw &= !(C0 | C1 | C2 | C3);
        self.sw |= match c {
            Cmp::Greater => 0,
            Cmp::Less => C0,
            Cmp::Equal => C3,
            Cmp::Unordered => C0 | C2 | C3,
        };
    }

    /// A single or double read from memory, as an extended value: always exact.
    fn widen<T: Float + FloatConvert<F80>>(&mut self, v: T) -> u128 {
        let mut loses = false;
        if v.is_nan() {
            // The payload moves to the top of the significand; a signaling NaN is quieted.
            let bits = v.to_bits();
            let precision = T::PRECISION as u32 - 1;
            let payload = (bits & ((1u128 << precision) - 1)) << (63 - precision);
            let signaling = payload & QUIET_BIT == 0;
            if signaling {
                self.raise(IE);
            }
            let sign = (bits >> (T::BITS - 1)) & 1;
            return (sign << 79) | (0x7fff << 64) | INTEGER_BIT | QUIET_BIT | payload;
        }
        if v.is_denormal() {
            self.raise(DE);
        }
        v.convert_r(Round::NearestTiesToEven, &mut loses)
            .value
            .to_bits()
    }
    /// An extended value narrowed for a store, rounded in the current mode.
    fn narrow<T: Float>(&mut self, v: u128) -> u128
    where
        F80: FloatConvert<T>,
    {
        self.check_store(v);
        if is_unsupported(v) {
            return T::qnan(None).to_bits() | (1 << (T::BITS - 1));
        }
        if is_nan(v) {
            let precision = T::PRECISION as u32 - 1;
            let payload = (v & (MANTISSA >> 1)) >> (63 - precision);
            let sign = (v >> 79) & 1;
            let exponent = (1u128 << (T::BITS as u32 - 1 - precision)) - 1;
            return (sign << (T::BITS - 1))
                | (exponent << precision)
                | payload
                | (1 << (precision - 1));
        }
        let mut loses = false;
        let round = self.round();
        let StatusAnd { mut status, value } = f80(v).convert_r(round, &mut loses);
        // Rounding toward zero turns an overflow into the largest finite value; it is still overflow.
        if !status.contains(Status::OVERFLOW)
            && status.contains(Status::INEXACT)
            && !value.is_infinite()
            && value.abs() == T::largest()
        {
            let away = if value.is_negative() {
                Round::TowardNegative
            } else {
                Round::TowardPositive
            };
            let mut l = false;
            let widest: StatusAnd<T> = f80(v).convert_r(away, &mut l);
            if widest.value.is_infinite() {
                status |= Status::OVERFLOW;
            }
        }
        self.raise_status(status);
        value.to_bits()
    }
    /// An extended value as an integer of `width` bits, rounded in `round`; the
    /// integer indefinite (only the sign bit set) when it does not fit.
    fn int_of(&mut self, v: u128, width: usize, round: Round) -> u64 {
        self.check_store(v);
        let indefinite = 1u64 << (width - 1);
        if is_nan(v) || is_unsupported(v) {
            self.raise(IE);
            return indefinite;
        }
        let mut exact = false;
        let StatusAnd { status, value } = f80(v).to_i128_r(width, round, &mut exact);
        if status.contains(Status::INVALID_OP) {
            self.raise(IE);
            return indefinite;
        }
        if !exact {
            self.raise(PE);
        }
        value as u64 & (u64::MAX >> (64 - width))
    }
    fn from_int(v: i64) -> u128 {
        F80::from_i128(i128::from(v)).value.to_bits()
    }

    /// The square root, exactly rounded: the significand's integer square root and its remainder.
    fn sqrt(&mut self, v: u128) -> u128 {
        self.check(v);
        if is_unsupported(v) {
            return INDEFINITE;
        }
        if is_nan(v) {
            return quiet(v);
        }
        let x = f80(v);
        if x.is_zero() {
            return v;
        }
        if x.is_negative() {
            self.raise(IE);
            return INDEFINITE;
        }
        if x.is_infinite() {
            return v;
        }
        if is_denormal(v) {
            self.raise(DE);
        }
        // x = m * 2^t, m a 64-bit integer with its top bit set.
        let e = x.ilogb();
        let m = x.scalbn(63 - e).to_bits() & MANTISSA;
        let t = e - 63;
        let (n, k) = if t % 2 == 0 {
            (m << 64, (t - 64) / 2)
        } else {
            (m << 63, (t - 63) / 2)
        };
        let mut root = isqrt(n);
        let rem = n - root * root;
        let up = match self.round() {
            Round::NearestTiesToEven => rem > root,
            Round::TowardPositive => rem != 0,
            _ => false,
        };
        if rem != 0 {
            self.raise(PE);
        }
        if up {
            root += 1;
        }
        F80::from_u128(root).value.scalbn(k).to_bits()
    }
}

/// The low bits of the quotient FPREM (truncated) or FPREM1 (to nearest, ties
/// to even) found, from the significands as integers: exact where a division
/// in floating point would round. `d` is the exponent difference, below 64.
fn quotient_bits(x: F80, y: F80, d: i32, nearest: bool) -> u64 {
    let mx = x.abs().scalbn(63 - x.ilogb()).to_bits() & MANTISSA;
    let my = y.abs().scalbn(63 - y.ilogb()).to_bits() & MANTISSA;
    let (num, den) = match d {
        d if d >= 0 => (mx << d, my),
        -1 => (mx, my << 1),
        _ => return 0,
    };
    let (mut q, rem) = (num / den, num % den);
    if nearest && (2 * rem > den || (2 * rem == den && q & 1 == 1)) {
        q += 1;
    }
    q as u64
}

/// The integer square root of a 128-bit value.
fn isqrt(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut x = (libm::sqrt(n as f64) as u128).max(1);
    // Newton's method from a close start, then settle on the floor.
    loop {
        let y = (x + n / x) / 2;
        if y >= x {
            break;
        }
        x = y;
    }
    while x * x > n {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= n {
        x += 1;
    }
    x
}

/// The constants FLD1, FLDL2T and the rest load, each rounded in the current mode.
fn constant(index: u8, round: Round) -> u128 {
    let down = matches!(round, Round::TowardNegative | Round::TowardZero);
    let up = matches!(round, Round::TowardPositive);
    let (exp, mantissa): (u128, u128) = match index {
        0 => (0x3fff, 0x8000_0000_0000_0000), // 1
        1 => (
            0x4000,
            if up {
                0xd49a_784b_cd1b_8aff
            } else {
                0xd49a_784b_cd1b_8afe
            },
        ), // log2 10
        2 => (
            0x3fff,
            if down {
                0xb8aa_3b29_5c17_f0bb
            } else {
                0xb8aa_3b29_5c17_f0bc
            },
        ), // log2 e
        3 => (
            0x4000,
            if down {
                0xc90f_daa2_2168_c234
            } else {
                0xc90f_daa2_2168_c235
            },
        ), // pi
        4 => (
            0x3ffd,
            if down {
                0x9a20_9a84_fbcf_f798
            } else {
                0x9a20_9a84_fbcf_f799
            },
        ), // log10 2
        5 => (
            0x3ffe,
            if down {
                0xb172_17f7_d1cf_79ab
            } else {
                0xb172_17f7_d1cf_79ac
            },
        ), // ln 2
        _ => (0, 0),                          // 0
    };
    (exp << 64) | mantissa
}

/// An extended value as a double, for the instructions computed through `libm`.
fn as_f64(v: u128) -> f64 {
    let mut loses = false;
    let d: Double = f80(v).convert_r(Round::NearestTiesToEven, &mut loses).value;
    f64::from_bits(d.to_bits() as u64)
}
fn from_f64(v: f64) -> u128 {
    let mut loses = false;
    let d = Double::from_bits(u128::from(v.to_bits()));
    let e: F80 = d.convert_r(Round::NearestTiesToEven, &mut loses).value;
    e.to_bits()
}

impl Cpu {
    /// Execute an x87 instruction: `op` is the escape byte D8 to DF, and the
    /// ModRM byte is next in the instruction stream.
    pub(super) fn x87(&mut self, op: u8, rex: u8) {
        let modrm = self.fetch_u8();
        let ext = (modrm >> 3) & 7;
        if modrm < 0xc0 {
            self.rip = self.rip.wrapping_sub(1);
            let (_r, rm) = self.modrm(rex);
            let addr = self.rm_addr(rm).unwrap_or(0);
            self.x87_memory(op, ext, rm, addr);
        } else {
            self.x87_register(op, ext, usize::from(modrm & 7));
        }
        self.fpu.commit();
    }

    /// A memory operand read for the unit; `None` when the read faulted.
    fn fpu_read(&mut self, addr: u64, size: u8) -> Option<u128> {
        let lo = self.rd(addr, size.min(8));
        let hi = if size > 8 {
            self.rd(addr.wrapping_add(8), size - 8)
        } else {
            0
        };
        if self.fault.is_some() {
            None
        } else {
            Some(u128::from(lo) | (u128::from(hi) << 64))
        }
    }
    /// A memory store for the unit; `false` when it faulted (and then nothing changed).
    fn fpu_write(&mut self, addr: u64, size: u8, v: u128) -> bool {
        if size > 8 {
            // Both parts are checked writable before either is written.
            self.wr(addr, 8, v as u64);
            if self.fault.is_none() {
                self.wr(addr.wrapping_add(8), size - 8, (v >> 64) as u64);
            }
        } else {
            self.wr(addr, size, v as u64);
        }
        self.fault.is_none()
    }

    pub(super) fn x87_memory(&mut self, op: u8, ext: u8, rm: Rm, addr: u64) {
        let mut fpu = self.fpu;
        match (op, ext) {
            // Arithmetic with a memory operand: ST0 = ST0 op m.
            (0xd8 | 0xdc | 0xda | 0xde, _) => {
                let Some(raw) = self.fpu_read(
                    addr,
                    match op {
                        0xd8 | 0xda => 4,
                        0xdc => 8,
                        _ => 2,
                    },
                ) else {
                    return;
                };
                let b = match op {
                    0xd8 => fpu.widen(Single::from_bits(raw)),
                    0xdc => fpu.widen(Double::from_bits(raw)),
                    0xda => Fpu::from_int(i64::from(raw as u32 as i32)),
                    _ => Fpu::from_int(i64::from(raw as u16 as i16)),
                };
                let Some(a) = fpu.st(0) else {
                    if ext != 2 && ext != 3 {
                        fpu.set_st(0, INDEFINITE);
                    } else {
                        fpu.set_conditions(Cmp::Unordered);
                        if ext == 3 {
                            fpu.pop();
                        }
                    }
                    self.fpu = fpu;
                    return;
                };
                match ext {
                    2 | 3 => {
                        let c = fpu.compare(a, b, false);
                        fpu.set_conditions(c);
                        if ext == 3 {
                            fpu.pop();
                        }
                    }
                    _ => {
                        let r = fpu.apply(ext, a, b);
                        fpu.set_st(0, r);
                    }
                }
            }
            // Loads.
            (0xd9, 0) | (0xdd, 0) | (0xdb, 5) | (0xdb, 0) | (0xdf, 0) | (0xdf, 5) => {
                let size = match (op, ext) {
                    (0xd9, _) => 4,
                    (0xdd, _) => 8,
                    (0xdb, 5) => 10,
                    (0xdb, _) => 4,
                    (0xdf, 0) => 2,
                    _ => 8,
                };
                let Some(raw) = self.fpu_read(addr, size) else {
                    return;
                };
                let v = match (op, ext) {
                    (0xd9, _) => fpu.widen(Single::from_bits(raw)),
                    (0xdd, _) => fpu.widen(Double::from_bits(raw)),
                    (0xdb, 5) => raw,
                    (0xdb, _) => Fpu::from_int(i64::from(raw as u32 as i32)),
                    (0xdf, 0) => Fpu::from_int(i64::from(raw as u16 as i16)),
                    _ => Fpu::from_int(raw as u64 as i64),
                };
                fpu.sw &= !C1;
                fpu.push(v);
            }
            // Stores of ST0, as a float or an integer; the `p` forms pop.
            (0xd9, 2 | 3) | (0xdd, 1..=3) | (0xdb, 1..=3 | 7) | (0xdf, 1..=3 | 7) => {
                let v = fpu.st(0).unwrap_or(INDEFINITE);
                let truncate = ext == 1;
                let round = if truncate {
                    Round::TowardZero
                } else {
                    fpu.round()
                };
                let (size, bits): (u8, u128) = match (op, ext) {
                    (0xd9, _) => (4, fpu.narrow::<Single>(v)),
                    (0xdd, 1) => (8, u128::from(fpu.int_of(v, 64, round))),
                    (0xdd, _) => (8, fpu.narrow::<Double>(v)),
                    (0xdb, 7) => (10, v),
                    (0xdb, _) => (4, u128::from(fpu.int_of(v, 32, round))),
                    (0xdf, 7) => (8, u128::from(fpu.int_of(v, 64, round))),
                    _ => (2, u128::from(fpu.int_of(v, 16, round))),
                };
                if !self.fpu_write(addr, size, bits) {
                    return;
                }
                fpu.sw &= !C1;
                if ext != 2 {
                    fpu.pop();
                }
            }
            (0xd9, 5) => {
                let Some(cw) = self.fpu_read(addr, 2) else {
                    return;
                };
                fpu.cw = cw as u16 | 0x0040;
            }
            (0xd9, 7) => {
                if !self.fpu_write(addr, 2, u128::from(fpu.cw)) {
                    return;
                }
            }
            (0xdd, 7) => {
                if !self.fpu_write(addr, 2, u128::from(fpu.status_word())) {
                    return;
                }
            }
            // FLDENV / FRSTOR: the 28-byte environment, and for FRSTOR the eight registers after it.
            (0xd9, 4) | (0xdd, 4) => {
                let Some(env) = self.fpu_read(addr, 16) else {
                    return;
                };
                let mut regs = [0u128; 8];
                if op == 0xdd {
                    for (i, r) in regs.iter_mut().enumerate() {
                        let Some(v) = self.fpu_read(addr + 28 + i as u64 * 10, 10) else {
                            return;
                        };
                        *r = v;
                    }
                }
                fpu.cw = env as u16 | 0x0040;
                fpu.set_status_word((env >> 32) as u16);
                let tags = (env >> 64) as u16;
                fpu.used = (0..8)
                    .filter(|i| (tags >> (i * 2)) & 3 != 3)
                    .fold(0, |m, i| m | (1 << i));
                if op == 0xdd {
                    for (i, r) in regs.into_iter().enumerate() {
                        let p = fpu.phys(i);
                        fpu.regs[p] = r;
                    }
                }
            }
            // FNSTENV / FNSAVE: the environment (and the registers); FNSTENV then masks
            // every exception, FNSAVE then initializes the unit.
            (0xd9, 6) | (0xdd, 6) => {
                let mut env = u128::from(u32::from(fpu.cw) | 0xffff_0000)
                    | (u128::from(u32::from(fpu.status_word()) | 0xffff_0000) << 32);
                env |= u128::from(u32::from(full_tags(&fpu)) | 0xffff_0000) << 64;
                if !self.fpu_write(addr, 16, env) || !self.fpu_write(addr + 16, 12, 0) {
                    return;
                }
                if op == 0xdd {
                    for i in 0..8 {
                        let r = fpu.regs[fpu.phys(i)];
                        if !self.fpu_write(addr + 28 + i as u64 * 10, 10, r) {
                            return;
                        }
                    }
                    fpu = Fpu::default();
                } else {
                    fpu.cw |= 0x3f;
                }
            }
            // FBLD / FBSTP (packed decimal): rare; an 18-digit value.
            (0xdf, 4) => {
                let Some(raw) = self.fpu_read(addr, 10) else {
                    return;
                };
                let mut n: i64 = 0;
                for i in (0..9).rev() {
                    let byte = (raw >> (i * 8)) as u8;
                    n = n * 100 + i64::from(byte >> 4) * 10 + i64::from(byte & 15);
                }
                if (raw >> 79) & 1 == 1 {
                    n = -n;
                }
                fpu.push(Fpu::from_int(n));
            }
            (0xdf, 6) => {
                let v = fpu.st(0).unwrap_or(INDEFINITE);
                let n = fpu.int_of(v, 64, fpu.round()) as i64;
                let (negative, mut m) = (n < 0, n.unsigned_abs());
                let mut out: u128 = 0;
                for i in 0..9 {
                    let d = (m % 100) as u128;
                    m /= 100;
                    out |= (((d / 10) << 4) | (d % 10)) << (i * 8);
                }
                if negative {
                    out |= 1 << 79;
                }
                if !self.fpu_write(addr, 10, out) {
                    return;
                }
                fpu.pop();
            }
            _ => {
                let _ = rm;
            }
        }
        self.fpu = fpu;
    }

    pub(super) fn x87_register(&mut self, op: u8, ext: u8, i: usize) {
        let mut fpu = self.fpu;
        match (op, ext) {
            // ST0 = ST0 op ST(i); FCOM/FCOMP ST(i).
            (0xd8, _) => match (fpu.st(0), fpu.st(i)) {
                (Some(a), Some(b)) => match ext {
                    2 | 3 => {
                        let c = fpu.compare(a, b, false);
                        fpu.set_conditions(c);
                        if ext == 3 {
                            fpu.pop();
                        }
                    }
                    _ => {
                        let r = fpu.apply(ext, a, b);
                        fpu.set_st(0, r);
                    }
                },
                _ => {
                    if ext == 2 || ext == 3 {
                        fpu.set_conditions(Cmp::Unordered);
                        if ext == 3 {
                            fpu.pop();
                        }
                    } else {
                        fpu.set_st(0, INDEFINITE);
                    }
                }
            },
            // ST(i) = ST(i) op ST0, the `p` forms then pop; FCOMPP (DE D9).
            (0xdc | 0xde, _) => {
                if op == 0xde && ext == 3 {
                    if i == 1 {
                        match (fpu.st(0), fpu.st(1)) {
                            (Some(a), Some(b)) => {
                                let c = fpu.compare(a, b, false);
                                fpu.set_conditions(c);
                            }
                            _ => fpu.set_conditions(Cmp::Unordered),
                        }
                        fpu.pop();
                        fpu.pop();
                    }
                } else if ext == 2 || ext == 3 {
                    // DC D0+i / D8+i are aliases of FCOM / FCOMP.
                    let c = match (fpu.st(0), fpu.st(i)) {
                        (Some(a), Some(b)) => fpu.compare(a, b, false),
                        _ => Cmp::Unordered,
                    };
                    fpu.set_conditions(c);
                    if ext == 3 || op == 0xde {
                        fpu.pop();
                    }
                } else {
                    // In these forms SUB/SUBR and DIV/DIVR are swapped relative to D8.
                    let swapped = match ext {
                        4 => 5,
                        5 => 4,
                        6 => 7,
                        7 => 6,
                        e => e,
                    };
                    let r = match (fpu.st(i), fpu.st(0)) {
                        (Some(a), Some(b)) => fpu.apply(swapped, a, b),
                        _ => INDEFINITE,
                    };
                    fpu.set_st(i, r);
                    if op == 0xde {
                        fpu.pop();
                    }
                }
            }
            (0xd9, 0) => {
                let v = fpu.st(i).unwrap_or(INDEFINITE);
                fpu.push(v);
            }
            (0xd9, 1) => {
                // FXCH: an empty register reads as the indefinite.
                let a = fpu.st(0).unwrap_or(INDEFINITE);
                let b = fpu.st(i).unwrap_or(INDEFINITE);
                fpu.set_st(0, b);
                fpu.set_st(i, a);
                fpu.sw &= !C1;
            }
            (0xd9, 2) => {} // FNOP
            (0xd9, 4) => match i {
                0 | 1 => {
                    // FCHS flips the sign and FABS clears it, whatever the value: no
                    // exception, and a NaN is not quieted.
                    if let Some(v) = fpu.st(0) {
                        fpu.set_st(
                            0,
                            if i == 0 {
                                v ^ (1 << 79)
                            } else {
                                v & !(1 << 79)
                            },
                        );
                    }
                    fpu.sw &= !C1;
                }
                4 => {
                    // FTST: compare ST0 with +0.
                    let c = match fpu.st(0) {
                        Some(v) => fpu.compare(v, 0, false),
                        None => Cmp::Unordered,
                    };
                    fpu.set_conditions(c);
                }
                5 => {
                    // FXAM: classify ST0 (C3 C2 C0) with its sign in C1.
                    let empty = fpu.is_empty(0);
                    let v = fpu.regs[fpu.phys(0)];
                    let class = if empty {
                        C3 | C0
                    } else if is_unsupported(v) {
                        0
                    } else if is_nan(v) {
                        C0
                    } else if exp_of(v) == 0x7fff {
                        C2 | C0
                    } else if v & ((1 << 79) - 1) == 0 {
                        C3
                    } else if exp_of(v) == 0 {
                        C3 | C2
                    } else {
                        C2
                    };
                    fpu.sw &= !CONDITIONS;
                    fpu.sw |= class | if (v >> 79) & 1 == 1 { C1 } else { 0 };
                }
                _ => {}
            },
            (0xd9, 5) => {
                let v = constant(i as u8, fpu.round());
                fpu.sw &= !C1;
                fpu.push(v);
            }
            (0xd9, 6 | 7) => self.x87_function(&mut fpu, ext, i),
            // FCMOVcc: DA C0 B, C8 E, D0 BE, D8 U; DB the negations.
            (0xda | 0xdb, 0..=3) => {
                let f = self.rflags;
                let cond = match ext {
                    0 => f & flag::CF != 0,
                    1 => f & flag::ZF != 0,
                    2 => f & (flag::CF | flag::ZF) != 0,
                    _ => f & flag::PF != 0,
                };
                if cond == (op == 0xda) {
                    if let (Some(_), Some(v)) = (fpu.st(0), fpu.st(i)) {
                        fpu.set_st(0, v);
                    }
                }
            }
            (0xda, 5) if i == 1 => {
                // FUCOMPP.
                let c = match (fpu.st(0), fpu.st(1)) {
                    (Some(a), Some(b)) => fpu.compare(a, b, true),
                    _ => Cmp::Unordered,
                };
                fpu.set_conditions(c);
                fpu.pop();
                fpu.pop();
            }
            (0xdb, 4) => match i {
                2 => {
                    fpu.sw &= !(IE | DE | ZE | OE | UE | PE | SF | ES | B); // FNCLEX
                    fpu.pending = 0;
                }
                3 => fpu = Fpu::default(), // FNINIT
                _ => {}                    // FENI, FDISI, FSETPM: no-ops
            },
            // FUCOMI / FCOMI (DB), and their popping forms (DF): ZF PF CF.
            (0xdb | 0xdf, 5 | 6) => {
                let c = match (fpu.st(0), fpu.st(i)) {
                    (Some(a), Some(b)) => fpu.compare(a, b, ext == 5),
                    _ => Cmp::Unordered,
                };
                let (zf, pf, cf) = match c {
                    Cmp::Greater => (false, false, false),
                    Cmp::Less => (false, false, true),
                    Cmp::Equal => (true, false, false),
                    Cmp::Unordered => (true, true, true),
                };
                self.rflags &= !(flag::ZF | flag::PF | flag::CF | flag::OF | flag::SF | flag::AF);
                self.rflags |= if zf { flag::ZF } else { 0 }
                    | if pf { flag::PF } else { 0 }
                    | if cf { flag::CF } else { 0 };
                fpu.sw &= !C1;
                if op == 0xdf {
                    fpu.pop();
                }
            }
            (0xdd, 0) | (0xdf, 0) => {
                // FFREE (and FFREEP, which then pops).
                let p = fpu.phys(i);
                fpu.used &= !(1 << p);
                if op == 0xdf {
                    fpu.pop();
                }
            }
            (0xdd, 2 | 3) => {
                // FST / FSTP ST(i).
                if let Some(v) = fpu.st(0) {
                    fpu.set_st(i, v);
                } else {
                    fpu.set_st(i, INDEFINITE);
                }
                if ext == 3 {
                    fpu.pop();
                }
            }
            (0xdd, 4 | 5) => {
                // FUCOM / FUCOMP ST(i).
                let c = match (fpu.st(0), fpu.st(i)) {
                    (Some(a), Some(b)) => fpu.compare(a, b, true),
                    _ => Cmp::Unordered,
                };
                fpu.set_conditions(c);
                if ext == 5 {
                    fpu.pop();
                }
            }
            (0xdf, 4) if i == 0 => {
                // FNSTSW AX.
                let sw = fpu.status_word();
                self.r[RAX] = (self.r[RAX] & !0xffff) | u64::from(sw);
            }
            _ => {}
        }
        self.fpu = fpu;
    }

    /// D9 F0 to D9 FF: the functions of ST0 (and ST1).
    fn x87_function(&mut self, fpu: &mut Fpu, ext: u8, i: usize) {
        let code = (ext - 6) * 8 + i as u8;
        let round = fpu.round();
        match code {
            0 => {
                // F2XM1: 2^x - 1.
                if let Some(v) = fpu.st(0) {
                    fpu.check(v);
                    let r = if is_nan(v) {
                        quiet(v)
                    } else {
                        fpu.raise(PE);
                        from_f64(libm::exp2(as_f64(v)) - 1.0)
                    };
                    fpu.set_st(0, r);
                }
            }
            1 | 9 => {
                // FYL2X: ST1 * log2(ST0); FYL2XP1: ST1 * log2(ST0 + 1); then pop.
                if let (Some(x), Some(y)) = (fpu.st(0), fpu.st(1)) {
                    fpu.check(x);
                    fpu.check(y);
                    let r = if is_nan(x) || is_nan(y) {
                        quiet(if is_nan(x) { x } else { y })
                    } else {
                        let xf = as_f64(x);
                        let l = if code == 1 {
                            libm::log2(xf)
                        } else {
                            libm::log1p(xf) / core::f64::consts::LN_2
                        };
                        if (code == 1 && xf < 0.0) || l.is_nan() {
                            fpu.raise(IE);
                            INDEFINITE
                        } else {
                            if code == 1 && xf == 0.0 {
                                fpu.raise(ZE);
                            } else {
                                fpu.raise(PE);
                            }
                            from_f64(as_f64(y) * l)
                        }
                    };
                    fpu.set_st(1, r);
                }
                fpu.pop();
            }
            2 => {
                // FPTAN: tan, then push 1.
                if let Some(v) = fpu.st(0) {
                    fpu.check(v);
                    fpu.sw &= !C2;
                    fpu.raise(PE);
                    fpu.set_st(0, from_f64(libm::tan(as_f64(v))));
                    fpu.push(constant(0, round));
                }
            }
            3 => {
                // FPATAN: atan2(ST1, ST0) in ST1, then pop.
                if let (Some(x), Some(y)) = (fpu.st(0), fpu.st(1)) {
                    fpu.check(x);
                    fpu.check(y);
                    fpu.raise(PE);
                    fpu.set_st(1, from_f64(libm::atan2(as_f64(y), as_f64(x))));
                }
                fpu.pop();
            }
            4 => {
                // FXTRACT: ST0 becomes its exponent, and its significand is pushed.
                if let Some(v) = fpu.st(0) {
                    fpu.check(v);
                    let x = f80(v);
                    if x.is_zero() {
                        fpu.raise(ZE);
                        let inf = F80::INFINITY.to_bits() | (1 << 79);
                        fpu.set_st(0, inf);
                        fpu.push(v);
                    } else if is_nan(v) || x.is_infinite() {
                        let s = if is_nan(v) { quiet(v) } else { v };
                        fpu.set_st(
                            0,
                            if x.is_infinite() {
                                F80::INFINITY.to_bits()
                            } else {
                                s
                            },
                        );
                        fpu.push(s);
                    } else {
                        let e = x.ilogb();
                        fpu.set_st(0, Fpu::from_int(i64::from(e)));
                        fpu.push(x.scalbn(-e).to_bits());
                    }
                }
            }
            5 | 8 => {
                // FPREM1 (IEEE remainder) and FPREM (truncated): C2 clear when complete,
                // the quotient's low three bits in C0 C3 C1.
                if let (Some(a), Some(b)) = (fpu.st(0), fpu.st(1)) {
                    fpu.check2(a, b);
                    fpu.sw &= !CONDITIONS;
                    if is_unsupported(a) || is_unsupported(b) {
                        fpu.set_st(0, INDEFINITE);
                    } else if is_nan(a) || is_nan(b) {
                        let r = fpu.arith(a, b, |x, _, _| StatusAnd {
                            status: Status::OK,
                            value: x,
                        });
                        fpu.set_st(0, r);
                    } else {
                        let (x, y) = (f80(a), f80(b));
                        if x.is_infinite() || y.is_zero() {
                            fpu.raise(IE);
                            fpu.set_st(0, INDEFINITE);
                        } else if y.is_infinite() || x.is_zero() {
                            // The remainder is x itself.
                        } else {
                            let d = x.ilogb() - y.ilogb();
                            if d >= 64 {
                                // Partial: reduce by y times a power of two that leaves an
                                // exponent difference of 32 to 63 (32 + d mod 32 on the
                                // processors measured; the SDM leaves it to the implementation).
                                let yy = y.scalbn(d - (32 + d % 32));
                                let r = x.c_fmod(yy).value;
                                fpu.set_st(0, r.to_bits());
                                fpu.sw |= C2;
                            } else {
                                let r = if code == 8 {
                                    x.c_fmod(y).value
                                } else {
                                    x.ieee_rem(y).value
                                };
                                let qi = quotient_bits(x, y, d, code == 5);
                                if qi & 4 != 0 {
                                    fpu.sw |= C0;
                                }
                                if qi & 2 != 0 {
                                    fpu.sw |= C3;
                                }
                                if qi & 1 != 0 {
                                    fpu.sw |= C1;
                                }
                                fpu.set_st(0, r.to_bits());
                            }
                        }
                    }
                }
            }
            6 => fpu.top = (fpu.top + 7) & 7, // FDECSTP
            7 => fpu.top = (fpu.top + 1) & 7, // FINCSTP
            10 => {
                if let Some(v) = fpu.st(0) {
                    let r = fpu.sqrt(v);
                    fpu.set_st(0, r);
                }
            }
            11 => {
                // FSINCOS: ST0 becomes sin, cos is pushed.
                if let Some(v) = fpu.st(0) {
                    fpu.check(v);
                    fpu.sw &= !C2;
                    fpu.raise(PE);
                    let x = as_f64(v);
                    fpu.set_st(0, from_f64(libm::sin(x)));
                    fpu.push(from_f64(libm::cos(x)));
                }
            }
            12 => {
                // FRNDINT: round to an integer in the current mode, exactly.
                if let Some(v) = fpu.st(0) {
                    let r = match fpu.unary(v) {
                        Err(r) => r,
                        Ok(()) => {
                            let StatusAnd { status, value } = f80(v).round_to_integral(round);
                            fpu.raise_status(status);
                            value.to_bits()
                        }
                    };
                    fpu.set_st(0, r);
                }
            }
            13 => {
                // FSCALE: ST0 * 2^trunc(ST1), exactly.
                if let (Some(a), Some(b)) = (fpu.st(0), fpu.st(1)) {
                    let r = fpu.arith(a, b, |x, y, r| {
                        let n = y.round_to_integral(Round::TowardZero).value;
                        let mut exact = false;
                        let k = n.to_i128_r(32, Round::TowardZero, &mut exact).value as i32;
                        if n.is_infinite() {
                            // By an infinite factor: an infinity or a zero, and no exception;
                            // but infinity times 2^-inf and zero times 2^+inf are invalid.
                            if (x.is_infinite() && n.is_negative())
                                || (x.is_zero() && !n.is_negative())
                            {
                                return StatusAnd {
                                    status: Status::INVALID_OP,
                                    value: F80::NAN,
                                };
                            }
                            let value = x.scalbn(if n.is_negative() { -40000 } else { 40000 });
                            return StatusAnd {
                                status: Status::OK,
                                value,
                            };
                        }
                        let k = k.clamp(-40000, 40000);
                        let value = x.scalbn_r(k, r);
                        let mut status = Status::OK;
                        if value.is_infinite() && !x.is_infinite() {
                            status |= Status::OVERFLOW | Status::INEXACT;
                        } else if !x.is_zero() && !x.is_infinite() && value.scalbn(-k) != x {
                            status |= Status::INEXACT;
                            if value.is_zero() || value.is_denormal() {
                                status |= Status::UNDERFLOW;
                            }
                        }
                        StatusAnd { status, value }
                    });
                    fpu.set_st(0, r);
                }
            }
            14 | 15 => {
                // FSIN / FCOS.
                if let Some(v) = fpu.st(0) {
                    fpu.check(v);
                    fpu.sw &= !C2;
                    fpu.raise(PE);
                    let x = as_f64(v);
                    fpu.set_st(
                        0,
                        from_f64(if code == 14 {
                            libm::sin(x)
                        } else {
                            libm::cos(x)
                        }),
                    );
                }
            }
            _ => {}
        }
    }

    /// The x87 part of the FXSAVE area: FCW, FSW, the abridged tags, and the eight registers.
    pub(super) fn fxsave_x87(&mut self, addr: u64) {
        let f = self.fpu;
        let abridged = (0..8).fold(0u64, |m, p| m | (u64::from((f.used >> p) & 1) << p));
        self.wr(
            addr,
            8,
            u64::from(f.cw) | (u64::from(f.status_word()) << 16) | (abridged << 32),
        );
        self.wr(addr + 8, 8, 0); // FIP
        self.wr(addr + 16, 8, 0); // FDP
        for i in 0..8u64 {
            let r = f.regs[f.phys(i as usize)];
            self.wr(addr + 32 + i * 16, 8, r as u64);
            self.wr(addr + 40 + i * 16, 8, (r >> 64) as u64 & 0xffff);
        }
    }

    /// The x87 part of FXRSTOR.
    pub(super) fn fxrstor_x87(&mut self, addr: u64) {
        let head = self.rd(addr, 8);
        let mut regs = [0u128; 8];
        for (i, r) in regs.iter_mut().enumerate() {
            let lo = self.rd(addr + 32 + i as u64 * 16, 8);
            let hi = self.rd(addr + 40 + i as u64 * 16, 2);
            *r = u128::from(lo) | (u128::from(hi) << 64);
        }
        if self.fault.is_some() {
            return;
        }
        let mut f = Fpu {
            cw: head as u16,
            used: (head >> 32) as u8,
            ..Fpu::default()
        };
        f.set_status_word((head >> 16) as u16);
        for (i, r) in regs.into_iter().enumerate() {
            let p = f.phys(i);
            f.regs[p] = r;
        }
        self.fpu = f;
    }
}

/// The full tag word FNSTENV and FNSAVE write: per physical register 00 valid,
/// 01 zero, 10 special, 11 empty.
fn full_tags(f: &Fpu) -> u16 {
    let mut tags = 0u16;
    for p in 0..8 {
        let v = f.regs[p];
        let t = if f.used & (1 << p) == 0 {
            3
        } else if v & ((1 << 79) - 1) == 0 {
            1
        } else if exp_of(v) == 0x7fff || exp_of(v) == 0 || is_unsupported(v) {
            2
        } else {
            0
        };
        tags |= t << (p * 2);
    }
    tags
}

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "x64_fpu_tests.rs"]
mod tests;
