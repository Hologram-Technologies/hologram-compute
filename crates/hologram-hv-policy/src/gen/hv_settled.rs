#![no_std]
#![forbid(unsafe_code)]
use core::cmp::Ordering;

use core::sync::atomic::{AtomicU64, Ordering as Memory};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Overflow;

pub type R<T> = Result<T, Overflow>;

static WORK: AtomicU64 = AtomicU64::new(0);

pub fn tick(units: u64) { WORK.fetch_add(units, Memory::Relaxed); }

pub fn work() -> u64 { WORK.load(Memory::Relaxed) }

pub trait Same {
    fn same(&self, other: &Self) -> bool;
}

pub trait Key {
    fn key(&self, other: &Self) -> Ordering;
}

impl Same for bool {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for bool {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for u8 {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for u8 {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for u16 {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for u16 {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for u32 {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for u32 {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for u64 {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for u64 {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for i8 {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for i8 {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for i16 {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for i16 {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for i32 {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for i32 {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for i64 {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl Key for i64 {
    fn key(&self, other: &Self) -> Ordering { self.cmp(other) }
}

impl Same for Ordering {
    fn same(&self, other: &Self) -> bool { self == other }
}

impl<A: Key, B: Key> Key for (A, B) {
    fn key(&self, other: &Self) -> Ordering { match self.0.key(&other.0) { Ordering::Equal => self.1.key(&other.1), decided => decided, } }
}

pub fn equal<T: Same>(a: T, b: T) -> bool { a.same(&b) }

pub fn compare<T: Key>(a: T, b: T) -> Ordering { a.key(&b) }

pub fn nat_add(p0: u64, p1: u64) -> R<u64> {
    match u64::checked_add(p0, p1) {
        Some(v0) => {
            Ok(v0)
        }
        None => {
            Err::<u64, Overflow>(Overflow)
        }
    }
}

pub fn nat_sub(p0: u64, p1: u64) -> u64 {
    u64::saturating_sub(p0, p1)
}

pub fn nat_mul(p0: u64, p1: u64) -> R<u64> {
    match u64::checked_mul(p0, p1) {
        Some(v0) => {
            Ok(v0)
        }
        None => {
            Err::<u64, Overflow>(Overflow)
        }
    }
}

pub fn nat_quot(p0: u64, p1: u64, p2: u64) -> u64 {
    u64::checked_div(p0, p1).unwrap_or(p2)
}

pub fn nat_rem(p0: u64, p1: u64, p2: u64) -> u64 {
    u64::checked_rem(p0, p1).unwrap_or(p2)
}

pub fn nat_eq(p0: u64, p1: u64) -> bool {
    core::cmp::PartialEq::eq(&p0, &p1)
}

pub fn nat_le(p0: u64, p1: u64) -> bool {
    core::cmp::PartialOrd::le(&p0, &p1)
}

pub fn nat_lt(p0: u64, p1: u64) -> bool {
    core::cmp::PartialOrd::lt(&p0, &p1)
}

pub fn nat_succ(p0: u64) -> R<u64> {
    match u64::checked_add(p0, 1u64) {
        Some(v0) => {
            Ok(v0)
        }
        None => {
            Err::<u64, Overflow>(Overflow)
        }
    }
}

pub fn int_add(p0: i64, p1: i64) -> R<i64> {
    match i64::checked_add(p0, p1) {
        Some(v0) => {
            Ok(v0)
        }
        None => {
            Err::<i64, Overflow>(Overflow)
        }
    }
}

pub fn int_sub(p0: i64, p1: i64) -> R<i64> {
    match i64::checked_sub(p0, p1) {
        Some(v0) => {
            Ok(v0)
        }
        None => {
            Err::<i64, Overflow>(Overflow)
        }
    }
}

pub fn int_mul(p0: i64, p1: i64) -> R<i64> {
    match i64::checked_mul(p0, p1) {
        Some(v0) => {
            Ok(v0)
        }
        None => {
            Err::<i64, Overflow>(Overflow)
        }
    }
}

pub fn int_neg(p0: i64) -> R<i64> {
    match i64::checked_neg(p0) {
        Some(v0) => {
            Ok(v0)
        }
        None => {
            Err::<i64, Overflow>(Overflow)
        }
    }
}

pub fn int_quot(p0: i64, p1: i64, p2: i64) -> R<i64> {
    { let value = { let (a, b, z): (i64, i64, i64) = (p0, p1, p2); if b == 0 { Some(z) } else { a.checked_div(b) } }; match value {
        Some(v0) => {
            Ok(v0)
        }
        None => {
            Err::<i64, Overflow>(Overflow)
        }
    } }
}

pub fn int_rem(p0: i64, p1: i64, p2: i64) -> i64 {
    { let (a, b, z): (i64, i64, i64) = (p0, p1, p2); if b == 0 { z } else { a.wrapping_rem(b) } }
}

pub fn bool_not(p0: bool) -> bool {
    !p0
}

pub fn bool_and(p0: bool, p1: bool) -> bool {
    if p0 {
        p1
    } else {
        false
    }
}

pub fn bool_or(p0: bool, p1: bool) -> bool {
    if p0 {
        true
    } else {
        p1
    }
}

pub mod fixed_u8 {
    pub fn checked_add(p0: u8, p1: u8) -> Option<u8> {
        u8::checked_add(p0, p1)
    }

    pub fn checked_sub(p0: u8, p1: u8) -> Option<u8> {
        u8::checked_sub(p0, p1)
    }

    pub fn checked_mul(p0: u8, p1: u8) -> Option<u8> {
        u8::checked_mul(p0, p1)
    }

    pub fn checked_quot(p0: u8, p1: u8) -> Option<u8> {
        u8::checked_div(p0, p1)
    }

    pub fn bit_and(p0: u8, p1: u8) -> u8 {
        core::ops::BitAnd::bitand(p0, p1)
    }

    pub fn bit_or(p0: u8, p1: u8) -> u8 {
        core::ops::BitOr::bitor(p0, p1)
    }

    pub fn bit_xor(p0: u8, p1: u8) -> u8 {
        core::ops::BitXor::bitxor(p0, p1)
    }

    pub fn bit_not(p0: u8) -> u8 {
        core::ops::Not::not(p0)
    }

    pub fn shift_left(p0: u8, p1: u32) -> Option<u8> {
        u8::checked_shl(p0, p1)
    }

    pub fn shift_right(p0: u8, p1: u32) -> Option<u8> {
        u8::checked_shr(p0, p1)
    }

    pub fn convert(p0: i128) -> Option<u8> {
        u8::try_from(p0).ok()
    }
}

pub mod fixed_u16 {
    pub fn checked_add(p0: u16, p1: u16) -> Option<u16> {
        u16::checked_add(p0, p1)
    }

    pub fn checked_sub(p0: u16, p1: u16) -> Option<u16> {
        u16::checked_sub(p0, p1)
    }

    pub fn checked_mul(p0: u16, p1: u16) -> Option<u16> {
        u16::checked_mul(p0, p1)
    }

    pub fn checked_quot(p0: u16, p1: u16) -> Option<u16> {
        u16::checked_div(p0, p1)
    }

    pub fn bit_and(p0: u16, p1: u16) -> u16 {
        core::ops::BitAnd::bitand(p0, p1)
    }

    pub fn bit_or(p0: u16, p1: u16) -> u16 {
        core::ops::BitOr::bitor(p0, p1)
    }

    pub fn bit_xor(p0: u16, p1: u16) -> u16 {
        core::ops::BitXor::bitxor(p0, p1)
    }

    pub fn bit_not(p0: u16) -> u16 {
        core::ops::Not::not(p0)
    }

    pub fn shift_left(p0: u16, p1: u32) -> Option<u16> {
        u16::checked_shl(p0, p1)
    }

    pub fn shift_right(p0: u16, p1: u32) -> Option<u16> {
        u16::checked_shr(p0, p1)
    }

    pub fn convert(p0: i128) -> Option<u16> {
        u16::try_from(p0).ok()
    }
}

pub mod fixed_u32 {
    pub fn checked_add(p0: u32, p1: u32) -> Option<u32> {
        u32::checked_add(p0, p1)
    }

    pub fn checked_sub(p0: u32, p1: u32) -> Option<u32> {
        u32::checked_sub(p0, p1)
    }

    pub fn checked_mul(p0: u32, p1: u32) -> Option<u32> {
        u32::checked_mul(p0, p1)
    }

    pub fn checked_quot(p0: u32, p1: u32) -> Option<u32> {
        u32::checked_div(p0, p1)
    }

    pub fn bit_and(p0: u32, p1: u32) -> u32 {
        core::ops::BitAnd::bitand(p0, p1)
    }

    pub fn bit_or(p0: u32, p1: u32) -> u32 {
        core::ops::BitOr::bitor(p0, p1)
    }

    pub fn bit_xor(p0: u32, p1: u32) -> u32 {
        core::ops::BitXor::bitxor(p0, p1)
    }

    pub fn bit_not(p0: u32) -> u32 {
        core::ops::Not::not(p0)
    }

    pub fn shift_left(p0: u32, p1: u32) -> Option<u32> {
        u32::checked_shl(p0, p1)
    }

    pub fn shift_right(p0: u32, p1: u32) -> Option<u32> {
        u32::checked_shr(p0, p1)
    }

    pub fn convert(p0: i128) -> Option<u32> {
        u32::try_from(p0).ok()
    }
}

pub mod fixed_u64 {
    pub fn checked_add(p0: u64, p1: u64) -> Option<u64> {
        u64::checked_add(p0, p1)
    }

    pub fn checked_sub(p0: u64, p1: u64) -> Option<u64> {
        u64::checked_sub(p0, p1)
    }

    pub fn checked_mul(p0: u64, p1: u64) -> Option<u64> {
        u64::checked_mul(p0, p1)
    }

    pub fn checked_quot(p0: u64, p1: u64) -> Option<u64> {
        u64::checked_div(p0, p1)
    }

    pub fn bit_and(p0: u64, p1: u64) -> u64 {
        core::ops::BitAnd::bitand(p0, p1)
    }

    pub fn bit_or(p0: u64, p1: u64) -> u64 {
        core::ops::BitOr::bitor(p0, p1)
    }

    pub fn bit_xor(p0: u64, p1: u64) -> u64 {
        core::ops::BitXor::bitxor(p0, p1)
    }

    pub fn bit_not(p0: u64) -> u64 {
        core::ops::Not::not(p0)
    }

    pub fn shift_left(p0: u64, p1: u32) -> Option<u64> {
        u64::checked_shl(p0, p1)
    }

    pub fn shift_right(p0: u64, p1: u32) -> Option<u64> {
        u64::checked_shr(p0, p1)
    }

    pub fn convert(p0: i128) -> Option<u64> {
        u64::try_from(p0).ok()
    }
}

pub mod fixed_i8 {
    pub fn checked_add(p0: i8, p1: i8) -> Option<i8> {
        i8::checked_add(p0, p1)
    }

    pub fn checked_sub(p0: i8, p1: i8) -> Option<i8> {
        i8::checked_sub(p0, p1)
    }

    pub fn checked_mul(p0: i8, p1: i8) -> Option<i8> {
        i8::checked_mul(p0, p1)
    }

    pub fn checked_quot(p0: i8, p1: i8) -> Option<i8> {
        i8::checked_div(p0, p1)
    }

    pub fn bit_and(p0: i8, p1: i8) -> i8 {
        core::ops::BitAnd::bitand(p0, p1)
    }

    pub fn bit_or(p0: i8, p1: i8) -> i8 {
        core::ops::BitOr::bitor(p0, p1)
    }

    pub fn bit_xor(p0: i8, p1: i8) -> i8 {
        core::ops::BitXor::bitxor(p0, p1)
    }

    pub fn bit_not(p0: i8) -> i8 {
        core::ops::Not::not(p0)
    }

    pub fn shift_left(p0: i8, p1: u32) -> Option<i8> {
        i8::checked_shl(p0, p1)
    }

    pub fn shift_right(p0: i8, p1: u32) -> Option<i8> {
        i8::checked_shr(p0, p1)
    }

    pub fn convert(p0: i128) -> Option<i8> {
        i8::try_from(p0).ok()
    }
}

pub fn checked_neg_i8(p0: i8) -> Option<i8> {
    i8::checked_neg(p0)
}

pub mod fixed_i16 {
    pub fn checked_add(p0: i16, p1: i16) -> Option<i16> {
        i16::checked_add(p0, p1)
    }

    pub fn checked_sub(p0: i16, p1: i16) -> Option<i16> {
        i16::checked_sub(p0, p1)
    }

    pub fn checked_mul(p0: i16, p1: i16) -> Option<i16> {
        i16::checked_mul(p0, p1)
    }

    pub fn checked_quot(p0: i16, p1: i16) -> Option<i16> {
        i16::checked_div(p0, p1)
    }

    pub fn bit_and(p0: i16, p1: i16) -> i16 {
        core::ops::BitAnd::bitand(p0, p1)
    }

    pub fn bit_or(p0: i16, p1: i16) -> i16 {
        core::ops::BitOr::bitor(p0, p1)
    }

    pub fn bit_xor(p0: i16, p1: i16) -> i16 {
        core::ops::BitXor::bitxor(p0, p1)
    }

    pub fn bit_not(p0: i16) -> i16 {
        core::ops::Not::not(p0)
    }

    pub fn shift_left(p0: i16, p1: u32) -> Option<i16> {
        i16::checked_shl(p0, p1)
    }

    pub fn shift_right(p0: i16, p1: u32) -> Option<i16> {
        i16::checked_shr(p0, p1)
    }

    pub fn convert(p0: i128) -> Option<i16> {
        i16::try_from(p0).ok()
    }
}

pub fn checked_neg_i16(p0: i16) -> Option<i16> {
    i16::checked_neg(p0)
}

pub mod fixed_i32 {
    pub fn checked_add(p0: i32, p1: i32) -> Option<i32> {
        i32::checked_add(p0, p1)
    }

    pub fn checked_sub(p0: i32, p1: i32) -> Option<i32> {
        i32::checked_sub(p0, p1)
    }

    pub fn checked_mul(p0: i32, p1: i32) -> Option<i32> {
        i32::checked_mul(p0, p1)
    }

    pub fn checked_quot(p0: i32, p1: i32) -> Option<i32> {
        i32::checked_div(p0, p1)
    }

    pub fn bit_and(p0: i32, p1: i32) -> i32 {
        core::ops::BitAnd::bitand(p0, p1)
    }

    pub fn bit_or(p0: i32, p1: i32) -> i32 {
        core::ops::BitOr::bitor(p0, p1)
    }

    pub fn bit_xor(p0: i32, p1: i32) -> i32 {
        core::ops::BitXor::bitxor(p0, p1)
    }

    pub fn bit_not(p0: i32) -> i32 {
        core::ops::Not::not(p0)
    }

    pub fn shift_left(p0: i32, p1: u32) -> Option<i32> {
        i32::checked_shl(p0, p1)
    }

    pub fn shift_right(p0: i32, p1: u32) -> Option<i32> {
        i32::checked_shr(p0, p1)
    }

    pub fn convert(p0: i128) -> Option<i32> {
        i32::try_from(p0).ok()
    }
}

pub fn checked_neg_i32(p0: i32) -> Option<i32> {
    i32::checked_neg(p0)
}

pub mod fixed_i64 {
    pub fn checked_add(p0: i64, p1: i64) -> Option<i64> {
        i64::checked_add(p0, p1)
    }

    pub fn checked_sub(p0: i64, p1: i64) -> Option<i64> {
        i64::checked_sub(p0, p1)
    }

    pub fn checked_mul(p0: i64, p1: i64) -> Option<i64> {
        i64::checked_mul(p0, p1)
    }

    pub fn checked_quot(p0: i64, p1: i64) -> Option<i64> {
        i64::checked_div(p0, p1)
    }

    pub fn bit_and(p0: i64, p1: i64) -> i64 {
        core::ops::BitAnd::bitand(p0, p1)
    }

    pub fn bit_or(p0: i64, p1: i64) -> i64 {
        core::ops::BitOr::bitor(p0, p1)
    }

    pub fn bit_xor(p0: i64, p1: i64) -> i64 {
        core::ops::BitXor::bitxor(p0, p1)
    }

    pub fn bit_not(p0: i64) -> i64 {
        core::ops::Not::not(p0)
    }

    pub fn shift_left(p0: i64, p1: u32) -> Option<i64> {
        i64::checked_shl(p0, p1)
    }

    pub fn shift_right(p0: i64, p1: u32) -> Option<i64> {
        i64::checked_shr(p0, p1)
    }

    pub fn convert(p0: i128) -> Option<i64> {
        i64::try_from(p0).ok()
    }
}

pub fn checked_neg_i64(p0: i64) -> Option<i64> {
    i64::checked_neg(p0)
}

pub fn f0(v0: u64, v1: u64) -> u64 {
    if f1(v0, v1) {
        v1
    } else {
        f2(v0)
    }
}

pub fn f1(v0: u64, v1: u64) -> bool {
    let a1 = 0u64;
    let a2 = v0;
    if if nat_lt(a1, a2) {
        let a3 = v0;
        let a4 = 17u64;
        nat_lt(a3, a4)
    } else {
        false
    } {
        let a5 = v1;
        let a6 = 2u64;
        nat_lt(a5, a6)
    } else {
        let a7 = v0;
        let a8 = 17u64;
        if if nat_eq(a7, a8) {
            true
        } else {
            let a9 = v0;
            let a10 = 24u64;
            if nat_eq(a9, a10) {
                true
            } else {
                let a11 = v0;
                let a12 = 29u64;
                if nat_eq(a11, a12) {
                    true
                } else {
                    let a13 = v0;
                    let a14 = 31u64;
                    if nat_eq(a13, a14) {
                        true
                    } else {
                        let a15 = v0;
                        let a16 = 35u64;
                        if nat_eq(a15, a16) {
                            true
                        } else {
                            let a17 = v0;
                            let a18 = 42u64;
                            if nat_eq(a17, a18) {
                                true
                            } else {
                                let a19 = v0;
                                let a20 = 45u64;
                                nat_eq(a19, a20)
                            }
                        }
                    }
                }
            }
        } {
            let a21 = v1;
            let a22 = 2u64;
            nat_lt(a21, a22)
        } else {
            let a23 = v0;
            let a24 = 18u64;
            if if nat_eq(a23, a24) {
                true
            } else {
                let a25 = v0;
                let a26 = 20u64;
                nat_eq(a25, a26)
            } {
                let a27 = v1;
                let a28 = 6u64;
                nat_lt(a27, a28)
            } else {
                let a29 = v0;
                let a30 = 19u64;
                if nat_eq(a29, a30) {
                    let a31 = v1;
                    let a32 = 7u64;
                    nat_lt(a31, a32)
                } else {
                    let a33 = v0;
                    let a34 = 21u64;
                    if if nat_eq(a33, a34) {
                        true
                    } else {
                        let a35 = v0;
                        let a36 = 22u64;
                        if nat_eq(a35, a36) {
                            true
                        } else {
                            let a37 = v0;
                            let a38 = 25u64;
                            if nat_eq(a37, a38) {
                                true
                            } else {
                                let a39 = v0;
                                let a40 = 28u64;
                                if nat_eq(a39, a40) {
                                    true
                                } else {
                                    let a41 = v0;
                                    let a42 = 36u64;
                                    if nat_eq(a41, a42) {
                                        true
                                    } else {
                                        let a43 = v0;
                                        let a44 = 47u64;
                                        nat_eq(a43, a44)
                                    }
                                }
                            }
                        }
                    } {
                        let a45 = v1;
                        let a46 = 4u64;
                        nat_lt(a45, a46)
                    } else {
                        let a47 = v0;
                        let a48 = 23u64;
                        if if nat_eq(a47, a48) {
                            true
                        } else {
                            let a49 = v0;
                            let a50 = 26u64;
                            if nat_eq(a49, a50) {
                                true
                            } else {
                                let a51 = v0;
                                let a52 = 27u64;
                                if nat_eq(a51, a52) {
                                    true
                                } else {
                                    let a53 = v0;
                                    let a54 = 34u64;
                                    if nat_eq(a53, a54) {
                                        true
                                    } else {
                                        let a55 = v0;
                                        let a56 = 49u64;
                                        if nat_eq(a55, a56) {
                                            true
                                        } else {
                                            let a57 = v0;
                                            let a58 = 50u64;
                                            if nat_eq(a57, a58) {
                                                true
                                            } else {
                                                let a59 = v0;
                                                let a60 = 53u64;
                                                if nat_eq(a59, a60) {
                                                    true
                                                } else {
                                                    let a61 = v0;
                                                    let a62 = 54u64;
                                                    nat_eq(a61, a62)
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } {
                            let a63 = v1;
                            let a64 = 3u64;
                            nat_lt(a63, a64)
                        } else {
                            let a65 = v0;
                            let a66 = 30u64;
                            if if nat_eq(a65, a66) {
                                true
                            } else {
                                let a67 = v0;
                                let a68 = 46u64;
                                if nat_eq(a67, a68) {
                                    true
                                } else {
                                    let a69 = v0;
                                    let a70 = 56u64;
                                    nat_eq(a69, a70)
                                }
                            } {
                                let a71 = v1;
                                let a72 = 5u64;
                                nat_lt(a71, a72)
                            } else {
                                let a73 = v0;
                                let a74 = 32u64;
                                if nat_eq(a73, a74) {
                                    let a75 = v1;
                                    let a76 = 4u64;
                                    if nat_lt(a75, a76) {
                                        true
                                    } else {
                                        let a77 = v1;
                                        let a78 = 5u64;
                                        nat_eq(a77, a78)
                                    }
                                } else {
                                    let a79 = v0;
                                    let a80 = 33u64;
                                    if nat_eq(a79, a80) {
                                        let a81 = 2u64;
                                        let a82 = v1;
                                        if if nat_lt(a81, a82) {
                                            let a83 = v1;
                                            let a84 = 6u64;
                                            nat_lt(a83, a84)
                                        } else {
                                            false
                                        } {
                                            true
                                        } else {
                                            let a85 = v1;
                                            let a86 = 0u64;
                                            nat_eq(a85, a86)
                                        }
                                    } else {
                                        let a87 = v0;
                                        let a88 = 37u64;
                                        if if nat_eq(a87, a88) {
                                            true
                                        } else {
                                            let a89 = v0;
                                            let a90 = 40u64;
                                            if nat_eq(a89, a90) {
                                                true
                                            } else {
                                                let a91 = v0;
                                                let a92 = 41u64;
                                                nat_eq(a91, a92)
                                            }
                                        } {
                                            let a93 = 0u64;
                                            let a94 = v1;
                                            if nat_lt(a93, a94) {
                                                let a95 = v1;
                                                let a96 = 3u64;
                                                nat_lt(a95, a96)
                                            } else {
                                                false
                                            }
                                        } else {
                                            let a97 = v0;
                                            let a98 = 38u64;
                                            if if nat_eq(a97, a98) {
                                                true
                                            } else {
                                                let a99 = v0;
                                                let a100 = 39u64;
                                                nat_eq(a99, a100)
                                            } {
                                                let a101 = v1;
                                                let a102 = 0u64;
                                                if nat_eq(a101, a102) {
                                                    true
                                                } else {
                                                    let a103 = v1;
                                                    let a104 = 512u64;
                                                    if nat_eq(a103, a104) {
                                                        true
                                                    } else {
                                                        let a105 = v1;
                                                        let a106 = 4096u64;
                                                        nat_eq(a105, a106)
                                                    }
                                                }
                                            } else {
                                                let a107 = v0;
                                                let a108 = 43u64;
                                                if nat_eq(a107, a108) {
                                                    let a109 = 5u64;
                                                    let a110 = v1;
                                                    if if nat_lt(a109, a110) {
                                                        let a111 = v1;
                                                        let a112 = 8u64;
                                                        nat_lt(a111, a112)
                                                    } else {
                                                        false
                                                    } {
                                                        true
                                                    } else {
                                                        let a113 = v1;
                                                        let a114 = 1u64;
                                                        nat_eq(a113, a114)
                                                    }
                                                } else {
                                                    let a115 = v0;
                                                    let a116 = 44u64;
                                                    if nat_eq(a115, a116) {
                                                        let a117 = 0u64;
                                                        let a118 = v1;
                                                        if nat_lt(a117, a118) {
                                                            let a119 = v1;
                                                            let a120 = 4u64;
                                                            nat_lt(a119, a120)
                                                        } else {
                                                            false
                                                        }
                                                    } else {
                                                        let a121 = v0;
                                                        let a122 = 48u64;
                                                        if nat_eq(a121, a122) {
                                                            let a123 = 19u64;
                                                            let a124 = v1;
                                                            if if nat_lt(a123, a124) {
                                                                let a125 = v1;
                                                                let a126 = 23u64;
                                                                nat_lt(a125, a126)
                                                            } else {
                                                                false
                                                            } {
                                                                true
                                                            } else {
                                                                let a127 = v1;
                                                                let a128 = 0u64;
                                                                nat_eq(a127, a128)
                                                            }
                                                        } else {
                                                            let a129 = v0;
                                                            let a130 = 51u64;
                                                            if nat_eq(a129, a130) {
                                                                let a131 = v1;
                                                                let a132 = 23u64;
                                                                if nat_eq(a131, a132) {
                                                                    true
                                                                } else {
                                                                    let a133 = v1;
                                                                    let a134 = 0u64;
                                                                    nat_eq(a133, a134)
                                                                }
                                                            } else {
                                                                let a135 = v0;
                                                                let a136 = 52u64;
                                                                if nat_eq(a135, a136) {
                                                                    let a137 = 11u64;
                                                                    let a138 = v1;
                                                                    if if nat_lt(a137, a138) {
                                                                        let a139 = v1;
                                                                        let a140 = 14u64;
                                                                        nat_lt(a139, a140)
                                                                    } else {
                                                                        false
                                                                    } {
                                                                        true
                                                                    } else {
                                                                        let a141 = v1;
                                                                        let a142 = 0u64;
                                                                        if nat_eq(a141, a142) {
                                                                            true
                                                                        } else {
                                                                            let a143 = v1;
                                                                            let a144 = 8u64;
                                                                            if nat_eq(a143, a144) {
                                                                                true
                                                                            } else {
                                                                                let a145 = v1;
                                                                                let a146 = 15u64;
                                                                                if nat_eq(a145, a146) {
                                                                                    true
                                                                                } else {
                                                                                    let a147 = v1;
                                                                                    let a148 = 100u64;
                                                                                    nat_eq(a147, a148)
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                } else {
                                                                    let a149 = v0;
                                                                    let a150 = 55u64;
                                                                    if nat_eq(a149, a150) {
                                                                        let a151 = v1;
                                                                        let a152 = 25u64;
                                                                        nat_lt(a151, a152)
                                                                    } else {
                                                                        false
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn f2(v0: u64) -> u64 {
    let a153 = 0u64;
    let a154 = v0;
    if if nat_lt(a153, a154) {
        let a155 = v0;
        let a156 = 17u64;
        nat_lt(a155, a156)
    } else {
        false
    } {
        0u64
    } else {
        let a157 = v0;
        let a158 = 17u64;
        if if nat_eq(a157, a158) {
            true
        } else {
            let a159 = v0;
            let a160 = 27u64;
            if nat_eq(a159, a160) {
                true
            } else {
                let a161 = v0;
                let a162 = 35u64;
                nat_eq(a161, a162)
            }
        } {
            1u64
        } else {
            let a163 = v0;
            let a164 = 18u64;
            if if nat_eq(a163, a164) {
                true
            } else {
                let a165 = v0;
                let a166 = 19u64;
                if nat_eq(a165, a166) {
                    true
                } else {
                    let a167 = v0;
                    let a168 = 23u64;
                    if nat_eq(a167, a168) {
                        true
                    } else {
                        let a169 = v0;
                        let a170 = 26u64;
                        if nat_eq(a169, a170) {
                            true
                        } else {
                            let a171 = v0;
                            let a172 = 30u64;
                            if nat_eq(a171, a172) {
                                true
                            } else {
                                let a173 = v0;
                                let a174 = 34u64;
                                if nat_eq(a173, a174) {
                                    true
                                } else {
                                    let a175 = v0;
                                    let a176 = 37u64;
                                    if nat_eq(a175, a176) {
                                        true
                                    } else {
                                        let a177 = v0;
                                        let a178 = 40u64;
                                        if nat_eq(a177, a178) {
                                            true
                                        } else {
                                            let a179 = v0;
                                            let a180 = 41u64;
                                            if nat_eq(a179, a180) {
                                                true
                                            } else {
                                                let a181 = v0;
                                                let a182 = 44u64;
                                                if nat_eq(a181, a182) {
                                                    true
                                                } else {
                                                    let a183 = v0;
                                                    let a184 = 49u64;
                                                    if nat_eq(a183, a184) {
                                                        true
                                                    } else {
                                                        let a185 = v0;
                                                        let a186 = 50u64;
                                                        if nat_eq(a185, a186) {
                                                            true
                                                        } else {
                                                            let a187 = v0;
                                                            let a188 = 53u64;
                                                            if nat_eq(a187, a188) {
                                                                true
                                                            } else {
                                                                let a189 = v0;
                                                                let a190 = 54u64;
                                                                nat_eq(a189, a190)
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } {
                2u64
            } else {
                let a191 = v0;
                let a192 = 20u64;
                if if nat_eq(a191, a192) {
                    true
                } else {
                    let a193 = v0;
                    let a194 = 24u64;
                    if nat_eq(a193, a194) {
                        true
                    } else {
                        let a195 = v0;
                        let a196 = 29u64;
                        if nat_eq(a195, a196) {
                            true
                        } else {
                            let a197 = v0;
                            let a198 = 31u64;
                            if nat_eq(a197, a198) {
                                true
                            } else {
                                let a199 = v0;
                                let a200 = 36u64;
                                if nat_eq(a199, a200) {
                                    true
                                } else {
                                    let a201 = v0;
                                    let a202 = 38u64;
                                    if nat_eq(a201, a202) {
                                        true
                                    } else {
                                        let a203 = v0;
                                        let a204 = 39u64;
                                        if nat_eq(a203, a204) {
                                            true
                                        } else {
                                            let a205 = v0;
                                            let a206 = 42u64;
                                            if nat_eq(a205, a206) {
                                                true
                                            } else {
                                                let a207 = v0;
                                                let a208 = 45u64;
                                                if nat_eq(a207, a208) {
                                                    true
                                                } else {
                                                    let a209 = v0;
                                                    let a210 = 52u64;
                                                    if nat_eq(a209, a210) {
                                                        true
                                                    } else {
                                                        let a211 = v0;
                                                        let a212 = 55u64;
                                                        if nat_eq(a211, a212) {
                                                            true
                                                        } else {
                                                            let a213 = v0;
                                                            let a214 = 56u64;
                                                            nat_eq(a213, a214)
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } {
                    0u64
                } else {
                    let a215 = v0;
                    let a216 = 21u64;
                    if if nat_eq(a215, a216) {
                        true
                    } else {
                        let a217 = v0;
                        let a218 = 22u64;
                        if nat_eq(a217, a218) {
                            true
                        } else {
                            let a219 = v0;
                            let a220 = 25u64;
                            if nat_eq(a219, a220) {
                                true
                            } else {
                                let a221 = v0;
                                let a222 = 28u64;
                                if nat_eq(a221, a222) {
                                    true
                                } else {
                                    let a223 = v0;
                                    let a224 = 47u64;
                                    nat_eq(a223, a224)
                                }
                            }
                        }
                    } {
                        3u64
                    } else {
                        let a225 = v0;
                        let a226 = 32u64;
                        if if nat_eq(a225, a226) {
                            true
                        } else {
                            let a227 = v0;
                            let a228 = 33u64;
                            nat_eq(a227, a228)
                        } {
                            5u64
                        } else {
                            let a229 = v0;
                            let a230 = 43u64;
                            if nat_eq(a229, a230) {
                                7u64
                            } else {
                                let a231 = v0;
                                let a232 = 46u64;
                                if nat_eq(a231, a232) {
                                    4u64
                                } else {
                                    let a233 = v0;
                                    let a234 = 48u64;
                                    if nat_eq(a233, a234) {
                                        22u64
                                    } else {
                                        let a235 = v0;
                                        let a236 = 51u64;
                                        if nat_eq(a235, a236) {
                                            23u64
                                        } else {
                                            f3()
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn f3() -> u64 {
    255u64
}

pub fn run(p0: u64, p1: u64) -> u64 {
    f0(p0, p1)
}
