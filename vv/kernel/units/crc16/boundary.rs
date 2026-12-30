//! The boundary of the crc16 unit: the only code between the kernel and the
//! unit's model. `model` is the file LexLean projected from holo-linux's
//! `units/crc16` (no_std, unsafe code forbidden); nothing in it is written by
//! hand. This file turns the kernel's call, a pointer and a length, into the
//! bytes the model's step is given one at a time.
#![no_std]

#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "crc16_model.rs"]
mod model;

/// What the model's step answers: its value, or its value inside a result.
trait Answer {
    fn answer(self) -> u16;
}

impl Answer for u16 {
    fn answer(self) -> u16 {
        self
    }
}

impl<E> Answer for Result<u16, E> {
    fn answer(self) -> u16 {
        match self {
            Ok(value) => value,
            // The model's step declares no way to fail. Were it to fail, the
            // unit stops here: it never answers a value the model did not give.
            Err(_) => loop {},
        }
    }
}

/// `u16 crc16(u16 crc, const u8 *buffer, size_t len)`, as `<linux/crc16.h>` declares it.
///
/// # Safety
/// The kernel's contract: `buffer` points at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn crc16(crc: u16, buffer: *const u8, len: usize) -> u16 {
    let bytes = unsafe { core::slice::from_raw_parts(buffer, len) };
    let mut value = crc;
    for &byte in bytes {
        value = model::run(value, u16::from(byte)).answer();
    }
    value
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
