//! The boundary of the crc32c unit: the only Rust between the kernel and the
//! unit's model. `model` is the file LexLean projected from holo-linux's
//! `units/crc32c` (no_std, unsafe code forbidden); nothing in it is written by
//! hand. This file turns a pointer and a length into the bytes the model's
//! word is given one at a time, and gives the model's other two answers names
//! the unit's C side can call.
#![no_std]

#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "crc32c_model.rs"]
mod model;

/// What the model's word answers: its value, or its value inside a result.
trait Answer {
    fn answer(self) -> u32;
}

impl Answer for u32 {
    fn answer(self) -> u32 {
        self
    }
}

impl<E> Answer for Result<u32, E> {
    fn answer(self) -> u32 {
        match self {
            Ok(value) => value,
            // The model's word declares no way to fail. Were it to fail, the
            // unit stops here: it never answers a value the model did not give.
            Err(_) => loop {},
        }
    }
}

/// `value` after every one of `len` bytes at `buffer`: the model's word of kind 0, a byte at a time.
///
/// # Safety
/// The kernel's contract: `buffer` points at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn crc32c_unit_update(value: u32, buffer: *const u8, len: usize) -> u32 {
    let bytes = unsafe { core::slice::from_raw_parts(buffer, len) };
    let mut value = value;
    for &byte in bytes {
        value = model::run(0, value, u32::from(byte)).answer();
    }
    value
}

/// The digest of a value: the model's word of kind 1.
#[no_mangle]
pub extern "C" fn crc32c_unit_digest(value: u32) -> u32 {
    model::run(1, value, 0).answer()
}

/// The value a digest starts from when no key was set: the model's word of kind 2.
#[no_mangle]
pub extern "C" fn crc32c_unit_start() -> u32 {
    model::run(2, 0, 0).answer()
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
