//! Is every call a lockstep run recorded what the unit's model answers?
//!
//! A run's `.calls` file holds one call into `crc16` a line: the entry, the
//! value it was given (`rdi`), where the bytes were, how many (`rdx`), the
//! bytes, and what it returned. This program gives each call's value and bytes
//! to the projected model, the same code the unit is built from, and compares.
//! It prints how many calls were recorded and how many compared, exits 1 if any
//! differs, and 3 if a call's bytes were not all recorded (so none is passed over). A run with no call to judge proves nothing:
//! that exits 2, so it is never taken for agreement or for a defect seen.
//!
//! usage: vectors RUN.calls
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "crc16_model.rs"]
mod model;

trait Answer {
    fn answer(self) -> u16;
}

impl Answer for u16 {
    fn answer(self) -> u16 {
        self
    }
}

impl<E: core::fmt::Debug> Answer for Result<u16, E> {
    fn answer(self) -> u16 {
        self.expect("the model's step declares no way to fail")
    }
}

/// The value after every byte of `bytes`, from `value`: the loop boundary.rs
/// gives the kernel, without the kernel's pointer.
fn crc16_of(value: u16, bytes: &[u8]) -> u16 {
    bytes.iter().fold(value, |value, &byte| {
        model::run(value, u16::from(byte)).answer()
    })
}

fn hex(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap_or_else(|_| panic!("not hexadecimal: {text}"))
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: vectors RUN.calls");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let (mut agree, mut differ, mut unrecorded) = (0u64, 0u64, 0u64);
    let mut distinct = std::collections::BTreeSet::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        assert!(words.len() == 6, "a call is six words: {line}");
        let value = (hex(words[1]) & 0xffff) as u16;
        let count = hex(words[3]) as usize;
        let bytes: Vec<u8> = (0..words[4].len() / 2)
            .map(|i| hex(&words[4][2 * i..2 * i + 2]) as u8)
            .collect();
        if bytes.len() != count || words[5] == "-" {
            unrecorded += 1;
            continue;
        }
        let returned = (hex(words[5]) & 0xffff) as u16;
        if crc16_of(value, &bytes) == returned {
            agree += 1;
        } else {
            if differ < 5 {
                println!(
                    "differs: crc16({value:#06x}, {}) returned {returned:#06x}",
                    words[4]
                );
            }
            differ += 1;
        }
        distinct.insert((value, bytes));
    }
    println!(
        "{path}: {} calls recorded, {} compared; {agree} calls agree with the model, {differ} differ, {unrecorded} not recorded whole; {} distinct inputs",
        text.lines().count(),
        agree + differ,
        distinct.len()
    );
    if differ != 0 {
        std::process::exit(1);
    }
    // Every recorded call must be compared. One passed over is not agreement, and it is not
    // a defect seen either: its own exit code.
    if unrecorded != 0 {
        std::process::exit(3);
    }
    if agree == 0 {
        println!("{path}: no call was recorded, so nothing was decided");
        std::process::exit(2);
    }
}
