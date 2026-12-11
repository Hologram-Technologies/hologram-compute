//! Is every answer a lockstep run saw from the crc32c unit what the unit's model answers?
//!
//! Two things are judged, both against the projected model, the same code the
//! unit is built from.
//!
//! The digests. The caller (`caller/crc32c_caller.c`) prints one line for each
//! digest it asked the crypto API for: `CRC32C-DIGEST how key bytes digest`.
//! Each is computed again here: from `key`, every byte, then the digest.
//!
//! The calls. A run's `.calls` file holds one call into the unit a line: the
//! entry, three arguments, the bytes at the second, and what it returned. The
//! console names each entry (`UNIT-ENTRY address name`). A call of
//! `crc32c_unit_update` carries a value, bytes and an answer, and is judged.
//! The kernel's own unit has no such entry: it calls the kernel's built-in
//! `crc32c`, outside the unit, so its calls are counted and not judged.
//!
//! Exit 1 if any answer differs or a judged call was not recorded whole; exit
//! 2 if no digest was judged, which proves nothing either way.
//!
//! usage: vectors RUN.calls RUN.console
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "crc32c_model.rs"]
mod model;

trait Answer {
    fn answer(self) -> u32;
}

impl Answer for u32 {
    fn answer(self) -> u32 {
        self
    }
}

impl<E: core::fmt::Debug> Answer for Result<u32, E> {
    fn answer(self) -> u32 {
        self.expect("the model's word declares no way to fail")
    }
}

fn word(kind: u32, value: u32, byte: u32) -> u32 {
    model::run(kind, value, byte).answer()
}

/// `value` after every byte: the loop boundary.rs gives the kernel, without the pointer.
fn update(value: u32, bytes: &[u8]) -> u32 {
    bytes.iter().fold(value, |value, &byte| word(0, value, u32::from(byte)))
}

fn hex(text: &str) -> u64 {
    u64::from_str_radix(text.trim_start_matches("0x"), 16)
        .unwrap_or_else(|_| panic!("not hexadecimal: {text}"))
}

fn unhex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    assert!(text.len() % 2 == 0, "odd hex: {text}");
    (0..text.len() / 2).map(|i| hex(&text[2 * i..2 * i + 2]) as u8).collect()
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let calls_path = arguments.next().expect("usage: vectors RUN.calls RUN.console");
    let console_path = arguments.next().expect("usage: vectors RUN.calls RUN.console");
    let calls = std::fs::read_to_string(&calls_path)
        .unwrap_or_else(|e| panic!("cannot read {calls_path}: {e}"));
    let console = String::from_utf8_lossy(
        &std::fs::read(&console_path).unwrap_or_else(|e| panic!("cannot read {console_path}: {e}")),
    )
    .into_owned();

    // The default start must be the model's own.
    assert!(word(2, 0, 0) == 0xffff_ffff, "the model starts a digest from {:08x}", word(2, 0, 0));

    let mut names = std::collections::BTreeMap::new();
    let (mut agree, mut differ) = (0u64, 0u64);
    for line in console.lines() {
        if let Some(at) = line.find("UNIT-ENTRY ") {
            let words: Vec<&str> = line[at..].split_whitespace().collect();
            if words.len() >= 3 {
                names.insert(hex(words[1]), words[2].to_string());
            }
        }
        if let Some(at) = line.find("CRC32C-DIGEST ") {
            let words: Vec<&str> = line[at..].split_whitespace().collect();
            assert!(words.len() == 5, "not a digest line: {line}");
            let key = hex(words[2]) as u32;
            let said = hex(words[4]) as u32;
            let model = word(1, update(key, &unhex(words[3])), 0);
            if model == said {
                agree += 1;
            } else {
                if differ < 5 {
                    println!("differs: {} {} {}: the unit said {said:08x}, the model {model:08x}", words[1], words[2], words[3]);
                }
                differ += 1;
            }
        }
    }

    let (mut all, mut judged, mut wrong, mut unrecorded) = (0u64, 0u64, 0u64, 0u64);
    let mut by_entry = std::collections::BTreeMap::new();
    for line in calls.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        assert!(words.len() == 6, "a call is six words: {line}");
        all += 1;
        let name = names.get(&hex(words[0])).cloned().unwrap_or_else(|| "unnamed".into());
        *by_entry.entry(name.clone()).or_insert(0u64) += 1;
        if name != "crc32c_unit_update" {
            continue;
        }
        let value = hex(words[1]) as u32;
        let count = hex(words[3]) as usize;
        let bytes = unhex(if words[4].is_empty() { "-" } else { words[4] });
        if bytes.len() != count || words[5] == "-" {
            unrecorded += 1;
            continue;
        }
        if update(value, &bytes) == hex(words[5]) as u32 {
            judged += 1;
        } else {
            if wrong < 5 {
                println!("differs: crc32c_unit_update({value:08x}, {}) returned {}", words[4], words[5]);
            }
            wrong += 1;
        }
    }
    println!("{console_path}: {agree} digests agree with the model, {differ} differ");
    println!("{calls_path}: {all} calls into the unit {by_entry:?}; of crc32c_unit_update's, {judged} agree with the model, {wrong} differ, {unrecorded} not recorded whole");
    if differ != 0 || wrong != 0 || unrecorded != 0 {
        std::process::exit(1);
    }
    if agree == 0 {
        println!("{console_path}: no digest was printed, so nothing was decided");
        std::process::exit(2);
    }
}
