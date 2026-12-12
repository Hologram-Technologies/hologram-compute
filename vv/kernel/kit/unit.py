#!/usr/bin/env python3
"""The unit kit: everything a kernel unit needs around its model, written from one description.

A unit is one folder, `vv/kernel/units/<name>/`, holding `unit.toml`. From that description this
program writes the unit's C-callable boundary, its glue, the program that prints its table, the
replay of a run's recorded calls, a caller that exercises it, the first program's entries and the
values the workflow's steps read. Nothing it writes is kept in the repository: the workflow writes
it again on every run, so a unit cannot drift from its description.

    unit.py list UNITS_DIR                 the units, one name a line
    unit.py gen  UNITS_DIR NAME OUT_DIR    write NAME's files into OUT_DIR
    unit.py show UNITS_DIR NAME            NAME's values as KEY=VALUE lines (what `unit.env` holds)

It knows one shape of entry, `fold`: `T f(T value, const u8 *bytes, size_t len)`, answered by
giving the model's step each byte in turn. That is the shape the harness's probe records (the
first three integer arguments and the bytes at the second). Another shape needs a template here
and, if its bytes are not at the second argument, a probe that reads them.
"""
import os
import re
import shlex
import sys
import tomllib

WIDTH = {"u8": 8, "u16": 16, "u32": 32, "u64": 64}
MASK = {"u8": " & 0xff", "u16": " & 0xffff", "u32": " & 0xffff_ffff", "u64": ""}


def fail(message):
    sys.exit("unit.py: " + message)


def load(units, name):
    path = os.path.join(units, name, "unit.toml")
    if not os.path.isfile(path):
        fail(f"no description at {path}")
    with open(path, "rb") as handle:
        unit = tomllib.load(handle)
    if unit.get("name") != name:
        fail(f"{path}: name is {unit.get('name')!r}, the folder is {name!r}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        fail(f"{name}: a unit's name is lower-case letters, digits and hyphens")
    for key in ("upstream", "config", "header", "says", "model", "export", "defect", "workload"):
        if key not in unit:
            fail(f"{path}: `{key}` is not stated")
    exports = unit["export"]
    if len(exports) != 1:
        fail(f"{path}: one entry is replayed today; {len(exports)} are stated")
    for export in exports:
        if export.get("shape") == "half-md4-transform":
            for key in ("symbol", "c"):
                if key not in export:
                    fail(f"{path}: an entry does not state `{key}`")
            for key in ("module", "replace", "probe", "functions"):
                if key not in unit:
                    fail(f"{path}: a function inside a module states `{key}`")
            continue
        if export.get("shape") != "fold":
            fail(f"{path}: {export.get('symbol')}: the shapes written today are `fold` and `half-md4-transform`")
        for key in ("symbol", "c", "value", "byte"):
            if key not in export:
                fail(f"{path}: an entry does not state `{key}`")
        if export["value"] not in WIDTH or export["byte"] not in WIDTH:
            fail(f"{path}: {export['symbol']}: value and byte are one of {sorted(WIDTH)}")
    for key in ("repository", "ref", "project", "root"):
        if key not in unit["model"]:
            fail(f"{path}: the model's `{key}` is not stated")
    if unit["workload"].get("kind") not in ("script", "caller"):
        fail(f"{path}: the workload is `script` or `caller`")
    if "refused" not in unit["workload"]:
        fail(f"{path}: the workload does not state what a refused unit prints (`refused`)")
    if unit["defect"]["find"] == unit["defect"]["replace"]:
        fail(f"{path}: the planted defect changes nothing")
    return unit


def values(unit):
    """The values the workflow's steps read, as shell variables."""
    name = unit["name"]
    ident = name.replace("-", "_")
    upstream = unit["upstream"]
    table = unit.get("table")
    workload = unit["workload"]
    return {
        "UNIT": name,
        # The name as Rust, C and the kernel's list of loaded units spell it.
        "UNIT_IDENT": ident,
        "UNIT_UPSTREAM": upstream,
        "UNIT_DIR": os.path.dirname(upstream),
        # A unit is a whole module's one source file, or one function inside a module of many.
        "UNIT_OBJECT": unit.get("module") or os.path.splitext(os.path.basename(upstream))[0],
        "UNIT_INSIDE": "1" if unit.get("module") else "",
        # Other modules built with it, so that the kernel's build knows what they export.
        "UNIT_NEEDS": " ".join(unit.get("needs", [])),
        "UNIT_RECORD": unit.get("probe", {}).get("record", ""),
        # Whether the unit's model states what the kit assumes of the kernel's file.
        "UNIT_ASSUMES": "1" if unit.get("assumes") else "",
        # The watched unit's file is given one length in every run.
        "UNIT_PAD": unit.get("pad", 262144),
        "UNIT_CONFIG": unit["config"],
        "UNIT_ENTRIES": unit["probe"]["entry"] if "probe" in unit else " ".join(e["symbol"] for e in unit["export"]),
        "UNIT_MODEL_REPOSITORY": unit["model"]["repository"],
        "UNIT_MODEL_REF": unit["model"]["ref"],
        "UNIT_MODEL_PROJECT": unit["model"]["project"],
        "UNIT_MODEL_ROOT": unit["model"]["root"],
        "UNIT_PACKAGE": ident + "_model",
        "UNIT_TABLE": table["symbol"] if table else "",
        "UNIT_DEFECT_FIND": unit["defect"]["find"],
        "UNIT_DEFECT_REPLACE": unit["defect"]["replace"],
        "UNIT_WORKLOAD": workload["kind"],
        "UNIT_REFUSED": workload["refused"],
    }


BOUNDARY = """//! The boundary of the @NAME@ unit: the only code between the kernel and the
//! unit's model. `model` is the file LexLean projected from holo-linux's
//! `@PROJECT@` (no_std, unsafe code forbidden); nothing in it is written by
//! hand. This file turns the kernel's call, a pointer and a length, into the
//! bytes the model's step is given one at a time.
#![no_std]

#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "@IDENT@_model.rs"]
mod model;

/// What the model's step answers: its value, or its value inside a result.
trait Answer {
    fn answer(self) -> @T@;
}

impl Answer for @T@ {
    fn answer(self) -> @T@ {
        self
    }
}

impl<E> Answer for Result<@T@, E> {
    fn answer(self) -> @T@ {
        match self {
            Ok(value) => value,
            // The model's step declares no way to fail. Were it to fail, the
            // unit stops here: it never answers a value the model did not give.
            Err(_) => loop {},
        }
    }
}

/// `@C@`, as `<@HEADER@>` declares it.
///
/// # Safety
/// The kernel's contract: `buffer` points at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn @SYMBOL@(crc: @T@, buffer: *const u8, len: usize) -> @T@ {
    let bytes = unsafe { core::slice::from_raw_parts(buffer, len) };
    let mut value = crc;
    for &byte in bytes {
        value = model::run(value, @B@::from(byte)).answer();
    }
    value
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
"""

GLUE_TABLE = """// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The kernel's side of the @NAME@ unit's boundary: it gives the unit its name
 * and exports what <@HEADER@> declares. The function is the object built
 * from boundary.rs and the model LexLean projected; the table is computed from
 * that same model when the unit is built (table.rs). Nothing here computes.
 */
#include <linux/module.h>
#include <linux/types.h>
#include <@HEADER@>

#include "@IDENT@_table.h"
EXPORT_SYMBOL(@TABLE@);

@EXPORT@(@SYMBOL@);

MODULE_DESCRIPTION("@SAYS@, from the unit's LexLean model");
MODULE_LICENSE("Dual MIT/GPL");
"""

GLUE_PLAIN = """// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The kernel's side of the @NAME@ unit's boundary: it gives the unit its name
 * and exports what <@HEADER@> declares. The function is the object built
 * from boundary.rs and the model LexLean projected. Nothing here computes.
 */
#include <linux/module.h>
#include <linux/types.h>
#include <@HEADER@>

@EXPORT@(@SYMBOL@);

MODULE_DESCRIPTION("@SAYS@, from the unit's LexLean model");
MODULE_LICENSE("Dual MIT/GPL");
"""

TABLE = """//! Writes the unit's table, `@TABLE@`, as C: each of its 256 entries is
//! what the model's step answers for that byte from a value of 0. The table is
//! computed here from the projected model when the unit is built; no entry is
//! written by hand. `<@HEADER@>` reads the table in `@READER@`.
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "@IDENT@_model.rs"]
mod model;

trait Answer {
    fn answer(self) -> @T@;
}

impl Answer for @T@ {
    fn answer(self) -> @T@ {
        self
    }
}

impl<E: std::fmt::Debug> Answer for Result<@T@, E> {
    fn answer(self) -> @T@ {
        self.expect("the model's step declares no way to fail")
    }
}

fn main() {
    println!("/* Computed from the unit's model when the unit was built. Not written by hand. */");
    println!("@TABLE_C@ = {{");
    for row in 0..32@B@ {
        let entries: Vec<String> = (0..8@B@)
            .map(|column| format!("0x{:0@DIGITS@X}", model::run(0, row * 8 + column).answer()))
            .collect();
        println!("\\t{},", entries.join(", "));
    }
    println!("}};");
}
"""

VECTORS = """//! Is every call a lockstep run recorded what the unit's model answers?
//!
//! A run's `.calls` file holds one call into `@SYMBOL@` a line: the entry, the
//! value it was given (`rdi`), where the bytes were, how many (`rdx`), the
//! bytes, and what it returned. This program gives each call's value and bytes
//! to the projected model, the same code the unit is built from, and compares.
//! It prints how many calls were recorded and how many compared, exits 1 if any
//! differs, and 3 if a call's bytes were not all recorded (so none is passed over). A run with no call to judge proves nothing:
//! that exits 2, so it is never taken for agreement or for a defect seen.
//!
//! usage: vectors RUN.calls
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "@IDENT@_model.rs"]
mod model;

trait Answer {
    fn answer(self) -> @T@;
}

impl Answer for @T@ {
    fn answer(self) -> @T@ {
        self
    }
}

impl<E: core::fmt::Debug> Answer for Result<@T@, E> {
    fn answer(self) -> @T@ {
        self.expect("the model's step declares no way to fail")
    }
}

/// The value after every byte of `bytes`, from `value`: the loop boundary.rs
/// gives the kernel, without the kernel's pointer.
fn @SYMBOL@_of(value: @T@, bytes: &[u8]) -> @T@ {
    bytes.iter().fold(value, |value, &byte| {
        model::run(value, @B@::from(byte)).answer()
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
        let value = (hex(words[1])@MASK@) as @T@;
        let count = hex(words[3]) as usize;
        let bytes: Vec<u8> = (0..words[4].len() / 2)
            .map(|i| hex(&words[4][2 * i..2 * i + 2]) as u8)
            .collect();
        if bytes.len() != count || words[5] == "-" {
            unrecorded += 1;
            continue;
        }
        let returned = (hex(words[5])@MASK@) as @T@;
        if @SYMBOL@_of(value, &bytes) == returned {
            agree += 1;
        } else {
            if differ < 5 {
                println!(
                    "differs: @SYMBOL@({value:#0@HASHWIDTH@x}, {}) returned {returned:#0@HASHWIDTH@x}",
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
"""

# The caller: a unit nothing in the machine calls is exercised by a unit of ours that calls it.
# The calls are fixed: their bytes and lengths come from one stated sequence, so every run makes
# the same calls. What they must add up to is computed from the model by `expect.rs`, which
# repeats the sequence; the first program compares the two.
CALLS = 600
SPAN = 8192

EXERCISE_C = """// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * A caller for the @NAME@ unit, written by the unit kit from the unit's
 * description. Nothing in the machine calls this unit, so this does: @CALLS@
 * calls of @SYMBOL@ over bytes from one stated sequence, the same in every
 * run. What the answers add up to is left in `result` for the first program to
 * read; it compares that with what the unit's model answers for the same
 * calls. This file decides nothing.
 */
#include <linux/module.h>
#include <linux/slab.h>
#include <linux/types.h>
#include <@HEADER@>

static unsigned long long result;
module_param(result, ullong, 0444);

static int __init unit_exercise_init(void)
{
	u8 *bytes = kmalloc(@SPAN@, GFP_KERNEL);
	u64 sum = 0;
	u32 x = 0x12345678;
	u32 i, len, at;

	if (!bytes)
		return -ENOMEM;
	for (i = 0; i < @SPAN@; i++) {
		x = x * 1103515245u + 12345u;
		bytes[i] = x >> 16;
	}
	for (i = 0; i < @CALLS@; i++) {
		x = x * 1103515245u + 12345u;
		len = i < 257 ? i : (x >> 16) % 2048;
		at = (x >> 4) % (@SPAN@ - len + 1);
		sum = sum * 1099511628211ull + @SYMBOL@((@T@)(sum ^ x), bytes + at, len);
	}
	kfree(bytes);
	result = sum;
	return 0;
}

static void __exit unit_exercise_exit(void)
{
}

module_init(unit_exercise_init);
module_exit(unit_exercise_exit);
MODULE_DESCRIPTION("A caller for the @NAME@ unit, from the unit kit");
MODULE_LICENSE("Dual MIT/GPL");
"""

EXPECT_RS = """//! What the caller's calls add up to when the unit answers as its model does.
//! It repeats the sequence `unit_exercise.c` makes its calls from and gives
//! each call to the projected model. Written by the unit kit; prints one number.
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "@IDENT@_model.rs"]
mod model;

trait Answer {
    fn answer(self) -> @T@;
}

impl Answer for @T@ {
    fn answer(self) -> @T@ {
        self
    }
}

impl<E: core::fmt::Debug> Answer for Result<@T@, E> {
    fn answer(self) -> @T@ {
        self.expect("the model's step declares no way to fail")
    }
}

fn main() {
    let mut x: u32 = 0x1234_5678;
    let mut bytes = vec![0u8; @SPAN@];
    for byte in bytes.iter_mut() {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        *byte = (x >> 16) as u8;
    }
    let mut sum: u64 = 0;
    for i in 0..@CALLS@u32 {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let len = if i < 257 { i } else { (x >> 16) % 2048 } as usize;
        let at = ((x >> 4) % (@SPAN@ - len as u32 + 1)) as usize;
        let start = (sum ^ u64::from(x)) as @T@;
        let answer = bytes[at..at + len].iter().fold(start, |value, &byte| {
            model::run(value, @B@::from(byte)).answer()
        });
        sum = sum.wrapping_mul(1_099_511_628_211).wrapping_add(u64::from(answer));
    }
    println!("{sum}");
}
"""

# A caller's run: the first program has exercised the unit before the distribution starts; the
# distribution then boots on the kernel holding the unit, says what it is, and powers off.
CALLER_SCRIPT = """# Written by the unit kit for a unit nothing in the machine calls.
# The first program loads the unit and its caller; the distribution then boots and powers off.
expect UNIT-LOADING
hold
send go
expect UNIT-DESCRIBED
probe
send go
expect UNIT-EXERCISED
expect login:
send root
expect :~#
send echo RELEASE $(uname -r); grep -c . /proc/modules; echo BOOTED-""done
expect BOOTED-done
send poweroff
halt
"""


def fill(template, pairs):
    for key, value in pairs.items():
        template = template.replace("@" + key + "@", str(value))
    left = re.search(r"@[A-Z_]+@", template)
    if left:
        fail(f"a template still holds {left.group(0)}")
    return template


TRANSFORM = '''//! The boundary of the @NAME@ unit: the only code between the kernel and the
//! unit's model. `model` is the file LexLean projected from holo-linux's
//! `@PROJECT@` (no_std, unsafe code forbidden); nothing in it is written by
//! hand. This file turns the kernel's call, two pointers to words, into the
//! values the model's transform is given, two words to a value, and writes
//! its answers back.
#![no_std]

#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "@IDENT@_model.rs"]
mod model;

/// What the model's transform answers: its value, or its value inside a result.
trait Answer {
    fn answer(self) -> u64;
}

impl Answer for u64 {
    fn answer(self) -> u64 {
        self
    }
}

impl<E> Answer for Result<u64, E> {
    fn answer(self) -> u64 {
        match self {
            Ok(value) => value,
            // The model's transform declares no way to fail. Were it to fail, the
            // unit stops here: it never answers a value the model did not give.
            Err(_) => loop {},
        }
    }
}

fn pack(upper: u32, lower: u32) -> u64 {
    (u64::from(upper) << 32) | u64::from(lower)
}

/// `@C@`, as `@UPSTREAM@` calls it.
///
/// # Safety
/// The kernel's contract: `state` points at four words, `input` at eight.
#[no_mangle]
pub unsafe extern "C" fn @SYMBOL@(state: *mut u32, input: *const u32) -> u32 {
    let s = unsafe { core::slice::from_raw_parts_mut(state, 4) };
    let w = unsafe { core::slice::from_raw_parts(input, 8) };
    let (ab, cd) = (pack(s[0], s[1]), pack(s[2], s[3]));
    let (w01, w23, w45, w67) = (pack(w[0], w[1]), pack(w[2], w[3]), pack(w[4], w[5]), pack(w[6], w[7]));
    let first = model::run(0, ab, cd, w01, w23, w45, w67).answer();
    let second = model::run(1, ab, cd, w01, w23, w45, w67).answer();
    s[0] = (first >> 32) as u32;
    s[1] = first as u32;
    s[2] = (second >> 32) as u32;
    s[3] = second as u32;
    s[1]
}

/// `void TEA_transform(__u32 buf[4], __u32 const in[])`, as `@UPSTREAM@` calls it.
///
/// # Safety
/// The kernel's contract: `state` points at four words, `input` at four.
#[no_mangle]
pub unsafe extern "C" fn TEA_transform(state: *mut u32, input: *const u32) {
    let s = unsafe { core::slice::from_raw_parts_mut(state, 2) };
    let w = unsafe { core::slice::from_raw_parts(input, 4) };
    let answer = model::run(2, pack(s[0], s[1]), 0, pack(w[0], w[1]), pack(w[2], w[3]), 0, 0).answer();
    s[0] = (answer >> 32) as u32;
    s[1] = answer as u32;
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
'''

DIRHASH = '''//! Replays a run's recorded calls of `@ENTRY@` against the @NAME@ unit's projected model.
//! Written by the unit kit; nothing here is kernel code.
//!
//! A line of the calls file is one call: the entry, three arguments, the name's bytes, the
//! return value, the caller's structure before the call (hash, minor hash, hash version, a
//! pointer to the seed), the four words of seed it points at, and the structure after.
//! For the half-MD4 versions of the directory hash (1 signed, 4 unsigned) and the TEA versions
//! (2 signed, 5 unsigned) this program computes the hash again: it packs the name into words,
//! 32 or 16 bytes a block, and gives each block to the model's transform. The packing and the
//! last steps are written here, by the kit; the transforms are the model's. Calls of other
//! versions are counted and not judged.
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "@IDENT@_model.rs"]
mod model;

trait Answer {
    fn answer(self) -> u64;
}

impl Answer for u64 {
    fn answer(self) -> u64 {
        self
    }
}

impl<E: std::fmt::Debug> Answer for Result<u64, E> {
    fn answer(self) -> u64 {
        self.expect("the model's transform declares no way to fail")
    }
}

fn pack(upper: u32, lower: u32) -> u64 {
    (u64::from(upper) << 32) | u64::from(lower)
}

fn unhex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    (0..text.len() / 2).map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).expect("hexadecimal")).collect()
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Up to `block` bytes of the name as words, highest byte first, the rest filled with the
/// name's remaining length repeated. `signed` reads a byte above 127 as a negative number.
fn words(name: &[u8], signed: bool, block: usize) -> [u32; 8] {
    let left = name.len() as u32;
    let fill = left | (left << 8) | (left << 16) | (left << 24);
    let taken = &name[..name.len().min(block)];
    let mut out = [fill; 8];
    for (i, chunk) in taken.chunks(4).enumerate() {
        let mut value = if chunk.len() == 4 { 0 } else { fill };
        for &byte in chunk {
            let number = if signed { byte as i8 as i32 as u32 } else { u32::from(byte) };
            value = number.wrapping_add(value << 8);
        }
        out[i] = value;
    }
    out
}

fn hash(name: &[u8], seed: [u32; 4], signed: bool, tea: bool) -> (u32, u32) {
    let mut s = seed;
    let mut rest = name;
    while tea && !rest.is_empty() {
        let w = words(rest, signed, 16);
        let answer = model::run(2, pack(s[0], s[1]), 0, pack(w[0], w[1]), pack(w[2], w[3]), 0, 0).answer();
        s[0] = (answer >> 32) as u32;
        s[1] = answer as u32;
        rest = &rest[rest.len().min(16)..];
    }
    while !rest.is_empty() {
        let w = words(rest, signed, 32);
        let (ab, cd) = (pack(s[0], s[1]), pack(s[2], s[3]));
        let (w01, w23, w45, w67) = (pack(w[0], w[1]), pack(w[2], w[3]), pack(w[4], w[5]), pack(w[6], w[7]));
        let first = model::run(0, ab, cd, w01, w23, w45, w67).answer();
        let second = model::run(1, ab, cd, w01, w23, w45, w67).answer();
        s = [(first >> 32) as u32, first as u32, (second >> 32) as u32, second as u32];
        rest = &rest[rest.len().min(32)..];
    }
    // The lowest bit is not part of a hash, and one value is kept for the end of a directory.
    let (first, minor) = if tea { (s[0], s[1]) } else { (s[1], s[2]) };
    let mut major = first & !1;
    if major == 0x7fff_ffffu32 << 1 {
        major = (0x7fff_ffffu32 - 1) << 1;
    }
    (major, minor)
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: vectors CALLS");
    let text = std::fs::read_to_string(&path).expect("the calls file");
    let (mut agree, mut differ, mut partial, mut other) = (0u64, 0u64, 0u64, 0u64);
    let mut by_version = [0u64; 6];
    let mut distinct = std::collections::BTreeSet::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        assert!(f.len() == 9, "a call is nine words: {line}");
        let length = (u64::from_str_radix(f[3], 16).expect("length") & 0xffff_ffff) as usize;
        let name = unhex(f[4]);
        let (before, seed, after) = (unhex(f[6]), unhex(f[7]), unhex(f[8]));
        if f[5] == "-" || before.len() < 12 || after.len() < 8 || name.len() < length {
            partial += 1;
            continue;
        }
        let version = word(&before, 8);
        if ![1, 2, 4, 5].contains(&version) {
            other += 1;
            continue;
        }
        if f[5] != "0" {
            partial += 1;
            continue;
        }
        let mut start = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        if seed.len() == 16 && seed.iter().any(|&b| b != 0) {
            start = [word(&seed, 0), word(&seed, 4), word(&seed, 8), word(&seed, 12)];
        }
        let name = &name[..length];
        let (major, minor) = hash(name, start, version == 1 || version == 2, version == 2 || version == 5);
        let (got_major, got_minor) = (word(&after, 0), word(&after, 4));
        if (major, minor) == (got_major, got_minor) {
            agree += 1;
            by_version[version as usize] += 1;
        } else {
            if differ < 5 {
                println!("differs: @ENTRY@ of {:?} (version {version}) wrote {got_major:#010x} {got_minor:#010x}, the model gives {major:#010x} {minor:#010x}", String::from_utf8_lossy(name));
            }
            differ += 1;
        }
        distinct.insert((name.to_vec(), start, version));
    }
    println!(
        "{path}: {} calls recorded, {} compared; {agree} calls agree with the model ({} half-MD4, {} TEA), {differ} differ, {partial} not recorded whole, {other} of another hash version; {} distinct inputs",
        text.lines().count(),
        agree + differ,
        by_version[1] + by_version[4],
        by_version[2] + by_version[5],
        distinct.len()
    );
    if differ != 0 {
        std::process::exit(1);
    }
    // Every recorded call must be compared. One passed over is not agreement, and it is not
    // a defect seen either: its own exit code.
    if partial != 0 || other != 0 {
        std::process::exit(3);
    }
    // A file with no call that differs must have had calls of both transforms.
    if by_version[1] + by_version[4] == 0 || by_version[2] + by_version[5] == 0 {
        std::process::exit(2);
    }
}
'''


def generate(units, name, out):
    unit = load(units, name)
    env = values(unit)
    export = unit["export"][0]
    table = unit.get("table")
    if export["shape"] == "half-md4-transform":
        pairs = {"NAME": name, "IDENT": env["UNIT_IDENT"], "PROJECT": unit["model"]["project"], "SYMBOL": export["symbol"],
                 "C": export["c"], "UPSTREAM": unit["upstream"], "ENTRY": unit["probe"]["entry"]}
        script = os.path.normpath(os.path.join(units, name, unit["workload"]["script"]))
        with open(script, encoding="utf-8") as handle:
            files = {"boundary.rs": fill(TRANSFORM, pairs), "vectors.rs": fill(DIRHASH, pairs), "exercise.script": handle.read()}
        files["unit.env"] = "".join(f"{key}={shlex.quote(str(val))}\n" for key, val in env.items())
        os.makedirs(out, exist_ok=True)
        for file, text in files.items():
            with open(os.path.join(out, file), "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        return files
    value, byte = export["value"], export["byte"]
    pairs = {
        "NAME": name,
        "IDENT": env["UNIT_IDENT"],
        "PROJECT": unit["model"]["project"],
        "HEADER": unit["header"],
        "SAYS": unit["says"],
        "SYMBOL": export["symbol"],
        "C": export["c"],
        "T": value,
        "B": byte,
        "MASK": MASK[value],
        "HASHWIDTH": WIDTH[value] // 4 + 2,
        "EXPORT": "EXPORT_SYMBOL_GPL" if export.get("gpl") else "EXPORT_SYMBOL",
        "CALLS": CALLS,
        "SPAN": SPAN,
    }
    files = {"boundary.rs": fill(BOUNDARY, pairs), "vectors.rs": fill(VECTORS, pairs)}
    if table:
        if table.get("entry", value) != value:
            fail(f"{name}: the table's entries are the entry's value type today")
        pairs.update({"TABLE": table["symbol"], "TABLE_C": table["c"], "READER": table.get("reader", ""),
                      "DIGITS": WIDTH[value] // 4})
        files[env["UNIT_IDENT"] + "_glue.c"] = fill(GLUE_TABLE, pairs)
        files["table.rs"] = fill(TABLE, pairs)
    else:
        files[env["UNIT_IDENT"] + "_glue.c"] = fill(GLUE_PLAIN, pairs)
    if unit["workload"]["kind"] == "caller":
        files["unit_exercise.c"] = fill(EXERCISE_C, pairs)
        files["expect.rs"] = fill(EXPECT_RS, pairs)
        files["exercise.script"] = CALLER_SCRIPT
    else:
        script = os.path.normpath(os.path.join(units, name, unit["workload"]["script"]))
        with open(script, encoding="utf-8") as handle:
            files["exercise.script"] = handle.read()
    files["unit.env"] = "".join(f"{key}={shlex.quote(str(val))}\n" for key, val in env.items())
    os.makedirs(out, exist_ok=True)
    for file, text in files.items():
        with open(os.path.join(out, file), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    return files


def takes(units, name):
    """Every function of the unit that gives way, taken out of the kernel's file in this tree."""
    unit = load(units, name)
    for gives in unit["replace"]:
        take(unit["upstream"], gives["function"], gives["declaration"])


def take(path, function, declaration):
    """Take one function's definition out of a C file and leave its declaration."""
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    starts = [i for i, line in enumerate(lines) if re.match(r"static .*\b" + re.escape(function) + r"\(", line)]
    if len(starts) != 1:
        fail(f"{path}: {function} is defined {len(starts)} times as a static function")
    start = starts[0]
    end = next(i for i in range(start, len(lines)) if lines[i] == "}")
    print(f"{path}: {function}: {end - start + 1} lines give way to its declaration")
    lines[start:end + 1] = [declaration]
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))


def _tool(*argv):
    import subprocess
    return subprocess.run(argv, check=True, capture_output=True, text=True).stdout


def _size(paths):
    """Bytes of code, and of data with what is only reserved, over some objects."""
    text = data = 0
    for path in paths:
        words = _tool("llvm-size", path).splitlines()[-1].split()
        text += int(words[0])
        data += int(words[1]) + int(words[2])
    return {"text": text, "data": data}


def _globals(paths):
    """The names an object gives the rest of the kernel, without the build's own bookkeeping."""
    names = set()
    for path in paths:
        for name in _tool("llvm-nm", "--defined-only", "--extern-only", "-j", path).split():
            if not name.startswith(("__", "_R", ".")) and name not in ("init_module", "cleanup_module", "rust_begin_unwind"):
                names.add(name)
    return sorted(names)


def facts(units, name, folder, out):
    """Measurements of what was built: sizes in bytes and names of symbols, nothing else.

    `folder` holds original.o (the kernel's own object for the upstream file) and model/ (the
    objects that take its place; package.o is the one built from the model)."""
    import json
    unit = load(units, name)
    model = sorted(os.path.join(folder, "model", f) for f in os.listdir(os.path.join(folder, "model")))
    package = os.path.join(folder, "model", "package.o")
    original = os.path.join(folder, "original.o")
    found = {"original": _size([original]), "model": _size(model), "package": _size([package])}
    # The entries are measured: every name the kernel's own object gives the rest of the kernel.
    found["entries"] = _globals([original])
    if unit.get("module"):
        # One function inside a module. An entry is from the model only if it is the function
        # that gave way; the file's other functions, as the description lists them, are counted
        # beside the entries so that what is left out is said by name.
        gave = [gives["function"] for gives in unit["replace"]]
        found["from_model"] = [e for e in found["entries"] if e in gave]
        found["functions"] = list(unit["functions"])
        found["functions_from_model"] = [f for f in unit["functions"] if f in gave]
    else:
        given = set(_globals([package]))
        carried = set(_globals(model))
        found["from_model"] = [e for e in found["entries"] if e in carried]
        found["in_model_object"] = [e for e in found["entries"] if e in given]
    # The content addresses of the source each leg was built from, where the build left them.
    found["sources"] = {}
    for kind in ("kernel", "defect"):
        said = os.path.join(folder, "source." + kind)
        if os.path.isfile(said):
            with open(said, encoding="utf-8") as handle:
                found["sources"][kind] = handle.read().strip()
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(found, handle, indent=1)
    print(json.dumps(found, indent=1))


HEAD = ("| Unit | Entries from the model | Left out | Code and data, bytes: original, then with the model | "
        "Instructions a call against the kernel's own | `unsafe` in the projected Rust | "
        "In the kit-written entry: `unsafe`, raw pointers, lines of C | Planted defect caught |" + chr(10)
        + "|---|---|---|---|---|---|---|---|")


def _line(r):
    left = ", ".join("`" + n + "`" for n in r["left_out"]) or "none"
    count = f"{len(r['from_model'])} of {len(r['entries'])}"
    if "functions" in r:
        count += f"; of the file's functions, {len(r['functions_from_model'])} of {len(r['functions'])}"
    return (f"| {r['unit']} | {count} | {left} | "
            f"{r['original']['text']:,} + {r['original']['data']:,}, then {r['model']['text']:,} + {r['model']['data']:,} | "
            f"{r['ratio']:.2f} ({r['form']}) | {r['unsafe_projected']} | "
            f"{r['unsafe_entry']}, {r['raw_pointers']}, {r['c_lines']} | {'yes' if r['defect_caught'] else 'NO'} |")


def row(units, name, facts_path, runs, gen, projected, lockstep, out):
    """One unit's row: how complete, how lean, how fast, how safe. Test, not proof."""
    import json
    unit = load(units, name)
    env = values(unit)
    with open(facts_path, encoding="utf-8") as handle:
        r = json.load(handle)

    def cost(run):
        found = {}
        with open(os.path.join(runs, run + ".trace"), encoding="utf-8") as handle:
            for line in handle:
                words = line.split()
                if words and words[0] in ("unit-instructions", "unit-call-instructions", "unit-calls"):
                    found[words[0]] = int(words[1])
        return (found.get("unit-call-instructions") or found["unit-instructions"]) / found["unit-calls"]

    with open(os.path.join(projected, env["UNIT_PACKAGE"] + ".rs"), encoding="utf-8") as handle:
        rust = handle.read()
    with open(os.path.join(gen, "boundary.rs"), encoding="utf-8") as handle:
        entry = handle.read()
    code = [line for line in entry.splitlines() if not line.lstrip().startswith("//")]
    glue = os.path.join(gen, env["UNIT_IDENT"] + "_glue.c")
    c_lines = 0
    if os.path.isfile(glue):
        with open(glue, encoding="utf-8") as handle:
            c_lines = len(handle.read().splitlines())
    with open(lockstep, encoding="utf-8") as handle:
        said = dict(line.rstrip(chr(10)).split("=", 1) for line in handle)
    r.update({
        "unit": name,
        "left_out": [e for e in dict.fromkeys(r["entries"] + r.get("functions", []))
                     if e not in r["from_model"] + r.get("functions_from_model", [])],
        "ratio": cost("model") / cost("baseline-1"),
        "form": unit.get("form", "form not stated"),
        "unsafe_projected": rust.count("unsafe") - rust.count("unsafe_code"),
        "forbids_unsafe": "forbid(unsafe_code)" in rust,
        "unsafe_entry": sum(line.count("unsafe") for line in code),
        "raw_pointers": sum(line.count("*const ") + line.count("*mut ") for line in code),
        "c_lines": c_lines,
        "defect_caught": said.get("defect", "").startswith("lockstep differs"),
    })
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(r, handle, indent=1)
    print(f"### {name}: complete, lean, fast, secure (matches its model by test, not proof)" + chr(10))
    print(HEAD)
    print(_line(r))
    print()


def table(folder):
    """Every unit of a run, one row each."""
    import json
    rows = []
    for at, _, files in sorted(os.walk(folder)):
        for file in sorted(files):
            if file.endswith(".json"):
                with open(os.path.join(at, file), encoding="utf-8") as handle:
                    rows.append(json.load(handle))
    rows.sort(key=lambda r: r["unit"])
    print("### Every unit: complete, lean, fast, secure" + chr(10))
    print(HEAD)
    for r in rows:
        print(_line(r))
    print()
    whole = sum(1 for r in rows if not r["left_out"])
    print(f"- {len(rows)} units; {whole} with every entry of the original from the model.")
    print("- Each unit matches its model by test, on the calls its run made. That is not a proof.")
    print("- Sizes are of the object files: the kernel's own for the upstream file, then everything that takes its place.")


STAGES = ["source", "projected Rust", "unit object", "unit code", "initrd", "console", "block trace",
          "disk", "machine record", "calls", "calls, values only"]
LEGS = ["baseline-1", "baseline-2", "rebuilt", "othercode", "defect", "model"]


def _kappa(data):
    """The content address of some bytes: BLAKE3, as the rest of the project names content."""
    import subprocess
    return subprocess.run(["b3sum"], input=data, check=True, capture_output=True).stdout.split()[0].decode()


def _values(unit, calls):
    """A run's calls without what depends on where code and data were placed: addresses dropped."""
    inside = bool(unit.get("module"))
    kept = []
    for line in calls.decode().splitlines():
        w = line.split(" ")
        if inside and len(w) == 9:
            # Length, the name's bytes, what was returned, the seed, and the two hashes written.
            kept.append(" ".join([w[3], w[4], w[5], w[7], w[8][:16]]))
        else:
            # The value given, the length, the bytes, what was returned.
            kept.append(" ".join([w[1], w[3]] + w[4:6]))
    return (chr(10).join(kept) + chr(10)).encode()


def addresses(units, name, runs, projected, facts_path, out):
    """One content address a leg and a stage; legs that must agree are compared, in stage order.

    An address is a hash of bytes. Two legs with one address at a stage had the same bytes there,
    so the first stage where two legs part is where to look. Exit 1 if legs that must agree do not."""
    import json
    unit = load(units, name)
    env = values(unit)
    sources = {}
    if os.path.isfile(facts_path):
        with open(facts_path, encoding="utf-8") as handle:
            sources = json.load(handle).get("sources", {})

    def read(path):
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as handle:
            return handle.read()

    model = read(os.path.join(projected, "model.kappa"))
    rust = read(os.path.join(projected, env["UNIT_PACKAGE"] + ".rs"))
    table = {}
    for leg in LEGS:
        found = {}
        if leg == "model":
            found["source"] = model.decode().strip() if model else None
            found["projected Rust"] = _kappa(rust) if rust else None
        else:
            found["source"] = sources.get("defect" if leg == "defect" else "kernel")
        said = read(os.path.join(runs, leg + ".addresses"))
        for line in (said or b"").decode().splitlines():
            stage, address = line.rsplit(" ", 1)
            found[stage] = address
        trace = read(os.path.join(runs, leg + ".trace"))
        for line in (trace or b"").decode().splitlines():
            if line.startswith("disk "):
                found["disk"] = line.split()[1]
        for stage, ending in (("console", ".console"), ("block trace", ".blocks"), ("machine record", ".record"), ("calls", ".calls")):
            data = read(os.path.join(runs, leg + ending))
            if data is not None:
                found[stage] = _kappa(data)
                if stage == "calls":
                    found["calls, values only"] = _kappa(_values(unit, data))
        table[leg] = found
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(table, handle, indent=1)

    print(f"### {name}: content addresses, a leg and a stage" + chr(10))
    print("An address is the first 16 digits of the BLAKE3 hash of the bytes. `-` is a stage the leg does not have, or a file the leg did not leave." + chr(10))
    print("| Stage | " + " | ".join(LEGS) + " |")
    print("|---|" + "---|" * len(LEGS))
    for stage in STAGES:
        print(f"| {stage} | " + " | ".join("`" + table[leg][stage][:16] + "`" if table[leg].get(stage) else "-" for leg in LEGS) + " |")
    print()

    def first(a, b, stages):
        for stage in stages:
            x, y = table[a].get(stage), table[b].get(stage)
            if x != y or x is None:
                return stage
        return None

    after_build = STAGES[2:]
    after_run = STAGES[5:]
    failed = []
    # What must hold: the same unit twice is the same bytes at every stage; the kernel's own
    # source compiled again runs to the same machine record; a planted defect changes the code.
    checks = [
        ("baseline-1", "baseline-2", after_build, "must agree at every stage", True),
        ("baseline-1", "rebuilt", ["machine record"], "must agree on the machine record", True),
        ("baseline-1", "rebuilt", after_build, "the kernel's own source compiled again", False),
        ("baseline-1", "othercode", after_build, "the same source as other code", False),
        ("baseline-1", "model", after_build, "built from the model", False),
        ("othercode", "model", ["calls, values only"], "what was asked and answered", False),
        ("baseline-1", "defect", after_build, "the planted defect", False),
    ]
    for a, b, stages, what, must in checks:
        at = first(a, b, stages)
        if at is None:
            print(f"- `{a}` and `{b}` ({what}): the same address at {'every stage' if len(stages) > 1 else 'the stage `' + stages[0] + '`'}.")
        else:
            print(f"- `{a}` and `{b}` ({what}): they first differ at the stage `{at}`.")
            if must:
                failed.append(f"{a} and {b} {what}; they first differ at the stage `{at}`")
    if table["defect"].get("unit object") and table["defect"]["unit object"] == table["baseline-1"].get("unit object"):
        failed.append("the planted defect left the unit's object the same bytes")
    if first("baseline-1", "defect", after_run) is None:
        failed.append("the planted defect left no trace in the run")
    print()
    print("- Legs built from other code are expected to differ at `unit object`; a difference that begins later, with the same object, is a difference in the run.")
    print("- `unit code` is the code alone. A planted defect in a table changes the object and not the code.")
    print("- Equal addresses mean equal bytes. They say nothing of a model's being right: that is the call-by-call test, and it is a test, not a proof.")
    for line in failed:
        print(f"- FAILED: {line}.")
    if failed:
        sys.exit(1)


def measure(path):
    """The functions a C file of the kernel defines: name, whether it is the file's own (static),
    and how many lines it takes. A function's body opens with a brace alone at the start of a
    line and closes with the next such brace; its head is the lines before, back to the first
    that starts at the margin."""
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split(chr(10))
    found = []
    for at, line in enumerate(lines):
        if line != "{":
            continue
        head = at - 1
        while head > 0 and lines[head][:1] in (" ", chr(9)):
            head -= 1
        named = re.search(r"(\w+)\s*\(", lines[head])
        if not named:
            fail(f"{path}:{at + 1}: a body with no function's head before it")
        end = next(i for i in range(at, len(lines)) if lines[i] == "}")
        found.append({"name": named.group(1), "own": lines[head].startswith("static"), "lines": end - head + 1})
    return found


def assume(units, name, upstream, source):
    """Put what the kit assumes of the kernel's file to LexLean, before anything is built.

    The unit's model states the assumptions as words: how many functions the file defines, how
    many of them the rest of the kernel can call, the entry that is watched, and the name and
    the length in lines of each function that gives way. Here the same things are measured from
    the kernel's file, and one theorem for each is added to this run's copy of the model: the
    stated word equals what was measured. A wrong assumption is then a theorem LexLean refuses."""
    unit = load(units, name)
    measured = measure(upstream)
    names = [f["name"] for f in measured]
    print(f"{upstream}: {len(measured)} functions: " + ", ".join(f"{f['name']} ({f['lines']} lines{'' if f['own'] else ', an entry'})" for f in measured))
    # What the description says is checked here, plainly, before the model is asked.
    if sorted(names) != sorted(unit["functions"]):
        fail(f"{name}: the description lists {sorted(unit['functions'])}; the file defines {sorted(names)}")
    entries = [f["name"] for f in measured if not f["own"]]
    watched = unit["probe"]["entry"]
    if watched not in entries:
        fail(f"{name}: the watched entry {watched} is not one of the file's entries {entries}")
    facts = [("statedFunctions", f"({len(measured)} : UInt64)"), ("statedEntries", f"({len(entries)} : UInt64)"),
             ("statedEntry", chr(34) + watched + chr(34))]
    for at, gives in enumerate(unit["replace"]):
        mine = [f for f in measured if f["name"] == gives["function"]]
        if len(mine) != 1 or not mine[0]["own"]:
            fail(f"{name}: {gives['function']} is not defined once as the file's own function")
        facts.append((f"statedGivesWay{at}", chr(34) + gives["function"] + chr(34)))
        facts.append((f"statedLines{at}", f"({mine[0]['lines']} : UInt64)"))
    files = [f for f in sorted(os.listdir(source)) if f.endswith(".lex.tex")]
    if len(files) != 1:
        fail(f"{source}: one model file is expected, {len(files)} are there")
    path = os.path.join(source, files[0])
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    end = chr(92) + "end{semanticmodule}"
    if text.count(end) != 1:
        fail(f"{path}: the model's end is not found once")
    theorems = ""
    for word, value in facts:
        if f"name: {word}," not in text:
            fail(f"{path}: the model does not state `{word}`")
        theorems += ("theorem{" + chr(10) + f"  name: measured_{word}," + chr(10) + "  parameters: []," + chr(10)
                     + f"  statement: (({word}) = {value})," + chr(10) + "  proof: decide{}," + chr(10)
                     + "  axioms: []" + chr(10) + "}" + chr(10) + chr(10))
        print(f"put to LexLean: {word} = {value}")
    with open(path, "w", encoding="utf-8", newline=chr(10)) as handle:
        handle.write(text.replace(end, theorems + end))


def main(argv):
    if len(argv) == 6 and argv[1] == "assume":
        assume(*argv[2:6])
    elif len(argv) == 3 and argv[1] == "measure":
        print(measure(argv[2]))
    elif len(argv) == 8 and argv[1] == "addresses":
        addresses(*argv[2:8])
    elif len(argv) == 6 and argv[1] == "facts":
        facts(argv[2], argv[3], argv[4], argv[5])
    elif len(argv) == 10 and argv[1] == "row":
        row(*argv[2:10])
    elif len(argv) == 3 and argv[1] == "table":
        table(argv[2])
    elif len(argv) == 4 and argv[1] == "takes":
        takes(argv[2], argv[3])
    elif len(argv) == 5 and argv[1] == "take":
        take(argv[2], argv[3], argv[4])
    elif len(argv) == 3 and argv[1] == "list":
        for name in sorted(os.listdir(argv[2])):
            if os.path.isfile(os.path.join(argv[2], name, "unit.toml")):
                load(argv[2], name)
                print(name)
    elif len(argv) == 5 and argv[1] == "gen":
        for file in sorted(generate(argv[2], argv[3], argv[4])):
            print(os.path.join(argv[4], file))
    elif len(argv) == 4 and argv[1] == "show":
        for key, val in values(load(argv[2], argv[3])).items():
            print(f"{key}={val}")
    else:
        fail("usage: unit.py list UNITS | gen UNITS NAME OUT | show UNITS NAME")


if __name__ == "__main__":
    main(sys.argv)
