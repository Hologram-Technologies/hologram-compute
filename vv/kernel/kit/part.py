#!/usr/bin/env python3
"""The unit kit, for a unit that is part of a kernel module and is handed a record by address.

`unit.py` writes one shape of entry: a value, bytes and a length. This program writes the others
a unit like `net/vmw_vsock/vsock_addr.c` needs: entries that are handed a pointer to a record the
kernel lays out, read some of its fields, and answer a value or fill the record in. Such a unit
is one of several object files of a module that holds state; only its own object gives way.

A part is one folder, `vv/kernel/parts/<name>/`, holding `unit.toml`. From that description this
program writes everything around the unit's model. Nothing it writes is kept in the repository.

    part.py list PARTS_DIR                 the parts, one name a line
    part.py gen  PARTS_DIR NAME OUT_DIR    write NAME's files into OUT_DIR
    part.py show PARTS_DIR NAME            NAME's values as KEY=VALUE lines (what `unit.env` holds)

What the model does not state, and so is stated in the description and written here: where each
field of the record lies (its offset and width), that a word's answer goes back through a pointer,
and that a record is not read when its pointer is null or its length too short. The model's words
take and answer the record's fields as plain values.

The shapes of entry, by what the C signature is:

    fill           void f(R *out, u32 a, u32 b)             the word answers a record from two numbers
    fill_none      void f(R *out)                           the word answers a record from nothing
    test           bool f(const R *r)                       the word answers a truth from a record
    test_nullable  int  f(const R *r)                       the same, an integer; r may be null
    test_pair      bool f(const R *r, const R *other)       a truth from two records
    cast           int  f(const void *r, size_t len, R **out)   `admits` says from the length alone
                                                            whether r is read and handed back
"""
import os
import re
import shlex
import sys
import tomllib

BYTES = {"u8": 1, "u16": 2, "u32": 4, "u64": 8}
SHAPES = ("fill", "fill_none", "test", "test_nullable", "test_pair", "cast")
ROUNDS = 600


def fail(message):
    sys.exit("part.py: " + message)


def load(parts, name):
    path = os.path.join(parts, name, "unit.toml")
    if not os.path.isfile(path):
        fail(f"no description at {path}")
    with open(path, "rb") as handle:
        part = tomllib.load(handle)
    if part.get("name") != name:
        fail(f"{path}: name is {part.get('name')!r}, the folder is {name!r}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        fail(f"{name}: a unit's name is lower-case letters, digits and hyphens")
    for key in ("upstream", "module", "config", "headers", "model", "record", "export", "defect", "workload"):
        if key not in part:
            fail(f"{path}: `{key}` is not stated")
    for key in ("repository", "ref", "project"):
        if key not in part["model"]:
            fail(f"{path}: the model's `{key}` is not stated")
    record = part["record"]
    for key in ("c", "size", "shape", "field"):
        if key not in record:
            fail(f"{path}: the record's `{key}` is not stated")
    # The fields, in the model's order, must account for every byte of the record exactly once:
    # a byte no field names would be a byte the model says nothing about.
    covered = [None] * record["size"]
    for field in record["field"]:
        for key in ("name", "type", "at"):
            if key not in field:
                fail(f"{path}: a field does not state `{key}`")
        if field["type"] not in BYTES:
            fail(f"{path}: {field['name']}: a field is one of {sorted(BYTES)}")
        for at in range(field["at"], field["at"] + BYTES[field["type"]]):
            if at >= record["size"] or covered[at] is not None:
                fail(f"{path}: byte {at} of the record is outside it or named twice")
            covered[at] = field["name"]
    if None in covered:
        fail(f"{path}: byte {covered.index(None)} of the record is named by no field")
    for export in part["export"]:
        for key in ("symbol", "c", "shape", "package"):
            if key not in export:
                fail(f"{path}: an entry does not state `{key}`")
        if export["shape"] not in SHAPES:
            fail(f"{path}: {export['symbol']}: a shape is one of {SHAPES}")
        if export["shape"] == "cast" and "admits" not in export:
            fail(f"{path}: {export['symbol']}: a cast states the word that admits a length (`admits`)")
    if part["defect"]["find"] == part["defect"]["replace"]:
        fail(f"{path}: the planted defect changes nothing")
    if "refused" not in part["workload"]:
        fail(f"{path}: the workload does not state what a refused unit prints (`refused`)")
    return part


def packages(part):
    found = []
    for export in part["export"]:
        for package in (export["package"], export.get("admits")):
            if package and package not in found:
                found.append(package)
    return found


def values(part):
    """The values the workflow's steps read, as shell variables."""
    name = part["name"]
    ident = name.replace("-", "_")
    upstream = part["upstream"]
    return {
        "UNIT": name,
        "UNIT_IDENT": ident,
        "UNIT_UPSTREAM": upstream,
        "UNIT_DIR": os.path.dirname(upstream),
        # The object that gives way, and the module it is one object of.
        "UNIT_OBJECT": os.path.splitext(os.path.basename(upstream))[0],
        "UNIT_MODULE": part["module"],
        "UNIT_CONFIG": part["config"],
        "UNIT_ENTRIES": " ".join(e["symbol"] for e in part["export"]),
        "UNIT_MODEL_REPOSITORY": part["model"]["repository"],
        "UNIT_MODEL_REF": part["model"]["ref"],
        "UNIT_MODEL_PROJECT": part["model"]["project"],
        "UNIT_PACKAGE": ident + "_model",
        "UNIT_PACKAGES": " ".join(packages(part)),
        "UNIT_RECORD_BYTES": part["record"]["size"],
        "UNIT_DEFECT_FIND": part["defect"]["find"],
        "UNIT_DEFECT_REPLACE": part["defect"]["replace"],
        "UNIT_PROGRAM": part["workload"].get("program", ""),
        "UNIT_REFUSED": part["workload"]["refused"],
    }


def fill(template, pairs):
    for key, value in pairs.items():
        template = template.replace("@" + key + "@", str(value))
    left = re.search(r"@[A-Z_]+@", template)
    if left:
        fail(f"a template still holds {left.group(0)}")
    return template


# ---------------------------------------------------------------------------------------------
# words.rs: the model's words over the record's bytes. Safe code; no pointer is seen here.

WORDS_HEAD = """//! The @NAME@ unit's words over the record's bytes: `@RECORD_C@`, @SIZE@ bytes.
//! Written by the unit kit from the unit's description. Each word is a package
//! LexLean projected from holo-linux's `@PROJECT@` (no_std, unsafe code
//! forbidden); nothing in those is written by hand. This file states what the
//! model does not: at which bytes of the record each field lies. It reads the
//! fields there, gives them to a word as plain values, and lays an answered
//! record out again. It holds no pointer and no unsafe code: the boundary, the
//! replay and the caller's sum all go through it.
#![allow(dead_code)]

@MODS@
/// The record as the kernel lays it out.
pub type Record = [u8; @SIZE@];

/// The record's fields as plain values, in the model's order: @FIELD_NAMES@.
pub type Fields = (@FIELD_TYPES@);

/// Each field, read where the description says it lies.
pub fn fields(record: &Record) -> Fields {
    (
@READS@
    )
}

/// The record with each field laid where the description says it lies.
pub fn record(fields: Fields) -> Record {
@LETS@
    [
@BYTES@
    ]
}
"""

WORD = {
    "fill": """
/// `@C@`: the record the word answers.
pub fn @SYMBOL@(a: u32, b: u32) -> Record {
    let @PACKAGE@::@MAKE@(@BINDS@) = @PACKAGE@::run(a, b);
    record((@BINDS@))
}
""",
    "fill_none": """
/// `@C@`: the record the word answers.
pub fn @SYMBOL@() -> Record {
    let @PACKAGE@::@MAKE@(@BINDS@) = @PACKAGE@::run();
    record((@BINDS@))
}
""",
    "test": """
/// `@C@`: what the word answers for the record.
pub fn @SYMBOL@(given: &Record) -> bool {
    let (@BINDS@) = fields(given);
    @PACKAGE@::run(@PACKAGE@::@MAKE@(@BINDS@))
}
""",
    "test_nullable": """
/// `@C@`: what the word answers for the record, or for no record.
pub fn @SYMBOL@(given: Option<&Record>) -> i32 {
    match given {
        Some(given) => {
            let (@BINDS@) = fields(given);
            @PACKAGE@::run(true, @PACKAGE@::@MAKE@(@BINDS@))
        }
        // No record: the word is told so, and is given a record of zeros it must not consult.
        None => @PACKAGE@::run(false, @PACKAGE@::@MAKE@(@ZEROS@)),
    }
}
""",
    "test_pair": """
/// `@C@`: what the word answers for the two records.
pub fn @SYMBOL@(given: &Record, other: &Record) -> bool {
    let (@BINDS@) = fields(given);
    let (@OTHERS@) = fields(other);
    @PACKAGE@::run(@PACKAGE@::@MAKE@(@BINDS@), @PACKAGE@::@MAKE@(@OTHERS@))
}
""",
    "cast": """
/// Whether `@SYMBOL@` reads the record and hands it back, from the length alone.
pub fn @SYMBOL@_admits(len: u64) -> bool {
    @ADMITS@::run(len)
}

/// `@C@`: what the word answers for the length and the record, or no record.
pub fn @SYMBOL@(len: u64, given: Option<&Record>) -> i32 {
    match given {
        Some(given) => {
            let (@BINDS@) = fields(given);
            @PACKAGE@::run(len, true, @PACKAGE@::@MAKE@(@BINDS@))
        }
        None => @PACKAGE@::run(len, false, @PACKAGE@::@MAKE@(@ZEROS@)),
    }
}
""",
}


def words(part, pairs):
    record = part["record"]
    fields = record["field"]
    mods = "".join(
        f'#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]\n#[path = "{p}.rs"]\npub mod {p};\n'
        for p in packages(part))
    reads, lets, laid = [], [], [None] * record["size"]
    for index, field in enumerate(fields):
        at, size = field["at"], BYTES[field["type"]]
        taken = ", ".join(f"record[{at + i}]" for i in range(size))
        reads.append(f"        {field['type']}::from_ne_bytes([{taken}]),")
        lets.append(f"    let f{index} = fields.{index}.to_ne_bytes();")
        for i in range(size):
            laid[at + i] = f"f{index}[{i}]"
    text = fill(WORDS_HEAD, dict(pairs, MODS=mods,
                                 FIELD_NAMES=", ".join(f["name"] for f in fields),
                                 FIELD_TYPES=", ".join(f["type"] for f in fields),
                                 READS="\n".join(reads), LETS="\n".join(lets),
                                 BYTES="\n".join(f"        {b}," for b in laid)))
    binds = ", ".join(f"f{i}" for i in range(len(fields)))
    others = ", ".join(f"g{i}" for i in range(len(fields)))
    zeros = ", ".join("0" for _ in fields)
    for export in part["export"]:
        text += fill(WORD[export["shape"]], dict(pairs, SYMBOL=export["symbol"], C=export["c"],
                                                 PACKAGE=export["package"], ADMITS=export.get("admits", ""),
                                                 MAKE=record["shape"], BINDS=binds, OTHERS=others, ZEROS=zeros))
    return text


# ---------------------------------------------------------------------------------------------
# boundary.rs: the C-callable entries. The only unsafe code of the unit.

BOUNDARY_HEAD = """//! The boundary of the @NAME@ unit: the only code between the kernel and the
//! unit's model, written by the unit kit from the unit's description. Each
//! entry is one the kernel's header declares. It copies the record the kernel
//! points at into @SIZE@ bytes, gives them to the model's word through
//! `words.rs`, and copies an answered record back. The model's words never see
//! a pointer; that a null pointer or a short length means "do not read" is
//! decided here, by asking the model before reading.
#![no_std]

#[path = "words.rs"]
mod words;

use words::Record;

/// The record at `at`, copied out.
///
/// # Safety
/// The kernel's contract: `at` points at a readable record.
unsafe fn load(at: *const u8) -> Record {
    unsafe { core::ptr::read_unaligned(at.cast::<Record>()) }
}

/// `record`, copied to `at`.
///
/// # Safety
/// The kernel's contract: `at` points at a writable record.
unsafe fn store(at: *mut u8, record: Record) {
    unsafe { core::ptr::write_unaligned(at.cast::<Record>(), record) }
}
"""

ENTRY = {
    "fill": """
/// `@C@`
///
/// # Safety
/// The kernel's contract: `out` points at a writable record.
#[no_mangle]
pub unsafe extern "C" fn @SYMBOL@(out: *mut u8, a: u32, b: u32) {
    unsafe { store(out, words::@SYMBOL@(a, b)) }
}
""",
    "fill_none": """
/// `@C@`
///
/// # Safety
/// The kernel's contract: `out` points at a writable record.
#[no_mangle]
pub unsafe extern "C" fn @SYMBOL@(out: *mut u8) {
    unsafe { store(out, words::@SYMBOL@()) }
}
""",
    "test": """
/// `@C@`
///
/// # Safety
/// The kernel's contract: `given` points at a readable record.
#[no_mangle]
pub unsafe extern "C" fn @SYMBOL@(given: *const u8) -> bool {
    words::@SYMBOL@(&unsafe { load(given) })
}
""",
    "test_nullable": """
/// `@C@`
///
/// # Safety
/// The kernel's contract: `given` is null or points at a readable record.
#[no_mangle]
pub unsafe extern "C" fn @SYMBOL@(given: *const u8) -> i32 {
    if given.is_null() {
        words::@SYMBOL@(None)
    } else {
        words::@SYMBOL@(Some(&unsafe { load(given) }))
    }
}
""",
    "test_pair": """
/// `@C@`
///
/// # Safety
/// The kernel's contract: both point at readable records.
#[no_mangle]
pub unsafe extern "C" fn @SYMBOL@(given: *const u8, other: *const u8) -> bool {
    words::@SYMBOL@(&unsafe { load(given) }, &unsafe { load(other) })
}
""",
    "cast": """
/// `@C@`
///
/// # Safety
/// The kernel's contract: `given` is null or points at `len` readable bytes,
/// and `out` points at a writable pointer.
#[no_mangle]
pub unsafe extern "C" fn @SYMBOL@(given: *const u8, len: usize, out: *mut *const u8) -> i32 {
    // The model says from the length alone whether the record may be read and handed back.
    if !words::@SYMBOL@_admits(len as u64) {
        return words::@SYMBOL@(len as u64, None);
    }
    unsafe { out.write_unaligned(given) };
    if given.is_null() {
        words::@SYMBOL@(len as u64, None)
    } else {
        words::@SYMBOL@(len as u64, Some(&unsafe { load(given) }))
    }
}
""",
}

BOUNDARY_TAIL = """
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
"""


def boundary(part, pairs):
    text = fill(BOUNDARY_HEAD, pairs)
    for export in part["export"]:
        text += fill(ENTRY[export["shape"]], dict(pairs, SYMBOL=export["symbol"], C=export["c"]))
    return text + BOUNDARY_TAIL


# ---------------------------------------------------------------------------------------------
# The glue: exports only. The module's name, licence and state are its other objects'.

GLUE = """// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The kernel's side of the @NAME@ unit's boundary, written by the unit kit: it
 * exports what the unit's header declares. The functions are the object built
 * from boundary.rs and the words LexLean projected. Nothing here computes. The
 * headers are the ones the kernel's own file reads, in its order, so that each
 * export carries the version the kernel gives it.
 */
@INCLUDES@

@EXPORTS@
"""


def glue(part, pairs):
    includes = "\n".join(f"#include <{h}>" for h in part["headers"])
    exports = "\n".join(
        f"{'EXPORT_SYMBOL_GPL' if e.get('gpl') else 'EXPORT_SYMBOL'}({e['symbol']});" for e in part["export"])
    return fill(GLUE, dict(pairs, INCLUDES=includes, EXPORTS=exports))


# ---------------------------------------------------------------------------------------------
# vectors.rs: every recorded call, against the model.

VECTORS_HEAD = """//! Is every call a lockstep run recorded what the unit's model answers?
//!
//! A run's `.calls` file holds one call a line (the entry, `rdi`, `rsi`, `rdx`,
//! bytes this unit does not use, and what was returned) and its `.memory` file
//! holds, for the same call, the @SIZE@ bytes each of those three arguments
//! pointed at when the call was entered and when it returned. The run's
//! console says which entry is at which address. This program gives each call
//! to the model's words through `words.rs`, the same code the unit is built
//! from, and compares: the value returned, the record left behind, and, where
//! a record must not be touched, that it was not. It exits 1 if any call
//! differs or was not recorded whole, and 2 if there was no call to judge.
//!
//! usage: vectors RUN.calls RUN.memory RUN.console
#[path = "words.rs"]
mod words;

use words::Record;

fn hex(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap_or_else(|_| panic!("not hexadecimal: {text}"))
}

/// The bytes a `.memory` word holds; none for `-`.
fn bytes(word: &str) -> Vec<u8> {
    if word == "-" {
        return Vec::new();
    }
    (0..word.len() / 2).map(|i| hex(&word[2 * i..2 * i + 2]) as u8).collect()
}

fn whole(bytes: &[u8]) -> Option<Record> {
    bytes.try_into().ok()
}

/// A call, judged: `None` where what the judgement needs was not recorded.
fn judge(name: &str, args: [u64; 3], ret: Option<u64>, before: &[Vec<u8>], after: &[Vec<u8>]) -> Option<bool> {
    match name {
@ARMS@
        other => panic!("the console names an entry this unit does not have: {other}"),
    }
}

fn main() {
    let mut paths = std::env::args().skip(1);
    let usage = "usage: vectors RUN.calls RUN.memory RUN.console";
    let (calls, memory, console) = (paths.next().expect(usage), paths.next().expect(usage), paths.next().expect(usage));
    let read = |path: &str| String::from_utf8_lossy(&std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))).into_owned();
    // `UNIT-ENTRY 0xADDRESS NAME`, one a line, as the first program printed them.
    let mut names = std::collections::BTreeMap::new();
    for line in read(&console).lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() == 3 && words[0] == "UNIT-ENTRY" {
            names.insert(hex(words[1].trim_start_matches("0x")), words[2].to_string());
        }
    }
    let (calls_text, memory_text) = (read(&calls), read(&memory));
    let (call_lines, memory_lines): (Vec<&str>, Vec<&str>) = (calls_text.lines().collect(), memory_text.lines().collect());
    assert!(call_lines.len() == memory_lines.len(), "{} calls and {} memory lines", call_lines.len(), memory_lines.len());
    let (mut agree, mut differ, mut unrecorded) = (0u64, 0u64, 0u64);
    let mut by_name = std::collections::BTreeMap::new();
    let mut distinct = std::collections::BTreeSet::new();
    for (call, kept) in call_lines.iter().zip(&memory_lines) {
        let call: Vec<&str> = call.split(' ').collect();
        let kept: Vec<&str> = kept.split(' ').collect();
        assert!(call.len() == 6 && kept.len() == 7 && call[0] == kept[0], "a call is six words and its memory seven: {call:?} {kept:?}");
        let name = names.get(&hex(call[0])).unwrap_or_else(|| panic!("no entry is at {}", call[0])).clone();
        let args = [hex(call[1]), hex(call[2]), hex(call[3])];
        let ret = if call[5] == "-" { None } else { Some(hex(call[5])) };
        let memory: Vec<Vec<u8>> = kept[1..].iter().map(|word| bytes(word)).collect();
        let count: &mut (u64, u64) = by_name.entry(name.clone()).or_default();
        match judge(&name, args, ret, &memory[..3], &memory[3..]) {
            Some(true) => {
                agree += 1;
                count.0 += 1;
            }
            Some(false) => {
                if differ < 8 {
                    println!("differs: {name} {call:?} {kept:?}");
                }
                differ += 1;
                count.1 += 1;
            }
            None => unrecorded += 1,
        }
        distinct.insert((name, kept[1..4].join(" "), call[1..4].join(" ")));
    }
    for (name, (agreed, differed)) in &by_name {
        println!("{calls}: {name}: {agreed} agree, {differed} differ");
    }
    println!(
        "{calls}: {agree} calls agree with the model, {differ} differ, {unrecorded} not recorded whole; {} distinct inputs",
        distinct.len()
    );
    if differ != 0 || unrecorded != 0 {
        std::process::exit(1);
    }
    if agree == 0 {
        println!("{calls}: no call was recorded, so nothing was decided");
        std::process::exit(2);
    }
}
"""

ARM = {
    # rdi is where the record goes; rsi and rdx are the two numbers, 32 bits each.
    "fill": """        "@SYMBOL@" => {
            let left = whole(&after[0])?;
            Some(left == words::@SYMBOL@(args[1] as u32, args[2] as u32))
        }""",
    "fill_none": """        "@SYMBOL@" => {
            let left = whole(&after[0])?;
            Some(left == words::@SYMBOL@())
        }""",
    # A truth comes back in the low byte of rax; the record must be left as it was.
    "test": """        "@SYMBOL@" => {
            let (given, left) = (whole(&before[0])?, whole(&after[0])?);
            Some((ret? & 0xff != 0) == words::@SYMBOL@(&given) && given == left)
        }""",
    "test_nullable": """        "@SYMBOL@" => {
            if args[0] == 0 {
                return Some(ret? as u32 as i32 == words::@SYMBOL@(None));
            }
            let (given, left) = (whole(&before[0])?, whole(&after[0])?);
            Some(ret? as u32 as i32 == words::@SYMBOL@(Some(&given)) && given == left)
        }""",
    "test_pair": """        "@SYMBOL@" => {
            let (given, other) = (whole(&before[0])?, whole(&before[1])?);
            let (left, right) = (whole(&after[0])?, whole(&after[1])?);
            Some((ret? & 0xff != 0) == words::@SYMBOL@(&given, &other) && given == left && other == right)
        }""",
    # rsi is the length, rdx where the pointer goes. Admitted: the pointer there is rdi after
    # the call. Not admitted: what is there is what was there, and the record is not consulted.
    "cast": """        "@SYMBOL@" => {
            let (was, left) = (before[2].get(..8)?, after[2].get(..8)?);
            if !words::@SYMBOL@_admits(args[1]) {
                return Some(ret? as u32 as i32 == words::@SYMBOL@(args[1], None) && was == left);
            }
            if left != args[0].to_le_bytes() {
                return Some(false);
            }
            if args[0] == 0 {
                return Some(ret? as u32 as i32 == words::@SYMBOL@(args[1], None));
            }
            let given = whole(&before[0])?;
            Some(ret? as u32 as i32 == words::@SYMBOL@(args[1], Some(&given)))
        }""",
}


def vectors(part, pairs):
    arms = "\n".join(fill(ARM[e["shape"]], dict(pairs, SYMBOL=e["symbol"])) for e in part["export"])
    return fill(VECTORS_HEAD, dict(pairs, ARMS=arms))


# ---------------------------------------------------------------------------------------------
# The caller and what its calls add up to. One stated sequence of numbers makes the same calls in
# every run; the C below and the Rust after it draw from it in the same order.

EXERCISE_HEAD = """// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * A caller for the @NAME@ unit, written by the unit kit from the unit's
 * description: @ROUNDS@ rounds, each calling every entry of the unit on records
 * filled from one stated sequence, the same in every run. Every answer, and
 * every record an entry leaves behind, is folded into `result` for the first
 * program to read; it compares that with what the unit's model answers for the
 * same calls. This file decides nothing, and it fills records by their bytes:
 * it names no field.
 */
#include <linux/module.h>
#include <linux/string.h>
#include <linux/types.h>
@INCLUDES@

#define RECORD_BYTES @SIZE@

static unsigned long long result;
module_param(result, ullong, 0444);

static u32 x = 0x12345678;
static u64 sum;

static u32 pick(void)
{
	x = x * 1103515245u + 12345u;
	return x >> 8;
}

static void fold(u64 value)
{
	sum = sum * 1099511628211ull + value;
}

static void fold_record(const u8 *record)
{
	int i;

	for (i = 0; i < RECORD_BYTES; i++)
		fold(record[i]);
}

/* One field's value: often 0, all ones or a value the description lists, else any. */
static u64 value(const u64 *listed, u32 count)
{
	u32 kind = pick() % 8;
	u32 any = pick();

	if (kind == 0)
		return 0;
	if (kind == 1)
		return ~0ull;
	if (kind < 5 && count)
		return listed[any % count];
	if (kind < 7)
		return any % 4;
	return any;
}

static void scramble(u8 *record)
{
@SCRAMBLE@
}

static int __init unit_exercise_init(void)
{
	u8 given[RECORD_BYTES] __aligned(8), other[RECORD_BYTES] __aligned(8);
	u8 marker __aligned(8);
	u32 round, a, b;

	for (round = 0; round < @ROUNDS@; round++) {
		scramble(given);
		if (pick() % 2)
			memcpy(other, given, RECORD_BYTES);
		else
			scramble(other);
		a = (u32)value(NULL, 0);
		b = (u32)value(NULL, 0);
@CALLS@
	}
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

CALL_C = {
    "fill": """		{
			u8 out[RECORD_BYTES] __aligned(8);

			memset(out, 0xa5, RECORD_BYTES);
			@SYMBOL@((@RECORD_C@ *)out, a, b);
			fold_record(out);
		}""",
    "fill_none": """		{
			u8 out[RECORD_BYTES] __aligned(8);

			memset(out, 0x5a, RECORD_BYTES);
			@SYMBOL@((@RECORD_C@ *)out);
			fold_record(out);
		}""",
    "test": """		fold(@SYMBOL@((const @RECORD_C@ *)given) ? 1 : 0);""",
    "test_nullable": """		fold((u32)@SYMBOL@((const @RECORD_C@ *)given));
		if (round % 16 == 0)
			fold((u32)@SYMBOL@(NULL));""",
    "test_pair": """		fold(@SYMBOL@((const @RECORD_C@ *)given, (const @RECORD_C@ *)other) ? 1 : 0);""",
    "cast": """		{
			@RECORD_C@ *out = (@RECORD_C@ *)&marker;
			size_t len = pick() % 4 ? pick() % (2 * RECORD_BYTES + 1) : pick();
			const void *from = round % 16 == 5 ? NULL : given;

			fold((u32)@SYMBOL@(from, len, &out));
			fold((const void *)out == from ? 1 : (u8 *)out == &marker ? 2 : 3);
		}""",
}

EXPECT_HEAD = """//! What the caller's calls add up to when the unit answers as its model does.
//! It repeats the sequence `unit_exercise.c` makes its calls from and gives
//! each call to the model's words through `words.rs`. Written by the unit kit;
//! prints one number.
#[path = "words.rs"]
mod words;

use words::Record;

struct Sequence {
    x: u32,
    sum: u64,
}

impl Sequence {
    fn pick(&mut self) -> u32 {
        self.x = self.x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        self.x >> 8
    }

    fn fold(&mut self, value: u64) {
        self.sum = self.sum.wrapping_mul(1_099_511_628_211).wrapping_add(value);
    }

    fn fold_record(&mut self, record: &Record) {
        for &byte in record {
            self.fold(u64::from(byte));
        }
    }

    fn value(&mut self, listed: &[u64]) -> u64 {
        let kind = self.pick() % 8;
        let any = self.pick();
        if kind == 0 {
            0
        } else if kind == 1 {
            !0
        } else if kind < 5 && !listed.is_empty() {
            listed[any as usize % listed.len()]
        } else if kind < 7 {
            u64::from(any % 4)
        } else {
            u64::from(any)
        }
    }

    fn scramble(&mut self) -> Record {
        words::record((
@SCRAMBLE@
        ))
    }
}

fn main() {
    let mut s = Sequence { x: 0x1234_5678, sum: 0 };
    for round in 0..@ROUNDS@u32 {
        let given = s.scramble();
        let other = if s.pick() % 2 != 0 { given } else { s.scramble() };
        let a = s.value(&[]) as u32;
        let b = s.value(&[]) as u32;
        let _ = (round, &other, a, b);
@CALLS@
    }
    println!("{}", s.sum);
}
"""

CALL_RS = {
    "fill": """        s.fold_record(&words::@SYMBOL@(a, b));""",
    "fill_none": """        s.fold_record(&words::@SYMBOL@());""",
    "test": """        s.fold(u64::from(words::@SYMBOL@(&given)));""",
    "test_nullable": """        s.fold(u64::from(words::@SYMBOL@(Some(&given)) as u32));
        if round % 16 == 0 {
            s.fold(u64::from(words::@SYMBOL@(None) as u32));
        }""",
    "test_pair": """        s.fold(u64::from(words::@SYMBOL@(&given, &other)));""",
    "cast": """        {
            let len = if s.pick() % 4 != 0 { u64::from(s.pick() % (2 * @SIZE@ + 1)) } else { u64::from(s.pick()) };
            let from = if round % 16 == 5 { None } else { Some(&given) };
            s.fold(u64::from(words::@SYMBOL@(len, from) as u32));
            s.fold(if words::@SYMBOL@_admits(len) { 1 } else { 2 });
        }""",
}


def exercise(part, pairs):
    record = part["record"]
    scramble_c, scramble_rs = [], []
    for index, field in enumerate(record["field"]):
        listed = field.get("values", [])
        size = BYTES[field["type"]]
        if listed:
            scramble_c.append(f"\tstatic const u64 listed{index}[] = {{ {', '.join(str(v) + 'ull' for v in listed)} }};")
    scramble_c.append("\tu64 v;")
    scramble_c.append("")
    for index, field in enumerate(record["field"]):
        listed = field.get("values", [])
        size = BYTES[field["type"]]
        chosen = f"value(listed{index}, {len(listed)})" if listed else "value(NULL, 0)"
        # The low bytes of the value, laid at the field's offset: x86-64 is little-endian.
        scramble_c.append(f"\tv = {chosen};")
        scramble_c.append(f"\tmemcpy(record + {field['at']}, &v, {size});")
        scramble_rs.append(f"            self.value(&[{', '.join(str(v) for v in listed)}]) as {field['type']},")
    calls_c = "\n".join(fill(CALL_C[e["shape"]], dict(pairs, SYMBOL=e["symbol"])) for e in part["export"])
    calls_rs = "\n".join(fill(CALL_RS[e["shape"]], dict(pairs, SYMBOL=e["symbol"])) for e in part["export"])
    includes = "\n".join(f"#include <{h}>" for h in part["headers"])
    c = fill(EXERCISE_HEAD, dict(pairs, INCLUDES=includes, SCRAMBLE="\n".join(scramble_c), CALLS=calls_c))
    rs = fill(EXPECT_HEAD, dict(pairs, SCRAMBLE="\n".join(scramble_rs), CALLS=calls_rs))
    return c, rs


# A part's run: the first program loads the module, says where the unit's own code is inside
# it, exercises it, and the distribution then boots on that kernel and powers off.
SCRIPT = """# Written by the unit kit for a unit that is part of a kernel module.
# The first program loads the module holding the unit, its caller and its workload; the
# distribution then boots and powers off.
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


def generate(parts, name, out):
    part = load(parts, name)
    env = values(part)
    record = part["record"]
    pairs = {
        "NAME": name,
        "PROJECT": part["model"]["project"],
        "RECORD_C": record["c"],
        "SIZE": record["size"],
        "ROUNDS": ROUNDS,
    }
    files = {
        "words.rs": words(part, pairs),
        "boundary.rs": boundary(part, pairs),
        env["UNIT_IDENT"] + "_glue.c": glue(part, pairs),
        "vectors.rs": vectors(part, pairs),
        "exercise.script": SCRIPT,
    }
    files["unit_exercise.c"], files["expect.rs"] = exercise(part, pairs)
    files["unit.env"] = "".join(f"{key}={shlex.quote(str(val))}\n" for key, val in env.items())
    os.makedirs(out, exist_ok=True)
    for file, text in files.items():
        with open(os.path.join(out, file), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    return files


def main(argv):
    if len(argv) == 3 and argv[1] == "list":
        if os.path.isdir(argv[2]):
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
        fail("usage: part.py list PARTS | gen PARTS NAME OUT | show PARTS NAME")


if __name__ == "__main__":
    main(sys.argv)
