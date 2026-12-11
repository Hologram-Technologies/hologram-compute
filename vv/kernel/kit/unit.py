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
        if export.get("shape") != "fold":
            fail(f"{path}: {export.get('symbol')}: the only shape written today is `fold`")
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
        "UNIT_OBJECT": os.path.splitext(os.path.basename(upstream))[0],
        "UNIT_CONFIG": unit["config"],
        "UNIT_ENTRIES": " ".join(e["symbol"] for e in unit["export"]),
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


def generate(units, name, out):
    unit = load(units, name)
    env = values(unit)
    export = unit["export"][0]
    table = unit.get("table")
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


def main(argv):
    if len(argv) == 3 and argv[1] == "list":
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
