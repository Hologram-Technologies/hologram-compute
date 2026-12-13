//! One lockstep run: boot a kernel on the x86-64 core from given bytes, drive
//! its console from a script, and write down what the machine did to the world.
//!
//! Two runs from the same bytes are compared by their traces. The trace is the
//! console, every `virtio-blk` request in order, the disk left behind and how
//! the machine stopped; each is named by BLAKE3. Whether two traces agree is
//! not decided here: the record this writes (97 bytes as 194 characters of
//! hexadecimal text) is what holo-linux's `Kernel.Lockstep` word is asked about.
//!
//! With `--unit LO:HI` the run watches one kernel unit (a module's code): the
//! guest's clocks stand still while it runs, every call into an `--entry` is
//! recorded as a test vector, and the instructions that ran are listed. That
//! is what lets a unit built from other code be compared with the reference.
//!
//! ```text
//! cargo run --release -p holospaces --example lockstep -- \
//!   --kernel vmlinux --initrd initrd.cpio --disk disk.img --ram-mib 1024 \
//!   --cmdline "console=ttyS0 root=/dev/vda rw" --script boot.script --out run-a
//! ```
//!
//! The script is lines of `expect TEXT` (run until the console shows TEXT after
//! the last match), `send TEXT` (type TEXT and a newline), `halt` (run until
//! the machine powers off), `stop` (end the run here), `hold` (hold the guest's
//! clocks still: the watched unit is about to be loaded) and `probe` (wait for
//! the guest to come to rest, watch the unit it has just described on its
//! console, and let the clocks run). The script is read between slices of
//! `--slice` clock steps, so a line is typed at the same guest time in every
//! run.
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use holospaces::emulator::x64::{Cpu, Halt, UnitRecord, UnitWatch};

struct Args {
    kernel: PathBuf,
    initrd: PathBuf,
    disk: Option<PathBuf>,
    ram_mib: usize,
    cmdline: String,
    script: PathBuf,
    out: PathBuf,
    unit: Option<(u64, u64)>,
    entries: Vec<u64>,
    own: Vec<std::ops::Range<u64>>,
    data_limit: usize,
    /// Bytes a call may keep of what it read and wrote; 0 keeps none.
    touch: usize,
    record: Option<UnitRecord>,
    watches: Vec<UnitWatch>,
    slice: u64,
    budget: u64,
    acpi: bool,
}

fn hex(text: &str) -> u64 {
    u64::from_str_radix(text.trim_start_matches("0x"), 16)
        .unwrap_or_else(|_| panic!("not a hexadecimal address: {text}"))
}

fn args() -> Args {
    let mut a = Args {
        kernel: PathBuf::new(),
        initrd: PathBuf::new(),
        disk: None,
        ram_mib: 1024,
        cmdline: String::new(),
        script: PathBuf::new(),
        out: PathBuf::from("lockstep"),
        unit: None,
        entries: Vec::new(),
        own: Vec::new(),
        data_limit: 1 << 16,
        touch: 0,
        record: None,
        watches: Vec::new(),
        slice: 2_000_000,
        budget: 200_000_000_000,
        acpi: true,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--kernel" => a.kernel = value().into(),
            "--initrd" => a.initrd = value().into(),
            "--disk" => a.disk = Some(value().into()),
            "--ram-mib" => a.ram_mib = value().parse().expect("--ram-mib is a number"),
            "--cmdline" => a.cmdline = value(),
            "--script" => a.script = value().into(),
            "--out" => a.out = value().into(),
            "--unit" => {
                let v = value();
                let (lo, hi) = v.split_once(':').expect("--unit is LO:HI");
                a.unit = Some((hex(lo), hex(hi)));
            }
            "--entry" => a.entries.push(hex(&value())),
            // How many bytes at the second argument each call records (64 KiB unless said).
            "--data-limit" => a.data_limit = value().parse().expect("--data-limit is a number"),
            "--touch" => a.touch = value().parse().expect("--touch is a number"),
            // LO:HI, again for each: the clocks stand still only inside these, not the whole unit.
            "--own" => {
                let v = value();
                let (lo, hi) = v.split_once(':').expect("--own is LO:HI");
                a.own.push(hex(lo)..hex(hi));
            }
            // ARGUMENT:SIZE[:OFFSET:LENGTH]: with each call, the structure the argument
            // points at, before and after, and what the pointer at OFFSET in it points at.
            "--record" => {
                let v = value();
                let n: Vec<usize> = v.split(':').map(|w| w.parse().expect("--record is numbers")).collect();
                assert!(n.len() == 2 || n.len() == 4, "--record is ARGUMENT:SIZE[:OFFSET:LENGTH]");
                a.record = Some(UnitRecord {
                    argument: n[0],
                    size: n[1],
                    pointer: (n.len() == 4).then(|| (n[2], n[3])),
                    short_length: true,
                });
            }
            // ENTRY:ARGUMENT:SIZE, as often as wanted: with each call of that entry (counted
            // from 0), SIZE bytes at the pointer in that argument, before and after.
            "--watch" => {
                let v = value();
                let n: Vec<usize> = v.split(':').map(|w| w.parse().expect("--watch is numbers")).collect();
                assert!(n.len() == 3, "--watch is ENTRY:ARGUMENT:SIZE");
                a.watches.push(UnitWatch { entry: n[0], argument: n[1], size: n[2] });
            }
            "--slice" => a.slice = value().parse().expect("--slice is a number"),
            "--budget" => a.budget = value().parse().expect("--budget is a number"),
            "--no-acpi-devices" => a.acpi = false,
            other => panic!("unknown argument {other}"),
        }
    }
    assert!(
        !a.kernel.as_os_str().is_empty() && !a.initrd.as_os_str().is_empty(),
        "--kernel and --initrd are required"
    );
    a
}

fn read(path: &PathBuf) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

fn name(bytes: &[u8]) -> blake3::Hash {
    blake3::hash(bytes)
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn main() {
    let a = args();
    let kernel = read(&a.kernel);
    let initrd = read(&a.initrd);
    let disk = a.disk.as_ref().map(read);
    let script = String::from_utf8(read(&a.script)).expect("the script is text");

    let mut cpu = Cpu::boot_linux_initrd(a.ram_mib << 20, &kernel, &initrd, disk, &a.cmdline);
    if a.acpi {
        cpu.describe_devices_in_acpi();
    }
    cpu.trace_block_requests();
    if let Some((lo, hi)) = a.unit {
        cpu.probe_unit(lo..hi, &a.entries, a.data_limit);
        cpu.probe_touch(a.touch);
        if !a.own.is_empty() {
            cpu.probe_own(a.own.clone());
        }
        if let Some(record) = a.record {
            cpu.probe_record(record);
        }
        for watch in &a.watches {
            cpu.probe_watch(*watch);
        }
    }

    let started = Instant::now();
    let mut seen = 0usize; // console bytes the script has matched past
    let mut spent = 0u64;
    let mut stop = Halt::OutOfBudget;
    let mut ended = false;
    let mut failed = false; // the script could not be followed to its end
    'script: for line in script.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (verb, rest) = line.split_once(' ').unwrap_or((line, ""));
        match verb {
            "send" => {
                cpu.feed_console(rest.as_bytes());
                cpu.feed_console(b"\n");
            }
            "expect" | "halt" => loop {
                if verb == "expect" {
                    if let Some(at) = find(&cpu.console()[seen..], rest.as_bytes()) {
                        seen += at + rest.len();
                        break;
                    }
                }
                if spent >= a.budget {
                    eprintln!("lockstep: out of budget waiting at `{line}`");
                    failed = true;
                    break 'script;
                }
                let halt = cpu.run(a.slice);
                spent += a.slice;
                if halt != Halt::OutOfBudget {
                    stop = halt;
                    ended = true;
                    if verb == "expect" {
                        eprintln!("lockstep: the machine stopped ({halt:?}) waiting at `{line}`");
                        failed = true;
                    }
                    break 'script;
                }
            },
            "stop" => {
                ended = true;
                break 'script;
            }
            "hold" => cpu.hold_clock(true),
            // The guest has said where the unit is: `UNIT-TEXT base size` and one
            // `UNIT-ENTRY address` for each entry point. Watch it from here on.
            "probe" => {
                // With the clocks held, first let the guest come to rest: it has
                // printed its last line and waits for input. At rest means the
                // idle loop comes round to its halt again and again with nothing
                // in between, which is the same state whatever the unit's load
                // cost. Only then do the clocks run again.
                if cpu.clock_is_held() {
                    let before = cpu.insns();
                    let mut rounds = 0u32;
                    let mut turns = 0u64;
                    while rounds < 64 {
                        let at = cpu.insns();
                        let (halt, idle) = cpu.run_until_idle(a.slice);
                        turns += 1;
                        if halt != Halt::OutOfBudget || turns > 100_000 {
                            eprintln!("lockstep: the guest did not come to rest ({halt:?})");
                            failed = true;
                            break 'script;
                        }
                        rounds = if idle && cpu.insns() - at < 20_000 {
                            rounds + 1
                        } else {
                            0
                        };
                    }
                    eprintln!(
                        "lockstep: at rest after {} held instructions",
                        cpu.insns() - before
                    );
                }
                let text = String::from_utf8_lossy(cpu.console()).into_owned();
                let mut unit = None;
                let mut entries = Vec::new();
                for said in text.lines() {
                    let mut words = said.split_whitespace();
                    match words.next() {
                        Some("UNIT-TEXT") => {
                            let base = hex(words.next().expect("UNIT-TEXT base"));
                            let size: u64 = words
                                .next()
                                .and_then(|s| s.parse().ok())
                                .expect("UNIT-TEXT size");
                            unit = Some((base, base + size));
                        }
                        Some("UNIT-ENTRY") => {
                            entries.push(hex(words.next().expect("UNIT-ENTRY address")))
                        }
                        _ => {}
                    }
                }
                let Some((lo, hi)) = unit.filter(|&(lo, _)| lo != 0) else {
                    eprintln!("lockstep: the guest did not say where the unit is");
                    failed = true;
                    break 'script;
                };
                eprintln!("lockstep: probing {lo:#x}..{hi:#x}, entries {entries:x?}");
                cpu.probe_unit(lo..hi, &entries, a.data_limit);
                cpu.probe_touch(a.touch);
                if let Some(record) = a.record {
                    cpu.probe_record(record);
                }
                for watch in &a.watches {
                    cpu.probe_watch(*watch);
                }
                cpu.hold_clock(false);
            }
            other => panic!("unknown script verb {other}"),
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "lockstep: {} instructions in {seconds:.1} s ({:.1} million a second), stop {stop:?}",
        cpu.insns(),
        cpu.insns() as f64 / seconds / 1e6
    );

    // The block requests as text, one a line, and their name.
    let mut blocks = String::new();
    for r in cpu.block_trace() {
        let _ = writeln!(
            blocks,
            "{} {} {} {} {}",
            r.kind,
            r.sector,
            r.bytes,
            blake3::Hash::from(r.data).to_hex(),
            r.status
        );
    }
    let console = cpu.console().to_vec();
    let disk = cpu.disk_digest().unwrap_or([0u8; 32]);
    let stop_byte: u8 = match stop {
        Halt::Halted => 1,
        Halt::OutOfBudget => u8::from(ended) * 2,
        _ => 3,
    };

    // What `Kernel.Lockstep` compares: three names and how the machine stopped.
    let mut record = Vec::with_capacity(97);
    record.extend_from_slice(name(&console).as_bytes());
    record.extend_from_slice(name(blocks.as_bytes()).as_bytes());
    record.extend_from_slice(&disk);
    record.push(stop_byte);

    let mut calls = String::new();
    for c in cpu.unit_calls() {
        let data: String = c.data.iter().map(|b| format!("{b:02x}")).collect();
        let ret = c.ret.map_or_else(|| "-".into(), |r| format!("{r:x}"));
        let _ = write!(
            calls,
            "{:x} {:x} {:x} {:x} {data} {ret}",
            c.entry, c.args[0], c.args[1], c.args[2]
        );
        if a.record.is_some() {
            // An empty field is written `-`, so a line always has the same number of words.
            let hexed = |bytes: &[u8]| {
                if bytes.is_empty() {
                    "-".to_string()
                } else {
                    bytes.iter().map(|b| format!("{b:02x}")).collect()
                }
            };
            let _ = write!(calls, " {} {} {}", hexed(&c.record), hexed(&c.pointed), hexed(&c.record_after));
        }
        if !a.watches.is_empty() {
            // Which entry, the six argument registers, then each watched memory before and after.
            let hexed = |bytes: &[u8]| {
                if bytes.is_empty() {
                    "-".to_string()
                } else {
                    bytes.iter().map(|b| format!("{b:02x}")).collect()
                }
            };
            let registers: Vec<String> = c.registers.iter().map(|r| format!("{r:x}")).collect();
            let _ = write!(calls, " e{} {}", c.index, registers.join(","));
            for (_, before, after) in &c.watched {
                let _ = write!(calls, " {}>{}", hexed(before), hexed(after));
            }
            if a.touch > 0 {
                // What the call touched: runs of bytes it read (with what they held) and wrote
                // (with what they hold at return), `over` where it touched more than is kept.
                let runs = |bytes: &[(u64, u8)], tag: char| {
                    let mut out: Vec<String> = Vec::new();
                    let mut at = 0usize;
                    while at < bytes.len() {
                        let start = bytes[at].0;
                        let mut hex = String::new();
                        let mut next = start;
                        while at < bytes.len() && bytes[at].0 == next {
                            hex.push_str(&format!("{:02x}", bytes[at].1));
                            next = next.wrapping_add(1);
                            at += 1;
                        }
                        out.push(format!("{tag}{start:x}={hex}"));
                    }
                    out
                };
                let mut words = runs(&c.touched_read, 'r');
                words.extend(runs(&c.touched_written, 'w'));
                if c.touched_over {
                    words.push("over".to_string());
                }
                let _ = write!(calls, " t:{}", words.join(","));
            }
            // How deep: d0 for a call from outside the entries, more for one an entry made.
            let _ = write!(calls, " d{}", c.depth);
        }
        calls.push('\n');
    }
    let coverage: String = cpu
        .unit_coverage()
        .iter()
        .map(|o| format!("{o:x}\n"))
        .collect();

    let mut summary = String::new();
    let _ = writeln!(summary, "stop {stop_byte} {stop:?}");
    let _ = writeln!(
        summary,
        "console {} {}",
        name(&console).to_hex(),
        console.len()
    );
    let _ = writeln!(
        summary,
        "blocks {} {}",
        name(blocks.as_bytes()).to_hex(),
        cpu.block_trace().len()
    );
    let _ = writeln!(summary, "disk {}", blake3::Hash::from(disk).to_hex());
    let _ = writeln!(summary, "clock {}", cpu.clock());
    let _ = writeln!(summary, "instructions {}", cpu.insns());
    let _ = writeln!(summary, "unit-instructions {}", cpu.unit_steps());
    let _ = writeln!(summary, "unit-calls {}", cpu.unit_calls().len());
    let _ = writeln!(summary, "unit-call-instructions {}", cpu.unit_call_steps());
    let _ = writeln!(summary, "unit-covered {}", cpu.unit_coverage().len());
    let _ = writeln!(summary, "seconds {seconds:.1}");

    let write = |suffix: &str, bytes: &[u8]| {
        let mut path = a.out.clone().into_os_string();
        path.push(suffix);
        std::fs::write(&path, bytes)
            .unwrap_or_else(|e| panic!("cannot write {}: {e}", PathBuf::from(&path).display()));
    };
    write(".trace", summary.as_bytes());
    let record: String = record.iter().map(|b| format!("{b:02x}")).collect();
    write(".record", record.as_bytes());
    write(".console", &console);
    write(".blocks", blocks.as_bytes());
    write(".calls", calls.as_bytes());
    write(".coverage", coverage.as_bytes());
    print!("{summary}");
    // A run whose script was not followed is not a trace to compare: say so with the exit code,
    // after the console has been written for whoever reads why.
    if failed {
        std::process::exit(1);
    }
}
