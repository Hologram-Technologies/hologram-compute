"""The translator on a machine lifter's output: its model, its records, the C it lifted.

  lifted.py EIGHT_SNAPSHOT FOLDER WORK [COUNT]

FOLDER holds snapshot.json (`lexlean snapshot` of the lifted module), records.json (one
object a function: symbol, name, widths, returns, pointers, indirect, helpers, calls) and
selftest.c. EIGHT_SNAPSHOT is a snapshot that holds the eight load and store definitions; it
is joined on when the lifted module does not carry them itself.

Every function is put to the translator and its answer printed: translated, or the named
cause. Those that translate are then run three ways on generated numbers: the C, the Rust
translated from the model, and the model by evaluate.py. Each pointer argument is given 64
bytes of its own; a call the model has nothing to say of (it reads past those bytes) is not
made. A call the model says traps is made alone, on each side, and must not come back. A
function whose record says the lifter made up an address is not run.

A test on generated inputs, not a proof; the evaluator is this track's own, not Lean.
"""
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import translate  # noqa: E402

RUSTC = ["rustc", "--edition", "2021", "-C", "opt-level=2", "-C", "panic=abort", "-A", "warnings"]
FUEL = (1 << 64) - 1


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def pick(rng, bits):
    top = (1 << bits) - 1
    kind = rng.randrange(12)
    if kind < 4:
        return rng.randrange(0, 24) & top
    if kind < 6:
        return (top - rng.randrange(0, 24)) & top
    if kind == 6:
        return 1 << (bits - 1)
    if kind == 7:
        return (1 << (bits - 1)) - 1
    return rng.getrandbits(bits)


def driver(rows):
    """A program that reads `index number...` lines and calls that function on one side."""
    lines = ["use std::io::BufRead;", "use lifted as r;", "extern \"C\" {"]
    for row in rows:
        arguments = ", ".join("a%d: u%d" % (i, w) for i, w in enumerate(row["widths"]))
        lines.append("    fn %s(%s)%s;" % (row["symbol"], arguments, " -> u%d" % row["returns"] if row["returns"] else ""))
    lines += ["}", "fn main() {", "    let c = std::env::args().nth(1).as_deref() == Some(\"c\");",
              "    for line in std::io::stdin().lock().lines() {", "        let line = line.unwrap();",
              "        let w: Vec<&str> = line.split_whitespace().collect();",
              "        let n: Vec<u64> = w.iter().map(|t| t.parse().unwrap_or(0)).collect();",
              "        // An argument written as x and bytes is a pointer to those bytes.",
              "        let mut held: Vec<Vec<u8>> = w.iter().map(|t| if t.starts_with('x') { (0..(t.len() - 1) / 2).map(|i| u8::from_str_radix(&t[1 + 2 * i..3 + 2 * i], 16).unwrap()).collect() } else { Vec::new() }).collect();",
              "        let p: Vec<u64> = held.iter_mut().zip(n.iter()).map(|(h, v)| if h.is_empty() { *v } else { h.as_mut_ptr() as u64 }).collect();",
              "        let n = p;",
              "        match n[0] {"]
    for index, row in enumerate(rows):
        passed = ", ".join("n[%d] as u%d" % (i + 1, w) for i, w in enumerate(row["widths"]))
        show = "print!(\"{}\", %s as u64)" if row["returns"] else "{ %s; print!(\"-\") }"
        lines.append("            %d => unsafe { if c { %s } else { %s } }," % (
            index, show % ("%s(%s)" % (row["symbol"], passed)), show % ("r::r_%s(%s)" % (row["symbol"], passed))))
    lines += ["            _ => unreachable!(),", "        }",
              "        for h in held.iter().filter(|h| !h.is_empty()) { print!(\" {}\", h.iter().map(|b| format!(\"{b:02x}\")).collect::<String>()); }",
              "        println!();", "    }", "}"]
    return "\n".join(lines) + "\n"


def main(argv):
    if len(argv) < 4:
        sys.exit(__doc__)
    eight, folder, work = load(argv[1]), argv[2], argv[3]
    count = int(argv[4]) if len(argv) > 4 else 500
    os.makedirs(work, exist_ok=True)
    snapshot = load(os.path.join(folder, "snapshot.json"))
    names = {d["name"] for m in snapshot["modules"] for d in m["semantic"]["declarations"]}
    if "load8" not in names:
        # Joined on for this test only; a name the lifted module has already is left out.
        for module in eight["modules"]:
            module["semantic"]["declarations"] = [d for d in module["semantic"]["declarations"] if d["name"] not in names]
        snapshot["modules"] += eight["modules"]
    records = load(os.path.join(folder, "records.json"))
    entries = [{"definition": r["name"], "symbol": "r_" + r["symbol"], "widths": r["widths"], "returns": r["returns"], "fuel": "fuel"} for r in records]
    memory_table = load(os.path.join(HERE, "memory.json"))
    text, report = translate.rust(snapshot, memory_table, entries, [])
    with open(os.path.join(work, "lifted.rs"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    model = translate.Model(snapshot)
    touches = {name for name, d in model.declarations.items() if d["kind"] == "definition" and "map_" in json.dumps(d["body"])}

    def reaches_memory(name, seen):
        if name in seen:
            return False
        seen.add(name)
        return name in touches or any(reaches_memory(c, seen) for c in model.calls(model.declarations[name]) if c in model.declarations)

    by_symbol = {r["symbol"]: r for r in records}

    def made_up(record, seen):
        """The lifter invented an address for this function or one it calls: its record says so."""
        if record["symbol"] in seen:
            return False
        seen.add(record["symbol"])
        return any("an address the lifter made up" in note for note in record["notes"]) or any(
            made_up(by_symbol[c[0]], seen) for c in record["calls"] if c[0] in by_symbol)

    runnable = []
    for record, row in zip(records, report):
        if made_up(record, set()):
            print("  %-10s not run: memory at an address the lifter made up%s" % (record["symbol"], "" if row["translated"] else " (and refused: %s)" % row["cause"]))
        elif not row["translated"]:
            print("  %-10s refused: %s" % (record["symbol"], row["cause"]))
        elif not record["pointers"] and reaches_memory(record["name"], set()):
            print("  %-10s translated; not run here: it uses memory it has no pointer to" % record["symbol"])
        else:
            runnable.append(record)
    if not runnable:
        print("FAIL: nothing to run")
        return 1
    with open(os.path.join(work, "lifted_driver.rs"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(driver(runnable))
    for step in (RUSTC + ["--crate-type", "rlib", "--crate-name", "lifted", "lifted.rs"],
                 ["gcc", "-O2", "-mpopcnt", "-c", os.path.join(os.path.abspath(folder), "selftest.c"), "-o", "lifted_c.o"],
                 RUSTC + ["lifted_driver.rs", "--extern", "lifted=liblifted.rlib", "-C", "link-arg=lifted_c.o", "-o", "lifted_driver.exe"]):
        done = subprocess.run(step, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            print("FAIL: did not compile: " + step[0] + "\n" + done.stdout.decode(errors="replace")[-1500:])
            return 1
    runner = evaluate.Evaluator(snapshot)
    rng = random.Random(20261210)
    wrong = 0
    batch, expected, trapping, tally = [], [], [], {}
    for index, record in enumerate(runnable):
        row = tally[record["symbol"]] = dict(calls=0, returned=0, trapped=0, none=0, long=0, c_rust=0, model_rust=0, model_c=0, trap_stops=0)
        declaration = runner.declarations[record["name"]]
        for _ in range(count):
            numbers = [pick(rng, w) for w in record["widths"]]
            # Each pointer argument has 64 bytes of its own; the model sees them at a made
            # address, the C and the Rust wherever the driver holds them.
            memory, arenas = {}, {}
            for position in record["pointers"]:
                style = rng.randrange(3)
                arenas[position] = bytes(rng.choice(b"0123456789abcdefABCDEF") if style == 0 else rng.randrange(256) if style == 1 else rng.randrange(4) for _ in range(64))
                numbers[position] = (position + 1) << 32
                memory.update({numbers[position] + i: b for i, b in enumerate(arenas[position])})
            given, at = [], 0
            for parameter in declaration["parameters"]:
                if parameter["type"] == translate.MEMORY:
                    given.append(memory)
                elif translate.dead(parameter["type"]):
                    given.append({})
                elif parameter["type"]["kind"] == "nat":
                    given.append(FUEL)
                else:
                    given.append(numbers[at])
                    at += 1
            row["calls"] += 1
            runner.steps, runner.limit = 0, 200000
            try:
                answer = runner.call(record["name"], given)
            except evaluate.TooLong:
                # A loop of more turns than this test follows: the call is not made.
                row["long"] += 1
                continue
            line = " ".join([str(index)] + ["x" + arenas[i].hex() if i in arenas else str(n) for i, n in enumerate(numbers)])
            if answer == evaluate.NONE:
                row["none"] += 1
            elif answer[1][1].endswith(".trapped"):
                row["trapped"] += 1
                if sum(1 for s, _ in trapping if s == record["symbol"]) < 3:
                    trapping.append((record["symbol"], line))
            else:
                row["returned"] += 1
                batch.append(line)
                after = answer[1][2][0]
                images = [bytes(after.get(((i + 1) << 32) + k, 0) for k in range(64)).hex() for i in sorted(arenas)]
                if set(after) != set(memory):
                    images = ["the model wrote outside what it was given"]
                expected.append((record["symbol"], " ".join(["-" if not record["returns"] else str(answer[1][2][1] & ((1 << record["returns"]) - 1))] + images)))
    exe = os.path.join(work, "lifted_driver.exe")
    said = {}
    for side in ("c", "rust"):
        done = subprocess.run([exe, side], input="\n".join(batch).encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        said[side] = [line.strip() for line in done.stdout.decode().splitlines()]
        if done.returncode != 0 or len(said[side]) != len(batch):
            print("FAIL: the %s side stopped with %d after %d of %d calls" % (side, done.returncode, len(said[side]), len(batch)))
            return 1
    for (symbol, model_says), c_says, rust_says in zip(expected, said["c"], said["rust"]):
        row = tally[symbol]
        row["c_rust"] += c_says != rust_says
        row["model_rust"] += model_says != rust_says
        row["model_c"] += model_says != c_says
    for symbol, line in trapping:
        stops = 0
        for side in ("c", "rust"):
            done = subprocess.run([exe, side], input=line.encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            stops += done.returncode != 0 and not done.stdout.strip()
        tally[symbol]["trap_stops"] += stops == 2
        wrong += stops != 2
    for symbol, row in tally.items():
        print("  %-10s %s" % (symbol, json.dumps(row)))
        wrong += row["c_rust"] + row["model_rust"] + row["model_c"] + (1 if row["returned"] == 0 else 0)
    print("PASS" if wrong == 0 else "FAIL: %d" % wrong)
    return 0 if wrong == 0 else 1


if __name__ == "__main__":
    import threading
    for megabytes in (512, 256, 128, 64, 32):
        try:
            threading.stack_size(megabytes * 1024 * 1024)
            break
        except ValueError:
            continue
    result = []
    worker = threading.Thread(target=lambda: result.append(main(sys.argv)))
    worker.start()
    worker.join()
    sys.exit(result[0] if result else 1)
