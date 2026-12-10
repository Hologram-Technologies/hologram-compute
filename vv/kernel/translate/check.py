"""The translator's own test, on stand-in models (no kernel source anywhere in it).

  check.py run SNAPSHOT WORK [COUNT]     translate, compile, run, compare three ways
  check.py defects SNAPSHOT WORK         every planted defect in the translator must be caught
  check.py refusals SNAPSHOT WORK        what must be refused is refused, each with its cause

Three things are laid side by side for every call of a stand-in: the C it was written from,
the Rust translated from its model, and the model itself run by evaluate.py. For the
per-construct definitions there is no C: the translated Rust is compared with the model.

A pass here is a test on generated inputs. It is not a proof, and the evaluator is this
track's own reading of the specification, not Lean.
"""
import copy
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import translate  # noqa: E402

STANDIN = os.path.join(HERE, "standin")
RUSTC = ["rustc", "--edition", "2021", "-C", "opt-level=2", "-C", "panic=abort", "-A", "warnings"]
MEMORY = translate.MEMORY
STANDINS = {"digit": "digitValue", "fold": "fold", "bump": "bump", "swap": "swap", "mix16": "mix16", "guarded_add": "guardedAdd",
            "scan": "scanRan", "spread": "spreadRan", "both": "bothRan"}
# Cut to this many bits at the entry: the three written in the shape a machine lifter writes.
RETURNS = {"scan": 32, "spread": 16, "both": 32}
FUEL = (1 << 64) - 1


def given_to(declaration, memory, numbers):
    """A model's arguments: the memory, an empty table of functions, the largest count, and
    the numbers in order."""
    given, at = [], 0
    for parameter in declaration["parameters"]:
        if parameter["type"] == MEMORY:
            given.append(memory)
        elif translate.dead(parameter["type"]):
            given.append({})
        elif parameter["type"]["kind"] == "nat" and parameter["name"] == "fuel":
            given.append(FUEL)
        else:
            given.append(numbers[at])
            at += 1
    return given


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def run(command, **kw):
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    return done.returncode, done.stdout.decode(errors="replace")


def rust_name(t):
    return ("i" if t.startswith("Int") else "u") + t.lstrip("UInt")


def constructs_driver(entries, count):
    """A program that calls every per-construct entry on generated numbers, edges first."""
    lines = ["use standin_translated as t;",
             "struct Random(u64);",
             "impl Random { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } }",
             "fn pick(r: &mut Random, bits: u32, signed: bool) -> i128 {",
             "    let (low, high): (i128, i128) = if signed { (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) } else { (0, (1i128 << bits) - 1) };",
             "    let span = (high - low + 1) as u128;",
             "    match r.next() % 12 { 0 => low, 1 => high, 2 => low + 1, 3 => high - 1, 4 => 0, 5 => 1.min(high), 6 => if signed { -1 } else { high / 2 + 1 },",
             "        7 | 8 => low.max(0) + (r.next() % 70) as i128 % (high + 1), 9 => high / 2, _ => low + (((r.next() as u128) << 64 | r.next() as u128) % span) as i128 }",
             "}",
             "fn main() {",
             "    let mut r = Random(0x243f6a8885a308d3);",
             "    let mut out = String::new();",
             "    use std::fmt::Write as _;"]
    for entry in entries:
        types = entry["arguments"]
        lines.append("    for _ in 0..%d {" % count)
        names = []
        for i, t in enumerate(types):
            bits, signed = int(t.lstrip("UInt")), t.startswith("Int")
            lines.append("        let a%d = pick(&mut r, %d, %s);" % (i, bits, "true" if signed else "false"))
            names.append("a%d as %s" % (i, rust_name(t)))
        shown = " ".join("{}" for _ in types)
        lines.append("        let result = unsafe { t::%s(%s) };" % (entry["symbol"], ", ".join(names)))
        lines.append("        let _ = writeln!(out, \"%s | %s | {}\", %s, result);" % (entry["definition"], shown, ", ".join("a%d" % i for i in range(len(types)))))
        lines.append("    }")
    lines += ["    print!(\"{out}\");", "}"]
    return "\n".join(lines) + "\n"


def build(snapshot, work, defect=None, count=300, skip_linear=False):
    """Translate and compile. Returns (ok, text of what went wrong)."""
    os.makedirs(work, exist_ok=True)
    memory = load(os.path.join(HERE, "memory.json"))
    trusted = load(os.path.join(STANDIN, "trusted.json"))["primitives"]
    entries = load(os.path.join(STANDIN, "entries.json"))["entries"]
    constructs = load(os.path.join(STANDIN, "constructs.json"))["entries"]
    text, report = translate.rust(snapshot, memory, entries + constructs, copy.deepcopy(trusted), defect)
    refused = [row for row in report if not row["translated"]]
    if refused:
        return False, "refused: " + json.dumps(refused[:3])
    with open(os.path.join(work, "translated.rs"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    with open(os.path.join(work, "constructs_driver.rs"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(constructs_driver(constructs, count))
    steps = [
        RUSTC + ["--crate-type", "rlib", "--crate-name", "standin_translated", "translated.rs"],
        ["gcc", "-O2", "-c", "-DNAME(x)=c_##x", "-DTRUSTED_BASE", os.path.join(STANDIN, "standin.c"), "-o", "standin_c.o"],
        RUSTC + [os.path.join(STANDIN, "driver.rs"), "--extern", "standin_translated=libstandin_translated.rlib", "-C", "link-arg=standin_c.o", "-o", "driver.exe"],
        RUSTC + ["constructs_driver.rs", "--extern", "standin_translated=libstandin_translated.rlib", "-C", "link-arg=standin_c.o", "-o", "constructs.exe"],
    ]
    for step in steps:
        code, said = run(step, cwd=work)
        if code != 0:
            return False, "did not compile: " + " ".join(step[:1] + step[-1:]) + "\n" + said[-1500:]
    return True, text


def as_bytes(text):
    return bytes.fromhex(text)


def compare(snapshot, work, count, timeout=600):
    """Run both programs and lay the three side by side. Returns the table and the count of
    differences of every kind."""
    model = evaluate.Evaluator(snapshot)
    table, wrong = [], 0
    try:
        done = subprocess.run([os.path.join(work, "driver.exe"), str(count)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired:
        return [("stand-ins", "did not finish")], 1
    if done.returncode != 0:
        return [("stand-ins", "stopped with %d" % done.returncode)], 1
    tally = {name: dict(calls=0, c_rust=0, model_rust=0, model_c=0, none=0) for name in STANDINS}
    for line in done.stdout.decode().splitlines():
        name, arguments, base, before, after_c, result_c, after_rust, result_rust = [part.strip() for part in line.split("|")]
        row = tally[name]
        row["calls"] += 1
        if (after_c, result_c) != (after_rust, result_rust):
            row["c_rust"] += 1
        base = int(base, 16)
        numbers = [int(a, 16) for a in arguments.split()]
        declaration = model.declarations[STANDINS[name]]
        memory = {base + i: b for i, b in enumerate(as_bytes(before))}
        answer = model.call(STANDINS[name], given_to(declaration, memory, numbers))
        if isinstance(answer, tuple) and answer[0] == "none":
            row["none"] += 1
            continue
        if isinstance(answer, tuple) and answer[0] == "some":
            answer = answer[1]
        after, result = memory, "-"
        if isinstance(answer, dict):
            after = answer
        elif isinstance(answer, tuple) and answer[0] == "ctor" and answer[1] == "Ran.returned":
            after, result = answer[2][0], "%x" % (answer[2][1] & ((1 << RETURNS[name]) - 1))
        elif isinstance(answer, tuple) and answer[0] == "ctor":
            # A trap: the driver is not to make such a call here; the trap has its own test.
            row["none"] += 1
            continue
        elif isinstance(answer, tuple) and answer[0] == "pair":
            after, result = answer[1], "%x" % answer[2]
        else:
            result = "%x" % answer
        image = bytes(after.get(base + i, 0) for i in range(len(memory))).hex() if set(after) == set(memory) else "outside"
        if (image, result) != (after_rust, result_rust):
            row["model_rust"] += 1
        if (image, result) != (after_c, result_c):
            row["model_c"] += 1
    for name, row in tally.items():
        table.append((name, row))
        wrong += row["c_rust"] + row["model_rust"] + row["model_c"] + row["none"] + (1 if row["calls"] == 0 else 0)
    # The trap: the model says the call traps; the C and the translated Rust must each stop.
    base = 1 << 20
    answer = model.call("spreadRan", given_to(model.declarations["spreadRan"], {base + i: 0 for i in range(64)}, [base, 49, 3]))
    traps = {"model": answer == ("some", ("ctor", "Ran.trapped", []))}
    for side in ("c", "rust"):
        try:
            done = subprocess.run([os.path.join(work, "driver.exe"), "trap", side], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            traps[side] = done.returncode != 0 and b"came back" not in done.stdout
        except subprocess.TimeoutExpired:
            traps[side] = False
    table.append(("trap", {k: ("stops" if v else "DOES NOT STOP") if k != "model" else ("trapped" if v else "NOT TRAPPED") for k, v in traps.items()}))
    wrong += sum(0 if v else 1 for v in traps.values())
    try:
        done = subprocess.run([os.path.join(work, "constructs.exe")], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired:
        return table + [("constructs", "did not finish")], wrong + 1
    if done.returncode != 0:
        return table + [("constructs", "stopped with %d" % done.returncode)], wrong + 1
    per = {}
    for line in done.stdout.decode().splitlines():
        name, arguments, result = [part.strip() for part in line.split("|")]
        row = per.setdefault(name, dict(calls=0, model_rust=0))
        row["calls"] += 1
        if model.call(name, [int(a) for a in arguments.split()]) != int(result):
            row["model_rust"] += 1
    differing = {name: row for name, row in per.items() if row["model_rust"]}
    table.append(("constructs", dict(definitions=len(per), calls=sum(r["calls"] for r in per.values()),
                                     model_rust=sum(r["model_rust"] for r in per.values()), differing=sorted(differing)[:8])))
    wrong += sum(r["model_rust"] for r in per.values()) + (1 if not per else 0)
    return table, wrong


def show(table):
    for name, row in table:
        print("  %-12s %s" % (name, row if isinstance(row, str) else json.dumps(row)))


def refusals(snapshot, work):
    """Each change to the model must be refused, with this cause. The last is the second net:
    with the translator's own check of memory order switched off, rustc must refuse."""
    memory = load(os.path.join(HERE, "memory.json"))
    trusted = load(os.path.join(STANDIN, "trusted.json"))["primitives"]

    def declaration_of(changed, name):
        for module in changed["modules"]:
            for declaration in module["semantic"]["declarations"]:
                if declaration["name"] == name:
                    return declaration, module["semantic"]["declarations"]
        raise KeyError(name)

    def walk(node, visit):
        if isinstance(node, dict):
            visit(node)
            for value in node.values():
                walk(value, visit)
        elif isinstance(node, list):
            for item in node:
                walk(item, visit)

    def swap_reuses_memory(changed):
        # The second store is given the memory from before the first store.
        body, _ = declaration_of(changed, "swap")

        def visit(node):
            if node.get("kind") == "call" and node["function"]["name"] == "store64" and node["arguments"][0] == {"kind": "var", "name": "once"}:
                node["arguments"][0] = {"kind": "var", "name": "memory"}
        walk(body, visit)

    def memory_edited(changed):
        body, _ = declaration_of(changed, "placed")

        def visit(node):
            if node.get("kind") == "integer" and node.get("value") == "8":
                node["value"] = "9"
        walk(body, visit)

    def add(changed, declaration):
        _, declarations = declaration_of(changed, "swap")
        declarations.append(declaration)

    u64, u32, i32 = {"kind": "uint64"}, {"kind": "uint32"}, {"kind": "int32"}
    var = lambda name: {"kind": "var", "name": name}  # noqa: E731
    call = lambda name, *arguments: {"kind": "call", "function": {"name": name}, "arguments": list(arguments)}  # noqa: E731
    prim = lambda operation, result, *arguments: {"kind": "primitive", "operation": operation, "result": result, "arguments": list(arguments)}  # noqa: E731
    option = lambda t: {"kind": "option", "value": t}  # noqa: E731

    def define(name, parameters, result, body, **more):
        return dict({"kind": "definition", "name": name, "axioms": [], "parameters": [{"name": n, "type": t} for n, t in parameters], "result": result, "body": body}, **more)

    RAN = {"kind": "named", "arguments": [], "member": {"name": "Ran"}}
    CALLBACKS = [p["type"] for p in declaration_of(snapshot, "scanRan")[0]["parameters"] if translate.dead(p["type"])][0]
    HEAD = [("memory", MEMORY), ("callbacks", CALLBACKS), ("fuel", {"kind": "nat"})]

    def circle(changed, counted, wrapped):
        # Two definitions that call each other; in the first the call is inside another.
        def body(other, inside):
            again = call(other, var("rest"), var("value"))
            return {"kind": "match", "scrutinee": var("fuel"),
                    "branches": [{"constructor": {"name": "Nat.zero"}, "binders": [], "body": var("value")},
                                 {"constructor": {"name": "Nat.succ"}, "binders": ["rest"], "body": call("wrapAdd32", again, var("value")) if inside else again}]}
        more = {"recursive_argument": "fuel"} if counted else {}
        add(changed, define("probe", [("fuel", {"kind": "nat"}), ("value", u32)], u32, body("probeOther", wrapped), **more))
        add(changed, define("probeOther", [("fuel", {"kind": "nat"}), ("value", u32)], u32, body("probe", False), **more))

    cases = [
        ("the memory definitions were edited", memory_edited, "swap", "memory-operation-not-in-the-model"),
        ("memory used after it was written", swap_reuses_memory, "swap", "memory-used-after-it-was-written"),
        ("a write whose memory is dropped", lambda c: add(c, define("probe", [("memory", MEMORY), ("place", u64)], option(u32),
            {"kind": "match", "scrutinee": call("store32", var("memory"), var("place"), {"kind": "integer", "representation": "uint32", "value": "1"}),
             "branches": [{"constructor": {"name": "Option.none"}, "binders": [], "body": {"kind": "constructor", "constructor": {"name": "Option.none"}, "arguments": [], "type_arguments": [u32]}},
                          {"constructor": {"name": "Option.some"}, "binders": ["written"], "body": call("load32", var("written"), var("place"))}]})),
         "probe", "write-in-a-function-that-returns-no-memory"),
        ("a read of a memory that has no name", lambda c: add(c, define("probe", [("memory", MEMORY), ("place", u64)], option(MEMORY),
            {"kind": "match", "scrutinee": call("load32", call("lockSpec", var("memory"), var("place")), var("place")),
             "branches": [{"constructor": {"name": "Option.none"}, "binders": [], "body": {"kind": "constructor", "constructor": {"name": "Option.none"}, "arguments": [], "type_arguments": [MEMORY]}},
                          {"constructor": {"name": "Option.some"}, "binders": ["value"], "body": {"kind": "constructor", "constructor": {"name": "Option.none"}, "arguments": [], "type_arguments": [MEMORY]}}]})),
         "probe", "memory-read-of-an-unnamed-value"),
        ("a map operation outside the eight", lambda c: add(c, define("probe", [("memory", MEMORY), ("place", u64)], option({"kind": "uint8"}),
            prim("map_lookup", option({"kind": "uint8"}), var("memory"), var("place")))), "probe", "map-operation-outside-the-memory-definitions"),
        ("two memories", lambda c: add(c, define("probe", [("memory", MEMORY), ("other", MEMORY), ("place", u64)], option(u32),
            call("load32", var("memory"), var("place")))), "probe", "more-than-one-memory"),
        ("a signed shift", lambda c: add(c, define("probe", [("value", i32), ("amount", u32)], option(i32),
            prim("shift_right", option(i32), var("value"), var("amount")))), "probe", "primitive-shift_right-on-int32"),
        ("a signed quotient", lambda c: add(c, define("probe", [("value", i32), ("by", i32)], option(i32),
            prim("checked_quotient", option(i32), var("value"), var("by")))), "probe", "primitive-checked_quotient-on-int32"),
        ("a signed bitwise operation", lambda c: add(c, define("probe", [("value", i32), ("by", i32)], i32,
            prim("bit_and", i32, var("value"), var("by")))), "probe", "primitive-bit_and-on-int32"),
        ("a primitive not in the list", lambda c: add(c, define("probe", [("value", u32)], u32,
            prim("parse_decimal", u32, var("value")))), "probe", "primitive-parse_decimal-on-uint32"),
        ("a function value", lambda c: add(c, define("probe", [("value", u32), ("show", {"kind": "function", "parameters": [u32], "result": u32})], u32,
            {"kind": "apply", "function": var("show"), "arguments": [var("value")]})), "probe", "function-value"),
        ("a list", lambda c: add(c, define("probe", [("value", u32)], u32,
            {"kind": "let", "binder": {"name": "table", "type": {"kind": "array", "element": u32}}, "value": {"kind": "nil", "element": u32}, "body": var("value")})), "probe", "type-array"),
        ("a term of an unknown kind", lambda c: add(c, define("probe", [("value", u32)], u32, {"kind": "field", "of": var("value")})), "probe", "term-field"),
        ("recursion with no count", lambda c: add(c, define("probe", [("value", u32)], u32, call("probe", var("value")))), "probe", "recursion-without-fuel"),
        ("recursion that is not the last thing done", lambda c: add(c, define("probe", [("fuel", {"kind": "nat"}), ("value", u32)], u32,
            {"kind": "match", "scrutinee": var("fuel"),
             "branches": [{"constructor": {"name": "Nat.zero"}, "binders": [], "body": var("value")},
                          {"constructor": {"name": "Nat.succ"}, "binders": ["rest"], "body": call("wrapAdd32", call("probe", var("rest"), var("value")), var("value"))}]},
            recursive_argument="fuel")), "probe", "recursion-not-in-tail-position"),
        ("a call of something not declared", lambda c: add(c, define("probe", [("value", u32)], u32, call("nowhere", var("value")))), "probe", "call-to-undeclared"),
        ("a table of functions that is looked at", lambda c: add(c, define("probe", HEAD, option(RAN),
            {"kind": "let", "binder": {"name": "kept", "type": CALLBACKS}, "value": var("callbacks"), "body": call("scanDone", var("memory"), var("kept"), var("fuel"), {"kind": "integer", "representation": "uint64", "value": "1"})})),
         "probe", "call-through-a-pointer"),
        ("a circle whose call is not the last thing done", lambda c: circle(c, True, True), "probe", "recursion-not-in-tail-position"),
        ("a circle with no count", lambda c: circle(c, False, False), "probe", "recursion-without-fuel"),
        ("a declared type with memory in another shape", lambda c: (add(c, {"kind": "inductive", "name": "Held", "parameters": [], "type_parameters": [],
                                                                              "constructors": [{"name": "only", "fields": [MEMORY]}]}),
                                                                     add(c, define("probe", [("memory", MEMORY)], {"kind": "named", "arguments": [], "member": {"name": "Held"}},
                                                                                   {"kind": "constructor", "constructor": {"name": "Held.only"}, "arguments": [var("memory")], "type_arguments": []}))),
         "probe", "memory-inside-a-declared-type"),
        ("entry widths that do not fit the model", lambda c: None, ("scanRan", {"widths": [64], "returns": 32, "fuel": "fuel"}), "entry-widths-do-not-fit-the-model"),
        ("a count at the entry that is not named", lambda c: None, ("scanRan", {"widths": [64, 32], "returns": 32}), "entry-argument-that-is-not-a-number"),
        ("an entry that is not declared", lambda c: None, "nowhere", "entry-not-declared"),
        ("an entry whose argument is not a number", lambda c: None, "encU8", "entry-argument-that-is-not-a-number"),
    ]
    failed = 0
    for said, change, entry, cause in cases:
        changed = copy.deepcopy(snapshot)
        change(changed)
        try:
            row = dict(entry[1], definition=entry[0], symbol="probe") if isinstance(entry, tuple) else {"definition": entry, "symbol": "probe"}
            _, report = translate.rust(changed, memory, [row], copy.deepcopy(trusted))
            got = report[0].get("cause", "TRANSLATED")
        except translate.Refused as refused:
            got = str(refused).split(":")[0]
        ok = got == cause
        failed += 0 if ok else 1
        print("  %-44s %s%s" % (said, got, "" if ok else "   WANTED " + cause))
    # Whole-file refusals.
    for said, change, cause in [
        ("another snapshot format", lambda c: c.update(spec="lexlean/semantic-snapshot/5"), "unknown-snapshot-spec"),
        ("another compiler than the eight were pinned under", lambda c: c.update(compiler_semantics_id="blake3:0"), "memory-table-pinned-under-another-compiler"),
    ]:
        changed = copy.deepcopy(snapshot)
        change(changed)
        try:
            translate.rust(changed, memory, [{"definition": "swap", "symbol": "probe"}], copy.deepcopy(trusted))
            got = "TRANSLATED"
        except translate.Refused as refused:
            got = str(refused).split(":")[0]
        failed += 0 if got == cause else 1
        print("  %-44s %s%s" % (said, got, "" if got == cause else "   WANTED " + cause))
    # The second net: the same out-of-order memory, with the translator's own check off.
    changed = copy.deepcopy(snapshot)
    swap_reuses_memory(changed)
    kept = translate.Translator.linear
    translate.Translator.linear = lambda *a, **k: None
    try:
        text, _ = translate.rust(changed, memory, [{"definition": "swap", "symbol": "probe"}], copy.deepcopy(trusted))
    finally:
        translate.Translator.linear = kept
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "out_of_order.rs"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    code, said = run(RUSTC + ["--crate-type", "rlib", "--crate-name", "out_of_order", "out_of_order.rs"], cwd=work)
    net = code != 0 and "E0382" in said
    failed += 0 if net else 1
    print("  %-44s %s" % ("out-of-order memory, own check off: rustc", "refuses (E0382, use of moved value)" if net else "ACCEPTS"))
    return failed


def main(argv):
    if len(argv) < 4:
        sys.exit(__doc__)
    snapshot, work = load(argv[2]), argv[3]
    if argv[1] == "run":
        count = int(argv[4]) if len(argv) > 4 else 2000
        ok, said = build(snapshot, work)
        if not ok:
            print(said)
            return 1
        table, wrong = compare(snapshot, work, count)
        show(table)
        # Every one of the eight must have been used by what was run.
        used = [op for op in ("load8", "load16", "load32", "load64", "store8", "store16", "store32", "store64") if said.count(op + "(") > 1]
        print("  memory operations used by the stand-ins: %d of 8" % len(used))
        wrong += 0 if len(used) == 8 else 1
        print("PASS" if wrong == 0 else "FAIL: %d" % wrong)
        return 0 if wrong == 0 else 1
    if argv[1] == "defects":
        missed = 0
        for defect in translate.DEFECTS:
            ok, said = build(snapshot, os.path.join(work, "defect"), defect=defect, count=120)
            if not ok:
                print("  %-28s caught: %s" % (defect, said.splitlines()[0][:90]))
                continue
            table, wrong = compare(snapshot, os.path.join(work, "defect"), 400, timeout=60)
            where = [name for name, row in table if isinstance(row, str) or row.get("model_rust") or row.get("c_rust") or "DOES NOT STOP" in row.values()]
            print("  %-28s %s" % (defect, ("caught by " + ", ".join(where)) if wrong else "NOT CAUGHT"))
            missed += 0 if wrong else 1
        print("PASS" if missed == 0 else "FAIL: %d planted defects not caught" % missed)
        return 0 if missed == 0 else 1
    if argv[1] == "refusals":
        failed = refusals(snapshot, work)
        print("PASS" if failed == 0 else "FAIL: %d" % failed)
        return 0 if failed == 0 else 1
    sys.exit(__doc__)


if __name__ == "__main__":
    import threading
    for megabytes in (512, 256, 128, 64, 32):
        try:
            threading.stack_size(megabytes * 1024 * 1024)
            break
        except ValueError:
            continue
    answer = []
    worker = threading.Thread(target=lambda: answer.append(main(sys.argv)))
    worker.start()
    worker.join()
    sys.exit(answer[0] if answer else 1)
