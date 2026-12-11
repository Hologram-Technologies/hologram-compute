#!/usr/bin/env python3
"""The prelude in compiled Lean beside the same prelude in the evaluator.

    prelude_check.py WORK

Every prelude definition whose parameters and result are fixed-width words is called on the same
edge-case inputs (0, 1, the widths' tops and sign bits, shifts at and past the width, a spread of
others) by compiled Lean and by evaluate.py. They must agree on every call. The comparison judge
runs the compiled Lean and the diagnosis runs the evaluator, so a function the diagnosis finds
agreeing with the kernel while the judge finds it differing points here first.

Planted defect: one of Lean's answers, changed, must be named.

Hand-written test code: nothing here is proved.
"""
import itertools
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import module  # noqa: E402
import run as runner  # noqa: E402

NL = chr(10)
WIDTHS = {"UInt8": 8, "UInt16": 16, "UInt32": 32, "UInt64": 64}
EDGES = sorted({0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256,
                0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x100000000,
                0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0x123456789ABCDEF0})
COUNTS = [0, 1, 2, 3, 7, 8, 9, 16, 31, 32, 33, 63, 64, 65]  # a Nat parameter: a count or fuel
PER_DEFINITION = 600
NO = 1 << 70  # how both sides write Option.none
RESULTS = {"Bool": "bool", "(Option UInt64)": "option"}


def words_only(prelude):
    """name -> ([parameter widths, 0 for a count], result, parameter kinds, result kind) for the
    definitions over words, counts and booleans (not memory, not callbacks)."""
    found = {}
    for block in re.finditer(r"definition\{(.*?)\n\}", prelude, re.S):
        body = block.group(1)
        name = re.search(r"name: (\w+),", body).group(1)
        parameters = re.search(r"parameters: \[(.*?)\],\n  result:", body, re.S).group(1)
        result = re.search(r"\n  result: (.*?),\n  body:", body, re.S).group(1).strip()
        kinds = re.findall(r"\w+ : (\w+)", parameters)
        if not kinds or (result not in WIDTHS and result not in RESULTS):
            continue
        if any(kind not in WIDTHS and kind not in ("Nat", "Bool") for kind in kinds):
            continue
        if len(kinds) != parameters.count(":"):
            continue
        widths = [WIDTHS.get(kind, 0 if kind == "Nat" else 1) for kind in kinds]
        found[name] = (widths, result, kinds, result)
    return found


def inputs(widths):
    grids = [COUNTS if width == 0 else [0, 1] if width == 1 else sorted({value % (1 << width) for value in EDGES}) for width in widths]
    every = list(itertools.product(*grids))
    if len(every) <= PER_DEFINITION:
        return every
    step = len(every) / PER_DEFINITION
    return [every[int(at * step)] for at in range(PER_DEFINITION)]


def number(term):
    """The evaluator's answer as a number (a boolean 0 or 1, none as NO), None when not."""
    if isinstance(term, bool):
        return int(term)
    if isinstance(term, int):
        return term
    if term == evaluate.NONE:
        return NO
    if isinstance(term, tuple) and len(term) == 2 and term[0] == "Option.some" and isinstance(term[1], int):
        return term[1]
    return None


def main():
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    prelude = module.prelude()
    chosen = words_only(prelude)
    machine = evaluate.Machine(evaluate.read_definitions(prelude))
    calls = []  # (name, args, evaluator's answer)
    for name, (widths, _, _, _) in sorted(chosen.items()):
        for args in inputs(widths):
            kinds = chosen[name][2]
            given = [bool(a) if kind == "Bool" else a for a, kind in zip(args, kinds)]
            calls.append((name, args, number(machine.call(name, given))))
    folder, passed, said = runner.project(work, "prelude", module.module([]))
    if not passed:
        raise SystemExit("the prelude alone did not pass lexlean check: " + runner.plain(said))
    _, modules = runner.run(["lexlean", "lean-modules"], cwd=folder)
    with open(os.path.join(folder, "lean-modules.json"), "w", encoding="utf-8") as out:
        out.write(modules[modules.index("{"):])
    with open(os.path.join(folder, "lifted.json"), "w", encoding="utf-8") as out:
        json.dump([], out)
    space = os.path.join(folder, "lean")
    os.makedirs(space, exist_ok=True)
    runner.run([sys.executable, os.path.join(HERE, "workspace.py"), os.path.join(folder, "lean-modules.json"), os.path.join(folder, "lifted.json"), space])
    # the inputs are read at run time, so the program stays small: one line per call
    lines = ["import KernelModelled.Lifted", "open KernelModelled.Lifted", "",
             "def callOne (name : String) (a : Array Nat) : Nat :=", "  match name with"]
    for name, (_, result, kinds, _) in sorted(chosen.items()):
        typed = " ".join(f"(a[{at}]!)" if kind == "Nat" else f"(a[{at}]! == 1)" if kind == "Bool" else f"(a[{at}]!.to{kind})" for at, kind in enumerate(kinds))
        if result == "Bool":
            lines.append(f'  | "{name}" => if {name} {typed} then 1 else 0')
        elif result in RESULTS:
            lines.append(f'  | "{name}" => match {name} {typed} with | some v => v.toNat | none => {NO}')
        else:
            lines.append(f'  | "{name}" => ({name} {typed}).toNat')
    lines += ["  | _ => 0", "",
              "def main (args : List String) : IO Unit := do",
              "  for line in (← IO.FS.lines (args.headD \"\")) do",
              "    match line.splitOn \" \" with",
              "    | name :: rest => IO.println s!\"{callOne name (rest.map String.toNat!).toArray}\"",
              "    | [] => pure ()"]
    with open(os.path.join(space, "Check.lean"), "w", encoding="utf-8", newline=NL) as out:
        out.write(NL.join(lines) + NL)
    with open(os.path.join(space, "calls.txt"), "w", encoding="utf-8", newline=NL) as out:
        out.write(NL.join(name + " " + " ".join(str(a) for a in args) for name, args, _ in calls) + NL)
    with open(os.path.join(space, "lakefile.toml"), "a", encoding="utf-8", newline=NL) as out:
        out.write(NL + '[[lean_exe]]' + NL + 'name = "check"' + NL + 'root = "Check"' + NL)
    code, built = runner.run(["lake", "build", "check"], cwd=space, check=False)
    if code != 0:
        raise SystemExit("the prelude check did not build: " + built[-600:])
    done = subprocess.run([os.path.join(space, ".lake", "build", "bin", "check"), os.path.join(space, "calls.txt")], stdout=subprocess.PIPE, text=True, check=True)
    lean = [int(line) for line in done.stdout.split()]
    assert len(lean) == len(calls), (len(lean), len(calls))

    def differing(answers):
        named = {}
        for (name, args, mine), theirs in zip(calls, answers):
            if mine is not None and mine != theirs:
                named.setdefault(name, []).append((args, mine, theirs))
        return named

    found = differing(lean)
    print(f"{len(chosen)} prelude definitions over words, {len(calls)} calls, each run by compiled Lean and by the evaluator.")
    if found:
        print("They differ on:")
        for name, cases in sorted(found.items()):
            args, mine, theirs = cases[0]
            print(f"  {name}: {len(cases)} calls; first {', '.join(hex(a) for a in args)}: evaluator {hex(mine)}, Lean {hex(theirs)}")
    else:
        print("They agree on every call.")
    # planted defect: one of the evaluator's answers changed must be named
    planted = list(lean)
    planted[len(planted) // 2] ^= 1
    caught = calls[len(calls) // 2][0] in differing(planted)
    print("Planted defect (one Lean answer changed): " + ("named." if caught else "NOT NAMED"))
    if found or not caught:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
