#!/usr/bin/env python3
"""A Lake workspace that runs lifted definitions on recorded calls.

    workspace.py LEAN_MODULES.json LIFTED.json OUT [SYMBOL...]

LEAN_MODULES.json is what `lexlean lean-modules` prints for the project holding the lifted
module; LIFTED.json is the lifter's record of what it lifted. OUT gets the generated Lean
modules, `Table.lean` (one entry a lifted function, or only the named ones), the driver and a
lakefile. `lake build modelled` there makes `.lake/build/bin/modelled NAME NAME.calls`.
"""
import json
import os
import shutil
import sys

NL = chr(10)
HERE = os.path.dirname(os.path.abspath(__file__))
LAKEFILE = """name = "modelled"
version = "0.1.0"
defaultTargets = ["modelled"]

[[lean_lib]]
name = "LexLeanRuntime"
globs = ["LexLeanRuntime.+"]

[[lean_lib]]
name = "KernelModelled"
globs = ["KernelModelled.+"]

[[lean_lib]]
name = "Table"

[[lean_exe]]
name = "modelled"
root = "Driver"
"""
HEAD = """import KernelModelled.Lifted
open KernelModelled.Lifted

abbrev Memory := List (Prod UInt64 UInt8)
abbrev Callee := UInt64 → UInt64 → UInt64 → UInt64 → UInt64 → UInt64 → UInt64
abbrev Callbacks := List (Prod UInt64 Callee)
abbrev Import := Memory → UInt64 → UInt64 → UInt64 → UInt64 → UInt64 → UInt64 → Option Ran
abbrev Imports := List (Prod UInt64 Import)

structure Entry where
  name : String
  pointers : List Nat
  returns : Nat
  -- with call boundaries: each callee by symbol, its import id and its argument count
  imports : List (String × UInt64 × Nat)
  -- how many globals the model names (its g_ parameters, before memory, by name)
  globals : Nat
  run : Array UInt64 → Memory → Callbacks → Imports → Nat → Array UInt64 → Option Ran

"""


def main():
    modules = json.load(open(sys.argv[1], encoding="utf-8"))
    lifted = json.load(open(sys.argv[2], encoding="utf-8"))
    if isinstance(lifted, dict):
        lifted = lifted["lifted"]
    out = sys.argv[3]
    wanted = set(sys.argv[4:])
    for entry in modules["modules"]:
        name = entry["lean_module"]
        if not (name.startswith("KernelModelled") or name.startswith("LexLeanRuntime")):
            continue
        path = os.path.join(out, *name.split(".")) + ".lean"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(entry["text"])
    rows = []
    seen = set()
    for record in lifted:
        if wanted and record["symbol"] not in wanted:
            continue
        if record["arguments"] > 6 or record["symbol"] in seen:
            continue
        seen.add(record["symbol"])
        registers = "".join(f" (a[{at}]!)" for at in range(record["arguments"]))
        pointers = ", ".join(str(at) for at in record["pointers"])
        import lift
        boundaries = record.get("boundaries", [])
        listed = ", ".join(f'("{symbol}", {lift.import_id(symbol)}, {count})' for symbol, count, _ in boundaries)
        handing = "c i" if record.get("imports") else "c"
        named = record.get("globals") or []
        given = "".join(f" (g[{at}]!)" for at in range(len(named)))   # each g:ADDRESS of a calls line, in name order
        rows.append(f'  {{ name := "{record["symbol"]}", pointers := [{pointers}], returns := {record["returns"]}, '
                    f'imports := [{listed}], globals := {len(named)}, run := fun g m c i f a => {record["name"]}{given} m {handing} f{registers} }}')
    with open(os.path.join(out, "Table.lean"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(HEAD + "def entries : List Entry := [" + NL + ("," + NL).join(rows) + NL + "]" + NL)
    shutil.copyfile(os.path.join(HERE, "Driver.lean"), os.path.join(out, "Driver.lean"))
    with open(os.path.join(out, "lakefile.toml"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(LAKEFILE)
    shutil.copyfile(os.path.join(HERE, "project", "lean-toolchain"), os.path.join(out, "lean-toolchain"))
    print(f"{len(rows)} entries in the table")


if __name__ == "__main__":
    main()
