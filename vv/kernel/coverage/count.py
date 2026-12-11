#!/usr/bin/env python3
"""How much of the kernel this track builds comes from a model: a count, by lines of source.

Run inside the kept build tree (the kernel's sources and the command file the build left beside
every object). It reads nothing but that tree, the list of the machine's modules, and the ledger
of units; it writes a table. No kernel source leaves the tree: the output is counts.

Method, so that any run gives the same number:
  1. A compiled source is the file named on the `source_<object> := <file>` line of an object's
     command file (`.<object>.cmd`), where the command defines __KERNEL__ (so programs built for
     the build's own computer are left out). C and assembly sources count; headers do not.
  2. An object belongs to a module if a module's `.mod` file lists it; the modules are those with
     a `.mod` file in the tree. It belongs to vmlinux if `vmlinux.a` lists it. Anything else compiled for
     the kernel (the two `lib.a` archives the link takes from as needed, the boot wrapper, the
     vDSO, the real-mode blob) is counted apart and is not in the total.
  3. A source's size is its count of newline bytes.
  4. The total is vmlinux plus the machine's modules. A ledger row gives a unit's lines: every
     source of a named module, a whole named file, a stated number of lines of a file, or the
     definitions of named functions of a file (counted from the file, opening line to closing brace).
  5. The percentage is the lines of the rows whose state is `tested`, over the total.
"""
import os
import re
import subprocess
import sys

order_path, ledger_path, out_path = sys.argv[1:4]
machine = [line.strip() for line in open(order_path) if line.strip()]
assert len(machine) == 17, machine


def lines_of(path):
    return open(path, "rb").read().count(b"\n")


def norm(path):
    return os.path.normpath(path)


# 1. every object's source
source_of = {}
for folder, names, files in os.walk("."):
    names[:] = [n for n in names if not (folder == "." and n in ("scripts", "tools", ".git"))]
    for name in files:
        if not (name.startswith(".") and name.endswith(".o.cmd")):
            continue
        text = open(os.path.join(folder, name), encoding="utf-8", errors="replace").read()
        found = re.search(r"^source_(\S+) := (\S+)$", text, re.M)
        if not found or "__KERNEL__" not in text:
            continue
        source = found.group(2)
        if os.path.isabs(source):
            source = os.path.relpath(source, os.getcwd())
        if not source.endswith((".c", ".S")):
            continue
        source_of[norm(found.group(1))] = norm(source)

# 2. where each object goes
module_of = {}
modules = []
# The kept tree has no modules.order (the last single-unit builds leave none), so the modules
# are found by their .mod files: one per module, listing the objects linked into it.
for folder, names, files in os.walk("."):
    names[:] = [n for n in names if not (folder == "." and n in ("scripts", "tools", ".git"))]
    for name in sorted(files):
        if not name.endswith(".mod"):
            continue
        unit = name[:-4]
        assert not (unit in modules and unit in machine), f"two modules named {unit}"
        modules.append(unit)
        for part in open(os.path.join(folder, name)).read().split():
            module_of[norm(part)] = unit
missing = [unit for unit in machine if unit not in modules]
assert not missing, f"not a module in this build: {missing}"


def members(archive):
    if not os.path.exists(archive):
        return set()
    listed = subprocess.run(["llvm-ar", "t", archive], stdout=subprocess.PIPE, text=True, check=True).stdout.split()
    return {norm(name) for name in listed}


in_vmlinux = members("vmlinux.a")
assert in_vmlinux, "vmlinux.a lists nothing"
in_library = members("lib/lib.a") | members("arch/x86/lib/lib.a")

groups = {"vmlinux": set(), "machine": set(), "other modules": set(), "library": set(), "beside": set()}
by_module = {}
for obj, source in source_of.items():
    if obj in module_of:
        name = module_of[obj]
        by_module.setdefault(name, set()).add(source)
        groups["machine" if name in machine else "other modules"].add(source)
    elif obj in in_vmlinux:
        groups["vmlinux"].add(source)
    elif obj in in_library:
        groups["library"].add(source)
    else:
        groups["beside"].add(source)

# A source the build wrote for itself and the kept tree no longer holds (a module's `.mod.c`,
# say) is no line of the kernel's source: it leaves its group and is listed, never dropped unseen.
size = {}
absent = set()
for sources in groups.values():
    for source in sorted(sources):
        if not os.path.exists(source):
            absent.add(source)
            continue
        if source not in size:
            size[source] = lines_of(source)
    sources -= absent
assert all(source.endswith(".mod.c") for source in absent), f"compiled, not in the tree: {sorted(absent)[:20]}"


def total(sources):
    return sum(size[s] for s in sources)


whole = groups["vmlinux"] | groups["machine"]
whole_lines = total(whole)

# 4. the ledger
rows = []
for line in open(ledger_path, encoding="utf-8"):
    if not line.strip() or line.startswith("#"):
        continue
    unit, where, amount, state, evidence = [field.strip() for field in line.rstrip("\n").split("\t")]
    assert state in ("tested", "open"), state
    if where.startswith("module:"):
        name = where[len("module:"):]
        assert name in machine, f"{unit}: {name} is not one of the machine's modules"
        assert amount == "whole", unit
        sources = sorted(by_module[name])
        count = total(sources)
        of = count
        shown = f"module {name} ({len(sources)} file{'s' if len(sources) != 1 else ''})"
    else:
        source = norm(where)
        assert source in whole, f"{unit}: {where} is not compiled into vmlinux or the machine's modules"
        of = size[source]
        if amount.startswith("functions:"):
            # the lines of each named function's definition, counted here from the file itself:
            # from the line that opens it (not indented, names it, is no declaration) to its closing brace
            text = open(source, encoding="utf-8", errors="replace").read().split("\n")
            count = 0
            for wanted in amount[len("functions:"):].split(","):
                starts = [at for at, row in enumerate(text) if re.match(r"^[A-Za-z_].*\b" + re.escape(wanted) + r"\(", row) and not row.rstrip().endswith(";")]
                assert len(starts) == 1, f"{unit}: {wanted} is defined {len(starts)} times in {where}"
                end = next(at for at in range(starts[0], len(text)) if text[at] == "}")
                count += end - starts[0] + 1
        else:
            count = of if amount == "whole" else int(amount)
        assert 0 < count <= of, f"{unit}: {count} lines of a file of {of}"
        shown = f"`{where}`"
    rows.append((unit, shown, count, of, state, evidence))

tested = sum(row[2] for row in rows if row[4] == "tested")
with_open = sum(row[2] for row in rows)


def percent(part):
    return f"{100.0 * part / whole_lines:.5f}%"


with open(out_path, "w", encoding="utf-8") as out:
    out.write("| What is compiled | Source files | Lines |\n|---|---|---|\n")
    out.write(f"| vmlinux (objects listed in `vmlinux.a`) | {len(groups['vmlinux'])} | {total(groups['vmlinux'])} |\n")
    out.write(f"| The machine's 17 modules | {len(groups['machine'])} | {total(groups['machine'])} |\n")
    out.write(f"| **Total: vmlinux and the 17 modules** | **{len(whole)}** | **{whole_lines}** |\n")
    out.write(f"| Not in the total: the two `lib.a` archives the link takes from as needed | {len(groups['library'])} | {total(groups['library'])} |\n")
    out.write(f"| Not in the total: built beside the kernel (boot wrapper, vDSO, real mode and the like) | {len(groups['beside'])} | {total(groups['beside'])} |\n")
    out.write(f"| Not in the total: the {len(set(modules)) - 17} modules the machine does not load | {len(groups['other modules'])} | {total(groups['other modules'])} |\n")
    out.write(f"| Not counted: the build's own `.mod.c` files, not kept in the tree | {len(absent)} | |\n")
    out.write("\n| Module of the machine | Source files | Lines |\n|---|---|---|\n")
    for name in machine:
        out.write(f"| {name} | {len(by_module.get(name, ()))} | {total(by_module.get(name, ()))} |\n")
    out.write("\n| Unit from a model | Upstream lines it takes the place of | Of | State | Evidence |\n|---|---|---|---|---|\n")
    for unit, shown, count, of, state, evidence in rows:
        out.write(f"| {unit} | {count} | {shown}, {of} lines | {state} | {evidence} |\n")
    out.write(f"\n**From a model, matched by test in a green run: {tested} of {whole_lines} lines, {percent(tested)}.**\n")
    out.write(f"With the rows still open: {with_open} lines, {percent(with_open)}.\n")
    out.write("\nA line counts when the upstream line no longer reaches the unit that is loaded. Matched by test, not proof. "
              "Headers are not counted on either side, nor are the lines of a unit's hand-written boundary.\n")
print(open(out_path, encoding="utf-8").read())
