#!/usr/bin/env python3
"""Lines of source compiled into a kernel that has no modules: a count.

Run inside the built tree. The method is the coverage ledger's (vv/kernel/coverage/count.py), cut
to a kernel with everything built in: a compiled source is the file named on the
`source_<object> := <file>` line of an object's command file, where the command defines
__KERNEL__; it counts if `vmlinux.a` lists its object; its size is its count of newline bytes.
C and assembly sources count; headers do not. Nothing but counts is printed.
"""
import os
import subprocess

listed = set(os.path.normpath(x) for x in subprocess.run(
    ["llvm-ar", "t", "vmlinux.a"], check=True, capture_output=True, text=True).stdout.split())
assert listed, "vmlinux.a lists nothing"

seen = {}
apart = 0
for folder, _, names in os.walk("."):
    for name in names:
        if not (name.startswith(".") and name.endswith(".o.cmd")):
            continue
        text = open(os.path.join(folder, name), errors="replace").read()
        if "__KERNEL__" not in text:
            continue
        source = None
        for line in text.splitlines():
            if line.startswith("source_") and " := " in line:
                source = os.path.normpath(line.split(" := ", 1)[1].strip())
                break
        if source is None or not source.endswith((".c", ".S")):
            continue
        thing = os.path.normpath(os.path.join(folder, name[1:-4]))
        if thing in listed:
            seen[source] = open(source, "rb").read().count(b"\n")
        else:
            apart += 1

c = sum(v for k, v in seen.items() if k.endswith(".c"))
s = sum(v for k, v in seen.items() if k.endswith(".S"))
assert c > 0
print(f"compiled into vmlinux: {len(seen):,} sources, {c + s:,} lines "
      f"({sum(1 for k in seen if k.endswith('.c')):,} C sources, {c:,} lines; "
      f"{sum(1 for k in seen if k.endswith('.S')):,} assembly sources, {s:,} lines); "
      f"{apart:,} objects compiled for the kernel but not in vmlinux.a are left out")
