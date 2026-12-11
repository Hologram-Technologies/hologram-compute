#!/usr/bin/env python3
"""A kernel build in outline: what its functions call, and which files the lane could take whole.

    outline.py TREE OUT [PICK [DONE-LIST...]]

Every C source compiled into the kernel at TREE is compiled again for intermediate code (the
census's command), in this process only. Two tables come out, of names and counts and nothing
else:

1. Callees. For every function called by name: how many functions of this build call it, and
   whether a C source of this build defines it. A callee no C source defines is an assembly
   routine or one of the compiler's own (memcpy and its family arrive that way). Three rows are
   not names: calls through a pointer, inline assembly, and atomic instructions.
2. Files. For every file a function is written in (a header's function is placed in the header):
   functions found, empty, lifted by this lane's lifter, refused.

With PICK (a number of functions), the next whole-file batch is chosen and written to
OUT/picked.txt in the form LIFT_FILES reads: files in order of fewest refused functions, the
larger first among equals, until about PICK functions; files in a DONE-LIST are left out.
Lifting is a translation: nothing here is checked, run or compared.
"""
import multiprocessing
import os
import re
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kernel  # noqa: E402
import lift  # noqa: E402

NL = chr(10)
CALL = re.compile(r"\b(?:call|invoke|callbr)\b(.*)$")
NAMED = re.compile(r'^[^@(]*@(?:"([^"]+)"|([-\w.$]+))\(')
POINTER, ASSEMBLY, ATOMIC = "(through a pointer)", "(inline assembly)", "(atomic instruction)"


def callees_of(body):
    found = set()
    for line in body:
        text = line.strip()
        if text.startswith(("atomicrmw", "cmpxchg")) or re.search(r"= (?:atomicrmw|cmpxchg) | (?:load|store) atomic ", text):
            found.add(ATOMIC)
        call = CALL.search(text)
        if not call or text.startswith(("!", ";")):
            continue
        rest = call.group(1)
        if re.search(r"\basm\b", rest.split("(")[0]):
            found.add(ASSEMBLY)
            continue
        named = NAMED.match(rest)
        if named:
            name = named.group(1) or named.group(2)
            if not name.startswith("llvm.dbg.") and not name.startswith("llvm.lifetime."):
                found.add(re.sub(r"^(llvm\.[a-z_]+(?:\.[a-z_]+)?)\..*$", r"\1", name) if name.startswith("llvm.") else name)
        elif "(" in rest:
            found.add(POINTER)
    return found


def outline_file(job):
    tree, source, where, command, _ = job
    done = subprocess.run(kernel.as_text_command(command), shell=True, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if done.returncode != 0:
        return [("-", source, "did not compile", [])]
    module = lift.Module(done.stdout.decode(errors="replace"))
    place = kernel.placed(module, tree)
    rows = []
    signal.signal(signal.SIGALRM, kernel.too_slow)
    for name in module.defined():
        _, body = module.function(name)
        signal.alarm(30)
        try:
            state = lift.judge(module, name)["lift"]
        except Exception:
            state = "refused"
        finally:
            signal.alarm(0)
        rows.append((name, place.get(name, source.replace(chr(92), "/")), state, sorted(callees_of(body))))
    return rows


def main(argv):
    tree, out = argv[1], argv[2]
    pick = int(argv[3]) if len(argv) > 3 else 0
    done_before = set()
    for path in argv[4:]:
        os.environ["LIFT_FILES"] = path
        done_before.update(kernel.files_asked())
    os.environ.pop("LIFT_FILES", None)
    jobs = kernel.survey_sources(tree)
    if not jobs:
        sys.exit("no source to read: a fault of the outline, not a count")
    functions = {}
    with multiprocessing.Pool(os.cpu_count() or 2) as pool:
        for rows in pool.imap_unordered(outline_file, jobs, chunksize=4):
            for name, place, state, callees in rows:
                mark = (place, name)
                if mark not in functions or (functions[mark][0] != "lifted" and state == "lifted"):
                    functions[mark] = (state, callees)
    defined = {name for (_, name) in functions}
    callers = {}
    for (place, name), (state, callees) in functions.items():
        for callee in callees:
            callers.setdefault(callee, set()).add((place, name))
    os.makedirs(out, exist_ok=True)

    print("### What the functions of this build call" + NL)
    print(f"{len(jobs)} sources, {len(functions)} functions, {len(callers)} distinct callees. Names and counts only." + NL)

    def kind(callee):
        if callee.startswith("("):
            return "not a name"
        if callee.startswith("llvm."):
            return "the compiler's own"
        return "a C source here defines it" if callee in defined else "no C source here defines it"

    ranked = sorted(callers.items(), key=lambda item: (-len(item[1]), item[0]))
    for title, chosen in (("Callees no C source of this build defines, the compiler's own, and the three that are not names",
                           [item for item in ranked if kind(item[0]) != "a C source here defines it"]),
                          ("The 300 most-called functions a C source here defines", [item for item in ranked if kind(item[0]) == "a C source here defines it"][:300])):
        print("#### " + title + NL)
        print("| Callee | Functions that call it | What it is |")
        print("|---|---|---|")
        for callee, who in chosen:
            print(f"| `{callee}` | {len(who)} | {kind(callee)} |")
        print()

    files = {}
    for (place, name), (state, _) in functions.items():
        row = files.setdefault(place, {"found": 0, "empty": 0, "lifted": 0, "refused": 0})
        row["found"] += 1
        row[state if state in ("empty", "lifted") else "refused"] += 1
    print("### Files, by what this lane's lifter makes of them" + NL)
    print(f"{len(files)} files define a function of this build; {sum(1 for r in files.values() if r['refused'] == 0)} have no function refused." + NL)
    print("| File | Functions found | Empty | Lifted | Refused |")
    print("|---|---|---|---|---|")
    order = sorted(files.items(), key=lambda item: (item[1]["refused"], -item[1]["found"], item[0]))
    for place, row in order:
        if row["refused"] <= 3 or row["lifted"] >= 5:
            print(f"| `{place}` | {row['found']} | {row['empty']} | {row['lifted']} | {row['refused']} |")
    print(NL + "- Listed: files with at most 3 functions refused, or at least 5 lifted. The rest are counted above and not listed.")
    if pick:
        taken, total = [], 0
        for place, row in order:
            if place in done_before or place == "-":
                continue
            if total >= pick:
                break
            taken.append((place, row["found"]))
            total += row["found"]
        with open(os.path.join(out, "picked.txt"), "w", encoding="utf-8", newline=NL) as handle:
            for place, found in taken:
                handle.write(f"{place} {found}{NL}")
        worst = max((files[place]["refused"] for place, _ in taken), default=0)
        print(NL + f"### The next whole-file batch: {len(taken)} files, {total} functions" + NL)
        print(f"Files in order of fewest refused functions, the larger first among equals, the {len(done_before)} files already done left out; "
              f"the last file taken has {worst} refused. The count beside each file in the batch's table is this outline's, not the census's.")


if __name__ == "__main__":
    main(sys.argv)
