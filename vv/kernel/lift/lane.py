#!/usr/bin/env python3
"""One function through the whole lane, with no person in it: lift, LexLean's check, projection
to Rust (`rust-core`), a side-by-side run of the projected model and the compiled original on
the host, and a planted defect that the side-by-side run must catch.

    lane.py one MODULE.ll SYMBOL OUT     the chain for one function; writes OUT/row.json
    lane.py table ROWS...                the rows as a table, refusal causes ranked

A row keeps its fields apart, and none is ever read as another:
    lift          lifted, or refused with the causes named
    checked       what LexLean's own record says of the projection (kernel-checked), or its refusal
    differential  how many inputs the model and the original were given, and how many differ
    defect        whether a model with one constant changed was caught by the same run
    lockstep      the kernel's own run; not this file's to fill
Each is a test or a check of its own kind. None is a proof that the model is the function.

What is written under OUT is derived from the code that was lifted. Where that is the kernel's,
OUT stays in the job; only row.json (names, hashes, counts, causes, verdicts) leaves it."""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lift  # noqa: E402


def run(argv, cwd=None, limit=3600):
    done = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit)
    return done.returncode, done.stdout.decode(errors="replace")


def code_of(said):
    found = re.search(r"error\[(LL\w+)\]:? ?([^\n]*)", said)
    return (found.group(1) + ": " + found.group(2).strip()[:160]) if found else "refused: " + said.strip().splitlines()[-1][:160] if said.strip() else "refused"


def project(folder, log):
    """LexLean's check and projection of the model in `folder`. Returns (status, path of the
    projected Rust or None). The exact axiom lists are LexLean's to observe: where it names
    them, the model's lines are set to what it observed and the step is run again."""
    folder = os.path.abspath(folder)
    model = os.path.join(folder, "src", "Lifted.lex.tex")
    code, said = run(["lexlean", "lock"], cwd=folder)
    log.append(said)
    for attempt in range(6):
        code, said = run(["lexlean", "check"], cwd=folder)
        log.append(said)
        if code == 0:
            break
        said_path = os.path.join(folder, "said.txt")
        with open(said_path, "w", encoding="utf-8") as handle:
            handle.write(said)
        if "exact axiom policy" not in said or lift.axioms(model, said_path) != 0:
            return code_of(said), None
    else:
        return "axiom lists did not settle", None
    code, said = run(["lexlean", "production", "targets"], cwd=folder)
    digests = set(re.findall(r'"id"\s*:\s*"rust-core"[^{}]*?"digest"\s*:\s*"([^"]+)"', said)) | \
        set(re.findall(r'"digest"\s*:\s*"([^"]+)"[^{}]*?"id"\s*:\s*"rust-core"', said))
    if len(digests) != 1:
        return "no one rust-core target is offered", None
    request = {"spec": "lexlean/production-request/2",
               "roots": [{"root": "KernelUnit.Lifted.root", "package": {"name": "lifted_model", "version": "0.1.0"},
                          "targets": [{"id": "rust-core", "digest": digests.pop()}]}]}
    with open(os.path.join(folder, "request.json"), "w", encoding="utf-8") as handle:
        json.dump(request, handle, separators=(",", ":"))
    for attempt in range(6):
        shutil.rmtree(os.path.join(folder, ".lexlean", "production"), ignore_errors=True)
        code, said = run(["lexlean", "production", "build", "--request", "request.json"], cwd=folder)
        log.append(said)
        if code == 0:
            break
        said_path = os.path.join(folder, "said.txt")
        with open(said_path, "w", encoding="utf-8") as handle:
            handle.write(said)
        if "exact axiom policy" not in said or lift.axioms(model, said_path) != 0:
            return code_of(said), None
    else:
        return "axiom lists did not settle", None
    produced = os.path.join(folder, ".lexlean", "production")
    bundles = [os.path.join(produced, name) for name in sorted(os.listdir(produced)) if os.path.isdir(os.path.join(produced, name))]
    if len(bundles) != 1:
        return "the projection left %d bundles" % len(bundles), None
    code, said = run(["lexlean", "production", "verify-artifact", bundles[0]], cwd=folder)
    log.append(said)
    if code != 0:
        return code_of(said), None
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "certification" in node:
                found.append(node["certification"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    with open(os.path.join(bundles[0], "result.json"), encoding="utf-8") as handle:
        walk(json.load(handle))
    statuses = sorted({entry.get("status", "none") for entry in found}) or ["none stated"]
    library = os.path.join(bundles[0], "packages", "rust-core", "lifted_model", "src", "lib.rs")
    if not os.path.isfile(library):
        return "no projected Rust was written", None
    return ", ".join(statuses), library


def side_by_side(out, library, name, log):
    """Build the entry with the projected model and the compiled original; run them together."""
    shutil.copy(library, os.path.join(out, "lifted_model.rs"))
    binary = os.path.join(out, name)
    code, said = run(["rustc", "--edition", "2021", "-C", "opt-level=2", "--cfg", "host", "-A", "warnings", "-C", "linker=clang",
                      "differ.rs", "-C", "link-arg=" + os.path.join(out, "original.o"), "-o", binary], cwd=out)
    log.append(said)
    if code != 0:
        return None, "the entry did not build: " + said.strip().splitlines()[-1][:160]
    code, said = run([binary], cwd=out)
    log.append(said)
    found = re.search(r"cases compared: (\d+); differing: (\d+)", said)
    if not found:
        return None, "the run said nothing"
    return (int(found.group(1)), int(found.group(2))), None


def one(module, symbol, out, known=()):
    out = os.path.abspath(out)
    row = lift.lift(module, symbol, out)
    if row.get("key") in known:
        row = {"symbol": symbol, "key": row["key"], "lift": "in the register", "causes": {}}
    row.update({"checked": "not run", "differential": "not run", "defect": "not run", "lockstep": "not run"})
    log = []
    try:
        if row["lift"] == "lifted":
            folder = os.path.join(out, "project")
            # The planted defect is made from the model as lifted, before LexLean touches a line.
            defect = os.path.join(out, "defect")
            shutil.copytree(folder, defect)
            status, library = project(folder, log)
            row["checked"] = status
            if library:
                with open(library, encoding="utf-8") as handle:
                    rust = handle.read()
                row["projected_lines"] = len(rust.splitlines())
                row["unsafe_projected"] = rust.count("unsafe") - rust.count("unsafe_code")
                with open(os.path.join(out, "boundary.rs"), encoding="utf-8") as handle:
                    entry = [line for line in handle.read().splitlines() if not line.lstrip().startswith("//")]
                row["entry_lines"] = len(entry)
                row["unsafe_entry"] = sum(line.count("unsafe") for line in entry)
                row["raw_pointers"] = sum(line.count("*const ") + line.count("*mut ") for line in entry)
                code, said = run(["clang", "-O2", "-c", "original.ll", "-o", "original.o", "-Wno-override-module"], cwd=out)
                log.append(said)
                if code != 0:
                    row["differential"] = "the original did not compile alone: " + said.strip().splitlines()[-1][:160]
                else:
                    counted, problem = side_by_side(out, library, "differ", log)
                    row["differential"] = problem or "%d compared, %d differ" % counted
                    # The defect: one constant of the model changed. The same run must see it.
                    row["defect"] = "not caught"
                    for which in range(3):
                        again = os.path.join(out, "defect-%d" % which)
                        shutil.copytree(defect, again)
                        if lift.mutate(os.path.join(again, "src", "Lifted.lex.tex"), which * 7 + 1) != 0:
                            row["defect"] = "no constant to change"
                            break
                        status, changed = project(again, log)
                        if not changed:
                            row["defect"] = "the changed model was refused: " + status
                            continue
                        counted, problem = side_by_side(out, changed, "differ-defect", log)
                        if counted and counted[1] > 0:
                            row["defect"] = "caught: %d of %d differ" % (counted[1], counted[0])
                            shutil.copy(changed, os.path.join(out, "defect_model.rs"))
                            break
                    shutil.copy(library, os.path.join(out, "lifted_model.rs"))
    except Exception as problem:  # a row must say what stopped it, never be dropped
        row["stopped"] = repr(problem)[:300]
    with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as handle:
        handle.write(("\n" + "=" * 80 + "\n").join(log))
    with open(os.path.join(out, "row.json"), "w", encoding="utf-8") as handle:
        json.dump(row, handle, indent=1)
    print(json.dumps(row))
    return row


def table(paths):
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            rows.append(json.load(handle))
    lifted = [r for r in rows if r["lift"] == "lifted"]
    checked = [r for r in lifted if r.get("checked") == "kernel-checked"]
    agree = [r for r in checked if re.fullmatch(r"\d+ compared, 0 differ", r.get("differential", ""))]
    caught = [r for r in agree if r.get("defect", "").startswith("caught")]
    print("### The lane: every function a row" + chr(10))
    print(f"{len(rows)} functions in; {len(lifted)} lifted; {len(checked)} checked by LexLean (`kernel-checked`); "
          f"{len(agree)} agree with the compiled original on every input given; {len(caught)} of those caught the planted defect." + chr(10))
    print("| Function | Address | Lift | LexLean | Side by side | Planted defect | Lockstep | Model words, projected lines | Entry: lines, `unsafe`, raw pointers |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["symbol"]):
        how = "lifted" if r["lift"] == "lifted" else "refused: " + ", ".join(f"{cause} ({count})" for cause, count in r["causes"].items())
        key = "`" + (r.get("key") or "none").split(":")[-1][:16] + "`"
        size = f"{r.get('definitions', '-')}, {r.get('projected_lines', '-')}"
        entry = f"{r.get('entry_lines', '-')}, {r.get('unsafe_entry', '-')}, {r.get('raw_pointers', '-')}"
        print(f"| `{r['symbol']}` | {key} | {how} | {r.get('checked', '-')} | {r.get('differential', '-')} | {r.get('defect', '-')} | {r.get('lockstep', '-')} | {size} | {entry} |")
    ranked = {}
    for r in rows:
        for cause in r.get("causes", {}):
            ranked[cause] = ranked.get(cause, 0) + 1
    if ranked:
        print(chr(10) + "What stops a function, by how many it stops:" + chr(10))
        print("| Cause | Functions |")
        print("|---|---|")
        for cause, count in sorted(ranked.items(), key=lambda item: (-item[1], item[0])):
            print(f"| {cause} | {count} |")
    print(chr(10) + "- A row's fields are kept apart: lifted is a translation, `kernel-checked` is LexLean's check of the projection, side by side is a test on the inputs given, lockstep is the kernel's own run. None is a proof that a model is its function.")


def main(argv):
    if len(argv) == 5 and argv[1] == "one":
        one(argv[2], argv[3], argv[4])
    elif len(argv) >= 3 and argv[1] == "table":
        table(argv[2:])
    else:
        sys.exit("usage: lane.py one MODULE.ll SYMBOL OUT | table ROW.json...")


if __name__ == "__main__":
    main(sys.argv)
