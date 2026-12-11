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
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lift  # noqa: E402


# Seconds spent in each LexLean step, by its name; the measurement reads and clears it.
SPENT = {}


TIMED_OUT = 124


def run(argv, cwd=None, limit=3600):
    """A command's code and what it said. One that runs past its time is stopped and says so:
    a function that holds a step that long gets no claim, and the rest of its project goes on."""
    import time
    if argv[0] == "lexlean":
        limit = min(limit, int(os.environ.get("LANE_STEP_SECONDS") or limit))
    elif argv[0].endswith("differ") or argv[0].endswith("differ-defect"):
        limit = min(limit, int(os.environ.get("LANE_RUN_SECONDS") or limit))
    start = time.time()
    try:
        done = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit)
        code, said = done.returncode, done.stdout.decode(errors="replace")
    except subprocess.TimeoutExpired:
        code, said = TIMED_OUT, "timed out after %d seconds: no claim" % limit
    if argv[0] == "lexlean":
        step = " ".join(word for word in argv[1:3] if not word.startswith("-") and "/" not in word and "." not in word)
        SPENT[step] = SPENT.get(step, 0.0) + time.time() - start
    return code, said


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
    if code == TIMED_OUT:
        return None, said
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
                    # "every": the function's whole input domain was compared, not a sample of it.
                    row["inputs"] = ("every" if "every input compared" in log[-1] else "sampled") if counted else "-"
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


# ---------------------------------------------------------------------------------------------
# Many functions, one LexLean project. A function a project paid LexLean's start four times a
# function; here a bundle pays it once. Every function's words carry its own prefix, the words
# all functions share are written once, and each function is a root with a package of its own.

def renamed(own, prefix):
    """A function's own definitions under a prefix, so that many sit in one model."""
    blob = chr(10).join(own)
    for name in sorted(set(re.findall(r"^  name: (\w+),$", blob, re.M)), key=len, reverse=True):
        blob = re.sub(r"(?<![\w.])" + re.escape(name) + r"(?!\w)", prefix + name, blob)
    return blob


def project_bundle(folder, members, log):
    """LexLean's check and projection of one bundle. `members` is a list of (package, root word,
    shared definitions, own definitions already renamed). Returns {package: (status, library)}
    for every member, or a refusal for all of them with LexLean's words."""
    folder = os.path.abspath(folder)
    shared, seen = [], set()
    for _, _, words, _ in members:
        for text in words:
            if text not in seen:
                seen.add(text)
                shared.append(text)
    names = re.findall(r"^  name: (\w+),$", chr(10).join(shared), re.M)
    if len(names) != len(set(names)):
        return {package: ("two functions give one shared word two meanings", None) for package, _, _, _ in members}
    model = os.path.join(folder, "src", "Lifted.lex.tex")
    lift.write(model, lift.model_text(shared + [blob for _, _, _, blob in members]))
    lift.write(os.path.join(folder, "lexlean.toml"), lift.MANIFEST)
    lift.write(os.path.join(folder, "lakefile.toml"), 'name = "lifted_function_host"' + chr(10) + 'version = "0.1.0"' + chr(10))
    lift.write(os.path.join(folder, "lake-manifest.json"),
               '{"version": "1.2.0",' + chr(10) + ' "packagesDir": ".lake/packages",' + chr(10) + ' "packages": [],' + chr(10)
               + ' "name": "lifted_function_host",' + chr(10) + ' "lakeDir": ".lake",' + chr(10) + ' "fixedToolchain": false}' + chr(10))
    lift.write(os.path.join(folder, "lean-toolchain"), "leanprover/lean4:v4.32.2" + chr(10))
    lift.write(os.path.join(folder, "glossary", "unit.titles", "lexicon.toml"), lift.LEXICON)
    lift.write(os.path.join(folder, "glossary", "unit.titles", "entries", "lifted.toml"), lift.ENTRY)

    def all_refused(why):
        return {package: (why, None) for package, _, _, _ in members}

    def settle(argv):
        """Run a step until LexLean has no more axiom lists to state, or refuses for another reason."""
        for attempt in range(12):
            code, said = run(argv, cwd=folder, limit=7200)
            log.append(said[-20000:])
            if code == 0:
                return None
            if code == TIMED_OUT:
                return said
            said_path = os.path.join(folder, "said.txt")
            with open(said_path, "w", encoding="utf-8") as handle:
                handle.write(said)
            if "exact axiom policy" not in said or lift.axioms(model, said_path) != 0:
                return code_of(said)
        return "axiom lists did not settle"

    # The project's LexLean output, kept by the κ of its exact inputs: taken back only after
    # LexLean's own verify-artifact accepts it again; refused, it is built as if never kept.
    # Stores of their own (LANE_PROJECT_ROOTS, colon-separated, read in order: on the owner's
    # runner its κ store first, GitHub's slow cache second), apart from the certified files'; the
    # first is written. None there, no keeping. The key is made after the lock is written.
    roots = [root for root in os.environ.get("LANE_PROJECT_ROOTS", "").split(":") if root and os.path.isdir(root)]
    kappa_sh = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kappa.sh")
    produced = os.path.join(folder, ".lexlean", "production")
    code, said = run(["lexlean", "lock"], cwd=folder)
    log.append(said)
    key = project_key(folder) if roots else None
    restored = None
    for root in roots if key else []:
        if run(["env", "KAPPA_ROOT=" + root, "sh", kappa_sh, "dirs-get", key, "production=" + produced], cwd=folder)[0] != 0:
            continue
        kept = [os.path.join(produced, name) for name in sorted(os.listdir(produced)) if os.path.isdir(os.path.join(produced, name))]
        code, said = run(["lexlean", "production", "verify-artifact", kept[0]], cwd=folder) if len(kept) == 1 else (1, "not one bundle")
        log.append("kept project %s from %s: verify-artifact said: %s" % (key, root, said[-2000:]))
        if code == 0:
            restored = kept[0]
            PROJECTS["restored"] += 1
            break
        PROJECTS["refused on restore"] += 1
        shutil.rmtree(produced, ignore_errors=True)
    if restored:
        return read_result(folder, members, restored, log)
    PROJECTS["built"] += 1
    refused = settle(["lexlean", "check"])
    if refused:
        return all_refused(refused)
    code, said = run(["lexlean", "production", "targets"], cwd=folder)
    digests = set(re.findall(r'"id"\s*:\s*"rust-core"[^{}]*?"digest"\s*:\s*"([^"]+)"', said)) | \
        set(re.findall(r'"digest"\s*:\s*"([^"]+)"[^{}]*?"id"\s*:\s*"rust-core"', said))
    if len(digests) != 1:
        return all_refused("no one rust-core target is offered")
    digest = digests.pop()
    # The build, after UORust's production_build (UOR-Foundation/UORust, crates/uorust/src/certify.rs,
    # MIT or Apache-2.0): a root LexLean names in a refusal is taken out and the rest built again
    # in this same checked project (no new check, no halving); a root the kernel rejects inside a
    # batch (LLV7015) is built alone afterwards, as such roots are accepted alone. A refusal naming
    # no root is the project's, and goes to the halves as before.
    def at_of(text):
        return {int(n) for n in re.findall(r"KernelUnit\.Lifted\.f(\d+)x_", text)}

    by_at = {int(re.match(r"f(\d+)x_root", member[1]).group(1)): member for member in members}
    pending, alone, out, builds = [sorted(by_at)], [], {}, 0
    while pending or alone:
        batch = pending.pop(0) if pending else [alone.pop(0)]
        chosen = [by_at[at] for at in batch]
        request = {"spec": "lexlean/production-request/2",
                   "roots": [{"root": "KernelUnit.Lifted." + root, "package": {"name": package, "version": "0.1.0"},
                              "targets": [{"id": "rust-core", "digest": digest}]}
                             # LexLean takes the roots of a request only in ascending order of name.
                             for package, root, _, _ in sorted(chosen, key=lambda member: member[1])]}
        with open(os.path.join(folder, "request.json"), "w", encoding="utf-8") as handle:
            json.dump(request, handle, separators=(",", ":"))
        produced = os.path.join(folder, ".lexlean", "production")
        shutil.rmtree(produced, ignore_errors=True)
        refused = settle(["lexlean", "production", "build", "--request", "request.json"])
        if refused:
            named = at_of(log[-1]) & set(batch)
            if not named:
                # Not one root's: the whole first build goes to the halves; a later one is refused.
                if not out and len(batch) == len(by_at):
                    return all_refused(refused)
                out.update({by_at[at][0]: (refused, None) for at in batch})
                continue
            for at in sorted(named):
                if refused.startswith("LLV7015") and len(batch) > 1:
                    alone.append(at)
                else:
                    out[by_at[at][0]] = (refused + (" (built alone)" if len(batch) == 1 else ""), None)
            rest = [at for at in batch if at not in named]
            if rest:
                pending.insert(0, rest)
            print("project %s: %d roots refused (%s), %d built again without them"
                  % (os.path.basename(folder), len(named), refused[:40], len(rest)), file=sys.stderr, flush=True)
            continue
        bundles = [os.path.join(produced, name) for name in sorted(os.listdir(produced)) if os.path.isdir(os.path.join(produced, name))]
        if len(bundles) != 1:
            out.update({by_at[at][0]: ("the projection left %d bundles" % len(bundles), None) for at in batch})
            continue
        code, said = run(["lexlean", "production", "verify-artifact", bundles[0]], cwd=folder)
        log.append(said)
        if code != 0:
            out.update({by_at[at][0]: (code_of(said), None) for at in batch})
            continue
        builds += 1
        if len(batch) == len(by_at) and key and \
                run(["env", "KAPPA_ROOT=" + roots[0], "sh", kappa_sh, "dirs-put", key, "production=" + produced], cwd=folder)[0] == 0:
            PROJECTS["kept"] += 1
        # Each build's bundle kept apart, so the next build does not clear what this one made.
        place = os.path.join(folder, "built-%d" % builds)
        shutil.move(bundles[0], place)
        out.update(read_result(folder, chosen, place, log))
    return out


def read_result(folder, members, bundle, log):
    """What LexLean's verified record says of each member: (status, projected library)."""
    with open(os.path.join(bundle, "result.json"), encoding="utf-8") as handle:
        result = json.load(handle)
    log.append("the record's first 3000 characters: " + json.dumps(result)[:3000])
    # What LexLean's record says, package by package: the smallest part of the record that
    # names the package and states a certification. Where the record names none, the bundle's.
    stated = {}

    def walk(node, depth=0):
        if isinstance(node, dict):
            text = json.dumps(node)
            for package, _, _, _ in members:
                if '"' + package + '"' in text and '"certification"' in text:
                    stated[package] = (depth, node)
            for value in node.values():
                walk(value, depth + 1)
        elif isinstance(node, list):
            for value in node:
                walk(value, depth + 1)

    def statuses(node):
        found = []

        def inner(part):
            if isinstance(part, dict):
                if "certification" in part and isinstance(part["certification"], dict):
                    found.append(part["certification"].get("status", "none"))
                for value in part.values():
                    inner(value)
            elif isinstance(part, list):
                for value in part:
                    inner(value)

        inner(node)
        return ", ".join(sorted(set(found))) or "none stated"

    walk(result)
    out = {}
    for package, _, _, _ in members:
        library = os.path.join(bundle, "packages", "rust-core", package, "src", "lib.rs")
        status = statuses(stated[package][1]) if package in stated else statuses(result)
        out[package] = (status, library) if os.path.isfile(library) else ("no projected Rust was written", None)
    return out


def shape(line):
    """A line of LexLean's or Lean's output with its quoted names and long words masked: the
    form of the message, not the model's text."""
    line = re.sub(r"`[^`]*`", "`…`", line)
    return re.sub(r"[A-Za-z0-9_.]{25,}", "…", line)[:240]


def rejected(out, bundle, ident, row, status, log=()):
    """A certificate LexLean rejected with no error it could read: the function's name, LexLean's
    whole message, and the certificate compiled again by hand with Lean's own words, exit code
    and peak memory. All to the log; the certificate and the program stay inside the run."""
    import resource
    say = lambda text: print("LLV7013 | " + text, file=sys.stderr, flush=True)
    say("function: %s in %s; run %s" % (row.get("symbol"), row.get("source"), os.environ.get("GITHUB_RUN_ID", "-")))
    say("LexLean said: " + status)
    for tool in (["lexlean", "--version"], ["lean", "--version"]):
        try:
            say("%s: %s" % (tool[0], subprocess.run(tool, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60).stdout.decode(errors="replace").strip()))
        except Exception as problem:
            say("%s: %r" % (tool[0], problem))
    with open(os.path.join(out, ident, "parts.json"), encoding="utf-8") as handle:
        text = handle.read()
    # Arithmetic with a number above 65,536, read from the model's text: a number inside a
    # comparison is counted apart. Read from the text, not shown.
    big = [m for m in re.finditer(r"\((\d+) : UInt64\)", text) if int(m.group(1)) > 65536]
    compared = sum(1 for m in big if re.search(r"\(prim (equal|less_than) [^()]*(\([^()]*\)[^()]*)*$", text[max(0, m.start() - 200):m.start()]))
    say("numbers above 65,536 in the model: %d, of which in a comparison: %d, in arithmetic or as a value: %d" % (len(big), compared, len(big) - compared))
    values = sorted({int(m.group(1)) for m in big})
    if values:
        say("their range: %d to %d; distinct: %d; between 65,536 and 16,777,216: %d; "
            "a negative 32-bit value written unsigned (2^32-4096 to 2^32-1): %d; a negative 64-bit value (2^64-4096 and up): %d"
            % (values[0], values[-1], len(values), sum(1 for v in values if v < 16777216),
               sum(1 for v in values if (1 << 32) - 4096 <= v < (1 << 32)), sum(1 for v in values if v >= (1 << 64) - 4096)))
        say("as negative numbers where they are: %s" % ", ".join(
            str(v - (1 << 64)) if v >= (1 << 64) - 4096 else str(v - (1 << 32)) if (1 << 32) - 4096 <= v < (1 << 32) else str(v) for v in values))
    raw = chr(10).join(log)
    for pattern in ("deep recursion", "maximum recursion", "out of memory", "uncaught exception", "Could not find any oleans", "stack overflow", "Killed"):
        hits = [line for line in raw.splitlines() if pattern.lower() in line.lower()]
        say("raw output, %r: %d lines%s" % (pattern, len(hits), (": " + shape(hits[0])) if hits else ""))
    codes = sorted(set(re.findall(r"exit (?:code|status)[: ]+(-?\d+)", raw)))
    say("exit codes named in the raw output: %s" % (", ".join(codes) or "none"))
    lines = [line for line in raw.splitlines() if line.strip()]
    say("the raw output's last 20 lines, shape only:")
    for line in lines[-20:]:
        say("  " + shape(line))
    found = re.search(r"`(LexLeanPreserve\.\w+?)(?:\.R\d+)?`", status)
    module = found.group(1) if found else None
    say("certificate module: %s" % module)
    if not module:
        return
    files = []
    for top in sorted(os.listdir(out)):
        if top.startswith("bundle-%d" % bundle) and os.path.isdir(os.path.join(out, top)):
            for where, _, names in os.walk(os.path.join(out, top)):
                for name in names:
                    if name.endswith(".lean") and module.split(".")[-1] in name:
                        files.append(os.path.join(where, name))
    if not files:
        for top in sorted(os.listdir(out)):
            if top.startswith("bundle-%d" % bundle) and os.path.isdir(os.path.join(out, top)):
                for where, _, names in os.walk(os.path.join(out, top)):
                    for name in names:
                        if name.endswith(".lean"):
                            path = os.path.join(where, name)
                            try:
                                with open(path, encoding="utf-8", errors="replace") as handle:
                                    if module in handle.read():
                                        files.append(path)
                            except OSError:
                                pass
    say("certificate files: %s" % ([os.path.relpath(p, out) for p in files[:5]] or "none found"))
    for path in files[:2]:
        project = path
        while project != os.path.dirname(project) and not os.path.isfile(os.path.join(project, "lakefile.toml")) \
                and not os.path.isfile(os.path.join(project, "lakefile.lean")):
            project = os.path.dirname(project)
        if project == os.path.dirname(project):
            project = os.path.dirname(path)
        say("compiled again with `lake env lean` in %s" % os.path.relpath(project, out))
        child = subprocess.Popen(["lake", "env", "lean", path], cwd=project, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            said, err = child.communicate(timeout=int(os.environ.get("LANE_STEP_SECONDS") or 2400))
        except subprocess.TimeoutExpired:
            child.kill()
            said, err = child.communicate()
            say("stopped at the step's time limit")
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        say("exit code: %s; peak memory of the largest child so far: %d MB" % (child.returncode, peak // 1024))
        for label, stream in (("stdout", said), ("stderr", err)):
            lines = stream.decode(errors="replace").splitlines()
            say("%s, %d lines, the last 60:" % (label, len(lines)))
            for line in lines[-60:]:
                say("  " + line[:400])


def bundle_or_halves(folder, members, log, depth=0):
    """A bundle; where LexLean refuses it for a cause that is not one member's, its halves, so
    one function's refusal does not become its neighbours'."""
    got = project_bundle(folder, members, log)
    if len(members) > 1 and all(library is None for _, library in got.values()):
        half = len(members) // 2
        got = {}
        got.update(bundle_or_halves(folder + "a", members[:half], log, depth + 1))
        got.update(bundle_or_halves(folder + "b", members[half:], log, depth + 1))
    return got


def many(entries, out, size=40, workers=4):
    """Every (module, symbol, name of its folder) through the lane, in bundles. Rows as `one`
    writes them; OUT/<folder>/row.json each."""
    out = os.path.abspath(out)
    rows, lifted = {}, []
    for module, symbol, ident in entries:
        folder = os.path.join(out, ident)
        row = lift.lift(module, symbol, folder)
        row.update({"checked": "not run", "differential": "not run", "defect": "not run", "lockstep": "not run"})
        rows[ident] = row
        if row["lift"] == "lifted":
            lifted.append(ident)
    print("%d functions in, %d lifted" % (len(entries), len(lifted)), flush=True)
    return through(rows, lifted, out, size, workers)


RUST_INT = re.compile(r"(?<![\w.])(0x[0-9A-Fa-f_]+|0b[01_]+|[0-9][0-9_]*)(u8|u16|u32|u64|u128|usize|i8|i16|i32|i64|i128|isize)?(?![\w.])")


def planted(rust, seed):
    """Planted defects for the projected Rust of a function, each a (kind, text): a constant's low
    bit flipped, a bit operation swapped, and the answer's low bit flipped, in that order. Which
    constant and which operation follow `seed` (from the model's κ), so a run is repeatable.
    The verified Rust is changed after LexLean, never the model, so the defect costs no LexLean
    work; the side-by-side test must then tell it from the original."""
    out, lines = [], rust.split(chr(10))
    # Places that can hold a defect: lines of code, not attributes, imports or the entry's signature.
    usable = [at for at, line in enumerate(lines)
              if line.strip() and not line.lstrip().startswith(("#", "//", "use ", "pub fn run", "fn run")) and "const " not in line.split("=")[0]]
    constants = [(at, m) for at in usable for m in RUST_INT.finditer(lines[at])]
    if constants:
        at, m = constants[seed % len(constants)]
        text, suffix = m.group(1), m.group(2) or ""
        base = 16 if text.startswith("0x") else 2 if text.startswith("0b") else 10
        value = int(text.replace("_", "")[2:] if base != 10 else text.replace("_", ""), base) ^ 1
        new = ("0x%x" % value if base == 16 else "0b%s" % bin(value)[2:] if base == 2 else str(value)) + suffix
        changed = lines[:]
        changed[at] = lines[at][:m.start()] + new + lines[at][m.end():]
        out.append(("a constant's low bit", chr(10).join(changed)))
    swaps = {" ^ ": " | ", " & ": " | ", " | ": " & "}
    operators = [(at, m) for at in usable for m in re.finditer(r"(?<![&|])( \^ | & | \| )(?![&|=])", lines[at])]
    if operators:
        at, m = operators[(seed // 7) % len(operators)]
        changed = lines[:]
        changed[at] = lines[at][:m.start()] + swaps[m.group(1)] + lines[at][m.end():]
        out.append(("a bit operation", chr(10).join(changed)))
    entry = re.search(r"pub fn run\s*\(", rust)
    if entry:
        depth, at = 1, entry.end()
        while at < len(rust) and depth:
            depth += {"(": 1, ")": -1}.get(rust[at], 0)
            at += 1
        params, rest = rust[entry.end():at - 1], rust[at:]
        result = re.match(r"\s*->\s*([^{]+?)\s*(where\b[^{]*)?\{", rest)
        names, depth, piece = [], 0, ""
        for ch in params + ",":
            if ch == "," and depth == 0:
                if piece.strip():
                    names.append(piece.split(":")[0].replace("mut ", "").strip())
                piece = ""
                continue
            depth += {"<": 1, "(": 1, "[": 1, ">": -1, ")": -1, "]": -1}.get(ch, 0)
            piece += ch
        if result and all(re.fullmatch(r"\w+", name) for name in names):
            answer = result.group(1).strip()
            call = "run_as_projected(%s)" % ", ".join(names)
            body = "%s ^ 1" % call if answer == "u64" else "%s.map(|value| value ^ 1)" % call if answer.startswith("Result<u64") else None
            if body:
                head = rust[entry.start():at] + " -> " + answer
                wrapper = chr(10) + "#[allow(dead_code)]" + chr(10) + head + " {" + chr(10) + "    " + body + chr(10) + "}" + chr(10)
                out.append(("the answer's low bit", rust[:entry.start()] + "pub fn run_as_projected(" + rust[entry.end():] + wrapper))
    return out


def structure(parts):
    """A model's structure: its words with every name it chose itself replaced by position. The
    names of its own definitions (block stages and the root) become d0, d1, ... and the values it
    names (v...) become v0, v1, ..., each in order of first appearance; the inputs (a0.., loads by
    argument and offset), the helpers and every number stay as they are. Two functions with one
    structure are one model up to names, so LexLean's check of one is the check of both; each still
    gets its own differential and defect test against its own original. Lifted models make no
    calls (a call is refused at lift), so there are no callees to put by signature."""
    own = chr(10).join(parts["own"])
    names = re.findall(r"^  name: (\w+),$", own, re.M)
    values = []
    for listed in re.findall(r"^  parameters: \[(.*)\],$", own, re.M):
        for word in listed.split(","):
            name = word.split(":")[0].strip()
            if name.startswith("v") and name not in values:
                values.append(name)
    order = {}
    for found in re.finditer(r"(?<![\w.])\w+(?!\w)", own):
        word = found.group(0)
        if word in order:
            continue
        if word in names:
            order[word] = "d%d" % sum(1 for v in order.values() if v[0] == "d")
        elif word in values:
            order[word] = "v%d" % sum(1 for v in order.values() if v[0] == "v")
    text = re.sub(r"(?<![\w.])\w+(?!\w)", lambda m: order.get(m.group(0), m.group(0)), own)
    return json.dumps({"kind": "hologram/kernel-structure/1", "shared": parts["shared"], "own": text},
                      sort_keys=True, separators=(",", ":"))


def project_key(folder):
    """The κ of one project's exact inputs (every file in it: model, manifest, lake files, lock,
    glossary, toolchain) and the tools that
    read them: LexLean's tag and binary, and Lean's toolchain. None where the κ store is off."""
    import kstore
    inputs = {}
    for where, folders, names in os.walk(folder):
        # LexLean's and Lake's own output is not an input.
        folders[:] = [name for name in folders if name not in (".lexlean", ".lake")]
        for name in names:
            path = os.path.join(where, name)
            inputs[os.path.relpath(path, folder).replace(chr(92), "/")] = kstore.of_file(path)
    tool = "lexlean %s %s; %s" % (os.environ.get("LEXLEAN_TAG", ""), os.environ.get("LEXLEAN_BIN_SHA256", ""), os.environ.get("LEAN_TOOLCHAIN", ""))
    return kstore.step("lexlean-project", tool, inputs) if inputs else None


class Peak:
    """The memory of one project's processes, sampled from /proc every second while it runs: the
    largest one process held and the most all of them held at once, in MB. A process is the
    project's when its working folder is inside the project's (LexLean, Lake and Lean run there).
    Nothing where /proc is not."""

    def __init__(self, folder):
        import threading
        self.folder, self.one, self.all, self.stop = os.path.abspath(folder), 0, 0, threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def watch(self):
        page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        while not self.stop.wait(1.0):
            total = 0
            for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
                if not pid.isdigit():
                    continue
                try:
                    # bundle-N and its halves (bundle-Na, bundle-Nab, ...), never bundle-N0.
                    if not re.match(re.escape(self.folder) + r"[ab]*(/|$)", os.readlink("/proc/%s/cwd" % pid)):
                        continue
                    with open("/proc/%s/statm" % pid) as handle:
                        resident = int(handle.read().split()[1]) * page // (1 << 20)
                except (OSError, ValueError, IndexError):
                    continue
                total += resident
                self.one = max(self.one, resident)
            self.all = max(self.all, total)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


# A project whose recorded peak passed this runs alone in its job, never beside another (two such
# do not fit one 16 GB hosted runner). Peaks are remembered by the model's hash, in the project
# store's folder, so a later run knows before it starts.
HEAVY_MB = int(os.environ.get("LANE_HEAVY_MB") or 7000)
HEAVY = []  # (project, peak MB, functions), for the report


def peaks_file():
    roots = [root for root in os.environ.get("LANE_PROJECT_ROOTS", "").split(":") if root and os.path.isdir(root)]
    return os.path.join(roots[0], "peaks.json") if roots else None


def model_hash(folder):
    import hashlib
    with open(os.path.join(folder, "parts.json"), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


PROJECTS = {"restored": 0, "refused on restore": 0, "kept": 0, "built": 0}


def through(rows, lifted, out, size=8, workers=4, at_once=1):
    """Functions already lifted into OUT/<folder>, through LexLean in projects of `size`, `at_once`
    projects side by side, and then beside their originals. `rows` is {folder: row}; `lifted`
    the folders to take, in order."""
    import concurrent.futures
    import hashlib
    import threading
    out = os.path.abspath(out)
    libraries, changed, lock = {}, {}, threading.Lock()

    # The refused-models register (keep.py; LANE_REFUSED, this binary's entries): a model LexLean
    # refused, or that passed a ceiling, on this exact binary is not built again.
    register, binary = {}, os.environ.get("LEXLEAN_BIN_SHA256", "")
    if os.environ.get("LANE_REFUSED") and os.path.isfile(os.environ["LANE_REFUSED"]) and os.environ.get("KAPPA_BIN"):
        import keep
        with open(os.environ["LANE_REFUSED"], encoding="utf-8") as handle:
            register = json.load(handle)
        model_cid = {ident: keep.kappa("of", os.path.join(out, ident, "parts.json")).stdout.strip() for ident in lifted}
        skipped = [ident for ident in lifted if model_cid[ident] in register]
        for ident in skipped:
            entry = register[model_cid[ident]]
            rows[ident]["checked"] = "%s LexLean %s in run %s, not retried (%s%s)" % (
                "stopped at a ceiling on" if entry.get("why") == "ceiling" else "refused by",
                binary[:12], entry.get("run", "-"), entry.get("verdict", "")[:80],
                ", peak %s MB" % entry["peak_mb"] if entry.get("peak_mb") else "")
            print("not built: %s: %s" % (rows[ident].get("symbol", ident), rows[ident]["checked"]), flush=True)
        lifted = [ident for ident in lifted if ident not in skipped]
    else:
        model_cid = {}

    # Structural classes (structure()): one function of each goes through LexLean; the rest take its
    # check and its projected Rust. Its κ is a raw CID of the structure's bytes, kept beside the
    # model's own κ (parts.json), never equated with it.
    import hashlib as _hashlib
    classes, first_of = {}, {}
    for ident in lifted:
        with open(os.path.join(out, ident, "parts.json"), encoding="utf-8") as handle:
            shape = structure(json.load(handle)).encode()
        with open(os.path.join(out, ident, "structure.json"), "wb") as handle:
            handle.write(shape)
        if os.environ.get("KAPPA_BIN"):
            import keep
            kind = keep.kappa("of", os.path.join(out, ident, "structure.json")).stdout.strip()
        else:
            kind = "sha256-" + _hashlib.sha256(shape).hexdigest()
        rows[ident]["structure"] = kind
        classes.setdefault(kind, []).append(ident)
        first_of[ident] = classes[kind][0]
    build = [ident for ident in lifted if first_of[ident] == ident]
    print("structures: %d functions, %d distinct structures, %d checked through another of theirs"
          % (len(lifted), len(build), len(lifted) - len(build)), flush=True)

    import threading as _threading
    known = {}
    if peaks_file() and os.path.isfile(peaks_file()):
        with open(peaks_file(), encoding="utf-8") as handle:
            known = json.load(handle)
    # Free slots, taken all at once under one condition: a heavy project waits until every slot is
    # free and takes them together, so two heavy projects never each hold one and wait forever.
    width = max(1, at_once)
    free = [width]
    turn = _threading.Condition()

    def project(start):
        group = build[start:start + size]
        # Heavy by record: takes every slot, so it runs alone.
        heavy = any(known.get(model_hash(os.path.join(out, ident)), 0) > HEAVY_MB for ident in group)
        taken = width if heavy else 1
        with turn:
            turn.wait_for(lambda: free[0] >= taken)
            free[0] -= taken
        try:
            run_project(start, group)
        finally:
            with turn:
                free[0] += taken
                turn.notify_all()

    def run_project(start, group):
        members, log = [], []
        for ident in group:
            with open(os.path.join(out, ident, "parts.json"), encoding="utf-8") as handle:
                parts = json.load(handle)
            at = lifted.index(ident)
            # The original alone: no defect roots in the project (they are planted in its Rust).
            members.append(("lifted_f%d" % at, "f%dx_root" % at, parts["shared"], renamed(parts["own"], "f%dx_" % at)))
        began = time.time()
        # The project's folders are bundle-N and its halves: watched by their common prefix.
        with Peak(os.path.join(out, "bundle-%d" % (start // size))) as peak:
            got = bundle_or_halves(os.path.join(out, "bundle-%d" % (start // size)), members, log)
        with lock:
            # LexLean's time for the project, shared out evenly: a function's own part is not measured.
            for ident in group:
                rows[ident]["seconds"] = round((time.time() - began) / len(group), 1)
            for ident in group:
                status = got.get("lifted_f%d" % lifted.index(ident), ("", None))[0]
                if status.startswith("LLV7013"):
                    rejected(out, start // size, ident, rows[ident], status, log)
            for ident in group:
                at = lifted.index(ident)
                status, library = got.get("lifted_f%d" % at, ("no answer", None))
                rows[ident]["checked"] = status
                # Into the register: LexLean's own refusal, or a step stopped at a ceiling.
                why = "refused" if re.match(r"LL\w+:", status) else \
                    "ceiling" if ("timed out after" in status or "Killed" in status) else None
                if why and model_cid.get(ident) and os.environ.get("LANE_REFUSED_OUT"):
                    os.makedirs(os.environ["LANE_REFUSED_OUT"], exist_ok=True)
                    with open(os.path.join(os.environ["LANE_REFUSED_OUT"], model_cid[ident] + ".json"), "w", encoding="utf-8") as handle:
                        json.dump({"model": model_cid[ident], "symbol": rows[ident].get("symbol", ident), "verdict": keep.masked(status)[:300],
                                   "why": why, "peak_mb": peak.one, "seconds": int(time.time() - began),
                                   "lexlean": os.environ.get("LEXLEAN_TAG", ""), "lexlean_bin_sha256": binary}, handle)
                # What LexLean projected is kept beside the function; the project's own build is not.
                if library:
                    take(ident, library)
                # The functions of the same structure: its check, and its Rust as their own.
                for other in classes[rows[ident]["structure"]][1:]:
                    rows[other]["checked"] = status
                    rows[other]["checked_as"] = rows[ident].get("symbol", ident)
                    rows[other]["seconds"] = 0
                    if library:
                        take(other, library)
        with open(os.path.join(out, "bundle-%d.log" % (start // size)), "w", encoding="utf-8") as handle:
            handle.write((chr(10) + "=" * 80 + chr(10)).join(log))
        tidy(start, group, began, peak)

    def take(ident, library):
        libraries[ident] = shutil.copy(library, os.path.join(out, ident, "projected.rs"))
        with open(libraries[ident], encoding="utf-8") as handle:
            rust = handle.read()
        with open(os.path.join(out, ident, "parts.json"), "rb") as handle:
            seed = int(hashlib.sha256(handle.read()).hexdigest()[:12], 16)
        changed[ident] = []
        for which, (kind, text) in enumerate(planted(rust, seed)):
            path = os.path.join(out, ident, "projected-defect-%d.rs" % which)
            with open(path, "w", encoding="utf-8", newline=chr(10)) as handle:
                handle.write(text)
            changed[ident].append((kind, path))
        if not changed[ident]:
            rows[ident]["defect"] = "no defect could be planted in the translated Rust"

    def tidy(start, group, began, peak):
        # This project's folders alone: bundle-N and its halves (bundle-Na, bundle-Nab, ...), never
        # bundle-N0 and the like, which may be another project still running beside it.
        base = "bundle-%d" % (start // size)
        mine = [name for name in os.listdir(out) if name.startswith(base) and set(name[len(base):]) <= {"a", "b"}
                and os.path.isdir(os.path.join(out, name))]
        for name in mine:
            # Asked for (LANE_SNAPSHOTS=1): LexLean's snapshot of a project that answered, beside it
            # as <folder>.snapshot.json, taken before its build is cleared.
            if os.environ.get("LANE_SNAPSHOTS") == "1" and os.path.isdir(os.path.join(out, name, ".lexlean")):
                # Its standard output alone (run() mixes in the errors), so the file is LexLean's JSON.
                try:
                    done = subprocess.run(["lexlean", "snapshot"], cwd=os.path.join(out, name), stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, timeout=int(os.environ.get("LANE_STEP_SECONDS") or 2400))
                    if done.returncode == 0:
                        with open(os.path.join(out, name + ".snapshot.json"), "wb") as handle:
                            handle.write(done.stdout)
                except subprocess.TimeoutExpired:
                    pass
            for heavy in [".lake", ".lexlean"] + [n for n in os.listdir(os.path.join(out, name)) if n.startswith("built-")]:
                shutil.rmtree(os.path.join(out, name, heavy), ignore_errors=True)
        # This project's own peak, with its functions' names, so the ones that need most are known.
        for ident in group:
            rows[ident]["project_peak_mb"] = peak.one
        with lock:
            if peak.one:
                for ident in group:
                    # A function's recorded peak: the largest of any project it was in.
                    digest = model_hash(os.path.join(out, ident))
                    known[digest] = max(known.get(digest, 0), peak.one)
            if peak.one > HEAVY_MB:
                HEAVY.append(("bundle-%d" % (start // size), peak.one, [rows[i].get("symbol", i) for i in group]))
        print("bundle %d: %d functions, %d projected, %s, %d s; memory: one process at most %d MB, all of the project's at once %d MB; %s"
              % (start // size, len(group), sum(1 for i in group if i in libraries), sorted({rows[i]["checked"] for i in group}),
                 time.time() - began, peak.one, peak.all, " ".join(rows[i].get("symbol", i) for i in group)), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max(1, at_once)) as pool:
        list(pool.map(project, range(0, len(build), size)))
    if peaks_file():
        with open(peaks_file(), "w", encoding="utf-8") as handle:
            json.dump(known, handle, sort_keys=True)

    def beside(ident):
        row, folder, log = rows[ident], os.path.join(out, ident), []
        began = time.time()
        try:
            library = libraries[ident]
            with open(library, encoding="utf-8") as handle:
                rust = handle.read()
            row["projected_lines"] = len(rust.splitlines())
            # The projected Rust's bytes by hash only (never the text), to compare two compilers.
            import hashlib
            with open(library, "rb") as handle:
                print("projected Rust: %s sha256 %s" % (row.get("symbol", ident), hashlib.sha256(handle.read()).hexdigest()), flush=True)
            row["unsafe_projected"] = rust.count("unsafe") - rust.count("unsafe_code")
            with open(os.path.join(folder, "boundary.rs"), encoding="utf-8") as handle:
                entry = [line for line in handle.read().splitlines() if not line.lstrip().startswith("//")]
            row["entry_lines"] = len(entry)
            row["unsafe_entry"] = sum(line.count("unsafe") for line in entry)
            row["raw_pointers"] = sum(line.count("*const ") + line.count("*mut ") for line in entry)
            code, said = run(["clang", "-O2", "-c", "original.ll", "-o", "original.o", "-Wno-override-module"], cwd=folder)
            log.append(said)
            if code != 0:
                row["differential"] = "the original did not compile alone: " + (said.strip().splitlines() or ["-"])[-1][:160]
                return
            counted, problem = side_by_side(folder, library, "differ", log)
            row["differential"] = problem or "%d compared, %d differ" % counted
            # "every": the function's whole input domain was compared, not a sample of it.
            row["inputs"] = ("every" if "every input compared" in log[-1] else "sampled") if counted else "-"
            if counted and counted[1] > 0:
                first = [line for line in log[-1].splitlines() if line.startswith("first difference")]
                print("differs from its original: %s in %s; %s" % (row["symbol"], row["source"], (first or ["-"])[0][:3000]), file=sys.stderr, flush=True)
            if changed.get(ident):
                row["defect_in"] = "translated Rust"
                row["defect"] = "not caught"
                tried = []
                for kind, other in changed[ident]:
                    counted, problem = side_by_side(folder, other, "differ-defect", log)
                    tried.append("%s: %s" % (kind, problem or "%d of %d differ" % (counted[1], counted[0])))
                    if counted and counted[1] > 0:
                        row["defect"] = "caught: %d of %d differ" % (counted[1], counted[0])
                        row["defect_kind"] = kind
                        shutil.copy(other, os.path.join(folder, "defect_model.rs"))
                        break
                else:
                    row["defect"] = "not caught (planted in the translated Rust; " + "; ".join(tried)[:400] + ")"
            shutil.copy(library, os.path.join(folder, "lifted_model.rs"))
        except Exception as problem:  # a row must say what stopped it, never be dropped
            row["stopped"] = repr(problem)[:300]
        finally:
            row["seconds"] = round(row.get("seconds", 0) + time.time() - began, 1)
            with open(os.path.join(folder, "log.txt"), "w", encoding="utf-8") as handle:
                handle.write((chr(10) + "=" * 80 + chr(10)).join(log))

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(pool.map(beside, [ident for ident in lifted if ident in libraries]))
    for ident, row in rows.items():
        with open(os.path.join(out, ident, "row.json"), "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=1)
    return rows


def measure(entries, out, sizes=(1, 16, 64, 128, 256, 512)):
    """How LexLean's time grows with the roots of one project, and where the time goes: the same
    lifted functions, repeated under other prefixes, as projects of growing size. It stops at the
    bend, where a root costs half as much again as at the best size. Prints a table; decides nothing."""
    import time
    out = os.path.abspath(out)
    parts = []
    for module, symbol, ident in entries:
        folder = os.path.join(out, ident)
        if lift.lift(module, symbol, folder)["lift"] == "lifted":
            with open(os.path.join(folder, "parts.json"), encoding="utf-8") as handle:
                parts.append(json.load(handle))
    steps = ["lock", "check", "production targets", "production build", "production verify-artifact"]
    print("| Roots in one project | Seconds | Seconds a root | " + " | ".join("`" + step + "`" for step in steps) + " | Times a step ran | Projected |")
    print("|---|---|---|" + "---|" * len(steps) + "---|---|")
    best = None
    for size in sizes:
        members = [("lifted_m%d" % at, "m%dx_root" % at, parts[at % len(parts)]["shared"],
                    renamed(parts[at % len(parts)]["own"], "m%dx_" % at)) for at in range(size)]
        SPENT.clear()
        log, start = [], time.time()
        got = project_bundle(os.path.join(out, "measure-%d" % size), members, log)
        spent = time.time() - start
        done = sum(1 for _, library in got.values() if library)
        other = sorted(set(SPENT) - set(steps))
        print("| %d | %.0f | %.1f | %s | %d | %d |" % (size, spent, spent / size, " | ".join("%.0f" % SPENT.get(step, 0) for step in steps), len(log), done)
              + (" other steps: " + ", ".join("%s %.0f" % (step, SPENT[step]) for step in other) if other else ""), flush=True)
        shutil.rmtree(os.path.join(out, "measure-%d" % size), ignore_errors=True)
        if done != size:
            print(NL + "not all projected at %d roots: " % size + sorted({status for status, _ in got.values()})[0][:300], flush=True)
            break
        if best is not None and spent / size > 1.5 * best:
            print(NL + "the bend: at %d roots a root costs %.1f s, against %.1f s at the best size before it." % (size, spent / size, best), flush=True)
            break
        best = spent / size if best is None else min(best, spent / size)
    print(NL + "- The step columns are seconds inside each LexLean command, summed where a step ran more than once (the axiom lists are settled by running it again).")
    print("- These are the lane's own test functions, not kernel code; roots do not call each other.")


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
        how = r["lift"] if r["lift"] in ("lifted", "in the register", "empty") else "refused: " + ", ".join(f"{cause} ({count})" for cause, count in r["causes"].items())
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
    elif len(argv) in (4, 5) and argv[1] == "many":
        # LIST: a line a function, "MODULE.ll SYMBOL FOLDER".
        with open(argv[2], encoding="utf-8") as handle:
            entries = [tuple(line.split()) for line in handle if line.strip()]
        many(entries, argv[3], int(argv[4]) if len(argv) == 5 else 40, os.cpu_count() or 2)
    elif len(argv) == 4 and argv[1] == "measure":
        with open(argv[2], encoding="utf-8") as handle:
            measure([tuple(line.split()) for line in handle if line.strip()], argv[3])
    elif len(argv) >= 3 and argv[1] == "table":
        table(argv[2:])
    else:
        sys.exit("usage: lane.py one MODULE.ll SYMBOL OUT | many LIST OUT [BUNDLE SIZE] | table ROW.json...")


if __name__ == "__main__":
    main(sys.argv)
