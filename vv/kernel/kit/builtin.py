#!/usr/bin/env python3
"""The lane's functions that are built into the kernel itself (vmlinux), not into a module.

    builtin.py names QUEUE                         the batches of a queue, as JSON
    builtin.py batch QUEUE NAME TREE WORK REGISTER lift each function of a batch from the kept build
                                                   tree, and link the kernel again with the lifted
                                                   objects in place of the originals
    builtin.py places WORK LEG KERNEL              where a leg's kernel has each function: the
                                                   options the lockstep harness is given
    builtin.py verdict WORK RUNS                   hold the recorded calls of the model's kernel
                                                   to those of the shipped kernel

A batch is functions by name, each with the source file that defines it. The kernel is linked
three ways:
    shipped    the oracle's own vmlinux, untouched: a global function that is not folded into
               its callers is in it as the kernel built it
    model      each function's definition taken out of its source, its declaration left, and
               the object built from its lifted model linked into vmlinux in its place
    defect     as model, with one constant of one model changed
The lane (vv/kernel/lift) is read as a library; nothing of it is copied or changed here.

Everything written under WORK except rows/ and batch.json is derived from kernel source and
stays in the job."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lift"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "translate"))  # the translator, for the third column
import kernel  # noqa: E402
import step_store as kstore  # noqa: E402  (not the lane's kstore.py, which has its own calls)
import lane  # noqa: E402
import lift  # noqa: E402
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

NL = chr(10)

# Each function through the lane has the track's limit, 40 minutes, for all its steps together
# (LANE_FUNCTION_SECONDS). The lane's own run already stops one step at LANE_STEP_SECONDS; this
# gives every command a function runs only what is left of its time, so one function that does
# not finish is left out with its cause and the others go on.
FUNCTION_SECONDS = int(os.environ.get("LANE_FUNCTION_SECONDS") or 2400)
_deadline = threading.local()
_lane_run = lane.run


def _run_within(argv, cwd=None, limit=3600):
    until = getattr(_deadline, "until", None)
    if until is not None:
        left = until - time.time()
        if left <= 0:
            return lane.TIMED_OUT, "timed out: the function's %d seconds were spent: no claim" % FUNCTION_SECONDS
        limit = max(1, min(limit, int(left)))
    code, said = _lane_run(argv, cwd=cwd, limit=limit)
    if code == lane.TIMED_OUT and cwd:
        # A stopped lexlean can leave its lean children running; they work in this folder.
        stop_left_in(os.path.abspath(cwd))
    return code, said


def stop_left_in(folder):
    """Kill every process whose command line names a path in folder (no procps in the image)."""
    mark = (folder.rstrip("/") + "/").encode()
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as handle:
                line = handle.read()
            if mark in line:
                os.kill(int(pid), 9)
        except (OSError, ProcessLookupError):
            pass


lane.run = _run_within


# ---------------------------------------------------------------------------------------------
# A function Kernel units already certified is not certified again. Its verdict comes only from
# its row on results/kernel-rows (a CI run's own result, loaded by keep.py into CERTIFIED_ROWS as
# <address>.json); its projected files come from the κ store under step "certify", each read
# checked against its κ, from the runner's own store first, then from CERTIFIED_STORES (κ stores
# of the same layout restored from GitHub's cache), and are kept in the runner's store. This run
# then runs the side-by-side test and the planted defect again itself. Any miss, any mismatch,
# any failure: the function goes through the whole lane.

CERTIFIED_ROWS = os.environ.get("CERTIFIED_ROWS") or ""
CERTIFIED_STORES = [p for p in (os.environ.get("CERTIFIED_STORES") or "").split(":") if p]
LANE_TOOLS = os.environ.get("LANE_TOOLS") or ""


def model_address(out):
    """The results branch's address of a lifted function, as Kernel units make it (keep.py): the
    code key (every tool by version, the .config's sha256, the lifter's and lane's whole text)
    and the model, the side-by-side program and the original IR."""
    import keep
    code = os.environ.get("LANE_CODE") or keep.code(os.path.join(os.path.dirname(HERE), "lift"))
    return keep.verdict_address(out, code)


def certify_key_of(out):
    """Step "certify" as kernel.py keys it: the three files the verdict rests on, under LANE_TOOLS,
    "lane:<code key>"."""
    return kstore.step_key("certify", {role: kstore.b3_file(os.path.join(out, part)) for role, part in
                                       (("model", "parts.json"), ("entry", "differ.rs"), ("original", "original.ll"))}, LANE_TOOLS)


def certified_files(key, out):
    """The certified files into out/certified/, from the runner's store or a restored one."""
    here = os.path.join(out, "certified")
    os.makedirs(here, exist_ok=True)
    shapes = ({"projected": "lifted_model.rs", "defect": "defect_model.rs", "boundary": "boundary.rs"},
              {"projected": "lifted_model.rs", "boundary": "boundary.rs"})
    for root in [kstore.ROOT] + CERTIFIED_STORES:
        for shape in shapes:
            files = {role: os.path.join(here, name) for role, name in shape.items()}
            if kstore.recall(key, files, root=root):
                if root != kstore.ROOT:
                    kstore.settle(key, files)  # a copy kept on this runner
                kstore.counted("certify", True)
                return files
    kstore.counted("certify", False)
    return None


def reused(module, symbol, out, known):
    """A row like lane.one's for a function certified elsewhere, or None for the whole lane."""
    if not (CERTIFIED_ROWS and LANE_TOOLS and kstore.ON):
        return None
    row = lift.lift(module, symbol, out)
    if row.get("lift") != "lifted":
        return None
    address = model_address(out)
    path = os.path.join(CERTIFIED_ROWS, address + ".json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        earlier = json.load(handle)
    # Certified: kernel-checked, every compared call alike, and a planted defect caught. A row with
    # no defect planted ("no constant to change") is not certified and goes through the lane.
    if (earlier.get("checked") != "kernel-checked" or not re.fullmatch(r"\d+ compared, 0 differ", str(earlier.get("differential", "")))
            or not str(earlier.get("defect", "")).startswith("caught")):
        return None
    files = certified_files(certify_key_of(out), out)
    if not files:
        return None
    with open(files["boundary"], "rb") as a_, open(os.path.join(out, "boundary.rs"), "rb") as b_:
        if a_.read() != b_.read():
            return None  # the lift here made another entry than the certified one
    if "defect" not in files:
        return None  # certified means a planted defect caught; without its defect it cannot be caught here
    if not recheck(out, files, row, earlier):
        return None
    row["certified_by"] = "results/kernel-rows " + address
    print(f"{symbol}: certified by its row, checked here again: {row['differential']}, defect {row['defect']}", flush=True)
    return row


def first_error(said):
    """rustc ends with "aborting due to N previous errors": its first error line and where (the
    error's own line only, never the quoted code under it). Masked when rows leave the run."""
    lines = said.splitlines()
    for at, line in enumerate(lines):
        if line.startswith("error") and "aborting due to" not in line:
            where = [l.strip() for l in lines[at + 1:at + 4] if l.strip().startswith("-->")]
            return "; first error: " + " ".join([line.strip()] + where)[:300]
    return ""


def recheck(out, files, row, earlier):
    """The checked model's files ({"projected", "defect"?}) beside this function's own compiled
    original, side by side, and the planted defect: this run's own check. True when it agrees."""
    # Absolute: lane.side_by_side runs rustc inside OUT and names its output OUT/<name>, so a
    # relative OUT doubles (run 48737575414: "couldn't create a temp dir" at work/f/work/f).
    out = os.path.abspath(out)
    code, said = lane.run(["clang", "-O2", "-c", "original.ll", "-o", "original.o", "-Wno-override-module"], cwd=out)
    if code != 0:
        errors = [line for line in said.splitlines() if "error" in line] or said.strip().splitlines()[-1:]
        row["not_reused"] = "the original did not compile here: " + masked(errors[0] if errors else "-")[:200]
        return False
    log = []
    counted, problem = lane.side_by_side(out, files["projected"], "differ", log)
    if problem or not counted or counted[1] != 0:
        row["not_reused"] = "beside the original here: " + (problem or ("%d compared, %d differ" % counted if counted else "nothing compared"))[:200] \
            + (first_error(log[-1]) if problem and log else "")
        return False
    row.update({"checked": "kernel-checked", "differential": "%d compared, 0 differ" % counted[0], "defect": "not caught",
                "lockstep": "not run", "inputs": earlier.get("inputs", "-")})
    for count in ("projected_lines", "unsafe_projected", "entry_lines", "unsafe_entry", "raw_pointers"):
        if count in earlier:
            row[count] = earlier[count]
    if files.get("defect"):
        flawed, problem = lane.side_by_side(out, files["defect"], "differ-defect", log)
        if flawed and flawed[1] > 0:
            row["defect"] = "caught: %d of %d differ" % (flawed[1], flawed[0])
            if os.path.abspath(files["defect"]) != os.path.abspath(os.path.join(out, "defect_model.rs")):
                shutil.copy(files["defect"], os.path.join(out, "defect_model.rs"))
    if not row["defect"].startswith("caught"):
        row["not_reused"] = "the planted defect was not caught here"
        return False  # the planted defect must be caught here too
    if os.path.abspath(files["projected"]) != os.path.abspath(os.path.join(out, "lifted_model.rs")):
        shutil.copy(files["projected"], os.path.join(out, "lifted_model.rs"))
    with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as handle:
        handle.write(("\n" + "=" * 80 + "\n").join(log))
    return True


def planted():
    """The planted test of reuse: the certify key and the row's address must change with every
    input a verdict depends on (each of keep.TOOLS, the lifter's and lane's text, and the three
    files), so that one changed input means the function is checked again."""
    import tempfile
    import keep
    lift_dir = os.path.join(os.path.dirname(HERE), "lift")
    base = {name: "value-of-" + name for name in keep.TOOLS}
    scratch = tempfile.mkdtemp()
    out, code_dir = os.path.join(scratch, "out"), os.path.join(scratch, "lift")
    os.makedirs(out)
    os.makedirs(code_dir)
    for part in ("lift.py", "lane.py"):
        shutil.copy(os.path.join(lift_dir, part), code_dir)
    for part in ("parts.json", "differ.rs", "original.ll"):
        with open(os.path.join(out, part), "w") as handle:
            handle.write(part + " as lifted\n")

    def key_and_address(env):
        global LANE_TOOLS
        os.environ.update(env)
        os.environ["LANE_CODE"] = keep.code(code_dir)
        LANE_TOOLS = "lane:" + os.environ["LANE_CODE"]
        return certify_key_of(out), model_address(out)

    def changing(path, name):
        with open(path, "rb") as handle:
            kept = handle.read()
        with open(path, "ab") as handle:
            handle.write(b"\n# changed\n")
        changed.append((name, key_and_address(base)))
        with open(path, "wb") as handle:
            handle.write(kept)

    first = key_and_address(base)
    assert first == key_and_address(dict(base)), "the key is not stable"
    changed = [(name, key_and_address(dict(base, **{name: base[name] + "x"}))) for name in keep.TOOLS]
    key_and_address(base)
    for part in ("lift.py", "lane.py"):
        changing(os.path.join(code_dir, part), part)
    for part in ("parts.json", "differ.rs", "original.ll"):
        changing(os.path.join(out, part), part)
    assert key_and_address(base) == first, "the inputs were not put back"
    for name, (key, address) in changed:
        assert key != first[0], "changing %s did not change the certify key" % name
        assert address != first[1], "changing %s did not change the row's address" % name
    # With a store that gives back anything, only the key decides what is found.
    real = kstore.recall
    kstore.recall = lambda key, files, root=None: key == first[0]
    try:
        assert certified_files(first[0], out), "the unchanged key was not found"
        for name, (key, _) in changed:
            assert not certified_files(key, out), "changing %s still found the certified files" % name
    finally:
        kstore.recall = real
        shutil.rmtree(scratch)
        os.environ.pop("LANE_CODE", None)
    print("planted: each of %d inputs changed means the function is checked again" % len(changed))


def model_kappa(out):
    """The κ of the model LexLean checks (parts.json): two functions with the same model get the
    same check. The lifter names every function's code `original`, so a body repeated under
    another name gives the same model."""
    path = os.path.join(out, "parts.json")
    return kstore.b3_file(path) if os.path.isfile(path) else None


def lane_part(waiting, modules, work, known, take, full, rows):
    """The lane's part of a batch; rows filled in place. Returns how many passed in all.

    First the functions Kernel units certified (reused, checked again here). Then every other
    function is lifted (seconds), and only one function a distinct model goes through LexLean:
    the rest take its projected files and run their own side-by-side test and planted defect
    here ("same model as X"). The distinct models go in bundles of LANE_BUNDLE through one
    LexLean project each (lane.through, Kernel units' own path: Lean's start and imports paid
    once a bundle, each function's planted defects as further roots of the same project), and
    any that a bundle could not finish in its 40 minutes go one by one. take is honoured
    between bundles."""
    width = int(os.environ.get("KERNEL_JOBS") or 0) or 4
    size = int(os.environ.get("LANE_BUNDLE") or 0) or 40
    passed = lambda row: (row["lift"] == "lifted" and row.get("checked") == "kernel-checked"
                          and re.fullmatch(r"\d+ compared, 0 differ", row.get("differential", "")))

    def settle_row(source, symbol, bytes_, row, how):
        nonlocal full
        row["original_bytes"] = bytes_
        row["lane_path"] = how
        row.update({"source": source, "module": "vmlinux", "form": FORM})
        rows[symbol] = row
        full += 1 if passed(row) else 0
        print(f"{symbol}: {row['lift']} {row.get('checked', '-')} {row.get('differential', '-')} {row['causes'] or ''} ({how})", flush=True)

    def try_reuse(w):
        _deadline.until = time.time() + FUNCTION_SECONDS
        try:
            return reused(modules[w[0]], w[1], os.path.join(work, w[1]), known)
        except Exception as problem:  # reuse is only a shortcut
            print(f"{w[1]}: reuse not possible ({problem!r:.200})", flush=True)
            return None
        finally:
            _deadline.until = None

    began = time.time()
    with ThreadPoolExecutor(max_workers=width) as pool:
        found = list(pool.map(try_reuse, waiting))
    rest = []
    for w, row in zip(waiting, found):
        if row is None:
            rest.append(w)
        else:
            settle_row(*w, row, "reused")
    print(f"reused: {len(waiting) - len(rest)} of {len(waiting)} in {time.time() - began:.0f} s", flush=True)

    # Every other function lifted, and grouped by its model's κ.
    began = time.time()
    lane_rows, first_of, copies = {}, {}, {}
    for source, symbol, _ in rest:
        out = os.path.join(work, symbol)
        if os.path.isdir(out):
            shutil.rmtree(out)
        row = lift.lift(modules[source], symbol, out)
        row.update({"checked": "not run", "differential": "not run", "defect": "not run", "lockstep": "not run",
                    "source": source})
        lane_rows[symbol] = row
        if row["lift"] == "lifted":
            kappa = model_kappa(out)
            if kappa in first_of:
                copies.setdefault(first_of[kappa], []).append(symbol)
            else:
                first_of[kappa] = symbol
    distinct = [w for w in rest if w[1] in first_of.values()]
    same = sum(len(v) for v in copies.values())
    print(f"lifted: {len(first_of) + same} of {len(rest)} in {time.time() - began:.0f} s; "
          f"{len(first_of)} distinct models, {same} functions repeat one of them", flush=True)
    for w in rest:
        if lane_rows[w[1]]["lift"] != "lifted":
            settle_row(*w, lane_rows[w[1]], "lift")
    by_symbol = {w[1]: w for w in rest}

    def from_first(symbol, first):
        """A function whose model is the first's: the first's projected files, checked here."""
        out, there = os.path.join(work, symbol), os.path.join(work, first)
        row = dict(lane_rows[symbol])
        files = {"projected": os.path.join(there, "lifted_model.rs")}
        if os.path.isfile(os.path.join(there, "defect_model.rs")):
            files["defect"] = os.path.join(there, "defect_model.rs")
        try:
            agreed = passed(rows[first]) and recheck(out, files, row, rows[first])
        except Exception as problem:  # a row must say what stopped it, never be dropped
            agreed, row["stopped"] = False, repr(problem)[:300]
        if agreed:
            row["checked"] = rows[first]["checked"]
            row["same_model_as"] = first
            return row, "same model as " + first
        if not passed(rows[first]):
            # The same model gets the same answer from LexLean: the first's, said for this one.
            row.update({"checked": rows[first].get("checked", "-"), "differential": "not run",
                        "same_model_as": first})
            return row, "same model as " + first
        print(f"{symbol}: same model as {first}, but not taken: {row.get('stopped') or row.get('not_reused') or 'no reason given'}", flush=True)
        return None, None

    def after_bundle(at, group):
        """A bundle's functions settled: those over its limit one by one, then its repeats."""
        again = [w for w in group if str(lane_rows[w[1]].get("checked", "")).startswith("timed out")]
        for w in group:
            if w not in again:
                settle_row(*w, lane_rows[w[1]], "bundle")
        if again:
            print(f"bundle at {at}: {len(again)} over its limit, now one by one", flush=True)
            with ThreadPoolExecutor(max_workers=width) as pool:
                for w, row in zip(again, pool.map(lambda w: lane_one_within(modules[w[0]], w[1], os.path.join(work, w[1]), known), again)):
                    settle_row(*w, row, "alone")
        # The functions that repeat a model of this bundle, each checked here against its own original.
        pairs = [(c, w[1]) for w in group for c in copies.get(w[1], [])]
        if pairs:
            with ThreadPoolExecutor(max_workers=width) as pool:
                done = list(pool.map(lambda pair: from_first(*pair), pairs))
            hits = 0
            for (symbol, first), (row, how) in zip(pairs, done):
                if row is None:
                    _deadline.until = None
                    row, how = lane_one_within(modules[by_symbol[symbol][0]], symbol, os.path.join(work, symbol), known), "alone"
                else:
                    hits += 1
                settle_row(*by_symbol[symbol], row, how)
            kstore.COUNTS.setdefault("same-model", [0, 0])
            kstore.COUNTS["same-model"][0] += hits
            kstore.COUNTS["same-model"][1] += len(pairs) - hits

    # Bundles run AT_ONCE at a time: LexLean's production build of one bundle uses one processor.
    # Each runs in a folder of its own (lane.through names its bundle bundle-0), whose entries
    # link to the functions' own folders, so every result lands where it does for one bundle.
    # "auto": one bundle per two processors (a production build uses one); memory then decides
    # how many of those fit (the waves below), from each bundle's measured peak.
    asked = os.environ.get("LANE_BUNDLES_AT_ONCE") or "1"
    at_once = max(1, (os.cpu_count() or 2) // 2 if asked == "auto" else int(asked))

    def one_bundle(at, group):
        began = time.time()
        place = os.path.join(work, "bundles-%d" % at)
        if os.path.isdir(place):
            shutil.rmtree(place)
        os.makedirs(place)
        lifted = [w[1] for w in group]
        for symbol in lifted:
            os.symlink(os.path.join(os.path.abspath(work), symbol), os.path.join(place, symbol))
        for number, symbol in enumerate(lifted):
            BUNDLE_OF[symbol] = ("f%dx_root" % number, place)  # where lane.through roots it
        spent_before = dict(lane.SPENT)
        # The bundle, its halves and its side-by-side tests under one 40-minute limit, and never
        # past the job's own end less 15 minutes.
        _deadline.until = time.time() + min(FUNCTION_SECONDS, max(60, job_time_left()))
        try:
            lane.through({s: lane_rows[s] for s in lifted}, lifted, place, size, width)
        except Exception as problem:  # a bundle that breaks sends its functions one by one
            print(f"bundle at {at}: stopped ({problem!r:.200}); its functions one by one", flush=True)
            for symbol in lifted:
                lane_rows[symbol]["checked"] = "timed out: the bundle stopped"
        finally:
            _deadline.until = None
        spent = {step: round(lane.SPENT.get(step, 0) - spent_before.get(step, 0)) for step in lane.SPENT}
        alone = "" if at_once == 1 else f" ({at_once} bundles at once: the steps' seconds are shared among them)"
        print(f"bundle at {at}: {len(group)} distinct models, {time.time() - began:.0f} s, "
              f"{(time.time() - began) / max(1, len(group)):.0f} s a model; LexLean seconds by step: {spent}{alone}", flush=True)

    groups = [(at, distinct[at:at + size]) for at in range(0, len(distinct), size)]
    # Waves by memory as well as by count: at most AT_ONCE bundles, and together within what this
    # job may use. A bundle's need is its members' largest recorded peak; one over LANE_HEAVY_MB,
    # or over the whole budget, runs alone (Kernel units' rule, here across this job's threads).
    budget, heavy_mb = memory_budget_mib(), int(os.environ.get("LANE_HEAVY_MB") or 7000)
    peaks = known_peaks()
    unknown = int(os.environ.get("LANE_PROJECT_PEAK_MIB") or 2500)

    def need(group):
        return max([peaks.get(model_of(os.path.join(work, w[1])), unknown) for w in group] or [unknown])

    waves, current, used = [], [], 0
    for at, group in groups:
        want = need(group)
        alone_ = want > heavy_mb or want > budget
        if current and (alone_ or len(current) >= at_once or used + want > budget):
            waves.append(current)
            current, used = [], 0
        current.append((at, group))
        used += want
        if alone_:
            print(f"bundle at {at}: needs {want} MiB ({'recorded' if want != unknown else 'no peak recorded'}), "
                  f"over {'the heavy line' if want > heavy_mb else 'what this job may use'}: it runs alone", flush=True)
            waves.append(current)
            current, used = [], 0
    if current:
        waves.append(current)
    print(f"bundles: {len(groups)} in {len(waves)} waves; memory for them {budget} MiB, "
          f"at most {at_once} at once, a bundle with no recorded peak counted as {unknown} MiB", flush=True)
    for wave in waves:
        late = job_time_left() <= 0
        if full >= take or late:
            for _, group in [g for w in waves[waves.index(wave):] for g in w]:
                for source, symbol, _ in group:
                    for name in [symbol] + copies.get(symbol, []):
                        # The batch has as many functions as it asked for, or the job's time is up:
                        # the rest are not put through, and their rows say which.
                        rows[name] = {"symbol": name, "key": None, "lift": "not tried",
                                      "causes": {"the-jobs-time-ran-out" if late else "the-batch-is-full": 1},
                                      "source": by_symbol[name][0], "module": "vmlinux", "form": FORM}
            if late:
                print("the job's time is nearly up: the bundles left are not started, and the rows made are kept", flush=True)
            break
        began = time.time()
        with ThreadPoolExecutor(max_workers=len(wave)) as pool:
            list(pool.map(lambda pair: one_bundle(*pair), wave))
        if len(wave) > 1:
            n = sum(len(g) for _, g in wave)
            print(f"bundles at {', '.join(str(a) for a, _ in wave)} at once: {n} distinct models, "
                  f"{time.time() - began:.0f} s, {(time.time() - began) / max(1, n):.0f} s a model", flush=True)
        for at, group in wave:
            after_bundle(at, group)  # settle_row counts what passed into full
    return full


def memory_budget_mib():
    """What this job's LexLean projects may use: the smaller of the container's limit and the
    memory the machine has free, less 1 GiB for the rest of the job. Read, never assumed."""
    found = []
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as handle:
                text = handle.read().strip()
            if text.isdigit() and int(text) < 1 << 60:
                found.append(int(text) // 1048576)
        except OSError:
            pass
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    found.append(int(line.split()[1]) // 1024)
    except OSError:
        pass
    return max(1024, (min(found) if found else 6144) - 1024)


def model_of(folder):
    """A lifted function's model, as Kernel units' lane keys its recorded peak (parts.json's sha256)."""
    try:
        with open(os.path.join(folder, "parts.json"), "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


def known_peaks():
    """The projects' recorded peaks, MiB by model, from the project store (lane.peaks_file)."""
    path = lane.peaks_file() if hasattr(lane, "peaks_file") else None
    if not path:
        roots = [r for r in os.environ.get("LANE_PROJECT_ROOTS", "").split(":") if r and os.path.isdir(r)]
        path = os.path.join(roots[0], "peaks.json") if roots else None
    try:
        with open(path, encoding="utf-8") as handle:
            return {k: int(v) for k, v in json.load(handle).items() if isinstance(v, (int, float))}
    except (OSError, TypeError, ValueError):
        return {}


def job_time_left():
    """Seconds until 15 minutes before the job's limit (JOB_STARTED, JOB_MINUTES); unbounded unset."""
    if not os.environ.get("JOB_STARTED") or not os.environ.get("JOB_MINUTES"):
        return float("inf")
    return int(os.environ["JOB_STARTED"]) + (int(os.environ["JOB_MINUTES"]) - 15) * 60 - time.time()


def lane_one_within(module, symbol, out, known):
    """lane.one under the function's deadline; a function that ran out says so in its causes."""
    if job_time_left() <= 0:
        return {"symbol": symbol, "key": None, "lift": "not tried", "causes": {"the-jobs-time-ran-out": 1}}
    _deadline.until = time.time() + min(FUNCTION_SECONDS, max(60, job_time_left()))
    started = time.time()
    try:
        try:
            row = reused(module, symbol, out, known)
        except Exception as problem:  # reuse is only a shortcut: any failure takes the whole lane
            print(f"{symbol}: reuse not possible ({problem!r:.200}); the whole lane", flush=True)
            row = None
        if row is None:
            if os.path.isdir(out):
                shutil.rmtree(out)
            row = lane.one(module, symbol, out, known)
    except Exception as problem:  # a row must say what stopped it, never be dropped
        row = {"symbol": symbol, "key": None, "lift": "refused", "causes": {}, "stopped": repr(problem)[:300]}
    finally:
        _deadline.until = None
    spent = time.time() - started
    row["lane_seconds"] = round(spent)
    if spent >= FUNCTION_SECONDS - 1:
        row.setdefault("causes", {})["over-the-%d-minute-limit" % (FUNCTION_SECONDS // 60)] = 1
        print(f"{symbol}: left out, over the {FUNCTION_SECONDS // 60}-minute limit "
              f"(checked: {row.get('checked', '-')}, defect: {row.get('defect', '-')})", flush=True)
    return row
TAB = chr(9)
# Where the lifted objects are linked from: one folder, so that they sit side by side in the
# kernel and one stretch of addresses holds them all.
HOME = "lib"
FORM = "out-of-line: compared with the kernel's own code for the function, kept out of its callers"


def queue_of(path):
    with open(path, "rb") as handle:
        return tomllib.load(handle).get("batch", [])


def hand_part(project, work, unit):
    """Hand models translated, as one object: (object, its Rust, the entries, rows by symbol).
    The project is checked by the released LexLean, lowered, and translated in this job."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(here, "translate"))
    import translate
    with open(os.path.join(project, "entries.json"), encoding="utf-8") as handle:
        entries = json.load(handle)["entries"]
    print(kernel.sh(["lexlean", "check"], cwd=project).strip()[-400:], flush=True)
    declared = lexlean_ids(project)
    snapshot = json.loads(subprocess.run(["lexlean", "snapshot"], cwd=project, stdout=subprocess.PIPE, check=True).stdout)
    with open(os.path.join(work, unit + "-snapshot.json"), "w", encoding="utf-8") as handle:
        json.dump(snapshot, handle)
    with open(os.path.join(here, "translate", "memory.json"), encoding="utf-8") as handle:
        memory = json.load(handle)
    text, report = translate.rust(snapshot, memory, entries, [])
    refused = [row for row in report if not row["translated"]]
    if refused:
        raise RuntimeError("the translator refused: " + json.dumps(refused))
    build = os.path.join(work, unit)
    os.makedirs(build, exist_ok=True)
    with open(os.path.join(build, "translated.rs"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(text)
    rustc = os.path.join(os.environ.get("HOME", ""), ".cargo", "bin", "rustc")
    kernel.sh([rustc, "--edition", "2021", "--crate-type", "lib", "--crate-name", unit, "--emit", "obj",
               "--target", "x86_64-unknown-none", "-C", "opt-level=3", "-C", "codegen-units=1", "-C", "panic=abort",
               "-C", "relocation-model=static", "-C", "code-model=kernel", "-C", "debuginfo=0", "-A", "warnings", "--remap-path-prefix=" + os.path.dirname(os.path.abspath(work)) + "=.",
               "translated.rs", "-o", "translated.o"], cwd=build)
    undefined = kernel.sh(["llvm-nm", "-u", "translated.o"], cwd=build).strip()
    if undefined:
        raise RuntimeError("the object asks the kernel for: " + undefined.replace(NL, " ")[:200])
    kernel.sh(["llvm-objcopy"] + ["--keep-global-symbol=" + e["symbol"] for e in entries] + ["translated.o"], cwd=build)
    rows = {}
    for entry, row in zip(entries, report):
        rows[entry["symbol"]] = {"symbol": entry["symbol"], "key": None, "lift": "translated", "causes": {}, "source": entry["source"],
                                 "module": "vmlinux", "form": TRANSLATED_FORM, "model": entry["definition"], "model_id": row["id"],
                                 "lexlean_id": declared.get(entry["definition"], "not read"), "part": "translated (hand model)"}
    return os.path.join(build, "translated.o"), os.path.join(build, "translated.rs"), entries, rows


def body_lines(text, symbol):
    """The lines of a function's body in its source, braces excluded."""
    _, found = kernel.heads(text)
    if symbol not in found:
        return 0
    _, brace, end = found[symbol]
    return max(0, end - brace - 1)


def pool_env(extra=None):
    """The environment for a lifter run here: its process pools as wide as KERNEL_JOBS where set
    (Python 3.13 takes os.cpu_count() from PYTHON_CPU_COUNT), else the processor count."""
    env = dict(os.environ, **(extra or {}))
    if os.environ.get("KERNEL_JOBS"):
        env["PYTHON_CPU_COUNT"] = os.environ["KERNEL_JOBS"]
    return env


def kit_certified(spec, tree, work):
    """The kernel-units session's certified functions, made again in this job: its lane at a
    pinned commit runs `kernel.py tested` over a `PATH COUNT` list of files, and a row counts
    when LexLean checked its model and its projection agreed with the compiled original.
    Returns [(source, symbol, folder in work, shape)] and rows; nothing here leaves the run."""
    import importlib.util
    commit, lists = spec["commit"], spec["lists"]
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    # Absolute: git runs in the checkout, so a relative path would land the worktree inside it
    # (run 48673097936: files-b.txt "not found" in work/kit-lane, made at repo/work/kit-lane).
    kit = os.path.abspath(os.path.join(work, "kit-lane"))
    if not os.path.isdir(kit):
        kernel.sh(["git", "fetch", "--depth", "1", "origin", commit], cwd=repo)
        kernel.sh(["git", "worktree", "add", "--detach", kit, commit], cwd=repo)
    files = os.path.join(work, "kit-files.txt")
    with open(files, "w", encoding="utf-8", newline=NL) as handle:
        for name in lists:
            with open(os.path.join(kit, "vv", "kernel", "lift", name), encoding="utf-8") as listed:
                handle.write(listed.read().rstrip(NL) + NL)
    out = os.path.join(work, "kit-tested")
    env = pool_env({"LIFT_FILES": files})
    started = time.time()
    said = subprocess.run([sys.executable, os.path.join(kit, "vv", "kernel", "lift", "kernel.py"), "tested", os.path.abspath(tree), out, "40", "0"],
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("the kit's lane at %s: exit %d after %d s" % (commit[:8], said.returncode, time.time() - started), flush=True)
    print(NL.join(line for line in said.stdout.splitlines() if line.startswith(("**", "- ", "bundle", "###")))[-3000:], flush=True)
    spec_ = importlib.util.spec_from_file_location("kit_lift", os.path.join(kit, "vv", "kernel", "lift", "lift.py"))
    kit_lift = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(kit_lift)
    taken, rows = [], {}
    with open(os.path.join(out, "tested.tsv"), encoding="utf-8") as handle:
        head = handle.readline().rstrip(NL).split(TAB)
        for line in handle:
            r = dict(zip(head, line.rstrip(NL).split(TAB)))
            if r.get("in") != "vmlinux" or r.get("checked") != "kernel-checked" or not re.fullmatch(r"\d+ compared, 0 differ", r.get("side by side", "")):
                continue
            body = r.get("body", "-")
            folder = os.path.join(out, "work", body.split(":")[1][:24]) if ":" in body else ""
            if not os.path.isfile(os.path.join(folder, "projected.rs")):
                continue
            symbol = r["symbol"]
            mine = os.path.join(work, symbol)
            os.makedirs(mine, exist_ok=True)
            with open(os.path.join(folder, "row.json"), encoding="utf-8") as kept:
                first = json.load(kept)["symbol"]
            with open(os.path.join(folder, "boundary.rs"), encoding="utf-8") as kept:
                entry = kept.read()
            # A body shared by several names: the entry is the same code under this name.
            entry = entry.replace("extern \"C\" fn %s(" % first, "extern \"C\" fn %s(" % symbol)
            with open(os.path.join(mine, "boundary.rs"), "w", encoding="utf-8", newline=NL) as kept:
                kept.write(entry)
            shutil.copy(os.path.join(folder, "projected.rs"), os.path.join(mine, "lifted_model.rs"))
            with open(os.path.join(folder, "original.ll"), encoding="utf-8", errors="replace") as kept:
                lifted = kit_lift.Lift(kit_lift.Function(kit_lift.Module(kept.read()), "original"))
            lifted.check()
            extent = {}
            for _, kind, param, offset, width in lifted.inputs:
                if kind == "load":
                    extent[param] = max(extent.get(param, 0), offset + width // 8)
            for which, param, offset, width, _ in lifted.outputs:
                if which == "store":
                    extent[param] = max(extent.get(param, 0), offset + width // 8)
            shape_ = {"scalars": [[n, int(p["type"][1:])] for n, p in enumerate(lifted.f.params) if p["type"] != "ptr"],
                      "watched": [[param, size] for param, size in sorted(extent.items())],
                      "result": 0 if lifted.f.result == "void" else int(lifted.f.result[1:])}
            taken.append((r["source"], symbol, shape_))
            rows[symbol] = {"symbol": symbol, "key": r.get("key"), "lift": "lifted", "checked": "kernel-checked",
                            "differential": r["side by side"], "defect": r.get("planted defect", "-"), "causes": {},
                            "source": r["source"], "module": "vmlinux", "form": FORM, "part": "certified (projected by LexLean)",
                            "kit_commit": commit}
    print("the kit's lane certified %d functions in vmlinux" % len(taken), flush=True)
    return taken, rows


DRIVER = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern uint64_t original(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
static const int watch_arg[] = {@ARGS@}, watch_size[] = {@SIZES@};
static unsigned char buffer[@COUNT@ + 1][4096] __attribute__((aligned(64)));
static int hexval(int c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }
int main(void) {
    static char line[1 << 16];
    while (fgets(line, sizeof line, stdin)) {
        uint64_t r[6];
        char *at = line;
        for (int i = 0; i < 6; i++) r[i] = strtoull(at, &at, 16);
        for (int w = 0; w < @COUNT@; w++) {
            while (*at == ' ') at++;
            memset(buffer[w], 0, sizeof buffer[w]);
            for (int b = 0; b < watch_size[w] && at[0] != '-' && at[0] > ' ' && at[1] > ' '; b++, at += 2)
                buffer[w][b] = (unsigned char)(hexval(at[0]) * 16 + hexval(at[1]));
            while (*at > ' ') at++;
            r[watch_arg[w]] = (uint64_t)(uintptr_t)buffer[w];
        }
        uint64_t back = original(r[0], r[1], r[2], r[3], r[4], r[5]);
        printf("%llx", (unsigned long long)back);
        for (int w = 0; w < @COUNT@; w++) {
            putchar(' ');
            for (int b = 0; b < watch_size[w]; b++) printf("%02x", buffer[w][b]);
        }
        putchar('\n');
    }
    return 0;
}
"""


IR_OF = {}


def replay_build(tree, source, symbol, shape_, out):
    """The kernel's own code for one function, compiled for this machine as a program that
    reads a call's registers and watched memory and prints what the function answers: a
    replay of the original on any inputs. Stays in the run's cache, like every kernel build.
    Returns the program's path, or a cause."""
    folder, base = os.path.dirname(source), os.path.splitext(os.path.basename(source))[0]
    command = os.path.join(tree, folder, "." + base + ".o.cmd")
    if not os.path.isfile(command):
        return None, "no build command for " + source
    if source not in IR_OF:
        with open(command, encoding="utf-8") as handle:
            saved = handle.readline().split(":=", 1)[1].strip()
        done = subprocess.run(kernel.as_text_command(saved), shell=True, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        IR_OF[source] = None if done.returncode != 0 else lift.Module(done.stdout.decode(errors="replace"))
    if IR_OF[source] is None:
        return None, source + " did not compile to intermediate code"
    try:
        module = IR_OF[source]
        alone = lift.alone(module, lift.Function(module, symbol))
    except Exception as why:  # a function the reader of intermediate code cannot take apart
        return None, "not taken apart: " + str(why)[:120]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, symbol + ".ll"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(alone)
    watched = shape_["watched"]
    driver = (DRIVER.replace("@ARGS@", ", ".join(str(a) for a, _ in watched) or "0")
              .replace("@SIZES@", ", ".join(str(s) for _, s in watched) or "0").replace("@COUNT@", str(len(watched))))
    with open(os.path.join(out, symbol + "-driver.c"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(driver)
    program = os.path.join(out, symbol)
    built = subprocess.run(["clang", "-O1", "-static", "-w", "-o", program, symbol + "-driver.c", symbol + ".ll"],
                           cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if built.returncode != 0:
        return None, "the replay did not build: " + built.stdout.strip().splitlines()[-1][:160] if built.stdout.strip() else "the replay did not build"
    return program, None


def split_calls(runs, top):
    """The runs as recorded, and the same with only calls from outside the batch: a call one
    function of the batch makes to another is the original's own business (the model may
    compute the same inline), so it is counted and set apart, not compared."""
    os.makedirs(top, exist_ok=True)
    nested = {}
    for name in os.listdir(runs):
        source = os.path.join(runs, name)
        if not os.path.isfile(source):
            continue
        if not name.endswith(".calls"):
            shutil.copy(source, os.path.join(top, name))
            continue
        kept, touched, inner = [], [], 0
        with open(source, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.rstrip("\r\n")
                # The depth is the last word: kept off the line, so the kit's reader (by position) sees
                # the line as the harness wrote it before depth was recorded.
                found = re.search(r" d(\d+)$", line)
                if found:
                    if found.group(1) != "0":
                        inner += 1
                        continue
                    line = line[:found.start()]
                # What the call touched, where recorded, goes to a file of its own, line for line.
                found = re.search(r" t:(\S*)$", line)
                if found:
                    touched.append(found.group(1) + NL)
                    line = line[:found.start()]
                kept.append(line + NL)
        with open(os.path.join(top, name), "w", encoding="utf-8", newline=NL) as handle:
            handle.writelines(kept)
        if touched:
            with open(os.path.join(top, name[:-len(".calls")] + ".touched"), "w", encoding="utf-8", newline=NL) as handle:
                handle.writelines(touched)
        nested[name[:-len(".calls")]] = inner
    return nested


def replayed(program, calls, shape_, entry):
    """Each recorded call of one entry put to the original's own code: (asked, agreeing,
    first differing call). A call is its six registers and watched memory before; what is
    compared is the result (cut to its width) and the watched memory after."""
    lines, expect = [], []
    for words in calls:
        at = 6
        registers = words[at + 1].split(",")
        pairs = words[at + 2:at + 2 + len(shape_["watched"])]
        lines.append(" ".join(registers) + "".join(" " + (p.split(">")[0] or "-") for p in pairs))
        back = words[at - 1]
        width = shape_["result"]
        expect.append(("-" if width == 0 or back == "-" else "%x" % (int(back, 16) & ((1 << width) - 1)),
                       [p.split(">")[1] if ">" in p else "-" for p in pairs]))
    if not lines:
        return 0, 0, None
    done = subprocess.run([program], input=NL.join(lines) + NL, stdout=subprocess.PIPE, text=True, timeout=600)
    got = done.stdout.splitlines()
    agree, first = 0, None
    for n, (want, line) in enumerate(zip(expect, got)):
        words = line.split()
        width = shape_["result"]
        back = "-" if width == 0 else "%x" % (int(words[0], 16) & ((1 << width) - 1))
        memory = words[1:]
        same = (want[0] == "-" or back == want[0]) and all(w == "-" or w == m for w, m in zip(want[1], memory))
        if same:
            agree += 1
        elif first is None:
            first = n
    if len(got) < len(expect) and first is None:
        first = len(got)
    return len(expect), agree, first


def other_changes(ours, theirs, batch, objects=()):
    """Functions of the relinked kernel whose length is not the shipped kernel's, leaving out
    what the relink itself explains: assembler-local labels (.L...), the batch's own functions
    and their padding prefixes (__pfx_), and symbols of the linked-in objects."""
    inside = set()
    for path in objects:
        if path and os.path.isfile(path):
            inside |= {line.split()[-1] for line in kernel.sh(["llvm-nm", path]).splitlines() if line.split()}
    names = set(ours) | set(theirs)
    return sorted(n for n in names if ours.get(n) != theirs.get(n) and not n.startswith(".L")
                  and n not in batch and n[len("__pfx_"):] not in batch and n not in inside)


def tree_commit(tree):
    """The tree's kernel commit, read as the lane reads it, so every lane names the same tree κ."""
    try:
        with open(os.path.join(tree, ".hologram-commit"), encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        said = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True)
        found = re.search(r"[0-9a-f]{40}", said.stdout if said.returncode == 0 else os.environ.get("ORACLE_KEY", ""))
        return found.group(0) if found else "unknown"


def modelled_part(spec, tree, work, eight_snapshot):
    """The modelled lifter's functions (Phase 1), lifted again in this job at a pinned commit from
    a names-only list, checked by the released LexLean, translated into one object. Returns
    (object, its Rust, {symbol: row}, {symbol: shape}); functions the translator refuses are
    left out with their cause. Nothing lifted leaves the run."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "translate"))
    import translate
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    lifter = os.path.abspath(os.path.join(work, "modelled-lifter"))  # git runs in the checkout
    if not os.path.isdir(lifter):
        kernel.sh(["git", "fetch", "--depth", "1", "origin", spec["commit"]], cwd=repo)
        kernel.sh(["git", "worktree", "add", "--detach", lifter, spec["commit"]], cwd=repo)
    # The list is made inside this run (a machine extraction from the kernel stays in the run).
    # Made as the lifter's own job makes it: the survey over the built tree (its .o.cmd files and
    # vmlinux.a), then the filter (no globals, at most six arguments), then emit with the same
    # empty order file, so the unit numbers match.
    listed = os.path.join(work, spec["list"])
    out = os.path.join(work, "modelled")
    order = os.path.join(work, "modelled-order")
    open(order, "w").close()
    run_py = os.path.join(lifter, "vv", "kernel", "modelled-lift", "run.py")
    # Both steps keyed as Phase 1 keys them: tree = κ{commit, config}; tool names the lifter and LexLean.
    lifter_tool = "modelled-lifter@%s+lexlean@0.4.6" % spec["commit"]
    tree_kappa = kstore.tree(tree_commit(tree), os.path.join(tree, ".config"))
    surveyed = os.path.join(work, "modelled-survey")
    os.makedirs(surveyed, exist_ok=True)
    translatable = os.path.join(surveyed, "translatable.tsv")
    # The comparison rows the survey drops differing functions by (Phase 1's results on
    # results/kernel-rows, MODELLED_ROWS): part of the key, so new rows mean a new survey.
    rows_dir = os.environ.get("MODELLED_ROWS") or ""
    survey_inputs = {"tree": tree_kappa}
    if os.path.isdir(rows_dir):
        listing = []
        for base, _, names in sorted(os.walk(rows_dir)):
            for name in sorted(names):
                path = os.path.join(base, name)
                listing.append([os.path.relpath(path, rows_dir), kstore.b3_file(path)])
        survey_inputs["modelled_rows"] = kstore.b3_bytes(json.dumps(listing, separators=(",", ":")).encode())
        print("the modelled comparison rows: %d files from results/kernel-rows" % len(listing), flush=True)
    else:
        print("the modelled comparison rows: none given; the survey drops nothing and says so", flush=True)
    survey_key = kstore.step_key("survey", survey_inputs, lifter_tool)
    if not os.path.isfile(listed) and kstore.counted("survey", kstore.recall(survey_key, {"list": translatable})):
        print("the modelled lifter's survey: settled before (step %s)" % survey_key, flush=True)
    elif not os.path.isfile(listed):
        started = time.time()
        said = subprocess.run([sys.executable, run_py, "survey", order, os.path.join(surveyed, "scratch"),
                               os.path.join(surveyed, "survey.md"), os.path.join(surveyed, "modelled.tsv")],
                              cwd=tree, env=pool_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        with open(os.path.join(surveyed, "survey.log"), "w", encoding="utf-8") as handle:
            handle.write(said.stdout)
        print("the modelled lifter's survey: exit %d after %d s; %s" % (said.returncode, time.time() - started,
              said.stdout.strip().splitlines()[-1][:300] if said.stdout.strip() else ""), flush=True)
        shutil.rmtree(os.path.join(surveyed, "scratch"), ignore_errors=True)
        # What the survey left out for differing from the kernel, and any keys it could not match.
        if os.path.isfile(os.path.join(surveyed, "survey.md")):
            with open(os.path.join(surveyed, "survey.md"), encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if re.search(r"(?i)differ|left out|dropped|WARNING", line):
                        print("survey: " + line.rstrip()[:300], flush=True)
        if said.returncode != 0 or not os.path.isfile(translatable):
            raise RuntimeError("the modelled lifter's survey made no list")
        kstore.settle(survey_key, {"list": translatable})
    if not os.path.isfile(listed):
        kept_lines = 0
        with open(translatable, encoding="utf-8") as source, open(listed, "w", encoding="utf-8", newline=NL) as target:
            for line in source:
                if line.startswith("#"):
                    target.write(line)
                    continue
                cells = line.rstrip(NL).split("\t")
                if len(cells) > 5 and cells[3] == "0" and cells[5].isdigit() and int(cells[5]) <= 6:
                    target.write(line)
                    kept_lines += 1
        print("the modelled list, made here: %d functions with no global and at most six arguments" % kept_lines, flush=True)
    emit_key = kstore.step_key("emit", {"tree": tree_kappa, "list": kstore.b3_file(listed)}, lifter_tool)
    os.makedirs(out, exist_ok=True)
    emitted = {"lifted": os.path.join(out, "Lifted.lex.tex"), "records": os.path.join(out, "records.json"),
               "entries": os.path.join(out, "entries.tsv")}
    if kstore.counted("emit", kstore.recall(emit_key, emitted)):
        print("the modelled lifter's emit: settled before (step %s)" % emit_key, flush=True)
    else:
        # The lifter makes its own folder: leave none behind from the look-up.
        shutil.rmtree(out, ignore_errors=True)
        started = time.time()
        said = subprocess.run([sys.executable, run_py, "emit", order, listed, out],
                              cwd=tree, env=pool_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print("the modelled lifter at %s: exit %d after %d s; %s" % (spec["commit"][:8], said.returncode, time.time() - started,
                                                                    said.stdout.strip().splitlines()[-1][:300] if said.stdout.strip() else ""), flush=True)
        if said.returncode != 0:
            raise RuntimeError("the modelled lifter did not emit the listed functions")
        kstore.settle(emit_key, emitted)
    sys.path.insert(0, os.path.join(lifter, "vv", "kernel", "modelled-lift"))
    import run as modelled_run
    with open(os.path.join(out, "Lifted.lex.tex"), encoding="utf-8") as handle:
        lifted_text = handle.read()
    # One module of every listed function is larger than the project's limits allow (run
    # 48762553582: LLS8002, 8,489,587 bytes against 4 MiB). The limits bound resources, not what
    # is accepted as true: in this run's copy of the project they are raised, and said so.
    limits = os.path.join(lifter, "vv", "kernel", "modelled-lift", "project", "lexlean.toml")
    with open(limits, encoding="utf-8") as handle:
        toml_text = handle.read()
    raised = {"max_file_bytes": 33554432, "max_primitive_atoms": 16000000, "max_token_lattice_edges": 32000000,
              "max_parse_states": 32000000, "max_ir_nodes": 16000000}
    for name_, value in raised.items():
        toml_text = re.sub(r"(?m)^%s = \d+$" % name_, "%s = %d" % (name_, value), toml_text)
    with open(limits, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(toml_text)
    print("lexlean check of the modelled functions: %d bytes in one module; limits raised in this run's copy: %s"
          % (len(lifted_text.encode("utf-8")), json.dumps(raised, sort_keys=True)), flush=True)
    # The check may not hold the runner: past its time it is stopped and the part is left out.
    check_minutes = int(spec.get("check_minutes", 45))
    watchdog = threading.Timer(check_minutes * 60, lambda: subprocess.run(["pkill", "-f", "lexlean (lock|check)"]))
    watchdog.daemon = True
    watchdog.start()
    started = time.time()
    try:
        # As the lifter's own project(): a copy of its project holding the one module. The lock is
        # written again first, since it names the limits (run 48867372541: LLC0102, a stale lock).
        folder = os.path.join(work, "modelled-project")
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(os.path.join(lifter, "vv", "kernel", "modelled-lift", "project"), folder,
                        ignore=shutil.ignore_patterns(".lexlean", ".lake", "Lifted.lex.tex"))
        os.makedirs(os.path.join(folder, "src"), exist_ok=True)
        with open(os.path.join(folder, "src", "Lifted.lex.tex"), "w", encoding="utf-8", newline=NL) as handle:
            handle.write(lifted_text)
        locked = subprocess.run(["lexlean", "lock"], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if locked.returncode != 0:
            passed, check_said = False, locked.stdout.strip()
        else:
            checked = subprocess.run(["lexlean", "check"], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            passed, check_said = checked.returncode == 0, checked.stdout.strip()
    finally:
        watchdog.cancel()
    print("lexlean check of the modelled functions took %d s (stopped after %d minutes)" % (time.time() - started, check_minutes), flush=True)
    print("lexlean check of the modelled functions: " + ("passed" if passed else "FAILED: " + modelled_run.plain(check_said)), flush=True)
    if not passed:
        raise RuntimeError("the modelled functions do not pass lexlean check here")
    snapshot = json.loads(subprocess.run(["lexlean", "snapshot"], cwd=folder, stdout=subprocess.PIPE, check=True).stdout)
    names = {d["name"] for m in snapshot["modules"] for d in m["semantic"]["declarations"]}
    if "load8" not in names:
        # The eight, from the hand project's checked snapshot, where the lifted module has not its own.
        for module_ in eight_snapshot["modules"]:
            module_["semantic"]["declarations"] = [d for d in module_["semantic"]["declarations"] if d["name"] not in names]
        snapshot["modules"] += eight_snapshot["modules"]
    with open(os.path.join(out, "records.json"), encoding="utf-8") as handle:
        records = {(str(r["symbol"]), str(r["unit"])): r for r in json.load(handle)}
    rows, shapes, entries = {}, {}, []
    with open(listed, encoding="utf-8") as handle:
        for line in handle:
            cells = line.rstrip(NL).split(TAB)
            if line.startswith("#") or len(cells) < 10 or not cells[1].isdigit():
                continue
            symbol, unit, source, widths, returns, pointers, definition = cells[0], cells[1], cells[2], cells[6], cells[7], cells[8], cells[9]
            widths = [int(w) for w in widths.split(",") if w]
            pointer_at = {int(p) for p in pointers.split(",") if p}
            entries.append({"definition": definition, "symbol": symbol, "widths": widths, "returns": int(returns or 0), "fuel": "fuel"})
            rows[symbol] = {"symbol": symbol, "key": None, "lift": "translated", "causes": {}, "source": source, "module": "vmlinux",
                            "form": TRANSLATED_FORM, "model": definition, "part": "translated (lifted model)", "unit": unit,
                            "lifter_commit": spec["commit"], "unwatched_pointers": bool(pointer_at)}
            shapes[symbol] = {"scalars": [[n, w] for n, w in enumerate(widths) if n not in pointer_at], "watched": [],
                              "result": int(returns or 0)}
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "translate", "memory.json"), encoding="utf-8") as handle:
        memory = json.load(handle)
    kept, causes, object_of = {}, {}, {}
    # One name for several functions (each private to its own file) cannot be one global entry:
    # the object would define it twice (run 48870854407: two objects of 300 did not build).
    times = {}
    for entry in entries:
        times[entry["symbol"]] = times.get(entry["symbol"], 0) + 1
    shared_names = {symbol for symbol, count in times.items() if count > 1}
    if shared_names:
        causes["one name for several functions"] = sum(times[symbol] for symbol in shared_names)
        entries = [entry for entry in entries if entry["symbol"] not in shared_names]
        for symbol in shared_names:
            rows.pop(symbol, None)
            shapes.pop(symbol, None)
    rustc = os.path.join(os.environ.get("HOME", ""), ".cargo", "bin", "rustc")
    size = int(spec.get("chunk", 300))
    for start in range(0, len(entries), size):
        # Each object is its own crate: its helpers stay local to it, only its entries are global.
        chunk, unit = entries[start:start + size], "translated_modelled_%d" % (start // size)
        object_, rs, found = translated_chunk(translate, snapshot, memory, chunk, work, unit, rustc)
        for row in found:
            if row["translated"] and object_:
                kept[row["symbol"]] = rows[row["symbol"]]
                kept[row["symbol"]]["model_id"] = row["id"]
                object_of[row["symbol"]] = (object_, rs, unit)
            else:
                cause = row.get("cause", "the object did not build")
                causes[cause] = causes.get(cause, 0) + 1
    print("the modelled functions translated: %d of %d, in %d objects; refused by cause: %s"
          % (len(kept), len(entries), len({o for o, _, _ in object_of.values()}), json.dumps(causes)), flush=True)
    return object_of, kept, {s: shapes[s] for s in kept}


def translated_chunk(translate, snapshot, memory, chunk, work, unit, rustc):
    """Some entries translated and compiled as one object. Returns (object or None, its Rust,
    the translator's report)."""
    build = os.path.join(work, unit)
    os.makedirs(build, exist_ok=True)
    # Settled before? κ of (checked model, entries, memory, translator, compiler) names the step.
    inputs = {"model": kstore.b3_bytes(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()),
              "entries": kstore.b3_bytes(json.dumps(chunk, sort_keys=True, separators=(",", ":")).encode()),
              "memory": kstore.b3_bytes(json.dumps(memory, sort_keys=True, separators=(",", ":")).encode())}
    tool = "translate.py@%s;builtin.py@%s;%s" % (kstore.git_blob(translate.__file__), kstore.git_blob(__file__),
                                                 subprocess.run([rustc, "--version"], stdout=subprocess.PIPE, text=True).stdout.strip())
    key = kstore.step_key("translate", inputs, tool)
    paths = {"object": os.path.join(build, "translated.o"), "rust": os.path.join(build, "translated.rs"),
             "report": os.path.join(build, "report.json")}
    if kstore.counted("translate", kstore.recall(key, paths)):
        with open(paths["report"], encoding="utf-8") as handle:
            report = json.load(handle)
        print("%s: %d entries, settled before (step %s)" % (unit, len(chunk), key), flush=True)
        return paths["object"], paths["rust"], report
    text, report = translate.rust(snapshot, memory, chunk, [])
    with open(os.path.join(build, "translated.rs"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(text)
    started = time.time()
    done = subprocess.run([rustc, "--edition", "2021", "--crate-type", "lib", "--crate-name", unit, "--emit", "obj",
                           "--target", "x86_64-unknown-none", "-C", "opt-level=2", "-C", "codegen-units=1", "-C", "panic=abort",
                           "-C", "relocation-model=static", "-C", "code-model=kernel", "-C", "debuginfo=0", "-A", "warnings", "--remap-path-prefix=" + os.path.dirname(os.path.abspath(work)) + "=.",
                           "translated.rs", "-o", "translated.o"], cwd=build, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("%s: %d entries, %d lines of Rust, compiled in %d s, exit %d" % (unit, len(chunk), text.count(NL), time.time() - started, done.returncode), flush=True)
    if done.returncode != 0:
        print(done.stdout[-1500:], flush=True)
        return None, None, [dict(r, translated=False, cause="the object did not build") for r in report]
    undefined = kernel.sh(["llvm-nm", "-u", "translated.o"], cwd=build).strip()
    if undefined:
        print("%s asks the kernel for: %s" % (unit, undefined.replace(NL, " ")[:200]), flush=True)
        return None, None, [dict(r, translated=False, cause="the object asks the kernel for a symbol") for r in report]
    kernel.sh(["llvm-objcopy"] + ["--keep-global-symbol=" + r["symbol"] for r in report if r["translated"]] + ["translated.o"], cwd=build)
    with open(paths["report"], "w", encoding="utf-8") as handle:
        json.dump(report, handle)
    settled = kstore.settle(key, paths)
    print("%s: object %s, step %s" % (unit, settled["object"], key), flush=True)
    return paths["object"], paths["rust"], report


def provenance(work, tree, rows, entries, kernel_path, again_path, objects=(), relink=None):
    """The proof-of-concept kernel's record: hashes and counts only. One canonical DAG-CBOR block
    (provenance.cbor), named by its CID; provenance.json is the same record as DAG-JSON to read."""
    def b3(path):
        return kstore.link(kstore.b3_file(path)) if path and os.path.isfile(path) else None
    commit = None
    try:
        commit = kernel.sh(["git", "rev-parse", "HEAD"], cwd=tree).strip()
    except Exception:  # the tree may be a release's files, not a repository
        found = re.search(r"[0-9a-f]{40}", os.environ.get("ORACLE_KEY", ""))
        commit = found.group(0) if found else None
    parts = {}
    for symbol in entries:
        part = rows[symbol].get("part", "certified (projected by LexLean)")
        parts[part] = parts.get(part, 0) + 1
    certified = sum(n for p, n in parts.items() if p.startswith("certified"))
    translated = sum(n for p, n in parts.items() if p.startswith("translated"))
    image, again = b3(kernel_path), b3(again_path)
    record = {
        "spec": "hologram/kernel-provenance/1",
        "kernel_image": image,
        "rebuilt_image": again,
        "reproducible": bool(image) and image == again,
        "source_commit": commit,
        "config": b3(os.path.join(tree, ".config")),
        "packages": sorted({rows[s].get("lexlean_id") for s in entries if rows[s].get("lexlean_id", "not read") != "not read"}),
        "packages_note": "LexLean declaration IDs where a build gave them; the lane's projection bundles are not kept, so their attestations are not listed",
        "objects": [kstore.link(k) for k in sorted({kstore.b3_file(o) for o in objects if o and os.path.isfile(o)})],
        "relink_step": relink,
        "counts": {"modelled_and_tested": len(entries), "translated": translated, "certified": certified, "trusted_base": 0},
        "counts_note": "modelled and tested: functions linked from a model after their test beside the compiled original; "
                       "trusted base: routines linked that no model covers (the eight memory operations are inside each object)",
    }
    data = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    path = os.path.join(work, "provenance.json")
    with open(path, "wb") as handle:
        handle.write(data)
    name = kstore.record(record, os.path.join(work, "provenance.cbor"))
    print("provenance record " + name + ": " + data.decode(), flush=True)
    return name


def whole_files(b, tree):
    """A batch that names whole files: every function written out in each, in order."""
    found = []
    for source in b.get("files", []):
        with open(os.path.join(tree, source), encoding="utf-8") as handle:
            _, heads = kernel.heads(handle.read())
        found += [{"source": source, "symbol": symbol} for symbol, _ in sorted(heads.items(), key=lambda item: item[1][0])]
    return found


TRANSLATED_FROM = {}  # symbol -> "the bundle's project" or "its own project"
BUNDLE_OF = {}  # symbol -> (its root's name in the bundle, the bundle's folder), set by lane_part
_SNAPSHOT_LOCKS, _SNAPSHOT_GUARD = {}, threading.Lock()


def _snapshot(project, said):
    """LexLean's snapshot of a project, taken once and kept beside it (one taker at a time)."""
    with _SNAPSHOT_GUARD:
        lock = _SNAPSHOT_LOCKS.setdefault(project, threading.Lock())
    with lock:
        snapshot = project.rstrip(os.sep) + ".snapshot.json"  # beside the project, not in it
        if not os.path.isfile(snapshot):
            began = time.time()
            data = subprocess.run(["lexlean", "snapshot"], cwd=project, stdout=subprocess.PIPE, check=True).stdout
            with open(snapshot + ".tmp", "wb") as handle:
                handle.write(data)
            os.replace(snapshot + ".tmp", snapshot)
            print(f"{said}: lexlean snapshot {time.time() - began:.1f} s", flush=True)
        return snapshot


def bundle_project(root, place):
    """The bundle folder that built this root: lane.through tries a bundle, then its halves
    (bundle-0a, bundle-0ab, ...), so the deepest folder whose model names the root is the one
    that answered for it."""
    found = []
    for name in os.listdir(place) if os.path.isdir(place) else []:
        model = os.path.join(place, name, "src", "Lifted.lex.tex")
        if name.startswith("bundle-") and os.path.isfile(model):
            with open(model, encoding="utf-8", errors="replace") as handle:
                if re.search(r"\b%s\b" % re.escape(root), handle.read()):
                    found.append(os.path.join(place, name))
    return max(found, key=len) if found else None


def lane_translated(work, symbol, defect=None, via=None):
    """The lane's model of one function, lowered by LexLean, translated: the model's Rust that
    stands where LexLean's projection stood beside the lane's own entry. Returns its path.
    From the bundle project LexLean already checked when there is one (one snapshot for all its
    roots; via: the function whose model this one repeats), else from the function's own."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(here, "translate"))
    import translate
    root, project = "root", None
    if (via or symbol) in BUNDLE_OF:
        named, place = BUNDLE_OF[via or symbol]
        project = bundle_project(named, place)
        if project:
            try:
                snapshot = _snapshot(project, "bundle " + os.path.relpath(project, work))
                root = named
            except subprocess.CalledProcessError as why:
                print(f"{symbol}: the bundle's snapshot failed ({why}); its own project instead", flush=True)
                project = None
    text = None
    if project is not None:
        with open(snapshot, encoding="utf-8") as handle:
            try:
                text, address = translate.module(json.load(handle), root, defect, bundled=True)
            except translate.Refused as why:
                if "entry-not-declared" not in str(why):
                    raise
                print(f"{symbol}: {root} is not in the bundle's snapshot; its own project instead", flush=True)
                project = None
    if project is None:
        snapshot = _snapshot(os.path.join(work, symbol, "project"), symbol)
        with open(snapshot, encoding="utf-8") as handle:
            text, address = translate.module(json.load(handle), "root", defect)
    TRANSLATED_FROM[symbol] = "its own project" if project is None else "the bundle's project"
    path = os.path.join(work, symbol, "translated_model.rs" if defect is None else "translated_defect.rs")
    with open(path, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(text)
    return path, address


def ident(symbol):
    return "lifted_" + re.sub(r"\W", "_", symbol)


def symbols_of(vmlinux):
    """Every function a linked kernel names: name -> (address, size, global or not)."""
    found = {}
    for line in subprocess.run([os.environ.get("NM", "llvm-nm"), "-S", "--defined-only", vmlinux], check=True, capture_output=True, text=True).stdout.splitlines():
        words = line.split()
        if len(words) == 4 and words[2] in ("T", "t"):
            found.setdefault(words[3], []).append((int(words[0], 16), int(words[1], 16), words[2] == "T"))
    return found


def init_stretch(vmlinux):
    """Where a linked kernel keeps the code it frees after start: (first, past the last) address,
    or None. A function taken from there into the kernel's own text may call code that is gone
    (run 48870854407: modpost, a section mismatch at memblock_overlaps_region)."""
    said = subprocess.run([os.environ.get("NM", "llvm-nm"), "--defined-only", vmlinux], check=True, capture_output=True, text=True).stdout
    found = {}
    for line in said.splitlines():
        words = line.split()
        if len(words) >= 3 and words[-1] in ("_sinittext", "_einittext"):
            found[words[-1]] = int(words[0], 16)
    if len(found) != 2:
        return None
    return found["_sinittext"], found["_einittext"]


def times_defined(text, symbol):
    """How many times a source file writes out a function of this name. A file may hold two
    bodies under two conditions of the build; the lane's reader of sources sees one of them."""
    lines, count = text.split(NL), 0
    for at, line in enumerate(lines):
        if line != "{":
            continue
        head = at - 1
        while head > 0 and lines[head][:1] in (" ", chr(9)):
            head -= 1
        named = re.search(r"(\w+)\s*\(", lines[head])
        count += 1 if named and named.group(1) == symbol else 0
    return count


def together(text, symbols):
    """The source with each of these functions kept out of its callers and put in a section of
    its own name, as a lifted object's function is. The linker gathers such sections in one
    place, so the batch's originals lie close together, as its models do, and one stretch of
    addresses holds them. The function's own code is not changed."""
    lines, found = kernel.heads(text)
    for symbol in symbols:
        head = found[symbol][0]
        lines[head] = 'noinline __section(".text.%s") ' % symbol + kernel.plain(lines[head])
    return NL.join(lines)


def shape(module_ll, symbol):
    """What a call of the function is recorded with: its numbers, the memory at each pointer
    argument by the extent the function reads and writes there, and its result's width."""
    with open(module_ll, encoding="utf-8", errors="replace") as handle:
        lifted = lift.Lift(lift.Function(lift.Module(handle.read()), symbol))
    lifted.check()
    # The reader notes what it does not follow (a read at a computed offset, a pointer it lost)
    # and goes on: an extent from such a reading is short, so there is none.
    if lifted.f.causes:
        raise ValueError("the reader stopped: " + ", ".join(sorted(lifted.f.causes)))
    extent = {}
    for _, kind, param, offset, width in lifted.inputs:
        if kind == "load":
            extent[param] = max(extent.get(param, 0), offset + width // 8)
    for which, param, offset, width, _ in lifted.outputs:
        if which == "store":
            extent[param] = max(extent.get(param, 0), offset + width // 8)
    watched = sorted(extent.items())
    return {"scalars": [[n, int(p["type"][1:])] for n, p in enumerate(lifted.f.params) if p["type"] != "ptr"],
            "watched": [[param, size] for param, size in watched],
            "result": 0 if lifted.f.result == "void" else int(lifted.f.result[1:])}


TRANSLATED_FORM = "translated from the checked model, tested against the original kernel"


def lexlean_ids(project):
    """LexLean's own declaration IDs (spec 21.9), as `lexlean build` publishes them in a file of
    spec lexlean/declarations/...: {declaration name: blake3 ID}. Only a build carries them, and
    a build elaborates through Lean. An empty answer means none were read: a hash never stands
    in for one."""
    built = subprocess.run(["lexlean", "build", "--all"], cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("lexlean build: exit %d; %s" % (built.returncode, built.stdout.strip()[-300:]), flush=True)
    if built.returncode != 0:
        return {}
    found = {}

    def walk(node):
        if isinstance(node, dict):
            label, value = node.get("name"), node.get("id")
            if isinstance(label, str) and isinstance(value, str) and value.startswith("blake3:"):
                found[label.split(".")[-1]] = value
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)
    for folder, _, names in os.walk(os.path.join(project, ".lexlean")):
        for file_name in names:
            if file_name.endswith(".json"):
                try:
                    with open(os.path.join(folder, file_name), encoding="utf-8") as handle:
                        data = json.load(handle)
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(data, dict) and str(data.get("spec", "")).startswith("lexlean/declarations/"):
                    walk(data)
    return found


def translated(b, name, tree, work):
    """A batch whose functions come from Rust translated from checked LexLean models, not from
    the lane. The models are a LexLean project of this repository (hand models, written from
    described behaviour); they are checked and lowered here by the released LexLean, translated
    by vv/kernel/translate, compiled to one object, and linked into the kernel as the lifted
    objects are. Nothing here is projected, certified or verified by LexLean."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(here, "translate"))
    import translate
    project = os.path.join(os.path.dirname(os.path.dirname(here)), b["translated"])
    os.makedirs(os.path.join(work, "rows"), exist_ok=True)
    os.makedirs(os.path.join(work, "unit-out"), exist_ok=True)
    with open(os.path.join(project, "entries.json"), encoding="utf-8") as handle:
        table = json.load(handle)
    entries = table["entries"]
    print(kernel.sh(["lexlean", "check"], cwd=project).strip()[-400:], flush=True)
    declared = lexlean_ids(project)
    eight = ["load8", "load16", "load32", "load64", "store8", "store16", "store32", "store64"]
    print("LexLean's declaration IDs of the eight: " + (", ".join("%s %s" % (n, declared.get(n, "not read")) for n in eight)), flush=True)
    snapshot = json.loads(subprocess.run(["lexlean", "snapshot"], cwd=project, stdout=subprocess.PIPE, check=True).stdout)
    with open(os.path.join(here, "translate", "memory.json"), encoding="utf-8") as handle:
        memory = json.load(handle)
    shipped = symbols_of(os.environ.get("SHIPPED_VMLINUX", os.path.join(tree, "vmlinux")))
    rows, pristine, sources = {}, {}, {}
    for entry in entries:
        source, symbol = entry["source"], entry["symbol"]
        if source not in pristine:
            with open(os.path.join(tree, source), encoding="utf-8") as handle:
                pristine[source] = handle.read()
        lines, found = kernel.heads(pristine[source])
        where = shipped.get(symbol, [])
        if symbol not in found or times_defined(pristine[source], symbol) != 1:
            raise RuntimeError(f"{symbol}: not written out exactly once in {source}")
        if len(where) != 1 or not where[0][2]:
            raise RuntimeError(f"{symbol}: not one global function in the shipped kernel")
        sources.setdefault(source, []).append(symbol)
        rows[symbol] = {"symbol": symbol, "key": None, "lift": "translated", "causes": {}, "source": source, "module": "vmlinux",
                        "form": TRANSLATED_FORM, "model": entry["definition"], "original_bytes": where[0][1],
                        "lexlean_id": declared.get(entry["definition"], "not read")}

    def object_of(label, defect):
        text, report = translate.rust(snapshot, memory, entries, [], defect)
        refused = [row for row in report if not row["translated"]]
        if refused:
            raise RuntimeError("the translator refused: " + json.dumps(refused))
        for row in report:
            rows[row["symbol"]]["model_id"] = row["id"]
        build = os.path.join(work, "translated-" + label)
        os.makedirs(build, exist_ok=True)
        with open(os.path.join(build, "translated.rs"), "w", encoding="utf-8", newline=NL) as handle:
            handle.write(text)
        rustc = os.path.join(os.environ.get("HOME", ""), ".cargo", "bin", "rustc")
        kernel.sh([rustc, "--edition", "2021", "--crate-type", "lib", "--crate-name", "translated_" + ident(name), "--emit", "obj",
                   "--target", "x86_64-unknown-none", "-C", "opt-level=3", "-C", "codegen-units=1", "-C", "panic=abort",
                   "-C", "relocation-model=static", "-C", "code-model=kernel", "-C", "debuginfo=0", "-A", "warnings", "--remap-path-prefix=" + os.path.dirname(os.path.abspath(work)) + "=.",
                   "translated.rs", "-o", "translated.o"], cwd=build)
        undefined = kernel.sh(["llvm-nm", "-u", "translated.o"], cwd=build).strip()
        if undefined:
            raise RuntimeError("the object asks the kernel for: " + undefined.replace(NL, " ")[:200])
        kernel.sh(["llvm-objcopy"] + ["--keep-global-symbol=" + e["symbol"] for e in entries] + ["translated.o"], cwd=build)
        return os.path.join(build, "translated.o"), os.path.join(build, "translated.rs")

    home_makefile = os.path.join(tree, HOME, "Makefile")
    with open(home_makefile, encoding="utf-8") as handle:
        pristine_makefile = handle.read()
    env = dict(os.environ, KBUILD_BUILD_TIMESTAMP="Thu Jan  1 00:00:00 UTC 1970", KBUILD_BUILD_USER="hologram",
               KBUILD_BUILD_HOST="oracle", KBUILD_BUILD_VERSION="1")
    make = "make LLVM=1 LOCALVERSION= -j%d vmlinux" % (int(os.environ.get("KERNEL_JOBS") or 0) or os.cpu_count() or 2)
    unit = "translated_" + ident(name)
    changed = []

    def linked(chosen, label):
        for source, symbols in sources.items():
            with open(os.path.join(tree, source), "w", encoding="utf-8", newline=NL) as handle:
                handle.write(kernel.variant(pristine[source], symbols, "taken") if chosen else together(pristine[source], symbols))
        added = pristine_makefile.rstrip(NL) + NL
        stale = os.path.join(tree, HOME, unit + ".o")
        if os.path.exists(stale):
            os.remove(stale)
        if chosen:
            shutil.copy(chosen[0], os.path.join(tree, HOME, unit + ".o_shipped"))
            shutil.copy(chosen[1], os.path.join(tree, HOME, unit + ".rs.txt"))
            with open(os.path.join(tree, HOME, "." + unit + ".o.cmd"), "w", encoding="utf-8") as handle:
                handle.write(f"source_{HOME}/{unit}.o := {HOME}/{unit}.rs.txt" + NL + f"deps_{HOME}/{unit}.o := " + chr(92) + NL)
            added += f"obj-y += {unit}.o" + NL
        with open(home_makefile, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(added)
        said = kernel.sh(make, cwd=tree, env=env)
        warned = [line for line in said.splitlines() if unit in line and ("warning" in line.lower() or "objtool" in line)]
        for line in warned[:20]:
            print("the build said: " + line)
        out = os.path.join(work, "unit-out", label + ".vmlinux")
        shutil.copy(os.path.join(tree, "vmlinux"), out)
        kernel.sh(["llvm-strip", "--strip-debug", out])
        now = symbols_of(out)
        for entry in entries:
            where = now.get(entry["symbol"], [])
            if len(where) != 1:
                raise RuntimeError(f"{label}: the linked kernel has {len(where)} functions named {entry['symbol']}")
            if label == "model":
                rows[entry["symbol"]]["linked_bytes"] = where[0][1]
        at = [now[entry["symbol"]][0] for entry in entries]
        low, high = min(a for a, _, _ in at), max(a + size for a, size, _ in at)
        inside = sum(1 for where in now.values() for a, _, _ in where if low <= a < high)
        print(f"{label}: the batch's {len(at)} functions lie in a stretch of {high - low} bytes that holds {inside} functions in all", flush=True)
        if label == "model":
            ours = {n: sorted(size for _, size, _ in w) for n, w in shipped.items()}
            theirs = {n: sorted(size for _, size, _ in w) for n, w in now.items()}
            changed.extend(other_changes(ours, theirs, {e["symbol"] for e in entries}, [chosen[0]] if chosen else []))
        return len(warned)

    try:
        model, flawed = object_of("model", None), object_of("defect", table["defect"])
        size = kernel.text_bytes(model[0])
        for entry in entries:
            rows[entry["symbol"]]["model_bytes"], rows[entry["symbol"]]["model_data_bytes"] = size
            rows[entry["symbol"]]["lockstep"] = "built"
        linked(None, "original")
        warned = linked(model, "model")
        linked(flawed, "defect")
    finally:
        for source, text in pristine.items():
            with open(os.path.join(tree, source), "w", encoding="utf-8", newline=NL) as handle:
                handle.write(text)
        with open(home_makefile, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(pristine_makefile)
    symbols = [entry["symbol"] for entry in entries]
    shapes = {entry["symbol"]: entry["shape"] for entry in entries}
    # The original's own code as a program of this machine, for calls whose inputs the original
    # run never saw (randomness in the guest may part the runs): built after the source is restored.
    for symbol in symbols:
        if rows[symbol].get("unwatched_pointers"):
            rows[symbol]["replay"] = "not built: its pointer arguments' memory is not watched"
            continue
        program, why = replay_build(tree, rows[symbol]["source"], symbol, shapes[symbol], os.path.join(work, "unit-out", "replay"))
        rows[symbol]["replay"] = "built" if program else why
        print(f"{symbol}: replay of the original: {rows[symbol]['replay']}", flush=True)
    watches = [f"{at}:{param}:{size}" for at, symbol in enumerate(symbols) for param, size in shapes[symbol]["watched"]]
    watches += [f"{at}:0:0" for at, symbol in enumerate(symbols) if not shapes[symbol]["watched"]]
    described = {"name": name, "source": ", ".join(sorted(sources)), "module": "vmlinux", "entries": symbols,
                 "defect": symbols[0], "planted": table["defect"], "watches": watches, "shapes": shapes, "workload": b["workload"], "boot": b.get("boot", "distribution"),
                 "build_warnings": warned, "asked": len(entries), "changed": changed, "translated": True,
                 "compiler_semantics_id": snapshot.get("compiler_semantics_id")}
    with open(os.path.join(work, "batch.json"), "w", encoding="utf-8") as handle:
        json.dump(described, handle, indent=1)
    for symbol, row in rows.items():
        with open(os.path.join(work, "rows", "row-" + symbol + ".json"), "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=1)
    print(json.dumps(described))


def batch(queue, name, tree, work, register):
    # Absolute from here on: the lane, the lifters and git all run in folders of their own, so a
    # relative WORK lands somewhere else (run 48758615149: work/modelled-order not found).
    work = os.path.abspath(work)
    entries = [b for b in queue_of(queue) if b["name"] == name]
    if len(entries) != 1:
        sys.exit(f"{queue}: {len(entries)} batches are named {name}")
    b = entries[0]
    # A batch defined on configuration B runs only on B's tree, and only where the workflow says so.
    if b.get("configuration") == "B":
        with open(os.path.join(tree, ".config"), encoding="utf-8") as handle:
            config = handle.read()
        if os.environ.get("ON_B") != "true" or "# CONFIG_MODULES is not set" not in config or "CONFIG_PVH=y" not in config:
            sys.exit(f"{name} is defined on configuration B, and this tree is not B's (or the workflow did not say B)")
    if b.get("translated"):
        return translated(b, name, tree, work)
    translating = b.get("translate") == "lane"
    # Which functions are translated: those of whole files, in a batch that asks for it. A
    # function named on its own goes through the lane and LexLean's projection, as before.
    translated_set = set()
    if b.get("files"):
        named = {f["symbol"] for f in b.get("functions", [])}
        found = [f for f in whole_files(b, tree) if f["symbol"] not in named]
        print("whole files: " + ", ".join(b["files"]) + "; %d functions written out in them" % len(found), flush=True)
        if translating:
            translated_set = {f["symbol"] for f in found}
        b["functions"] = list(b.get("functions", [])) + found
    functions = [(f["source"], f["symbol"]) for f in b["functions"]]
    os.makedirs(os.path.join(work, "rows"), exist_ok=True)
    os.makedirs(os.path.join(work, "unit-out"), exist_ok=True)
    # The kept tree has neither the linked kernel nor its objects: the shipped kernel is the
    # oracle's, and the first link here compiles the kernel again from the same source.
    shipped = symbols_of(os.environ.get("SHIPPED_VMLINUX", os.path.join(tree, "vmlinux")))
    known = kernel.known_keys(register)
    rows, shapes, modules, pristine = {}, {}, {}, {}
    home_makefile = os.path.join(tree, HOME, "Makefile")
    with open(home_makefile, encoding="utf-8") as handle:
        pristine_makefile = handle.read()
    env = dict(os.environ, KBUILD_BUILD_TIMESTAMP="Thu Jan  1 00:00:00 UTC 1970", KBUILD_BUILD_USER="hologram",
               KBUILD_BUILD_HOST="oracle", KBUILD_BUILD_VERSION="1")
    make = "make LLVM=1 LOCALVERSION= -j%d vmlinux" % (int(os.environ.get("KERNEL_JOBS") or 0) or os.cpu_count() or 2)
    built = {}
    try:
        # Each source's intermediate code as the kernel's own build made it, and each function
        # through the lane. The source is not changed for this: what is lifted is the shipped form.
        take, full = int(b.get("take", len(functions))), 0
        waiting = []  # the functions for the lane, in the batch's order
        for source, symbol in functions:
            row = {"symbol": symbol, "key": None, "lift": "refused", "causes": {}}
            path = os.path.join(tree, source)
            folder, base = os.path.dirname(source), os.path.splitext(os.path.basename(source))[0]
            if not os.path.isfile(path):
                row["causes"] = {"no-such-source": 1}
            elif not os.path.isfile(os.path.join(tree, folder, "." + base + ".o.cmd")):
                row["causes"] = {"source-not-built-in-this-kernel": 1}
            elif source not in pristine:
                with open(path, encoding="utf-8") as handle:
                    pristine[source] = handle.read()
                folder, base = os.path.dirname(source), os.path.splitext(os.path.basename(source))[0]
                with open(os.path.join(tree, folder, "." + base + ".o.cmd"), encoding="utf-8") as handle:
                    saved = handle.readline().split(":=", 1)[1].strip()
                done = subprocess.run(kernel.as_text_command(saved), shell=True, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if done.returncode != 0:
                    print(done.stderr.decode(errors="replace")[-3000:])
                    raise RuntimeError(source + " did not compile to intermediate code")
                modules[source] = os.path.join(work, "module-%d.ll" % len(modules))
                with open(modules[source], "wb") as handle:
                    handle.write(done.stdout)
            if source in pristine:
                _, found = kernel.heads(pristine[source])
                places = shipped.get(symbol, [])
                if symbol not in found:
                    row["causes"] = {"not-in-the-source": 1}
                elif re.search(r"\b__(init|exit|cold|section|noinstr|cpuidle|sched|lockfunc|kprobes)\b|\bnoinstr\b",
                               " ".join(kernel.heads(pristine[source])[0][found[symbol][0]:found[symbol][1]])):
                    row["causes"] = {"placed-in-a-section-by-its-source": 1}
                elif times_defined(pristine[source], symbol) != 1:
                    # Taking one body out would leave the other, and the kernel would have two.
                    row["causes"] = {"written-out-more-than-once-in-the-source": 1}
                elif len(places) != 1 or not places[0][2]:
                    # A name the kernel has twice, or one kept to its file, or one folded into
                    # its callers: there is no one shipped function to compare with.
                    row["causes"] = {"not-one-global-function-in-vmlinux": 1}
                else:
                    waiting.append((source, symbol, places[0][1]))
                    row = None
            if row is not None:
                row.update({"source": source, "module": "vmlinux", "form": FORM})
                rows[symbol] = row
                print(f"{symbol}: {row['lift']} {row.get('checked', '-')} {row.get('differential', '-')} {row['causes'] or ''}", flush=True)
        full = lane_part(waiting, modules, work, known, take, full, rows)
        rows = {symbol: rows[symbol] for _, symbol in functions if symbol in rows}
        good = [(source, symbol) for source, symbol in functions
                if rows[symbol]["lift"] == "lifted" and rows[symbol].get("checked") == "kernel-checked"
                and re.fullmatch(r"\d+ compared, 0 differ", rows[symbol].get("differential", ""))]
        flawed_translation = None
        if translating and good:
            # The third column: the lane's checked model translated, not LexLean's projection.
            # Each translation is first run beside the compiled original on this machine, as the
            # projection was; one that differs, or is refused, is left out with its cause.
            import translate

            def translated_one(symbol):
                """The translation and its run beside the original, for one function."""
                try:
                    path, address = lane_translated(work, symbol, via=rows[symbol].get("same_model_as"))
                except (translate.Refused, subprocess.CalledProcessError) as why:
                    return None, None, None, None, "refused: " + str(why)[:160]
                said = []
                counted, problem = lane.side_by_side(os.path.abspath(os.path.join(work, symbol)), path, "differ-translated", said)
                if problem and said:
                    problem += first_error(said[-1])
                return path, address, counted, problem, None

            began = time.time()
            asked = [symbol for _, symbol in good if symbol in translated_set]
            with ThreadPoolExecutor(max_workers=int(os.environ.get("KERNEL_JOBS") or 4)) as pool:
                done = dict(zip(asked, pool.map(translated_one, asked)))
            if asked:
                print(f"translated: {len(asked)} functions in {time.time() - began:.0f} s", flush=True)
            kept = []
            for source, symbol in good:
                row = rows[symbol]
                if symbol not in translated_set:
                    row["part"] = "certified (projected by LexLean)"
                    kept.append((source, symbol))
                    continue
                row["part"] = "translated (lifted model)"
                path, address, counted, problem, refused = done[symbol]
                row["translated_from"] = TRANSLATED_FROM.get(symbol, "-")
                if refused:
                    row["translated"] = refused
                    print(f"{symbol}: translation {row['translated']}", flush=True)
                    continue
                row["model_id"] = address
                row["translated_differential"] = problem or "%d compared, %d differ" % counted
                print(f"{symbol}: translated {address[:23]}, beside the original: {row['translated_differential']}", flush=True)
                if problem or counted[1] or not counted[0]:
                    continue
                row["form"] = TRANSLATED_FORM
                kept.append((source, symbol))
                if flawed_translation is None:
                    # A planted defect in the translator that this function's answers show.
                    for defect in translate.DEFECTS:
                        try:
                            changed, _ = lane_translated(work, symbol, defect, via=row.get("same_model_as"))
                        except translate.Refused:
                            continue
                        counted, problem = lane.side_by_side(os.path.abspath(os.path.join(work, symbol)), changed, "differ-defect-translated", [])
                        if not problem and counted[1]:
                            flawed_translation = (symbol, defect, changed)
                            row["defect"] = "caught beside the original: %d of %d differ (%s)" % (counted[1], counted[0], defect)
                            print(f"{symbol}: planted translator defect {defect}: {row['defect']}", flush=True)
                            break
            good = kept
        if good or b.get("certified") or b.get("hand"):
            objects = {}
            for _, symbol in good:
                out = os.path.join(work, symbol)
                model_rs = os.path.join(out, "translated_model.rs" if symbol in translated_set else "lifted_model.rs")
                objects[symbol] = kernel.kernel_object(out, model_rs, "model", symbol)
                rows[symbol]["model_bytes"], rows[symbol]["model_data_bytes"] = kernel.text_bytes(objects[symbol])
                shapes[symbol] = shape(modules[rows[symbol]["source"]], symbol)
            # The defect is planted on a function the exercise calls, where the batch names some
            # that have a defective model, so that the test can show it; else on the translated
            # function whose translator defect was caught, else on the first that has one.
            planted_on = [s for _, s in good if os.path.isfile(os.path.join(work, s, "defect_model.rs"))]
            preferred = [s for s in b.get("defect_on", []) if s in planted_on]
            if preferred:
                flawed = preferred[0]
            elif flawed_translation:
                flawed = flawed_translation[0]
                shutil.copy(flawed_translation[2], os.path.join(work, flawed, "defect_model.rs"))
            else:
                flawed = (planted_on + [None])[0]
            print(f"planted defect on: {flawed} (asked for, and with a defective model: {preferred}; "
                  f"{len(planted_on)} have one)", flush=True)
            # The kernel-units session's certified functions, its lane run again here.
            if b.get("certified"):
                certified, kit_rows = kit_certified(b["certified"], tree, work)
                have = {symbol for _, symbol in good}
                for source, symbol, shape_ in certified:
                    if symbol in have:
                        # Certified wins over translated: the same function from LexLean's projection.
                        if symbol in objects and rows[symbol].get("part", "").startswith("translated"):
                            good = [(s, n) for s, n in good if n != symbol]
                        else:
                            continue
                    if source not in pristine:
                        path = os.path.join(tree, source)
                        if not os.path.isfile(path):
                            print(f"{symbol}: certified, not linked: its unit {source} is not a file of the tree", flush=True)
                            continue
                        with open(path, encoding="utf-8") as handle:
                            pristine[source] = handle.read()
                    where = shipped.get(symbol, [])
                    if len(where) != 1 or not where[0][2] or times_defined(pristine[source], symbol) != 1:
                        print(f"{symbol}: certified, not linked: not one global function written out once in {source}", flush=True)
                        continue
                    rows[symbol] = dict(kit_rows[symbol], original_bytes=where[0][1])
                    objects[symbol] = kernel.kernel_object(os.path.join(work, symbol), os.path.join(work, symbol, "lifted_model.rs"), "model", symbol)
                    rows[symbol]["model_bytes"], rows[symbol]["model_data_bytes"] = kernel.text_bytes(objects[symbol])
                    shapes[symbol] = shape_
                    good.append((source, symbol))
            # Hand models, translated as one object, for the functions the lane did not give.
            hand_object = None
            if b.get("hand"):
                project = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), b["hand"])
                hand_object, hand_rs, hand_entries, hand_rows = hand_part(project, work, "translated_hand")
                have = {symbol for _, symbol in good}
                set_aside = []
                for entry in hand_entries:
                    symbol = entry["symbol"]
                    if symbol in have:
                        print(f"{symbol}: the lane's certified model is used; the hand model is not linked", flush=True)
                        set_aside.append(symbol)
                        continue
                    if entry["source"] not in pristine:
                        with open(os.path.join(tree, entry["source"]), encoding="utf-8") as handle:
                            pristine[entry["source"]] = handle.read()
                    where = shipped.get(symbol, [])
                    if len(where) != 1 or not where[0][2] or times_defined(pristine[entry["source"]], symbol) != 1:
                        print(f"{symbol}: hand model not linked: not one global function written out once", flush=True)
                        continue
                    rows[symbol] = dict(hand_rows[symbol], original_bytes=where[0][1])
                    objects[symbol] = hand_object
                    shapes[symbol] = entry["shape"]
                    good.append((entry["source"], symbol))
                # One definition of each function in the kernel: what the hand object no longer gives
                # is made local to it (its own calls inside still reach it), so the certified object's
                # is the only global one (run 48758615149: "duplicate symbol: hex_to_bin").
                if set_aside and hand_object:
                    kernel.sh(["llvm-objcopy"] + ["--localize-symbol=" + s_ for s_ in set_aside] + [hand_object])
                    # A local function still carries its name into the linked kernel, where each
                    # function of the batch is found by name and must be found once (run
                    # 48762553582: "2 functions named hex_to_bin"). So the kept one takes another name.
                    kernel.sh(["llvm-objcopy"] + [f"--redefine-sym={s_}={s_}__hand_kept" for s_ in set_aside] + [hand_object])
                    print("the hand object keeps these to itself: " + ", ".join(s_ + "__hand_kept" for s_ in set_aside), flush=True)
            # The modelled lifter's functions, translated as one object, where nothing above gave them.
            modelled_object = None
            shared_units = {}
            if b.get("modelled"):
                with open(os.path.join(work, "translated_hand-snapshot.json"), encoding="utf-8") as handle:
                    eight_snapshot = json.load(handle)
                try:
                    modelled_objects, modelled_rows, modelled_shapes = modelled_part(b["modelled"], tree, work, eight_snapshot)
                except (RuntimeError, subprocess.CalledProcessError, OSError, ValueError, KeyError) as why:
                    # The modelled part must never block the rest: its cause is said, the others go on.
                    print("the modelled functions are left out of this kernel: " + str(why)[:400], flush=True)
                    modelled_objects, modelled_rows, modelled_shapes = {}, {}, {}
                have = {symbol for _, symbol in good}
                left = {}
                strong_in = {}
                reach_said = {}

                def modelled_reach(source, symbol):
                    """The shape of a call, with the extent its pointer arguments reach, from the
                    unit's intermediate code; or why it cannot be read."""
                    if source not in modules:
                        folder, base = os.path.dirname(source), os.path.splitext(os.path.basename(source))[0]
                        command = os.path.join(tree, folder, "." + base + ".o.cmd")
                        if not os.path.isfile(command):
                            return "no build command"
                        with open(command, encoding="utf-8") as handle:
                            saved = handle.readline().split(":=", 1)[1].strip()
                        done = subprocess.run(kernel.as_text_command(saved), shell=True, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        if done.returncode != 0:
                            modules[source] = None
                        else:
                            modules[source] = os.path.join(work, "module-%d.ll" % len(modules))
                            with open(modules[source], "wb") as handle:
                                handle.write(done.stdout)
                    if modules.get(source) is None:
                        return "its unit did not compile to intermediate code"
                    try:
                        return shape(modules[source], symbol)
                    except Exception as why:  # the reader's refusal, of whatever kind, is the cause
                        said = str(why)
                        if said.startswith("the reader stopped: "):
                            return "its reach is not read: " + said.split(": ", 1)[1].split(",")[0].split(":")[0]
                        return "its reach is not read: " + type(why).__name__
                init_text = init_stretch(os.environ.get("SHIPPED_VMLINUX", os.path.join(tree, "vmlinux")))
                if init_text is None:
                    print("the shipped kernel does not say where its start-only code lies: none is left out for it", flush=True)
                for symbol, row in modelled_rows.items():
                    source = row["source"]
                    if symbol in have:
                        left["given by another part"] = left.get("given by another part", 0) + 1
                        continue
                    if source not in pristine:
                        path = os.path.join(tree, source)
                        if not os.path.isfile(path):
                            left["unit is not a file"] = left.get("unit is not a file", 0) + 1
                            continue
                        with open(path, encoding="utf-8") as handle:
                            pristine[source] = handle.read()
                    where = shipped.get(symbol, [])
                    if len(where) != 1 or not where[0][2]:
                        left["not one global function in the shipped kernel"] = left.get("not one global function in the shipped kernel", 0) + 1
                        continue
                    if init_text and init_text[0] <= where[0][0] < init_text[1]:
                        left["in the code freed after start"] = left.get("in the code freed after start", 0) + 1
                        continue
                    if times_defined(pristine[source], symbol) != 1:
                        left["not written out once in its unit"] = left.get("not written out once in its unit", 0) + 1
                        continue
                    # A body whose brace is on its head's own line is one the reader of sources
                    # does not see, so it would stay beside the model (run 48881188513: four
                    # duplicate symbols, each still defined by its unit).
                    if re.search(r"(?m)^[^\s#/*].*\b%s\s*\([^;\n]*\{" % re.escape(symbol), pristine[source]):
                        left["written out on one line in its unit"] = left.get("written out on one line in its unit", 0) + 1
                        continue
                    # The kernel's one definition must be this unit's: a weak one that another
                    # unit overrides is not the function the kernel runs, and taking its place
                    # would give two (run 48878299049: "duplicate symbol", eleven of them).
                    built = os.path.join(tree, os.path.splitext(source)[0] + ".o")
                    if built not in strong_in:
                        strong_in[built] = None
                        if os.path.isfile(built):
                            said_ = subprocess.run([os.environ.get("NM", "llvm-nm"), "--defined-only", built], capture_output=True, text=True).stdout
                            strong_in[built] = {l_.split()[-1] for l_ in said_.splitlines() if len(l_.split()) >= 3 and l_.split()[-2] == "T"}
                    if strong_in[built] is not None and symbol not in strong_in[built]:
                        left["not the strong definition of its unit"] = left.get("not the strong definition of its unit", 0) + 1
                        continue
                    rows[symbol] = dict(row, original_bytes=where[0][1])
                    objects[symbol] = modelled_objects[symbol][0]
                    shared_units[modelled_objects[symbol][0]] = (modelled_objects[symbol][2], modelled_objects[symbol][1])
                    shapes[symbol] = modelled_shapes[symbol]
                    # The memory its pointer arguments reach, read from the kernel's own code as for
                    # the batch's other functions, so that it is watched; where that reading
                    # refuses, it stays compared on its return value only, and is said to be.
                    if row.get("unwatched_pointers"):
                        reach = modelled_reach(source, symbol)
                        if isinstance(reach, dict):
                            shapes[symbol] = reach
                            rows[symbol]["unwatched_pointers"] = False
                            reach_said["watched"] = reach_said.get("watched", 0) + 1
                        else:
                            reach_said[reach] = reach_said.get(reach, 0) + 1
                    good.append((source, symbol))
                # One definition of each function in the kernel: an object holds every function of
                # its chunk, and those left as C are still in the kernel's own code (run
                # 48875028995: "duplicate symbol: noop_llseek"). They are made local to the object
                # and take another name, as the hand object's are.
                set_aside_modelled = 0
                for object_ in sorted(shared_units):
                    named = kernel.sh(["llvm-nm", "--defined-only", "--extern-only", object_])
                    extra = sorted({line.split()[-1] for line in named.splitlines() if line.split()} - {s_ for s_, o_ in objects.items() if o_ == object_})
                    for start in range(0, len(extra), 200):
                        part = extra[start:start + 200]
                        kernel.sh(["llvm-objcopy"] + ["--localize-symbol=" + s_ for s_ in part] + [object_])
                        kernel.sh(["llvm-objcopy"] + [f"--redefine-sym={s_}={s_}__modelled_kept" for s_ in part] + [object_])
                    set_aside_modelled += len(extra)
                print("the modelled objects keep to themselves: %d functions left as C" % set_aside_modelled, flush=True)
                print("the modelled functions' pointer memory: " + json.dumps(reach_said), flush=True)
                print("the modelled functions linked: %d; left as C: %s" % (sum(1 for s in objects.values() if s in shared_units), json.dumps(left)), flush=True)
            for source, symbol in good:
                rows[symbol]["body_lines"] = body_lines(pristine[source], symbol)

            built_other = {}

            relinks = {}
            base_commit = tree_commit(tree)

            def linked(chosen, label):
                taken = {}
                for source, symbol in good:
                    taken.setdefault(source, []).append(symbol)
                for source, symbols in taken.items():
                    with open(os.path.join(tree, source), "w", encoding="utf-8", newline=NL) as handle:
                        handle.write(kernel.variant(pristine[source], symbols, "taken") if chosen else together(pristine[source], symbols))
                added = pristine_makefile.rstrip(NL) + NL
                shared = set()
                for _, symbol in good if chosen else []:
                    if chosen[symbol] in shared_units:
                        if chosen[symbol] in shared:
                            continue
                        shared.add(chosen[symbol])
                        name_, unit_rs = shared_units[chosen[symbol]]
                        stale = os.path.join(tree, HOME, name_ + ".o")
                        if os.path.exists(stale):
                            os.remove(stale)
                        shutil.copy(chosen[symbol], os.path.join(tree, HOME, name_ + ".o_shipped"))
                        shutil.copy(unit_rs, os.path.join(tree, HOME, name_ + ".rs.txt"))
                        with open(os.path.join(tree, HOME, "." + name_ + ".o.cmd"), "w", encoding="utf-8") as handle:
                            handle.write(f"source_{HOME}/{name_}.o := {HOME}/{name_}.rs.txt" + NL + f"deps_{HOME}/{name_}.o := " + chr(92) + NL)
                        added += f"obj-y += {name_}.o" + NL
                        continue
                    if chosen[symbol] == hand_object:
                        # One object holds every hand-translated function: it is added once.
                        if hand_object in shared:
                            continue
                        shared.add(hand_object)
                        name_ = "translated_hand"
                        stale = os.path.join(tree, HOME, name_ + ".o")
                        if os.path.exists(stale):
                            os.remove(stale)
                        shutil.copy(hand_object, os.path.join(tree, HOME, name_ + ".o_shipped"))
                        shutil.copy(hand_rs, os.path.join(tree, HOME, name_ + ".rs.txt"))
                        with open(os.path.join(tree, HOME, "." + name_ + ".o.cmd"), "w", encoding="utf-8") as handle:
                            handle.write(f"source_{HOME}/{name_}.o := {HOME}/{name_}.rs.txt" + NL + f"deps_{HOME}/{name_}.o := " + chr(92) + NL)
                        added += f"obj-y += {name_}.o" + NL
                        continue
                    name_ = ident(symbol)
                    stale = os.path.join(tree, HOME, name_ + ".o")
                    if os.path.exists(stale):
                        os.remove(stale)
                    shutil.copy(chosen[symbol], os.path.join(tree, HOME, name_ + ".o_shipped"))
                    # This release names an object by its sources, read from a command file
                    # beside it; a shipped object's is written here, as the lane does for a module.
                    shutil.copy(os.path.join(work, symbol, "boundary.rs"), os.path.join(tree, HOME, name_ + "_entry.rs.txt"))
                    shutil.copy(os.path.join(work, symbol, "lifted_model.rs"), os.path.join(tree, HOME, name_ + "_model.rs.txt"))
                    with open(os.path.join(tree, HOME, "." + name_ + ".o.cmd"), "w", encoding="utf-8") as handle:
                        handle.write(f"source_{HOME}/{name_}.o := {HOME}/{name_}_entry.rs.txt" + NL
                                     + f"deps_{HOME}/{name_}.o := " + chr(92) + NL
                                     + f"  {HOME}/{name_}_model.rs.txt " + chr(92) + NL)
                    added += f"obj-y += {name_}.o" + NL
                with open(home_makefile, "w", encoding="utf-8", newline=NL) as handle:
                    handle.write(added)
                # The relink as a step: κ of the base tree, its configuration, every file written
                # into it for this link (edited sources, Makefile, objects) and the build command.
                written = sorted(set([home_makefile] + [os.path.join(tree, source) for source in taken]
                                     + [os.path.join(tree, HOME, f) for f in os.listdir(os.path.join(tree, HOME))
                                        if f.endswith((".o_shipped", ".rs.txt", ".o.cmd"))]))
                inputs = {"tree": kstore.tree(base_commit, os.path.join(tree, ".config"))}
                for path in written:
                    inputs["file:" + os.path.relpath(path, tree).replace(os.sep, "/")] = kstore.b3_file(path)
                tool = "builtin.py@%s;%s;%s" % (kstore.git_blob(__file__), make,
                                               subprocess.run(["clang", "--version"], stdout=subprocess.PIPE, text=True).stdout.splitlines()[0])
                key = kstore.step_key("relink", inputs, tool)
                out = os.path.join(work, "unit-out", label + ".vmlinux")
                warnings_file = out + ".warnings"
                # The second link exists to show the build reproducible: it never reads the store.
                if label != "model-again" and kstore.counted("relink", kstore.recall(key, {"vmlinux": out, "warnings": warnings_file})):
                    with open(warnings_file, encoding="utf-8") as handle:
                        warned = [line for line in handle.read().split(NL) if line]
                    print(f"{label}: relink settled before (step {key})", flush=True)
                else:
                    said = kernel.sh(make, cwd=tree, env=env)
                    # What the kernel's own checker of objects says of the objects it did not make.
                    warned = [line for line in said.splitlines() if ("lifted_" in line or "translated_" in line) and ("warning" in line.lower() or "objtool" in line)]
                    shutil.copy(os.path.join(tree, "vmlinux"), out)
                    kernel.sh(["llvm-strip", "--strip-debug", out])
                    with open(warnings_file, "w", encoding="utf-8") as handle:
                        handle.write(NL.join(warned) + NL)
                    if label != "model-again":
                        settled = kstore.settle(key, {"vmlinux": out, "warnings": warnings_file})
                        print(f"{label}: kernel {settled['vmlinux']}, step {key}", flush=True)
                relinks[label] = key
                os.remove(warnings_file)
                for line in warned[:20]:
                    print("the build said: " + line)
                now = symbols_of(out)
                for _, symbol in good:
                    places = now.get(symbol, [])
                    if len(places) != 1:
                        raise RuntimeError(f"{label}: the linked kernel has {len(places)} functions named {symbol}")
                    if label == "model":
                        rows[symbol]["linked_bytes"] = places[0][1]
                at = [now[symbol][0] for _, symbol in good]
                low, high = min(a for a, _, _ in at), max(a + size for a, size, _ in at)
                inside = sum(1 for where in now.values() for a, _, _ in where if low <= a < high)
                print(f"{label}: the batch's {len(at)} functions lie in a stretch of {high - low} bytes that holds {inside} functions in all", flush=True)
                if label == "model":
                    # The kernel was compiled again for this link. What else changed: every
                    # function whose length is not the shipped kernel's, or that came or went.
                    ours = {n: sorted(size for _, size, _ in w) for n, w in shipped.items()}
                    theirs = {n: sorted(size for _, size, _ in w) for n, w in now.items()}
                    moved = other_changes(ours, theirs, {symbol for _, symbol in good}, set(chosen.values()))
                    built_other["changed"] = moved
                    print("functions whose length differs from the shipped kernel's: %d: %s" % (len(moved), " ".join(moved[:40])))
                return len(warned)

            # The original to compare with: the kernel's own code for each function, kept out
            # of its callers, so that it is called exactly where the model's is.
            linked(None, "original")
            warned = linked(objects, "model")
            if flawed:
                changed = dict(objects)
                changed[flawed] = kernel.kernel_object(os.path.join(work, flawed), os.path.join(work, flawed, "defect_model.rs"), "defect", flawed)
                linked(changed, "defect")
            if b.get("core"):
                # The same link again from the same inputs: the record says whether the image is the same.
                linked(objects, "model-again")
                provenance(work, tree, rows, [symbol for _, symbol in good],
                           os.path.join(work, "unit-out", "model.vmlinux"), os.path.join(work, "unit-out", "model-again.vmlinux"),
                           objects=set(objects.values()), relink=relinks.get("model"))
                os.remove(os.path.join(work, "unit-out", "model-again.vmlinux"))
            built = {"entries": [symbol for _, symbol in good], "defect": flawed, "build_warnings": warned, "changed": built_other.get("changed", [])}
            for _, symbol in good:
                rows[symbol]["lockstep"] = "built"
    finally:
        for source, text in pristine.items():
            with open(os.path.join(tree, source), "w", encoding="utf-8", newline=NL) as handle:
                handle.write(text)
        with open(home_makefile, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(pristine_makefile)
    entries = built.get("entries", [])
    # The original's own code as a program of this machine, for calls whose inputs the original
    # run never saw (randomness in the guest may part the runs): built after the source is restored.
    for symbol in entries:
        if rows[symbol].get("unwatched_pointers"):
            rows[symbol]["replay"] = "not built: its pointer arguments' memory is not watched"
            continue
        program, why = replay_build(tree, rows[symbol]["source"], symbol, shapes[symbol], os.path.join(work, "unit-out", "replay"))
        rows[symbol]["replay"] = "built" if program else why
        print(f"{symbol}: replay of the original: {rows[symbol]['replay']}", flush=True)
    watches = [f"{at}:{param}:{size}" for at, symbol in enumerate(entries) for param, size in shapes[symbol]["watched"]]
    # The harness writes which entry a call was, and its numbers, only for an entry with
    # something watched: one that reads no memory is given a watch of no bytes.
    watches += [f"{at}:0:0" for at, symbol in enumerate(entries) if not shapes[symbol]["watched"]]
    described = {"name": name, "source": ", ".join(sorted({s for s, _ in functions})), "module": "vmlinux",
                 "entries": entries, "defect": built.get("defect"), "watches": watches,
                 "shapes": {symbol: shapes[symbol] for symbol in entries}, "workload": b["workload"], "boot": b.get("boot", "distribution"),
                 "build_warnings": built.get("build_warnings", 0), "asked": len(functions),
                 "changed": built.get("changed", []), "translated": translating,
                 "files": b.get("files", []), "planted": flawed_translation[1] if flawed_translation else None,
                 "core": bool(b.get("core")), "functions_in_kernel": b.get("functions_in_kernel", 0)}
    with open(os.path.join(work, "batch.json"), "w", encoding="utf-8") as handle:
        json.dump(described, handle, indent=1)
    for symbol, row in rows.items():
        with open(os.path.join(work, "rows", "row-" + symbol + ".json"), "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=1)
    print(json.dumps(described))


def places(work, leg, vmlinux):
    """The harness's options for one leg: the stretch of addresses that holds every function of
    the batch in this kernel, and each function's entry, in the batch's order."""
    with open(os.path.join(work, "batch.json"), encoding="utf-8") as handle:
        b = json.load(handle)
    found = symbols_of(vmlinux)
    at = []
    # In the shipped kernel the batch's functions are scattered over the whole kernel, and the
    # recorder watches one stretch: there only the first function is watched.
    watched = b["entries"][:1] if leg == "shipped" else b["entries"]
    for symbol in watched:
        if len(found.get(symbol, [])) != 1:
            sys.exit(f"{leg}: {len(found.get(symbol, []))} functions named {symbol} in {vmlinux}")
        at.append(found[symbol][0])
    lo, hi = min(a for a, _, _ in at), max(a + size for a, size, _ in at)
    inside = sum(1 for name, where in found.items() for a, _, _ in where if lo <= a < hi)
    with open(os.path.join(work, leg + ".places.json"), "w", encoding="utf-8") as handle:
        json.dump({"leg": leg, "span_bytes": hi - lo, "own_bytes": sum(size for _, size, _ in at),
                   "functions_inside": inside, "entries": len(at)}, handle)
    watches = [w for w in b["watches"] if int(w.split(":")[0]) < len(at)]
    # The clocks stand still only inside the batch's own functions: the stretch may hold
    # thousands of others (in the original's kernel, all of the kernel between them), and a
    # loop there that waits on the clock would never end (run 48956949824).
    print("--unit %x:%x " % (lo, hi) + " ".join("--entry %x" % a for a, _, _ in at)
          + "".join(" --own %x:%x" % (a, a + size) for a, size, _ in at) + "".join(" --watch " + w for w in watches))


def verdict(work, runs):
    """The lane's own comparison of recorded calls, with what is particular to vmlinux said
    before it."""
    with open(os.path.join(work, "batch.json"), encoding="utf-8") as handle:
        b = json.load(handle)
    if b.get("core"):
        parts = {}
        for symbol in b["entries"]:
            with open(os.path.join(work, "rows", "row-" + symbol + ".json"), encoding="utf-8") as handle:
                row = json.load(handle)
            part = row.get("part", "certified (projected by LexLean)")
            count, lines = parts.get(part, (0, 0))
            parts[part] = (count + 1, lines + row.get("body_lines", 0))
        total = int(b.get("functions_in_kernel", 0)) or 1
        print(f"### {b['name']}: the core kernel with every LexLean-derived function in one relink" + NL)
        print("Configuration B. Certified: Rust that LexLean projected from a model lifted by machine from the kernel's own compiled code. "
              "Translated: Rust that this track's translator wrote from a checked LexLean model (\"translated from the checked model, tested "
              "against the original kernel\"); never projected, certified or verified by LexLean. Every model matches its function by test, not proof." + NL)
        print("| Part | Functions | Share of B's %d functions | Body lines |" % total + NL + "|---|---|---|---|")
        for part, (count, lines) in sorted(parts.items()):
            print(f"| {part} | {count} | {100.0 * count / total:.2f}% | {lines} |")
        count = sum(c for c, _ in parts.values())
        print(f"| all LexLean-derived | {count} | {100.0 * count / total:.2f}% | {sum(l for _, l in parts.values())} |" + NL)
        # Boot and workload, by leg: guest instructions and host seconds on the lockstep core
        # (the track's own x86-64 core, not QEMU), from each run's trace.
        print("| Leg | Ran to its end | Guest instructions | Host seconds |" + NL + "|---|---|---|---|")
        for leg in ("baseline-1", "original", "model", "defect"):
            said = {}
            path = os.path.join(runs, leg + ".trace")
            for line in open(path, encoding="utf-8", errors="replace") if os.path.isfile(path) else []:
                words = line.split()
                if len(words) >= 2:
                    said[words[0]] = words[1]
            status = os.path.join(runs, leg + ".status")
            ended = open(status).read().strip() == "0" if os.path.isfile(status) else False
            print(f"| {leg} | {'yes' if ended else 'no'} | {said.get('instructions', '-')} | {said.get('seconds', '-')} |")
        print()
        if b.get("boot") == "shell":
            print("What the boot exercises, and what it does not. The machine boots B from its own image, mounts the "
                  "virtio disk's ext4 root and opens a shell on it on the serial console; it does not start the "
                  "distribution or log in, because B has no user IDs, futexes, terminals or clock for them. Exercised: "
                  "the kernel's entry and console, virtio-blk, ext4 (create, write, read, list, checksum, rename, "
                  "remove, flush, read-only remount), ELF programs and the parsing paths of the library commands. Not "
                  "exercised: networking (B has no internet protocols; those commands fail quietly), terminals, login, "
                  "more than one user, the real-time clock. A leg is judged only on the lines its workload expects. "
                  "This is not a boot of the distribution." + NL)
    elif b.get("translated"):
        print(f"### {b['name']}: {len(b['entries'])} functions built into the kernel, translated from the checked model, tested against the original kernel" + NL)
        print(("Each function's Rust was translated from a LexLean model lifted by machine from the kernel's own compiled code "
               "and checked by the released LexLean; the lifted model, its Rust and the kernels stay inside the run. "
               if b.get("files") else "Each function's Rust was translated from a hand-written LexLean model that the released LexLean checked. ") +
              "It is a translation and a test: nothing here is projected, certified, verified or built by LexLean, and the model "
              "matches the function by test, not proof. The kernel itself (vmlinux) was linked again "
              "with the translated object in place of the originals. The modules, the root and the first program are the oracle's own, unchanged. "
              f"The planted defect is in the translator (`{b.get('planted')}`), not in the model." + NL)
    else:
        print(f"### {b['name']}: {len(b['entries'])} of {b['asked']} functions built into the kernel, from lifted models" + NL)
        print("The kernel itself (vmlinux) was linked again with each function's lifted object in place of its original. "
              "The modules, the root and the first program are the oracle's own, unchanged." + NL)
    for leg in ("shipped", "original", "model", "defect"):
        path = os.path.join(work, leg + ".places.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                p = json.load(handle)
            print(f"- The {leg}'s kernel: the batch's functions are {p['own_bytes']} bytes in a stretch of {p['span_bytes']} bytes "
                  f"that holds {p['functions_inside']} functions in all. The guest's clocks stand still inside that stretch.")
    print(f"- Lines of the build's output that name a lifted object as a warning: {b['build_warnings']}.")
    others = [n for n in b.get("changed", []) if n not in b["entries"]]
    print(f"- The kernel was compiled again from the same source for this link. Functions whose length differs from the shipped kernel's, "
          f"other than the batch's own: {len(others)}" + (" (" + ", ".join("`%s`" % n for n in others[:12]) + (", ..." if len(others) > 12 else "") + ")." if others else "."))

    def record(leg):
        path = os.path.join(runs, leg + ".record")
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as handle:
            return handle.read()

    twice = record("baseline-1") is not None and record("baseline-1") == record("baseline-2")
    print("- The shipped kernel, run twice: " + ("the same record both times." if twice else "NOT the same record."))
    same = record("original") is not None and record("original") == record("model")
    print("- The whole machine's record (console, block requests, disk, how it stopped), original against model: "
          + ("the same." if same else "not the same. Addresses in the kernel moved; the calls below are compared by value."))
    print("- The original below is the kernel's own code for each function, compiled from the same source but kept out of "
          "its callers, so that it is called exactly where the model's is. The shipped kernel folds some calls into their callers." + NL)
    # Calls one function of the batch made to another are set apart before anything is compared.
    top = runs.rstrip("/\\") + "-top"
    nested = split_calls(runs, top)
    print("- Calls made from inside another function of the batch, set apart and not compared (the model may "
          "compute them inline): " + ", ".join(f"{leg} {count}" for leg, count in sorted(nested.items())) + "." + NL)
    runs = top
    sys.stdout.flush()
    # The table only: this verdict's own assertions, below, decide the job.
    kernel.lockstep(work, runs, judge=False)
    print()
    # Where the original and the model were asked different things (randomness in the guest
    # parts the runs), each recorded call is put to the original's own code, compiled for this
    # machine, and its answer compared. The replay is first held to the original run's own calls.
    def leg_calls(leg, entry):
        path = os.path.join(runs, leg + ".calls")
        if not os.path.isfile(path):
            return []
        with open(path, encoding="utf-8", errors="replace") as handle:
            return [words for words in (line.rstrip("\r\n").split(" ") for line in handle)
                    if len(words) >= 8 and words[6] == "e%d" % entry]
    for entry, symbol in enumerate(b["entries"]):
        program = os.path.join(work, "unit-out", "replay", symbol)
        row_path = os.path.join(work, "rows", "row-" + symbol + ".json")
        with open(row_path, encoding="utf-8") as handle:
            row = json.load(handle)
        if not os.path.isfile(program):
            continue
        shape_ = b["shapes"][symbol]
        held = replayed(program, leg_calls("original", entry), shape_, entry)
        row["replay_of_original"] = "%d of %d of the original run's calls answered alike" % (held[1], held[0])
        if not row.get("lockstep", "").startswith("DIFFERS") and symbol != b.get("defect"):
            pass
        elif held[0] and held[1] == held[0]:
            asked, agree, first = replayed(program, leg_calls("model", entry), shape_, entry)
            row["replay_of_model"] = "%d of %d agree" % (agree, asked)
            if row.get("lockstep", "").startswith("DIFFERS"):
                row["lockstep_as_run"] = row["lockstep"]
                if asked and agree == asked:
                    row["lockstep"] = ("%d calls agree, each put to the original's own code (the runs were asked different "
                                       "things: %s)" % (asked, row["lockstep_as_run"]))
                else:
                    row["lockstep"] = "DIFFERS on the original's own code at call %s of %d (%s)" % (first, asked, row["lockstep_as_run"])
            if symbol == b.get("defect"):
                d_asked, d_agree, _ = replayed(program, leg_calls("defect", entry), shape_, entry)
                row["defect_as_run"] = row.get("defect_in_kernel")
                stopped = str(row["defect_as_run"]).startswith("caught: the exercise did not finish")
                row["defect_in_kernel"] = ("caught: %d of %d calls differ from the original's own code" % (d_asked - d_agree, d_asked)
                                           + ("; the defect's kernel also did not finish the exercise" if stopped else "")
                                           if d_asked > d_agree else
                                           "caught: the exercise did not finish (its %d recorded calls agree with the original's own code)" % d_asked
                                           if stopped else "NOT caught: its %d calls agree with the original's own code" % d_asked)
        else:
            row["replay"] = "the replay does not answer as the original run did: " + row["replay_of_original"]
        print(f"- `{symbol}` replayed: original run {row['replay_of_original']}"
              + (f"; model {row['replay_of_model']}" if "replay_of_model" in row else "")
              + (f"; planted defect {row['defect_in_kernel']}" if symbol == b.get("defect") else "") + ".")
        with open(row_path, "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=1)
    print()

    # What this job asserts. Every line of a record is a call that was read, the shipped
    # kernel's calls are all among the original's, every function's calls agree, and the
    # planted defect is caught.
    failures = [] if twice else ["the shipped kernel's two runs differ"]
    entries, shapes = b["entries"], b["shapes"]
    read = {}
    for leg in ("baseline-1", "original", "model"):
        path = os.path.join(runs, leg + ".calls")
        found, recorded_lines, unread = kernel.calls_of(path, shapes, entries)
        if unread:
            failures.append(f"{leg}: {unread} of {recorded_lines} recorded lines not read as a call")
        if found is None:
            failures.append(f"{leg}: no record of calls")
            continue
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = sum(1 for line in handle if line.strip())
        calls = sum(len(c) for c in found.values())
        print(f"- {leg}: {lines} lines recorded, {calls} read as calls of the batch.")
        if lines != calls or not calls:
            failures.append(f"{leg}: {lines} lines recorded but {calls} read as calls")
        if leg != "baseline-1":
            print("  " + ", ".join(f"`{s}` {len(found[s])}" for s in entries))
        read[leg] = found
    if "baseline-1" in read and "original" in read:
        for symbol in entries[:1]:
            known = set(read["original"][symbol])
            shipped_calls = read["baseline-1"][symbol]
            absent = sum(1 for call in shipped_calls if call not in known)
            print(f"- `{symbol}` in the shipped kernel: {len(shipped_calls)} calls recorded (the ones not folded into a caller); "
                  f"{len(shipped_calls) - absent} are also among the original's {len(read['original'][symbol])}, {absent} are not.")
            if absent:
                failures.append(f"{symbol}: {absent} of the shipped kernel's calls are not among the original's")
    agreed, idle, undecided, compared = [], [], [], 0
    returns_only, compared_returns = [], 0
    for symbol in entries:
        with open(os.path.join(work, "rows", "row-" + symbol + ".json"), encoding="utf-8") as handle:
            row = json.load(handle)
        said = re.match(r"(\d+) calls agree", row.get("lockstep", ""))
        if said and row.get("unwatched_pointers") and row.get("compared_on") != "touched":
            # Its pointer arguments' memory was not watched: only what it returned was compared.
            returns_only.append(symbol)
            compared_returns += int(said.group(1))
        elif said:
            agreed.append(symbol)
            compared += int(said.group(1))
        elif row.get("lockstep", "").startswith("not exercised"):
            # In the kernel and linked, but this exercise never called it: nothing is shown of it.
            idle.append(symbol)
        elif row.get("lockstep", "").startswith("NOT DECIDED: no call was asked the same"):
            # Called in both runs, but never asked the same thing: nothing is shown of it either.
            undecided.append(symbol)
        else:
            failures.append(f"{symbol}: {row.get('lockstep')}")
        if symbol == b.get("defect") and not row.get("defect_in_kernel", "").startswith("caught"):
            failures.append(f"{symbol}: planted defect {row.get('defect_in_kernel')}")
    for symbol in entries if b.get("translated") or b.get("core") else []:
        with open(os.path.join(work, "rows", "row-" + symbol + ".json"), encoding="utf-8") as handle:
            row = json.load(handle)
        print(f"- `{symbol}`: model `{row.get('model', 'root')}` (LexLean declaration ID {row.get('lexlean_id', 'not read')[:30]}; "
              f"translator's own hash {row.get('model_id', '-')[:23]}), {row.get('lockstep')}"
              + (" (compared on return value only, memory not watched)" if row.get("unwatched_pointers") else "")
              + (f"; planted defect {row.get('defect_in_kernel')}" if symbol == b.get("defect") else "") + ".")
    print(f"- Of the {len(entries)} functions linked from their models: {len(agreed)} were called and agree on every call "
          f"asked the same in both runs ({compared} calls compared, 0 differ); {len(idle)} were never called by this exercise, "
          f"so nothing is shown of them"
          + (" (" + ", ".join("`%s`" % s for s in idle) + ")." if idle else "."))
    if undecided:
        print(f"- Called in both runs but never asked the same thing, so nothing is shown of them: {len(undecided)} ("
              + ", ".join("`%s`" % s for s in undecided) + ").")
    if returns_only:
        print(f"- Compared on return value only, memory not watched: {len(returns_only)} functions with pointer arguments "
              f"({compared_returns} calls, 0 differ in what they returned). They are not in the count above.")
    if not agreed and not returns_only:
        failures.append("no function was called")
    if not b.get("defect"):
        failures.append("no planted defect was built")
    print()
    if failures:
        for failure in failures:
            print("- FAILED: " + failure + ".")
        sys.stdout.flush()
        sys.exit(1)
    print(f"- Asserted: every recorded line read as a call; no function that was called differs; the planted defect is caught.")


# The rows' free text (LexLean's, rustc's and clang's words) as it may leave the run: every
# `backtick span` and any token over 40 characters taken out, as Kernel units' keep.masked does,
# so no lifted or kernel text reaches an artifact. Identities (κ, symbols, addresses) are kept.
FREE_TEXT = ("checked", "differential", "defect", "not_reused", "stopped", "translated_from", "cause", "lockstep")


def masked(text):
    return re.sub(r"\S{41,}", "...", re.sub(r"`[^`]*`", "`...`", str(text)))


def masked_rows(source, target):
    """Every row of SOURCE into TARGET with its free text masked."""
    os.makedirs(target, exist_ok=True)
    for name in sorted(os.listdir(source)):
        with open(os.path.join(source, name), encoding="utf-8") as handle:
            row = json.load(handle)
        for field in FREE_TEXT:
            if isinstance(row.get(field), str):
                row[field] = masked(row[field])
        if isinstance(row.get("causes"), dict):
            row["causes"] = {masked(k): v for k, v in row["causes"].items()}
        with open(os.path.join(target, name), "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=1, sort_keys=True)


def main(argv):
    if len(argv) == 3 and argv[1] == "names":
        print(json.dumps([b["name"] for b in queue_of(argv[2])]))
    elif len(argv) == 7 and argv[1] == "batch":
        import atexit
        atexit.register(kstore.report)  # each memo's hits and misses, at the end, however it ends
        batch(*argv[2:7])
    elif len(argv) == 5 and argv[1] == "places":
        places(argv[2], argv[3], argv[4])
    elif len(argv) == 4 and argv[1] == "verdict":
        verdict(argv[2], argv[3])
    elif len(argv) == 4 and argv[1] == "masked-rows":
        masked_rows(argv[2], argv[3])
    elif len(argv) == 2 and argv[1] == "planted":
        planted()
    else:
        sys.exit("usage: builtin.py names QUEUE | batch QUEUE NAME TREE WORK REGISTER | places WORK LEG KERNEL | verdict WORK RUNS | planted")


if __name__ == "__main__":
    main(sys.argv)
