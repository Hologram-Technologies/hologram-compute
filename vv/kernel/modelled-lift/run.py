#!/usr/bin/env python3
"""Lift, check and compare, inside one job.

    run.py selftest IR CALLS WORK            the lifter's own functions, through LexLean and Lean
    run.py ten SPECS ORDER CALLS WORK        the trial's ten kernel functions (run in the kept tree)
    run.py survey ORDER WORK OUT.md OUT.tsv  every function compiled into this kernel (run in its tree)
    run.py tested ORDER WORK LANE PART OF KEPT.tsv OUT.md
                                             what lifts, run beside the kernel's compiled function

`selftest` and `ten` lift the named functions, hold the module to `lexlean check`, build the
generated Lean with the driver and run each function on its calls file; then they plant a defect
(one constant of each raised by one) and every function must show at least one differing call.
`survey` lifts everything, counts what lifts and why the rest does not, and holds what lifts to
`lexlean check` in bundles.

What leaves the job: names, counts, causes, keys. Lifted text of a kernel function is derived
from the kernel and stays in WORK.
"""
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "census"))
import asm  # noqa: E402
import lift  # noqa: E402
import module  # noqa: E402

NL, TAB = chr(10), chr(9)
ROUNDS = 8
WORDS = "modelled, agrees with the kernel's compiled function on generated inputs"


FIRST_DIFFER = {}  # mark -> the line of its first differing call, from the last run_bundle
STUBBED = {}  # mark -> how many of its calls had an import answered by a stub
HARNESS = {}  # mark -> calls where the original took a segmentation fault and the model returned
MODEL_SECONDS = int(os.environ.get("MODEL_SECONDS", "120"))


def measured(texts, record, calls_path):
    """footprint.measure in a child process with a hard limit: its alarm cannot stop one long
    arithmetic step, a killed child can."""
    import footprint
    reader, writer = multiprocessing.Pipe(duplex=False)

    def child():
        try:
            writer.send(footprint.measure(texts, record, calls_path))
        except BaseException as error:  # noqa: BLE001 - said in the cell
            writer.send(f"not measured: {type(error).__name__}")

    worker = multiprocessing.get_context("fork").Process(target=child)
    worker.start()
    answer = reader.recv() if reader.poll(footprint.SECONDS + 30) else "not measured: out of time"
    worker.kill()
    worker.join()
    return answer


def diagnosed(texts, record, calls_path, number):
    """diagnose.diagnose in a child process with a hard limit, as for the footprint."""
    import diagnose
    reader, writer = multiprocessing.Pipe(duplex=False)

    def child():
        try:
            writer.send(diagnose.diagnose(texts, record, calls_path, number))
        except BaseException as error:  # noqa: BLE001 - said in the cell
            writer.send(f"not diagnosed: {type(error).__name__}")

    worker = multiprocessing.get_context("fork").Process(target=child)
    worker.start()
    answer = reader.recv() if reader.poll(60) else "not diagnosed: out of time"
    worker.kill()
    worker.join()
    return answer


def run(argv, cwd=None, check=True, lifted=False):
    """lifted: what this prints may quote lifted text, so on failure only the driver's and the
    table's own errors are shown whole; of anything else, the place and no more."""
    done = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and done.returncode != 0:
        if lifted:
            lines = done.stdout.splitlines()
            for at, line in enumerate(lines):
                if "Driver.lean" in line or "Table.lean" in line:
                    print(NL.join(row[:300] for row in lines[at:at + 8]))
                elif re.match(r"^(error|warning)", line):
                    print(re.sub(r"(:\d+:\d+:).*", r" (text withheld)", line)[:200])
        else:
            print(done.stdout[-6000:])
        raise SystemExit(f"failed: {' '.join(argv)}")
    return done.returncode, done.stdout


def project(work, name, text):
    """A copy of the LexLean project holding one module. Returns (folder, check passed, what check said)."""
    folder = os.path.join(work, name)
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(os.path.join(HERE, "project"), folder, ignore=shutil.ignore_patterns(".lexlean", ".lake", "Lifted.lex.tex"))
    os.makedirs(os.path.join(folder, "src"), exist_ok=True)
    with open(os.path.join(folder, "src", "Lifted.lex.tex"), "w", encoding="utf-8", newline=NL) as out:
        out.write(text)
    code, said = run(["lexlean", "check"], cwd=folder, check=False)
    return folder, code == 0, said.strip()


def plain(said):
    """What check said, without any line of the module it may quote."""
    kept = [line for line in said.splitlines() if re.match(r"^(error|warning|checked)\b", line)]
    return " / ".join(kept[:3])[:400]


def compare(work, name, final, symbols, calls):
    """Check, build and run. Returns (check passed, what it said, symbol -> counts)."""
    text = module.module([record["text"] for record in final])
    folder, passed, said = project(work, name, text)
    if not passed:
        return False, plain(said), {}
    _, modules = run(["lexlean", "lean-modules"], cwd=folder)
    start = modules.index("{")
    with open(os.path.join(folder, "lean-modules.json"), "w", encoding="utf-8") as out:
        out.write(modules[start:])
    with open(os.path.join(folder, "lifted.json"), "w", encoding="utf-8") as out:
        json.dump([{key: value for key, value in record.items() if key != "text"} for record in final], out)
    space = os.path.join(folder, "lean")
    os.makedirs(space, exist_ok=True)
    run([sys.executable, os.path.join(HERE, "workspace.py"), os.path.join(folder, "lean-modules.json"), os.path.join(folder, "lifted.json"), space] + list(symbols))
    run(["lake", "build", "modelled"], cwd=space, lifted=True)
    counts = {}
    for symbol in symbols:
        path = os.path.join(calls, symbol + ".calls")
        if not os.path.exists(path):
            counts[symbol] = None
            continue
        _, said_run = run([os.path.join(space, ".lake", "build", "bin", "modelled"), symbol, path], check=False)
        found = re.search(r"calls (\d+) agree (\d+) differ (\d+) no-claim (\d+) trapped (\d+)", said_run)
        counts[symbol] = tuple(int(part) for part in found.groups()) if found else None
        if not found:
            print(f"the driver said, of {symbol}: {said_run[-300:]}")
    return True, plain(said), counts


def both(work, units, roots, calls, first_defect=None):
    """The true lift and the planted defects for the root functions. units: [(index, text)]."""
    symbols = [symbol for _, symbol in roots]
    own = {}
    records = []
    for index, text in units:
        lifted, refused = lift.lift_unit(text, index)
        records += lifted
        for symbol, cause in refused.items():
            own[(index, symbol)] = cause
    final, held, _ = lift.assemble(records, roots)
    by_mark = {(record["unit"], record["symbol"]): record for record in final}
    rows = {symbol: {"lifted": (mark in by_mark), "cause": own.get(mark) or held.get(mark) or ("" if mark in by_mark else "not in these sources")}
            for mark, symbol in zip(roots, symbols)}
    for mark, symbol in zip(roots, symbols):
        if mark in by_mark:
            rows[symbol].update(blocks=by_mark[mark]["blocks"], loops=by_mark[mark]["loops"], notes=by_mark[mark]["notes"])
        elif rows[symbol]["cause"] == lift.HELD:
            # name what it calls that did not lift, and why (names and causes only)
            record = next((r for r in records if (r["unit"], r["symbol"]) == mark), None)
            parts = []
            for callee, _ in (record["calls"] if record else []):
                why = [cause for (unit, symbol_), cause in list(own.items()) + list(held.items()) if symbol_ == callee]
                if why:
                    parts.append(f"{callee}: {why[0]}")
                elif not any(r["symbol"] == callee for r in records):
                    parts.append(f"{callee}: not in these sources")
            rows[symbol]["cause"] += " (" + "; ".join(parts) + ")"
    lifted_symbols = [symbol for symbol in symbols if rows[symbol]["lifted"]]
    passed, said, counts = compare(work, "true", final, lifted_symbols, calls) if lifted_symbols else (False, "nothing lifted", {})
    for symbol in lifted_symbols:
        rows[symbol]["check"] = passed
        rows[symbol]["counts"] = counts.get(symbol)
    print(f"lexlean check, the lifted module: {said}")

    # planted defects: raise one constant of each function by one; where no call shows it, the
    # next constant; where the function has no constant left of its own (it only calls), a
    # constant of a function it calls, and the row says whose.
    called = {record["symbol"]: [callee for callee, _ in record["calls"]] for record in final}
    site = {symbol: [symbol, (first_defect or {}).get(symbol, 0), [symbol]] for symbol in lifted_symbols}  # where, which, tried
    for round_ in range(ROUNDS):
        if not site or not passed:
            break
        wanted = {}
        for where, which, _ in site.values():
            wanted.setdefault(where, which)
        records = []
        for index, text in units:
            lifted, _ = lift.lift_unit(text, index, wanted)
            records += lifted
        final_defect, _, _ = lift.assemble(records, roots)
        planted = {record["symbol"]: record["defect"] for record in final_defect}
        ok, said_defect, counts = compare(work, f"defect{round_}", final_defect, list(site), calls)
        for symbol in list(site):
            where, which, tried = site[symbol]
            if wanted.get(where) != which:
                continue  # another row holds this place this round
            got = counts.get(symbol) if ok else None
            rows[symbol].setdefault("tried", []).append(which if where == symbol else f"{where} {which}")
            if got and got[2] > 0 and planted.get(where) and wanted.get(where) == which:
                rows[symbol]["defect"] = (planted[where] + ("" if where == symbol else f", in `{where}` which it calls"), got[2], got[0])
                del site[symbol]
            elif planted.get(where) and wanted.get(where) == which:
                site[symbol][1] += 1
            else:
                # no such constant there: on to a function it calls that has not been tried
                following = [callee for at in tried for callee in called.get(at, []) if callee not in tried]
                if following:
                    site[symbol] = [following[0], 0, tried + [following[0]]]
                else:
                    site[symbol][1] += 1
        if not ok:
            print(f"lexlean check, a module with planted defects: {said_defect}")
    return rows


def table(rows, order):
    """The comparison's columns are the projected lane's own, so the two tables read together;
    what is the lifter's alone follows them."""
    out = ["| Function | Calls | Agree | Differ | Outside the model's claim | Did not return (not judged) | Planted defect: calls that catch it | Verdict | Lifted | Blocks | Loops | `lexlean check` | The planted defect |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    failed = []
    for symbol in order:
        row = rows[symbol]
        if not row["lifted"]:
            out.append(f"| `{symbol}` | | | | | | | not lifted | refused: {row['cause']} | | | | |")
            failed.append(f"{symbol}: refused: {row['cause']}")
            continue
        counts = row.get("counts")
        defect = row.get("defect")
        problem = None
        if not row.get("check"):
            problem = "the lifted module does not pass lexlean check"
        elif not counts:
            problem = "no calls were compared"
        elif counts[2] > 0 or counts[1] == 0:
            problem = f"{counts[2]} calls differ, {counts[1]} agree"
        elif not defect:
            problem = "no call catches a planted defect"
        if problem:
            failed.append(f"{symbol}: {problem}")
        cells = [str(part) for part in counts] if counts else ["no calls file", "", "", "", ""]
        out.append(f"| `{symbol}` | {' | '.join(cells)} | {defect[1] if defect else 0} | {'FAILS: ' + problem if problem else 'agrees'} | "
                   f"by machine | {row['blocks']} | {row['loops']} | {'passes' if row.get('check') else 'REFUSED'} | "
                   f"{defect[0] if defect else 'none caught; tried constants ' + str(row.get('tried', []))} |")
    return NL.join(out), failed


def notes_of(rows, order):
    out = []
    for symbol in order:
        for note in rows[symbol].get("notes", []):
            out.append(f"- `{symbol}`: {note}")
    return NL.join(out)


def selftest():
    ir, calls, work = sys.argv[2:5]
    import selftest as own
    text = open(ir, encoding="utf-8").read()
    order = list(own.SPECS)
    rows = both(work, [(0, text)], [(0, symbol) for symbol in order], calls, own.DEFECTS)
    made, failed = table(rows, order)
    print(made)
    if failed:
        print(NL + "FAILED" + NL + NL.join(failed))
        raise SystemExit(1)


def compile_unit(command):
    import census
    done = subprocess.run(census.as_text_command(command), shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if done.returncode != 0:
        raise SystemExit("a source did not compile again: " + done.stderr.decode(errors="replace")[-400:])
    return done.stdout.decode(errors="replace")


def ten():
    import census
    specs, order_path, calls, work = sys.argv[2:6]
    machine = [line.strip() for line in open(order_path) if line.strip()]
    chosen, _ = census.sources(machine)
    wanted = []  # (name, source, with)
    for raw in open(specs, encoding="utf-8"):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        words = raw.split()
        if raw[0] in " " + TAB:
            if words[0] == "with":
                wanted[-1][2].extend(words[1:])
            continue
        wanted.append((words[0], os.path.normpath(words[1]), []))
    sources = []
    for _, source, more in wanted:
        for path in [source] + [os.path.normpath(p) for p in more]:
            if path not in sources:
                sources.append(path)
    units = []
    for index, source in enumerate(sources):
        if source not in chosen:
            raise SystemExit(f"{source} is not compiled into this kernel")
        units.append((index, compile_unit(chosen[source][2])))
    roots = [(sources.index(source), name) for name, source, _ in wanted]
    order = [name for name, _, _ in wanted]
    rows = both(work, units, roots, calls)
    made, failed = table(rows, order)
    keys = {}
    for index, text in units:
        for record in census.read_module(text, sources[index]):
            if (index, record["name"]) in roots:
                keys[record["name"]] = record["key"][:32]
    print("### The trial's ten functions, lifted by machine" + NL)
    print("Source of the calls: made on the host on generated inputs (the direct step). None was recorded in the kernel." + NL)
    print("Each function's intermediate code from this kernel's build, lifted to a formal LexLean definition by `vv/kernel/modelled-lift/lift.py`, held to `lexlean check`, and run by compiled Lean on the calls the direct step recorded of the same function compiled for the host. Nothing is proved; a row with no differing call is \"" + WORDS + "\"." + NL)
    print(made + NL)
    print("What each lifted definition takes for granted:" + NL + (notes_of(rows, order) or "- nothing beyond the form") + NL)
    with open(os.path.join(work, "modelled-ten.tsv"), "w", encoding="utf-8", newline=NL) as out:
        for name in order:
            row = rows[name]
            good = row["lifted"] and row.get("check") and row.get("counts") and row["counts"][2] == 0 and row["counts"][1] > 0 and row.get("defect")
            out.write(f"{keys.get(name, '')}{TAB}{name}{TAB}{'lifted by machine; ' + WORDS if good else ''}{NL}")
    if failed:
        print("FAILED" + NL + NL.join("- " + line for line in failed))
        raise SystemExit(1)


# ---- the survey ------------------------------------------------------------------------------

def survey_one(job):
    import census
    index, source, command = job
    try:
        done = subprocess.run(census.as_text_command(command), shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode != 0:
            return index, source, None, None, None, done.stderr.decode(errors="replace")[-300:]
        text = done.stdout.decode(errors="replace")
        facts = [{key: record[key] for key in ("name", "file", "line", "lines", "key", "body", "form", "internal", "wants")} | {"size": sum(record["operations"].values())} for record in census.read_module(text, source)]
        lifted, refused = lift.lift_unit(text, index)
        # inline assembly: which templates each function holds, which one stopped it, and each
        # template in plain words (the text itself stays here)
        inside = {}
        templates = lift.templates_of(text, inside)
        words = {mark: (asm.describe(asm.read(*pair)), asm.lowers(asm.read(*pair)) or "") for mark, pair in templates.items()}
        for fact in facts:
            fact["asm"] = [(mark,) + words[mark] for mark in inside.get(fact["name"], [])]
            fact["stopped"] = lift.ASM_STOPPED.get((index, fact["name"]))
        return index, source, facts, lifted, refused, None
    except Exception as problem:  # the count must name what it could not read
        return index, source, None, None, None, repr(problem)


def check_timed(job):
    import time
    work, name, texts = job
    folder = os.path.join(work, name)
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(os.path.join(HERE, "project"), folder, ignore=shutil.ignore_patterns(".lexlean", ".lake", "Lifted.lex.tex"))
    os.makedirs(os.path.join(folder, "src"), exist_ok=True)
    with open(os.path.join(folder, "src", "Lifted.lex.tex"), "w", encoding="utf-8", newline=NL) as out:
        out.write(module.module(texts))
    started = time.time()
    subprocess.run(["lexlean", "check"], cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    span = time.time() - started
    shutil.rmtree(folder, ignore_errors=True)
    return span


def check_bundle(job):
    work, name, texts = job
    folder, passed, said = project(work, name, module.module(texts))
    shutil.rmtree(folder, ignore_errors=True)
    return passed, plain(said)


def survey():
    import census
    order_path, work, out_path, tsv_path = sys.argv[2:6]
    machine = [line.strip() for line in open(order_path) if line.strip()]
    chosen, assembly = census.sources(machine)
    jobs = [(index, source, command) for index, (source, (_, _, command)) in enumerate(sorted(chosen.items()))]
    with multiprocessing.get_context("fork").Pool(os.cpu_count() or 2) as pool:
        results = pool.map(survey_one, jobs, chunksize=4)
    unread = [(source, problem) for _, source, facts, _, _, problem in results if facts is None]
    for source, problem in unread[:10]:
        print(f"NOT READ: {source}: {problem}")
    assert not unread, f"{len(unread)} sources could not be read"

    records, own, fact_of = [], {}, {}
    for index, source, facts, lifted, refused, _ in results:
        records += lifted
        for symbol, cause in refused.items():
            own[(index, symbol)] = cause
        for fact in facts:
            fact_of[(index, fact["name"])] = fact
    final, held, holds = lift.assemble(records)
    # the hand-written base, as if given: each routine stands in for the kernel's, by name and
    # number of arguments; nothing of its text is needed to count what it releases
    BASE = {"kfree": 1, "mutex_lock": 1}
    stand_ins = [{"unit": -1, "symbol": symbol, "name": "base_" + symbol, "internal": False, "calls": [], "arguments": count, "text": "",
                  "globals_own": [], "accesses": [], "passes": []} for symbol, count in BASE.items()]
    with_base = [record for record in lift.assemble(records + stand_ins)[0] if record["unit"] != -1]
    final_marks = {(record["unit"], record["symbol"]): record for record in final}

    # the census's own rule for one function seen in many sources
    kept, seen = [], set()
    for index, source, facts, _, _, _ in results:
        for fact in facts:
            mark = (fact["file"], fact["line"], fact["name"]) if fact["file"] else (source, fact["name"])
            if mark in seen:
                continue
            seen.add(mark)
            kept.append((index, fact))
    total = len(kept)
    total_lines = sum(fact["lines"] for _, fact in kept)

    status = {}
    for index, fact in kept:
        mark = (index, fact["name"])
        if mark in final_marks:
            status[mark] = ("lifted", "")
        elif mark in own:
            status[mark] = ("refused", own[mark])
        elif mark in held:
            status[mark] = ("held", held[mark])
        else:
            status[mark] = ("refused", "not read as a function")

    # what lifts, through lexlean check, in bundles that each hold what they call
    by_mark = final_marks
    calls_of = {}
    exported = {}
    for record in final:
        if not record["internal"]:
            exported.setdefault(record["symbol"], record["unit"])
    for mark, record in by_mark.items():
        found = []
        for symbol, _ in record["calls"]:
            found.append((record["unit"], symbol) if (record["unit"], symbol) in by_mark else (exported[symbol], symbol))
        calls_of[mark] = found
    position = {(record["unit"], record["symbol"]): at for at, record in enumerate(final)}

    def closure(marks):
        todo, got = list(marks), set()
        while todo:
            mark = todo.pop()
            if mark in got:
                continue
            got.add(mark)
            todo.extend(calls_of[mark])
        return sorted(got, key=position.get)

    wanted = [(index, fact["name"]) for index, fact in kept if status[(index, fact["name"])][0] == "lifted"]
    bundles, current, size = [], [], 0
    for mark in wanted:
        current.append(mark)
        size += len(by_mark[mark]["text"])
        if size > 300000:
            bundles.append(current)
            current, size = [], 0
    if current:
        bundles.append(current)
    checked = {}
    said_of = {}
    round_ = 0
    while bundles and round_ < 12:
        jobs = [(work, f"b{round_}_{at}", [by_mark[m]["text"] for m in closure(bundle)]) for at, bundle in enumerate(bundles)]
        with multiprocessing.get_context("fork").Pool(4) as pool:
            answers = pool.map(check_bundle, jobs)
        following = []
        for bundle, (passed, said) in zip(bundles, answers):
            if passed:
                for mark in bundle:
                    checked[mark] = True
            elif len(bundle) == 1:
                checked[bundle[0]] = False
                said_of[bundle[0]] = said
            else:
                half = len(bundle) // 2
                following += [bundle[:half], bundle[half:]]
        bundles = following
        round_ += 1
    for bundle in bundles:
        for mark in bundle:
            checked[mark] = False
            said_of[mark] = "not settled in twelve rounds of halving"

    # what one check costs: a few hundred lifted functions, each alone with what it calls
    import time
    sample = [mark for mark in wanted if checked.get(mark)][::max(1, len(wanted) // 300)][:300]
    started = time.time()
    with multiprocessing.get_context("fork").Pool(4) as pool:
        spans = pool.map(check_timed, [(work, f"t{at}", [by_mark[m]["text"] for m in closure([mark])]) for at, mark in enumerate(sample)])
    wall = time.time() - started
    spans.sort()

    def tally(marks):
        return len(marks), sum(fact_of[mark]["lines"] for mark in marks)

    def row(label, marks):
        count, lines = tally(marks)
        return f"| {label} | {count:,} | {100 * count / total:.2f}% | {lines:,} | {100 * lines / max(total_lines, 1):.2f}% |"

    kept_marks = [(index, fact["name"]) for index, fact in kept]
    lifted_alone = [m for m in kept_marks if m not in own and status[m][1] != "not read as a function"]
    lifted_final = [m for m in kept_marks if status[m][0] == "lifted"]
    passing = [m for m in lifted_final if checked.get(m)]
    failing = [m for m in lifted_final if not checked.get(m)]
    out = []
    out.append("### The lifter over every function of this kernel" + NL)
    out.append(f"{len(results):,} C sources read ({assembly} assembly sources have no functions here). One function seen in many sources is one row, by the census's rule.{NL}")
    out.append("| | Functions | Share | Lines | Share |" + NL + "|---|---|---|---|---|")
    out.append(row("Every function", kept_marks))
    out.append(row("Lifts on its own (what it calls not yet asked)", lifted_alone))
    out.append(row("Lifts with everything it calls", lifted_final))
    out.append(row("of those, the lifted definition passes `lexlean check`", passing))
    out.append(row("of those, refused by `lexlean check`", failing))
    out.append("")
    if spans:
        out.append(f"What `lexlean check` costs, with no root and nothing proved: {len(spans)} lifted functions, each checked alone in a module with the helpers and what it calls, took "
                   f"{sum(spans) / len(spans):.2f} seconds each on average (median {spans[len(spans) // 2]:.2f}, slowest {spans[-1]:.2f}); four at a time, {wall / len(spans):.2f} seconds of the clock a function. "
                   f"Checked together in bundles the whole {len(lifted_final):,} went through in the same job." + NL)
    never = sorted(mark[1] for mark in kept_marks if status[mark][1] == lift.NEVER)
    out.append(f"Functions that never return, {len(never):,} of them, are not lifted; they are for a base written by hand: " + ", ".join(f"`{name}`" for name in never[:400]) + ("." if len(never) <= 400 else f", and {len(never) - 400} more.") + NL)
    out.append("A lifted definition here is a model nobody has run: no call of these functions was compared. Only the trial's ten are \"" + WORDS + "\"." + NL)
    causes = {}
    for mark in kept_marks:
        kind, cause = status[mark]
        if kind == "lifted":
            continue
        label = cause if kind == "refused" else ("calls a function that is not lifted" if cause == lift.HELD else cause)
        entry = causes.setdefault(label, [0, 0])
        entry[0] += 1
        entry[1] += fact_of[mark]["lines"]
    out.append("| Why a function is not lifted (first cause met) | Functions | Lines |" + NL + "|---|---|---|")
    for label, (count, lines) in sorted(causes.items(), key=lambda item: (-item[1][0], item[0])):
        out.append(f"| {label} | {count:,} | {lines:,} |")
    out.append("")
    # inline assembly, by template
    seen_templates = {}
    with_assembly = 0
    for index, fact in kept:
        with_assembly += bool(fact.get("asm"))
        for mark, said, why in fact.get("asm", []):
            entry = seen_templates.setdefault(mark, [said, why, 0, 0, 0, 0])
            entry[2] += 1
            entry[3] += fact["lines"]
            if fact.get("stopped") == mark:
                entry[4] += 1
                entry[5] += fact["lines"]
    ranked = sorted(seen_templates.items(), key=lambda item: (-item[1][2], item[0]))
    lowered = [entry for _, entry in ranked if not entry[1]]
    out.append(f"Inline assembly: {len(ranked):,} distinct templates (the template with its operand constraints) stand in {with_assembly:,} functions. "
               f"{len(lowered):,} templates are plain steps on registers and memory and are lowered; they stand in {sum(entry[2] for entry in lowered):,} places (a function counted once a template). "
               f"The {min(30, len(ranked))} commonest templates account for {sum(entry[2] for _, entry in ranked[:30]):,} of {sum(entry[2] for _, entry in ranked):,} places. "
               "A template is named by a hash of its text; the words are instruction names and operand counts, never the text." + NL)
    out.append("| Template | What it is | Lowered, or why not | Functions with it | Lines | Functions it stops | Lines |" + NL + "|---|---|---|---|---|---|---|")
    for mark, entry in ranked[:80]:
        out.append(f"| {mark} | {entry[0]} | {entry[1] or 'lowered'} | {entry[2]:,} | {entry[3]:,} | {entry[4]:,} | {entry[5]:,} |")
    out.append("")
    reasons = {}
    for _, entry in ranked:
        tally = reasons.setdefault(entry[1] or "lowered", [0, 0, 0])
        tally[0] += 1
        tally[1] += entry[2]
        tally[2] += entry[4]
    out.append("| Templates by what they are | Templates | Places | Functions stopped |" + NL + "|---|---|---|---|")
    for why, tally in sorted(reasons.items(), key=lambda item: -item[1][1]):
        out.append(f"| {why} | {tally[0]:,} | {tally[1]:,} | {tally[2]:,} |")
    out.append("")
    out.append("| The same, by body lines | Lines | Functions |" + NL + "|---|---|---|")
    for label, (count, lines) in sorted(causes.items(), key=lambda item: (-item[1][1], item[0])):
        out.append(f"| {label} | {lines:,} | {count:,} |")
    out.append("")

    # What holds back a function that lifts on its own: followed through the functions it calls
    # that also lift, down to the ones that do not. Those are the base to write by hand, in order.
    alone = {(record["unit"], record["symbol"]): record for record in records}
    refused_in = {}
    for (unit, symbol), cause in own.items():
        refused_in.setdefault(symbol, cause)
    open_in = {}
    for record in records:
        if not record["internal"]:
            open_in.setdefault(record["symbol"], record["unit"])

    def under(mark):
        """The functions that stop this one: (name, cause), through callees that lift."""
        todo, met, stops = [mark], set(), set()
        while todo:
            unit, symbol = todo.pop()
            if (unit, symbol) in met:
                continue
            met.add((unit, symbol))
            for callee, _ in alone[(unit, symbol)]["calls"]:
                if (unit, callee) in alone:
                    todo.append((unit, callee))
                elif (unit, callee) in own:
                    stops.add((callee, own[(unit, callee)]))
                elif callee in open_in:
                    todo.append((open_in[callee], callee))
                elif callee in refused_in:
                    stops.add((callee, refused_in[callee]))
                else:
                    stops.add((callee, "not compiled as C here (assembly, or not in this kernel)"))
        return stops

    waiting = [mark for mark in kept_marks if status[mark][0] == "held" and mark in alone]
    blocks = {}
    for mark in waiting:
        stops = under(mark)
        for stop in stops:
            entry = blocks.setdefault(stop, [0, 0, 0, 0])
            entry[0] += 1
            entry[1] += fact_of[mark]["lines"]
            if len(stops) == 1:
                entry[2] += 1
                entry[3] += fact_of[mark]["lines"]
    out.append(f"{len(waiting):,} functions lift on their own and wait for something they call. Followed through the functions that lift, they wait for {len(blocks):,} functions that do not. "
               "Writing one of those by hand frees the functions in its last two columns at once; the rest wait for others as well." + NL)
    for title, order in (("by functions", 0), ("by body lines", 1)):
        out.append(f"| What they wait for, {title} (why it is not lifted) | Functions waiting | Lines | Waiting for it alone | Lines |" + NL + "|---|---|---|---|---|")
        for (name, cause), entry in sorted(blocks.items(), key=lambda item: (-item[1][order], item[0]))[:40]:
            out.append(f"| `{name}` ({cause}) | {entry[0]:,} | {entry[1]:,} | {entry[2]:,} | {entry[3]:,} |")
        out.append("")
    # what blocks each body: the lifter's own first cause in it and in everything it calls,
    # through the call graph (the lifter's calls where it read the function, the census's call
    # targets where it refused it). A function stops at its first cause, so a second cause in the
    # same function is not seen: "would lift" is an upper bound.
    INTRINSIC_NAMES = {"memcpy", "memmove", "memset"}
    lifted_record = {(record["unit"], record["symbol"]): record for record in records}
    # every model that lifts with what it calls, with its census key, for structural.py (in the run only)
    with open(os.path.join(work, "lifted-final.json"), "w", encoding="utf-8") as handle:
        json.dump([dict(lifted_record[m], key=fact_of[m]["key"]) for m in lifted_final if m in lifted_record], handle)
    exported_any = {}
    for mark_, fact_ in fact_of.items():
        if not fact_.get("internal"):
            exported_any.setdefault(fact_["name"], mark_)
    NO_BODY = "calls a function with no C body in this kernel"

    def callees_of(mark_):
        if mark_ in lifted_record:
            names = [symbol for symbol, _ in lifted_record[mark_]["calls"]]
        else:
            names = [name_c for name_c in fact_of[mark_].get("wants", []) if name_c not in INTRINSIC_NAMES]
        found_ = []
        for name_c in names:
            target = (mark_[0], name_c) if (mark_[0], name_c) in fact_of else exported_any.get(name_c)
            found_.append(target if target else NO_BODY)
        return found_

    own_of = {}
    for mark_ in fact_of:
        if mark_ in own:
            own_of[mark_] = {own[mark_]}
        elif mark_ in lifted_record:
            own_of[mark_] = set()  # lifted on its own; anything holding it comes from what it calls
        else:
            own_of[mark_] = {"not read as a function"}
    edges = {mark_: callees_of(mark_) for mark_ in fact_of}
    blocked_by = {mark_: set(own_of[mark_]) | {c for c in edges[mark_] if c == NO_BODY} for mark_ in fact_of}
    changed = True
    while changed:
        changed = False
        for mark_ in fact_of:
            before = len(blocked_by[mark_])
            for callee in edges[mark_]:
                if callee != NO_BODY:
                    blocked_by[mark_] |= blocked_by[callee]
            changed |= len(blocked_by[mark_]) != before
    first_of_body = {}
    for mark_ in kept_marks:
        first_of_body.setdefault(fact_of[mark_]["body"], mark_)
    bodies_c = list(first_of_body.values())
    lifted_set = set(lifted_final)
    agree_c = sum(1 for m in bodies_c if (not blocked_by[m]) == (m in lifted_set))
    by_cause = {}
    for m in bodies_c:
        for cause_ in blocked_by[m]:
            entry = by_cause.setdefault(cause_, [0, 0, 0, 0])
            entry[0] += 1
            entry[1] += fact_of[m]["size"]
            if blocked_by[m] == {cause_}:
                entry[2] += 1
                entry[3] += fact_of[m]["size"]
    widths_c = {}
    for m in bodies_c:
        n_c = len(blocked_by[m])
        widths_c[min(n_c, 5)] = widths_c.get(min(n_c, 5), 0) + 1
    out.append(f"### What blocks each distinct body ({len(bodies_c):,} bodies)" + NL)
    out.append("A body is blocked by a cause when the cause is met in it or in anything it calls. Only the first cause the lifter meets in a function is known, so 'lifts if only this were removed' is an upper bound. "
               f"The graph agrees with the lifter on {agree_c:,} of {len(bodies_c):,} bodies (no cause exactly where it lifted)." + NL)
    out.append("| Cause | Bodies it blocks | Their instructions | Bodies blocked by it alone (lift if it went) | Their instructions |" + NL + "|---|---|---|---|---|")
    for cause_, (n_c, size_c, alone_c, alone_size_c) in sorted(by_cause.items(), key=lambda item: -item[1][0]):
        out.append(f"| {cause_} | {n_c:,} | {size_c:,} | {alone_c:,} | {alone_size_c:,} |")
    out.append("")
    out.append("| Causes blocking a body | Bodies |" + NL + "|---|---|")
    for n_c in sorted(widths_c):
        out.append(f"| {n_c if n_c < 5 else '5 or more'} | {widths_c[n_c]:,} |")
    out.append("")
    edges__c = [0, 10, 25, 50, 100, 250, 1000, 10 ** 9]

    def band_c(size_c):
        for low_c, high_c in zip(edges__c, edges__c[1:]):
            if size_c <= high_c:
                return f"{low_c + 1 if low_c else 0} to {high_c:,}" if high_c < 10 ** 9 else f"over {low_c:,}"

    def median_c(values_c):
        values_c = sorted(values_c)
        return values_c[len(values_c) // 2] if values_c else 0

    lifted_sizes = [fact_of[m]["size"] for m in bodies_c if m in lifted_set]
    other_sizes = [fact_of[m]["size"] for m in bodies_c if m not in lifted_set]
    out.append(f"Instructions per distinct body (IR instructions): lifted median {median_c(lifted_sizes)}, not lifted median {median_c(other_sizes)}." + NL)
    out.append("| Instructions | Lifted bodies | Not lifted bodies |" + NL + "|---|---|---|")
    for low_c, high_c in zip(edges__c, edges__c[1:]):
        name_c = band_c(high_c)
        out.append(f"| {name_c} | {sum(1 for s in lifted_sizes if band_c(s) == name_c):,} | {sum(1 for s in other_sizes if band_c(s) == name_c):,} |")
    out.append("")
    with open(os.path.join(os.path.dirname(out_path), "causes.tsv"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write("cause\tbodies blocked\tinstructions\tbodies blocked by it alone_c\tinstructions" + NL)
        for cause_, (n_c, size_c, alone_c, alone_size_c) in sorted(by_cause.items(), key=lambda item: -item[1][0]):
            handle.write(TAB.join([cause_, str(n_c), str(size_c), str(alone_c), str(alone_size_c)]) + NL)

    # a body's own cause only, as if every call to another kernel function were a boundary the
    # harness supplies: the bodies with none, and those with one (the first the lifter meets)
    own_count = {}
    free_own = 0
    for m in bodies_c:
        if not own_of[m]:
            free_own += 1
        else:
            cause_ = next(iter(own_of[m]))
            own_count[cause_] = own_count.get(cause_, 0) + 1
    out.append(f"With every call a boundary, a body is blocked only by its own instructions: {free_own:,} of {len(bodies_c):,} distinct bodies have no cause of their own (they lift once their calls are imports), {len(bodies_c) - free_own:,} have one (the first met; a second in the same body is not seen)." + NL)
    out.append("| A body's own first cause | Distinct bodies |" + NL + "|---|---|")
    for cause_, count_ in sorted(own_count.items(), key=lambda pair: -pair[1]):
        out.append(f"| {cause_} | {count_:,} |")
    out.append("")

    # which functions hold the most back: a body waits on every refused function it reaches (and
    # every callee with no C body, by name). Chosen greedily, each pick the function that alone
    # holds back the most bodies once the earlier picks are given (written by hand, say).
    waits = {mark_: ({mark_} if own_of[mark_] else set()) | {("no body", n) for n, c in zip(
        (lifted_record[mark_]["calls"] and [s for s, _ in lifted_record[mark_]["calls"]]) if mark_ in lifted_record else [n for n in fact_of[mark_].get("wants", []) if n not in INTRINSIC_NAMES],
        edges[mark_]) if c == NO_BODY} for mark_ in fact_of}
    changed = True
    while changed:
        changed = False
        for mark_ in fact_of:
            before = len(waits[mark_])
            for callee in edges[mark_]:
                if callee != NO_BODY:
                    waits[mark_] |= waits[callee]
            changed |= len(waits[mark_]) != before
    remaining = {m: set(waits[m]) for m in bodies_c if waits[m]}
    lifted_now = sum(1 for m in bodies_c if not waits[m])

    def label(item):
        if isinstance(item, tuple) and item and item[0] == "no body":
            return f"`{item[1]}` (no C body)"
        return f"`{fact_of[item]['name']}` ({next(iter(own_of[item]))})"

    out.append("| Pick | Function given | Bodies it alone then holds back | Bodies lifting after it |" + NL + "|---|---|---|---|")
    for pick in range(1, 41):
        sole = {}
        for m, items in remaining.items():
            if len(items) == 1:
                item = next(iter(items))
                sole[item] = sole.get(item, 0) + 1
        if not sole:
            # no body waits on one function alone: take the one the most remaining bodies reach
            for items in remaining.values():
                for item in items:
                    sole[item] = sole.get(item, 0) - 1
            if not sole:
                break
        best = max(sole, key=lambda item: (abs(sole[item]) if all(v < 0 for v in sole.values()) else sole[item], str(item)))
        for m in list(remaining):
            remaining[m].discard(best)
            if not remaining[m]:
                del remaining[m]
                lifted_now += 1
        out.append(f"| {pick} | {label(best)} | {sole[best]:,} | {lifted_now:,} |" if sole[best] > 0 else f"| {pick} | {label(best)} | none alone; reached by {-sole[best]:,} | {lifted_now:,} |")
    reach = {}
    for m in bodies_c:
        for item in waits[m]:
            reach[item] = reach.get(item, 0) + 1
    out.append("")
    out.append("| Function | Bodies that reach it (blocked by it, maybe among others) |" + NL + "|---|---|")
    for item, count in sorted(reach.items(), key=lambda pair: (-pair[1], str(pair[0])))[:30]:
        out.append(f"| {label(item)} | {count:,} |")
    out.append("")

    # bodies seen more than once: the census key is a hash of a function's normalised body, so
    # two functions with one key are one body under two names; with callees, one closure
    def twins(marks, closed=False):
        by_key = {}
        for mark in marks:
            key = tuple(sorted(fact_of[m]["body"] for m in closure([mark]))) if closed else fact_of[mark]["body"]
            by_key.setdefault(key, []).append(mark)
        extra = [mark for group in by_key.values() for mark in group[1:]]
        return len(by_key), len(extra), sum(fact_of[m]["lines"] for m in extra)

    every_keys = {}
    for mark in kept_marks:
        every_keys.setdefault(fact_of[mark]["body"], []).append(mark)
    every_extra = [mark for group in every_keys.values() for mark in group[1:]]
    lifted_distinct, lifted_extra, lifted_extra_lines = twins(lifted_final)
    closed_distinct, closed_extra, closed_extra_lines = twins(lifted_final, closed=True)
    out.append("| Bodies (body key: a hash of the normalised body, the function's own name taken out) | Functions | Distinct bodies | Functions whose body another has | Their lines |" + NL + "|---|---|---|---|---|")
    out.append(f"| Every function of the configuration | {len(kept_marks):,} | {len(every_keys):,} | {len(every_extra):,} | {sum(fact_of[m]['lines'] for m in every_extra):,} |")
    out.append(f"| Lifts with everything it calls | {len(lifted_final):,} | {lifted_distinct:,} | {lifted_extra:,} | {lifted_extra_lines:,} |")
    out.append(f"| the same, the bodies of everything it calls included | {len(lifted_final):,} | {closed_distinct:,} | {closed_extra:,} | {closed_extra_lines:,} |")
    out.append("")
    # what the translator (lane/translator) takes today: no call through a pointer and no address
    # the lifter made up (own stack, placed constant data), in the function or anything it calls.
    # Names only: symbol, unit, source, and the callees it needs with it. `run.py emit` lifts
    # these inside any job from the same kernel tree, so no lifted text leaves a run.
    source_of = {index: source for index, source, _, _, _, _ in results}

    def fits(record):
        return not record.get("indirect") and not any("made up" in note for note in record["notes"])

    takes = [mark for mark in lifted_final if all(fits(by_mark[m]) for m in closure([mark]))]
    # a function whose lifted definition differs from the kernel's compiled function, by a row of
    # the comparison (MODELLED_ROWS: a copy of the results branch's modelled/ folder), is left
    # out, and so is anything that calls one; matched by symbol and census key
    rows_folder = os.environ.get("MODELLED_ROWS", "")
    differing = set()
    if rows_folder and os.path.isdir(rows_folder):
        for folder_, _, names_ in os.walk(rows_folder):
            for name_ in names_:
                if name_.endswith(".tsv"):
                    for row in open(os.path.join(folder_, name_), encoding="utf-8"):
                        cells = row.rstrip(NL).split(TAB)
                        if len(cells) > 4 and cells[4] == "differs":
                            differing.add((cells[2], cells[1]))
        bad = {m for m in fact_of if (fact_of[m]["name"], fact_of[m]["key"][:32]) in differing}
        # a differing row whose key matches nothing here (another hash or build): fall back to its
        # symbol, the safe side, dropping every function of that name
        keys_here = {fact_of[m]["key"][:32] for m in fact_of}
        by_name_only = {name_ for name_, key_ in differing if key_ not in keys_here}
        bad |= {m for m in fact_of if fact_of[m]["name"] in by_name_only}
        before_ = len(takes)
        dropped_self = sum(1 for m in takes if m in bad)
        takes = [mark for mark in takes if not any(m in bad for m in closure([mark]))]
        out.append(f"Left out of the list because a comparison row says the lifted definition differs from the kernel's compiled function: {dropped_self:,} functions, "
                   f"and {before_ - len(takes) - dropped_self:,} more that call one ({len(differing):,} differing rows read from MODELLED_ROWS)." + NL)
        names_here = {fact_of[m]["name"] for m in fact_of}
        unmatched = sum(1 for name_, key_ in differing if name_ in names_here and not any(fact_of[m]["key"][:32] == key_ for m in fact_of if fact_of[m]["name"] == name_))
        if unmatched:
            # the same symbol with another census key: another tree, compiler or hash; said
            out.append(f"WARNING: {unmatched:,} differing rows name a function of this tree under another census key (another build, compiler or hash); they were matched by symbol alone, and every function of that name left out." + NL)
    else:
        out.append("No comparison rows given (MODELLED_ROWS unset or missing): nothing was left out for differing from the kernel's compiled function." + NL)
    with open(os.path.join(os.path.dirname(out_path) or ".", "translatable.tsv"), "w", encoding="utf-8", newline=NL) as handle:
        for mark in takes:
            record = by_mark[mark]
            inside = [m for m in closure([mark]) if m != mark]
            # symbol, unit, source, globals named (it and its callees), callees, then what an
            # entry needs: argument count, each argument's width (64 for a pointer), the width
            # returned (0 for void), which arguments are pointers, and the entry definition
            line = TAB.join([record["symbol"], str(mark[0]), source_of[mark[0]], str(len(record.get("globals", []))),
                             ",".join(f"{m[1]}@{m[0]}" for m in inside), str(record["arguments"]),
                             ",".join(str(width) for width in record["widths"]), str(record["returns"]),
                             ",".join(str(at) for at in record["pointers"]), record["name"]])
            handle.write(line + NL)
            print("TRANSLATABLE" + TAB + line)
    out.append(f"The translator takes today (no call through a pointer, no made-up address, in the function or its callees): {len(takes):,} of {len(lifted_final):,} "
               f"({sum(fact_of[m]['lines'] for m in takes):,} lines); {sum(1 for m in takes if by_mark[m].get('globals')):,} of them name a global." + NL)
    with open(os.path.join(os.path.dirname(out_path) or ".", "base.tsv"), "w", encoding="utf-8", newline=NL) as handle:
        for (name, cause), entry in sorted(blocks.items(), key=lambda item: (-item[1][0], item[0])):
            handle.write(f"{name}{TAB}{cause}{TAB}{entry[0]}{TAB}{entry[1]}{TAB}{entry[2]}{TAB}{entry[3]}{NL}")
    out.append("| Called by name and not lifted: the only such callee of this many functions | Functions |" + NL + "|---|---|")
    for symbol, count in sorted(holds.items(), key=lambda item: (-item[1], item[0]))[:25]:
        why = next((cause for (_, name), cause in own.items() if name == symbol), "not compiled in, or assembly")
        out.append(f"| `{symbol}` ({why}) | {count:,} |")
    out.append("")
    notes = {}
    for mark in lifted_final:
        for note in by_mark[mark]["notes"]:
            notes[note] = notes.get(note, 0) + 1
    out.append("| What lifted definitions take for granted | Functions |" + NL + "|---|---|")
    for note, count in sorted(notes.items(), key=lambda item: (-item[1], item[0])):
        out.append(f"| {note} | {count:,} |")
    out.append(f"| has a loop (fuel is the caller's; no bound is claimed) | {sum(1 for m in lifted_final if by_mark[m]['loops']):,} |")
    out.append("")
    # where memory accesses reach, by the origin of their address (lift.py, Function.origins)
    by_record = {(record["unit"], record["symbol"]): record for record in final}
    alone_only = {}
    for record in final:  # callees come first
        mine = all(origin == "argument" for _, origin in record["accesses"]) and set(record["passes"]) <= {"argument"}
        callees = [by_record.get((record["unit"], symbol)) or next((r for r in final if r["symbol"] == symbol and not r["internal"]), None) for symbol, _ in record["calls"]]
        alone_only[(record["unit"], record["symbol"])] = mine and all(callee is not None and alone_only.get((callee["unit"], callee["symbol"])) for callee in callees)
    tally = {}
    for record in final:
        for kind, origin in record["accesses"]:
            tally[origin] = tally.get(origin, 0) + 1
    touching = [m for m in lifted_final if any(by_record[m]["accesses"]) or by_record[m]["calls"]]
    untouched = [m for m in lifted_final if m not in touching]
    inside = [m for m in touching if alone_only.get(m)]
    out.append("")
    out.append(f"Where the memory accesses of the {len(lifted_final):,} functions that lift with everything they call reach, by where each address came from. "
               "A function fits an in-place parameter when it and everything it calls touch memory only through its arguments' own regions." + NL)
    out.append("| Of the functions that lift with everything they call | Functions | Lines |" + NL + "|---|---|---|")
    out.append(f"| touch no memory and call nothing | {len(untouched):,} | {sum(fact_of[m]['lines'] for m in untouched):,} |")
    out.append(f"| touch memory only through their arguments' regions, callees included | {len(inside):,} | {sum(fact_of[m]['lines'] for m in inside):,} |")
    out.append(f"| reach anything else (a global, the stack, a loaded pointer, constant data) | {len(touching) - len(inside):,} | {sum(fact_of[m]['lines'] for m in touching if m not in inside):,} |")
    out.append("")
    out.append("| Accesses, by where the address came from | Loads and stores |" + NL + "|---|---|")
    for origin, count in sorted(tally.items(), key=lambda item: -item[1]):
        out.append(f"| {origin} | {count:,} |")
    out.append("")
    marks_base = {(record["unit"], record["symbol"]) for record in with_base}
    released = [m for m in kept_marks if m in marks_base and m not in set(lifted_final)]
    out.append(f"With hand-written `kfree` and `mutex_lock` given (by name and number of arguments), {len(released):,} more functions "
               f"({sum(fact_of[m]['lines'] for m in released):,} lines) lift with everything they call: {len(lifted_final) + len(released):,} in all." + NL)
    out.append("| Functions that name a global variable (its address a parameter, its bytes in memory) | Functions | Lines |" + NL + "|---|---|---|")
    for label, marks in (("lift on their own", lifted_alone), ("lift with everything they call", lifted_final)):
        named = [m for m in marks if m in alone and alone[m].get("globals_own")]
        out.append(f"| {label} | {len(named):,} | {sum(fact_of[m]['lines'] for m in named):,} |")
    # forms: functions that differ only in constants, offsets and names (the census's rule)
    out.append("")
    out.append("| Forms (a function with its constants, offsets and names taken out) | Functions | Distinct forms | In the 100 largest forms | Lines | In the 1,000 largest forms | Lines |" + NL + "|---|---|---|---|---|---|---|")
    for label, marks in (("Every function", kept_marks), ("Lifts on its own", lifted_alone), ("Lifts with everything it calls", lifted_final),
                         ("Not lifted", [m for m in kept_marks if status[m][0] != "lifted"])):
        part = [fact_of[mark] for mark in marks]
        groups = census.forms_of(part)
        cells = []
        for most in (100, 1000):
            inside = [record for _, records in groups[:most] for record in records]
            cells += [f"{len(inside):,} ({100 * len(inside) / max(len(part), 1):.1f}%)", f"{sum(r['lines'] for r in inside):,} ({100 * sum(r['lines'] for r in inside) / max(sum(r['lines'] for r in part), 1):.1f}%)"]
        out.append(f"| {label} | {len(part):,} | {len(groups):,} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("The largest forms are counted within each row's own functions, so the rows do not add up.")
    if failing:
        out.append("")
        kinds = {}
        for mark in failing:
            said = re.sub(r"`[^`]*`", "`...`", said_of.get(mark, "?"))
            said = re.sub(r"-->.*", "", said)[:160]
            kinds[said] = kinds.get(said, 0) + 1
        out.append("| What `lexlean check` said of a refused definition | Functions |" + NL + "|---|---|")
        for said, count in sorted(kinds.items(), key=lambda item: -item[1])[:12]:
            out.append(f"| {said} | {count:,} |")
    text = NL.join(out) + NL
    with open(out_path, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(text)
    with open(tsv_path, "w", encoding="utf-8", newline=NL) as handle:
        for mark in sorted(kept_marks, key=lambda m: (fact_of[m]["key"], m[1])):
            kind, cause = status[mark]
            if kind == "lifted":
                word = "lifted by machine; passes check; not run" if checked.get(mark) else "lifted by machine; refused by check"
            else:
                word = ""
            handle.write(f"{fact_of[mark]['key'][:32]}{TAB}{mark[1]}{TAB}{word}{TAB}{'' if kind == 'lifted' else cause}{NL}")
    print(text)


# ---- every lifted function beside the kernel's compiled function ----------------------------

DEFECT_ROUNDS = 2
BUNDLE = 120000


def tested_one(job):
    """One source: its functions' facts, and its lifted records as they are and with constant
    0, 1... of every function raised by one."""
    import census
    index, source, command = job
    try:
        done = subprocess.run(census.as_text_command(command), shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode != 0:
            return index, source, None, None, None, done.stderr.decode(errors="replace")[-300:]
        text = done.stdout.decode(errors="replace")
        facts = [{key: record[key] for key in ("name", "file", "line", "lines", "key", "body")} for record in census.read_module(text, source)]
        lifted, refused = lift.lift_unit(text, index)
        wrong = [lift.lift_unit(text, index, which)[0] for which in range(DEFECT_ROUNDS)]
        return index, source, facts, lifted, wrong, None
    except Exception as problem:
        return index, source, None, None, None, repr(problem)


def digest_of(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


DIRECT_LIST = 12


def direct_batch(job):
    """The projected lane's direct step, as it stands, on one list of functions: symbol -> (the
    file of its calls or None, why not). A list that does not finish in time, or leaves no
    table, is cut in two and tried again, so one function that hangs costs only itself."""
    import signal
    lane, out, entries = job
    os.makedirs(out, exist_ok=True)
    spec = os.path.join(out, "specs.txt")
    with open(spec, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(NL.join(line for _, lines in entries for line in lines) + NL)
    said = open(os.path.join(out, "said.txt"), "w")  # stays in the job's work folder
    child = subprocess.Popen([sys.executable, os.path.join(lane, "vv", "kernel", "lift", "direct.py"), ".", out, spec],
                             stdout=said, stderr=subprocess.STDOUT, start_new_session=True)
    rows = None
    try:
        child.communicate(timeout=120 + 45 * len(entries))
        try:
            rows = {row["symbol"]: row for row in json.load(open(os.path.join(out, "recorded", "direct.json"), encoding="utf-8"))}
            why = ""
        except (OSError, ValueError):
            why = "the direct step left no table"
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except OSError:
            pass
        child.communicate()
        why = "the direct step did not finish in time (a call that does not return, or a build that hangs)"
    if rows is None:
        if len(entries) == 1:
            return {entries[0][0]: (None, why)}
        half = len(entries) // 2
        got = direct_batch((lane, out + "a", entries[:half]))
        got.update(direct_batch((lane, out + "b", entries[half:])))
        return got
    got = {}
    for symbol, _ in entries:
        row = rows.get(symbol)
        path = os.path.join(out, "recorded", symbol + ".calls")
        if row and row.get("ran") and os.path.exists(path):
            got[symbol] = (path, "")
        elif row:
            got[symbol] = (None, row.get("why") or ("something left outside: " + ", ".join(row.get("left", [])[:3]) if row.get("left") else "not run"))
        else:
            got[symbol] = (None, "the direct step gave no row")
    return got


def run_bundle(work, name, records, entries):
    """Check, build, and run each entry on its calls. entries: [(id, record name, calls path)].
    Returns (check passed, id -> counts or None)."""
    text = module.module([record["text"] for record in records])
    folder, passed, said = project(work, name, text)
    if not passed:
        return False, {}
    code, modules = run(["lexlean", "lean-modules"], cwd=folder, check=False)
    if code != 0:
        return False, {}
    with open(os.path.join(folder, "lean-modules.json"), "w", encoding="utf-8") as out:
        out.write(modules[modules.index("{"):])
    wanted = {record_name for _, record_name, _ in entries}
    with open(os.path.join(folder, "lifted.json"), "w", encoding="utf-8") as out:
        json.dump([dict({key: value for key, value in record.items() if key != "text"}, symbol=record["name"]) for record in records if record["name"] in wanted], out)
    space = os.path.join(folder, "lean")
    os.makedirs(space, exist_ok=True)
    run([sys.executable, os.path.join(HERE, "workspace.py"), os.path.join(folder, "lean-modules.json"), os.path.join(folder, "lifted.json"), space])
    code, _ = run(["lake", "build", "modelled"], cwd=space, check=False)
    counts = {}
    if code == 0:
        for mark, record_name, path in entries:
            # a lifted definition that does not return on a call must not hold the job (run
            # 48577273481 waited 3.5 hours on one); it is said, not counted
            try:
                done = subprocess.run([os.path.join(space, ".lake", "build", "bin", "modelled"), record_name, path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=MODEL_SECONDS)
            except subprocess.TimeoutExpired:
                counts[mark] = "out of time"
                print(f"out of time: {record_name} after {MODEL_SECONDS} s", flush=True)
                continue
            found = re.search(r"calls (\d+) agree (\d+) differ (\d+) no-claim (\d+) trapped (\d+)", done.stdout)
            first = re.search(r"first differing call: line (\d+)", done.stdout)
            FIRST_DIFFER[mark] = int(first.group(1)) if first else None
            stubbed = re.search(r"calls with a stub answer: (\d+)", done.stdout)
            STUBBED[mark] = int(stubbed.group(1)) if stubbed else 0
            harness = re.search(r"harness-segv (\d+)", done.stdout)
            HARNESS[mark] = int(harness.group(1)) if harness else 0
            counts[mark] = tuple(int(part) for part in found.groups()) if found else None
    shutil.rmtree(folder, ignore_errors=True)
    return code == 0, counts


def emit():
    """Lift the functions a list names, with everything they call, into one LexLean module.

        run.py emit ORDER LIST.tsv OUT

    ORDER is the same machine order the survey read (so unit numbers match); LIST is lines of
    `symbol<TAB>unit` (the survey's translatable.tsv will do). Writes OUT/Lifted.lex.tex (the
    prelude and every needed definition), OUT/records.json (each record without its text) and
    OUT/entries.tsv (symbol, unit, entry definition). Lifted text of kernel functions: keep OUT
    inside the run."""
    import census
    order_path, list_path, out = sys.argv[2:5]
    machine = [line.strip() for line in open(order_path) if line.strip()]
    chosen, _ = census.sources(machine)
    jobs = [(index, source, command) for index, (source, (_, _, command)) in enumerate(sorted(chosen.items()))]
    wanted = []
    for line in open(list_path, encoding="utf-8"):
        cells = line.rstrip(NL).split(TAB)
        if len(cells) >= 2 and cells[1].isdigit():
            wanted.append((int(cells[1]), cells[0]))
            for callee in (cells[4].split(",") if len(cells) > 4 and cells[4] else []):
                symbol, _, unit = callee.rpartition("@")
                wanted.append((int(unit), symbol))
    units = sorted({unit for unit, _ in wanted})
    with multiprocessing.get_context("fork").Pool(os.cpu_count() or 2) as pool:
        results = pool.map(survey_one, [jobs[unit] for unit in units], chunksize=1)
    unread = [(source, problem) for _, source, facts, _, _, problem in results if facts is None]
    if unread:
        raise SystemExit(f"{len(unread)} sources could not be read, first {unread[0]}")
    records = [record for result in results for record in result[3]]
    final = lift.assemble(records)[0]
    by_mark = {(record["unit"], record["symbol"]): record for record in final}
    missing = [mark for mark in wanted if mark not in by_mark]
    if missing:
        raise SystemExit(f"{len(missing)} listed functions do not lift here, first {missing[0]}: is this the survey's kernel, configuration and lifter?")
    chosen_marks = set(wanted)
    keep = [record for record in final if (record["unit"], record["symbol"]) in chosen_marks]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "Lifted.lex.tex"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(module.module([record["text"] for record in keep]))
    with open(os.path.join(out, "records.json"), "w", encoding="utf-8") as handle:
        json.dump([{key: value for key, value in record.items() if key != "text"} for record in keep], handle)
    with open(os.path.join(out, "entries.tsv"), "w", encoding="utf-8", newline=NL) as handle:
        for record in keep:
            handle.write(f"{record['symbol']}{TAB}{record['unit']}{TAB}{record['name']}{NL}")
    print(f"emitted {len(keep):,} definitions' functions ({len(set(wanted)):,} listed with their callees) into {out}")


def tested():
    import census
    import footprint
    import time
    began = time.time()
    budget = 60 * float(os.environ.get("TESTED_MINUTES", "200"))
    order_path, work, lane, part, parts, kept_path, out_path = sys.argv[2:9]
    part, parts = int(part), int(parts)
    machine = [line.strip() for line in open(order_path) if line.strip()]
    chosen, _ = census.sources(machine)
    sources = sorted(chosen)
    jobs = [(index, source, chosen[source][2]) for index, source in enumerate(sources)]
    with multiprocessing.get_context("fork").Pool(os.cpu_count() or 2) as pool:
        results = pool.map(tested_one, jobs, chunksize=4)
    unread = [(source, problem) for _, source, facts, _, _, problem in results if facts is None]
    assert not unread, f"{len(unread)} sources could not be read: {unread[:3]}"
    records, wrongs, fact_of = [], [[] for _ in range(DEFECT_ROUNDS)], {}
    for index, source, facts, lifted, wrong, _ in results:
        records += lifted
        for which in range(DEFECT_ROUNDS):
            wrongs[which] += wrong[which]
        for fact in facts:
            fact_of[(index, fact["name"])] = fact
    final, _, _ = lift.assemble(records)
    by_mark = {(record["unit"], record["symbol"]): record for record in final}
    position = {mark: at for at, mark in enumerate(by_mark)}
    exported = {}
    for record in final:
        if not record["internal"]:
            exported.setdefault(record["symbol"], record["unit"])
    calls_of = {mark: [(record["unit"], symbol) if (record["unit"], symbol) in by_mark else (exported[symbol], symbol) for symbol, _ in record["calls"]]
                for mark, record in by_mark.items()}

    def closure(marks):
        todo, got = list(marks), set()
        while todo:
            mark = todo.pop()
            if mark not in got:
                got.add(mark)
                todo.extend(calls_of[mark])
        return sorted(got, key=position.get)

    # one function seen in many sources is one row, by the census's rule
    kept, seen = [], set()
    for index, source, facts, _, _, _ in results:
        for fact in facts:
            mark = (fact["file"], fact["line"], fact["name"]) if fact["file"] else (source, fact["name"])
            if mark not in seen:
                seen.add(mark)
                if (index, fact["name"]) in by_mark:
                    kept.append((index, fact["name"]))
    # what a row is named by: the function, everything it calls, this lifter and the direct step
    # A row's answer depends on the kernel's compiled body (the direct step), the lifted text (the
    # model), and the programs that run and judge them; not on the rest of the lifter or of this
    # file. So the key is those: a change to the lifter that leaves a function's lifted text as it
    # was keeps its row, and only what changed is run again.
    stamp = digest_of("".join(open(os.path.join(HERE, name), encoding="utf-8").read() for name in ("prelude.lex", "Driver.lean", "workspace.py", "footprint.py", "evaluate.py"))
                      + os.environ.get("LANE_COMMIT", "") + f"model seconds {MODEL_SECONDS}; defect rounds {DEFECT_ROUNDS}; planted by lift {lift.DEFECT_FORM}")

    def row_key(mark):
        return digest_of(stamp + "".join((fact_of[m]["body"] if m in fact_of else "") + by_mark[m]["text"] for m in closure([mark])))[:32]

    def twin_key(mark):
        # the bodies of it and everything it calls, names taken out: one answer for all who share it
        return digest_of("".join(fact_of[m]["body"] if m in fact_of else by_mark[m]["text"] for m in closure([mark])))

    # parted by body, so one body's functions meet in one part and are run once
    mine = sorted((mark for mark in kept if int(fact_of[mark]["body"][:8], 16) % parts == part), key=lambda mark: (fact_of[mark]["body"], mark[1]))
    known = {}
    if os.path.exists(kept_path):
        for line in open(kept_path, encoding="utf-8"):
            cells = line.rstrip(NL).split(TAB)
            if len(cells) >= 5:
                known[cells[0]] = cells + [""] * (14 - len(cells))
    # The results branch: one file a finished row, named by its key, which a cache eviction
    # cannot take. Rows only: keys, a symbol, counts and a verdict.
    store = os.environ.get("ROWS_STORE")
    shelf = os.path.join(store, "modelled") if store else None
    if shelf and os.path.isdir(shelf):
        for folder, _, files in os.walk(shelf):
            for name in files:
                if name.endswith(".tsv"):
                    cells = open(os.path.join(folder, name), encoding="utf-8").read().rstrip(NL).split(TAB)
                    if len(cells) >= 5:
                        known[cells[0]] = cells + [""] * (14 - len(cells))
    stored = set(known)
    keys = {mark: row_key(mark) for mark in mine}
    twins_of = {mark: twin_key(mark) for mark in mine}
    import kstore
    for mark in mine:
        if keys[mark] not in known:
            kept_row = kstore.get("modelled", keys[mark])
            if kept_row:
                cells = kept_row.decode("utf-8").rstrip(NL).split(TAB)
                known[cells[0]] = cells + [""] * (14 - len(cells))

    def own(cells, mark):
        """A row answered for a key, said of this function: the key covers the bodies of it and
        everything it calls, so another function with the same bodies has the same answer."""
        return [keys[mark], fact_of[mark]["key"][:32], mark[1], str(fact_of[mark]["lines"])] + cells[4:]

    rows = {mark: own(known[keys[mark]], mark) for mark in mine if keys[mark] in known}
    # one function a key is run; the others with the same bodies take its row
    first_of, todo, twins = {}, [], []
    for mark in mine:
        if mark in rows:
            continue
        if twins_of[mark] in first_of:
            twins.append(mark)
        else:
            first_of[twins_of[mark]] = mark
            todo.append(mark)
    print(f"part {part} of {parts}: {len(mine)} lifted functions, {len(rows)} kept from an earlier run, {len(todo)} to run, "
          f"{len(twins)} with the same bodies as one of those", flush=True)

    # the direct step, a few lists at once; no list holds a name twice, since it names its files by name
    lists = []
    for mark in todo:
        unit, symbol = mark
        others = sorted({sources[m[0]] for m in closure([mark]) if m[0] != unit})
        lines = [f"{symbol} {sources[unit]}"] + ([f"  with {' '.join(others)}"] if others else [])
        for chunk in lists:
            if len(chunk) < DIRECT_LIST and all(other[1] != symbol for other, _ in chunk):
                chunk.append((mark, lines))
                break
        else:
            lists.append([(mark, lines)])
    direct = {}
    with multiprocessing.get_context("fork").Pool(os.cpu_count() or 2) as pool:
        jobs = [(lane, os.path.join(work, f"direct{at}"), [(mark[1], lines) for mark, lines in chunk]) for at, chunk in enumerate(lists)]
        for at, (chunk, got) in enumerate(zip(lists, pool.imap(direct_batch, jobs, chunksize=1))):
            for mark, _ in chunk:
                direct[mark] = got[mark[1]]
            if at % 10 == 9 or at + 1 == len(lists):
                print(f"direct list {at + 1} of {len(lists)}: {sum(1 for path, _ in direct.values() if path)} of {len(direct)} ran, {int(time.time() - began)} s", flush=True)
    print(f"the direct step ran {sum(1 for path, _ in direct.values() if path)} of {len(todo)}", flush=True)
    if len(todo) >= 20 and not any(path for path, _ in direct.values()):
        raise SystemExit("the direct step ran nothing at all: a fault of this job, and no row is kept from it")

    # compiled Lean on those calls, in bundles; then the same with constants raised
    wrong_marks = [{(record["unit"], record["symbol"]): record for record in lift.assemble(wrongs[which])[0]} for which in range(DEFECT_ROUNDS)]
    ready = [mark for mark in todo if direct[mark][0] and by_mark[mark]["arguments"] <= 6 and not by_mark[mark].get("globals")]
    bundles, current, size = [], [], 0
    for mark in ready:
        current.append(mark)
        size += sum(len(by_mark[m]["text"]) for m in closure([mark]))
        if size > BUNDLE:
            bundles.append(current)
            current, size = [], 0
    if current:
        bundles.append(current)
    true_counts, caught, planted_any, prints = {}, {}, {}, {}
    firsts, why_differs, stubbed_of, harness_of = {}, {}, {}, {}

    def row_of(mark):
        counts = true_counts.get(mark)
        path, why = direct[mark]
        if not path:
            verdict, cells = "not run", ["", "", "", "", "", "", "direct: " + (why or "not run")[:120]]
        elif by_mark[mark]["arguments"] > 6:
            verdict, cells = "not run", ["", "", "", "", "", "", "more than six arguments"]
        elif by_mark[mark].get("globals"):
            verdict, cells = "not run", ["", "", "", "", "", "", "its globals have no place in the calls yet"]
        elif counts == "out of time":
            verdict, cells = "not run", ["", "", "", "", "", "", f"the lifted definition did not finish in time ({MODEL_SECONDS} s on the calls)"]
        elif counts == "refused" or counts is None:
            verdict, cells = "not built", ["", "", "", "", "", "", "the generated Lean did not build or the driver gave no count"]
        else:
            if counts[2] > 0:
                verdict = "differs"
            elif harness_of.get(mark):
                # agreed with the coordinating session: a harness limit, never "differs"
                verdict = "the original trapped under the harness: segv"
            elif counts[1] == 0:
                verdict = "no claim"
            elif mark in caught:
                verdict = "modelled"
            elif not planted_any.get(mark):
                verdict = "modelled, no constant to plant"
            else:
                verdict = "agrees, defect not caught"
            if by_mark[mark].get("boundaries") and verdict.startswith("modelled"):
                # across call boundaries the claim is never more than this (agreed with Kernel units)
                verdict += ", with calls answered as recorded" if stubbed_of.get(mark) else ", with calls to the original kernel"
            cells = [str(part_) for part_ in counts] + [str(caught.get(mark, 0)), ""]
        # the twelfth cell is why it was not run; the thirteenth, where its accesses land (footprint.py)
        # the fourteenth, for a function that differs, what differs on its first differing call
        return [keys[mark], fact_of[mark]["key"][:32], mark[1], str(fact_of[mark]["lines"]), verdict] + cells + [prints.get(mark, ""), why_differs.get(mark, "")]

    def save():
        for mark in twins:
            if first_of[twins_of[mark]] in rows and mark not in rows:
                rows[mark] = own(rows[first_of[twins_of[mark]]], mark)
        with open(kept_path, "w", encoding="utf-8", newline=NL) as handle:
            for mark in mine:
                if mark in rows:
                    handle.write(TAB.join(rows[mark]) + NL)
        if not shelf:
            return
        fresh = 0
        for mark in mine:
            # a row is kept for good only when its answer is the function's, not this job's luck
            passing = ("left no table", "did not finish in time", "gave no row", "did not build")
            if mark in rows and rows[mark][0] not in stored and rows[mark][4] != "not built" and not any(word in rows[mark][11] for word in passing) and "out of time" not in rows[mark][12]:
                folder = os.path.join(shelf, rows[mark][0][:2])
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, rows[mark][0] + ".tsv"), "w", encoding="utf-8", newline=NL) as handle:
                    handle.write(TAB.join(rows[mark]) + NL)
                stored.add(rows[mark][0])
                kstore.put("modelled", rows[mark][0], (TAB.join(rows[mark]) + NL).encode("utf-8"))
                fresh += 1
        if fresh and os.environ.get("ROWS_PUSH"):
            done = subprocess.run(os.environ["ROWS_PUSH"], shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(f"stored {fresh} rows" + ("" if done.returncode == 0 else " (the push failed; kept for the next one)"), flush=True)
            if done.returncode:
                for line in done.stdout.splitlines()[-4:]:
                    print("stored: the push said " + line[:200], flush=True)

    for mark in todo:
        if mark not in ready:
            rows[mark] = row_of(mark)
    save()
    unreached = 0
    for at, bundle in enumerate(bundles):
        if time.time() - began > budget:
            unreached += len(bundle)
            continue
        inside = closure(bundle)
        entries = [(mark, by_mark[mark]["name"], direct[mark][0]) for mark in bundle]
        FIRST_DIFFER.clear()
        ok, counts = run_bundle(work, f"t{at}", [by_mark[m] for m in inside], entries)
        if not ok and len(bundle) > 1:
            # one function the build refuses must not take its neighbours with it
            for mark in bundle:
                ok_one, counts_one = run_bundle(work, f"t{at}s", [by_mark[m] for m in closure([mark])], [(mark, by_mark[mark]["name"], direct[mark][0])])
                true_counts[mark] = counts_one.get(mark) if ok_one else "refused"
                firsts[mark] = FIRST_DIFFER.get(mark)
        else:
            for mark in bundle:
                true_counts[mark] = counts.get(mark) if ok else "refused"
        if ok or len(bundle) == 1:
            for mark in bundle:
                firsts[mark] = FIRST_DIFFER.get(mark)
        for mark in bundle:
            stubbed_of[mark] = STUBBED.get(mark, 0)
            harness_of[mark] = HARNESS.get(mark, 0)
        # what differs, on each differing function's first differing call (diagnose.py)
        for mark in bundle:
            counts = true_counts.get(mark)
            if isinstance(counts, tuple) and counts[2] > 0 and firsts.get(mark):
                why_differs[mark] = diagnosed([by_mark[m]["text"] for m in closure([mark])], by_mark[mark], direct[mark][0], firsts[mark])
        good = [mark for mark in bundle if isinstance(true_counts.get(mark), tuple) and true_counts[mark][2] == 0 and true_counts[mark][1] > 0]
        for which in range(DEFECT_ROUNDS):
            pending = [mark for mark in good if mark not in caught]
            if not pending:
                break
            table = wrong_marks[which]
            with_constant = [mark for mark in pending if any(table[m]["defect"] for m in closure([mark]) if m in table)]
            for mark in with_constant:
                planted_any[mark] = True
            if not with_constant:
                continue
            inside = closure(with_constant)
            if any(m not in table for m in inside):
                continue
            ok, counts = run_bundle(work, f"d{at}_{which}", [table[m] for m in inside], [(mark, table[mark]["name"], direct[mark][0]) for mark in with_constant])
            for mark in with_constant:
                got = counts.get(mark) if ok else None
                if got and got[2] > 0:
                    caught[mark] = got[2]
        for mark in bundle:
            counts = true_counts.get(mark)
            if isinstance(counts, tuple) and counts[1] > 0 and counts[2] == 0:
                prints[mark] = measured([by_mark[m]["text"] for m in closure([mark])], by_mark[mark], direct[mark][0])
            rows[mark] = row_of(mark)
        save()
        print(f"bundle {at + 1} of {len(bundles)}: {len(bundle)} functions, {int(time.time() - began)} s", flush=True)

    save()
    mine = [mark for mark in mine if mark in rows]
    tallies = {}
    for mark in mine:
        entry = tallies.setdefault(rows[mark][4], [0, 0, 0, 0, 0, 0])
        entry[0] += 1
        entry[1] += int(rows[mark][3])
        for at in range(4):
            entry[2 + at] += int(rows[mark][5 + at] or 0) if at < 4 and len(rows[mark]) > 5 + at else 0
    out = [f"### Lifted functions beside the kernel's compiled function, part {part + 1} of {parts}" + NL,
           f"{len(mine) + unreached:,} functions that lift with everything they call; {len(mine) + unreached - len(todo):,} rows kept from an earlier run by key, {len(todo) - unreached:,} run now, "
           f"{unreached:,} not reached in this run's time (the next run takes them up). Source of the calls: made on the host on generated inputs (the direct step); none recorded in the kernel." + NL,
           "| Verdict | Functions | Lines | Calls | Agree | Differ | Outside the model's claim |", "|---|---|---|---|---|---|---|"]
    for verdict, entry in sorted(tallies.items(), key=lambda item: -item[1][0]):
        out.append(f"| {verdict} | {entry[0]:,} | {entry[1]:,} | {entry[2]:,} | {entry[3]:,} | {entry[4]:,} | {entry[5]:,} |")
    causes = {}
    for mark in mine:
        if rows[mark][4] in ("not run", "not built"):
            said = re.sub(r"`[^`]*`|\b[\w.]+\.[ch]\b", "...", rows[mark][-1])
            said = re.sub(r"(something left outside): .*", r"\1 (the kernel proper, or data that is not constant)", said)
            causes[said] = causes.get(said, 0) + 1
    out += ["", "| Why a function was not run | Functions |", "|---|---|"]
    for said, count in sorted(causes.items(), key=lambda item: -item[1])[:15]:
        out.append(f"| {said} | {count:,} |")
    differing = sorted(rows[mark][2] for mark in mine if rows[mark][4] == "differs")
    out += ["", f"Functions where a call differs ({len(differing)}): " + (", ".join(f"`{name}`" for name in differing[:200]) or "none") + "."]
    with open(out_path, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(NL.join(out) + NL)
    print(NL.join(out))


if __name__ == "__main__":
    {"selftest": selftest, "ten": ten, "survey": survey, "tested": tested, "emit": emit}[sys.argv[1]]()
