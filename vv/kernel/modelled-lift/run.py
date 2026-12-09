#!/usr/bin/env python3
"""Lift, check and compare, inside one job.

    run.py selftest IR CALLS WORK            the lifter's own functions, through LexLean and Lean
    run.py ten SPECS ORDER CALLS WORK        the trial's ten kernel functions (run in the kept tree)
    run.py survey ORDER WORK OUT.md OUT.tsv  every function compiled into this kernel (run in its tree)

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
import lift  # noqa: E402
import module  # noqa: E402

NL, TAB = chr(10), chr(9)
ROUNDS = 8
WORDS = "modelled, agrees with the kernel's compiled function on generated inputs"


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
        facts = [{key: record[key] for key in ("name", "file", "line", "lines", "key", "form")} for record in census.read_module(text, source)]
        lifted, refused = lift.lift_unit(text, index)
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


if __name__ == "__main__":
    {"selftest": selftest, "ten": ten, "survey": survey}[sys.argv[1]]()
