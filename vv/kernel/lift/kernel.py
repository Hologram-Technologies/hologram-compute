#!/usr/bin/env python3
"""The lane's kernel half: functions of the kernel's own source, by name, through the lane and
into the kernel beside the original.

    kernel.py batch QUEUE NAME TREE WORK REGISTER   lift each function of a batch from the kept build
                                                    tree, and build the module three ways
    kernel.py lockstep WORK RUNS                    hold the recorded calls of the model's module
                                                    to those of the original's

A batch is the functions of one source file of one module. Its module is built three ways:
    original   the kernel's own C, the batch's functions kept out of line so that each is a
               call the probe can record (the shipped kernel folds some of them into callers)
    model      those functions' definitions taken out, their declarations left, and the objects
               built from the lifted models linked in their place
    defect     as model, with one constant of one model changed
What is compared is the out-of-line original, not the shipped inlined one; the register says so.

Everything written under WORK except rows/ and batch.json is derived from kernel source and
stays in the job."""
import hashlib
import json
import os
import re
import shutil
import subprocess

import keep
import kstore
import sys
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lane  # noqa: E402
import lift  # noqa: E402

NL = chr(10)
TAB = chr(9)


def sh(command, cwd=None, env=None):
    print("+ " + (command if isinstance(command, str) else " ".join(command)), flush=True)
    done = subprocess.run(command, cwd=cwd, shell=isinstance(command, str), env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    said = done.stdout.decode(errors="replace")
    if done.returncode != 0:
        print(said[-4000:])
        raise RuntimeError("failed: " + (command if isinstance(command, str) else command[0]))
    return said


def heads(text):
    """Where each function of a C file of the kernel begins and ends: its head runs from the
    first line at the margin to the line before the brace that stands alone."""
    lines = text.split(NL)
    found = {}
    for at, line in enumerate(lines):
        if line != "{":
            continue
        head = at - 1
        while head > 0 and lines[head][:1] in (" ", TAB):
            head -= 1
        named = re.search(r"(\w+)\s*\(", lines[head])
        if named:
            end = next(i for i in range(at, len(lines)) if lines[i] == "}")
            found[named.group(1)] = (head, at, end)
    return lines, found


def plain(head):
    """A function's head without the words that keep it to its file or fold it into callers."""
    return re.sub(r"\b(static|inline|__always_inline|__inline__|__inline|noinline)\b\s*", "", head)


def variant(text, symbols, how):
    """The source with some functions changed: `out-of-line` keeps each as a function of its
    own that others can call; `taken` leaves only its declaration."""
    lines, found = heads(text)
    for symbol in sorted(symbols, key=lambda s: -found[s][0]):
        head, brace, end = found[symbol]
        first = plain(lines[head])
        if how == "out-of-line":
            lines[head] = "noinline " + first
        else:
            declaration = " ".join([first] + [part.strip() for part in lines[head + 1:brace]]) + ";"
            lines[head:end + 1] = [declaration]
    return NL.join(lines)


def as_text_command(command):
    """The command that made an object, changed to write the compiler's intermediate code as
    text. The same change the census makes, so that a function's address is the same there."""
    command = command.replace("$(pound)", "#").replace("$$", "$")
    command = re.split(r"\s;\s|\s&&\s", command, maxsplit=1)[0].strip()
    command, swapped = re.subn(r"\s-c -o \S+", " -S -emit-llvm -o -", command)
    if swapped != 1:
        raise RuntimeError("the saved command is not a compilation")
    command = re.sub(r"\s-Wp,-MMD,\S+", "", command)
    return command + " -gline-tables-only -Xclang -discard-value-names -Wno-unused-command-line-argument -Wno-error=unused-command-line-argument"


def known_keys(register):
    keys = set()
    if os.path.isfile(register):
        with open(register, encoding="utf-8") as handle:
            for line in handle:
                if line.strip() and not line.startswith("#") and not line.startswith("key" + TAB):
                    keys.add(line.split(TAB)[0])
    return keys


def kernel_object(folder, model, name, symbol):
    """The entry and a projected model as one object for the kernel. It must ask the kernel
    for nothing, and give it one name."""
    build = os.path.join(folder, "kernel-" + name)
    os.makedirs(build, exist_ok=True)
    shutil.copy(os.path.join(folder, "boundary.rs"), os.path.join(build, "boundary.rs"))
    shutil.copy(model, os.path.join(build, "lifted_model.rs"))
    rustc = os.path.join(os.environ.get("HOME", ""), ".cargo", "bin", "rustc")
    sh([rustc, "--edition", "2021", "--crate-type", "lib", "--crate-name", "lifted_" + re.sub(r"\W", "_", symbol), "--emit", "obj",
        "--target", "x86_64-unknown-none", "-C", "opt-level=3", "-C", "codegen-units=1", "-C", "panic=abort",
        "-C", "relocation-model=static", "-C", "code-model=kernel", "-C", "debuginfo=0", "-A", "warnings",
        "boundary.rs", "-o", "lifted.o"], cwd=build)
    undefined = sh(["llvm-nm", "-u", "lifted.o"], cwd=build).strip()
    if undefined:
        raise RuntimeError("the object asks the kernel for: " + undefined.replace(NL, " ")[:200])
    sh(["llvm-objcopy", "--keep-global-symbol=" + symbol, "lifted.o"], cwd=build)
    return os.path.join(build, "lifted.o")


def text_bytes(path):
    words = sh(["llvm-size", path]).splitlines()[-1].split()
    return int(words[0]), int(words[1]) + int(words[2])


def batch(queue, name, tree, work, register):
    with open(queue, "rb") as handle:
        entries = [b for b in tomllib.load(handle).get("batch", []) if b["name"] == name]
    if len(entries) != 1:
        sys.exit(f"{queue}: {len(entries)} batches are named {name}")
    b = entries[0]
    source, module = b["source"], b["module"]
    folder, base = os.path.dirname(source), os.path.splitext(os.path.basename(source))[0]
    part = os.path.splitext(os.path.basename(module))[0]
    path = os.path.join(tree, source)
    makefile = os.path.join(tree, folder, "Makefile")
    with open(path, encoding="utf-8") as handle:
        pristine = handle.read()
    with open(makefile, encoding="utf-8") as handle:
        pristine_makefile = handle.read()
    os.makedirs(os.path.join(work, "rows"), exist_ok=True)
    os.makedirs(os.path.join(work, "unit-out"), exist_ok=True)
    _, found = heads(pristine)
    symbols = [s for s in b["symbols"] if s in found]
    rows = {}
    for symbol in b["symbols"]:
        if symbol not in found:
            rows[symbol] = {"symbol": symbol, "key": None, "lift": "refused", "causes": {"not-in-the-source": 1}}
    known = known_keys(register)
    try:
        # The functions kept out of line, and the file's intermediate code as the kernel's own
        # build would make it.
        with open(path, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(variant(pristine, symbols, "out-of-line"))
        with open(os.path.join(tree, folder, "." + base + ".o.cmd"), encoding="utf-8") as handle:
            saved = handle.readline().split(":=", 1)[1].strip()
        done = subprocess.run(as_text_command(saved), shell=True, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode != 0:
            print(done.stderr.decode(errors="replace")[-3000:])
            raise RuntimeError("the source did not compile to intermediate code")
        module_ll = os.path.join(work, "module.ll")
        with open(module_ll, "wb") as handle:
            handle.write(done.stdout)
        for symbol in symbols:
            rows[symbol] = lane.one(module_ll, symbol, os.path.join(work, symbol), known)
        good = [s for s in symbols if rows[s]["lift"] == "lifted" and rows[s].get("checked") == "kernel-checked"
                and re.fullmatch(r"\d+ compared, 0 differ", rows[s].get("differential", ""))]
        for symbol in symbols:
            rows[symbol].update({"source": source, "module": module, "form": "out-of-line: compared with the kernel's own C kept as a function of its own, not with the shipped inlined code"})
        built = {}
        if good:
            # Whether the module is made of several objects: only then can one be added to it.
            if not re.search(r"^" + re.escape(part) + r"-(y|objs)\s*[:+]?=", pristine_makefile, re.M):
                for symbol in good:
                    rows[symbol]["lockstep"] = "not built: the module is one source file"
                good = []
        if good:
            env = dict(os.environ, KBUILD_BUILD_TIMESTAMP="Thu Jan  1 00:00:00 UTC 1970", KBUILD_BUILD_USER="hologram",
                       KBUILD_BUILD_HOST="oracle", KBUILD_BUILD_VERSION="1")
            make = "make LLVM=1 LOCALVERSION= " + " ".join([module] + b.get("needs", []))
            # The original, its functions out of line.
            with open(path, "w", encoding="utf-8", newline=NL) as handle:
                handle.write(variant(pristine, good, "out-of-line"))
            sh(make, cwd=tree, env=env)
            shutil.copy(os.path.join(tree, module), os.path.join(work, "unit-out", "original.ko"))
            sizes = sh(["llvm-nm", "-S", "--defined-only", os.path.join(tree, folder, base + ".o")])
            for symbol in good:
                for line in sizes.splitlines():
                    words = line.split()
                    if len(words) == 4 and words[3] == symbol:
                        rows[symbol]["original_bytes"] = int(words[1], 16)
            # The models' objects.
            objects = {}
            for symbol in good:
                out = os.path.join(work, symbol)
                objects[symbol] = kernel_object(out, os.path.join(out, "lifted_model.rs"), "model", symbol)
                rows[symbol]["model_bytes"], rows[symbol]["model_data_bytes"] = text_bytes(objects[symbol])
            flawed = next((s for s in good if os.path.isfile(os.path.join(work, s, "defect_model.rs"))), None)

            def with_models(chosen, label):
                with open(path, "w", encoding="utf-8", newline=NL) as handle:
                    handle.write(variant(pristine, good, "taken"))
                added = pristine_makefile.rstrip(NL) + NL
                for symbol in good:
                    ident = "lifted_" + re.sub(r"\W", "_", symbol)
                    shipped = os.path.join(tree, folder, ident + ".o_shipped")
                    shutil.copy(chosen[symbol], shipped)
                    # This release names an object by its sources, read from a command file
                    # beside it; a shipped object's is written here.
                    note = os.path.join(tree, folder, ident + "_entry.rs.txt")
                    shutil.copy(os.path.join(work, symbol, "boundary.rs"), note)
                    shutil.copy(os.path.join(work, symbol, "lifted_model.rs"), os.path.join(tree, folder, ident + "_model.rs.txt"))
                    with open(os.path.join(tree, folder, "." + ident + ".o.cmd"), "w", encoding="utf-8") as handle:
                        handle.write(f"source_{folder}/{ident}.o := {folder}/{ident}_entry.rs.txt" + NL
                                     + f"deps_{folder}/{ident}.o := " + chr(92) + NL
                                     + f"  {folder}/{ident}_model.rs.txt " + chr(92) + NL)
                    added += f"{part}-y += {ident}.o" + NL
                with open(makefile, "w", encoding="utf-8", newline=NL) as handle:
                    handle.write(added)
                for symbol in good:
                    stale = os.path.join(tree, folder, "lifted_" + re.sub(r"\W", "_", symbol) + ".o")
                    if os.path.exists(stale):
                        os.remove(stale)
                sh(make, cwd=tree, env=env)
                shutil.copy(os.path.join(tree, module), os.path.join(work, "unit-out", label + ".ko"))

            with_models(objects, "model")
            if flawed:
                changed = dict(objects)
                changed[flawed] = kernel_object(os.path.join(work, flawed), os.path.join(work, flawed, "defect_model.rs"), "defect", flawed)
                with_models(changed, "defect")
            sh("llvm-strip --strip-debug " + os.path.join(work, "unit-out", "*.ko"))
            built = {"entries": good, "defect": flawed}
            for symbol in good:
                rows[symbol]["lockstep"] = "built"
    finally:
        with open(path, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(pristine)
        with open(makefile, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(pristine_makefile)
    # What each entry's calls are recorded with: the memory at each pointer argument, by the
    # extent the function reads and writes there.
    watches, shapes = [], {}
    for at, symbol in enumerate(built.get("entries", [])):
        with open(os.path.join(work, "module.ll"), encoding="utf-8", errors="replace") as handle:
            lifted = lift.Lift(lift.Function(lift.Module(handle.read()), symbol))
        lifted.check()
        extent = {}
        for _, kind, param, offset, width in lifted.inputs:
            if kind == "load":
                extent[param] = max(extent.get(param, 0), offset + width // 8)
        for which, param, offset, width, _ in lifted.outputs:
            if which == "store":
                extent[param] = max(extent.get(param, 0), offset + width // 8)
        watched = sorted(extent.items())
        for param, size in watched:
            watches.append(f"{at}:{param}:{size}")
        shapes[symbol] = {
            "scalars": [[n, int(p["type"][1:])] for n, p in enumerate(lifted.f.params) if p["type"] != "ptr"],
            "watched": [[param, size] for param, size in watched],
            "result": 0 if lifted.f.result == "void" else int(lifted.f.result[1:]),
        }
    described = {"name": name, "source": source, "module": module, "object": part, "folder": folder,
                 "entries": built.get("entries", []), "defect": built.get("defect"), "watches": watches, "shapes": shapes,
                 "pad": b.get("pad", 4194304), "workload": b["workload"]}
    with open(os.path.join(work, "batch.json"), "w", encoding="utf-8") as handle:
        json.dump(described, handle, indent=1)
    for symbol, row in rows.items():
        with open(os.path.join(work, "rows", "row-" + symbol + ".json"), "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=1)
    print(json.dumps(described))


def calls_of(path, shapes, entries):
    """A run's recorded calls, entry by entry, as what was asked and what was answered: the
    numbers given, the memory watched before and after, the number returned. Addresses are
    left out: they differ with where code and data were placed.

    A line is read by position, never by what a word looks like: entry, three arguments, the
    bytes at the second (may be empty), the value returned, then `e<index>`, the six argument
    registers, and the watched memory. Returns (calls by entry, lines recorded, lines not
    read as a call of this batch); the last must be 0 for a comparison to count."""
    found = {symbol: [] for symbol in entries}
    if not os.path.isfile(path):
        return None, 0, 0
    recorded = unread = 0
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip(NL).rstrip(chr(13))
            if not line:
                continue
            recorded += 1
            words = line.split(" ")
            if len(words) < 8 or not re.fullmatch(r"e[0-9]+", words[6]) or int(words[6][1:]) >= len(entries):
                unread += 1
                continue
            symbol = entries[int(words[6][1:])]
            shape = shapes[symbol]
            try:
                registers = [int(r, 16) for r in words[7].split(",")]
            except ValueError:
                unread += 1
                continue
            if len(registers) != 6:
                unread += 1
                continue
            given = [registers[n] & ((1 << width) - 1) for n, width in shape["scalars"] if n < 6]
            back = words[5]
            returned = back if shape["result"] == 0 or back == "-" else "%x" % (int(back, 16) & ((1 << shape["result"]) - 1))
            found[symbol].append((tuple(given), tuple(words[8:]), "-" if shape["result"] == 0 else returned))
    return found, recorded, unread


def is_address(value):
    """A kernel address: the top 17 bits set. The original's kernel and the model's place their
    objects at different addresses by design, so an address is compared as an address."""
    return value >> 47 == 0x1ffff


def unplaced(hexed):
    """Recorded memory with every 8-byte word that holds a kernel address made the same word."""
    whole = len(hexed) - len(hexed) % 16
    words = []
    for at in range(0, whole, 16):
        try:
            word = int.from_bytes(bytes.fromhex(hexed[at:at + 16]), "little")
        except ValueError:
            return hexed
        words.append("ADDR" if is_address(word) else hexed[at:at + 16])
    return "".join(words) + hexed[whole:]


def question_and_answer(call):
    """A recorded call as what it was asked (its number arguments and the memory it was given)
    and what it answered (its result and the memory it left), addresses made the same."""
    given, windows, returned = call
    asked = tuple("ADDR" if is_address(v) else v for v in given)
    before = tuple(unplaced(w.split(">")[0]) for w in windows)
    after = tuple(unplaced(w.split(">")[-1]) for w in windows)
    if returned not in ("-", "") and not returned.startswith("trap"):
        try:
            returned = "ADDR" if is_address(int(returned, 16)) else returned
        except ValueError:
            pass
    return (asked, before), (returned, after)


def matched(ours, theirs):
    """The other run's calls put beside the original's by what they were asked, not by when.
    Returns (calls of theirs asked the same as some call of ours, of those answered differently,
    the first such call's index)."""
    said = {}
    for call in ours:
        question, answer = question_and_answer(call)
        said.setdefault(question, set()).add(answer)
    shared = differ = 0
    first = None
    for at, call in enumerate(theirs):
        question, answer = question_and_answer(call)
        if question in said:
            shared += 1
            if answer not in said[question]:
                differ += 1
                first = at if first is None else first
    return shared, differ, first



def touched_of(path, entries):
    """What each recorded call touched, by entry, in the order calls_of reads them: (the six
    argument registers, the harness's touched word). None where the run kept none."""
    along = path[:-len(".calls")] + ".touched"
    if not (os.path.isfile(path) and os.path.isfile(along)):
        return None
    found = {symbol: [] for symbol in entries}
    with open(path, encoding="utf-8", errors="replace") as calls, open(along, encoding="utf-8", errors="replace") as touched:
        for line, word in zip(calls, touched):
            words = line.rstrip(NL).rstrip(chr(13)).split(" ")
            if len(words) < 8 or not re.fullmatch(r"e[0-9]+", words[6]) or int(words[6][1:]) >= len(entries):
                continue
            try:
                registers = [int(r, 16) for r in words[7].split(",")]
            except ValueError:
                continue
            if len(registers) == 6:
                found[entries[int(words[6][1:])]].append((registers, word.rstrip(NL).rstrip(chr(13))))
    return found


def touch_view(registers, word):
    """A call's touched memory, placed by the pointer argument it lies behind (argument k and
    offset, the nearest below within 64 KiB), never by its address: the two kernels place their
    objects apart. A stored kernel address is likewise named by the argument it points behind,
    or is an address. Returns (bytes read before written, bytes written at return, whether it
    read memory behind no argument, whether it touched more than was kept)."""
    bases = [(k, r) for k, r in enumerate(registers) if is_address(r)]

    def behind(address):
        best = None
        for k, base in bases:
            if base <= address < base + 0x10000 and (best is None or address - base < best[1]):
                best = (k, address - base)
        return best
    read, written, over = {}, {}, False
    for run in word.split(",") if word else []:
        if run == "over":
            over = True
            continue
        at, _, hexed = run[1:].partition("=")
        start = int(at, 16)
        into = read if run[0] == "r" else written
        for i in range(len(hexed) // 2):
            into[start + i] = int(hexed[2 * i:2 * i + 2], 16)

    def placed(memory):
        out, far, done = {}, False, set()
        for address in sorted(memory):
            if address in done:
                continue
            where = behind(address)
            if address % 8 == 0 and all(address + i in memory for i in range(8)):
                value = int.from_bytes(bytes(memory[address + i] for i in range(8)), "little")
                if is_address(value):
                    done.update(address + i for i in range(8))
                    if where is None:
                        far = True
                    else:
                        out[where] = ("pointer", behind(value) or "address")
                    continue
            if where is None:
                far = True
            else:
                out[where] = memory[address]
        return out, far
    read_placed, far = placed(read)
    written_placed, _ = placed(written)
    return read_placed, written_placed, far, over


def matched_touched(ours, ours_touched, theirs, theirs_touched):
    """The other run's calls beside the original's, each by what it was asked: its number
    arguments and every byte it read behind its pointer arguments. Where the two read different
    bytes, they are asked the same when they agree on every byte both read and one read all the
    other did. The answer: the value returned and every byte written (or, where one run did not
    write a byte, what it read there). Returns (calls asked the same, of those answered
    differently, of the differing ones where a run read memory behind no argument, so that
    nothing is shown, the first differing call's index)."""
    def view(call, touched):
        registers, word = touched
        read, written, far, over = touch_view(registers, word)
        given, _, returned = call
        asked = tuple("ADDR" if is_address(v) else v for v in given)
        back = returned
        if returned not in ("-", "") and not returned.startswith("trap"):
            try:
                value = int(returned, 16)
                if is_address(value):
                    back = ("pointer", next(((k, value - r) for k, r in enumerate(registers)
                                             if is_address(r) and r <= value < r + 0x10000), "address"))
            except ValueError:
                pass
        return asked, read, written, back, far or over
    originals, by_asked = {}, {}
    for call, touched in zip(ours, ours_touched):
        asked, read, written, back, unsure = view(call, touched)
        originals.setdefault((asked, frozenset(read.items())), []).append((read, written, back, unsure))
        listed = by_asked.setdefault(asked, [])
        if len(listed) < 400:
            listed.append((read, written, back, unsure))

    def alike(a, b):
        shared = a.keys() & b.keys()
        return all(a[k] == b[k] for k in shared) and (shared == a.keys() or shared == b.keys())

    def same_answer(x, y):
        if x[2] != y[2]:
            return False
        for key in x[1].keys() | y[1].keys():
            left, right = x[1].get(key, x[0].get(key)), y[1].get(key, y[0].get(key))
            if left is not None and right is not None and left != right:
                return False
        return True
    shared = differ = unsure = 0
    first = None
    for at, (call, touched) in enumerate(zip(theirs, theirs_touched)):
        asked, read, written, back, doubt = view(call, touched)
        candidates = originals.get((asked, frozenset(read.items())))
        if not candidates:
            candidates = [c for c in by_asked.get(asked, []) if alike(c[0], read)]
        if not candidates:
            continue
        shared += 1
        if any(same_answer((read, written, back), c[:3]) for c in candidates):
            continue
        if doubt or any(c[3] for c in candidates):
            unsure += 1
            continue
        differ += 1
        first = at if first is None else first
    return shared, differ, unsure, first


def lockstep(work, runs, judge=True):
    with open(os.path.join(work, "batch.json"), encoding="utf-8") as handle:
        b = json.load(handle)
    rows = {}
    for file in sorted(os.listdir(os.path.join(work, "rows"))):
        with open(os.path.join(work, "rows", file), encoding="utf-8") as handle:
            row = json.load(handle)
            rows[row["symbol"]] = row
    if not b.get("entries"):
        print(f"### {b.get('object', 'batch')}: nothing ran" + chr(10))
        print("- No function of this batch reached the kernel: each already has a row in the register, or was refused. Ask for the batch again to rerun it.")
        return

    def read(leg, ending):
        path = os.path.join(runs, leg + ending)
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as handle:
            return handle.read()

    def trace(leg):
        said = {}
        for line in (read(leg, ".trace") or b"").decode(errors="replace").splitlines():
            words = line.split()
            if len(words) >= 2:
                said[words[0]] = words[1]
        return said

    notes = []
    twice = read("baseline-1", ".record") is not None and read("baseline-1", ".record") == read("baseline-2", ".record")
    notes.append("the shipped kernel twice: " + ("the same machine record" if twice else "NOT the same machine record"))
    entries, shapes = b["entries"], b["shapes"]
    original, original_recorded, original_unread = calls_of(os.path.join(runs, "original.calls"), shapes, entries)
    model, model_recorded, model_unread = calls_of(os.path.join(runs, "model.calls"), shapes, entries)
    defect, _, _ = calls_of(os.path.join(runs, "defect.calls"), shapes, entries)
    # What each call touched, where the harness kept it: then every function is compared on the
    # memory it read and wrote, not only on what it returned.
    touched = {leg: touched_of(os.path.join(runs, leg + ".calls"), entries) for leg in ("original", "model", "defect")}
    touching = touched["original"] is not None and touched["model"] is not None
    # Every recorded call must be read, on both sides, or nothing here is called agreement.
    whole = original is not None and model is not None and original_unread == 0 and model_unread == 0
    counts = ("recorded %d and read %d in the original's run, recorded %d and read %d in the model's"
              % (original_recorded, original_recorded - original_unread, model_recorded, model_recorded - model_unread))
    finished = {leg: (read(leg, ".status") or b"").strip() == b"0" for leg in ("original", "model", "defect")}
    for leg in ("original", "model"):
        notes.append(f"the {leg}'s module: the exercise " + ("ran to its end" if finished[leg] else "did NOT run to its end"))
    notes.append("calls " + counts)
    for symbol in entries:
        row = rows[symbol]
        if original is None or model is None:
            row["lockstep"] = "a run left no calls"
            continue
        ours, theirs = original[symbol], model[symbol]
        if not ours:
            row["lockstep"] = "not exercised: the original was never called"
        elif not (finished["original"] and finished["model"]):
            row["lockstep"] = "a run did not finish"
        elif not whole:
            row["lockstep"] = "NOT DECIDED: compared %d of %d recorded calls (%d of %d in the model's run)" % (
                original_recorded - original_unread, original_recorded, model_recorded - model_unread, model_recorded)
        elif touching:
            shared, differ, unsure, first = matched_touched(ours, touched["original"][symbol], theirs, touched["model"][symbol])
            as_run = "in order: %d of the original's calls, %d of the model's" % (len(ours), len(theirs))
            row["compared_on"] = "touched"
            if differ:
                row["lockstep"] = ("DIFFERS: %d of %d calls asked the same in both runs answered differently, in what they "
                                   "returned or wrote, first at the model's call %d (%s)" % (differ, shared, first, as_run))
            elif shared > unsure:
                row["lockstep"] = ("%d calls agree, in what they returned and wrote, with an original call asked the same "
                                   "(by its numbers and every byte it read)%s (%s)" % (
                                       shared - unsure, "; %d more differ where a run read memory behind no argument, "
                                       "so nothing is shown of them" % unsure if unsure else "", as_run))
                row["calls_recorded"], row["calls_compared"] = original_recorded, original_recorded - original_unread
            else:
                row["lockstep"] = "NOT DECIDED: no call was asked the same in both runs (%s%s)" % (
                    as_run, "; %d asked the same read memory behind no argument" % unsure if unsure else "")
        elif ours == theirs:
            row["lockstep"] = "%d calls agree (%d distinct)" % (len(ours), len(set(ours)))
            row["calls_recorded"], row["calls_compared"] = original_recorded, original_recorded - original_unread
        else:
            # The runs were not asked the same things in the same order (the guest's randomness
            # and timing part them): each of the model's calls is put beside an original call
            # asked the same, and only those are compared.
            shared, differ, first = matched(ours, theirs)
            as_run = "in order: %d of the original's calls, %d of the model's" % (len(ours), len(theirs))
            if differ:
                row["lockstep"] = "DIFFERS: %d of %d calls asked the same in both runs answered differently, first at the model's call %d (%s)" % (
                    differ, shared, first, as_run)
            elif shared:
                row["lockstep"] = "%d calls agree with an original call asked the same (%s; the rest were asked in one run only)" % (shared, as_run)
                row["calls_recorded"], row["calls_compared"] = original_recorded, original_recorded - original_unread
            else:
                row["lockstep"] = "NOT DECIDED: no call was asked the same in both runs (%s)" % as_run
        if symbol == b.get("defect"):
            if defect is None:
                row["defect_in_kernel"] = "no run"
            elif not ours:
                row["defect_in_kernel"] = "NOT caught: the original was never called"
            elif touching and touched["defect"] is not None:
                shared, differ, unsure, _ = matched_touched(ours, touched["original"][symbol], defect[symbol], touched["defect"][symbol])
                if differ:
                    row["defect_in_kernel"] = "caught: %d of %d calls asked the same as the original's answered differently" % (differ, shared)
                elif not finished["defect"]:
                    row["defect_in_kernel"] = "caught: the exercise did not finish"
                else:
                    row["defect_in_kernel"] = "NOT caught: %d calls asked the same as the original's, none answered differently" % shared
            else:
                shared, differ, _ = matched(ours, defect[symbol])
                if differ:
                    row["defect_in_kernel"] = "caught: %d of %d calls asked the same as the original's answered differently" % (differ, shared)
                elif not finished["defect"]:
                    row["defect_in_kernel"] = "caught: the exercise did not finish"
                else:
                    row["defect_in_kernel"] = "NOT caught: %d calls asked the same as the original's, all answered alike" % shared
        # The cost of a call, where both were called: instructions inside the recorded calls.
        cost = {}
        for leg in ("original", "model"):
            said = trace(leg)
            if said.get("unit-calls", "0") != "0" and "unit-call-instructions" in said:
                cost[leg] = int(said["unit-call-instructions"]) / int(said["unit-calls"])
        if len(cost) == 2 and len(entries) == 1:
            row["cost_ratio"] = round(cost["model"] / cost["original"], 2)
    if len(entries) > 1:
        cost = {}
        for leg in ("original", "model"):
            said = trace(leg)
            if said.get("unit-calls", "0") != "0" and "unit-call-instructions" in said:
                cost[leg] = int(said["unit-call-instructions"]) / int(said["unit-calls"])
        if len(cost) == 2:
            notes.append("instructions a recorded call, all the batch's entries together: the original %.0f, the model %.0f (%.2f times)"
                         % (cost["original"], cost["model"], cost["model"] / cost["original"]))
    for symbol, row in rows.items():
        with open(os.path.join(work, "rows", "row-" + symbol + ".json"), "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=1)
    print(f"### {b['name']}: the model's module beside the original's" + NL)
    print("| Function | Lockstep: recorded calls of the out-of-line original against the model's | Calls recorded, compared (original's run; model's run) | Planted defect in the kernel | Bytes of code: original, model | Instructions a call, model over original |")
    print("|---|---|---|---|---|---|")
    for symbol in entries:
        row = rows[symbol]
        both = f"{original_recorded}, {original_recorded - original_unread}; {model_recorded}, {model_recorded - model_unread}"
        print(f"| `{symbol}` | {row['lockstep']} | {both} | {row.get('defect_in_kernel', '-')} | {row.get('original_bytes', '-')}, {row.get('model_bytes', '-')} | {row.get('cost_ratio', '-')} |")
    print()
    for note in notes:
        print("- " + note[0].upper() + note[1:] + ".")
    print("- Agreement is on the calls this exercise made. It is a test, not a proof.")
    # A function fails where it differs on a call asked the same, or where its calls could not
    # all be read or a run did not finish; one never called, or never asked the same thing in
    # both runs, shows nothing either way.
    bad = [s for s in entries if rows[s]["lockstep"].startswith(("DIFFERS", "a run", "NOT DECIDED: compared"))]
    if (bad or not twice or not whole) and judge:
        sys.exit(1)
    return not (bad or not twice or not whole)


FIELDS = ["key", "symbol", "source", "form", "lift", "causes", "checked", "differential", "defect", "lockstep",
          "defect_in_kernel", "definitions", "original_bytes", "model_bytes", "cost_ratio"]


def too_slow(signum, frame):
    raise TimeoutError()


def files_asked():
    """The whole-file batch: LIFT_FILES names a text of `PATH FUNCTIONS` lines (the count is the
    census's, for the table). Unset: every file, as before."""
    path = os.environ.get("LIFT_FILES")
    if not path:
        return None
    asked = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            words = line.split("#")[0].split()
            if words:
                asked[os.path.normpath(words[0]).replace(chr(92), "/")] = int(words[1]) if len(words) > 1 else None
    return asked


def placed(module, tree):
    """The file each function of this module is written in, from the line tables the compiler
    keeps: a function from a header is placed in the header, not in the source that includes it."""
    files, programs, out = {}, {}, {}
    for line in module.lines:
        if not line.startswith("!"):
            continue
        found = re.match(r'^!(\d+) = (?:distinct )?!DIFile\(filename: "([^"]*)", directory: "([^"]*)"', line)
        if found:
            files[found.group(1)] = (found.group(2), found.group(3))
            continue
        found = re.match(r"^!(\d+) = distinct !DISubprogram\((.*)$", line)
        if found:
            file = re.search(r"\bfile: !(\d+)", found.group(2))
            if file:
                programs[found.group(1)] = file.group(1)
    root = os.path.abspath(tree)
    for name, at in module.defined().items():
        mark = re.search(r"!dbg !(\d+)", module.lines[at])
        if not mark or programs.get(mark.group(1)) not in files:
            continue
        filename, directory = files[programs[mark.group(1)]]
        full = filename if os.path.isabs(filename) else os.path.join(directory or root, filename)
        out[name] = os.path.relpath(os.path.normpath(full), root).replace(chr(92), "/")
    return out


def survey_file(job):
    """One object's saved command, run again for intermediate code; every function it defines
    is judged. Nothing is written: the code lives in this process and goes with it."""
    import signal
    tree, source, where, command, keep = job
    # The unit's intermediate code by κ: its compile command, over this tree and compiler.
    work = None if os.environ.get("KAPPA_IR") == "0" else kstore.step(
        "ir", os.environ.get("KAPPA_COMPILER", ""), {"command": kstore.of_bytes(command.encode()), "tree": os.environ.get("KAPPA_TREE")})
    text = kstore.look(work)
    if text is None:
        done = subprocess.run(as_text_command(command), shell=True, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if done.returncode != 0:
            return [{"symbol": "-", "key": None, "lift": "refused", "causes": {"source-did-not-compile": 1}, "source": source, "where": where}]
        text = done.stdout
        kstore.keep(work, text)
    module = lift.Module(text.decode(errors="replace"))
    rows = []
    asked = files_asked()
    place = placed(module, tree) if asked is not None else {}
    signal.signal(signal.SIGALRM, too_slow)
    for name in module.defined():
        if asked is not None and place.get(name, source.replace(chr(92), "/")) not in asked:
            continue
        signal.alarm(30)
        try:
            row = lift.judge(module, name)
        except TimeoutError:
            row = {"symbol": name, "key": None, "lift": "refused", "causes": {"lifter:too-slow": 1}}
        except RecursionError:
            row = {"symbol": name, "key": None, "lift": "refused", "causes": {"lifter:too-deep": 1}}
        except Exception as why:  # a fault of the lifter is a refusal with its own name, never a guess
            row = {"symbol": name, "key": None, "lift": "refused", "causes": {"lifter:" + type(why).__name__: 1}}
        finally:
            signal.alarm(0)
        row["source"], row["where"] = source, where
        row["place"] = place.get(name, source.replace(chr(92), "/"))
        if keep and row["lift"] == "lifted":
            # Written for the lane, inside the job: the model's parts, the entry, the original alone.
            # Named by the body's address: the same code under two names is written once.
            row["folder"] = row["body"].split(":")[1][:24]
            try:
                if not os.path.exists(os.path.join(keep, row["folder"], "row.json")):
                    lift.lift_in(module, name, os.path.join(keep, row["folder"] + ".part-%d" % os.getpid()))
                    try:
                        os.rename(os.path.join(keep, row["folder"] + ".part-%d" % os.getpid()), os.path.join(keep, row["folder"]))
                    except OSError:
                        pass  # another worker wrote the same body first
            except Exception as why:
                row["lift"], row["causes"] = "refused", {"lifter:" + type(why).__name__: 1}
        rows.append(row)
    return rows


def survey_sources(tree):
    """The census's choice of sources: C files compiled as kernel code into vmlinux or a module."""
    skip = ("scripts", "tools", ".git")
    found = {}
    in_module = set()
    for folder, names, files in os.walk(tree):
        if os.path.normpath(folder) == os.path.normpath(tree):
            names[:] = [n for n in names if n not in skip]
        for file in files:
            if file.endswith(".mod"):
                with open(os.path.join(folder, file), encoding="utf-8", errors="replace") as handle:
                    in_module.update(os.path.normpath(part) for part in handle.read().split())
            if not (file.startswith(".") and file.endswith(".o.cmd")):
                continue
            with open(os.path.join(folder, file), encoding="utf-8", errors="replace") as handle:
                text = handle.read()
            named = re.search(r"^source_(\S+) := (\S+)$", text, re.M)
            saved = re.search(r"^(?:saved)?cmd_\S+ := (.*)$", text, re.M)
            if not named or not saved or "__KERNEL__" not in text or not named.group(2).endswith(".c"):
                continue
            source = named.group(2)
            if os.path.isabs(source):
                source = os.path.relpath(source, os.path.abspath(tree))
            if not os.path.exists(os.path.join(tree, source)) or not re.match(r"^\S*clang(?![-\w])", saved.group(1)):
                continue
            found[os.path.normpath(named.group(1))] = (os.path.normpath(source), saved.group(1))
    built_in = set()
    if os.path.isfile(os.path.join(tree, "vmlinux.a")):
        built_in = {os.path.normpath(n) for n in subprocess.run(["llvm-ar", "t", "vmlinux.a"], cwd=tree, stdout=subprocess.PIPE, text=True, check=True).stdout.split()}
    jobs = {}
    for obj, (source, command) in sorted(found.items()):
        where = "module" if obj in in_module else "vmlinux" if obj in built_in else None
        if where:
            jobs[source] = (tree, source, where, command, None)
    return list(jobs.values())


def family(cause):
    """A cause without its detail: `instruction:phi` and `instruction:switch` stay apart, a
    type's or a callee's name does not make a cause of its own."""
    head = cause.split(":")
    return ":".join(head[:2]) if head[0] in ("instruction", "pointer", "pointer-read", "pointer-write", "lifter") else head[0]


def survey(tree, out, keep=None):
    """Every C function compiled into this kernel, through the lifter alone. How many lift, and
    what stops the rest, by how many it stops. Lifting is a translation; nothing here is checked
    or run, and the survey says so."""
    import multiprocessing
    saved = os.environ.get("SURVEY_SAVED")
    if saved and os.path.isfile(saved):
        # The survey made once for this tree, lifter and file list (the build-once job), its
        # folders already in KEEP: read back, not compiled again.
        with open(saved, encoding="utf-8") as handle:
            rows, sources = json.load(handle)
        print("survey: %d functions read back from %s" % (len(rows), saved), file=sys.stderr, flush=True)
        return summarize_survey(rows, sources, out)
    jobs = [job[:4] + (keep,) for job in survey_sources(tree)]
    if kstore.ON:
        # What every unit's code depends on besides its command: the tree's commit, its
        # configuration, the compiler. Read once; the workers inherit it.
        # The tree as the shared layout names it: the kernel commit and the κ of its .config.
        commit = open(os.path.join(tree, ".hologram-commit")).read() if os.path.isfile(os.path.join(tree, ".hologram-commit")) else os.environ.get("LINUX_COMMIT", "")
        compiler = subprocess.run(["clang", "--version"], stdout=subprocess.PIPE, text=True).stdout.splitlines()[0]
        os.environ["KAPPA_COMPILER"] = compiler
        os.environ["KAPPA_TREE"] = kstore.of_bytes(json.dumps({"commit": commit.strip(), "config": kstore.of_file(os.path.join(tree, ".config"))},
                                                              sort_keys=True, separators=(",", ":")).encode()) or ""
    seen, rows, sources = set(), [], len(jobs)
    if not jobs:
        survey_guard([], 0)
    with multiprocessing.Pool(os.cpu_count() or 2) as pool:
        for found in pool.imap_unordered(survey_file, jobs, chunksize=4):
            for row in found:
                mark = (row["key"], row["symbol"])
                if row["key"] is not None and mark in seen:
                    continue
                seen.add(mark)
                rows.append(row)
    rows.sort(key=lambda r: (r["source"], r["symbol"]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "survey-rows.json"), "w", encoding="utf-8") as handle:
        json.dump([rows, sources], handle, sort_keys=True, default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o))
    return summarize_survey(rows, sources, out)


def survey_guard(rows, sources):
    """A survey that read too little fails the job, with its cause, never passes as a small count:
    no compiled source at all, or under half the functions the census counted in the listed files.
    A smaller shortfall, and listed files with none, are said in the log (the census's placing of a
    header's functions may differ a little; that is not taken for a fault until measured).""" 
    if not sources:
        sys.exit("the survey found no compiled source: the tree is not a built one (or not this "
                 "configuration's); a fault of the run, not a count")
    asked = files_asked()
    if not asked:
        return
    have = {}
    for row in rows:
        source = os.path.normpath(str(row.get("source", ""))).replace(chr(92), "/")
        have[source] = have.get(source, 0) + 1
    expected = sum(count or 0 for count in asked.values())
    found = sum(have.get(path, 0) for path in asked)
    missing = sorted(path for path in asked if not have.get(path))
    print("survey: %d functions in the %d listed files; the census counted %d; listed files with none: %d %s"
          % (found, len(asked), expected, len(missing), " ".join(missing[:20])), file=sys.stderr, flush=True)
    if found * 2 < expected:
        sys.exit("the survey read %d functions in the %d listed files, where the census counted %d; listed files with none: %d (%s). "
                 "A fault of the run, not a count." % (found, len(asked), expected, len(missing), ", ".join(missing[:8])))


def summarize_survey(rows, sources, out):
    survey_guard(rows, sources)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "survey.tsv"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(TAB.join(["key", "symbol", "source", "in", "lift", "causes", "model words", "memory places"]) + NL)
        for row in rows:
            causes = ", ".join(f"{c} ({n})" for c, n in row["causes"].items()) or "-"
            handle.write(TAB.join([str(row["key"] or "-"), row["symbol"], row["source"], row["where"], row["lift"], causes,
                                   str(row.get("definitions", "-")), str(row.get("memory", "-"))]) + NL)
    lifted = [r for r in rows if r["lift"] == "lifted"]
    empty = [r for r in rows if r["lift"] == "empty"]
    stops, alone = {}, {}
    for row in rows:
        families = sorted({family(c) for c in row["causes"]})
        for f in families:
            stops[f] = stops.get(f, 0) + 1
        if len(families) == 1:
            alone[families[0]] = alone.get(families[0], 0) + 1
    by_file = {}
    for row in lifted:
        by_file[row["source"]] = by_file.get(row["source"], 0) + 1
    print("### The lifter over every compiled C function of the kernel" + NL)
    print(f"{sources} sources compiled again for intermediate code; {len(rows)} functions; "
          f"**{len(lifted)} lift** ({sum(1 for r in lifted if r.get('memory'))} of them read or write through an argument); "
          f"{len(empty)} are empty (they return nothing and write nothing: a class of their own, not lines from a model); "
          f"{len(rows) - len(lifted) - len(empty)} refused." + NL)
    print(f"Counted by the code itself, the name set aside: the {len(lifted)} that lift are {len({r.get('body') for r in lifted})} distinct bodies, "
          f"the {len(empty)} empty ones are {len({r.get('body') for r in empty})}." + NL)
    bodied = [r for r in rows if r.get("body")]
    distinct = len({r["body"] for r in bodied})
    small = [r for r in rows if r.get("bits") is not None and r["bits"] <= lift.EVERY_BITS]
    print(f"Duplicates: of all {len(bodied)} functions read, {distinct} are distinct bodies, so {len(bodied) - distinct} are the same code as another "
          f"and are checked once. Numbers alone, inputs of at most {lift.EVERY_BITS} bits in all (every input can be compared): {len(small)} functions, "
          f"{sum(1 for r in small if r['lift'] == 'lifted')} of them lift." + NL)
    for where in ("vmlinux", "module"):
        part = [r for r in rows if r["where"] == where]
        print(f"- In {where if where == 'vmlinux' else 'the modules built'}: {len(part)} functions, {sum(1 for r in part if r['lift'] == 'lifted')} lift.")
    print()
    print("| What stops a function | Functions it stops | Functions it alone stops |")
    print("|---|---|---|")
    for cause, count in sorted(stops.items(), key=lambda item: (-item[1], item[0])):
        print(f"| {cause} | {count} | {alone.get(cause, 0)} |")
    print()
    print("| Source (top 20 by functions that lift) | Functions that lift |")
    print("|---|---|")
    for source, count in sorted(by_file.items(), key=lambda item: (-item[1], item[0]))[:20]:
        print(f"| `{source}` | {count} |")
    print()
    print("- Lifted here means translated to a model. None of these was checked by LexLean, run beside its original, or run in the kernel by this survey.")
    print("- The code read is the shipped, optimised form, the census's: a function the compiler folded into its callers has no record.")
    print("- A function is counted under every cause it has; the second column is those with one cause only.")
    return rows


# Certified bodies' files put into the κ store this run: stored, failed, or missing a file.
CERTIFIED_PUT = {"stored": 0, "failed": 0, "no files": 0}


def projects_at_once():
    """"auto": one project per two cores, LexLean's build and the Lean beside it each a core at
    full load (UORust's production_build, UOR-Foundation/UORust, crates/uorust/src/certify.rs),
    and no more than memory holds: the smaller of the container's limit and the memory free now,
    less 1 GiB for the rest of the job, over one project's peak (LANE_PROJECT_PEAK_MIB; 5,000 until
    measured, the vsock session's 4,895 MiB with one project building)."""
    cores = (os.cpu_count() or 2) // 2
    free = []
    try:
        with open("/proc/meminfo") as handle:
            free += [int(line.split()[1]) // 1024 for line in handle if line.startswith("MemAvailable:")]
    except OSError:
        pass
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as handle:
                limit = handle.read().strip()
            if limit.isdigit() and int(limit) < 1 << 50:
                free.append(int(limit) // (1 << 20))
        except OSError:
            pass
    peak = int(os.environ.get("LANE_PROJECT_PEAK_MIB") or 5000)
    by_memory = (min(free) - 1024) // peak if free else cores
    chosen = max(1, min(cores, by_memory))
    print("projects at once: %d (cores allow %d, memory %s MiB allows %s at %d MiB each)"
          % (chosen, cores, min(free) if free else "unknown", by_memory, peak), file=sys.stderr, flush=True)
    return chosen


def measured_bundles():
    """Once a job, after the first bundle's build: what LexLean left in the project, by its top
    folders, in files and MB, to stderr, so the part that is the same in every project (a
    prelude worth keeping by κ) can be told from the project's own. Sizes and names only. Here,
    not in lane.py, so a row's code key stays the same."""
    if getattr(lane.project_bundle, "measured", False):
        return
    original, seen = lane.project_bundle, []

    def wrapped(folder, members, log):
        result = original(folder, members, log)
        if not seen:
            seen.append(folder)
            sizes = {}
            for heavy in (".lake", ".lexlean"):
                for where, _, names in os.walk(os.path.join(folder, heavy)):
                    place = "/".join(os.path.relpath(where, folder).replace(chr(92), "/").split("/")[:3])
                    for name in names:
                        try:
                            size = os.path.getsize(os.path.join(where, name))
                        except OSError:
                            continue
                        count, total = sizes.get(place, (0, 0))
                        sizes[place] = (count + 1, total + size)
            for place, (count, total) in sorted(sizes.items(), key=lambda item: -item[1][1])[:25]:
                print("build outputs: %s: %d files, %.1f MB" % (place, count, total / 1e6), file=sys.stderr, flush=True)
        return result
    wrapped.measured = True
    lane.project_bundle = wrapped


def tested(tree, out, size, limit, shard=0, of=1):
    """Step one of the large run: everything that lifts, through LexLean's check and projection
    in bundles, then beside its compiled original on the host, with a planted defect. No kernel
    is run here; lockstep stays "not run" and no line is counted as covered."""
    work = os.path.join(out, "work")
    rows = survey(tree, out, keep=work)
    taken = [r for r in rows if r["lift"] == "lifted" and r.get("folder")]
    # vmlinux first, then modules; a fixed order so a limit cuts the same functions each time.
    taken.sort(key=lambda r: (r["where"] != "vmlinux", r["source"], r["symbol"]))
    only = os.environ.get("LANE_ONLY")
    if only:
        # One function, or a few by name, alone: to see whether a refusal follows it out of its bundle.
        taken = [r for r in taken if r["symbol"] in only.split(",")]
    if limit:
        taken = taken[:limit]
    # One model a body: functions that are the same code under other names share its row.
    by_folder = {}
    for r in taken:
        r.update({"checked": "not run", "differential": "not run", "defect": "not run", "lockstep": "not run"})
        by_folder.setdefault(r["folder"], dict(r))
    order = list(by_folder)
    if of > 1:
        # One runner of several: every body goes to exactly one of them, by its place in the fixed order.
        order = [folder for at, folder in enumerate(order) if at % of == shard]
        mine = set(order)
        taken = [r for r in taken if r["folder"] in mine]
        by_folder = {folder: by_folder[folder] for folder in order}
    if not order:
        # A part handed nothing fails, so a fault upstream (no survey, no lift) never reads as a pass.
        sys.exit("part %d of %d was handed no function to test: a fault of the run, not a result" % (shard, of))
    # Rows kept from earlier runs, by the address of the lifted model's text: a body whose model
    # already has a settled row is not run again. A kept row holds verdicts and counts, no text.
    kept_at = os.path.join(out, "rows")
    os.makedirs(kept_at, exist_ok=True)
    KEPT = ("checked", "differential", "defect", "projected_lines", "unsafe_projected", "entry_lines", "unsafe_entry", "raw_pointers", "seconds", "inputs", "defect_in", "defect_kind")
    tools = os.environ.get("LANE_TOOLS")

    def certify_key(folder):
        """Step "certify": the model, the program beside its original, the original alone (the
        three files the results branch's address is made of), under the lane's code and LexLean."""
        return kstore.step("certify", tools, {role: kstore.of_file(os.path.join(work, folder, part))
                                              for role, part in (("model", "parts.json"), ("entry", "differ.rs"), ("original", "original.ll"))})

    # The tools, every one by version (keep.code); a row made with any other is not this one's.
    code_key = os.environ.get("LANE_CODE") or keep.code(os.path.dirname(os.path.abspath(__file__)))

    def address(folder):
        return keep.verdict_address(os.path.join(work, folder), code_key)

    todo, reused = [], 0
    for folder in order:
        path = os.path.join(kept_at, address(folder) + ".json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                by_folder[folder].update({k: v for k, v in json.load(handle).items() if k in KEPT})
            reused += 1
        else:
            todo.append(folder)
    # A project at a time, its rows kept as soon as it is done: a run that is stopped loses only
    # the project in flight. No new project is started once the time allowed is nearly spent.
    # Several projects side by side (LANE_BUNDLES_AT_ONCE), each its own LexLean folder and lock.
    asked = os.environ.get("LANE_BUNDLES_AT_ONCE") or "1"
    at_once = max(1, projects_at_once() if asked == "auto" else int(asked))
    project_size, size = size, size * at_once
    began, allowed, unreached = time.time(), float(os.environ.get("LIFT_SECONDS") or 0), 0
    for start in range(0, len(todo), size):
        group = todo[start:start + size]
        if allowed and time.time() - began > allowed:
            unreached += len(group)
            continue
        # Said as it goes, to the log and not the report: which project, and how long so far.
        print("project %d of %d begins at %d seconds; %d bodies kept from earlier runs"
              % (start // size + 1, (len(todo) + size - 1) // size, time.time() - began, reused), file=sys.stderr, flush=True)
        measured_bundles()
        lane.through(by_folder, group, work, project_size, os.cpu_count() or 2, at_once)
        for folder in group:
            row = by_folder[folder]
            # A certified body's projection, for a run that links it into a kernel (the built-in
            # swap): step "certify" over the files its verdict rests on. Such a run takes the
            # verdict from the results branch and runs the side-by-side test again itself.
            # Certified: checked, agreeing, and its planted defect caught; a body with no defect
            # planted, or one not caught, is not certified and its files are not kept.
            if tools and row.get("checked") == "kernel-checked" and re.fullmatch(r"\d+ compared, 0 differ", row.get("differential", "")) \
                    and str(row.get("defect", "")).startswith("caught"):
                here = os.path.join(work, folder)
                outputs = {role: os.path.join(here, name) for role, name in
                           (("projected", "lifted_model.rs"), ("defect", "defect_model.rs"), ("boundary", "boundary.rs"))
                           if os.path.isfile(os.path.join(here, name))}
                if "projected" in outputs and "boundary" in outputs:
                    stored = kstore.keep_files(certify_key(folder), outputs)
                    CERTIFIED_PUT["stored" if stored else "failed"] += 1
                else:
                    CERTIFIED_PUT["no files"] += 1
                    print("certify: %s has %s" % (folder, sorted(outputs)), file=sys.stderr, flush=True)
            if row.get("checked") == "kernel-checked" and re.fullmatch(r"\d+ compared, \d+ differ", row.get("differential", "")):
                with open(os.path.join(kept_at, address(folder) + ".json"), "w", encoding="utf-8") as handle:
                    json.dump(dict({k: row[k] for k in KEPT if k in row}, symbol=row["symbol"], source=row["source"]), handle)
        for name in os.listdir(work):
            if name.startswith("bundle-") and os.path.isdir(os.path.join(work, name)):
                shutil.rmtree(os.path.join(work, name), ignore_errors=True)
    for r in taken:
        first = by_folder[r["folder"]]
        for field in ("checked", "differential", "defect", "projected_lines", "unsafe_projected", "entry_lines", "unsafe_entry", "raw_pointers", "stopped", "inputs"):
            if field in first:
                r[field] = first[field]
        r["model_of"] = first["symbol"] if first["symbol"] != r["symbol"] or first["source"] != r["source"] else "-"
    checked = [r for r in taken if r["checked"] == "kernel-checked"]
    agree = [r for r in checked if re.fullmatch(r"\d+ compared, 0 differ", r["differential"])]
    caught = [r for r in agree if r["defect"].startswith("caught")]
    # Which function did not pass, by name, to the log: names and verdicts, nothing of the code.
    for r in taken:
        if r not in agree and r["checked"] != "not run":
            print("did not pass: %s in %s: %s; %s" % (r["symbol"], r["source"], r["checked"][:120], r["differential"][:60]), file=sys.stderr, flush=True)
        elif r["defect"] == "not caught":
            print("planted defect not caught: %s in %s" % (r["symbol"], r["source"]), file=sys.stderr, flush=True)
    caught = [r for r in agree if r["defect"].startswith("caught")]
    with open(os.path.join(out, "tested.tsv"), "w", encoding="utf-8", newline=NL) as handle:
        handle.write(TAB.join(["key", "symbol", "source", "in", "lift", "checked", "side by side", "planted defect", "lockstep",
                               "model words", "projected lines", "unsafe projected", "entry lines", "unsafe entry", "raw pointers", "body", "same body as", "inputs"]) + NL)
        for r in taken:
            handle.write(TAB.join(str(r.get(f, "-")) for f in ("key", "symbol", "source", "where", "lift", "checked", "differential", "defect",
                                                                "lockstep", "definitions", "projected_lines", "unsafe_projected",
                                                                "entry_lines", "unsafe_entry", "raw_pointers", "body", "model_of", "inputs")) + NL)
    print(NL + "### What lifts, checked and run beside its original" + (f": part {shard + 1} of {of}" if of > 1 else "") + NL)
    print(f"{len(taken)} functions taken ({sum(1 for r in taken if r['where'] == 'vmlinux')} in vmlinux), which are {len(order)} distinct bodies: "
          f"one model a body, and a function that is the same code under another name shares its row. "
          f"**{len(checked)} checked by LexLean** (`kernel-checked`); **{len(agree)} agree with the compiled original** on every input given; "
          f"{len(caught)} of those caught the planted defect." + NL)
    print(f"- {reused} of the {len(order)} bodies kept their row from an earlier run (same model text, same lifter, same LexLean) and were not run again."
          + f" {sum(1 for r in agree if r.get('inputs') == 'every')} of those that agree were compared on every input their numbers can take, not a sample."
          + (f" **{unreached} were not reached in the time allowed and read `not run`: the next run takes them up.**" if unreached else "") + NL)
    print(f"- Reuse by κ in this part: {reused} of {len(order)} bodies from settled rows ({100 * reused // max(1, len(order))}%); "
          f"{len(taken) - len(order)} functions took a row of another name's same body; "
          f"memo reads {kstore.READS['hit']} found, {kstore.READS['miss']} not there; "
          f"certified files into the store: {CERTIFIED_PUT['stored']} stored, {CERTIFIED_PUT['failed']} failed, "
          f"{CERTIFIED_PUT['no files']} without their files (store {'on' if kstore.ON else 'off'}, tools {'set' if tools else 'unset'}); "
          f"LexLean projects: {lane.PROJECTS['built']} built, {lane.PROJECTS['restored']} taken from the store after verify-artifact, "
          f"{lane.PROJECTS['refused on restore']} refused on restore, {lane.PROJECTS['kept']} kept." + NL)
    if lane.HEAVY:
        # For the owner to judge a larger runner by evidence.
        print(f"- **Projects over {lane.HEAVY_MB:,} MB in one process** (run alone from now on): "
              + "; ".join(f"{name} {mb:,} MB ({', '.join(names)})" for name, mb, names in lane.HEAVY) + "." + NL)
    label = os.environ.get("LANE_COMPILER_LABEL")
    if label:
        # An unreleased compiler: its own column, never counted as certified.
        print(f"- **Compiler: {label}.** These verdicts are a test only: not certified, no rows kept, no certified files kept." + NL)
    print(f"- LexLean: {os.environ.get('LEXLEAN_TAG', '-')}, binary sha256 {os.environ.get('LEXLEAN_BIN_SHA256', '-')}; "
          + "; ".join(f"{name}={os.environ[name]}" for name in sorted(os.environ) if name.startswith("LEXLEAN_VERIFY_")) + "." + NL)
    print(f"- LexLean's time by step, all projects of this part summed (verification width "
          f"{os.environ.get('LEXLEAN_VERIFY_WIDTH') or '1'}): "
          + ", ".join(f"{step} {seconds:.0f} s" for step, seconds in sorted(lane.SPENT.items())) + "." + NL)

    def ranked(title, values):
        counts = {}
        for value in values:
            value = re.sub(r"\d+", "N", value)[:110]
            counts[value] = counts.get(value, 0) + 1
        if counts:
            print("| " + title + " | Functions |")
            print("|---|---|")
            for value, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:25]:
                print(f"| {value} | {count} |")
            print()

    asked = files_asked()
    if asked is not None:
        by_file(tree, asked, rows, taken)
    ranked("LexLean, where it did not say `kernel-checked`", [r["checked"] for r in taken if r["checked"] != "kernel-checked"])
    ranked("Side by side, where it did not agree", [r["differential"] for r in checked if r not in agree])
    ranked("Planted defect, where it was not caught", [r["defect"] for r in agree if r not in caught])
    print("- `kernel-checked` is LexLean's check of the projection. Side by side is a test on 200,000 inputs a function against its original compiled alone on the host. Neither is a proof that a model is its function.")
    print("- No kernel ran here: lockstep is not run for any of these, and none of their lines counts as covered.")
    print("- A planted defect not caught may be a change the function's result does not depend on; it is listed, not excused.")


def by_file(tree, asked, rows, taken):
    """The whole-file batch, a line a file: what this build's code holds of it, and how far each
    function got. A file is whole when every function found in it agrees or is empty."""
    symbols = set()
    if os.path.isfile(os.path.join(tree, "vmlinux")):
        listed = subprocess.run(["llvm-nm", "--defined-only", "vmlinux"], cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
        symbols = {line.split()[-1] for line in listed.splitlines() if len(line.split()) == 3}
    done = {(r["place"], r["symbol"]): r for r in taken}
    found = {}
    for r in rows:
        mark = (r["place"], r["symbol"])
        best = done.get(mark, r)
        if mark not in found or (found[mark]["lift"] != "lifted" and best["lift"] == "lifted"):
            found[mark] = best
    print("### Whole files, a line a file" + NL)
    print("| File | Kind | Functions the census counts | Found in this build's code | Empty | Lifted | Checked by LexLean | Agree side by side | Planted defect caught "
          "| A symbol in vmlinux | Whole | What stopped the rest |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    whole, totals = [], [0] * 8
    for path in sorted(asked, key=lambda p: (-(asked[p] or 0), p)):
        mine = [r for (place, _), r in sorted(found.items()) if place == path]
        empty = [r for r in mine if r["lift"] == "empty"]
        lifted = [r for r in mine if r["lift"] == "lifted"]
        checked = [r for r in lifted if r.get("checked") == "kernel-checked"]
        agree = [r for r in checked if re.fullmatch(r"\d+ compared, 0 differ", r.get("differential", ""))]
        caught = [r for r in agree if r.get("defect", "").startswith("caught")]
        named = [r for r in mine if r["symbol"] in symbols]
        causes = {}
        for r in mine:
            if r["lift"] == "refused":
                for cause in sorted({family(c) for c in r["causes"]}):
                    causes[cause] = causes.get(cause, 0) + 1
            elif r["lift"] == "lifted" and r not in agree:
                text = re.sub(r"\d+", "N", (r.get("checked") if r not in checked else r.get("differential")) or "not run")[:60]
                causes[text] = causes.get(text, 0) + 1
        verdict = "nothing found" if not mine else "yes" if len(agree) + len(empty) == len(mine) else "no"
        if verdict == "yes" and asked[path] is not None and len(mine) != asked[path]:
            verdict = "yes, of those found"
        if verdict.startswith("yes"):
            whole.append(path)
        for at, value in enumerate((asked[path] or 0, len(mine), len(empty), len(lifted), len(checked), len(agree), len(caught), len(named))):
            totals[at] += value
        print("| `%s` | %s | %s | %d | %d | %d | %d | %d | %d | %d of %d | %s | %s |" % (
            path, "header" if path.endswith(".h") else "source", asked[path] if asked[path] is not None else "-", len(mine), len(empty), len(lifted),
            len(checked), len(agree), len(caught), len(named), len(mine), verdict,
            ", ".join("%s (%d)" % item for item in sorted(causes.items(), key=lambda item: (-item[1], item[0]))) or "-"))
    print("| **All** | | %d | %d | %d | %d | %d | %d | %d | %d | %d files | |" % (tuple(totals) + (len(whole),)))
    print()
    print("- Found in this build's code: functions the compiler kept a body for in some object. One folded into every caller has no body and is not found; the census counted bodies the same way, but its count can differ where a header's function is kept in one object and not another.")
    print("- Empty: returns nothing and writes nothing, so there is no model to check; counted apart, and it does not stop a file being whole.")
    print("- Agree side by side: the model's projection against the function's own code compiled alone on the host, 200,000 generated inputs. A test, not a proof. No kernel ran.")
    print("- A symbol in vmlinux: the name is in the linked kernel's symbol table. A function without one was folded into its callers there: it can be compared, not swapped.")
    print("- Whole: every function found agrees or is empty. Whole files: " + (", ".join("`%s`" % path for path in whole) or "none") + "." + NL)


def register(paths):
    """The rows as lines for the register."""
    for path in sorted(paths):
        with open(path, encoding="utf-8") as handle:
            row = json.load(handle)
        if row.get("lift") == "in the register" or not row.get("key"):
            continue
        row = dict(row, causes=", ".join(f"{c} ({n})" for c, n in row.get("causes", {}).items()) or "-",
                   form=row.get("form", "-").split(":")[0])
        print(TAB.join(str(row.get(field, "-")) for field in FIELDS))


def recorded(folder, wanted):
    """The recording job's count: for each function, the calls the machine says it recorded
    and the lines read here by position. They must be the same number, and the exercise must
    have run to its end. `wanted` is NAME:WATCHES[:LIMIT] for each function; with LIMIT, calls whose
    third argument (a length) is above it are counted apart: the fixed window does not hold them."""
    places = {}
    with open(os.path.join(folder, "symbols.tsv"), encoding="utf-8") as handle:
        for line in handle:
            words = line.rstrip(NL).split(TAB)
            if len(words) >= 4:
                places[words[0]] = words[1:]
    print("### Recorded calls of kernel functions, in the kernel as built" + NL)
    print("| Function | In | Address in this run | Exercise ran to its end | Calls recorded (the machine's count) | Lines read by position | Note |")
    print("|---|---|---|---|---|---|---|")
    bad = False
    for item in wanted:
        fields = item.split(":")
        name, watches = fields[0], int(fields[1])
        limit = int(fields[2]) if len(fields) > 2 else None
        where, address, note = (places.get(name) or ["-", "not run", "-"])[:3]

        def said(ending):
            path = os.path.join(folder, name + ending)
            if not os.path.isfile(path):
                return None
            with open(path, encoding="utf-8", errors="replace") as handle:
                return handle.read()

        calls = said(".calls")
        if calls is None:
            print(f"| `{name}` | {where} | {address} | not run | - | - | {note} |")
            bad = bad or not address.startswith("no symbol")
            continue
        counted = None
        for line in (said(".trace") or "").splitlines():
            words = line.split()
            if len(words) == 2 and words[0] == "unit-calls":
                counted = int(words[1])
        ended = (said(".status") or "").strip() == "0" and (said(".ended") or "0").strip() not in ("", "0")
        lines = read = longer = 0
        for line in calls.split(NL):
            line = line.rstrip(chr(13))
            if not line:
                continue
            lines += 1
            words = line.split(" ")
            good = len(words) == 6 + (2 + watches if watches else 0) and re.fullmatch(r"[0-9a-f]+", words[0]) is not None
            if good and watches:
                good = words[6] == "e0" and len(words[7].split(",")) == 6 and all(">" in word for word in words[8:])
            read += 1 if good else 0
            if good and limit is not None and int(words[3], 16) > limit:
                longer += 1
        whole = counted is not None and counted == lines == read
        bad = bad or not whole or not ended
        full = " The probe holds 65,536 calls at most: there may have been more." if counted == 65536 else ""
        if limit is not None:
            full += f" {longer} of the calls have a length above {limit}, which the fixed window does not hold: {read - longer} can be compared."
        print(f"| `{name}` | {where} | `{address}` | {'yes' if ended else 'NO'} | {counted if counted is not None else 'not said'} | {read} of {lines} | "
              f"{note}.{'' if whole else ' COUNTS DIFFER.'}{' The workload does not reach it.' if whole and lines == 0 else ''}{full} |")
    print(NL + "- A function with no calls was watched for the whole exercise and never entered: the workload does not reach it.")
    print("- Each line of a `.calls` file is one call: entry address, rdi, rsi, rdx, bytes the probe read at rsi (may be empty), the value returned in rax; "
          "then, where memory is watched, `e0`, the six argument registers, and for each watched pointer its bytes before`>`after the call.")
    if any(item.split(":")[0] == "kobj_attr_show" for item in wanted):
        print("- `kobj_attr_show`: the probe watches one function a run, so the call it makes through the pointer is not recorded as an event of its own. "
              "It can be checked on the null path and on passing the callee's return through; the forwarded arguments are not checked.")
    if bad:
        sys.exit(1)


def main(argv):
    if len(argv) >= 4 and argv[1] == "recorded":
        recorded(argv[2], argv[3:])
        return
    if len(argv) >= 3 and argv[1] == "register":
        register(argv[2:])
    elif len(argv) == 7 and argv[1] == "batch":
        batch(*argv[2:7])
    elif len(argv) == 4 and argv[1] == "lockstep":
        lockstep(argv[2], argv[3])
    elif len(argv) == 3 and argv[1] == "judge":
        with open(argv[2], encoding="utf-8", errors="replace") as handle:
            module = lift.Module(handle.read())
        for name in module.defined():
            row = lift.judge(module, name)
            print(name, row["key"], row["lift"])
    elif len(argv) in (4, 5, 6, 8) and argv[1] == "tested":
        tested(argv[2], argv[3], int(argv[4]) if len(argv) > 4 else 40, int(argv[5]) if len(argv) > 5 else 0,
               int(argv[6]) if len(argv) > 6 else 0, int(argv[7]) if len(argv) > 7 else 1)
    elif len(argv) == 4 and argv[1] == "survey":
        survey(argv[2], argv[3])
    elif len(argv) == 4 and argv[1] == "survey-keep":
        # The survey with its lifted folders kept in OUT/work, and its rows in OUT/survey-rows.json.
        survey(argv[2], argv[3], keep=os.path.join(argv[3], "work"))
    elif len(argv) == 3 and argv[1] == "names":
        with open(argv[2], "rb") as handle:
            print(json.dumps([b["name"] for b in tomllib.load(handle).get("batch", [])]))
    else:
        sys.exit("usage: kernel.py batch QUEUE NAME TREE WORK REGISTER | lockstep WORK RUNS | names QUEUE")


if __name__ == "__main__":
    main(sys.argv)
