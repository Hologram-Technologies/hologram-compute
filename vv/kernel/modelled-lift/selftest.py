#!/usr/bin/env python3
"""The lifter's own test: its C functions, lifted, run beside their native build.

    selftest.py WORK [LEXLEAN]

selftest.c is compiled twice by the same clang: to intermediate code, which the lifter reads,
and to a shared object, which is called directly. Each function is called on generated inputs;
the lifted definition is run by evaluate.py on the same registers and bytes, and the value
returned and every byte behind every pointer argument must be the same. Then one constant of
each lifted definition is raised by one (the planted defect) and at least one call must differ.
With LEXLEAN given, the module is also held to `lexlean check` in the project beside this file.

Writes WORK/selftest.calls.d/NAME.calls in the recording format, for the Lean driver's own test.
"""
import ctypes
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import lift  # noqa: E402
import module  # noqa: E402

NL = chr(10)
CASES = 300
FUEL = 100000
ALL = (1 << 64) - 1


def tune_compare(case, values, buffers, rnd):
    if case % 4 == 0:
        buffers[1][8:12] = buffers[0][8:12]


def tune_table(case, values, buffers, rnd):
    if case % 8:
        values[0] = 1 + values[0] % 131072
        values[1] = values[1] % (2 * values[0] + 1)
    else:
        values[0] |= 1


def tune_turn(case, values, buffers, rnd):
    if case % 8:
        buffers[0][20] = case % 9


def tune_unhex(case, values, buffers, rnd):
    values[2] = case % 17
    for at in range(len(buffers[1])):
        buffers[1][at] = b"0123456789abcdefABCDEF"[rnd.randrange(22)]
    if case % 5 == 4 and values[2]:
        buffers[1][rnd.randrange(2 * values[2])] = rnd.randrange(256)


def tune_hash(case, values, buffers, rnd):
    values[2] = (case % 17) * 4 if case % 16 != 15 else 1 + case % 3


def tune_outer(case, values, buffers, rnd):
    if case % 2:
        values[0] = (0 - (values[0] % 256)) & ALL


def tune_size(case, values, buffers, rnd):
    if case % 8:
        values[0] = (case % 40) - 20
        values[1] = (case // 40) % 12 - 1


def tune_grid(case, values, buffers, rnd):
    values[1] = case % 5
    values[2] = (case // 5) % 7
    if case % 3 == 0:
        buffers[0][rnd.randrange(32)] = 255


def tune_signed(case, values, buffers, rnd):
    if case % 7 == 0:
        values[1] = 0
    if case % 11 == 0:
        values[0], values[1] = -2147483648, -1
    if case % 3 == 0:
        values[1] = (values[1] % 2001) - 1000


def tune_copy(case, values, buffers, rnd):
    values[2] = case % 40


def tune_scan(case, values, buffers, rnd):
    values[1] = case % 33
    if case % 2:
        buffers[0][rnd.randrange(32)] = 0


def tune_branch(case, values, buffers, rnd):
    if case % 3 == 0:
        values[1] = values[0]
    values[2] = (values[2] % 4001) - 2000


# NAME: (arguments, returns, tune, may trap)
SPECS = {
    "t_compare": (["mem:16", "mem:16"], "s32", tune_compare, False),
    "t_final": (["mem:16", "mem:16"], "s32", None, False),
    "t_table": (["u64", "u64"], "u32", tune_table, False),
    "t_turn": (["mem:24"], "void", tune_turn, False),
    "t_unhex": (["mem:16", "mem:32", "u64"], "s32", tune_unhex, False),
    "t_hash": (["u32", "mem:64", "u32"], "u32", tune_hash, False),
    "t_mix": (["u64", "u64", "mem:16"], "u64", None, False),
    "t_outer": (["u64"], "u32", tune_outer, False),
    "t_show": (["mem:32", "mem:24", "mem:32"], "u64", None, False),
    "t_size": (["s32", "s32"], "s32", tune_size, True),
    "t_grid": (["mem:32", "u32", "u32"], "u32", tune_grid, False),
    "t_stack": (["u32", "u32"], "u32", None, False),
    "t_signed": (["s32", "s32", "s8", "s16"], "u64", tune_signed, False),
    "t_bits": (["u64", "u32", "u16"], "u64", None, False),
    "t_wide": (["u64", "u64"], "u64", None, False),
    "t_copy": (["mem:36", "mem:36", "u32"], "u32", tune_copy, False),
    "t_branch": (["s32", "s32", "s32"], "s32", tune_branch, False),
    "t_scan": (["mem:32", "u32"], "u32", tune_scan, False),
}
# Which constant to raise where the first changes nothing a call can show.
DEFECTS = {"t_branch": 1, "t_unhex": 1, "t_show": 1}
DEFECTS_ALL = dict({name: 0 for name in ("t_inner", "t_fill4")}, **DEFECTS)
BITS = {"u64": 64, "u32": 32, "s32": 32, "s8": 8, "s16": 16, "u16": 16, "void": 0}
NATIVE = {"u64": ctypes.c_uint64, "u32": ctypes.c_uint32, "s32": ctypes.c_int32, "s8": ctypes.c_int8, "s16": ctypes.c_int16,
          "u16": ctypes.c_uint16, "void": None}
CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64)


def run(argv, **more):
    done = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **more)
    if done.returncode != 0:
        print(done.stdout)
        raise SystemExit(f"failed: {' '.join(argv)}")
    return done.stdout


def native_call(function, arguments, traps):
    """The value returned, or 'trap' when the call does not return. A call that may trap runs in a child."""
    if not traps:
        value = function(*arguments)
        return 0 if value is None else value & ALL
    read, write = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read)
        value = function(*arguments)
        os.write(write, str(0 if value is None else value & ALL).encode())
        os._exit(0)
    os.close(write)
    text = os.read(read, 64)
    os.close(read)
    _, status = os.waitpid(child, 0)
    return "trap" if os.WIFSIGNALED(status) else int(text)


# name -> [(a function of the library that returns the global's address, its size)], in the
# order of the lifted function's global parameters
GLOBALS = {}


def cases_of(name, library, machine, entry, calls_out):
    arguments, returns, tune, traps = SPECS[name]
    places = []
    for locator, size in GLOBALS.get(name, []):
        where = getattr(library, locator)
        where.restype, where.argtypes = ctypes.c_void_p, []
        places.append((ctypes.c_ubyte * size).from_address(where()))
    rnd = random.Random(name)
    function = getattr(library, name)
    function.restype = NATIVE[returns]
    function.argtypes = [ctypes.c_void_p if kind.startswith("mem:") else NATIVE[kind] for kind in arguments]
    seen = {"calls": 0, "agree": 0, "differ": 0, "no claim": 0, "first": None}
    made = []
    echo = [0, 0, 0, 0]

    def stand_in(a, b, c):
        echo[:] = [a, b, c, echo[3]]
        return ctypes.c_int64(echo[3] - (1 << 64) if echo[3] >> 63 else echo[3]).value

    native_stand_in = CALLBACK(stand_in)
    stand_in_address = ctypes.cast(native_stand_in, ctypes.c_void_p).value
    for case in range(CASES):
        values, buffers = [], []
        for kind in arguments:
            if kind.startswith("mem:"):
                size = int(kind[4:])
                style = case % 4
                content = bytearray(rnd.randrange(256) if style > 1 else (0 if style == 0 else 255) for _ in range(size))
                buffers.append(content)
                values.append(None)
            else:
                number = rnd.getrandbits(64) if case % 3 else rnd.choice([0, 1, 2, 255, 256, 65535, 1 << 31, (1 << 32) - 1, (1 << 63), ALL])
                values.append(number)
        echo[3] = rnd.getrandbits(64)
        if name == "t_show":
            target = 0 if case % 3 == 0 else stand_in_address
            buffers[1][16:24] = target.to_bytes(8, "little")
        if tune:
            tune(case, values, buffers, rnd)
        held = [ctypes.create_string_buffer(bytes(content), len(content)) for content in buffers]
        registers, passed, windows = [], [], []
        spot = 0
        for at, kind in enumerate(arguments):
            if kind.startswith("mem:"):
                address = ctypes.addressof(held[spot])
                registers.append(address)
                passed.append(address)
                windows.append((address, bytes(buffers[spot])))
                spot += 1
            else:
                bits = BITS[kind]
                number = values[at] & ((1 << bits) - 1)
                registers.append(number)
                passed.append(number - (1 << bits) if kind[0] == "s" and number >> (bits - 1) else number)
        for place in places:
            content = bytes(rnd.randrange(256) if case % 4 > 1 else (0 if case % 4 == 0 else 255) for _ in range(len(place)))
            ctypes.memmove(place, content, len(content))
            windows.append((ctypes.addressof(place), content))
        got = native_call(function, passed, traps)
        after = [bytes(buffer.raw) for buffer in held] + [bytes(place) for place in places]
        memory = {}
        for address, content in windows:
            for at, byte in enumerate(content):
                memory[address + at] = byte
        called = {stand_in_address: lambda a: lambda b: lambda c: lambda d: lambda e: lambda f: (echo[3] if True else 0)}
        answer = machine.call(entry, [ctypes.addressof(place) for place in places] + [memory, called, FUEL] + registers)
        seen["calls"] += 1
        words = [f"{0:x}"] + [f"{r:x}" for r in (registers + [0, 0, 0])[:3]] + ["", "trap:ill" if got == "trap" else f"{got & ((1 << BITS[returns]) - 1) if BITS[returns] else 0:x}"]
        line = " ".join(words) + " e0 " + ",".join(f"{r:x}" for r in (registers + [0] * 6)[:6])
        for (address, before), now in zip(windows, after):
            line += f" {before.hex()}>{now.hex()}"
        if name == "t_show" and int.from_bytes(buffers[1][16:24], "little"):
            line += f" call:{echo[0]:x},{echo[1]:x},{echo[2]:x}>{echo[3]:x}"
        made.append(line)
        if answer == evaluate.NONE:
            seen["no claim"] += 1
            continue
        if answer[1][0] == "Ran.trapped":
            same = got == "trap"
        elif got == "trap":
            same = False
        else:
            _, model_memory, model_value = answer[1]
            bits = BITS[returns]
            same = (not bits) or (model_value == got & ((1 << bits) - 1))
            for (address, _), now in zip(windows, after):
                same = same and all(model_memory.get(address + at) == byte for at, byte in enumerate(now))
        seen["agree" if same else "differ"] += 1
        if not same and seen["first"] is None:
            seen["first"] = case
    if calls_out:
        with open(os.path.join(calls_out, name + ".calls"), "w", encoding="utf-8", newline=NL) as out:
            out.write(NL.join(made) + NL)
    return seen


def main():
    work = sys.argv[1]
    lexlean = sys.argv[2] if len(sys.argv) > 2 else None
    os.makedirs(work, exist_ok=True)
    source = os.path.join(HERE, "selftest.c")
    flags = ["-O2", "-fwrapv", "-fno-strict-aliasing", "-fno-stack-protector", "-fno-vectorize", "-fno-slp-vectorize", "-mno-sse"]
    text = run(["clang"] + flags + ["-S", "-emit-llvm", "-Xclang", "-discard-value-names", "-o", "-", source])
    with open(os.path.join(work, "selftest.ll"), "w", encoding="utf-8", newline=NL) as out:
        out.write(text)
    run(["clang", "-O2", "-fwrapv", "-fno-strict-aliasing", "-shared", "-fPIC", "-o", os.path.join(work, "selftest.so"), source])
    library = ctypes.CDLL(os.path.join(work, "selftest.so"))
    calls_out = os.path.join(work, "selftest.calls.d")
    os.makedirs(calls_out, exist_ok=True)

    failed = []
    for planted in (False, True):
        lifted, refused = lift.lift_module(text, list(SPECS), DEFECTS_ALL if planted else None)
        if not planted:
            for name, cause in sorted(refused.items()):
                print(f"REFUSED {name}: {cause}")
                if name in SPECS:
                    failed.append(f"{name} refused: {cause}")
            body = NL.join(record["text"] for record in lifted)
            with open(os.path.join(work, "selftest.lex"), "w", encoding="utf-8", newline=NL) as out:
                out.write(body)
            with open(os.path.join(work, "Lifted.lex.tex"), "w", encoding="utf-8", newline=NL) as out:
                out.write(module.module([body]))
            with open(os.path.join(work, "selftest.json"), "w", encoding="utf-8", newline=NL) as out:
                import json
                json.dump([{key: value for key, value in record.items() if key != "text"} for record in lifted], out, indent=1)
        machine = evaluate.Machine(evaluate.read_definitions(module.prelude() + NL + NL.join(record["text"] for record in lifted)))
        by_symbol = {record["symbol"]: record for record in lifted}
        print("" if not planted else NL + "With one constant of each raised by one:")
        for name in SPECS:
            if name not in by_symbol:
                continue
            seen = cases_of(name, library, machine, by_symbol[name]["name"], None if planted else calls_out)
            record = by_symbol[name]
            print(f"{name}: calls {seen['calls']} agree {seen['agree']} differ {seen['differ']} no claim {seen['no claim']}"
                  f" ({record['blocks']} blocks, {record['loops']} loops{'; defect: ' + str(record.get('defect')) if planted else ''})")
            if not planted and (seen["differ"] or seen["agree"] == 0):
                failed.append(f"{name}: {seen['differ']} calls differ, {seen['agree']} agree (first differing case {seen['first']})")
            if planted and seen["differ"] == 0:
                failed.append(f"{name}: the planted defect was not caught")
    if lexlean:
        project = os.path.join(HERE, "project")
        target = os.path.join(project, "src", "Lifted.lex.tex")
        import shutil
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(work, "Lifted.lex.tex"), target)
        print(run([lexlean, "check"], cwd=project).strip())
    if failed:
        print(NL + "FAILED" + NL + NL.join(failed))
        raise SystemExit(1)
    print(NL + "the lifter's own test passed")


if __name__ == "__main__":
    sys.setrecursionlimit(400000)
    import threading
    threading.stack_size(512 * 1024 * 1024)
    result = []

    def guarded():
        try:
            main()
            result.append(0)
        except SystemExit as stop:
            print(stop if not isinstance(stop.code, int) else "", end="")
            result.append(stop.code if isinstance(stop.code, int) else 1)

    worker = threading.Thread(target=guarded)
    worker.start()
    worker.join()
    raise SystemExit(result[0] if result else 1)
