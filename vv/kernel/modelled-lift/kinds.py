#!/usr/bin/env python3
"""One tiny function for each kind of instruction the lifter accepts, at each width.

    kinds.py WORK

A fault in how the lifter says one instruction should show here as one failing row, and not
later as a wrong model of a kernel function. The C is written by this script (none of it is
anyone else's), compiled by the same clang to intermediate code and to a shared object, lifted,
and each function is run beside its native build on generated inputs by the same comparison the
self-test uses. The script then lists every (instruction, width) pair the compiler really
emitted for these functions, so the table says what was exercised and not what was hoped for.

Planted defect: the model of one function is run against the native build of another (addition
against subtraction at 32 bits); the comparison must find calls that differ.
"""
import ctypes
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import lift  # noqa: E402
import module  # noqa: E402
import selftest  # noqa: E402

NL = chr(10)
WIDTHS = (8, 16, 32, 64)
HEAD = """typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
typedef signed char s8; typedef short s16; typedef int s32; typedef long long s64;
"""


def functions():
    """[(name, C text, arguments, returns, may trap, tune)]"""
    out = []

    def add(name, text, arguments, returns, traps=False, tune=None):
        out.append((name, text, arguments, returns, traps, tune))

    # variables outside any function: memory at an address the function is given by name.
    # One read, one written, one of the file's own, and one reached only through a callee.
    add("k_global_read", "u32 kg_a; u8 *where_kg_a(void) { return (u8 *)&kg_a; } u32 k_global_read(u32 x) { return kg_a + x; }", ["u32"], "u32")
    add("k_global_write", "u64 kg_b; u8 *where_kg_b(void) { return (u8 *)&kg_b; } void k_global_write(u64 x) { kg_b = x * 3; }", ["u64"], "void")
    add("k_global_own", "static u32 kg_c[4]; u8 *where_kg_c(void) { return (u8 *)kg_c; } u32 k_global_own(u32 i) { kg_c[i & 3] += 7; return kg_c[(i + 1) & 3]; }", ["u32"], "u32")
    add("k_global_through", "static u16 kg_d; u8 *where_kg_d(void) { return (u8 *)&kg_d; } __attribute__((noinline)) u32 k_global_inner(u32 x) { kg_d ^= x; return kg_d; } "
        "u32 k_global_through(u32 x) { return k_global_inner(x) + kg_a; }", ["u32"], "u32")

    for n in WIDTHS:
        u, s = f"u{n}", f"s{n}"
        for word, sign in (("add", "+"), ("sub", "-"), ("mul", "*"), ("and", "&"), ("or", "|"), ("xor", "^")):
            add(f"k_{word}_{n}", f"{u} k_{word}_{n}({u} a, {u} b) {{ return a {sign} b; }}", [u, u], u)
        add(f"k_shl_{n}", f"{u} k_shl_{n}({u} a, {u} b) {{ return a << (b % {n}); }}", [u, u], u)
        add(f"k_lshr_{n}", f"{u} k_lshr_{n}({u} a, {u} b) {{ return a >> (b % {n}); }}", [u, u], u)
        add(f"k_ashr_{n}", f"{s} k_ashr_{n}({s} a, {u} b) {{ return a >> (b % {n}); }}", [s, u], s)
        add(f"k_udiv_{n}", f"{u} k_udiv_{n}({u} a, {u} b) {{ return a / (b | 1); }}", [u, u], u)
        add(f"k_urem_{n}", f"{u} k_urem_{n}({u} a, {u} b) {{ return a % (b | 1); }}", [u, u], u)
        add(f"k_sdiv_{n}", f"{s} k_sdiv_{n}({s} a, {s} b) {{ return a / (b | 1); }}", [s, s], s, True)
        add(f"k_srem_{n}", f"{s} k_srem_{n}({s} a, {s} b) {{ return a % (b | 1); }}", [s, s], s, True)
        for word, sign, kind in (("eq", "==", u), ("ne", "!=", u), ("ult", "<", u), ("ule", "<=", u), ("ugt", ">", u), ("uge", ">=", u),
                                 ("slt", "<", s), ("sle", "<=", s), ("sgt", ">", s), ("sge", ">=", s)):
            add(f"k_{word}_{n}", f"u32 k_{word}_{n}({kind} a, {kind} b) {{ return a {sign} b; }}", [kind, kind], "u32", False, "near")
        add(f"k_select_{n}", f"{u} k_select_{n}(u32 c, {u} a, {u} b) {{ return (c & 1) ? a : b; }}", ["u32", u, u], u)
        add(f"k_load_{n}", f"{u} k_load_{n}({u} *p) {{ return p[1]; }}", ["mem:16"], u)
        add(f"k_loadsigned_{n}", f"s64 k_loadsigned_{n}({s} *p) {{ return p[1]; }}", ["mem:16"], "s64")
        add(f"k_store_{n}", f"void k_store_{n}({u} *p, {u} v) {{ p[1] = v; }}", ["mem:16", u], "void")
        add(f"k_index_{n}", f"{u} k_index_{n}({u} *p, u32 i) {{ return p[i & 3]; }}", ["mem:32", "u32"], u)
        add(f"k_branch_{n}", f"{u} k_branch_{n}({u} a, {u} b, {u} *p) {{ if (a > b) {{ p[0] = a; a -= b; }} else {{ p[1] = b; a += b; }} return a * 3; }}",
            [u, u, "mem:16"], u, False, "near")
        add(f"k_min_{n}", f"{u} k_min_{n}({u} a, {u} b) {{ return a < b ? a : b; }}", [u, u], u, False, "near")
        add(f"k_max_{n}", f"{u} k_max_{n}({u} a, {u} b) {{ return a > b ? a : b; }}", [u, u], u, False, "near")
        add(f"k_smin_{n}", f"{s} k_smin_{n}({s} a, {s} b) {{ return a < b ? a : b; }}", [s, s], s, False, "near")
        add(f"k_smax_{n}", f"{s} k_smax_{n}({s} a, {s} b) {{ return a > b ? a : b; }}", [s, s], s, False, "near")
        add(f"k_satadd_{n}", f"{u} k_satadd_{n}({u} a, {u} b) {{ {u} t = a + b; return t < a ? ({u})-1 : t; }}", [u, u], u, False, "near")
        add(f"k_satsub_{n}", f"{u} k_satsub_{n}({u} a, {u} b) {{ return a > b ? a - b : 0; }}", [u, u], u, False, "near")
        add(f"k_rotl_{n}", f"{u} k_rotl_{n}({u} a, u32 b) {{ b %= {n}; return ({u})((a << b) | (a >> (({n} - b) % {n}))); }}", [u, "u32"], u)
        add(f"k_rotr_{n}", f"{u} k_rotr_{n}({u} a, u32 b) {{ b %= {n}; return ({u})((a >> b) | (a << (({n} - b) % {n}))); }}", [u, "u32"], u)
        for m in WIDTHS:
            if m > n:
                add(f"k_zext_{n}_{m}", f"u{m} k_zext_{n}_{m}({u} a, u{m} b) {{ return (u{m})a + b; }}", [u, f"u{m}"], f"u{m}")
                add(f"k_sext_{n}_{m}", f"s{m} k_sext_{n}_{m}({s} a, s{m} b) {{ return (s{m})a ^ b; }}", [s, f"s{m}"], f"s{m}")
                add(f"k_trunc_{m}_{n}", f"{u} k_trunc_{m}_{n}(u{m} a, u{m} b) {{ return ({u})(a * b); }}", [f"u{m}", f"u{m}"], u)
    for n in (16, 32, 64):
        add(f"k_bswap_{n}", f"u{n} k_bswap_{n}(u{n} a) {{ return __builtin_bswap{n}(a); }}", [f"u{n}"], f"u{n}")
    for n, tail in ((32, ""), (64, "ll")):
        u = f"u{n}"
        add(f"k_popcount_{n}", f"u32 k_popcount_{n}({u} a) {{ return __builtin_popcount{tail}(a); }}", [u], "u32")
        add(f"k_trailing_{n}", f"u32 k_trailing_{n}({u} a) {{ return a ? __builtin_ctz{tail}(a) : {n}; }}", [u], "u32", False, "sparse")
        add(f"k_leading_{n}", f"u32 k_leading_{n}({u} a) {{ return a ? __builtin_clz{tail}(a) : {n}; }}", [u], "u32", False, "sparse")
        add(f"k_abs_{n}", f"s{n} k_abs_{n}(s{n} a) {{ return a < 0 ? -a : a; }}", [f"s{n}"], f"s{n}")
        add(f"k_addcarry_{n}", f"u32 k_addcarry_{n}({u} a, {u} b, {u} *p) {{ return __builtin_add_overflow(a, b, p); }}", [u, u, "mem:16"], "u32")
        add(f"k_subborrow_{n}", f"u32 k_subborrow_{n}({u} a, {u} b, {u} *p) {{ return __builtin_sub_overflow(a, b, p); }}", [u, u, "mem:16"], "u32", False, "near")
    add("k_switch", "u32 k_switch(u32 a) { switch (a % 7) { case 0: return 11; case 1: return 5; case 2: return 97; case 3: return 2; case 5: return 40; default: return a; } }",
        ["u32"], "u32")
    add("k_copy", "void k_copy(u8 *to, u8 *from) { __builtin_memcpy(to, from, 24); }", ["mem:32", "mem:32"], "void")
    # a copy onto itself, both ways: one memory, each byte read before it is written over
    add("k_move_up", "void k_move_up(u8 *p) { __builtin_memmove(p + 3, p, 20); }", ["mem:32"], "void")
    add("k_move_down", "void k_move_down(u8 *p) { __builtin_memmove(p, p + 3, 20); }", ["mem:32"], "void")
    add("k_fill", "void k_fill(u8 *to, u32 v) { __builtin_memset(to + 3, v, 21); }", ["mem:32", "u32"], "void")
    add("k_loop", "u32 k_loop(u8 *p, u32 n) { u32 t = 0; for (u32 i = 0; i < (n & 31); i++) t = t * 31 + p[i]; return t; }", ["mem:32", "u32"], "u32")
    add("k_stack", "u32 k_stack(u32 a, u32 b) { volatile u32 t[4]; t[a & 3] = b; t[(a + 1) & 3] = a; return t[b & 3] + t[a & 3]; }", ["u32", "u32"], "u32")
    return out


def tune_near(case, values, buffers, rnd):
    """Comparisons need their two sides equal, and one apart, more often than chance gives."""
    plain = [at for at, value in enumerate(values) if value is not None]
    if len(plain) >= 2 and case % 4 == 1:
        values[plain[-1]] = values[plain[-2]]
    if len(plain) >= 2 and case % 4 == 2:
        values[plain[-1]] = (values[plain[-2]] + 1) & selftest.ALL


def tune_sparse(case, values, buffers, rnd):
    if case % 4 == 1:
        values[0] = 1 << (case % 64)
    if case % 16 == 3:
        values[0] = 0


def seen_kinds(text, names):
    """(instruction, width) pairs in the intermediate code of the named functions."""
    kinds = {}
    inside = None
    for line in text.split(NL):
        if line.startswith("define "):
            found = re.search(r"@([\w.]+)\(", line)
            inside = found.group(1) if found and found.group(1) in names else None
        elif line == "}":
            inside = None
        elif inside and line.startswith("  "):
            body = line.strip().split(" = ", 1)[-1]
            words = body.split()
            word = words[0]
            if word in ("tail", "musttail", "notail"):
                words = words[1:]
                word = words[0]
            if word == "call":
                named = re.search(r"@llvm\.([\w.]+)", body)
                word = "call " + named.group(1) if named else "call"
                width = ""
            elif word == "icmp":
                word = "icmp " + words[1] if words[1] not in ("samesign",) else "icmp " + words[2]
                width = next((w for w in words[1:] if re.fullmatch(r"i\d+|ptr", w)), "")
            elif word in ("zext", "sext", "trunc"):
                kinds_from = next((w for w in words[1:] if re.fullmatch(r"i\d+", w)), "")
                width = kinds_from + " to " + words[-1]
            elif word in ("store",):
                width = next((w for w in words[1:] if re.fullmatch(r"i\d+|ptr", w)), "")
            elif word in ("load", "getelementptr", "alloca"):
                width = next((w.rstrip(",") for w in words[1:] if re.fullmatch(r"i\d+,?|ptr,?|\[.*", w)), "")
                width = width if re.fullmatch(r"i\d+|ptr", width) else ""
            else:
                width = next((w for w in words[1:] if re.fullmatch(r"i\d+", w)), "")
            kinds.setdefault((word, width), set()).add(inside)
    return kinds


def main():
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    made = functions()
    source = os.path.join(work, "kinds.c")
    with open(source, "w", encoding="utf-8", newline=NL) as out:
        out.write(HEAD + NL.join(text for _, text, _, _, _, _ in made) + NL)
    flags = ["-O2", "-fwrapv", "-fno-strict-aliasing", "-fno-stack-protector", "-fno-vectorize", "-fno-slp-vectorize", "-mno-sse"]
    text = selftest.run(["clang"] + flags + ["-S", "-emit-llvm", "-Xclang", "-discard-value-names", "-o", "-", source])
    selftest.run(["clang", "-O2", "-fwrapv", "-fno-strict-aliasing", "-shared", "-fPIC", "-o", os.path.join(work, "kinds.so"), source])
    library = ctypes.CDLL(os.path.join(work, "kinds.so"))
    for kind in ("u8", "s64"):
        selftest.BITS.setdefault(kind, int(kind[1:]))
    selftest.NATIVE.setdefault("u8", ctypes.c_uint8)
    selftest.NATIVE.setdefault("s64", ctypes.c_int64)
    tunes = {None: None, "near": tune_near, "sparse": tune_sparse}
    names = [name for name, _, _, _, _, _ in made]
    for name, _, arguments, returns, traps, tune in made:
        selftest.SPECS[name] = (arguments, returns, tunes[tune], traps)
    lifted, refused = lift.lift_module(text, names, None)
    by_symbol = {record["symbol"]: record for record in lifted}
    sizes = {"kg_a": 4, "kg_b": 8, "kg_c": 16, "kg_d": 2}
    for record in lifted:
        if record["globals"]:
            selftest.GLOBALS[record["symbol"]] = [("where_" + entry["symbol"], sizes[entry["symbol"]]) for entry in record["globals"]]
    machine = evaluate.Machine(evaluate.read_definitions(module.prelude() + NL + NL.join(record["text"] for record in lifted)))
    failed = []
    agreed = 0
    silent = []
    for name in names:
        if name not in by_symbol:
            failed.append(f"{name}: refused: {refused.get(name, 'not found')}")
            continue
        seen = selftest.cases_of(name, library, machine, by_symbol[name]["name"], None)
        if seen["differ"] or seen["agree"] == 0:
            failed.append(f"{name}: calls {seen['calls']} agree {seen['agree']} differ {seen['differ']} no claim {seen['no claim']} (first differing case {seen['first']})")
        else:
            agreed += 1
            if seen["no claim"]:
                silent.append(f"{name} ({seen['no claim']})")
    kinds = seen_kinds(text, set(names))
    print(f"{len(names)} functions written, {len(by_symbol)} lifted, {agreed} agree with their native build on every call the model makes a claim about ({selftest.CASES} calls each).")
    if silent:
        print("No claim on some calls (the native build trapped or the model's checked arithmetic declined): " + ", ".join(silent))
    print(NL + f"{len(kinds)} pairs of instruction and width the compiler emitted for them, each inside a function that agrees unless named below:" + NL)
    print("| Instruction | Widths |" + NL + "|---|---|")
    by_word = {}
    for (word, width), _ in sorted(kinds.items()):
        by_word.setdefault(word, []).append(width or "-")
    for word, widths in sorted(by_word.items()):
        print(f"| {word} | {', '.join(widths)} |")

    # planted defect: one function's model against another function's native build
    wrong = selftest.cases_of("k_sub_32", library, machine, by_symbol["k_add_32"]["name"], None)
    print(NL + f"Planted defect (the model of addition at 32 bits against native subtraction): {wrong['differ']} of {wrong['calls']} calls differ.")
    if wrong["differ"] == 0:
        failed.append("the planted defect was not caught")
    if failed:
        print(NL + "FAILED" + NL + NL.join(failed))
        raise SystemExit(1)
    print(NL + "every instruction kind agrees")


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
