#!/usr/bin/env python3
"""The lifter held to arithmetic, with no compiler and no LexLean: small functions written here
as intermediate code are lifted, the model's text is evaluated by a reader of its notation
written here, and each answer is compared with the same function computed directly.

This tests the lifter's rules (cuts, signs, shifts, branches, packing). That the notation means
to LexLean what this reader takes it to mean is tested in CI, where the projected model runs
beside the compiled original."""
import os
import random
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lift  # noqa: E402

M64 = (1 << 64) - 1


def tokens(text):
    return re.findall(r"[()]|[^\s()]+", text)


def parse(toks, at):
    if toks[at] == "(":
        out, at = [], at + 1
        while toks[at] != ")":
            node, at = parse(toks, at)
            out.append(node)
        return out, at + 1
    return toks[at], at + 1


class Model:
    def __init__(self, text):
        self.words = {}
        for found in re.finditer(r"  name: (\w+),\n  parameters: \[(.*?)\],\n  result: \w+,\n  body: (.*?),\n  axioms", text, re.S):
            params = [p.split(":")[0].strip() for p in found.group(2).split(",") if p.strip()]
            body, _ = parse(tokens(found.group(3)), 0)
            self.words[found.group(1)] = (params, body)

    def run(self, name, args):
        params, body = self.words[name]
        assert len(params) == len(args), (name, len(params), len(args))
        return self.value(body, dict(zip(params, args)))

    def value(self, node, env):
        if isinstance(node, str):
            return env[node]
        head = node[0]
        if head == "prim":
            op = node[1]
            end = node.index(":")
            a = [self.value(n, env) for n in node[2:end]]
            if op == "bit_xor":
                return a[0] ^ a[1]
            if op == "bit_or":
                return a[0] | a[1]
            if op == "bit_and":
                return a[0] & a[1]
            if op == "equal":
                return a[0] == a[1]
            if op == "less_than":
                return a[0] < a[1]
            if op == "checked_add":
                return a[0] + a[1] if a[0] + a[1] <= M64 else None
            if op == "checked_multiply":
                return a[0] * a[1] if a[0] * a[1] <= M64 else None
            # A shift by the width or more has no answer; a shift left drops what leaves the top.
            if op == "shift_right":
                return a[0] >> a[1] if a[1] < 64 else None
            if op == "shift_left":
                return (a[0] << a[1]) & M64 if a[1] < 64 else None
            raise AssertionError(op)
        if head == "if":
            then, other = node.index("then"), node.index("else")
            test = self.value(node[1] if then == 2 else node[1:then], env)
            return self.value(node[then + 1], env) if test else self.value(node[other + 1], env)
        if head == "match":
            found = self.value(node[1], env)
            none = node.index("Option.none")
            some = node.index("Option.some")
            if found is None:
                return self.value(node[none + 2], env)
            return self.value(node[some + 3], dict(env, **{node[some + 1]: found}))
        if len(node) == 3 and node[1] == ":":
            return int(node[0])
        return self.run(head, [self.value(n, env) for n in node[1:]])


def rol(x, by, width=32):
    by %= width
    return ((x << by) | (x >> (width - by))) & ((1 << width) - 1) if by else x


def signed(x, width):
    return x - (1 << width) if x >> (width - 1) else x


CASES = []

# Reads four words at the first pointer and two at the second; writes two back; returns one.
CASES.append(("mix", '''
define dso_local i32 @mix(ptr noundef %0, ptr noundef readonly %1) local_unnamed_addr #0 {
  %3 = load i32, ptr %0, align 4, !tbaa !5
  %4 = getelementptr inbounds nuw i8, ptr %0, i64 4
  %5 = load i32, ptr %4, align 4, !tbaa !5
  %6 = getelementptr inbounds [8 x i32], ptr %1, i64 0, i64 1
  %7 = load i32, ptr %6, align 4
  %8 = load i32, ptr %1, align 4
  %9 = xor i32 %5, %3
  %10 = and i32 %9, %7
  %11 = add i32 %10, %8
  %12 = add i32 %11, 1518500249
  %13 = tail call i32 @llvm.fshl.i32(i32 %12, i32 %12, i32 19)
  %14 = sub i32 %13, %5
  %15 = or i32 %14, %3
  %16 = shl i32 %15, 3
  %17 = lshr i32 %14, 7
  %18 = xor i32 %16, %17
  store i32 %18, ptr %0, align 4
  store i32 %13, ptr %4, align 4
  ret i32 %14
}
''', lambda rng: (lambda a, b, c, d: (
    [("p", 0, [a, b], 4), ("p", 1, [d, c], 4)],
    (lambda r13: (lambda r14: {"ret": r14, "mem": {(0, 0, 32): (((r14 | a) << 3) & 0xFFFFFFFF) ^ (r14 >> 7), (0, 4, 32): r13}})(
        (r13 - b) & 0xFFFFFFFF))(rol(((((b ^ a) & c) + d) + 1518500249) & 0xFFFFFFFF, 19))))(*[rng.getrandbits(32) for _ in range(4)])))

# Branches, a join, signed comparison, sign extension, arithmetic shift, 64-bit sums, a multiply.
CASES.append(("pick", '''
define dso_local i64 @pick(i32 noundef %0, i16 noundef signext %1, i64 noundef %2) local_unnamed_addr #0 {
  %4 = sext i16 %1 to i32
  %5 = icmp slt i32 %0, %4
  br i1 %5, label %6, label %10

6:                                                ; preds = %3
  %7 = ashr i32 %0, 3
  %8 = mul nsw i32 %7, %4
  %9 = zext i32 %8 to i64
  br label %14

10:                                               ; preds = %3
  %11 = zext i32 %0 to i64
  %12 = sub i64 %2, %11
  %13 = lshr i64 %12, %11
  br label %14

14:                                               ; preds = %10, %6
  %15 = phi i64 [ %9, %6 ], [ %13, %10 ]
  %16 = add i64 %15, %2
  %17 = icmp ugt i64 %16, 1000
  %18 = select i1 %17, i64 %16, i64 -5
  %19 = tail call i64 @llvm.bswap.i64(i64 %18)
  ret i64 %19
}
''', None))


def pick_case(rng):
    a, b, c = rng.choice([rng.getrandbits(32), rng.getrandbits(6)]), rng.getrandbits(16), rng.getrandbits(64)
    given = [("s", a), ("s", b), ("s", c)]
    if signed(a, 32) < signed(b, 16):
        join = ((signed(a, 32) >> 3) * signed(b, 16)) & 0xFFFFFFFF
    elif a < 64:
        join = ((c - a) & M64) >> a
    else:
        # A shift by the width or more has no defined answer: nothing to compare.
        return given, {"ret": None, "mem": {}}
    total = (join + c) & M64
    kept = total if total > 1000 else (-5) & M64
    return given, {"ret": int.from_bytes(kept.to_bytes(8, "little"), "big"), "mem": {}}


CASES[-1] = (CASES[-1][0], CASES[-1][1], pick_case)

# A switch with a join after it: four cases, two of them to one place, and the rest.
CASES.append(("choose", '''
define i32 @choose(i32 %0, i32 %1) {
  switch i32 %0, label %6 [
    i32 1, label %3
    i32 2, label %4
    i32 7, label %3
    i32 -1, label %5
  ]

3:
  %x = add i32 %1, 10
  br label %7

4:
  br label %7

5:
  br label %7

6:
  br label %7

7:
  %r = phi i32 [ %x, %3 ], [ 20, %4 ], [ %1, %5 ], [ 99, %6 ]
  ret i32 %r
}
''', lambda rng: (lambda a, b: ([("s", a), ("s", b)], {"ret": {1: (b + 10) & 0xFFFFFFFF, 7: (b + 10) & 0xFFFFFFFF, 2: 20, 0xFFFFFFFF: b}.get(a, 99), "mem": {}}))(
    rng.choice([1, 2, 7, 0xFFFFFFFF, rng.getrandbits(3), rng.getrandbits(32)]), rng.getrandbits(32))))

# A switch whose join is reached straight from the switch's own block, by a case and by the rest.
CASES.append(("straight", '''
define i32 @straight(i32 %0) {
  switch i32 %0, label %3 [
    i32 4, label %3
    i32 5, label %2
    i32 6, label %3
  ]

2:
  br label %3

3:
  %r = phi i32 [ 11, %1 ], [ 22, %2 ]
  ret i32 %r
}
''', lambda rng: (lambda a: ([("s", a)], {"ret": 22 if a == 5 else 11, "mem": {}}))(rng.choice([4, 5, 6, rng.getrandbits(32)]))))

# Read-only tables: by a variable index, by a fixed one, a single number, and bytes written as text.
CASES.append(("looked", '''
@tab = internal unnamed_addr constant [5 x i32] [i32 3, i32 -1, i32 4, i32 1, i32 5], align 16
@one = dso_local local_unnamed_addr constant i32 77, align 4
@text = private unnamed_addr constant [4 x i8] c"a\\00\\FFz", align 1
@other = dso_local global i32 5, align 4

define i32 @looked(i32 %0, i8 %1) {
  %3 = lshr i32 %0, 30
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds [5 x i32], ptr @tab, i64 0, i64 %4
  %6 = load i32, ptr %5, align 4
  %7 = getelementptr inbounds [5 x i32], ptr @tab, i64 0, i64 2
  %8 = load i32, ptr %7, align 4
  %9 = load i32, ptr @one, align 4
  %10 = and i8 %1, 3
  %11 = getelementptr inbounds i8, ptr @text, i8 %10
  %12 = load i8, ptr %11, align 1
  %13 = zext i8 %12 to i32
  %14 = add i32 %6, %8
  %15 = add i32 %14, %9
  %16 = xor i32 %15, %13
  ret i32 %16
}
''', None))


def looked_case(rng):
    a, b = rng.getrandbits(32), rng.getrandbits(8)
    return [("s", a), ("s", b)], {"ret": (([3, 0xFFFFFFFF, 4, 1, 5][a >> 30] + 4 + 77) & 0xFFFFFFFF) ^ [97, 0, 255, 122][b & 3], "mem": {}}


CASES[-1] = (CASES[-1][0], CASES[-1][1], looked_case)

# A table read behind the function's own test of the index.
CASES.append(("guarded", '''
@tab = internal unnamed_addr constant [3 x i16] [i16 300, i16 2, i16 -7], align 2

define i32 @guarded(i64 %0) {
  %2 = icmp ult i64 %0, 3
  br i1 %2, label %3, label %7

3:
  %4 = getelementptr inbounds [3 x i16], ptr @tab, i64 0, i64 %0
  %5 = load i16, ptr %4, align 2
  %6 = zext i16 %5 to i32
  br label %7

7:
  %8 = phi i32 [ %6, %3 ], [ 9, %1 ]
  ret i32 %8
}
''', lambda rng: (lambda a: ([("s", a)], {"ret": [300, 2, 65529][a] if a < 3 else 9, "mem": {}}))(rng.choice([0, 1, 2, 3, rng.getrandbits(64)]))))

# What must be refused, each with its cause.
REFUSED = [
    ("loop", '''
define i32 @f(i32 %0) {
  br label %2

2:
  %3 = phi i32 [ %0, %1 ], [ %4, %2 ]
  %4 = add i32 %3, 1
  %5 = icmp eq i32 %4, 10
  br i1 %5, label %6, label %2

6:
  ret i32 %4
}
'''),
    ("call", '''
define i32 @f(i32 %0) {
  %2 = tail call i32 @other(i32 %0)
  ret i32 %2
}
'''),
    ("global", '''
define i32 @f(i32 %0) {
  %2 = load i32, ptr @table, align 4
  ret i32 %2
}
'''),
    ("global", '''
@changes = dso_local global [2 x i32] [i32 1, i32 2], align 4

define i32 @f(i64 %0) {
  %2 = getelementptr inbounds [2 x i32], ptr @changes, i64 0, i64 %0
  %3 = load i32, ptr %2, align 4
  ret i32 %3
}
'''),
    ("global", '''
@tab = internal constant [2 x i32] [i32 1, i32 2], align 4

define void @f(i32 %0) {
  store i32 %0, ptr @tab, align 4
  ret void
}
'''),
    ("global:index-unbounded", '''
@tab = internal constant [5 x i32] [i32 1, i32 2, i32 3, i32 4, i32 5], align 4

define i32 @f(i32 %0) {
  %2 = and i32 %0, 7
  %3 = zext i32 %2 to i64
  %4 = getelementptr inbounds [5 x i32], ptr @tab, i64 0, i64 %3
  %5 = load i32, ptr %4, align 4
  ret i32 %5
}
'''),
    ("variable-offset", '''
define i32 @f(ptr %0, i64 %1) {
  %3 = getelementptr inbounds i32, ptr %0, i64 %1
  %4 = load i32, ptr %3, align 4
  ret i32 %4
}
'''),
    ("read-after-write", '''
define i32 @f(ptr %0, ptr %1) {
  store i32 7, ptr %0, align 4
  %3 = load i32, ptr %1, align 4
  ret i32 %3
}
'''),
    ("conditional-write", '''
define void @f(ptr %0, i32 %1) {
  %3 = icmp eq i32 %1, 0
  br i1 %3, label %4, label %5

4:
  store i32 7, ptr %0, align 4
  br label %5

5:
  ret void
}
'''),
    ("division", '''
define i32 @f(i32 %0, i32 %1) {
  %3 = udiv i32 %0, %1
  ret i32 %3
}
'''),
]


def run_case(name, text, make, rounds):
    with tempfile.TemporaryDirectory() as out:
        path = os.path.join(out, "m.ll")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        row = lift.lift(path, name, out)
        assert row["lift"] == "lifted", row
        with open(os.path.join(out, "project", "src", "Lifted.lex.tex"), encoding="utf-8") as handle:
            model_text = handle.read()
        module = lift.Module(text)
        lifted = lift.Lift(lift.Function(module, name))
        lifted.check()
        lifted.build()
        for needed in ("boundary.rs", "differ.rs", "original.ll"):
            assert os.path.getsize(os.path.join(out, needed)) > 0
    model = Model(model_text)
    rng = random.Random(7)
    done = 0
    for _ in range(rounds):
        given, want = make(rng)
        if want["ret"] is None and not want["mem"]:
            continue
        # The root's inputs, in its own order: scalars by parameter, then reads by place.
        memory = {}
        scalars = {}
        pointer = 0
        for at, item in enumerate(given):
            if item[0] == "s":
                scalars[at] = item[1]
        for item in [g for g in given if g[0] == "p"]:
            for index, word in enumerate(item[2]):
                memory[(item[1], index * item[3], item[3] * 8)] = word
        args = []
        for input_name, kind, param, offset, width in lifted.inputs:
            args.append(scalars[param] & ((1 << width) - 1) if kind == "scalar" else memory[(param, offset, width)])
        groups = lifted.groups()
        for at, group in enumerate(groups):
            word = model.run("root", [at] + args)
            shift = sum(lifted.outputs[m][3] for m in group)
            for member in group:
                which, param, offset, width, _ = lifted.outputs[member]
                shift -= width
                got = (word >> shift) & ((1 << width) - 1)
                expect = want["ret"] if which == "ret" else want["mem"][(param, offset, width)]
                assert got == expect, (name, which, param, offset, hex(got), hex(expect), given)
        done += 1
    return row, done


def main():
    for name, text, make in CASES:
        row, done = run_case(name, text, make, 3000)
        print(f"{name}: lifted, {row['definitions']} definitions, {done} cases agree with the function computed directly")
    for cause, text in REFUSED:
        with tempfile.TemporaryDirectory() as out:
            path = os.path.join(out, "m.ll")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            row = lift.lift(path, "f", out)
            assert row["lift"] == "refused" and cause in row["causes"], (cause, row)
            assert not os.path.exists(os.path.join(out, "project"))
        print(f"refused as it must be: {cause} ({', '.join(row['causes'])})")
    print("the lifter's own test passed")


if __name__ == "__main__":
    main()
