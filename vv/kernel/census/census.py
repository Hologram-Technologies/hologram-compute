#!/usr/bin/env python3
"""A census of the functions compiled into the kernel this track builds: one record a function,
what each does that a LexLean 0.4.6 model cannot say, and how many do none of it.

Run inside the kept build tree. It writes counts, hashes, symbol names and causes; no kernel
source and no intermediate code leaves the job.

Method, so that any run gives the same register:
  1. The sources are those of the coverage count: the `.c` file of every object that `vmlinux.a`
     or one of the machine's 17 modules lists. Assembly sources have no functions here; they are
     counted as files and left out.
  2. Each source is compiled again by the command the build saved beside its object, with the
     output changed to LLVM's intermediate code as text (`-S -emit-llvm`), line numbers only
     (`-gline-tables-only`) and local names dropped. It is the code after the compiler's own
     optimisation, the same the object was made from: a function inlined everywhere and never
     emitted is no record.
  3. A function's record is read off that text: see CAUSES below. A function with no cause and
     no call is pure. One with no cause whose calls all reach pure functions (closed over calls)
     would be pure once those are lifted.
  4. Its key is the hash of its text with debugging references, attribute numbers and the
     numbering of unnamed strings removed.
  5. Its lines are from the line its definition starts on to the last line any of its own
     instructions carries (instructions inlined from elsewhere do not count).
  6. Two shapes a machine pass can take are counted beside the classes. Shape 1: no loop; every
     load and store is at a constant offset from a pointer argument; no load can follow a store;
     no other cause; it calls nothing, or only shape 1 functions. Shape 2: one loop, not nested;
     every load and store is reached from a pointer argument (any offset) or reads a constant
     table, and at least one is; no other cause; it calls only shape 1 functions. `1c` is shape 1
     but for reads of a constant table; `2+` is shape 2 but for the number of loops.
  7. What to teach the lifter next is asked of the same records. Each function has a list of
     needs beyond shape 1 without calls (see EXTENSIONS), and some it can never meet here (marked
     `!`). An extension is tried by counting the functions whose needs it then covers, calls
     closed to a fixed point; the best is added and the question repeated. A callee is ranked by
     the callers it alone holds back once every extension is on.
  8. A function defined in a header and emitted by many sources is one record: the same file,
     line and name.
"""
import hashlib
import json
import multiprocessing
import os
import re
import subprocess
import sys

try:
    import blake3  # type: ignore

    def digest(data):
        return blake3.blake3(data).hexdigest()

    HASH = "blake3"
except ImportError:

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    HASH = "sha256"

# What stops a function, in the order the table prints a tie.
CAUSES = [
    ("ptr-read", "reads through a pointer"),
    ("ptr-write", "writes through a pointer"),
    ("global", "reads or writes a global variable"),
    ("percpu", "per-CPU state (the gs segment)"),
    ("stack", "memory on its own stack (a local array, struct or address-taken variable)"),
    ("loop", "a loop"),
    ("indirect", "a call through a function pointer"),
    ("lock", "takes or releases a lock"),
    ("atomic", "an atomic operation"),
    ("trap", "a BUG or WARN trap"),
    ("jump-label", "a static key (a patched jump)"),
    ("asm", "other inline assembly"),
    ("outside", "calls a function that is not in the census (assembly, or not compiled in)"),
    ("stopped-callee", "calls a function that is itself stopped"),
]
OWN = [key for key, _ in CAUSES if key not in ("outside", "stopped-callee")]

# What the lifter could learn, as (key, what it is, the needs it covers). The last two are not
# in the track's list; shape 2 cannot be counted without them.
EXTENSIONS = [
    ("calls", "calls to functions already accepted", {"call"}),
    ("trap", "a BUG or WARN trap as a refusal branch", {"trap"}),
    ("table", "loads from a constant table (an index that is not constant)", {"const-table"}),
    ("fixed-loop", "one loop with a fixed bound", {"loop-fixed"}),
    ("stack", "memory on its own stack that does not escape", {"stack"}),
    ("deref2", "reads through a pointer loaded from an argument", {"deref2"}),
    ("constant", "reads of constant global data (at a constant offset)", {"const-data"}),
    ("static-key", "a static key taken as its default", {"jump-label"}),
    ("any-loop", "one loop of any bound (added here)", {"loop-fixed", "loop-one"}),
    ("walk", "an offset from an argument that is not constant (added here)", {"walk"}),
]
REFUSAL = re.compile(r"^(__warn_printk|panic|__stack_chk_fail|__fortify_panic|fortify_panic|__ubsan_handle_\w+|refcount_warn_saturate|__list_(add|del)_valid_or_report|__bad_\w+|__copy_overflow)$")
INTEGER = re.compile(r"^-?\d+$")

NAME = r'"[^"]+"|[-\w.$]+'
DEFINE = re.compile(r"^define (.*?)@(" + NAME + r")\(")
GLOBAL = re.compile(r"^@(" + NAME + r") = (.*)$")
LABEL = re.compile(r"^(" + NAME + r"):")
TARGET = re.compile(r"label %(" + NAME + r")")
ASSIGN = re.compile(r"^(%(?:" + NAME + r")) = (.*)$")
CALLEE = re.compile(r"(?:^|[ )])([@%](?:" + NAME + r"))\(")
ASM = re.compile(r'\basm (?:sideeffect |alignstack |inteldialect |unwind )*"((?:[^"\\]|\\.)*)"')
DBG = re.compile(r"!dbg !(\d+)")
GLOBAL_REF = re.compile(r"@(" + NAME + r")")
LOCAL_REF = re.compile(r"%(" + NAME + r")")
META = re.compile(r"^!(\d+) = (?:distinct )?!(\w+)\((.*)\)$")
LOCK = re.compile(
    r"^_?_?raw_(spin|read|write)_|^(bit_|queued_|__pv_queued_)?(spin|read|write)_(lock|unlock|trylock)"
    r"|^(__)?mutex_(lock|unlock|trylock)|^(down|up)(_read|_write)?(_trylock|_killable|_interruptible|_nested|_timeout)*$"
    r"|^__rcu_read_(un)?lock$|^__local_bh_(en|dis)able|^rt_mutex_|^(__)?(read|write)_seq|^lock_(acquire|release)$"
    r"|^percpu_(down|up)_|^__(down|up)_(read|write)|^rwsem_|^ww_mutex_"
)
MEMORY = re.compile(r"^(__)?(memcpy|memmove|memset|memcmp|bcmp|memchr|strlen|strnlen|strcmp|strncmp)$")


# The ten functions of the modelled trial (kernel-modelled-trial.md) and the one the eighth calls,
# by the first 32 digits of their keys. For these alone the census prints the numbers a model
# needs: which operations at which widths, the constants they take, what each store stores.
TRIAL = {
    "9f26f9b0efde66b375f3b94818c4a1b9", "3ba78fbb3ff6f3b35fb8b9b877e9b7a2", "5e2c56a01a57e7d4232d943bf7e0b61c",
    "b7f1d745bfc7e859cff27a3c32f05d8c", "cbd2017209d55874333cbc2e82ed336a", "178084648e9cca1ca2241de1134b5d62",
    "85b499a610e01e213e2cd1acdc441b1e", "27336ca128e1d55cb099e8dcd211bc1d", "2067788026d854b16d6a66cc018ab3b9",
    "c2d750285148eb9efdd2e17758619741", "9f4126d2a9a63ee7ebb66be583ee2325",
}
IMMEDIATE = re.compile(r"(?<![%@!.BSw])-?BSbBSd+BSb(?! x )".replace("BS", chr(92)))
WIDTH = re.compile(r"BSb(iBSd+|ptr|void)BSb".replace("BS", chr(92)))
FLAGS = {"nuw", "nsw", "exact", "disjoint", "tail", "musttail", "notail", "volatile", "inbounds", "nneg", "samesign", "noundef"}


def facts(body):
    """Numbers only, from a function's instructions: for each operation and width, how many and
    with which constants; in order, what each store stores, each comparison and each switch.
    No instruction is printed."""
    table = {}
    ordered = []
    for raw in body:
        line = raw.strip()
        if not line or line.startswith(";") or (LABEL.match(line) and not raw.startswith(" ")):
            continue
        line = line.split(", !")[0]
        line = re.sub(r",? align BSd+".replace("BS", chr(92)), "", line)
        assigned = ASSIGN.match(line)
        rest = assigned.group(2) if assigned else line
        words = [w for w in rest.split(" ") if w not in FLAGS]
        if not words:
            continue
        word = words[0]
        tail = " ".join(words[1:])
        if word == "]":
            continue
        if WIDTH.fullmatch(word) and "label" in tail:
            # one case of a switch, on its own line
            value = tail.split(",")[0].strip()
            entry = table.setdefault(("switch case", word), [0, []])
            entry[0] += 1
            entry[1].append(value)
            ordered.append(f"case {word} {value}")
            continue
        if word == "call":
            called = re.search(r"@(" + NAME + r")BS(".replace("BS", chr(92)), tail)
            if not called or not called.group(1).startswith("llvm.") or called.group(1).startswith("llvm.dbg"):
                continue
            word = "call " + called.group(1)
            tail = tail[called.end():]
            width = ""
        else:
            found = WIDTH.search(tail)
            width = found.group(1) if found else ""
        if word in ("br", "ret", "phi", "unreachable", "getelementptr"):
            numbers = IMMEDIATE.findall(tail) if word in ("ret", "getelementptr") else []
        else:
            numbers = IMMEDIATE.findall(tail)
        if word == "icmp":
            word = "icmp " + (tail.split(" ")[0] if tail else "")
            found = WIDTH.search(" ".join(tail.split(" ")[1:]))
            width = found.group(1) if found else ""
        entry = table.setdefault((word, width), [0, []])
        entry[0] += 1
        for value in numbers:
            if value not in entry[1]:
                entry[1].append(value)
        if word == "store":
            first = tail.split(",")[0].strip().split(" ")
            ordered.append(f"store {first[0]} " + (first[-1] if INTEGER.match(first[-1]) else "a value"))
        elif word.startswith("icmp") and numbers:
            ordered.append(f"{word} {width} against {', '.join(numbers)}")
        elif word == "switch":
            ordered.append(f"switch {width}")
    lines = [f"{word} {width}".strip() + f": {count}" + (f"; constants {', '.join(values)}" if values else "")
             for (word, width), (count, values) in sorted(table.items())]
    return lines, ordered


def split_top(text):
    """The comma-separated parts of an instruction, commas inside brackets left alone."""
    parts, depth, start, quoted = [], 0, 0, False
    for at, char in enumerate(text):
        if char == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif char in "([{<":
            depth += 1
        elif char in ")]}>":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:at])
            start = at + 1
    parts.append(text[start:])
    return parts


def field(body, name):
    found = re.search(r"\b" + name + r": ([^,)]+)", body)
    return found.group(1) if found else None


def normal(line):
    line = re.sub(r",? ![\w.]+ !\d+", "", line)
    line = re.sub(r"!\d+", "!", line)
    line = re.sub(r" #\d+", "", line)
    return re.sub(r"@\.str(\.\d+)*", "@.str", line)


HINTS = re.compile(
    r"\b(?:noundef|nonnull|signext|zeroext|nocapture|readonly|writeonly|readnone|noalias|returned|immarg|dso_local|"
    r"local_unnamed_addr|unnamed_addr|tail|musttail|notail|nneg|nuw|nsw|exact|disjoint|inbounds|samesign|fastcc|coldcc|"
    r"hidden|internal|private|noreturn|nounwind|cold|inreg|nofree|nocallback|volatile|"
    r"(?:dereferenceable|dereferenceable_or_null|align|range|captures|memory|initializes|sret|byval|elementtype|nofpclass)"
    r"\((?:[^()]|\([^()]*\))*\)|align \d+)(?=[\s,)]|$)")
PIECE = re.compile(r'"(?:[^"\\]|\\.)*"|%(?:struct|union|class)\.[\w.]+|@llvm\.[\w.]+|[%@](?:"[^"]*"|[\w.$-]+)|\b[A-Za-z_][\w.]*\b|-?\b\d+\b')


def form_of(head, body):
    """A function with what makes it this function taken out: values and blocks renamed in
    the order met, every whole number, named type, global and called function replaced by a
    numbered place (the same thing gets the same place), strings by one word, and the
    compiler's hints dropped. Widths and operations stay. Two functions with one form differ
    only in constants, offsets and the names they reach. Returns (text, operations, blocks)."""
    places = {"%": {}, "@": {}, "T": {}, "K": {}}

    def place(kind, word):
        table = places[kind]
        if word not in table:
            table[word] = f"{kind}{len(table)}"
        return table[word]

    def piece(found):
        word = found.group(0)
        if word[0] == '"':
            return '"S"'
        if word.startswith(("%struct.", "%union.", "%class.")):
            return place("T", word)
        if word.startswith("@llvm."):
            return re.sub(r"\.(?:p0|i\d+)\b", lambda part: part.group(0), word)
        if word[0] == "%":
            return place("%", word)
        if word[0] == "@":
            return place("@", word)
        if word.lstrip("-").isdigit():
            return place("K", word)
        return word

    def one(line):
        line = normal(line)
        line = re.sub(r";.*$", "", line) if '"' not in line else line
        line = HINTS.sub("", line)
        label = re.match(r"^(\S+):\s*$", line)
        if label:
            return place("%", "%" + label.group(1).strip('"')) + ":"
        line = PIECE.sub(piece, line)
        return re.sub(r"\s+", " ", line).strip()

    found = DEFINE.match(head)
    opened = head[found.end():]
    depth, close = 1, 0
    for close, char in enumerate(opened):
        depth += (char == "(") - (char == ")")
        if depth == 0:
            break
    given = []
    for part in split_top(opened[:close]):
        part = part.strip()
        if not part:
            continue
        name = re.search(r"(%(?:\"[^\"]*\"|[\w.$-]+))\s*$", part)
        if name:
            place("%", name.group(1))
        given.append(one(part.split(" ")[0]) if part != "..." else "...")
    gives = found.group(1).strip().split(" ")[-1] if found.group(1).strip() else "void"
    rows = [one(gives) + " (" + ", ".join(given) + ")"]
    operations = {}
    count = 0
    for raw in body:
        line = raw.strip()
        if not line or line.startswith(";") or line.startswith("#dbg_") or "@llvm.dbg." in line:
            continue
        row = one(raw)
        if not row:
            continue
        rows.append(row)
        if row.endswith(":") and " " not in row:
            continue
        words = line.split(" = ", 1)[-1].split()
        word = words[0] if words else "?"
        while word in ("tail", "musttail", "notail") and len(words) > 1:
            words = words[1:]
            word = words[0]
        if word == "call":
            named = re.search(r"@llvm\.([a-z_]+(?:\.[a-z_]+)*)", line)
            word = "call " + named.group(1) if named else ("call asm" if " asm " in line else "call")
        operations[word] = operations.get(word, 0) + 1
        count += 1
    return "\n".join(rows), operations, 1 + sum(1 for row in rows[1:] if row.endswith(":") and " " not in row)


def read_module(text, unit):
    """Every function defined in one source's intermediate code, as records."""
    lines = text.split("\n")
    constant = set()
    meta = {}
    functions = []
    at = 0
    while at < len(lines):
        line = lines[at]
        if line.startswith("define "):
            end = at + 1
            while lines[end] != "}":
                end += 1
            functions.append((line, lines[at + 1:end]))
            at = end
        elif line.startswith("@"):
            found = GLOBAL.match(line)
            if found:
                kind = re.search(r"\b(global|constant)\b", found.group(2))
                if kind and kind.group(1) == "constant":
                    constant.add(found.group(1))
        elif line.startswith("!"):
            found = META.match(line)
            if found:
                meta[found.group(1)] = (found.group(2), found.group(3))
        at += 1

    def subprogram_of(scope):
        for _ in range(64):
            if scope is None or scope not in meta:
                return None
            kind, body = meta[scope]
            if kind == "DISubprogram":
                return scope
            scope = (field(body, "scope") or "").lstrip("!") or None
        return None

    def file_of(node):
        ref = (field(meta[node][1], "file") or "").lstrip("!")
        if ref not in meta:
            return None
        body = meta[ref][1]
        name = re.search(r'filename: "([^"]*)"', body)
        folder = re.search(r'directory: "([^"]*)"', body)
        if not name:
            return None
        path = name.group(1)
        if not os.path.isabs(path) and folder:
            path = os.path.join(folder.group(1), path)
        return os.path.normpath(os.path.relpath(path, os.getcwd())) if os.path.isabs(path) else os.path.normpath(path)

    records = []
    for head, body in functions:
        found = DEFINE.match(head)
        assert found, head[:120]
        name = found.group(2).strip('"')
        internal = bool(re.search(r"\b(internal|private)\b", found.group(1)))
        causes = set()
        callees = set()
        reads_constant = False
        defined = {}
        touched = []  # (how, operand text, block, position)
        blocks = {"": set()}
        block = ""
        opened = head[found.end():]
        depth, close = 1, 0
        for close, char in enumerate(opened):
            depth += (char == "(") - (char == ")")
            if depth == 0:
                break
        pointers = set()
        order_of = {}
        widths = []
        for part in split_top(opened[:close]):
            if not part.strip():
                continue
            given = re.search(r"(%(?:" + NAME + r"))\s*$", part)
            widths.append(part.strip().split(" ")[0])
            if given:
                order_of[given.group(1)] = len(widths) - 1
            if given and part.strip().startswith("ptr"):
                pointers.add(given.group(1))
        gives = found.group(1).strip().split(" ")[-1] if found.group(1).strip() else "void"
        offsets = {}  # a pointer made by a constant offset: (from, how far, said how)
        seen_at = []  # (read or write, width, operand)
        other_memory = False
        position = 0
        needs = set()
        wants = set()
        plain = []  # (how, operand text): loads and stores written as such
        steps = []  # (word, rest, name given)
        compares, sums, counters, branch = {}, {}, {}, {}
        last = 0
        own = DBG.search(head)
        own = own.group(1) if own else None
        for raw in body:
            line = raw.strip()
            if not line or line.startswith(";"):
                continue
            label = LABEL.match(line)
            if label and not raw.startswith(" "):
                block = label.group(1)
                blocks.setdefault(block, set())
                continue
            for target in TARGET.findall(line):
                blocks[block].add(target)
            where = DBG.search(line)
            if where and own and where.group(1) in meta:
                kind, inside = meta[where.group(1)]
                if kind == "DILocation" and "inlinedAt:" not in inside:
                    scope = (field(inside, "scope") or "").lstrip("!")
                    if subprogram_of(scope) == own:
                        last = max(last, int(field(inside, "line") or 0))
            position += 1
            assigned = ASSIGN.match(line)
            rest = assigned.group(2) if assigned else line
            rest = re.sub(r"^(tail |musttail |notail )", "", rest)
            word = rest.split(" ", 1)[0]
            steps.append((word, rest, assigned.group(1) if assigned else None))
            if word == "icmp" and assigned:
                parts = split_top(rest)
                if len(parts) > 1:
                    compares[assigned.group(1)] = (parts[0].split(" ")[-1], parts[1].strip())
            elif word in ("add", "sub") and assigned:
                parts = split_top(rest)
                if len(parts) > 1:
                    sums[assigned.group(1)] = (parts[0].split(" ")[-1], parts[1].strip())
            elif word == "phi" and assigned and not rest.startswith("phi ptr"):
                counters[assigned.group(1)] = [item.strip() for item in re.findall(r"\[ ([^,\]]+),", rest)]
            elif word == "br":
                held = re.match(r"br i1 (%(?:" + NAME + r")),", rest)
                branch[block] = held.group(1) if held else None
            elif word in ("switch", "indirectbr", "callbr", "invoke"):
                branch[block] = None
            if word == "alloca":
                defined[assigned.group(1)] = ("alloca", None)
            elif word == "getelementptr":
                parts = split_top(rest)
                fixed = all(re.match(r"^\s*i\d+ -?\d+\s*$", index) for index in parts[2:] if not index.strip().startswith("!"))
                defined[assigned.group(1)] = ("via" if fixed else "walk", [parts[1] if len(parts) > 1 else ""])
                if fixed and len(parts) > 2:
                    kind = parts[0].split(" ")[-1]
                    steps_in = [index.strip().split(" ")[-1] for index in parts[2:] if not index.strip().startswith("!")]
                    offsets[assigned.group(1)] = (parts[1], ("+" + steps_in[0] + " bytes") if kind == "i8" and len(steps_in) == 1 else ("field " + ".".join(steps_in)))
            elif word == "phi" and assigned and rest.startswith("phi ptr"):
                defined[assigned.group(1)] = ("walk", re.findall(r"\[ ([^,\]]+),", rest))
            elif word == "select" and assigned and " ptr " in rest:
                parts = split_top(rest)
                defined[assigned.group(1)] = ("walk", parts[1:3])
            elif word in ("load", "store"):
                parts = split_top(rest)
                if " atomic " in parts[0] + " ":
                    causes.add("atomic")
                touched.append(("ptr-read" if word == "load" else "ptr-write", parts[1] if len(parts) > 1 else "", block, position))
                plain.append(("ptr-read" if word == "load" else "ptr-write", parts[1] if len(parts) > 1 else ""))
                size = [token for token in parts[0].split(" ") if token not in ("load", "store", "atomic", "volatile")]
                seen_at.append(("read" if word == "load" else "write", size[0] if size else "?", parts[1] if len(parts) > 1 else ""))
                if word == "load" and assigned and rest.startswith("load ptr"):
                    defined[assigned.group(1)] = ("loaded", [parts[1] if len(parts) > 1 else ""])
            elif word in ("atomicrmw", "cmpxchg"):
                causes.add("atomic")
            elif word in ("call", "invoke", "callbr"):
                assembly = ASM.search(rest)
                if assembly:
                    code = assembly.group(1)
                    if "%gs:" in code or "%%gs" in code or "gs:" in code:
                        causes.add("percpu")
                    elif re.search(r"(^|[^a-z_])lock([^a-z_]|$)", code) or "xchg" in code:
                        causes.add("atomic")
                    elif "ud2" in code or "__bug_table" in code:
                        causes.add("trap")
                    elif "__jump_table" in code:
                        causes.add("jump-label")
                    else:
                        causes.add("asm")
                    continue
                callee = CALLEE.search(rest)
                if not callee:
                    causes.add("indirect")
                    continue
                target = callee.group(1)
                if target.startswith("%"):
                    causes.add("indirect")
                    continue
                target = target[1:].strip('"')
                inside = rest[callee.end():]
                if target.startswith("llvm."):
                    moved = re.match(r"llvm\.(memcpy|memmove|memset)", target)
                    if moved:
                        wants.add(moved.group(1))
                    if re.match(r"llvm\.(memcpy|memmove)", target):
                        parts = split_top(inside)
                        touched.append(("ptr-write", parts[0], block, position))
                        touched.append(("ptr-read", parts[1] if len(parts) > 1 else "", block, position))
                        other_memory = True
                    elif target.startswith("llvm.memset"):
                        touched.append(("ptr-write", split_top(inside)[0], block, position))
                        other_memory = True
                    continue
                if REFUSAL.match(target):
                    needs.add("trap")
                else:
                    wants.add(target)
                if LOCK.search(target):
                    causes.add("lock")
                elif MEMORY.match(target):
                    other_memory = True
                    causes.add("ptr-read")
                    if re.search(r"memcpy|memmove|memset", target):
                        causes.add("ptr-write")
                else:
                    callees.add(target)

        def root(operand, seen=()):
            """Where a pointer comes from: `argument` (constant offsets only), `argument-walk`,
            `stack`, `global`, `percpu` or `pointer` (anything else)."""
            if "addrspace(256)" in operand or "addrspace(257)" in operand:
                return "percpu", None
            named = GLOBAL_REF.search(operand)
            if named:
                return "global", named.group(1).strip('"')
            local = LOCAL_REF.search(operand)
            if not local:
                return "pointer", None
            name = "%" + local.group(1)
            if name in pointers:
                return "argument", None
            how = defined.get(name)
            if name in seen:
                return "again", None  # a pointer stepped round a loop comes back to itself
            if how is None or len(seen) > 64:
                return "pointer", None
            if how[0] == "alloca":
                return "stack", None
            if how[0] == "loaded":
                return "pointer", None
            kinds = {root(part, seen + (name,))[0] for part in how[1]} - {"again"}
            if not kinds:
                return "again", None
            if len(kinds) == 1 and kinds <= {"stack", "percpu"}:
                return kinds.pop(), None
            if kinds <= {"argument", "argument-walk"} and kinds:
                return ("argument" if how[0] == "via" and kinds == {"argument"} else "argument-walk"), None
            if kinds == {"global"} and len(how[1]) == 1:
                return root(how[1][0], seen + (name,))
            return "pointer", None

        walked = False
        at_argument = []  # (how, block, position)
        for how, operand, where_block, where_at in touched:
            kind, which = root(operand)
            if kind == "again":
                kind = "pointer"
            if kind in ("argument", "argument-walk"):
                causes.add(how)
                walked = walked or kind == "argument-walk"
                at_argument.append((how, where_block, where_at))
            elif kind == "pointer":
                causes.add(how)
                other_memory = True
            elif kind == "global" and which in constant and how == "ptr-read":
                reads_constant = True
            else:
                causes.add(kind)
                other_memory = True

        # loops: the groups of blocks that reach one another
        order, visited = [], set()
        for start in blocks:
            if start in visited:
                continue
            visited.add(start)
            walk = [(start, iter(sorted(blocks.get(start, ()))))]
            while walk:
                node, following = walk[-1]
                for target in following:
                    if target not in visited:
                        visited.add(target)
                        walk.append((target, iter(sorted(blocks.get(target, ())))))
                        break
                else:
                    order.append(node)
                    walk.pop()
        before = {}
        for node, targets in blocks.items():
            for target in targets:
                before.setdefault(target, set()).add(node)
        group = {}
        for start in reversed(order):
            if start in group:
                continue
            group[start] = start
            walk = [start]
            while walk:
                node = walk.pop()
                for source in before.get(node, ()):
                    if source not in group:
                        group[source] = start
                        walk.append(source)
        members = {}
        for node, leader in group.items():
            members.setdefault(leader, set()).add(node)
        rings = [nodes for nodes in members.values() if len(nodes) > 1 or any(n in blocks.get(n, ()) for n in nodes)]
        loops = "none"
        if rings:
            causes.add("loop")
            loops = "many"
            if len(rings) == 1:
                ring = rings[0]
                heads = {n for n in ring if n == "" or any(source not in ring for source in before.get(n, ()))}
                if len(heads) == 1:
                    # with its one way in taken out, a loop that is not nested has no cycle left
                    inner = {n: {t for t in blocks.get(n, ()) if t in ring and t not in heads} for n in ring - heads}
                    left = dict(inner)
                    while True:
                        ends = [n for n, targets in left.items() if not (targets & left.keys())]
                        if not ends:
                            break
                        for n in ends:
                            del left[n]
                    if not left:
                        loops = "one"

        # can a load follow a store? (asked only where there is no loop)
        follows = False
        if loops == "none":
            stores = [(b, at) for how, b, at in at_argument if how == "ptr-write"]
            reads = [(b, at) for how, b, at in at_argument if how == "ptr-read"]
            for store_block, store_at in stores:
                reach, walk = set(), [store_block]
                while walk:
                    for target in blocks.get(walk.pop(), ()):
                        if target not in reach:
                            reach.add(target)
                            walk.append(target)
                if any((b == store_block and at > store_at) or b in reach for b, at in reads):
                    follows = True
                    break

        # what the function would need of the lifter, beyond shape 1 without calls
        def trace(operand, seen=()):
            """Where a pointer comes from, and whether an offset on the way was not constant."""
            if "addrspace(256)" in operand or "addrspace(257)" in operand:
                return "percpu", False
            named = GLOBAL_REF.search(operand)
            if named:
                return ("constant" if named.group(1).strip('"') in constant else "global"), False
            local = LOCAL_REF.search(operand)
            if not local:
                return "pointer", False
            name = "%" + local.group(1)
            if name in pointers:
                return "argument", False
            if name in seen:
                return "again", False
            how = defined.get(name)
            if how is None or len(seen) > 64:
                return "pointer", False
            if how[0] == "alloca":
                return "stack", False
            if how[0] == "loaded":
                return ("argument-2" if trace(how[1][0], seen + (name,))[0] == "argument" else "pointer"), False
            got = [item for item in (trace(part, seen + (name,)) for part in how[1]) if item[0] != "again"]
            if not got:
                return "again", False
            kinds = {kind for kind, _ in got}
            if len(kinds) != 1:
                return "pointer", False
            return kinds.pop(), how[0] == "walk" or any(walked_here for _, walked_here in got)

        for how, operand in plain:
            kind, offset = trace(operand)
            if kind == "argument":
                if offset:
                    needs.add("walk")
            elif kind == "argument-2" and how == "ptr-read":
                needs.add("deref2")
            elif kind == "constant" and how == "ptr-read":
                needs.add("const-table" if offset else "const-data")
            elif kind == "stack":
                pass  # judged below, by whether the memory escapes
            else:
                needs.add("!" + ("pointer" if kind in ("again", "argument-2", "constant") else kind))
        if any(how[0] == "alloca" for how in defined.values()):
            own_stack = {name for name in defined if trace("ptr " + name)[0] == "stack"}
            escapes = False
            for word, rest, given in steps:
                used = {"%" + name for name in LOCAL_REF.findall(rest)} & own_stack
                if not used or word in ("getelementptr", "phi", "select", "load", "icmp"):
                    continue
                if word == "store":
                    value = split_top(rest)[0]
                    if not ({"%" + name for name in LOCAL_REF.findall(value)} & own_stack):
                        continue
                elif word == "call" and re.search(r"@llvm\.(lifetime|memcpy|memmove|memset)", rest):
                    continue
                escapes = True
                break
            needs.add("!stack-escapes" if escapes else "stack")
        for cause in ("indirect", "atomic", "asm", "percpu"):
            if cause in causes:
                needs.add("!" + cause)
        for cause in ("trap", "jump-label"):
            if cause in causes:
                needs.add(cause)
        if follows:
            needs.add("!store-then-load")
        if loops == "many":
            needs.add("!loops")
        elif loops == "one":
            ring = rings[0]
            leaving = [n for n in ring if blocks.get(n, set()) - ring]
            bound = False
            if len(leaving) == 1 and branch.get(leaving[0]) in compares:
                left, right = compares[branch[leaving[0]]]
                count = left if INTEGER.match(right) else (right if INTEGER.match(left) else None)
                if count is not None and (INTEGER.match(left) or INTEGER.match(right)):
                    if count in sums:
                        count = next((item for item in sums[count] if item in counters), count)
                    arrive = counters.get(count, [])
                    if len(arrive) == 2:
                        fixed_start = [item for item in arrive if INTEGER.match(item)]
                        stepped = [item for item in arrive if item in sums]
                        if len(fixed_start) == 1 and len(stepped) == 1:
                            one, other = sums[stepped[0]]
                            bound = (one == count and bool(INTEGER.match(other))) or (other == count and bool(INTEGER.match(one)))
            needs.add("loop-fixed" if bound else "loop-one")
        if wants:
            needs.add("call")

        # where each load and store lands, said by widths and offsets only
        lands = []
        for way, size, operand in seen_at[:24]:
            local = LOCAL_REF.search(operand)
            spot = "%" + local.group(1) if local else None
            said = ""
            if spot in offsets:
                said = " " + offsets[spot][1]
                inner = LOCAL_REF.search(offsets[spot][0])
                spot = "%" + inner.group(1) if inner else None
            kind, moved = trace(operand)
            if kind == "argument" and spot in order_of:
                where_to = f"argument {order_of[spot]}" + (said or " +0 bytes")
            elif kind == "argument":
                where_to = "an argument, " + ("at an offset that is not constant" if moved else "by more than one step")
            elif kind == "constant":
                where_to = "a constant table" if moved else "constant data"
            else:
                where_to = kind
            lands.append(f"{way} {size} at {where_to}")
        if len(seen_at) > 24:
            lands.append(f"and {len(seen_at) - 24} more")

        first = None
        path = None
        if own and own in meta and meta[own][0] == "DISubprogram":
            first = int(field(meta[own][1], "line") or 0) or None
            path = file_of(own)
        text = "\n".join([normal(head)] + [normal(row) for row in body])
        numbers = facts(body) if digest(text.encode())[:32] in TRIAL else None
        formed, operations, pieces = form_of(head, body)
        records.append({
            "form": digest(formed.encode()),
            "operations": operations,
            "pieces": pieces,
            "numbers": numbers,
            "unit": unit,
            "name": name,
            "internal": internal,
            "file": path,
            "line": first,
            "lines": (max(last, first) - first + 1) if first else 0,
            "key": digest(text.encode()),
            # the body alone: the same text with the function's own name taken out of its head,
            # so one body compiled under two names has one body key (the key above keeps names)
            "body": digest(re.sub(r"@(?:\"[^\"]*\"|[\w.$-]+)\(", "@_(", normal(head), count=1).encode() + text[len(normal(head)):].encode()),
            "causes": sorted(causes),
            "callees": sorted(callees),
            "constant": reads_constant,
            "loops": loops,
            "memory": "other" if other_memory else ("walk" if walked else ("fixed" if at_argument else "none")),
            "follows": follows,
            "needs": sorted(needs),
            "takes": f"({', '.join(widths)}) gives {gives}",
            "lands": lands,
            "wants": sorted(wants),
        })
    return records


def judge(records):
    """Gives every record its class: `pure`, `closure` (pure once its callees are lifted) or `stopped`."""
    local = {}
    shared = {}
    for record in records:
        local[(record["unit"], record["name"])] = record
        if not record["internal"]:
            shared.setdefault(record["name"], record)
    for record in records:
        found = [local.get((record["unit"], name)) or shared.get(name) for name in record["callees"]]
        record["reached"] = [item for item in found if item is not None]
        record["outside"] = [name for name, item in zip(record["callees"], found) if item is None]
        record["class"] = "pure" if not record["causes"] and not record["callees"] else None
        record["wanted"] = [(name, local.get((record["unit"], name)) or shared.get(name)) for name in record["wants"]]
    changed = True
    while changed:
        changed = False
        for record in records:
            if record["class"] is None and not record["causes"] and not record["outside"]:
                if all(item["class"] in ("pure", "closure") for item in record["reached"]):
                    record["class"] = "closure"
                    changed = True
    # the two shapes of the mechanical lane, from a function's own causes
    memory_only = {"ptr-read", "ptr-write"}
    for record in records:
        own = set(record["causes"])
        record["shape"] = "-"
        record["fits"] = None
        if record["memory"] == "other" or record["outside"]:
            continue
        if record["loops"] == "none" and own <= memory_only and record["memory"] in ("none", "fixed") and not record["follows"]:
            record["fits"] = "1c" if record["constant"] else "1"
        elif record["loops"] != "none" and own <= memory_only | {"loop"} and record["memory"] in ("fixed", "walk"):
            record["fits"] = "2" if record["loops"] == "one" else "2+"
    changed = True
    while changed:
        changed = False
        for record in records:
            if record["fits"] and record["shape"] == "-":
                allowed = ("1",) if record["fits"] == "1" else ("1", "1c")
                if all(item["shape"] in allowed for item in record["reached"]):
                    record["shape"] = record["fits"]
                    changed = True
    for record in records:
        if record["class"] is None:
            record["class"] = "stopped"
            if record["outside"]:
                record["causes"] = sorted(set(record["causes"]) | {"outside"})
            if any(item["class"] is None or item["class"] == "stopped" for item in record["reached"]):
                record["causes"] = sorted(set(record["causes"]) | {"stopped-callee"})
    return records


def trial(kept, scope):
    """Prints, for each form the modelled trial asks for, the small functions that have exactly
    that form: key, symbol, place and lines, widths, where each load and store lands, callees."""
    def small(record):
        return 3 <= record["lines"] <= 40 and record["file"] and record["file"].endswith(".c")

    forms = [
        ("A reads through pointer arguments only", lambda r: r["causes"] == ["ptr-read"] and r["needs"] == [] and r["shape"] == "1"),
        ("B reads and writes through pointer arguments", lambda r: r["causes"] == ["ptr-read", "ptr-write"] and r["needs"] == [] and r["shape"] == "1"),
        ("C one loop over a buffer argument", lambda r: r["shape"] == "2" and not r["wants"] and not r["constant"] and set(r["needs"]) <= {"loop-one", "loop-fixed", "walk"}),
        ("D reads a constant table", lambda r: r["needs"] == ["const-table"] and not r["causes"]),
        ("E calls a function shape 1 accepts", lambda r: r["needs"] == ["call"] and r["shape"] == "1" and len(r["wants"]) == 1),
        ("F calls through a function pointer", lambda r: r["needs"] == ["!indirect"] and set(r["causes"]) <= {"indirect", "ptr-read"}),
        ("G has a BUG or WARN branch", lambda r: r["needs"] == ["trap"] and set(r["causes"]) <= {"trap", "ptr-read", "ptr-write"}),
    ]

    def rank(record):
        place = record["file"]
        return (0 if scope[id(record)] == "modules" else 1 if place.startswith("lib/") else 2, -record["lines"], place, record["name"])

    print("::group::Candidates for the modelled trial (form, key, symbol, place, lines, part, causes, takes, lands, calls)")
    for title, test in forms:
        fit = sorted((r for r in kept if small(r) and test(r)), key=rank)
        print(f"== {title}: {len(fit)} small functions")
        for record in fit[:25]:
            print("\t".join([title[0], record["key"][:32], record["name"], f"{record['file']}:{record['line']}", str(record["lines"]), scope[id(record)],
                             ",".join(record["causes"]), record["takes"], "; ".join(record["lands"]), ",".join(record["wants"])]))
    print("::endgroup::")
    print("::group::The trial's functions in numbers (operation and width: how many; constants; then stores, comparisons and switches in order)")
    met = set()
    for record in kept:
        if record.get("numbers") is None or record["key"][:32] in met:
            continue
        met.add(record["key"][:32])
        table, ordered = record["numbers"]
        print(f"== {record['key'][:32]} {record['name']} {record['takes']}")
        print("   lands: " + "; ".join(record["lands"]))
        for line in table:
            print("   " + line)
        for line in ordered:
            print("   in order: " + line)
    print(f"{len(met)} of {len(TRIAL)} trial keys met")
    print("::endgroup::")


def accepted(records, enabled):
    """The records the lifter would take with these needs covered: ids, calls closed to a fixed point."""
    able = [r for r in records if set(r["needs"]) <= enabled | {"call"}]
    taken = {id(r) for r in able if not r["wants"]}
    if "call" in enabled:
        waiting = [r for r in able if r["wants"] and all(item is not None for _, item in r["wanted"])]
        changed = True
        while changed:
            changed = False
            still = []
            for record in waiting:
                if all(id(item) in taken for _, item in record["wanted"]):
                    taken.add(id(record))
                    changed = True
                else:
                    still.append(record)
            waiting = still
    return taken


def gain(records, kept, scope, out):
    def measure(taken):
        got = [r for r in kept if id(r) in taken]
        inside = [r for r in got if scope[id(r)] == "modules"]
        return (len(got), sum(r["lines"] for r in got), len(inside), sum(r["lines"] for r in inside),
                len(got) - len(inside), sum(r["lines"] for r in got) - sum(r["lines"] for r in inside))

    def row(title, numbers, before=None):
        cells = [f"{value:,}" for value in numbers]
        more = f"+{numbers[0] - before[0]:,} | +{numbers[1] - before[1]:,}" if before else " | "
        out.write(f"| {title} | {more} | " + " | ".join(cells) + " |\n")

    start = measure(accepted(records, set()))
    out.write("\n| Each extension alone, from shape 1 without calls | Functions gained | Lines gained | Functions | Lines | In the 17 modules | Lines | Built in | Lines |\n|---|---|---|---|---|---|---|---|---|\n")
    row("(none: shape 1 without calls)", start)
    for key, title, tokens in EXTENSIONS:
        row(title, measure(accepted(records, set(tokens))), start)

    out.write("\n| Greedy: the best extension added at each step | Functions gained | Lines gained | Functions | Lines | In the 17 modules | Lines | Built in | Lines |\n|---|---|---|---|---|---|---|---|---|\n")
    row("0. shape 1 without calls", start)
    enabled, left, now = set(), list(EXTENSIONS), start
    step = 0
    while left:
        tried = [(measure(accepted(records, enabled | tokens)), key, title, tokens) for key, title, tokens in left]
        best = max(tried, key=lambda item: (item[0][0], item[0][1]))
        step += 1
        row(f"{step}. + {best[2]}", best[0], now)
        enabled |= best[3]
        now = best[0]
        left = [item for item in left if item[0] != best[1]]
    final = accepted(records, enabled)
    never = [r for r in kept if any(token.startswith("!") for token in r["needs"])]
    out.write(f"\nWith every extension on: {now[0]:,} functions, {now[1]:,} lines. {len(never):,} functions ({sum(r['lines'] for r in never):,} lines) have a need no extension here covers; the rest are held back only by a function they call.\n")
    counts = {}
    for record in never:
        for token in record["needs"]:
            if token.startswith("!"):
                counts[token] = counts.get(token, 0) + 1
    names = {"!pointer": "a pointer that is not an argument's (loaded twice, or written through once loaded)", "!global": "a global variable that is not constant", "!percpu": "per-CPU state", "!stack-escapes": "stack memory whose address leaves the function", "!indirect": "a call through a function pointer", "!atomic": "an atomic operation", "!asm": "other inline assembly", "!store-then-load": "a load after a store, with no loop", "!loops": "more than one loop, or a nested one"}
    out.write("\n| A need no extension here covers | Functions |\n|---|---|\n")
    for token, count in sorted(counts.items(), key=lambda item: -item[1]):
        out.write(f"| {names.get(token, token)} | {count:,} |\n")

    # the callees that hold the most callers back
    callers, alone = {}, {}

    def label(name, item):
        if item is None:
            return f"`{name}` (not in the census)"
        return f"`{name}` ({item['file'] or item['unit']})"

    for record in kept:
        for name, item in record["wanted"]:
            mark = label(name, item)
            entry = callers.setdefault(mark, [0, item])
            entry[0] += 1
        if id(record) in final or any(token.startswith("!") for token in record["needs"]):
            continue
        blocking = [(name, item) for name, item in record["wanted"] if item is None or id(item) not in final]
        if len(blocking) == 1:
            mark = label(*blocking[0])
            entry = alone.setdefault(mark, [0, 0])
            entry[0] += 1
            entry[1] += record["lines"]

    def state(item):
        if item is None:
            return "assembly, a compiler routine, or not compiled in"
        if id(item) in final:
            return "accepted"
        hard = [token for token in item["needs"] if token.startswith("!")]
        return ", ".join(token[1:] for token in hard) if hard else "held back by its own callees"

    out.write("\n| Callee (top 30 by callers it alone holds back, every extension on) | Callers freed | Their lines | Functions that call it | What stops the callee itself |\n|---|---|---|---|---|\n")
    for mark, entry in sorted(alone.items(), key=lambda item: (-item[1][0], item[0]))[:30]:
        out.write(f"| {mark} | {entry[0]:,} | {entry[1]:,} | {callers[mark][0]:,} | {state(callers[mark][1])} |\n")
    out.write("\n| Callee (top 30 by functions that call it) | Functions that call it | Callers it alone holds back | What stops the callee itself |\n|---|---|---|---|\n")
    for mark, entry in sorted(callers.items(), key=lambda item: (-item[1][0], item[0]))[:30]:
        if id(entry[1]) in final:
            continue
        out.write(f"| {mark} | {entry[0]:,} | {alone.get(mark, [0])[0]:,} | {state(entry[1])} |\n")
    out.write("\nA caller is freed when the named callee is the only thing between it and acceptance; callers freed in turn by those are not counted. `memcpy`, `memmove` and `memset` include the compiler's own forms of them.\n")


# ---- the kernel's sources and their saved commands -------------------------------------------

def norm(path):
    return os.path.normpath(path)


def sources(machine):
    command_of = {}
    source_of = {}
    for folder, names, files in os.walk("."):
        names[:] = [n for n in names if not (folder == "." and n in ("scripts", "tools", ".git"))]
        for name in files:
            if not (name.startswith(".") and name.endswith(".o.cmd")):
                continue
            text = open(os.path.join(folder, name), encoding="utf-8", errors="replace").read()
            found = re.search(r"^source_(\S+) := (\S+)$", text, re.M)
            if not found or "__KERNEL__" not in text:
                continue
            source = found.group(2)
            if os.path.isabs(source):
                source = os.path.relpath(source, os.getcwd())
            saved = re.search(r"^(?:saved)?cmd_\S+ := (.*)$", text, re.M)
            source_of[norm(found.group(1))] = norm(source)
            command_of[norm(found.group(1))] = saved.group(1) if saved else ""
    module_of = {}
    for folder, names, files in os.walk("."):
        names[:] = [n for n in names if not (folder == "." and n in ("scripts", "tools", ".git"))]
        for name in sorted(files):
            if name.endswith(".mod"):
                for part in open(os.path.join(folder, name)).read().split():
                    module_of[norm(part)] = name[:-4]
    listed = subprocess.run(["llvm-ar", "t", "vmlinux.a"], stdout=subprocess.PIPE, text=True, check=True).stdout.split()
    in_vmlinux = {norm(name) for name in listed}
    assert in_vmlinux, "vmlinux.a lists nothing"
    chosen = {}
    assembly = 0
    for obj, source in sorted(source_of.items()):
        if obj in module_of:
            if module_of[obj] not in machine:
                continue
            where = "modules"
        elif obj in in_vmlinux:
            where = "vmlinux"
        else:
            continue
        if not os.path.exists(source):
            assert source.endswith(".mod.c"), source
            continue
        if source.endswith(".S"):
            assembly += 1
            continue
        if not source.endswith(".c"):
            continue
        chosen[source] = (where, obj, command_of[obj])
    return chosen, assembly


def as_text_command(command):
    command = command.replace("$(pound)", "#").replace("$$", "$")
    command = re.split(r"\s;\s|\s&&\s", command, maxsplit=1)[0].strip()
    assert re.match(r"^\S*clang\b", command), command[:80]
    command, swapped = re.subn(r"\s-c -o \S+", " -S -emit-llvm -o -", command)
    assert swapped == 1, command[-200:]
    command = re.sub(r"\s-Wp,-MMD,\S+", "", command)
    return command + " -gline-tables-only -Xclang -discard-value-names -Wno-unused-command-line-argument -Wno-error=unused-command-line-argument"


def one(job):
    source, where, command = job
    try:
        done = subprocess.run(as_text_command(command), shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode != 0:
            return source, where, None, done.stderr.decode(errors="replace")[-600:]
        return source, where, read_module(done.stdout.decode(errors="replace"), source), None
    except Exception as problem:  # the count must name what it could not read, never drop it
        return source, where, None, repr(problem)


def compile_all(jobs):
    with multiprocessing.Pool(os.cpu_count() or 2) as pool:
        return pool.map(one, jobs, chunksize=4)


def number(value):
    return f"{value:,}"


def share(part, whole):
    return f"{100 * part / whole:.2f}%" if whole else "n/a"


def main():
    order_path, out_path, register_path = sys.argv[2:5]
    machine = [line.strip() for line in open(order_path) if line.strip()]
    assert len(machine) in (0, 17), machine  # none: a configuration without modules
    chosen, assembly = sources(machine)
    jobs = [(source, where, command) for source, (where, _, command) in sorted(chosen.items())]
    print(f"{len(jobs)} C sources to read, {assembly} assembly sources left out, hash {HASH}", flush=True)
    results = compile_all(jobs)
    failed = [(source, problem) for source, _, records, problem in results if records is None]
    for source, problem in failed[:10]:
        print(f"NOT READ: {source}\n{problem}\n")
    assert not failed, f"{len(failed)} sources could not be read"

    # the same register twice: the first sources again, and their keys compared
    again = compile_all(jobs[:40])
    for (source, _, first, _), (_, _, second, problem) in zip(results, again):
        assert second is not None, problem
        assert [r["key"] for r in first] == [r["key"] for r in second], f"{source}: the keys differ between two readings"

    everything = []
    scope = {}
    for source, where, records, _ in results:
        for record in records:
            scope[id(record)] = where
            everything.append(record)
    judge(everything)
    seen = {}
    kept = []
    for record in everything:
        mark = (record["file"], record["line"], record["name"]) if record["file"] else (record["unit"], record["name"])
        if mark in seen:
            continue
        seen[mark] = record
        kept.append(record)
    repeats = len(everything) - len(kept)
    unplaced = sum(1 for record in kept if not record["line"])

    def tally(records):
        return len(records), sum(record["lines"] for record in records)

    classes = {name: [r for r in kept if r["class"] == name] for name in ("pure", "closure", "stopped")}
    total_count, total_lines = tally(kept)
    with open(out_path, "w", encoding="utf-8") as out:
        out.write("| Functions compiled into vmlinux and the 17 modules | Functions | Share | Lines | Share |\n|---|---|---|---|---|\n")
        for title, name in (("Pure: no cause below, calls nothing", "pure"), ("Pure once their callees are lifted (closed over calls)", "closure"), ("Stopped", "stopped")):
            count, lines = tally(classes[name])
            out.write(f"| {title} | {number(count)} | {share(count, total_count)} | {number(lines)} | {share(lines, total_lines)} |\n")
        out.write(f"| **Total** | **{number(total_count)}** | | **{number(total_lines)}** | |\n\n")
        for where in ("vmlinux", "modules"):
            part = [r for r in kept if scope[id(r)] == where]
            row = [tally([r for r in part if r["class"] == name]) for name in ("pure", "closure", "stopped")]
            out.write(f"In {'vmlinux' if where == 'vmlinux' else 'the 17 modules'}: {number(len(part))} functions; pure {number(row[0][0])} ({number(row[0][1])} lines), pure by closure {number(row[1][0])} ({number(row[1][1])} lines), stopped {number(row[2][0])} ({number(row[2][1])} lines).\n")
        constant = sum(1 for r in classes["pure"] + classes["closure"] if r["constant"])
        out.write(f"\nOf the pure and pure-by-closure functions, {number(constant)} read a constant table; that is not counted as a cause.\n")
        out.write(f"\n{number(len(jobs))} C sources read; {number(assembly)} assembly sources have no record. {number(repeats)} repeats of a header's function in another source are one record. {number(unplaced)} functions carry no line and count 0 lines. Distinct keys: {number(len({r['key'] for r in kept}))} ({HASH}).\n")

        stopped = classes["stopped"]
        out.write("\n| What stops a function | Functions it stops | Lines | Functions it alone stops | Lines |\n|---|---|---|---|---|\n")
        rows = []
        for key, title in CAUSES:
            having = [r for r in stopped if key in r["causes"]]
            alone = [r for r in having if r["causes"] == [key]]
            rows.append((len(having), title, tally(having), tally(alone)))
        for _, title, having, alone in sorted(rows, key=lambda row: -row[0]):
            out.write(f"| {title} | {number(having[0])} | {number(having[1])} | {number(alone[0])} | {number(alone[1])} |\n")
        many = sum(1 for r in stopped if len(r["causes"]) > 1)
        out.write(f"\nA stopped function is counted under every cause it has; {number(many)} of the {number(len(stopped))} have more than one.\n")

        out.write("\n| Shape of the mechanical lane | Functions | Lines | In the 17 modules | Lines | Built in | Lines |\n|---|---|---|---|---|---|---|\n")
        titles = (
            ("1", "Shape 1: no loop, fixed reads and writes at its pointer arguments, reads before writes"),
            ("1c", "Shape 1 but for reading a constant table"),
            ("2", "Shape 2: one loop over its pointer arguments, constant tables allowed"),
            ("2+", "Shape 2 but for having more than one loop, or a nested one"),
        )
        for key, title in titles:
            fit = [r for r in kept if r["shape"] == key]
            inside = [r for r in fit if scope[id(r)] == "modules"]
            built = [r for r in fit if scope[id(r)] == "vmlinux"]
            cells = [number(v) for part in (fit, inside, built) for v in tally(part)]
            out.write(f"| {title} | " + " | ".join(cells) + " |\n")
        ones = [r for r in kept if r["shape"] in ("1", "1c")]
        bare = [r for r in ones if r["memory"] == "none"]
        out.write(f"\nOf the {number(len(ones))} functions of shape 1 (both rows), {number(len(bare))} touch no memory at all and {number(len(ones) - len(bare))} read or write through an argument. A shape counts the function's own lines; a function it calls is its own record.\n")

        by_file = {}
        for record in kept:
            if record["shape"] in ("1", "1c", "2"):
                entry = by_file.setdefault(record["file"] or record["unit"], [0, 0, 0, 0])
                entry[0 if record["shape"] != "2" else 2] += 1
                entry[1 if record["shape"] != "2" else 3] += record["lines"]
        out.write("\n| File (top 20 by lines that fit shape 1, with or without a table, or shape 2) | Lines | Shape 1 functions | Lines | Shape 2 functions | Lines |\n|---|---|---|---|---|---|\n")
        for path, entry in sorted(by_file.items(), key=lambda item: (-(item[1][1] + item[1][3]), item[0]))[:20]:
            out.write(f"| `{path}` | {entry[1] + entry[3]} | {entry[0]} | {entry[1]} | {entry[2]} | {entry[3]} |\n")

        gain(everything, kept, scope, out)
    trial(kept, scope)

    if len(sys.argv) > 5:
        by_file_table(kept, sys.argv[5], out_path)
    forms_table(kept, out_path)

    with open(register_path, "w", encoding="utf-8") as register:
        for record in sorted(kept, key=lambda r: (r["key"], r["name"])):
            place = f"{record['file'] or record['unit']}:{record['line'] or 0}"
            register.write(f"{record['key'][:32]}\t{record['class']}\t{record['shape']}\t{record['name']}\t{place}\t{record['lines']}\t{','.join(record['causes'])}\t\t\n")
    whole = digest(open(register_path, "rb").read())
    with open(out_path, "a", encoding="utf-8") as out:
        out.write(f"\nThe register (one line a function: key, class, shape, symbol, place, lines, causes, projected, modelled; the last two are empty until a unit's row fills them) has the {HASH} `{whole}`.\n")
    print(open(out_path, encoding="utf-8").read())


def forms_of(records):
    """Functions grouped by form, largest group first: [(form, records)]."""
    groups = {}
    for record in records:
        groups.setdefault(record["form"], []).append(record)
    return sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))


def forms_cover(groups, total, total_lines):
    """How much the largest groups hold: rows for a table."""
    rows = []
    for most in (1, 10, 100, 1000, 5000):
        part = [record for _, records in groups[:most] for record in records]
        rows.append(f"| The {number(min(most, len(groups)))} largest | {number(len(part))} | {share(len(part), total)} | "
                    f"{number(sum(r['lines'] for r in part))} | {share(sum(r['lines'] for r in part), total_lines)} |")
        if most >= len(groups):
            break
    return rows


def forms_table(kept, summary_path):
    """How many distinct forms the functions have once constants, offsets and names are taken
    out, and how much the largest hold. Counts and keys; a form is described by how many
    operations of each kind it has, never by its text."""
    groups = forms_of(kept)
    total, total_lines = len(kept), sum(r["lines"] for r in kept)
    alone = [records[0] for _, records in groups if len(records) == 1]
    shared = [record for _, records in groups if len(records) > 1 for record in records]
    with open(summary_path, "a", encoding="utf-8") as out:
        out.write("\n### Forms: functions that differ only in constants, offsets and names\n\n")
        out.write("A function's form is its intermediate code with values and blocks renamed in order, and every whole number, named type, global and called function replaced by a numbered place; widths and operations stay, the compiler's hints go. "
                  f"The {number(total)} functions have **{number(len(groups))} distinct forms**. {number(len(shared))} functions ({share(len(shared), total)}, {number(sum(r['lines'] for r in shared))} lines) share a form with another; "
                  f"{number(len(alone))} ({share(len(alone), total)}, {number(sum(r['lines'] for r in alone))} lines) have a form of their own.\n\n")
        out.write("| Forms, by how many functions have them | Functions | Share | Lines | Share |\n|---|---|---|---|---|\n")
        for row in forms_cover(groups, total, total_lines):
            out.write(row + "\n")
        sizes = [len(records) for _, records in groups]
        out.write("\n| A form shared by | Forms | Functions |\n|---|---|---|\n")
        for title, low, high in (("1,000 or more", 1000, 10 ** 9), ("100 to 999", 100, 999), ("10 to 99", 10, 99), ("2 to 9", 2, 9), ("one function", 1, 1)):
            part = [size for size in sizes if low <= size <= high]
            out.write(f"| {title} | {number(len(part))} | {number(sum(part))} |\n")
        out.write("\n| The 25 largest forms (key) | Functions | Lines | Blocks | Pure | Shape 1 | Operations in one of them | Three of them |\n|---|---|---|---|---|---|---|---|\n")
        for key, records in groups[:25]:
            first = records[0]
            operations = ", ".join(f"{word} {count}" for word, count in sorted(first["operations"].items(), key=lambda item: (-item[1], item[0])))
            names = ", ".join(f"`{r['name']}`" for r in sorted(records, key=lambda r: r["name"])[:3])
            out.write(f"| `{key[:16]}` | {number(len(records))} | {number(sum(r['lines'] for r in records))} | {first['pieces']} | "
                      f"{sum(1 for r in records if r['class'] != 'stopped')} | {sum(1 for r in records if r['shape'] in ('1', '1c'))} | {operations} | {names} |\n")


def by_file_table(kept, path, summary_path):
    """The work queue ranked by file: every file that defines a function of this kernel, with
    its functions, their body lines, how many are shape 1, and the cause that stops most of them.
    The whole table goes to `path`; its head and the files that are wholly shape 1 or wholly
    pure go to the census's own text."""
    titles = dict(CAUSES)
    files = {}
    for record in kept:
        files.setdefault(record["file"] or record["unit"], []).append(record)
    rows = []
    for name, records in files.items():
        causes = {}
        for record in records:
            if record["class"] == "stopped":
                for key in record["causes"]:
                    causes[key] = causes.get(key, 0) + 1
        top = min(causes.items(), key=lambda item: (-item[1], item[0])) if causes else None
        rows.append({
            "file": name, "functions": len(records), "lines": sum(r["lines"] for r in records),
            "pure": sum(1 for r in records if r["class"] == "pure"),
            "closure": sum(1 for r in records if r["class"] == "closure"),
            "stopped": sum(1 for r in records if r["class"] == "stopped"),
            "one": sum(1 for r in records if r["shape"] in ("1", "1c")),
            "one_lines": sum(r["lines"] for r in records if r["shape"] in ("1", "1c")),
            "two": sum(1 for r in records if r["shape"] == "2"),
            "top": f"{titles.get(top[0], top[0])} ({top[1]})" if top else "",
        })
    rows.sort(key=lambda row: (-row["lines"], row["file"]))
    head = ("| File | Functions | Body lines | Pure | Pure by closure | Stopped | Shape 1 | Shape 1 lines | Shape 2 | What stops most of its functions (how many) |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n")

    def line(row):
        return (f"| `{row['file']}` | {row['functions']} | {row['lines']} | {row['pure']} | {row['closure']} | {row['stopped']} | "
                f"{row['one']} | {row['one_lines']} | {row['two']} | {row['top']} |\n")

    with open(path, "w", encoding="utf-8") as out:
        out.write(f"Every file that defines a function compiled into this kernel, {number(len(rows))} of them, by body lines. A function a header defines is counted once, in the header. Shape 1 counts both of its rows (with and without a constant table).\n\n")
        out.write(head)
        for row in rows:
            out.write(line(row))
    whole_one = [row for row in rows if row["one"] == row["functions"]]
    whole_pure = [row for row in rows if row["stopped"] == 0]
    strict = [row for row in whole_pure if row["pure"] == row["functions"]]
    both = [row for row in whole_one if row["stopped"] == 0]

    def total(part):
        return f"{number(len(part))} files, {number(sum(r['functions'] for r in part))} functions, {number(sum(r['lines'] for r in part))} lines"

    def names(part):
        said = ", ".join(f"`{row['file']}` ({row['functions']}, {row['lines']})" for row in part[:60])
        return said + (f", and {len(part) - 60} more in the whole table" if len(part) > 60 else "")

    with open(summary_path, "a", encoding="utf-8") as out:
        out.write(f"\n### The work queue by file\n\n{number(len(rows))} files define a function of this kernel. The first 40 by body lines (the whole table is `files.md` beside this text):\n\n")
        out.write(head)
        for row in rows[:40]:
            out.write(line(row))
        out.write(f"\nWholly shape 1 (every function the file defines fits shape 1, with or without a constant table): {total(whole_one)}. By lines, each with its functions and lines: {names(whole_one)}.\n")
        out.write(f"\nWholly pure or pure by closure (no function stopped): {total(whole_pure)}; of those, every function pure with no call: {total(strict)}. By lines: {names(whole_pure)}.\n")
        out.write(f"\nBoth at once: {total(both)}.\n")


def selftest():
    """Reads the intermediate code of the small file beside this one and checks every class."""
    text = sys.stdin.read()
    expected = json.load(open(sys.argv[2], encoding="utf-8"))
    records = judge(read_module(text, "selftest.c"))
    got = {r["name"]: [r["class"]] + [c for c in r["causes"]] + ["shape " + r["shape"]] for r in records}
    wrong = {name: (want, got.get(name)) for name, want in expected.items() if got.get(name) != want}
    for name, (want, have) in sorted(wrong.items()):
        print(f"{name}: expected {want}, read {have}")
    for record in records:
        assert record["line"] and record["lines"] >= 1 and record["file"], record
    assert len({r["key"] for r in records}) == len(records)
    needs = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "selftest-needs.json"), encoding="utf-8"))
    have = {r["name"]: r["needs"] for r in records}
    for name, want in sorted(needs.items()):
        if have.get(name) != want:
            wrong[name] = (want, have.get(name))
            print(f"{name}: expected needs {want}, read {have.get(name)}")
    by_name = {r["name"]: r for r in records}
    everything_on = set().union(*(tokens for _, _, tokens in EXTENSIONS))
    for enabled, inside, outside in ((set(), "field_sum", "calls_pure"), ({"call"}, "calls_closure", "calls_outside"), (everything_on, "over_buffer", "global_read")):
        taken = accepted(records, enabled)
        assert id(by_name[inside]) in taken and id(by_name[outside]) not in taken, (sorted(enabled), inside, outside)
    assert not wrong, f"{len(wrong)} functions classed wrongly"
    print(f"{len(expected)} functions classed as expected")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        main()
