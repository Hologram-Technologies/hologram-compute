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
  7. A function defined in a header and emitted by many sources is one record: the same file,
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
        for part in split_top(opened[:close]):
            given = re.search(r"(%(?:" + NAME + r"))\s*$", part)
            if given and part.strip().startswith("ptr"):
                pointers.add(given.group(1))
        other_memory = False
        position = 0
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
            if word == "alloca":
                defined[assigned.group(1)] = ("alloca", None)
            elif word == "getelementptr":
                parts = split_top(rest)
                fixed = all(re.match(r"^\s*i\d+ -?\d+\s*$", index) for index in parts[2:] if not index.strip().startswith("!"))
                defined[assigned.group(1)] = ("via" if fixed else "walk", [parts[1] if len(parts) > 1 else ""])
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
                    if re.match(r"llvm\.(memcpy|memmove)", target):
                        parts = split_top(inside)
                        touched.append(("ptr-write", parts[0], block, position))
                        touched.append(("ptr-read", parts[1] if len(parts) > 1 else "", block, position))
                        other_memory = True
                    elif target.startswith("llvm.memset"):
                        touched.append(("ptr-write", split_top(inside)[0], block, position))
                        other_memory = True
                    continue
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

        first = None
        path = None
        if own and own in meta and meta[own][0] == "DISubprogram":
            first = int(field(meta[own][1], "line") or 0) or None
            path = file_of(own)
        text = "\n".join([normal(head)] + [normal(row) for row in body])
        records.append({
            "unit": unit,
            "name": name,
            "internal": internal,
            "file": path,
            "line": first,
            "lines": (max(last, first) - first + 1) if first else 0,
            "key": digest(text.encode()),
            "causes": sorted(causes),
            "callees": sorted(callees),
            "constant": reads_constant,
            "loops": loops,
            "memory": "other" if other_memory else ("walk" if walked else ("fixed" if at_argument else "none")),
            "follows": follows,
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
    assert len(machine) == 17, machine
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

    with open(register_path, "w", encoding="utf-8") as register:
        for record in sorted(kept, key=lambda r: (r["key"], r["name"])):
            place = f"{record['file'] or record['unit']}:{record['line'] or 0}"
            register.write(f"{record['key'][:32]}\t{record['class']}\t{record['shape']}\t{record['name']}\t{place}\t{record['lines']}\t{','.join(record['causes'])}\n")
    whole = digest(open(register_path, "rb").read())
    with open(out_path, "a", encoding="utf-8") as out:
        out.write(f"\nThe register (one line a function: key, class, shape, symbol, place, lines, causes) has the {HASH} `{whole}`.\n")
    print(open(out_path, encoding="utf-8").read())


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
    assert not wrong, f"{len(wrong)} functions classed wrongly"
    print(f"{len(expected)} functions classed as expected")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        main()
