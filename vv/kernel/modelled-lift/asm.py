#!/usr/bin/env python3
"""Inline assembly, read as a template: what it is, and whether it is plain steps on memory.

An inline-assembly call in the compiler's intermediate code is a template string and a string
of operand constraints. The same template stands in thousands of functions (a locked add, a
bit test and set, a compare that yields a mask). This reads one:

  * `read(template, constraints)` gives its statements with the bookkeeping sections taken
    out, whether a lock prefix stands in it, the sections it writes to, and its operands;
  * `describe(found)` says in plain words what kind of thing it is, from instruction names
    only, never its text;
  * `mark(template, constraints)` is the hash a table names it by.

The lifter (lift.py) lowers a template when every statement is one of PLAIN: arithmetic, moves,
exchanges and bit tests on registers and memory, which on one processor are a load, a step and
a store, lock prefix or not. Anything that touches state the model does not have (the
interrupt flag, control registers, the time counter, ports, a fault handler) is refused by
name and belongs on the hand-written list.
"""
import hashlib
import re

# Sections that only keep books about the instruction beside them: where lock prefixes are,
# and what a newer processor would run in its place (the first form is the one read).
BOOKS = {".smp_locks", ".altinstructions", ".altinstr_replacement", ".altinstr_aux"}
NOTHING = {"pause", "nop", "mfence", "lfence", "sfence", "prefetch", "prefetchw", "prefetcht0", "prefetchnta"}
PLAIN = {"bsf", "bsr", "tzcnt", "lzcnt", "popcnt", "mov", "add", "sub", "and", "or", "xor", "inc", "dec", "neg", "not", "xadd", "xchg", "cmpxchg", "bt", "bts", "btr", "btc", "cmp", "test", "sbb", "adc"}
CONDITIONS = {
    "c": "c", "b": "c", "nae": "c", "nc": "nc", "ae": "nc", "nb": "nc", "e": "z", "z": "z", "ne": "nz", "nz": "nz",
    "a": "a", "nbe": "a", "be": "be", "na": "be", "s": "s", "ns": "ns",
}
STATE = {
    "the interrupt flag": {"cli", "sti", "pushf", "popf", "hlt", "iret", "sysret", "swapgs", "int3", "int"},
    "a model-specific or control register": {"rdmsr", "wrmsr", "lgdt", "lidt", "sgdt", "sidt", "ltr", "str", "lldt", "clts", "xgetbv", "xsetbv", "wrpkru", "rdpkru", "rdpid", "invlpg", "invpcid", "wbinvd"},
    "the time counter": {"rdtsc", "rdtscp"},
    "the processor's own description": {"cpuid"},
    "a port": {"in", "out", "ins", "outs"},
    "floating-point or vector state": {"fxsave", "fxrstor", "xsave", "xsaveopt", "xsavec", "xsaves", "xrstor", "xrstors", "fninit", "fnsave", "frstor", "fwait", "fnclex", "fnstcw", "fnstsw", "ldmxcsr", "stmxcsr", "emms"},
    "user-access protection": {"stac", "clac"},
    "the hypervisor": {"vmcall", "vmmcall", "vmlaunch", "vmresume", "vmxon", "vmxoff", "vmread", "vmwrite", "vmptrld", "vmclear", "invept", "invvpid", "encls", "enclu"},
    "the cache": {"clflush", "clflushopt", "clwb", "movnti", "movdir64b"},
    "a hardware random source": {"rdrand", "rdseed"},
    "a wait for another processor": {"monitor", "mwait", "umwait", "tpause"},
    "a call or jump inside the assembly": {"call", "jmp", "ret", "lcall", "ljmp", "je", "jne", "jz", "jnz", "jc", "jnc", "ja", "jb", "jae", "jbe", "js", "jns", "loop"},
    "the stack pointer": {"push", "pop"},
    "a string instruction": {"rep", "repe", "repne", "movs", "stos", "cmps", "scas", "lods"},
}
OTHER_ARITHMETIC = {"bswap", "shl", "shr", "sar", "sal", "rol", "ror", "rcl", "rcr", "imul", "mul", "div", "idiv", "lea", "crc32", "movz", "movs", "cmov", "set",
                    "shld", "shrd", "andn", "cwtl", "cltq", "cqto", "cltd", "movzb", "movzw", "movsb", "movsw", "movsl"}
REGISTERS = {}
for base in ("a", "b", "c", "d"):
    REGISTERS.update({f"r{base}x": (base + "x", 64), f"e{base}x": (base + "x", 32), f"{base}x": (base + "x", 16), f"{base}l": (base + "x", 8)})
for base in ("si", "di", "bp", "sp"):
    REGISTERS.update({f"r{base}": (base, 64), f"e{base}": (base, 32), base: (base, 16), f"{base}l": (base, 8)})
for number in range(8, 16):
    REGISTERS.update({f"r{number}": (f"r{number}", 64), f"r{number}d": (f"r{number}", 32), f"r{number}w": (f"r{number}", 16), f"r{number}b": (f"r{number}", 8)})
LETTERS = {"a": "ax", "b": "bx", "c": "cx", "d": "dx", "S": "si", "D": "di"}
SUFFIX = {"b": 8, "w": 16, "l": 32, "q": 64}
MODIFIER = {"b": 8, "w": 16, "k": 32, "q": 64}


def plain_text(raw):
    """A string of the intermediate code without its quotes and escapes."""
    text = raw[1:-1] if raw.startswith('"') else raw
    return re.sub(r"\\([0-9A-Fa-f]{2})", lambda found: chr(int(found.group(1), 16)), text)


def mark(template, constraints):
    return hashlib.sha256((plain_text(template) + chr(0) + plain_text(constraints)).encode()).hexdigest()[:16]


def base_of(word):
    """(instruction without its size letter, the width that letter gives or None)."""
    word = word.lower()
    if word.startswith("set") and word[3:] in CONDITIONS:
        return "set" + CONDITIONS[word[3:]], 8
    if word in PLAIN or word in NOTHING:
        return word, None
    if word[:-1] in PLAIN and word[-1] in SUFFIX:
        return word[:-1], SUFFIX[word[-1]]
    for names in STATE.values():
        if word in names or (word[:-1] in names and word[-1] in SUFFIX):
            return word if word in names else word[:-1], None
    if word in OTHER_ARITHMETIC:
        return word, None
    if word[:-1] in OTHER_ARITHMETIC and word[-1] in SUFFIX:
        return word[:-1], SUFFIX[word[-1]]
    return word, None


def operands_of(text):
    out, depth, piece = [], 0, ""
    for char in text:
        depth += (char in "({") - (char in ")}")
        if char == "," and depth == 0:
            out.append(piece.strip())
            piece = ""
        else:
            piece += char
    if piece.strip():
        out.append(piece.strip())
    return out


def read(template, constraints):
    """The template as statements and operands. Never raises: what is not understood is kept
    as it stands and the lifter refuses it."""
    text = plain_text(template)
    statements, sections, lock, depth = [], [], False, 0
    for raw in re.split(r"[;\n]", text):
        line = raw.split("#")[0].strip()
        while re.match(r"^[\w.$]+:", line) and not line.startswith("%"):
            line = line.split(":", 1)[1].strip()  # a label
        if not line:
            continue
        pieces = line.split(None, 1)
        word, rest = pieces[0], (pieces[1].strip() if len(pieces) > 1 else "")
        if word in (".pushsection", ".section"):
            name = rest.split(",")[0].strip().strip('"')
            sections.append(name)
            depth += 1
            continue
        if word in (".popsection", ".previous"):
            depth = max(0, depth - 1)
            continue
        if depth:
            continue
        if word.lower() == "lock":
            lock = True
            if not rest:
                continue
            pieces = rest.split(None, 1)
            word, rest = pieces[0], (pieces[1].strip() if len(pieces) > 1 else "")
        if word.lower() in ("rep", "repz") and rest.lower() == "nop":
            word, rest = "pause", ""
        if word.lower() == "nop" and statements and statements[-1][0].lower() in ("rep", "repz") and not statements[-1][1]:
            statements[-1] = ("pause", [])
            continue
        statements.append((word, operands_of(rest)))
    outputs, inputs = [], []
    for item in plain_text(constraints).split(","):
        item = item.strip()
        if not item or item.startswith("~"):
            continue
        if item.startswith("="):
            outputs.append(item[1:].lstrip("&+%"))
        else:
            inputs.append(item.lstrip("%"))
    return {"statements": statements, "sections": sections, "lock": lock, "outputs": outputs, "inputs": inputs, "mark": mark(template, constraints)}


def touches(found):
    """The kinds of state outside the model that the statements name, in order met."""
    out = []
    for word, operands in found["statements"]:
        base, _ = base_of(word)
        for label, names in STATE.items():
            if base in names and label not in out:
                out.append(label)
        joined = " ".join(operands).lower()
        if re.search(r"%(cr|dr)\d", joined) and "a model-specific or control register" not in out:
            out.append("a model-specific or control register")
        if re.search(r"%[gf]s:", joined) and "per-CPU state" not in out:
            out.append("per-CPU state")
        if re.search(r"%[re]?sp\b", joined) and "the stack pointer" not in out:
            out.append("the stack pointer")
    for name in found["sections"]:
        if name == "__ex_table" and "a fault handler" not in out:
            out.append("a fault handler")
        if name == "__bug_table" and "a BUG or WARN trap" not in out:
            out.append("a BUG or WARN trap")
        if name == "__jump_table" and "a static key" not in out:
            out.append("a static key")
    return out


def is_trap(found):
    """The BUG and WARN instruction: the lifter takes it as the function stopping there."""
    return "__bug_table" in found["sections"] or any(base_of(word)[0] == "ud2" for word, _ in found["statements"])


def lowers(found):
    """None if every statement is one the lifter lowers; else why not, in plain words."""
    if is_trap(found):
        return None
    state = touches(found)
    if state:
        return "touches " + ", ".join(state)
    odd = [name for name in found["sections"] if name not in BOOKS]
    if odd:
        return "writes to a section the reader does not know"
    for word, _ in found["statements"]:
        base, _ = base_of(word)
        if word.startswith("."):
            return "raw bytes or an assembler directive"
        if base not in PLAIN and base not in NOTHING and not base.startswith("set"):
            return f"the instruction {base}"
    return None


def describe(found):
    """Plain words for a table: instruction names and counts, never the template's text."""
    if is_trap(found):
        return "a BUG or WARN trap, taken as the function stopping there"
    names = []
    for word, _ in found["statements"]:
        base, _ = base_of(word)
        base = "directive" if word.startswith(".") else base
        if base not in names:
            names.append(base)
    parts = []
    if not found["statements"]:
        parts.append("no instruction (a barrier for the compiler)")
    else:
        parts.append(("locked " if found["lock"] else "") + " then ".join(names[:6]) + (" ..." if len(names) > 6 else ""))
    memory = sum(1 for item in found["outputs"] + found["inputs"] if "*" in item)
    parts.append(f"{len(found['outputs'])} out, {len(found['inputs'])} in, {memory} in memory")
    books = sorted({name for name in found["sections"] if name in BOOKS and name != ".smp_locks"})
    if books:
        parts.append("with another form for newer processors")
    return "; ".join(parts)
