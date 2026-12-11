#!/usr/bin/env python3
"""A lifter from the compiler's intermediate code to formal LexLean definitions.

Input: one module of LLVM intermediate code as text (what `clang -S -emit-llvm` prints).
Output, for each function it is asked for: definitions in the form the modelled trial fixed
(memory is one map from address to byte, threaded through; a pointer is a number), or a refusal
with a named cause. Nothing here is proved: a lifted definition is a model to be tested against
the compiled function, and the words for a row that passes are "modelled, agrees with the
kernel's compiled function on generated inputs".

The form, one sentence each:
  * Every value is a `UInt64` holding its bits, zero above its width; an operation at width w is
    the 64-bit operation cut to w bits. Pointers are 64-bit numbers.
  * A load of n bytes is n map lookups, least significant first; a byte the memory does not hold
    makes the whole function answer `none` (no claim). A store is n insertions.
  * Each basic block is one definition taking the memory, the stand-ins for calls through a
    pointer, the fuel, the values a phi chooses and the values it reads from earlier blocks. A
    jump is a call of the next block's definition.
  * Blocks on a cycle form one recursive group (a `mutual` group, or one self-recursive
    definition) that matches on the fuel first: every step round a loop costs one. Out of fuel is
    `none`. The fuel is the caller's; no bound is claimed for the loop.
  * A call of a function lifted earlier is a call of its definition. A call through a pointer
    looks the target up in a map from address to function value; the stand-in is taken to write
    nothing.
  * A BUG trap is the outcome `trapped`. A WARN trap is passed over (the kernel goes on).
  * Constant data the function reads is written into the memory at an address the lifter makes
    up, before the first block runs. Memory on the function's own stack is likewise an address
    the lifter makes up; reading it before writing it is `none`.

Anything else is refused, with its cause: see `Refuse` and the `raise` sites.

The lifter's text holds no kernel text. What it writes for a kernel function is derived from the
kernel and must stay in the job that made it.
"""
import hashlib
import json
import os
import re
import sys

NL = chr(10)
TOKEN = re.compile(
    r'c"(?:[^"\\]|\\.)*"'
    r'|"(?:[^"\\]|\\.)*"'
    r'|[%@](?:"[^"]+"|[-\w.$]+)'
    r"|![\w.]*"
    r"|#\d+"
    r"|-?\d+"
    r"|[A-Za-z_][\w.]*"
    r"|\.\.\."
    r"|[(){}\[\]<>,=*:]"
)
ALL = (1 << 64) - 1
MEMORY = "(Map UInt64 UInt8)"
CALLBACKS = "(Map UInt64 (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) UInt64)))))))"
NONE = "(ctor Option.none [Ran])"
# Call boundaries (BOUNDARY on): a body is lifted on its own instructions only. Every call to
# another kernel function by name, a variadic one too, goes through `imports`, a map from the
# callee's import id to a function of the memory and six registers that the harness supplies
# (the original's code, or a recorded answer). A missing import is none: no claim, never a guess.
BOUNDARY = os.environ.get("MODELLED_BOUNDARY") == "1"
IMPORTS = "(Map UInt64 (Fn ((Map UInt64 UInt8)) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Option Ran)))))))))"


def import_id(symbol):
    """The first 8 bytes of sha256(symbol), little-endian (agreed with Kernel units)."""
    import hashlib
    return int.from_bytes(hashlib.sha256(symbol.encode()).digest()[:8], "little")


def handed():
    return "callbacks imports" if BOUNDARY else "callbacks"


def handed_parameters():
    return [f"callbacks : {CALLBACKS}"] + ([f"imports : {IMPORTS}"] if BOUNDARY else [])
NOT_CONSTANT = "a global variable that is not constant"
ELSEWHERE = "constant data defined in another file"
# Where the addresses of the globals a function and its callees use are passed: `assemble`
# writes them in, once it knows what every callee needs.
TAKES, GIVES = "@@:takes@@", "@@:gives@@"
# Byte counts that go straight to the eight load and store definitions carried in the prelude.
SIZES = (1, 2, 4, 8)
TRAPPED = "(ctor Option.some [Ran] (ctor Ran.trapped))"
DATA_BASE = 0x100000000000
STACK_BASE = 0x200000000000
DATA_LIMIT = 4096
STACK_LIMIT = 4096
# Words that may stand between a type and its value, or after a call's opening word.
ATTRIBUTES = {
    "noundef", "nonnull", "signext", "zeroext", "readonly", "writeonly", "readnone", "nocapture", "noalias",
    "returned", "immarg", "nofree", "inreg", "nest", "swiftself", "inbounds", "nuw", "nusw", "nsw", "exact", "disjoint", "nneg",
    "samesign", "volatile", "tail", "musttail", "notail", "fastcc", "ccc", "coldcc", "dso_local", "local_unnamed_addr",
    "unnamed_addr", "internal", "private", "hidden", "weak", "linkonce_odr", "weak_odr", "external", "common",
    "available_externally", "noinline", "nounwind", "cold", "hot", "inrange", "nocf_check", "preserve_mostcc", "preserve_allcc",
    "preserve_nonecc", "default", "protected", "writable", "dead_on_unwind", "dead_on_return", "allocptr", "allocalign",
    "noext", "nomerge", "noreturn", "willreturn", "nosync", "mustprogress", "nobuiltin", "builtin", "convergent",
}
WITH_ARGUMENT = {
    "dereferenceable", "dereferenceable_or_null", "range", "captures", "initializes", "nofpclass", "memory", "addrspace",
    "elementtype", "inrange", "preallocated", "allockind", "allocsize", "vscale_range", "x86_regcallcc",
}
REFUSED_ATTRIBUTES = {"byval", "sret", "inalloca", "byref", "swifterror"}
# Functions that do not return: a call of one, followed by `unreachable`, is the outcome `trapped`.
NO_RETURN = re.compile(r"^(panic|__stack_chk_fail|__fortify_panic|fortify_panic|__ubsan_handle_\w+|do_exit|__module_put_and_kthread_exit|kthread_exit|make_task_dead|nmi_panic|__noreturn_\w+)$")
SKIPPED_INTRINSICS = re.compile(r"^llvm\.(dbg\.|lifetime\.|assume$|experimental\.noalias\.scope\.decl|prefetch|donothing|invariant\.|sideeffect|var\.annotation|codeview\.annotation|pseudoprobe)")


NEVER = "never returns"


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asm  # noqa: E402

# (unit, symbol) -> the mark of the inline-assembly template that stopped that function
ASM_STOPPED = {}
ONE_PROCESSOR = "a locked or atomic step taken as its plain load, step and store on one processor"


class Refuse(Exception):
    """The lifter does not say this; the text is the cause counted in the table."""


def mask(width):
    return (1 << width) - 1


def lit(value):
    return f"({value & ALL} : UInt64)"


# ---- reading the text -----------------------------------------------------------------------

class Cursor:
    def __init__(self, tokens, at=0):
        self.tokens = tokens
        self.at = at

    def peek(self, ahead=0):
        spot = self.at + ahead
        return self.tokens[spot] if spot < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise Refuse("a line the reader does not understand")
        self.at += 1
        return token

    def expect(self, token):
        if self.take() != token:
            raise Refuse("a line the reader does not understand")

    def accept(self, token):
        if self.peek() == token:
            self.at += 1
            return True
        return False

    def done(self):
        return self.at >= len(self.tokens)

    def skip_group(self):
        """A parenthesised group, whole."""
        self.expect("(")
        depth = 1
        while depth:
            token = self.take()
            depth += (token == "(") - (token == ")")

    def skip_attributes(self):
        while True:
            token = self.peek()
            if token in REFUSED_ATTRIBUTES:
                raise Refuse("an argument passed as a structure (byval, sret)")
            if token == "align":
                self.at += 1
                if self.peek() == "(":
                    self.skip_group()
                else:
                    self.take()
            elif token in WITH_ARGUMENT and self.peek(1) == "(":
                self.at += 1
                self.skip_group()
            elif token in ATTRIBUTES:
                self.at += 1
            else:
                return


def tokens_of(line):
    found = TOKEN.findall(line)
    # trailing metadata and attribute groups say nothing about what is computed
    for at, token in enumerate(found):
        if token == "," and at + 1 < len(found) and found[at + 1].startswith("!"):
            return found[:at]
    return found


def read_type(cur):
    token = cur.take()
    if re.fullmatch(r"i\d+", token):
        kind = ("int", int(token[1:]))
    elif token == "ptr":
        kind = ("ptr",)
        if cur.peek() == "addrspace":
            cur.take()
            cur.skip_group()
    elif token == "void":
        kind = ("void",)
    elif token in ("float", "double", "half", "bfloat", "fp128", "x86_fp80", "ppc_fp128"):
        kind = ("float", token)
    elif token in ("metadata", "label", "token", "x86_amx"):
        kind = ("other", token)
    elif token == "[":
        count = int(cur.take())
        cur.expect("x")
        inner = read_type(cur)
        cur.expect("]")
        kind = ("array", count, inner)
    elif token == "{":
        kind = ("struct", read_fields(cur, "}"), False)
    elif token == "<":
        if cur.accept("{"):
            fields = read_fields(cur, "}")
            cur.expect(">")
            kind = ("struct", fields, True)
        else:
            if cur.peek() == "vscale":
                raise Refuse("a vector")
            count = int(cur.take())
            cur.expect("x")
            inner = read_type(cur)
            cur.expect(">")
            kind = ("vector", count, inner)
    elif token.startswith("%"):
        kind = ("named", token[1:].strip('"'))
    else:
        raise Refuse("a type the reader does not understand")
    while cur.peek() == "(":  # a function type, as a call writes it
        cur.skip_group()
        kind = ("function", kind)  # the result type kept: a variadic call's value
    return kind


def read_fields(cur, close):
    fields = []
    if cur.accept(close):
        return fields
    while True:
        fields.append(read_type(cur))
        if cur.accept(close):
            return fields
        cur.expect(",")


class Layout:
    """Sizes and offsets as the x86-64 data layout gives them."""

    def __init__(self, named):
        self.named = named

    def resolve(self, kind):
        seen = 0
        while kind[0] == "named":
            if kind[1] not in self.named or seen > 32:
                raise Refuse("a type whose layout is not in the text")
            kind = self.named[kind[1]]
            seen += 1
        return kind

    def align(self, kind):
        kind = self.resolve(kind)
        if kind[0] == "int":
            width = kind[1]
            return 1 if width <= 8 else 2 if width <= 16 else 4 if width <= 32 else 8 if width <= 64 else 16
        if kind[0] == "ptr":
            return 8
        if kind[0] == "float":
            return {"float": 4, "double": 8, "half": 2}.get(kind[1], 16)
        if kind[0] == "array":
            return self.align(kind[2])
        if kind[0] == "struct":
            return 1 if kind[2] else max([self.align(field) for field in kind[1]] or [1])
        raise Refuse("a type whose layout the reader does not know")

    def store(self, kind):
        kind = self.resolve(kind)
        if kind[0] == "int":
            return (kind[1] + 7) // 8
        return self.size(kind)

    def size(self, kind):
        kind = self.resolve(kind)
        if kind[0] == "int":
            unit = self.align(kind)
            return -(-((kind[1] + 7) // 8) // unit) * unit
        if kind[0] == "ptr":
            return 8
        if kind[0] == "float":
            return {"float": 4, "double": 8, "half": 2}.get(kind[1], 16)
        if kind[0] == "array":
            return kind[1] * self.size(kind[2])
        if kind[0] == "struct":
            end = 0
            for field in kind[1]:
                if not kind[2]:
                    unit = self.align(field)
                    end = -(-end // unit) * unit
                end += self.size(field)
            unit = self.align(kind)
            return -(-end // unit) * unit
        raise Refuse("a type whose layout the reader does not know")

    def field_offset(self, kind, index):
        kind = self.resolve(kind)
        end = 0
        for at, field in enumerate(kind[1]):
            if not kind[2]:
                unit = self.align(field)
                end = -(-end // unit) * unit
            if at == index:
                return end
            end += self.size(field)
        raise Refuse("a field index past the structure")


def read_value(cur, kind):
    """A constant or a name. Constants come back as trees the caller turns to bytes or a number."""
    token = cur.take()
    if token.startswith("%"):
        return ("local", token[1:].strip('"'))
    if token.startswith("@"):
        return ("global", token[1:].strip('"'))
    if re.fullmatch(r"-?\d+", token):
        return ("number", int(token))
    if token in ("true", "false"):
        return ("number", 1 if token == "true" else 0)
    if token in ("null", "zeroinitializer", "none"):
        return ("zero",)
    if token in ("undef", "poison"):
        return ("zero",)
    if token.startswith('c"'):
        return ("bytes", decode(token[2:-1]))
    if token in ("[", "{", "<"):
        packed = token == "<" and cur.accept("{")
        close = {"[": "]", "{": "}", "<": ">"}[token] if not packed else "}"
        items = []
        if not cur.accept(close):
            while True:
                inner = read_type(cur)
                cur.skip_attributes()
                items.append((inner, read_value(cur, inner)))
                if cur.accept(close):
                    break
                cur.expect(",")
        if packed:
            cur.expect(">")
        return ("items", items)
    if token == "getelementptr":
        cur.skip_attributes()
        cur.expect("(")
        source = read_type(cur)
        cur.expect(",")
        steps = []
        while True:
            inner = read_type(cur)
            cur.skip_attributes()
            steps.append((inner, read_value(cur, inner)))
            if cur.accept(")"):
                break
            cur.expect(",")
        return ("element", source, steps)
    if token in ("inttoptr", "ptrtoint", "bitcast", "addrspacecast"):
        cur.expect("(")
        inner = read_type(cur)
        value = read_value(cur, inner)
        cur.expect("to")
        read_type(cur)
        cur.expect(")")
        return value
    raise Refuse("a constant expression the reader does not understand")


def decode(text):
    out = bytearray()
    at = 0
    while at < len(text):
        if text[at] == chr(92):
            if text[at + 1] == chr(92):
                out.append(92)
                at += 2
            else:
                out.append(int(text[at + 1:at + 3], 16))
                at += 3
        else:
            out.append(ord(text[at]))
            at += 1
    return bytes(out)


class Module:
    def __init__(self, text):
        self.named = {}
        self.globals = {}  # name -> (is constant, type, initialiser tree or None, line)
        self.functions = {}  # name -> (head line, body lines)
        self.declared = set()
        self.order = []
        lines = text.split(NL)
        at = 0
        while at < len(lines):
            line = lines[at]
            if line.startswith("define "):
                end = at + 1
                while lines[end] != "}":
                    end += 1
                name = re.search(r'@("[^"]+"|[-\w.$]+)\(', line).group(1).strip('"')
                self.functions[name] = (line, lines[at + 1:end])
                self.order.append(name)
                at = end
            elif line.startswith("declare "):
                found = re.search(r'@("[^"]+"|[-\w.$]+)\(', line)
                if found:
                    self.declared.add(found.group(1).strip('"'))
            elif line.startswith("%") and " = type " in line:
                name, _, rest = line.partition(" = type ")
                if rest.strip() != "opaque":
                    try:
                        self.named[name[1:].strip('"')] = read_type(Cursor(tokens_of(rest)))
                    except (Refuse, ValueError):
                        pass
            elif line.startswith("@"):
                name = re.match(r'@("[^"]+"|[-\w.$]+)', line).group(1).strip('"')
                self.globals[name] = line
            at += 1
        self.layout = Layout(self.named)

    def constant_bytes(self, name):
        """The bytes of a constant global, or a refusal saying why it is not constant data."""
        if name in self.functions or name in self.declared:
            raise Refuse("a function's address used as a value")
        if name not in self.globals:
            raise Refuse("a global the text does not define")
        line = self.globals[name]
        if "percpu" in line:
            raise Refuse("per-CPU state")
        cur = Cursor(tokens_of(line.partition(" = ")[2]))
        kind = None
        while not cur.done():
            token = cur.take()
            if token in ("constant", "global"):
                kind = token
                break
            if token in ("alias", "ifunc"):
                raise Refuse("a global that is another's name")
            if token in WITH_ARGUMENT and cur.peek() == "(":
                cur.skip_group()
        if kind != "constant":
            raise Refuse(NOT_CONSTANT)
        shape = read_type(cur)
        if cur.done() or cur.peek() == ",":
            raise Refuse(ELSEWHERE)
        tree = read_value(cur, shape)
        return self.bytes_of(shape, tree)

    def bytes_of(self, shape, tree):
        layout = self.layout
        shape = layout.resolve(shape)
        size = layout.size(shape)
        if tree[0] == "zero":
            return bytes(size)
        if tree[0] == "bytes":
            return tree[1].ljust(size, bytes(1))
        if shape[0] == "int":
            if tree[0] != "number":
                raise Refuse("constant data that holds an address")
            return (tree[1] & mask(8 * size)).to_bytes(size, "little")
        if shape[0] == "ptr":
            raise Refuse("constant data that holds an address")
        if shape[0] == "array" and tree[0] == "items":
            return b"".join(self.bytes_of(inner, value) for inner, value in tree[1]).ljust(size, bytes(1))
        if shape[0] == "struct" and tree[0] == "items":
            out = bytearray(size)
            for at, (inner, value) in enumerate(tree[1]):
                piece = self.bytes_of(inner, value)
                start = layout.field_offset(shape, at)
                out[start:start + len(piece)] = piece
            return bytes(out)
        raise Refuse("constant data of a kind the reader does not understand")


# ---- one function ---------------------------------------------------------------------------

def clean(name):
    return re.sub(r"\W", "_", name)


class Space:
    """Addresses the lifter makes up: constant data and stack memory, never the same twice.
    Each unit (one source's text) has its own stretch, so units can be lifted apart."""

    def __init__(self, unit=0):
        self.data = {}
        self.next_data = DATA_BASE + (unit << 26)
        self.next_stack = STACK_BASE + (unit << 26)

    def constant(self, mark, size):
        if mark not in self.data:
            self.data[mark] = self.next_data
            self.next_data += -(-max(size, 1) // 16) * 16 + 16
        return self.data[mark]

    def stack(self, size):
        spot = self.next_stack
        self.next_stack += -(-max(size, 1) // 16) * 16 + 16
        return spot


class Function:
    def __init__(self, module, symbol, name, space, unit=0, defect=None):
        self.module = module
        self.layout = module.layout
        self.symbol = symbol
        self.name = name
        self.space = space
        self.unit = unit
        self.notes = set()
        self.data = []  # (address, bytes)
        self.seen_data = {}
        self.templates = set()  # marks of the inline-assembly templates lowered in this function
        self.named = {}  # (unit, global) -> the parameter that carries its address
        self.named_symbols = {}  # that parameter -> (symbol, whether it is this file's own)
        self.count = 0
        self.calls = []  # (symbol, number of arguments) of every function called by name
        self.boundaries = set()  # with BOUNDARY: (symbol, arguments, variadic) of every import
        self.dry = False
        self.defect = defect  # None, or which constant (counted from 0) to raise by one
        self.constants = 0
        self.planted = None
        head, body = module.functions[symbol]
        self.internal = bool(re.match(r"define (internal|private)\b", head))
        self.read_head(head)
        self.read_body(body)

    # -- the head --
    def read_head(self, head):
        tokens = tokens_of(head)
        at = next(i for i, token in enumerate(tokens) if token.startswith("@") and i + 1 < len(tokens) and tokens[i + 1] == "(")
        self.returns = None
        for start in range(1, at):
            try:
                cur = Cursor(tokens[:at], start)
                kind = read_type(cur)
                if cur.done():
                    self.returns = kind
                    break
            except (Refuse, ValueError):
                continue
        if self.returns is None:
            raise Refuse("a head the reader does not understand")
        cur = Cursor(tokens, at + 1)
        cur.expect("(")
        self.arguments = []  # (value name, type)
        number = 0
        if not cur.accept(")"):
            while True:
                if cur.peek() == "...":
                    raise Refuse("a variable number of arguments")
                kind = read_type(cur)
                cur.skip_attributes()
                if cur.peek() is not None and cur.peek().startswith("%"):
                    name = cur.take()[1:].strip('"')
                    if name.isdigit():
                        number = int(name) + 1
                else:
                    name = str(number)
                    number += 1
                self.arguments.append((name, kind))
                if cur.accept(")"):
                    break
                cur.expect(",")
        self.implicit = str(number)
        for _, kind in self.arguments:
            self.width(kind)
        if self.returns[0] != "void":
            self.width(self.returns)

    def width(self, kind):
        kind = self.layout.resolve(kind)
        if kind[0] == "ptr":
            return 64
        if kind[0] == "int":
            if kind[1] > 64:
                raise Refuse("an integer wider than 64 bits")
            return kind[1]
        if kind[0] == "vector":
            raise Refuse("a vector")
        if kind[0] == "float":
            raise Refuse("floating point")
        raise Refuse("a structure or array as a value")

    # -- the body, as blocks of token lists --
    def read_body(self, body):
        self.blocks = {}
        self.order = []
        # the first block has no label line; its name is the number after the last argument's
        label = self.entry = self.implicit
        joined = []
        at = 0
        while at < len(body):
            line = body[at]
            if line.lstrip().startswith("switch ") and "]" not in line:
                while "]" not in body[at]:
                    at += 1
                    line += " " + body[at].strip()
            joined.append(line)
            at += 1
        current = []
        self.blocks[label] = current
        self.order.append(label)
        for line in joined:
            text = line.strip()
            if not text or text.startswith(";") or text.startswith("#dbg"):
                continue
            found = re.match(r'^("[^"]+"|[-\w.$]+):', line)
            if found and not line.startswith(" "):
                label = found.group(1).strip('"')
                current = []
                self.blocks[label] = current
                self.order.append(label)
                continue
            current.append(tokens_of(text))

    # -- flow --
    def targets(self, tokens):
        if tokens[0] in ("br", "switch"):
            return [tokens[i + 1][1:].strip('"') for i, token in enumerate(tokens) if token == "label"]
        if tokens[0] in ("ret", "unreachable"):
            return []
        if tokens[0] == "callbr" or (len(tokens) > 2 and tokens[2] == "callbr"):
            raise Refuse("a static key or a jump out of inline assembly")
        raise Refuse("a block that ends in something the reader does not understand")

    def analyse(self):
        for label in self.order:
            if not self.blocks[label]:
                raise Refuse("an empty block")
        self.next = {label: self.targets(self.blocks[label][-1]) for label in self.order}
        reach = []
        seen = set()
        stack = [self.entry]
        while stack:
            label = stack.pop()
            if label in seen:
                continue
            if label not in self.blocks:
                raise Refuse("a jump to a block the text does not hold")
            seen.add(label)
            reach.append(label)
            stack.extend(self.next[label])
        self.reach = [label for label in self.order if label in seen]
        if not any(self.blocks[label][-1][0] == "ret" for label in self.reach):
            # nothing to compare a model with: these go on a list for a base written by hand
            raise Refuse(NEVER)
        # what each block defines, reads, and hands to a phi of a successor
        self.defined = {}
        self.read = {}
        self.phis = {}
        self.handed = {}
        for label in self.reach:
            defined, read, phis = [], set(), []
            for tokens in self.blocks[label]:
                target = None
                rest = tokens
                if len(tokens) > 1 and tokens[1] == "=" and tokens[0].startswith("%"):
                    target = tokens[0][1:].strip('"')
                    rest = tokens[2:]
                if rest and rest[0] == "phi":
                    cur = Cursor(rest, 1)
                    cur.skip_attributes()
                    kind = read_type(cur)
                    choices = {}
                    while not cur.done():
                        cur.expect("[")
                        value = read_value(cur, kind)
                        cur.expect(",")
                        source = cur.take()[1:].strip('"')
                        cur.expect("]")
                        choices[source] = value
                        cur.accept(",")
                    phis.append((target, kind, choices))
                    defined.append(target)
                    continue
                if target is not None:
                    defined.append(target)
            self.defined[label] = set(defined)
            self.phis[label] = phis
        # which earlier values a block reads: found by lowering it once and throwing the text
        # away, so the reader that writes the terms is the one that says what they read
        self.dry = True
        for label in self.reach:
            self.used = set()
            self.made = {name for name, _, _ in self.phis[label]}
            self.pairs = {}
            self.memory, self.fuel, self.trap = "memory", "fuel", False
            lines = self.blocks[label]
            for tokens in lines[:-1]:
                self.lower(tokens)
                if len(tokens) > 1 and tokens[1] == "=" and tokens[0].startswith("%"):
                    self.made.add(tokens[0][1:].strip('"'))
            self.finish(label, lines[-1])
            self.read[label] = set(self.used)
        self.dry = False
        self.count = 0
        self.constants = 0
        self.planted = None
        self.calls = []
        self.boundaries = set()
        live = {label: set() for label in self.reach}
        changed = True
        while changed:
            changed = False
            for label in reversed(self.reach):
                out = set()
                for after in self.next[label]:
                    out |= live[after]
                    for _, _, choices in self.phis[after]:
                        value = choices.get(label)
                        if value is not None and value[0] == "local":
                            out.add(value[1])
                new = self.read[label] | (out - self.defined[label])
                if new != live[label]:
                    live[label] = new
                    changed = True
        self.live = live
        arguments = {name for name, _ in self.arguments}
        if live[self.entry] - arguments:
            raise Refuse("a value read before it is made")
        self.groups = self.cycles()

    def cycles(self):
        """Blocks that lie on a cycle together, sinks first (Tarjan)."""
        index, low, on, stack, out = {}, {}, set(), [], []
        counter = [0]

        def visit(start):
            work = [(start, iter(self.next[start]))]
            index[start] = low[start] = counter[0]
            counter[0] += 1
            stack.append(start)
            on.add(start)
            while work:
                node, rest = work[-1]
                moved = False
                for after in rest:
                    if after not in index:
                        index[after] = low[after] = counter[0]
                        counter[0] += 1
                        stack.append(after)
                        on.add(after)
                        work.append((after, iter(self.next[after])))
                        moved = True
                        break
                    if after in on:
                        low[node] = min(low[node], index[after])
                if moved:
                    continue
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    group = []
                    while True:
                        member = stack.pop()
                        on.discard(member)
                        group.append(member)
                        if member == node:
                            break
                    out.append(group)

        visit(self.entry)
        return out

    # -- terms --
    def number(self, value, what):
        """A constant as the text has it; the planted defect raises one of them by one."""
        if self.defect is not None:
            if self.constants == self.defect:
                self.planted = f"constant {self.defect} ({what}) raised by one"
                value += 1
            self.constants += 1
        return value

    def fresh(self, stem):
        self.count += 1
        return f"{stem}{self.count}"

    def value_name(self, name):
        if self.dry and name not in self.made:
            self.used.add(name)
        return "v" + clean(name)

    def block_name(self, label):
        return f"{self.name}_b{self.reach.index(label)}"

    def address_of(self, name, extra=0):
        """A term for the address of a global, plus a byte offset.

        Constant data defined here is placed at an address the lifter makes up, and its bytes
        are stored before the first block. Anything else that is plain data (a variable, or
        data another file defines) is memory like any other: its address is a parameter of the
        function, one per symbol, and what is there is whatever the memory holds."""
        mark = (self.unit, name)
        if mark not in self.seen_data and mark not in self.named:
            try:
                content = self.module.constant_bytes(name)
            except Refuse as cause:
                if str(cause) not in (NOT_CONSTANT, ELSEWHERE):
                    raise
                line = self.module.globals[name]
                if "thread_local" in line:
                    raise Refuse("thread-local state")
                internal = bool(re.search(r"= (internal|private)\b", line))
                stem = clean(name) if clean(name) == name else clean(name) + "_" + hashlib.sha256(name.encode()).hexdigest()[:6]
                self.named[mark] = "g_" + stem + (f"_u{self.unit}" if internal else "")
                self.named_symbols[self.named[mark]] = (name, internal)
                self.notes.add("a global variable, read and written as memory at an address given by name")
                content = None
        if mark in self.named:
            return self.named[mark] if not extra else f"(kAdd {self.named[mark]} {lit(extra)})"
        if mark not in self.seen_data:
            if len(content) > DATA_LIMIT:
                raise Refuse(f"constant data over {DATA_LIMIT} bytes")
            spot = self.space.constant(mark, len(content))
            self.seen_data[mark] = spot
            self.data.append((spot, content))
            self.notes.add("reads constant data placed at an address the lifter made up")
        return lit(self.seen_data[mark] + extra)

    def constant_offset(self, source, steps):
        """A constant getelementptr: the byte offset, or None if any step is not constant."""
        total = 0
        kind = source
        for at, (_, value) in enumerate(steps):
            if value[0] == "zero":
                number = 0
            elif value[0] == "number":
                number = value[1]
            else:
                return None
            if at == 0:
                total += number * self.layout.size(kind)
                continue
            kind = self.layout.resolve(kind)
            if kind[0] == "struct":
                total += self.layout.field_offset(kind, number)
                kind = kind[1][number]
            elif kind[0] in ("array", "vector"):
                kind = kind[2]
                total += number * self.layout.size(kind)
            else:
                raise Refuse("an element of something that has none")
        return total

    def term(self, value, kind):
        """The LexLean term of an operand at its type's width."""
        width = self.width(kind)
        if value[0] == "local":
            return self.value_name(value[1])
        if value[0] == "number":
            return lit(self.number(value[1], "an operand") & mask(width))
        if value[0] == "zero":
            return lit(0)
        if value[0] == "global":
            return self.address_of(value[1])
        if value[0] == "element":
            base = value[2][0][1]
            offset = self.constant_offset(value[1], value[2][1:])
            if base[0] != "global" or offset is None:
                raise Refuse("a constant expression the reader does not understand")
            return self.address_of(base[1], offset)
        raise Refuse("a constant expression the reader does not understand")

    def operand(self, cur):
        kind = read_type(cur)
        cur.skip_attributes()
        return kind, read_value(cur, kind)

    # -- one block --
    def lower_block(self, label, looping):
        self.memory = "memory"
        self.fuel = "rest" if looping else "fuel"
        self.trap = False
        self.pairs = {}
        opened = []  # the text before the rest of the block, one piece an instruction
        lines = self.blocks[label]
        for tokens in lines[:-1]:
            piece = self.lower(tokens)
            if piece:
                opened.append(piece)
        end = self.finish(label, lines[-1])
        return "".join(opened) + end

    def let(self, name, term):
        return f"(let {name} : UInt64 := {term}; "

    def maybe(self, name, term):
        return f"(match {term} | Option.none => {NONE} | Option.some {name} => "

    def cut(self, term, width):
        return term if width == 64 else f"(prim bit_and {term} {lit(mask(width))} : UInt64)"

    def truth(self, term):
        return f"(prim equal {term} {lit(1)} : Bool)"

    def lower(self, tokens):
        target = None
        if len(tokens) > 1 and tokens[1] == "=" and tokens[0].startswith("%"):
            target = "v" + clean(tokens[0][1:].strip('"'))
            tokens = tokens[2:]
        word = tokens[0]
        cur = Cursor(tokens, 1)
        if word == "phi":
            return ""
        if word in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "udiv", "sdiv", "urem", "srem"):
            cur.skip_attributes()
            kind = read_type(cur)
            width = self.width(kind)
            left = self.term(read_value(cur, kind), kind)
            cur.expect(",")
            right = self.term(read_value(cur, kind), kind)
            sign, full = lit(1 << (width - 1)), lit(mask(width))
            if word in ("udiv", "urem", "sdiv", "srem"):
                call = {"udiv": f"(kUdiv {left} {right})", "urem": f"(kUrem {left} {right})",
                        "sdiv": f"(kSdiv {left} {right} {sign} {full})", "srem": f"(kSrem {left} {right} {sign} {full})"}[word]
                return self.maybe(target, call)
            simple = {"and": "bit_and", "or": "bit_or", "xor": "bit_xor"}
            if word in simple:
                return self.let(target, f"(prim {simple[word]} {left} {right} : UInt64)")
            if word == "lshr":
                return self.let(target, f"(kShr {left} {right})")
            if word == "ashr":
                return self.let(target, f"(kAshr {left} {right} {sign} {full})")
            call = {"add": "kAdd", "sub": "kSub", "mul": "kMul", "shl": "kShl"}[word]
            return self.let(target, self.cut(f"({call} {left} {right})", width))
        if word == "icmp":
            cur.skip_attributes()
            how = cur.take()
            kind = read_type(cur)
            width = self.width(kind)
            left = self.term(read_value(cur, kind), kind)
            cur.expect(",")
            right = self.term(read_value(cur, kind), kind)
            sign = lit(1 << (width - 1))
            below = lambda a, b: f"(kBool (prim less_than {a} {b} : Bool))"
            under = lambda a, b: f"(kBool (kSlt {a} {b} {sign}))"
            flip = lambda term: f"(prim bit_xor {term} {lit(1)} : UInt64)"
            same = f"(kBool (prim equal {left} {right} : Bool))"
            table = {
                "eq": same, "ne": flip(same),
                "ult": below(left, right), "ugt": below(right, left), "ule": flip(below(right, left)), "uge": flip(below(left, right)),
                "slt": under(left, right), "sgt": under(right, left), "sle": flip(under(right, left)), "sge": flip(under(left, right)),
            }
            if how not in table:
                raise Refuse("a comparison the reader does not understand")
            return self.let(target, table[how])
        if word == "select":
            cur.skip_attributes()
            kind, value = self.operand(cur)
            test = self.term(value, kind)
            cur.expect(",")
            kind, value = self.operand(cur)
            yes = self.term(value, kind)
            cur.expect(",")
            kind, value = self.operand(cur)
            no = self.term(value, kind)
            return self.let(target, f"(if {self.truth(test)} then {yes} else {no})")
        if word in ("zext", "sext", "trunc", "ptrtoint", "inttoptr", "bitcast", "freeze", "addrspacecast"):
            cur.skip_attributes()
            kind, value = self.operand(cur)
            inner = self.term(value, kind)
            before = self.width(kind)
            after = before
            if word != "freeze":
                cur.expect("to")
                after = self.width(read_type(cur))
            if word == "sext":
                return self.let(target, f"(kSext {inner} {lit(1 << (before - 1))} {lit(mask(after) ^ mask(before))})")
            return self.let(target, self.cut(inner, after) if after < before else inner)
        if word == "load":
            if cur.peek() == "atomic":
                raise Refuse("an atomic operation")
            cur.skip_attributes()
            kind = read_type(cur)
            width = self.width(kind)
            cur.expect(",")
            where, value = self.operand(cur)
            count = self.layout.store(kind)
            loaded = self.fresh("w") if width % 8 else target
            text = self.maybe(loaded, f"(kLoad{count} {self.memory} {self.term(value, where)})" if count in SIZES else f"(kLoad {self.memory} {self.term(value, where)} {count})")
            if width % 8:
                text += self.let(target, self.cut(loaded, width))
            return text
        if word == "store":
            if cur.peek() == "atomic":
                raise Refuse("an atomic operation")
            cur.skip_attributes()
            kind, value = self.operand(cur)
            stored = self.term(value, kind)
            cur.expect(",")
            where, place = self.operand(cur)
            new = self.fresh("m")
            count = self.layout.store(kind)
            text = self.maybe(new, f"(kStore{count} {self.memory} {self.term(place, where)} {stored})" if count in SIZES
                              else f"(kStore {self.memory} {self.term(place, where)} {stored} {count})")
            self.memory = new
            return text
        if word == "getelementptr":
            cur.skip_attributes()
            source = read_type(cur)
            cur.expect(",")
            kind, value = self.operand(cur)
            total = self.term(value, kind)
            fixed = 0
            shape = source
            first = True
            while cur.accept(","):
                cur.skip_attributes()
                kind, value = self.operand(cur)
                if first:
                    scale = self.layout.size(shape)
                    first = False
                else:
                    shape = self.layout.resolve(shape)
                    if shape[0] == "struct":
                        if value[0] not in ("number", "zero"):
                            raise Refuse("a field chosen by a value")
                        number = value[1] if value[0] == "number" else 0
                        fixed += self.layout.field_offset(shape, number)
                        shape = shape[1][number]
                        continue
                    if shape[0] not in ("array", "vector"):
                        raise Refuse("an element of something that has none")
                    shape = shape[2]
                    scale = self.layout.size(shape)
                if value[0] in ("number", "zero"):
                    fixed += (value[1] if value[0] == "number" else 0) * scale
                    continue
                width = self.width(kind)
                index = self.term(value, kind)
                if width < 64:
                    index = f"(kSext {index} {lit(1 << (width - 1))} {lit(ALL ^ mask(width))})"
                total = f"(kAdd {total} {index})" if scale == 1 else f"(kAdd {total} (kMul {index} {lit(scale)}))"
            if fixed:
                total = f"(kAdd {total} {lit(self.number(fixed, 'an offset'))})"
            return self.let(target, total)
        if word == "alloca":
            cur.skip_attributes()
            kind = read_type(cur)
            size = self.layout.size(kind)
            if cur.accept(","):
                if cur.peek() != "align":
                    count_kind, count = self.operand(cur)
                    if count[0] != "number":
                        raise Refuse("stack memory whose size is not constant")
                    size *= count[1]
            if size > STACK_LIMIT:
                raise Refuse(f"stack memory over {STACK_LIMIT} bytes")
            self.notes.add("memory on its own stack, at an address the lifter made up")
            return self.let(target, lit(self.space.stack(size)))
        if word == "extractvalue":
            kind = read_type(cur)
            value = read_value(cur, kind)
            cur.expect(",")
            index = int(cur.take())
            if value[0] != "local" or self.value_name(value[1]) not in self.pairs:
                raise Refuse("a structure or array as a value")
            return self.let(target, self.pairs[self.value_name(value[1])][index])
        if word in ("call", "tail", "musttail", "notail"):
            return self.call(target, tokens)
        if word == "fence":
            self.notes.add(ONE_PROCESSOR)
            return ""
        if word in ("atomicrmw", "cmpxchg"):
            return self.atomic(target, word, cur)
        if word == "callbr":
            raise Refuse("a static key or a jump out of inline assembly")
        if word in ("insertvalue", "insertelement", "extractelement", "shufflevector"):
            raise Refuse("a structure or array as a value" if word == "insertvalue" else "a vector")
        if word in ("fadd", "fsub", "fmul", "fdiv", "frem", "fcmp", "fneg", "sitofp", "uitofp", "fptosi", "fptoui", "fpext", "fptrunc"):
            raise Refuse("floating point")
        raise Refuse(f"the instruction {word}")

    def atomic(self, target, word, cur):
        """atomicrmw and cmpxchg: on one processor, a load, a step and a store."""
        while cur.peek() in ("weak", "volatile"):
            cur.take()
        how = cur.take() if word == "atomicrmw" else None
        where, place = self.operand(cur)
        address = self.term(place, where)
        cur.expect(",")
        kind, value = self.operand(cur)
        width, count = self.width(kind), self.layout.store(kind)
        if count not in SIZES or width != 8 * count:
            raise Refuse("an atomic operation on an odd width")
        first = self.term(value, kind)
        self.notes.add(ONE_PROCESSOR)
        new = self.fresh("m")
        if word == "cmpxchg":
            cur.expect(",")
            kind, value = self.operand(cur)
            wanted = self.term(value, kind)
            old, same = self.fresh("w"), self.fresh("w")
            text = self.maybe(old, f"(kLoad{count} {self.memory} {address})") + self.let(same, f"(kBool (prim equal {old} {first} : Bool))")
            text += self.maybe(new, f"(kStore{count} {self.memory} {address} (if (prim equal {old} {first} : Bool) then {wanted} else {old}))")
            self.pairs[target] = (old, same)
            self.memory = new
            return text
        steps = {
            "xchg": lambda old: first, "add": lambda old: self.cut(f"(kAdd {old} {first})", width), "sub": lambda old: self.cut(f"(kSub {old} {first})", width),
            "and": lambda old: f"(prim bit_and {old} {first} : UInt64)", "or": lambda old: f"(prim bit_or {old} {first} : UInt64)", "xor": lambda old: f"(prim bit_xor {old} {first} : UInt64)",
        }
        if how not in steps:
            raise Refuse(f"the atomic operation {how}")
        text = self.maybe(target, f"(kLoad{count} {self.memory} {address})") + self.maybe(new, f"(kStore{count} {self.memory} {address} {steps[how](target)})")
        self.memory = new
        return text

    def inline(self, target, returns, cur):
        """Inline assembly whose every statement is arithmetic, a move, an exchange or a bit
        test on registers and memory (asm.PLAIN): lowered statement by statement."""
        cur.expect("asm")
        while cur.peek() is not None and not cur.peek().startswith('"'):
            if cur.take() == "inteldialect":
                raise Refuse("inline assembly in the other dialect")
        template = cur.take()
        cur.expect(",")
        constraints = cur.take()
        found = asm.read(template, constraints)

        def refuse(why):
            ASM_STOPPED[(self.unit, self.symbol)] = found["mark"]
            return Refuse("per-CPU state" if why == "touches per-CPU state" else "inline assembly: " + why)

        why = asm.lowers(found)
        if why:
            raise refuse(why)
        cur.expect("(")
        given = []
        if not cur.accept(")"):
            while True:
                kind = read_type(cur)
                start = cur.at
                cur.skip_attributes()
                element = None
                for at in range(start, cur.at):
                    if cur.tokens[at] == "elementtype" and re.fullmatch(r"i\d+", cur.tokens[at + 2] or ""):
                        element = int(cur.tokens[at + 2][1:])
                    elif cur.tokens[at] == "elementtype" and cur.tokens[at + 2] == "ptr":
                        element = 64
                given.append((self.term(read_value(cur, kind), kind), 64 if self.layout.resolve(kind)[0] == "ptr" else self.width(kind), element))
                if cur.accept(")"):
                    break
                cur.expect(",")
        given.reverse()
        ops, regs, direct = [], {}, []

        def take():
            if not given:
                raise refuse("operands that do not match its constraints")
            return given.pop()

        def place_of(item):
            """An operand from one constraint: memory through a pointer, a named register, or a free one."""
            if "*" in item:
                address, _, element = take()
                return {"kind": "mem", "addr": address, "width": element}
            if item.startswith("{@cc"):
                if item[4:-1] not in asm.CONDITIONS:
                    raise refuse("a flag the reader does not follow")
                return {"kind": "flag", "cond": asm.CONDITIONS[item[4:-1]], "width": 8}
            if item.startswith("{"):
                if item[1:-1] not in asm.REGISTERS:
                    raise refuse("a register the reader does not know")
                return {"kind": "named", "reg": asm.REGISTERS[item[1:-1]][0], "width": asm.REGISTERS[item[1:-1]][1]}
            if item in asm.LETTERS:
                return {"kind": "named", "reg": asm.LETTERS[item], "width": None}
            if "m" in item and not re.search(r"[rqQRlabcdSDien]", item):
                raise refuse("a memory operand given by value")
            return {"kind": "reg", "term": None, "width": None}

        for item in found["outputs"]:
            op = place_of(item)
            if op["kind"] != "mem":
                direct.append(len(ops))
            ops.append(op)
        widths = []
        shape = self.layout.resolve(returns)
        if len(direct) == 1:
            widths = [self.width(returns)]
        elif len(direct) > 1:
            if shape[0] != "struct" or len(shape[1]) != len(direct):
                raise refuse("results that do not match its constraints")
            widths = [self.width(kind) for kind in shape[1]]
        for at, width in zip(direct, widths):
            ops[at]["width"] = ops[at]["width"] or width
            ops[at]["out"] = width
        for item in found["inputs"]:
            if item.isdigit():
                term, width, _ = take()
                if int(item) >= len(ops):
                    raise refuse("operands that do not match its constraints")
                op = ops[int(item)]
                if op["kind"] == "named":
                    regs[op["reg"]] = term
                elif op["kind"] == "reg":
                    op["term"] = term
                else:
                    raise refuse("operands that do not match its constraints")
                op["width"] = op["width"] or width
                ops.append(op)
                continue
            op = place_of(item)
            if op["kind"] == "flag":
                raise refuse("operands that do not match its constraints")
            if op["kind"] != "mem":
                term, width, _ = take()
                op["width"] = op["width"] or width
                if op["kind"] == "named":
                    regs[op["reg"]] = term
                else:
                    op["term"] = term
            ops.append(op)
        if given:
            raise refuse("operands that do not match its constraints")

        flags = {"c": None, "z": None, "s": None}
        out = []

        def named(text):
            """One operand as written: ("imm", n), or a place with the width its spelling gives."""
            if text.startswith("$$"):
                try:
                    return {"kind": "imm", "value": int(text[2:], 0)}, None
                except ValueError:
                    raise refuse("an operand the reader does not understand")
            found_op = re.fullmatch(r"\$\{?(\d+)(?::(\w))?\}?", text)
            if found_op:
                if int(found_op.group(1)) >= len(ops) or (found_op.group(2) and found_op.group(2) not in asm.MODIFIER):
                    raise refuse("an operand the reader does not understand")
                op = ops[int(found_op.group(1))]
                return op, asm.MODIFIER.get(found_op.group(2)) or op["width"]
            if text.startswith("%") and text[1:].lower() in asm.REGISTERS:
                reg, width = asm.REGISTERS[text[1:].lower()]
                return {"kind": "named", "reg": reg, "width": width}, width
            # what kind of operand it is, in words (the table never shows the text)
            if "(%rip)" in text:
                raise refuse("an operand: an address relative to the instruction")
            if re.search(r"%[gf]s:", text):
                raise refuse("an operand: per-CPU memory")
            modifier = re.fullmatch(r"\$\{?\d+:(\w)\}?", text)
            if modifier:
                raise refuse(f"an operand: one with the modifier {modifier.group(1)}")
            if re.search(r"\(", text):
                raise refuse("an operand: memory at an offset")
            raise refuse("an operand of another form")

        def get(op, width):
            if op["kind"] == "imm":
                return lit(op["value"] & mask(width))
            if op["kind"] == "mem":
                name = self.fresh("w")
                out.append(self.maybe(name, f"(kLoad{width // 8} {self.memory} {op['addr']})"))
                return name
            term = regs.get(op["reg"]) if op["kind"] == "named" else op.get("term")
            if term is None:
                raise refuse("a register read before anything is put in it")
            return self.cut(term, width)

        def put(op, width, term):
            if op["kind"] == "mem":
                new = self.fresh("m")
                out.append(self.maybe(new, f"(kStore{width // 8} {self.memory} {op['addr']} {term})"))
                self.memory = new
                return
            if op["kind"] not in ("named", "reg"):
                raise refuse("an operand the reader does not understand")
            old = regs.get(op["reg"]) if op["kind"] == "named" else op.get("term")
            if width < 32 and old is not None:
                term = f"(prim bit_or (prim bit_and {old} {lit(ALL ^ mask(width))} : UInt64) {term} : UInt64)"  # a byte or word write keeps the rest
            name = self.fresh("w")
            out.append(self.let(name, term))
            if op["kind"] == "named":
                regs[op["reg"]] = name
            else:
                op["term"] = name

        def flag(letter, term):
            name = self.fresh("w")
            out.append(self.let(name, term))
            flags[letter] = name

        def truth(term):
            return f"(kBool {term})"

        def result_flags(result, width, carry=None):
            flag("z", truth(f"(prim equal {result} {lit(0)} : Bool)"))
            flag("s", f"(prim bit_and (kShr {result} {lit(width - 1)}) {lit(1)} : UInt64)")
            if carry is not None:
                flag("c", carry)

        def condition(cond):
            need = {"c": "c", "nc": "c", "z": "z", "nz": "z", "s": "s", "ns": "s", "a": "cz", "be": "cz"}[cond]
            if any(flags[letter] is None for letter in need):
                raise refuse("a flag read before anything sets it")
            flip = lambda term: f"(prim bit_xor {term} {lit(1)} : UInt64)"
            return {"c": flags["c"], "nc": flip(flags["c"]), "z": flags["z"], "nz": flip(flags["z"]), "s": flags["s"], "ns": flip(flags["s"]),
                    "be": f"(prim bit_or {flags['c']} {flags['z']} : UInt64)", "a": flip(f"(prim bit_or {flags['c']} {flags['z']} : UInt64)")}[cond]

        for word, written in found["statements"]:
            name, sized = asm.base_of(word)
            if name in asm.NOTHING:
                continue
            places = [named(text) for text in written]
            width = sized or next((w for op, w in places if op["kind"] in ("named", "reg") and w), None) or next((w for op, w in places if w), None)
            if width not in (8, 16, 32, 64):
                raise refuse("an instruction whose width the reader cannot tell")
            holds = lambda count: len(places) == count or (_ for _ in ()).throw(refuse("an instruction with operands the reader does not expect"))
            if name.startswith("set"):
                holds(1)
                put(places[0][0], 8, condition(name[3:]))
                continue
            if name in ("inc", "dec", "neg", "not"):
                holds(1)
                target_op = places[0][0]
                old = get(target_op, width)
                made = {"inc": f"(kAdd {old} {lit(1)})", "dec": f"(kSub {old} {lit(1)})", "neg": f"(kSub {lit(0)} {old})", "not": f"(prim bit_xor {old} {lit(mask(width))} : UInt64)"}[name]
                result = self.fresh("w")
                out.append(self.let(result, self.cut(made, width)))
                put(target_op, width, result)
                if name != "not":
                    result_flags(result, width, truth(f"(prim less_than {lit(0)} {old} : Bool)") if name == "neg" else None)
                continue
            holds(2)
            (source, _), (target_op, _) = places
            if name == "mov":
                put(target_op, width, get(source, width))
                continue
            if name in ("bsf", "bsr", "tzcnt", "lzcnt", "popcnt"):
                value = self.fresh("w")
                out.append(self.let(value, get(source, width)))
                empty = f"(prim equal {value} {lit(0)} : Bool)"
                trailing = f"(kTrailing {value} {width} {lit(0)})"
                leading = f"(kLeading {value} {lit(1 << (width - 1))} {width} {lit(0)})"
                if name in ("bsf", "bsr"):
                    # a zero source leaves the destination as it was, as these processors do
                    old = get(target_op, width)
                    found_bit = trailing if name == "bsf" else f"(kSub {lit(width - 1)} {leading})"
                    made = f"(if {empty} then {old} else {found_bit})"
                else:
                    made = {"tzcnt": trailing, "lzcnt": leading, "popcnt": f"(kOnes {value} {width} {lit(0)})"}[name]
                result = self.fresh("w")
                out.append(self.let(result, made))
                put(target_op, width, result)
                if name in ("tzcnt", "lzcnt"):
                    flag("c", truth(empty))
                    flag("z", truth(f"(prim equal {result} {lit(0)} : Bool)"))
                else:
                    flag("z", truth(empty))
                    flags["c"] = lit(0) if name == "popcnt" else None
                flags["s"] = None
                continue
            if name in ("bt", "bts", "btr", "btc"):
                index = get(source, source.get("width") or width) if source["kind"] != "imm" else lit(source["value"] & (width - 1))
                if target_op["kind"] == "mem" and source["kind"] != "imm":
                    # a bit of a run of words: which word, then which bit of it
                    whole = self.fresh("w")
                    out.append(self.let(whole, index))
                    out.append(f"(if (prim less_than {lit((1 << 63) - 1)} {whole} : Bool) then {NONE} else ")
                    shift = {8: 3, 16: 4, 32: 5, 64: 6}[width]
                    spot = {"kind": "mem", "addr": f"(kAdd {target_op['addr']} (kMul (kShr {whole} {lit(shift)}) {lit(width // 8)}))", "width": width}
                    bit = f"(prim bit_and {whole} {lit(width - 1)} : UInt64)"
                else:
                    spot = target_op
                    bit = f"(prim bit_and {index} {lit(width - 1)} : UInt64)"
                old = get(spot, width)
                place_bit = self.fresh("w")
                out.append(self.let(place_bit, self.cut(f"(kShl {lit(1)} {bit})", width)))
                flag("c", truth(f"(prim less_than {lit(0)} (prim bit_and {old} {place_bit} : UInt64) : Bool)"))
                if name != "bt":
                    made = {"bts": f"(prim bit_or {old} {place_bit} : UInt64)", "btr": f"(prim bit_and {old} (prim bit_xor {place_bit} {lit(mask(width))} : UInt64) : UInt64)",
                            "btc": f"(prim bit_xor {old} {place_bit} : UInt64)"}[name]
                    put(spot, width, made)
                flags["z"] = flags["s"] = None
                continue
            if name == "xchg":
                first, second = get(source, width), get(target_op, width)
                kept = self.fresh("w")
                out.append(self.let(kept, first))
                put(source, width, second)
                put(target_op, width, kept)
                continue
            if name == "cmpxchg":
                held = get({"kind": "named", "reg": "ax", "width": width}, width)
                old = get(target_op, width)
                new = get(source, width)
                same = f"(prim equal {old} {held} : Bool)"
                put(target_op, width, f"(if {same} then {new} else {old})")
                put({"kind": "named", "reg": "ax", "width": width}, width, old)
                flag("z", truth(same))
                flags["c"] = flags["s"] = None
                continue
            alike = source is target_op or (source["kind"] == target_op["kind"] == "named" and source["reg"] == target_op["reg"])
            if alike and name in ("sbb", "sub", "xor"):
                left = right = lit(0)  # a place taken from itself: what was in it does not matter
            else:
                left, right = get(target_op, width), get(source, width)
            carry_in = None
            if name in ("sbb", "adc"):
                if flags["c"] is None:
                    raise refuse("a flag read before anything sets it")
                carry_in = flags["c"]
            result = self.fresh("w")
            if name in ("add", "xadd", "adc"):
                out.append(self.let(result, self.cut(f"(kAdd {left} {right})" if carry_in is None else f"(kAdd (kAdd {left} {right}) {carry_in})", width)))
                over = f"(prim less_than {result} {left} : Bool)"
                carry = truth(over) if carry_in is None else f"(prim bit_or {truth(over)} (prim bit_and {truth(f'(prim equal {result} {left} : Bool)')} {carry_in} : UInt64) : UInt64)"
            elif name in ("sub", "cmp", "sbb"):
                out.append(self.let(result, self.cut(f"(kSub {left} {right})" if carry_in is None else f"(kSub (kSub {left} {right}) {carry_in})", width)))
                under = f"(prim less_than {left} {right} : Bool)"
                carry = truth(under) if carry_in is None else f"(prim bit_or {truth(under)} (prim bit_and {truth(f'(prim equal {left} {right} : Bool)')} {carry_in} : UInt64) : UInt64)"
            else:
                out.append(self.let(result, {"and": f"(prim bit_and {left} {right} : UInt64)", "test": f"(prim bit_and {left} {right} : UInt64)",
                                             "or": f"(prim bit_or {left} {right} : UInt64)", "xor": f"(prim bit_xor {left} {right} : UInt64)"}[name]))
                carry = lit(0)
            if name == "xadd":
                put(source, width, left)
            if name not in ("cmp", "test"):
                put(target_op, width, result)
            result_flags(result, width, carry)

        made = []
        for at in direct:
            op = ops[at]
            if op["kind"] == "flag":
                value = condition(op["cond"])
            else:
                term = regs.get(op["reg"]) if op["kind"] == "named" else op.get("term")
                if term is None:
                    raise refuse("a result nothing was put in")
                value = self.cut(term, op["out"])
            made.append(value)
        if len(made) == 1:
            out.append(self.let(target, made[0]))
        elif made:
            names = []
            for value in made:
                names.append(self.fresh("w"))
                out.append(self.let(names[-1], value))
            self.pairs[target] = tuple(names)
        self.templates.add(found["mark"])
        self.notes.add("inline assembly lowered to its plain steps on registers and memory")
        if found["lock"] or any(asm.base_of(word)[0] in ("xchg", "cmpxchg", "xadd") for word, _ in found["statements"]):
            self.notes.add(ONE_PROCESSOR)
        if any(name in asm.BOOKS and name != ".smp_locks" for name in found["sections"]):
            self.notes.add("inline assembly with another form for newer processors, read in its first form")
        return "".join(out)

    def call(self, target, tokens):
        cur = Cursor(tokens, 0)
        while cur.peek() in ("tail", "musttail", "notail"):
            cur.take()
        cur.expect("call")
        cur.skip_attributes()
        returns = read_type(cur)
        variadic = returns[0] == "function"
        if variadic and not BOUNDARY:
            raise Refuse("a call with a variable number of arguments")
        if variadic:
            returns = returns[1]
        if cur.peek() == "asm":
            text = " ".join(tokens[cur.at:])
            if "ud2" in text or "__bug_table" in text or "0x0f, 0x0b" in text or "0x0f,0x0b" in text:
                self.trap = True
                self.notes.add("a BUG or WARN trap")
                return ""
            return self.inline(target, returns, cur)
        callee = cur.take()
        cur.expect("(")
        arguments = []
        if not cur.accept(")"):
            while True:
                kind = read_type(cur)
                if kind[0] == "other":  # metadata: an argument of a debugging call
                    depth = 0
                    while not (depth == 0 and cur.peek() in (",", ")")):
                        token = cur.take()
                        depth += (token in "([{") - (token in ")]}")
                    arguments.append(None)
                else:
                    cur.skip_attributes()
                    arguments.append((kind, read_value(cur, kind)))
                if cur.accept(")"):
                    break
                cur.expect(",")
        paired = callee.startswith("@llvm.") and ".with.overflow." in callee
        width = None if returns[0] == "void" or paired else self.width(returns)
        if callee.startswith("@"):
            symbol = callee[1:].strip('"')
            if symbol.startswith("llvm."):
                return self.intrinsic(target, symbol, arguments, width)
            terms = [self.term(value, kind) for kind, value in arguments]
            if NO_RETURN.match(symbol) and symbol not in self.module.functions:
                self.trap = True
                self.notes.add("a call of a function that does not return, taken as a trap")
                return ""
            if BOUNDARY:
                if len(terms) > 6:
                    raise Refuse("a call with more than six arguments, at a boundary")
                self.boundaries.add((symbol, len(terms), variadic))
                ran, memory, whole = self.fresh("ran"), self.fresh("m"), self.fresh("u")
                padded = terms + [lit(0)] * (6 - len(terms))
                text = (f"(match (kImport imports {lit(import_id(symbol))} {self.memory} {' '.join(padded)}) | Option.none => {NONE} "
                        f"| Option.some {ran} => (match {ran} | Ran.trapped => {TRAPPED} | Ran.returned {memory} {whole} => ")
                self.memory = memory
                if target:
                    # the register comes back whole; a narrower result is its low bits only
                    text += self.let(target, self.cut(whole, width) if width is not None else whole)
                return text
            # which definition this is, is settled when the units are put together
            self.calls.append((symbol, len(terms)))
            ran, memory = self.fresh("ran"), self.fresh("m")
            result = target or self.fresh("u")
            text = (f"(match (@@{symbol}@@ {self.memory} {handed()} {self.fuel}{''.join(' ' + term for term in terms)}) | Option.none => {NONE} "
                    f"| Option.some {ran} => (match {ran} | Ran.trapped => {TRAPPED} | Ran.returned {memory} {result} => ")
            self.memory = memory
            return text
        if not callee.startswith("%"):
            raise Refuse("a call the reader does not understand")
        if len(arguments) > 6:
            raise Refuse("a call through a pointer with more than six arguments")
        terms = [self.term(value, kind) for kind, value in arguments]
        terms += [lit(0)] * (6 - len(terms))
        self.notes.add("a call through a pointer; the stand-in is taken to write nothing")
        result = self.fresh("u")
        text = self.maybe(result, f"(kCall callbacks {self.value_name(callee[1:])} {' '.join(terms)})")
        if target:
            text += self.let(target, self.cut(result, width))
        return text

    def intrinsic(self, target, symbol, arguments, width):
        if SKIPPED_INTRINSICS.match(symbol):
            return ""
        stem = symbol.split(".")[1]
        if stem in ("trap", "ubsantrap", "debugtrap"):
            self.trap = True
            self.notes.add("a BUG or WARN trap")
            return ""
        terms = [self.term(value, kind) if kind[0] in ("int", "ptr") else None for kind, value in (a for a in arguments if a)]
        if stem in ("expect", "ssa_copy"):
            return self.let(target, terms[0])
        if stem in ("fshl", "fshr"):
            call = "kFshl" if stem == "fshl" else "kFshr"
            return self.let(target, f"({call} {terms[0]} {terms[1]} {terms[2]} {lit(width)} {lit(mask(width))})")
        if stem == "bswap":
            source = self.fresh("w")
            pieces = [f"(kShl (prim bit_and (kShr {source} {lit(8 * at)}) {lit(255)} : UInt64) {lit(width - 8 - 8 * at)})" for at in range(width // 8)]
            joined = pieces[0]
            for piece in pieces[1:]:
                joined = f"(prim bit_or {joined} {piece} : UInt64)"
            return self.let(source, terms[0]) + self.let(target, joined)
        if stem == "ctpop":
            return self.let(target, f"(kOnes {terms[0]} {width} {lit(0)})")
        if stem == "cttz":
            return self.let(target, f"(kTrailing {terms[0]} {width} {lit(0)})")
        if stem == "ctlz":
            return self.let(target, f"(kLeading {terms[0]} {lit(1 << (width - 1))} {width} {lit(0)})")
        if stem in ("umin", "umax", "smin", "smax"):
            left, right = terms[0], terms[1]
            sign = lit(1 << (width - 1))
            less = f"(prim less_than {left} {right} : Bool)" if stem[0] == "u" else f"(kSlt {left} {right} {sign})"
            first, second = (left, right) if stem.endswith("min") else (right, left)
            return self.let(target, f"(if {less} then {first} else {second})")
        if stem == "abs":
            return self.let(target, f"(kSize {terms[0]} {lit(1 << (width - 1))} {lit(mask(width))})")
        if stem in ("uadd", "usub") and symbol.split(".")[2:3] == ["sat"]:
            # saturating: the sum held at the largest value, the difference at nothing
            if stem == "uadd":
                total = self.fresh("w")
                made = self.cut(f"(kAdd {terms[0]} {terms[1]})", width)
                return self.let(total, made) + self.let(target, f"(if (prim less_than {total} {terms[0]} : Bool) then {lit(mask(width))} else {total})")
            return self.let(target, f"(if (prim less_than {terms[0]} {terms[1]} : Bool) then {lit(0)} else {self.cut(f'(kSub {terms[0]} {terms[1]})', width)})")
        if stem in ("uadd", "usub", "umul", "sadd", "ssub", "smul") and symbol.split(".")[2:4] == ["with", "overflow"]:
            if stem not in ("uadd", "usub"):
                raise Refuse(f"the compiler's own function {stem}.with.overflow")
            width = self.width(arguments[0][0])
            total, carry = self.fresh("w"), self.fresh("w")
            if stem == "uadd":
                made = self.cut(f"(kAdd {terms[0]} {terms[1]})", width)
                over = f"(kBool (prim less_than {total} {terms[0]} : Bool))"
            else:
                made = self.cut(f"(kSub {terms[0]} {terms[1]})", width)
                over = f"(kBool (prim less_than {terms[0]} {terms[1]} : Bool))"
            self.pairs[target] = (total, carry)
            return self.let(total, made) + self.let(carry, over)
        if stem in ("memcpy", "memmove", "memset"):
            length = arguments[2][1]
            count = str(length[1]) if length[0] == "number" else f"(prim to_nat {terms[2]} : Nat)"
            new = self.fresh("m")
            if stem == "memset":
                byte = f"(kByte {terms[1]})"
                text = self.maybe(new, f"(kFill {self.memory} {terms[0]} {byte} {count})")
            else:
                text = f"(match (kCopy {self.memory} {terms[0]} {terms[1]} {lit(length[1]) if length[0] == 'number' else terms[2]} {count}) | Option.none => {NONE} | Option.some {new} => "
            self.memory = new
            return text
        raise Refuse(f"the compiler's own function {stem}")

    def jump(self, label, after):
        if self.dry:
            return ""
        terms = []
        for _, kind, choices in self.phis[after]:
            if label not in choices:
                raise Refuse("a phi with no value for a block that jumps to it")
            terms.append(self.term(choices[label], kind))
        terms += [self.value_name(name) for name in sorted(self.live[after])]
        return f"({self.block_name(after)}{GIVES} {self.memory} {handed()} {self.fuel}{''.join(' ' + term for term in terms)})"

    def finish(self, label, tokens):
        word = tokens[0]
        cur = Cursor(tokens, 1)
        if word == "ret":
            if cur.peek() == "void":
                return f"(ctor Option.some [Ran] (ctor Ran.returned {self.memory} {lit(0)}))"
            kind, value = self.operand(cur)
            return f"(ctor Option.some [Ran] (ctor Ran.returned {self.memory} {self.term(value, kind)}))"
        if word == "unreachable":
            return TRAPPED if self.trap else NONE
        if word == "br":
            if cur.peek() == "label":
                return self.jump(label, self.next[label][0])
            kind, value = self.operand(cur)
            yes, no = self.next[label]
            return f"(if {self.truth(self.term(value, kind))} then {self.jump(label, yes)} else {self.jump(label, no)})"
        if word == "switch":
            kind, value = self.operand(cur)
            chosen = self.term(value, kind)
            cur.expect(",")
            cur.expect("label")
            default = cur.take()[1:].strip('"')
            cur.expect("[")
            arms = []
            while not cur.accept("]"):
                case_kind, case = self.operand(cur)
                cur.expect(",")
                cur.expect("label")
                arms.append((self.term(case, case_kind), cur.take()[1:].strip('"')))
            text = self.jump(label, default)
            for case, after in reversed(arms):
                text = f"(if (prim equal {chosen} {case} : Bool) then {self.jump(label, after)} else {text})"
            return text
        raise Refuse("a block that ends in something the reader does not understand")

    # -- the whole function --
    def origins(self):
        """Where each load and store reaches, by where its address came from: an argument's
        region, a named global, constant data, a pointer read from memory, the function's own
        stack, a pointer a callee returned; several of those is "mixed", none (a number) is
        "computed". Read from the text alone, so the model's text is unchanged by it.

        Returns (each access in order as [load|store|copy|assembly, origin], the origins of the
        pointers passed to callees)."""
        def source(token):
            if token.startswith("@"):
                name = token[1:].strip('"')
                if name in self.module.functions or name in self.module.declared:
                    return set()
                line = self.module.globals.get(name, "")
                return {"constant" if re.search(r"\bconstant\b", line.partition(" = ")[2]) else "global"}
            return None

        def operands(tokens):
            return [token for token in tokens if token.startswith("%") or token.startswith("@")]

        known = {"%" + name: {"argument"} for name, kind in self.arguments if self.layout.resolve(kind)[0] == "ptr"}
        steps = [tokens for label in self.reach for tokens in self.blocks[label]]

        def of(token):
            fixed = source(token)
            return fixed if fixed is not None else known.get(token, set())

        def value_after(tokens, at):
            """The value a `ptr` at `at` introduces, past any attributes; None for a type alone."""
            depth = 0
            for token in tokens[at + 1:]:
                if token in ("(", "["):
                    depth += 1
                elif token in (")", "]"):
                    if depth == 0:
                        return None
                    depth -= 1
                elif depth == 0 and token == ",":
                    return None
                elif depth == 0 and (token.startswith("%") or token.startswith("@") or token in ("null", "undef", "poison") or re.fullmatch(r"-?\d+", token) and tokens[tokens.index(token) - 1] not in ("align", "dereferenceable")):
                    return token
            return None

        def pointer_values(tokens):
            return [found for found in (value_after(tokens, at) for at, token in enumerate(tokens) if token == "ptr") if found is not None]

        def after_ptr(tokens, last=False):
            found = pointer_values(tokens)
            return (found[-1] if last else found[0]) if found else None

        for _ in range(len(steps) + 1):
            changed = False
            for tokens in steps:
                if len(tokens) < 3 or tokens[1] != "=":
                    continue
                target, word, rest = tokens[0], tokens[2], tokens[3:]
                if word == "alloca":
                    found = {"stack"}
                elif word in ("load", "atomicrmw", "cmpxchg"):
                    found = {"loaded"}
                elif word in ("call", "tail", "musttail", "notail", "invoke", "callbr"):
                    found = {"returned"}
                elif word == "getelementptr":
                    base = after_ptr(rest)
                    found = of(base) if base else set()
                elif word in ("phi", "select", "bitcast", "addrspacecast", "inttoptr", "ptrtoint", "freeze", "add", "sub", "or", "and", "xor"):
                    found = set().union(*[of(token) for token in operands(rest)]) if operands(rest) else set()
                else:
                    continue
                if found - known.get(target, set()):
                    known[target] = known.get(target, set()) | found
                    changed = True
            if not changed:
                break

        def label(origins):
            return "computed" if not origins else next(iter(origins)) if len(origins) == 1 else "mixed"

        accesses, passes = [], set()
        for tokens in steps:
            body = tokens[2:] if len(tokens) > 2 and tokens[1] == "=" else tokens
            word = body[0] if body else ""
            if word in ("load", "atomicrmw", "cmpxchg"):
                place = after_ptr(body[1:])
                accesses.append(["load" if word == "load" else "update", label(of(place)) if place else "computed"])
            elif word == "store":
                place = after_ptr(body[1:], last=True)
                accesses.append(["store", label(of(place)) if place else "computed"])
            elif word in ("call", "tail", "musttail", "notail"):
                text = " ".join(body)
                if re.search(r"@llvm\.(lifetime|dbg|assume|experimental\.noalias|prefetch|invariant)", text):
                    continue
                opened = [at for at, token in enumerate(body) if token == "("]
                quoted = [at for at, token in enumerate(body) if token.startswith('"')]
                if " asm " in " " + text + " " and len(quoted) >= 2:
                    opened = [at for at in opened if at > quoted[1]]
                inner = body[opened[0] + 1:] if opened else []
                pointers = pointer_values(inner)
                if " asm " in " " + text + " " or "@llvm.mem" in text:
                    for place in pointers:
                        accesses.append(["assembly" if " asm " in " " + text + " " else "copy", label(of(place))])
                else:
                    for place in pointers:
                        passes |= of(place) or {"computed"}
        return accesses, sorted(passes)

    def lift(self):
        self.analyse()
        definitions = []
        loops = 0
        for group in self.groups:
            looping = len(group) > 1 or group[0] in self.next[group[0]]
            loops += looping
            label_of_group = "L" + clean(self.name) + "g" + str(len(definitions)) if len(group) > 1 else None
            for label in sorted(group, key=self.reach.index):
                # each piece opens brackets the end of the block closes
                body = self.balance(self.lower_block(label, looping))
                if looping:
                    body = f"(match fuel | Nat.zero => {NONE} | Nat.succ rest => {body})"
                parameters = [f"{TAKES}memory : {MEMORY}"] + handed_parameters() + ["fuel : Nat"]
                parameters += [f"v{clean(name)} : UInt64" for name, _, _ in self.phis[label]]
                parameters += [f"v{clean(name)} : UInt64" for name in sorted(self.live[label])]
                text = ("definition{" + NL + f"  name: {self.block_name(label)}," + NL + f"  parameters: [{', '.join(parameters)}]," + NL
                        + "  result: (Option Ran)," + NL + f"  body: {body}," + NL + "  axioms: [Quot.sound, propext]")
                if looping:
                    text += "," + NL + "  recursive_argument: fuel"
                if label_of_group:
                    text += "," + NL + f"  mutual: {label_of_group}"
                definitions.append(text + NL + "}" + NL)
        # constant data, eight bytes a store, sixty-four stores a definition
        stores = []
        for spot, content in self.data:
            for at in range(0, len(content), 8):
                piece = content[at:at + 8]
                stores.append((spot + at, int.from_bytes(piece, "little"), len(piece)))
        # constant data is written through the same stores as the code's own, so a store that
        # cannot be made is no claim, here as there
        placed, opening, closing = "memory", "", ""
        for at in range(0, len(stores), 64):
            name = f"{self.name}_d{at // 64}"
            body, held, shut = "", "memory", ""
            for step, (spot, number, count) in enumerate(stores[at:at + 64]):
                store = f"(kStore{count} {held} {lit(spot)} {lit(number)})" if count in SIZES else f"(kStore {held} {lit(spot)} {lit(number)} {count})"
                held = f"c{step}"
                body += f"(match {store} | Option.none => (ctor Option.none [{MEMORY}]) | Option.some {held} => "
                shut += ")"
            body += f"(ctor Option.some [{MEMORY}] {held})" + shut
            definitions.append("definition{" + NL + f"  name: {name}," + NL + f"  parameters: [memory : {MEMORY}]," + NL + f"  result: (Option {MEMORY})," + NL
                               + f"  body: {body}," + NL + "  axioms: [Quot.sound, propext]" + NL + "}" + NL)
            opening += f"(match ({name} {placed}) | Option.none => {NONE} | Option.some p{at // 64} => "
            placed = f"p{at // 64}"
            closing += ")"
        registers = [f"r{at} : UInt64" for at in range(len(self.arguments))]
        passed = []
        for at, (name, kind) in enumerate(self.arguments):
            if name in self.live[self.entry]:
                passed.append((name, self.cut(f"r{at}", self.width(kind))))
        terms = "".join(" " + term for _, term in sorted(passed))
        parameters = [f"{TAKES}memory : {MEMORY}"] + handed_parameters() + ["fuel : Nat"] + registers
        definitions.append("definition{" + NL + f"  name: {self.name}," + NL + f"  parameters: [{', '.join(parameters)}]," + NL + "  result: (Option Ran)," + NL
                           + f"  body: {opening}({self.block_name(self.entry)}{GIVES} {placed} {handed()} fuel{terms}){closing}," + NL + "  axioms: [Quot.sound, propext]" + NL + "}" + NL)
        tagged = self.origins()
        return {
            "symbol": self.symbol,
            "name": self.name,
            "arguments": len(self.arguments),
            "pointers": [at for at, (_, kind) in enumerate(self.arguments) if self.layout.resolve(kind)[0] == "ptr"],
            "returns": 0 if self.returns[0] == "void" else self.width(self.returns),
            # for a reader that turns the model into code: the true width of each argument (64
            # for a pointer), whether this function itself calls through a pointer, and which
            # of the prelude's helpers its text names
            "widths": [64 if self.layout.resolve(kind)[0] == "ptr" else self.width(kind) for _, kind in self.arguments],
            "indirect": any("(kCall " in definition for definition in definitions),
            "helpers": sorted(set(re.findall(r"\((k[A-Z]\w*) ", NL.join(definitions)))),
            "blocks": len(self.reach),
            "loops": loops,
            "notes": sorted(self.notes),
            "unit": self.unit,
            "internal": self.internal,
            # the globals this function itself names: [parameter, symbol, whether the symbol is its file's own]
            "templates": sorted(self.templates),
            # each load and store in order, tagged by where its address came from (see origins)
            "accesses": tagged[0],
            "passes": tagged[1],
            "globals_own": sorted([parameter, symbol, internal] for parameter, (symbol, internal) in self.named_symbols.items()),
            "calls": sorted(set(self.calls)),
            # with call boundaries: each callee reached by an import, [symbol, arguments, variadic]
            "boundaries": sorted([symbol, count, variadic] for symbol, count, variadic in self.boundaries),
            "imports": BOUNDARY,
            "defect": self.planted,
            "text": NL.join(definitions),
        }

    @staticmethod
    def balance(body):
        opened = body.count("(") - body.count(")")
        if opened < 0:
            raise Refuse("a term the lifter wrote badly")
        return body + ")" * opened


# how a defect is planted (see Function.constant); part of a comparison row's key, so change it
# when that changes
DEFECT_FORM = "the chosen constant, counted from 0, raised by one"


def lift_unit(text, unit=0, defect=None):
    """Every function of one unit's text, each on its own. Returns (records, refusals by symbol).

    A call by name is left as `@@symbol@@` in a record's text: `assemble` settles which
    definition it is, once every unit is read. defect: None, a number (which constant to raise by
    one in every function) or a map from symbol to number."""
    module = Module(text)
    space = Space(unit)
    lifted, refused = [], {}
    for symbol in module.order:
        pick = defect.get(symbol, 0) if isinstance(defect, dict) else defect
        try:
            try:
                lifted.append(Function(module, symbol, f"k_{clean(symbol)}_u{unit}", space, unit, pick).lift())
            except (ValueError, IndexError, KeyError, StopIteration, TypeError, AttributeError):
                raise Refuse("a line the reader does not understand")
        except Refuse as cause:
            refused[symbol] = str(cause)
    return lifted, refused


ASM_CALL = re.compile(r'\basm (?:sideeffect |alignstack |inteldialect |unwind )*("(?:[^"\\]|\\.)*"), ("(?:[^"\\]|\\.)*")')
DEFINED = re.compile(r'^define [^@]*@"?([^"(]+)"?\(')


def templates_of(text, by_function=None):
    """Every inline-assembly template of a unit's text: mark -> (template, constraints).
    by_function, given, is filled with symbol -> the marks in that function, in order met."""
    found, current = {}, None
    for line in text.splitlines():
        if line.startswith("define "):
            named = DEFINED.match(line)
            current = named.group(1) if named else None
        elif line.startswith("}"):
            current = None
        elif current is not None and " asm " in line:
            for template, constraints in ASM_CALL.findall(line):
                mark = asm.mark(template, constraints)
                found[mark] = (template, constraints)
                if by_function is not None and mark not in by_function.setdefault(current, []):
                    by_function[current].append(mark)
    return found


CALL = re.compile(r"@@([^@]+)@@")
HELD = "calls a function that is not lifted"
CYCLE = "calls itself, directly or through another"


def assemble(records, roots=None):
    """Put units together: settle each call by name, drop what calls something not lifted.

    Returns (final records in an order where every callee comes first, refusals by (unit, symbol),
    for each callee name the number of functions it alone holds back). roots: (unit, symbol)
    marks; given, only those and what they call are kept."""
    by_mark = {(record["unit"], record["symbol"]): record for record in records}
    exported = {}
    for record in records:
        if not record["internal"]:
            exported.setdefault(record["symbol"], record["unit"])

    def settle(record, symbol):
        if (record["unit"], symbol) in by_mark:
            return (record["unit"], symbol)
        if symbol in exported:
            return (exported[symbol], symbol)
        return None

    refused, holds = {}, {}
    state = {}  # mark -> "open", True (kept) or False
    order = []

    def visit(mark):
        stack = [(mark, None)]
        while stack:
            current, pending = stack[-1]
            record = by_mark[current]
            if pending is None:
                state[current] = "open"
                pending = [settle(record, symbol) for symbol, _ in record["calls"]]
                missing = [symbol for (symbol, _), found in zip(record["calls"], pending) if found is None]
                wrong = [symbol for (symbol, count), found in zip(record["calls"], pending) if found is not None and by_mark[found]["arguments"] != count]
                if missing or wrong:
                    state[current] = False
                    refused[current] = HELD if missing else "a call whose arguments do not match the function"
                    if len(set(missing)) == 1 and not wrong:
                        holds[missing[0]] = holds.get(missing[0], 0) + 1
                    stack.pop()
                    continue
                stack[-1] = (current, pending)
            moved = False
            while pending:
                after = pending[-1]
                if after not in state:
                    stack.append((after, None))
                    moved = True
                    break
                if state[after] == "open":
                    state[current] = False
                    refused[current] = CYCLE
                    break
                if state[after] is False:
                    state[current] = False
                    refused[current] = HELD
                    break
                pending.pop()
            if moved:
                continue
            if state[current] == "open":
                state[current] = True
                order.append(current)
            stack.pop()

    for mark in (roots if roots is not None else sorted(by_mark)):
        if mark in by_mark and mark not in state:
            visit(mark)
    final = []
    needs = {}  # mark -> {parameter: [symbol, internal, unit]} for the function and everything it calls
    for mark in order:
        record = dict(by_mark[mark])
        mine = {parameter: [symbol, internal, record["unit"] if internal else None] for parameter, symbol, internal in record.get("globals_own", [])}
        for symbol, _ in record["calls"]:
            mine.update(needs[settle(record, symbol)])
        needs[mark] = mine
        record["globals"] = [{"name": parameter, "symbol": mine[parameter][0], "unit": mine[parameter][2]} for parameter in sorted(mine)]

        def settled(found, record=record, mine=mine):
            word = found.group(1)
            if word == ":takes":
                return "".join(f"{parameter} : UInt64, " for parameter in sorted(mine))
            if word == ":gives":
                return "".join(" " + parameter for parameter in sorted(mine))
            callee = settle(record, word)
            return by_mark[callee]["name"] + "".join(" " + parameter for parameter in sorted(needs[callee]))

        record["text"] = CALL.sub(settled, record["text"])
        final.append(record)
    return final, refused, holds


def lift_module(text, wanted=None, defect=None):
    """One unit on its own: (final records, refusals by symbol)."""
    lifted, refused = lift_unit(text, 0, defect)
    roots = None if wanted is None else [(0, symbol) for symbol in wanted]
    final, more, _ = assemble(lifted, roots)
    for (_, symbol), cause in more.items():
        refused[symbol] = cause
    for symbol in wanted or []:
        if symbol not in refused and not any(record["symbol"] == symbol for record in final):
            refused[symbol] = "not defined in this text"
    return final, refused


def main():
    """lift.py IR OUT.lex OUT.json [SYMBOL...]: lift the named functions (all, if none is named)."""
    text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    wanted = sys.argv[4:] or None
    lifted, refused = lift_module(text, wanted)
    with open(sys.argv[2], "w", encoding="utf-8", newline=NL) as out:
        out.write(NL.join(record["text"] for record in lifted))
    with open(sys.argv[3], "w", encoding="utf-8", newline=NL) as out:
        json.dump({"lifted": [{key: value for key, value in record.items() if key != "text"} for record in lifted], "refused": refused}, out, indent=1)
    for record in lifted:
        print(f"lifted {record['symbol']}: {record['blocks']} blocks, {record['loops']} loops")
    for symbol, cause in refused.items():
        print(f"refused {symbol}: {cause}")


if __name__ == "__main__":
    main()
