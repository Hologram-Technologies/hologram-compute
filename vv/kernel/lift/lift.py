#!/usr/bin/env python3
"""Lift one function from LLVM's intermediate code to a LexLean model, by machine.

A function goes in by name; out comes either a refusal with named causes, or
  - a LexLean 0.4.6 project whose root is the function as a word over numbers,
  - a Rust entry (the boundary) that reads what the function reads, asks the model, and writes
    what the function writes,
  - the function alone, renamed, as intermediate code, for a side-by-side test on the host.
Nothing is guessed: a construct this file does not know is a refusal that names it.

What is lifted (the first shape, "fixed memory at the arguments"):
  integer arithmetic, bit operations, shifts, comparisons, selections, branches without loops,
  reads and writes at constant offsets from pointer arguments, every read before any write.
What is refused: loops, calls, globals, pointers used as values, memory at a variable offset,
  conditional reads or writes, integers wider than 64 bits, division, and anything unknown.

How a C integer goes through LexLean 0.4.6, which has no wrapping integer of its own: a value
of N bits is a UInt64 that is always below 2^N. Every operation's result is cut back to N bits.
Addition is checked addition and a cut (64-bit addition is done in two 32-bit halves), subtraction
adds the complement and one, `or` is two exclusive-ors and an `and`, a signed comparison flips
the sign bit of both sides, an arithmetic shift fills by a mask when the sign bit is set.

The model is derived from the code it is lifted from. Where that code is the kernel's, the
model, the entry and the intermediate code stay inside the job that made them.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

NL = chr(10)
BS = chr(92)
U = "UInt64"
AX = "[Quot.sound, propext]"

NAME = r'"[^"]+"|[-\w.$]+'


class Refused(Exception):
    pass


def digest(data):
    """The content address of some bytes, as the census writes it: sha256 (the pinned Debian
    archive has no BLAKE3 library, so the census settled on this)."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def normal(line):
    """A line of intermediate code without what changes when nothing did (the census's rule)."""
    line = re.sub(r",? ![\w.]+ !\d+", "", line)
    line = re.sub(r"!\d+", "!", line)
    line = re.sub(r" #\d+", "", line)
    return re.sub(r"@\.str(\.\d+)*", "@.str", line)


def split_top(text):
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
            parts.append(text[start:at].strip())
            start = at + 1
    parts.append(text[start:].strip())
    return [p for p in parts if p != ""]


# ---------------------------------------------------------------------------------------------
# Reading the intermediate code

class Module:
    def __init__(self, text):
        self.lines = text.split(NL)
        self.index = None
        self.types = {}
        self.head = []
        for line in self.lines:
            found = re.match(r"^(%(?:" + NAME + r")) = type (.+)$", line)
            if found:
                self.types[found.group(1)] = found.group(2).strip()
            if line.startswith("target "):
                self.head.append(line)

    def defined(self):
        """Every function this module defines, by name, with the line it starts at."""
        if self.index is None:
            self.index = {}
            for at, line in enumerate(self.lines):
                if line.startswith("define "):
                    found = re.search(r'@(?:"([^"]+)"|([-\w.$]+))\(', line)
                    if found:
                        self.index.setdefault(found.group(1) or found.group(2), at)
        return self.index

    def constants(self):
        """Read-only data whose every element is a plain number: name -> (bits of an element,
        the numbers, the line that defines it). Data that can change is not here."""
        if getattr(self, "tables", None) is None:
            self.tables = {}
            for line in self.lines:
                if not line.startswith("@") or " constant " not in line:
                    continue
                found = re.match(r"^(@(?:" + NAME + r")) = [^=]*?constant (.+)$", line)
                if not found:
                    continue
                name, rest = found.group(1), found.group(2)
                one = re.match(r"^i(\d+) (-?\d+|true|false)(?:,|$)", rest)
                many = re.match(r"^\[(\d+) x i(\d+)\] (.+)$", rest)
                if one:
                    bits, numbers = int(one.group(1)), [literal(one.group(2), int(one.group(1)))]
                elif many:
                    count, bits, said = int(many.group(1)), int(many.group(2)), many.group(3)
                    if said.startswith("zeroinitializer"):
                        numbers = [0] * count
                    elif said.startswith('c"') and bits == 8:
                        text, numbers, at = said[2:said.index('"', 2)], [], 0
                        while at < len(text):
                            if text[at] == BS:
                                numbers.append(int(text[at + 1:at + 3], 16))
                                at += 3
                            else:
                                numbers.append(ord(text[at]))
                                at += 1
                    elif said.startswith("["):
                        inner = said[1:said.index("]")]
                        numbers = [literal(part.split()[-1], bits) for part in inner.split(", ")] if inner.strip() else []
                    else:
                        continue
                    if len(numbers) != count or any(n is None for n in numbers):
                        continue
                else:
                    continue
                if bits in (8, 16, 32, 64):
                    self.tables[name] = (bits, numbers, line)
        return self.tables

    def function(self, name):
        at = self.defined().get(name)
        if at is None:
            return None
        end = at + 1
        while self.lines[end] != "}":
            end += 1
        return self.lines[at], self.lines[at + 1:end]

    # Sizes as x86-64 lays them out.
    def layout(self, kind):
        kind = kind.strip()
        found = re.fullmatch(r"i(\d+)", kind)
        if found:
            size = (int(found.group(1)) + 7) // 8
            power = 1
            while power < size:
                power *= 2
            return power, min(power, 16)
        if kind == "ptr":
            return 8, 8
        found = re.fullmatch(r"\[(\d+) x (.+)\]", kind)
        if found:
            size, align = self.layout(found.group(2))
            return int(found.group(1)) * size, align
        if kind in self.types:
            return self.layout(self.types[kind])
        packed = kind.startswith("<{")
        if kind.startswith("{") or packed:
            inner = kind[2:-2] if packed else kind[1:-1]
            at, most = 0, 1
            for member in split_top(inner):
                size, align = self.layout(member)
                if not packed:
                    at = (at + align - 1) // align * align
                    most = max(most, align)
                at += size
            return ((at + most - 1) // most * most, most) if not packed else (at, 1)
        raise Refused("type:" + kind.split(" ")[0][:40])

    def member(self, kind, index):
        """The offset and the type of one member of an array or a structure."""
        kind = kind.strip()
        if kind in self.types:
            kind = self.types[kind]
        found = re.fullmatch(r"\[(\d+) x (.+)\]", kind)
        if found:
            return index * self.layout(found.group(2))[0], found.group(2)
        packed = kind.startswith("<{")
        if kind.startswith("{") or packed:
            inner = kind[2:-2] if packed else kind[1:-1]
            at = 0
            for count, part in enumerate(split_top(inner)):
                size, align = self.layout(part)
                if not packed:
                    at = (at + align - 1) // align * align
                if count == index:
                    return at, part
                at += size
        raise Refused("type:member")


def clean(line):
    line = line.split(" ; ")[0] if " ; " in line else line
    line = re.sub(r",? ![\w.]+ !\d+", "", line)
    line = re.sub(r" #\d+", "", line)
    return line.strip()


BINARY = re.compile(r"^(add|sub|mul|and|or|xor|shl|lshr|ashr|udiv|urem|sdiv|srem)((?: nuw| nsw| exact| disjoint)*) i(\d+) (.+)$")
ICMP = re.compile(r"^icmp (?:samesign )?(\w+) (i\d+|ptr) (.+)$")
CAST = re.compile(r"^(zext|sext|trunc)((?: nneg| nuw| nsw)*) i(\d+) (\S+) to i(\d+)$")
LOAD = re.compile(r"^load i(\d+), ptr (\S+?)(?:, align \d+)?$")
STORE = re.compile(r"^store i(\d+) (\S+), ptr (\S+?)(?:, align \d+)?$")
GEP = re.compile(r"^getelementptr (?:inbounds |nuw |nusw )*(.+)$")
PHI = re.compile(r"^phi i(\d+) (.+)$")
CALL = re.compile(r"^(?:tail |musttail |notail )?call (.*?)@(" + NAME + r")\((.*)\)$")


class Function:
    """One function, read; every cause that stops it is collected, not only the first."""

    def __init__(self, module, name):
        self.module = module
        self.name = name
        found = module.function(name)
        if not found:
            raise Refused("not-emitted")
        self.head, self.body = found
        self.key = digest(NL.join([normal(self.head)] + [normal(row) for row in self.body]).encode())
        # The same code under another name: the address of the body with the function's own
        # name taken out of its first line. Functions that share it share one model.
        nameless = normal(self.head).replace("@" + name + "(", "@(").replace('@"' + name + '"(', "@(")
        self.body_key = digest(NL.join([nameless] + [normal(row) for row in self.body]).encode())
        self.causes = {}
        self.read()

    def stop(self, cause):
        self.causes[cause] = self.causes.get(cause, 0) + 1

    def read(self):
        head = clean(self.head)
        found = re.match(r"^define (.*?)@(?:" + NAME + r")\((.*)\)[^)]*\{$", head)
        if not found:
            raise Refused("head")
        self.result = found.group(1).split()[-1] if found.group(1).split() else "void"
        self.params = []
        for at, part in enumerate(split_top(found.group(2))):
            words = part.split()
            if words[0] == "...":
                self.stop("variadic")
                continue
            name = words[-1] if words[-1].startswith("%") else "%" + str(at)
            self.params.append({"type": words[0], "name": name, "signed": "signext" in words})
        if self.result not in ("void",) and not re.fullmatch(r"i\d+", self.result):
            self.stop("returns:" + self.result)
        # Blocks. The first has no label line; its label is the number after the parameters.
        self.blocks = {}
        self.order = []
        label = None
        for raw in self.body:
            line = clean(raw)
            if not line or line.startswith("#dbg") or line.startswith(";"):
                continue
            found = re.match(r"^(" + NAME + r"):", line)
            if found and not raw.startswith(" "):
                label = found.group(1)
                self.blocks[label] = []
                self.order.append(label)
                continue
            if label is None:
                label = "%entry"
                self.blocks[label] = []
                self.order.append(label)
            self.blocks[label].append(line)
        self.entry = self.order[0]
        self.lower_switches()

    def lower_switches(self, most=32):
        """A switch, as the chain of tests it stands for: one test a case, the first in the
        switch's own block, the rest in blocks made here. A join that named the switch's block
        names instead each block that now jumps to it. More than `most` cases are left alone,
        and the switch is refused where it is read."""
        made = 0
        for label in list(self.order):
            lines = self.blocks[label]
            at = next((i for i, line in enumerate(lines) if line.startswith("switch ")), None)
            if at is None:
                continue
            said = " ".join(lines[at:])
            found = re.match(r"^switch i(\d+) (\S+), label %(" + NAME + r") \[(.*)\]$", said)
            if not found:
                continue
            width, value, otherwise = found.group(1), found.group(2), self.target(found.group(3))
            listed = re.findall(r"i\d+ (-?\d+), label %(" + NAME + r")", found.group(4))
            if len(listed) > most or len(re.findall(r"label %", found.group(4))) != len(listed):
                continue
            cases = [(number, self.target(to)) for number, to in listed if self.target(to) != otherwise]
            tag = "lift.sw%d" % made
            made += 1
            homes = [label] + ["%s.b%d" % (tag, count) for count in range(1, len(cases))]
            enters = {}
            place = self.order.index(label)
            for count, (number, to) in enumerate(cases):
                after = homes[count + 1] if count + 1 < len(cases) else otherwise
                text = ["%%%s.c%d = icmp eq i%s %s, %s" % (tag, count, width, value, number),
                        "br i1 %%%s.c%d, label %%%s, label %%%s" % (tag, count, to, after)]
                if count == 0:
                    self.blocks[label] = lines[:at] + text
                else:
                    self.blocks[homes[count]] = text
                    self.order.insert(place + count, homes[count])
                enters.setdefault(to, []).append(homes[count])
            if not cases:
                self.blocks[label] = lines[:at] + ["br label %%%s" % otherwise]
            enters.setdefault(otherwise, []).append(homes[max(0, len(cases) - 1)])

            for to, froms in enters.items():
                def again(match, froms=froms):
                    if self.target(match.group(2)) != label:
                        return match.group(0)
                    return ", ".join("[ %s, %%%s ]" % (match.group(1), home.lstrip("%")) for home in froms)

                self.blocks[to] = [re.sub(r"\[ (\S+), %(" + NAME + r") \]", again, line) if " = phi " in line else line
                                   for line in self.blocks[to]]

    def target(self, label):
        """A label as a branch names it; the first block is named by a number nothing defines."""
        label = label.lstrip("%")
        return label if label in self.blocks else self.entry


def literal(text, width):
    if text == "true":
        return 1
    if text == "false":
        return 0
    if re.fullmatch(r"-?\d+", text):
        return int(text) % (1 << width)
    return None


# ---------------------------------------------------------------------------------------------
# The model's text

def C(value):
    return "(%d : UInt64)" % value


def A(value):
    return "(%d : UInt32)" % value


def xor(x, y):
    return "(prim bit_xor %s %s : UInt64)" % (x, y)


def band(x, y):
    return "(prim bit_and %s %s : UInt64)" % (x, y)


def ones(width):
    return (1 << width) - 1


def cut(x, width):
    return x if width >= 64 else band(x, C(ones(width)))


def define(name, params, body, production=False):
    text = ("definition{" + NL + "  name: %s," % name + NL + "  parameters: [%s]," % ", ".join(params) + NL
            + "  result: %s," % U + NL + "  body: %s," % body + NL + "  axioms: " + AX + "," + NL + "  executable: true")
    if production:
        text += "," + NL + "  production: {effects: [], targets: [rust-core]}"
    return text + NL + "}" + NL


def unwrap(option, otherwise):
    return ("(match %s" % option + NL + "    | Option.none => %s" % otherwise + NL
            + "    | Option.some found => found)")


class Helpers:
    """The words every lifted model may use. One is written into a model only if it is used."""

    def __init__(self):
        self.used = []

    def need(self, name):
        if name not in self.used:
            for other in self.DEPENDS.get(name.rstrip("0123456789") if name not in self.DEPENDS else name, []):
                self.need(other)
            self.used.append(name)
        return name

    DEPENDS = {
        "right": [], "left": [], "sum": [], "orr": [],
        "add": ["sum"], "add64": ["sum", "right", "left"], "mul": [],
        "ashr": ["right"], "sext": [], "fsh": ["left", "right"],
        "umin": [], "umax": [], "lshrv": ["right"], "shlv": ["left"],
        "bswap16": ["left", "right"], "bswap32": ["left", "right"], "bswap64": ["left", "right"],
    }

    def text(self, name):
        x, y = "x : UInt64", "y : UInt64"
        if name == "right":
            return define("right", ["value : UInt64", "amount : UInt32"], unwrap("(prim shift_right value amount : (Option UInt64))", "value"))
        if name == "left":
            return define("left", ["value : UInt64", "amount : UInt32"], unwrap("(prim shift_left value amount : (Option UInt64))", "value"))
        if name == "sum":
            return define("sum", [x, y], unwrap("(prim checked_add x y : (Option UInt64))", "x"))
        if name == "orr":
            return define("orr", [x, y], xor(xor("x", "y"), band("x", "y")))
        if re.fullmatch(r"add\d+", name) and name != "add64":
            return define(name, [x, y], cut("(sum x y)", int(name[3:])))
        if name == "add64":
            low = lambda v: band(v, C(ones(32)))
            lows = "(sum %s %s)" % (low("x"), low("y"))
            highs = "(sum (sum (right x %s) (right y %s)) (right %s %s))" % (A(32), A(32), lows, A(32))
            return define("add64", [x, y], xor("(left %s %s)" % (low(highs), A(32)), low(lows)))
        if re.fullmatch(r"mul\d+", name):
            return define(name, [x, y], cut(unwrap("(prim checked_multiply x y : (Option UInt64))", "x"), int(name[3:])))
        if name == "ashr":
            # x shifted right by `by`; where its sign bit is set the vacated bits are filled.
            return define("ashr", [x, "by : UInt32", "sign : UInt64", "fill : UInt64"],
                          "(if (prim equal %s %s : Bool) then (right x by) else %s)" % (band("x", "sign"), C(0), xor("(right x by)", "fill")))
        if name == "sext":
            return define("sext", [x, "sign : UInt64", "fill : UInt64"],
                          "(if (prim equal %s %s : Bool) then x else %s)" % (band("x", "sign"), C(0), xor("x", "fill")))
        if name == "fsh":
            # Two words end to end, shifted left by `by`; `rest` is the width less `by`.
            return define("fsh", [x, y, "by : UInt32", "rest : UInt32", "keep : UInt64"],
                          xor("(left %s by)" % band("x", "keep"), "(right y rest)"))
        if name == "umin":
            return define("umin", [x, y], "(if (prim less_than x y : Bool) then x else y)")
        if name == "umax":
            return define("umax", [x, y], "(if (prim less_than x y : Bool) then y else x)")
        found = re.fullmatch(r"lshrv(\d+)", name)
        if found:
            step = int(found.group(1))
            inner = "(if (prim equal %s %s : Bool) then x else (right x %s))" % (band("y", C(step)), C(0), A(step))
            return define(name, [x, y], inner if step == 1 else "(lshrv%d %s y)" % (step // 2, inner))
        found = re.fullmatch(r"shlv(\d+)w(\d+)", name)
        if found:
            step, width = int(found.group(1)), int(found.group(2))
            moved = C(0) if step >= width else "(left %s %s)" % (band("x", C(ones(width - step))), A(step))
            inner = "(if (prim equal %s %s : Bool) then x else %s)" % (band("y", C(step)), C(0), moved)
            return define(name, [x, y], inner if step == 1 else "(shlv%dw%d %s y)" % (step // 2, width, inner))
        found = re.fullmatch(r"bswap(\d+)", name)
        if found:
            width = int(found.group(1))
            count = width // 8
            body = None
            for at in range(count):
                byte = band("(right x %s)" % A(8 * at) if at else "x", C(255))
                placed = "(left %s %s)" % (byte, A(8 * (count - 1 - at))) if count - 1 - at else byte
                body = placed if body is None else xor(body, placed)
            return define(name, [x], body)
        raise AssertionError(name)

    def all(self):
        return [self.text(name) for name in self.used]


# ---------------------------------------------------------------------------------------------
# The lift

class Lift:
    def __init__(self, function):
        self.f = function
        self.m = function.module
        self.h = Helpers()
        self.width = {}        # value -> bits
        self.pointer = {}      # value -> (parameter, offset)
        self.inputs = []       # (name, kind, parameter, offset, width) in the root's order
        self.input_of = {}     # value -> input's name
        self.canon = {}        # a second read of a place -> the first read of it
        self.stores = []       # (block, parameter, offset, width, operand)
        self.items = {}        # block -> [(value or None, line)]
        self.phis = {}         # block -> [(value, width, {from: operand})]
        self.ends = {}         # block -> ("br", target) | ("if", cond, a, b) | ("ret", operand or None)
        self.table = {}        # value -> (table, fixed element, the index's text or None, the index's bits)
        self.scan()

    def stop(self, cause):
        self.f.stop(cause)

    # ---- reading every instruction once, collecting what stops the lift
    def scan(self):
        f = self.f
        for at, param in enumerate(f.params):
            if param["type"] == "ptr":
                self.pointer[param["name"]] = (at, 0)
            elif re.fullmatch(r"i\d+", param["type"]):
                width = int(param["type"][1:])
                if width > 64:
                    self.stop("wide-integer")
                self.width[param["name"]] = width
                self.inputs.append(("a%d" % at, "scalar", at, 0, width))
                self.input_of[param["name"]] = "a%d" % at
            else:
                self.stop("parameter:" + param["type"].split(" ")[0][:30])
        loads = {}
        for label in f.order:
            self.items[label], self.phis[label] = [], []
            for line in f.blocks[label]:
                value, rest = None, line
                found = re.match(r"^(%(?:" + NAME + r")) = (.*)$", line)
                if found:
                    value, rest = found.group(1), found.group(2)
                try:
                    self.one(label, value, rest, loads)
                except Refused as why:
                    self.stop(str(why))
            if label not in self.ends:
                self.stop("no-terminator")
        for (param, offset, width), name in sorted(loads.items()):
            self.inputs.append((name, "load", param, offset, width))

    def one(self, label, value, rest, loads):
        found = PHI.match(rest)
        if found:
            width = int(found.group(1))
            self.width[value] = width
            incoming = {}
            for item in re.findall(r"\[ (\S+), %(" + NAME + r") \]", found.group(2)):
                incoming[self.f.target(item[1])] = item[0]
            self.phis[label].append((value, width, incoming))
            return
        found = LOAD.match(rest)
        if found:
            width, where = int(found.group(1)), found.group(2)
            if where in self.m.constants() and where not in self.table:
                self.table[where] = (where, 0, None, 0)
            if where in self.table:
                # Read-only data: its numbers are part of the function, not an input to it.
                name, fixed, index, bits = self.table[where]
                if self.m.constants()[name][0] != width:
                    raise Refused("global")
                if index is None and fixed >= len(self.m.constants()[name][1]):
                    raise Refused("global")
                self.width[value] = width
                # The index is named twice so that it is a stage of its own, not written out a case at a time.
                self.items[label].append(("table", value, [name, fixed, bits] + ([index, index] if index else [])))
                return
            if where not in self.pointer:
                raise Refused("global" if where.startswith("@") else "pointer-read:untracked")
            if width > 64:
                raise Refused("wide-integer")
            param, offset = self.pointer[where]
            name = "m%do%dw%d" % (param, offset, width)
            if (param, offset, width) in loads:
                self.canon[value] = self.first_read[(param, offset, width)]
            else:
                self.first_read = getattr(self, "first_read", {})
                self.first_read[(param, offset, width)] = value
            loads[(param, offset, width)] = name
            self.width[value] = width
            self.input_of[value] = name
            self.items[label].append(("load", value, (param, offset, width)))
            return
        found = STORE.match(rest)
        if found:
            width, operand, where = int(found.group(1)), found.group(2), found.group(3)
            if where not in self.pointer:
                raise Refused("global" if where.startswith("@") else "pointer-write:untracked")
            if width > 64:
                raise Refused("wide-integer")
            param, offset = self.pointer[where]
            self.stores.append((label, param, offset, width, operand))
            self.items[label].append(("store", None, (param, offset, width)))
            return
        found = GEP.match(rest)
        if found:
            parts = split_top(found.group(1))
            base = parts[1].split()[-1]
            if base in self.m.constants():
                # An element of read-only data: the whole table by a variable index, or one
                # element by a fixed one. Anything else about a global stays refused.
                bits, numbers, _ = self.m.constants()[base]
                kind, indices = parts[0].strip(), [part.split() for part in parts[2:]]
                whole = re.fullmatch(r"\[(\d+) x i(\d+)\]", kind)
                if whole and int(whole.group(2)) == bits and len(indices) == 2 and indices[0][-1] == "0":
                    index = indices[1]
                elif kind == "i%d" % bits and len(indices) == 1:
                    index = indices[0]
                else:
                    raise Refused("global")
                if re.fullmatch(r"\d+", index[-1]):
                    self.table[value] = (base, int(index[-1]), None, 0)
                elif index[-1].startswith("%") and re.fullmatch(r"i\d+", index[0]) and int(index[0][1:]) <= 64:
                    if len(numbers) > 64:
                        raise Refused("global:large-table")
                    self.table[value] = (base, 0, index[-1], int(index[0][1:]))
                else:
                    raise Refused("global")
                return
            if base not in self.pointer:
                raise Refused("global" if base.startswith("@") else "pointer:untracked")
            param, offset = self.pointer[base]
            kind = parts[0]
            for count, part in enumerate(parts[2:]):
                index = part.split()[-1]
                if not re.fullmatch(r"-?\d+", index):
                    raise Refused("variable-offset")
                if count == 0:
                    offset += int(index) * self.m.layout(kind)[0]
                else:
                    more, kind = self.m.member(kind, int(index))
                    offset += more
            if offset < 0:
                raise Refused("negative-offset")
            self.pointer[value] = (param, offset)
            return
        if rest.startswith("br "):
            found = re.fullmatch(r"br label %(" + NAME + r")", rest)
            if found:
                self.ends[label] = ("br", self.f.target(found.group(1)))
                return
            found = re.fullmatch(r"br i1 (\S+), label %(" + NAME + r"), label %(" + NAME + r")", rest)
            if found:
                self.ends[label] = ("if", found.group(1), self.f.target(found.group(2)), self.f.target(found.group(3)))
                return
            raise Refused("branch")
        if rest == "ret void":
            self.ends[label] = ("ret", None)
            return
        found = re.fullmatch(r"ret i(\d+) (\S+)", rest)
        if found:
            self.ends[label] = ("ret", found.group(2))
            return
        if rest.startswith("ret "):
            self.ends[label] = ("ret", None)
            raise Refused("returns:" + rest.split()[1])
        if rest == "unreachable":
            self.ends[label] = ("ret", None)
            raise Refused("unreachable")
        if rest.startswith("switch "):
            self.ends[label] = ("ret", None)
            raise Refused("switch")
        found = CALL.match(rest)
        if found:
            callee = found.group(2).strip('"')
            if callee.startswith("llvm.dbg.") or callee.startswith("llvm.lifetime.") or callee.startswith("llvm.experimental.noalias"):
                return
            kind = re.match(r"llvm\.(fshl|fshr|bswap|umin|umax|smin|smax)\.i(\d+)$", callee)
            if not kind:
                raise Refused(("intrinsic:" + callee.split(".")[1]) if callee.startswith("llvm.") else "call")
            self.width[value] = int(kind.group(2))
            if int(kind.group(2)) > 64:
                raise Refused("wide-integer")
            arguments = [part.split()[-1] for part in split_top(found.group(3))]
            self.items[label].append((kind.group(1), value, arguments))
            return
        found = BINARY.match(rest)
        if found:
            op, width = found.group(1), int(found.group(3))
            self.width[value] = width
            if width > 64:
                raise Refused("wide-integer")
            if op in ("udiv", "urem", "sdiv", "srem"):
                raise Refused("division")
            if op == "mul" and width > 32:
                raise Refused("wide-multiply")
            self.items[label].append((op, value, split_top(found.group(4))))
            return
        found = ICMP.match(rest)
        if found:
            self.width[value] = 1
            if found.group(2) == "ptr":
                raise Refused("pointer-compare")
            width = int(found.group(2)[1:])
            if width > 64:
                raise Refused("wide-integer")
            self.items[label].append(("icmp", value, [found.group(1), width] + split_top(found.group(3))))
            return
        found = CAST.match(rest)
        if found:
            source, width = int(found.group(3)), int(found.group(5))
            self.width[value] = width
            if width > 64 or source > 64:
                raise Refused("wide-integer")
            self.items[label].append((found.group(1), value, [source, found.group(4)]))
            return
        found = re.fullmatch(r"select i1 (.+)", rest)
        if found:
            parts = split_top(found.group(1))
            kind = parts[1].split()[0]
            if not re.fullmatch(r"i\d+", kind):
                raise Refused("pointer-select" if kind == "ptr" else "select:" + kind[:20])
            self.width[value] = int(kind[1:])
            if int(kind[1:]) > 64:
                raise Refused("wide-integer")
            self.items[label].append(("select", value, [parts[0], parts[1].split()[-1], parts[2].split()[-1]]))
            return
        found = re.fullmatch(r"freeze i(\d+) (\S+)", rest)
        if found:
            self.width[value] = int(found.group(1))
            self.items[label].append(("copy", value, [found.group(2)]))
            return
        opcode = rest.split()[0]
        if opcode in ("load", "store"):
            raise Refused("memory:" + (rest.split()[1].rstrip(",") if len(rest.split()) > 1 else "other"))
        if opcode in ("alloca",):
            raise Refused("stack")
        if opcode in ("atomicrmw", "cmpxchg", "fence"):
            raise Refused("atomic")
        if opcode in ("ptrtoint", "inttoptr"):
            raise Refused("pointer-as-number")
        raise Refused("instruction:" + opcode)

    # ---- the shape of the whole
    def successors(self, label):
        end = self.ends.get(label, ("ret", None))
        return [end[1]] if end[0] == "br" else ([end[2], end[3]] if end[0] == "if" else [])

    def check(self):
        f = self.f
        # No loops.
        state = {}

        def walk(label):
            state[label] = 1
            for following in self.successors(label):
                if state.get(following) == 1:
                    return True
                if following not in state and walk(following):
                    return True
            state[label] = 2
            return False

        if walk(f.entry):
            self.stop("loop")
            return
        self.reach = [label for label in f.order if label in state]
        rets = [label for label in self.reach if self.ends[label][0] == "ret"]
        if not rets:
            self.stop("no-return")
            return

        def reaches(start, without):
            seen, todo = set(), [start]
            while todo:
                label = todo.pop()
                if label in seen or label == without:
                    continue
                seen.add(label)
                todo.extend(self.successors(label))
            return seen

        always = {label for label in self.reach if label == f.entry or not any(r in reaches(f.entry, label) for r in rets)}
        forward = {label: reaches(label, None) for label in self.reach}
        writers = sorted({label for label, _, _, _, _ in self.stores})
        made = {value: (kind, arguments) for label in self.reach for kind, value, arguments in self.items[label] if value}
        joins = {value: (width, incoming) for label in self.reach for value, width, incoming in self.phis[label]}

        def most(text, width, depth=0):
            """The largest number a value can be, read from how it is made; its width's largest where that says nothing."""
            number = literal(text, width)
            if number is not None:
                return number
            if depth > 12:
                return ones(width)
            if text in joins:
                return max([most(t, joins[text][0], depth + 1) for t in joins[text][1].values()] or [ones(width)])
            kind, arguments = made.get(text, (None, None))
            if kind == "and":
                return min(most(arguments[0], width, depth + 1), most(arguments[1], width, depth + 1))
            if kind == "zext":
                return most(arguments[1], arguments[0], depth + 1)
            if kind == "trunc":
                return min(most(arguments[1], arguments[0], depth + 1), ones(width))
            if kind == "lshr" and literal(arguments[1], width) is not None:
                return most(arguments[0], width, depth + 1) >> min(literal(arguments[1], width), width)
            if kind == "select":
                return max(most(arguments[1], width, depth + 1), most(arguments[2], width, depth + 1))
            if kind == "copy":
                return most(arguments[0], width, depth + 1)
            return ones(width)

        for label in self.reach:
            kinds = [kind for kind, _, _ in self.items[label]]
            for kind, _, arguments in self.items[label]:
                # A table by a variable index: the index is shown to stay inside it, or the read
                # is behind a test (taken as the function's own guard: that is not shown here, and
                # an input past the end is outside what the model claims).
                if kind == "table" and len(arguments) == 5 and label in always:
                    if most(arguments[3], arguments[2]) >= len(self.m.constants()[arguments[0]][1]):
                        self.stop("global:index-unbounded")
            if "load" in kinds:
                if label not in always:
                    self.stop("conditional-read")
                # The entry reads everything first and writes last, so a read must not come after
                # a write that could have changed what it reads: a write through another pointer
                # (it may be the same memory) or to bytes the read covers.
                before = [place for w in writers if w != label and label in forward[w]
                          for kind, _, place in self.items[w] if kind == "store"]
                for kind, _, place in self.items[label]:
                    if kind == "store":
                        before.append(place)
                    elif kind == "load":
                        for written in before:
                            if written[0] != place[0] or (written[1] < place[1] + place[2] // 8 and place[1] < written[1] + written[2] // 8):
                                self.stop("read-after-write")
            if "store" in kinds and label not in always:
                self.stop("conditional-write")
        # The last write to a place is the one that stands. Places written must not overlap.
        final = {}
        for label in self.reach:
            for where, param, offset, width, operand in self.stores:
                if where == label:
                    final[(param, offset, width)] = operand
        places = sorted(final)
        for one, other in zip(places, places[1:]):
            if one[0] == other[0] and one[1] + one[2] // 8 > other[1]:
                self.stop("overlapping-writes")
        for param, offset, width in places:
            if width % 8:
                self.stop("odd-width-write")
        for _, _, _, offset, width in [i for i in self.inputs if i[1] == "load"]:
            if width % 8:
                self.stop("odd-width-read")
        self.outputs = []
        if f.result != "void":
            self.outputs.append(("ret", None, None, int(f.result[1:]), None))
        for param, offset, width in places:
            self.outputs.append(("store", param, offset, width, final[(param, offset, width)]))
        if not self.outputs:
            self.stop("no-effect")
        if len(self.inputs) > 60:
            self.stop("too-many-inputs")
        self.rets = rets

    # ---- operands and expressions
    def var(self, value):
        if value in self.input_of:
            return self.input_of[value]
        return "v" + re.sub(r"\W", "x", value.lstrip("%"))

    def operand(self, text, width):
        number = literal(text, width)
        if number is not None:
            return C(number)
        if text in ("undef", "poison"):
            raise Refused("undefined-value")
        if not text.startswith("%"):
            raise Refused("constant-expression" if not text.startswith("@") else "global")
        if text in self.pointer:
            raise Refused("pointer-as-value")
        if text not in self.width:
            raise Refused("unknown-value")
        text = self.canon.get(text, text)
        self.uses.add(text)
        return self.inline.get(text, self.var(text))

    def condition(self, text):
        """A one-bit value as a truth."""
        if text in self.truth:
            self.uses.add(text)
            for used in self.truth_uses[text]:
                self.uses.add(used)
            return self.truth[text]
        return "(prim equal %s %s : Bool)" % (self.operand(text, 1), C(1))

    def expression(self, kind, value, arguments):
        h = self.h
        width = self.width[value]
        if kind in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr"):
            x = self.operand(arguments[0], width)
            amount = literal(arguments[1], width)
            if kind in ("shl", "lshr", "ashr") and amount is not None:
                if amount >= width:
                    return C(0)
                if amount == 0:
                    return x
                if kind == "shl":
                    return "(%s %s %s)" % (h.need("left"), band(x, C(ones(width - amount))), A(amount))
                if kind == "lshr":
                    return "(%s %s %s)" % (h.need("right"), x, A(amount))
                return "(%s %s %s %s %s)" % (h.need("ashr"), x, A(amount), C(1 << (width - 1)), C(ones(width) ^ ones(width - amount)))
            y = self.operand(arguments[1], width)
            if kind == "shl":
                top = 1
                while top * 2 < width:
                    top *= 2
                for step in [s for s in (1, 2, 4, 8, 16, 32) if s <= top]:
                    h.need("left")
                    h.used.append("shlv%dw%d" % (step, width)) if "shlv%dw%d" % (step, width) not in h.used else None
                return "(shlv%dw%d %s %s)" % (top, width, x, y)
            if kind == "lshr":
                top = 1
                while top * 2 < width:
                    top *= 2
                for step in [s for s in (1, 2, 4, 8, 16, 32) if s <= top]:
                    h.need("right")
                    h.used.append("lshrv%d" % step) if "lshrv%d" % step not in h.used else None
                return "(lshrv%d %s %s)" % (top, x, y)
            if kind == "ashr":
                raise Refused("variable-arithmetic-shift")
            if kind == "and":
                return band(x, y)
            if kind == "xor":
                return xor(x, y)
            if kind == "or":
                return "(prim bit_or %s %s : UInt64)" % (x, y)
            adder = "add64" if width == 64 else "add%d" % width
            if adder not in h.used:
                for other in (["sum", "right", "left"] if width == 64 else ["sum"]):
                    h.need(other)
                h.used.append(adder)
            if kind == "add":
                return "(%s %s %s)" % (adder, x, y)
            if kind == "sub":
                return "(%s %s (%s %s %s))" % (adder, x, adder, xor(y, C(ones(width))), C(1))
            if "mul%d" % width not in h.used:
                h.used.append("mul%d" % width)
            return "(mul%d %s %s)" % (width, x, y)
        if kind == "icmp":
            how, wide, left, right = arguments
            signed = how in ("slt", "sle", "sgt", "sge")
            flip = (lambda t: xor(t, C(1 << (wide - 1)))) if signed else (lambda t: t)

            def side(text):
                number = literal(text, wide)
                if number is not None and signed:
                    return C(number ^ (1 << (wide - 1)))
                return flip(self.operand(text, wide))

            x, y = side(left), side(right)
            how = how[1:] if signed else how
            how = {"lt": "ult", "le": "ule", "gt": "ugt", "ge": "uge"}.get(how, how)
            test, yes = {
                "eq": ("(prim equal %s %s : Bool)" % (x, y), True),
                "ne": ("(prim equal %s %s : Bool)" % (x, y), False),
                "ult": ("(prim less_than %s %s : Bool)" % (x, y), True),
                "uge": ("(prim less_than %s %s : Bool)" % (x, y), False),
                "ugt": ("(prim less_than %s %s : Bool)" % (y, x), True),
                "ule": ("(prim less_than %s %s : Bool)" % (y, x), False),
            }[how]
            self.last_test = (test, yes)
            return "(if %s then %s else %s)" % (test, C(1 if yes else 0), C(0 if yes else 1))
        if kind in ("zext", "trunc"):
            source, text = arguments
            return self.operand(text, source) if kind == "zext" else cut(self.operand(text, source), width)
        if kind == "sext":
            source, text = arguments
            return "(%s %s %s %s)" % (h.need("sext"), self.operand(text, source), C(1 << (source - 1)), C(ones(width) ^ ones(source)))
        if kind == "select":
            return "(if %s then %s else %s)" % (self.condition(arguments[0]), self.operand(arguments[1], width), self.operand(arguments[2], width))
        if kind == "copy":
            return self.operand(arguments[0], width)
        if kind == "table":
            # The element the index names. An index past the end names nothing the function may
            # read; the model says zero there, and that input is outside what it claims.
            numbers = self.m.constants()[arguments[0]][1]
            if len(arguments) == 3:
                return C(numbers[arguments[1]])
            index = self.operand(arguments[3], arguments[2])
            text = C(0)
            for at in range(len(numbers) - 1, -1, -1):
                text = "(if (prim equal %s %s : Bool) then %s else %s)" % (index, C(at), C(numbers[at]), text)
            return text
        if kind in ("fshl", "fshr"):
            amount = literal(arguments[2], width)
            if amount is None:
                raise Refused("variable-rotate")
            amount %= width
            if kind == "fshr":
                amount = (width - amount) % width
            x, y = self.operand(arguments[0], width), self.operand(arguments[1], width)
            if amount == 0:
                return x if kind == "fshl" else y
            h.need("left"), h.need("right")
            return "(%s %s %s %s %s %s)" % (h.need("fsh"), x, y, A(amount), A(width - amount), C(ones(width - amount)))
        if kind == "bswap":
            h.need("left"), h.need("right")
            name = "bswap%d" % width
            if name not in h.used:
                h.used.append(name)
            return "(%s %s)" % (name, self.operand(arguments[0], width))
        if kind in ("umin", "umax"):
            return "(%s %s %s)" % (h.need(kind), self.operand(arguments[0], width), self.operand(arguments[1], width))
        if kind in ("smin", "smax"):
            sign = C(1 << (width - 1))
            return xor("(%s %s %s)" % (h.need("u" + kind[1:]), xor(self.operand(arguments[0], width), sign), xor(self.operand(arguments[1], width), sign)), sign)
        raise Refused("instruction:" + kind)

    # ---- the model
    def build(self):
        f = self.f
        # How often each value is used, and where; a value used once, later in its own block,
        # is written where it is used and not given a stage of its own.
        count, home = {}, {}
        for label in self.reach:
            for kind, value, arguments in self.items[label]:
                home[value] = label
                for text in [a for a in (arguments or []) if isinstance(a, str) and a.startswith("%")]:
                    count[text] = count.get(text, 0) + 1
            end = self.ends[label]
            for text in ([end[1]] if end[0] in ("if",) or (end[0] == "ret" and end[1]) else []):
                count[text] = count.get(text, 0) + 1
        for label in self.reach:
            for _, _, incoming in self.phis[label]:
                for text in incoming.values():
                    count[text] = count.get(text, 0) + 2  # a value passed along an edge is kept
        for _, _, _, _, operand in self.stores:
            count[operand] = count.get(operand, 0) + 2
        for label in self.rets:
            if self.ends[label][1]:
                count[self.ends[label][1]] = count.get(self.ends[label][1], 0) + 1

        self.inline, self.truth, self.truth_uses = {}, {}, {}
        bound = {}      # block -> [(value, expression, uses)]
        end_uses = {}   # block -> values the terminator's own text uses
        end_text = {}
        for label in self.reach:
            bound[label] = []
            for kind, value, arguments in self.items[label]:
                if kind in ("load", "store"):
                    continue
                self.uses = set()
                self.last_test = None
                try:
                    text = self.expression(kind, value, arguments)
                except Refused as why:
                    self.stop(str(why))
                    text = C(0)
                uses = set(self.uses)
                if count.get(value, 0) == 1 and len(text) < 900:
                    self.inline[value] = text
                    self.inline_uses = getattr(self, "inline_uses", {})
                    self.inline_uses[value] = uses
                    if kind == "icmp" and self.last_test:
                        test, yes = self.last_test
                        self.truth[value] = test if yes else "(prim equal %s %s : Bool)" % (text, C(1))
                        self.truth_uses[value] = uses
                else:
                    bound[label].append((value, text, uses))
        self.inline_uses = getattr(self, "inline_uses", {})

        def closure(uses):
            """The stage values a text needs: through every value written in place."""
            out, todo = set(), list(uses)
            while todo:
                value = todo.pop()
                if value in self.inline:
                    todo.extend(self.inline_uses.get(value, ()))
                elif value not in self.input_of or True:
                    out.add(value)
            return out

        # What each block needs on entry.
        outs = [o[4] for o in self.outputs if o[0] == "store"]
        need_end = {}
        for label in self.reach:
            end = self.ends[label]
            self.uses = set()
            try:
                if end[0] == "if":
                    end_text[label] = self.condition(end[1])
                elif end[0] == "ret":
                    parts = []
                    for which, _, _, width, operand in self.outputs:
                        text = end[1] if which == "ret" else operand
                        parts.append((self.operand(text, width), width))
                    end_text[label] = parts
            except Refused as why:
                self.stop(str(why))
                end_text[label] = C(0) if end[0] == "if" else [(C(0), 1)]
            need_end[label] = closure(self.uses)
        if self.f.causes:
            return None
        live_in = {label: set() for label in self.reach}
        defined = {label: {value for value, _, _ in bound[label]} | {value for value, _, _ in self.phis[label]} for label in self.reach}
        edge_need = {}
        changed = True
        while changed:
            changed = False
            for label in reversed(self.reach):
                need = set(need_end[label])
                for following in self.successors(label):
                    need |= live_in[following] - {value for value, _, _ in self.phis[following]}
                    for value, width, incoming in self.phis[following]:
                        text = incoming.get(label)
                        if text is None:
                            self.stop("phi-edge")
                            continue
                        self.uses = set()
                        try:
                            self.operand(text, width)
                        except Refused as why:
                            self.stop(str(why))
                        need |= closure(self.uses)
                for value, text, uses in reversed(bound[label]):
                    need.discard(value)
                    need |= closure(uses)
                need |= {value for value, _, _ in self.phis[label]}
                if need != live_in[label]:
                    live_in[label] = need
                    changed = True
        if self.f.causes:
            return None

        def ordered(values):
            return sorted(values, key=lambda v: (0, self.var(v)) if v in self.input_of else (1, self.var(v)))

        definitions = []
        stage = lambda label, at: "b%ss%d" % (re.sub(r"\W", "x", label), at)
        params_of = {}
        for label in self.reach:
            # The values alive before each stage of this block, last stage first.
            need = set(need_end[label])
            for following in self.successors(label):
                need |= live_in[following] - {value for value, _, _ in self.phis[following]}
                for value, width, incoming in self.phis[following]:
                    self.uses = set()
                    self.operand(incoming[label], width)
                    need |= closure(self.uses)
            alive = [set(need)]
            for value, text, uses in reversed(bound[label]):
                need = (need - {value}) | closure(uses)
                alive.append(set(need))
            alive.reverse()
            params_of[label] = [ordered(a) for a in alive]
        params_of_entry = {label: params_of[label][0] for label in self.reach}

        def call(following, label):
            args = []
            phi = {value: (width, incoming) for value, width, incoming in self.phis[following]}
            for value in params_of_entry[following]:
                if value in phi:
                    self.uses = set()
                    args.append(self.operand(phi[value][1][label], phi[value][0]))
                else:
                    args.append(self.var(value))
            return "(%s pick%s)" % (stage(following, 0), "".join(" " + a for a in args))

        for label in self.reach:
            count_bound = len(bound[label])
            for at in range(count_bound + 1):
                params = ["pick : UInt64"] + ["%s : UInt64" % self.var(v) for v in params_of[label][at]]
                if at < count_bound:
                    value, text, _ = bound[label][at]
                    args = [text if v == value else self.var(v) for v in params_of[label][at + 1]]
                    body = "(%s pick%s)" % (stage(label, at + 1), "".join(" " + a for a in args))
                else:
                    end = self.ends[label]
                    if end[0] == "br":
                        body = call(end[1], label)
                    elif end[0] == "if":
                        body = "(if %s then %s else %s)" % (end_text[label], call(end[2], label), call(end[3], label))
                    else:
                        body = self.answer(end_text[label])
                definitions.append((stage(label, at), define(stage(label, at), params, body)))
        # A word is written after the words it uses: later blocks first, later stages first.
        placed = []
        seen = set()

        def place(label):
            if label in seen:
                return
            seen.add(label)
            for following in self.successors(label):
                place(following)
            mine = [text for name, text in definitions if name.startswith("b%ss" % re.sub(r"\W", "x", label)) and re.fullmatch(r"b%ss\d+" % re.sub(r"\W", "x", label), name)]
            placed.extend(reversed(mine))

        place(f.entry)
        root_params = ["pick : UInt64"] + ["%s : UInt64" % name for name, _, _, _, _ in self.inputs]
        entry_args = "".join(" " + self.var(v) for v in params_of_entry[f.entry])
        root = define("root", root_params, "(%s pick%s)" % (stage(f.entry, 0), entry_args), production=True)
        # Kept apart for a bundle of many functions: the shared words, and this function's own.
        self.parts = (self.h.all(), placed + [root])
        return self.parts[0] + self.parts[1]

    def groups(self):
        """The outputs, gathered into words of at most 64 bits, first output highest."""
        groups, now, bits = [], [], 0
        for at, output in enumerate(self.outputs):
            if now and bits + output[3] > 64:
                groups.append(now)
                now, bits = [], 0
            now.append(at)
            bits += output[3]
        if now:
            groups.append(now)
        return groups

    def answer(self, parts):
        words = []
        for group in self.groups():
            text = parts[group[0]][0]
            for at in group[1:]:
                self.h.need("left")
                text = xor("(left %s %s)" % (text, A(parts[at][1])), parts[at][0])
            words.append(text)
        body = words[-1]
        for at in range(len(words) - 2, -1, -1):
            body = "(if (prim equal pick %s : Bool) then %s else %s)" % (C(at), words[at], body)
        return body


# ---------------------------------------------------------------------------------------------
# What is written beside the model

MANIFEST = '''spec = "lexlean/project/2"
name = "lifted-function"
language = "1.2"
module_prefix = "KernelUnit"
source_roots = ["src"]
entrypoints = ["src/Lifted.lex.tex"]
build_root = ".lexlean"
lockfile = "lexlean.lock"
lean_workspace = "."
lean_toolchain = "leanprover/lean4:v4.32.2"

[[lexicon_source]]
package = "lexlean.std.nat"
kind = "builtin"

[[lexicon_source]]
package = "unit.titles"
kind = "path"
path = "glossary/unit.titles"

[limits]
max_file_bytes = 16777216
max_total_source_bytes = 67108864
max_primitive_atoms = 2000000
max_token_lattice_edges = 4000000
max_parse_states = 4000000
max_ir_nodes = 2000000
max_scope_depth = 1024
max_import_depth = 128
max_diagnostics = 4096
max_child_output_bytes = 16777216
child_timeout_ms = 600000
'''
LEXICON = '''spec = "lexlean/lexicon/1"
package = "unit.titles"
version = "1.0.0"
language = "1.2"
imports = ["lexlean.core@1.2.0", "lexlean.std.nat@1.2.0"]
'''
ENTRY = '''spec = "lexlean/entry/1"
id = "lifted"
category = "label-word"
surface_arity = 0
frame = "atom"

[denotation]
kind = "defined"
value = "(const lexlean.std.nat::nat)"

[[form]]
id = "lifted"
channel = "text"
surface = "Lifted function"
canonical_source = true
features = ["sentence-case", "singular"]
'''


def rust_type(width, signed=False):
    for bits in (8, 16, 32, 64):
        if width <= bits:
            return ("i" if signed else "u") + str(bits)
    raise Refused("wide-integer")


def boundary(lift, symbol):
    """The entry: reads what the function reads, asks the model for each word of its answer,
    writes what the function writes. Written by the lifter for this one function."""
    f = lift.f
    params, passed = [], {}
    for at, param in enumerate(f.params):
        if param["type"] == "ptr":
            params.append("p%d: *mut u8" % at)
        else:
            width = int(param["type"][1:])
            params.append("a%d: %s" % (at, "bool" if width == 1 else rust_type(width, param["signed"])))
            passed["a%d" % at] = "(a%d as u64)" % at if width in (1, 64) else "((a%d as u64) & %#x)" % (at, ones(width))
    result = "" if f.result == "void" else " -> " + ("bool" if f.result == "i1" else rust_type(int(f.result[1:])))
    lines = []
    for name, kind, param, offset, width in lift.inputs:
        if kind == "load":
            lines.append("    let %s = unsafe { core::ptr::read_unaligned(p%d.add(%d) as *const %s) } as u64;" % (name, param, offset, rust_type(width)))
        else:
            lines.append("    let %s = %s;" % (name, passed[name]))
    arguments = ", ".join(name for name, _, _, _, _ in lift.inputs)
    groups = lift.groups()
    for at, group in enumerate(groups):
        lines.append("    let word%d = model::run(%d%s).answer();" % (at, at, ", " + arguments if arguments else ""))
    returned = None
    for at, group in enumerate(groups):
        shift = sum(lift.outputs[member][3] for member in group)
        for member in group:
            which, param, offset, width, _ = lift.outputs[member]
            shift -= width
            value = "(word%d >> %d)" % (at, shift) if shift else "word%d" % at
            if which == "ret":
                returned = "(%s & 1) != 0" % value if width == 1 else "(%s & %#x) as %s" % (value, ones(width), rust_type(width))
            else:
                lines.append("    unsafe { core::ptr::write_unaligned(p%d.add(%d) as *mut %s, %s as %s) };" % (param, offset, rust_type(width), value, rust_type(width)))
    if returned:
        lines.append("    " + returned)
    return BOUNDARY.replace("@SYMBOL@", symbol).replace("@PARAMS@", ", ".join(params)).replace("@RESULT@", result).replace("@BODY@", NL.join(lines))


BOUNDARY = '''//! The entry of one lifted function: the only code between its callers and its model.
//! `model` is the file LexLean projected (no_std, unsafe code forbidden). This file was written
//! by the lifter from the function's own reads and writes; nothing in it was written by hand.
#![cfg_attr(not(host), no_std)]

#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "lifted_model.rs"]
mod model;

trait Answer {
    fn answer(self) -> u64;
}

impl Answer for u64 {
    fn answer(self) -> u64 {
        self
    }
}

impl<E> Answer for Result<u64, E> {
    fn answer(self) -> u64 {
        match self {
            Ok(value) => value,
            // The model declares no way to fail. Were it to fail, the function stops here: it
            // never answers a value the model did not give.
            Err(_) => loop {},
        }
    }
}

/// # Safety
/// The function's own contract: each pointer is good for what the function reads and writes.
#[cfg_attr(not(host), no_mangle)]
#[allow(unused_unsafe, clippy::all)]
pub unsafe extern "C" fn @SYMBOL@(@PARAMS@)@RESULT@ {
@BODY@
}

#[cfg(not(host))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
'''


def harness(lift, symbol, cases):
    """A program that gives the original and the model the same inputs and compares all they
    answer and write. For the host: the original is linked in under another name."""
    f = lift.f
    extent = {}
    for name, kind, param, offset, width in lift.inputs:
        if kind == "load":
            extent[param] = max(extent.get(param, 0), offset + width // 8)
    for which, param, offset, width, _ in lift.outputs:
        if which == "store":
            extent[param] = max(extent.get(param, 0), offset + width // 8)
    declared, setup, call_a, call_b = [], [], [], []
    # A function of numbers alone whose inputs together are at most EVERY_BITS bits is given every
    # input once, each case's bits laid out across the arguments: the comparison is then complete.
    bits = None if any(p["type"] == "ptr" for p in f.params) else sum(int(p["type"][1:]) for p in f.params)
    every = bits is not None and bits <= EVERY_BITS
    if every:
        cases = 1 << bits
    shift = 0
    for at, param in enumerate(f.params):
        if param["type"] == "ptr":
            size = max(extent.get(at, 0), 1) + 16
            declared.append("p%d: *mut u8" % at)
            setup.append("        let mut m%d = [0u8; %d]; fill(&mut m%d, case, &mut state); let mut n%d = m%d; let s%d = m%d;" % (at, size, at, at, at, at, at))
            call_a.append("m%d.as_mut_ptr()" % at)
            call_b.append("n%d.as_mut_ptr()" % at)
        else:
            width = int(param["type"][1:])
            kind = "bool" if width == 1 else rust_type(width, param["signed"])
            declared.append("a%d: %s" % (at, kind))
            if every:
                value = "((case >> %d) & 1) != 0" % shift if width == 1 else "((case >> %d) & %#x) as %s" % (shift, ones(width), kind)
                shift += width
            else:
                value = "(pick(case, &mut state) & 1) != 0" if width == 1 else "(pick(case, &mut state) & %#x) as %s" % (ones(width), kind)
            setup.append("        let a%d: %s = %s;" % (at, kind, value))
            call_a.append("a%d" % at)
            call_b.append("a%d" % at)
    result = "" if f.result == "void" else " -> " + ("bool" if f.result == "i1" else rust_type(int(f.result[1:])))
    same = " && ".join(["one == two"] + ["m%d == n%d" % (at, at) for at, p in enumerate(f.params) if p["type"] == "ptr"])
    # The first differing call in full: every input as given, and what each side answered and wrote.
    shown = ["%s{%s:?}" % (("a%d=" if p["type"] != "ptr" else "memory %d before="), ("a%d" if p["type"] != "ptr" else "s%d")) % (at, at)
             for at, p in enumerate(f.params)]
    written = [("original wrote memory %d={m%d:?}" % (at, at), "model wrote memory %d={n%d:?}" % (at, at))
               for at, p in enumerate(f.params) if p["type"] == "ptr"]
    detail = ("inputs: " + "; ".join(shown) + " | original answered {one:?}" + "".join("; " + w[0] for w in written)
              + " | model answered {two:?}" + "".join("; " + w[1] for w in written))
    return (HARNESS.replace("@SYMBOL@", symbol).replace("@DECLARED@", ", ".join(declared)).replace("@RESULT@", result)
            .replace("@SETUP@", NL.join(setup)).replace("@A@", ", ".join(call_a)).replace("@B@", ", ".join(call_b))
            .replace("@SAME@", same).replace("@CASES@", str(cases)).replace("@DETAIL@", detail)
            .replace("@EVERY@", "true" if every else "false"))


# Inputs of at most this many bits in all are compared on every value (2^24 cases at most).
EVERY_BITS = 24


HARNESS = '''
#[cfg(host)]
extern "C" {
    fn original(@DECLARED@)@RESULT@;
}

#[cfg(host)]
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 11) ^ (*state << 53)
}

/// Case 0 is all zeros, case 1 all ones, cases 2 to 65 one bit, the rest from one stated sequence.
#[cfg(host)]
fn pick(case: u64, state: &mut u64) -> u64 {
    match case {
        0 => 0,
        1 => u64::MAX,
        2..=65 => 1u64 << (case - 2),
        _ => next(state),
    }
}

#[cfg(host)]
fn fill(bytes: &mut [u8], case: u64, state: &mut u64) {
    for chunk in bytes.chunks_mut(8) {
        let value = pick(case, state).to_le_bytes();
        for (to, from) in chunk.iter_mut().zip(value.iter()) {
            *to = *from;
        }
    }
}

#[cfg(host)]
fn main() {
    #[allow(unused_mut, unused_variables)]
    let mut state: u64 = 0x1234_5678_9ABC_DEF1;
    let (mut compared, mut differ) = (0u64, 0u64);
    for case in 0..@CASES@u64 {
@SETUP@
        let one = unsafe { original(@A@) };
        let two = unsafe { @SYMBOL@(@B@) };
        if !(@SAME@) {
            if differ == 0 {
                println!("first difference, case {case}: @DETAIL@");
            }
            if differ < 3 {
                println!("differs: case {case}");
            }
            differ += 1;
        }
        compared += 1;
    }
    println!("cases compared: {compared}; differing: {differ}");
    if @EVERY@ {
        println!("every input compared: {compared}");
    }
    if differ != 0 {
        std::process::exit(1);
    }
}
'''


def alone(module, function):
    """The function by itself, named `original`, as intermediate code the host can compile."""
    head = clean(function.head)
    found = re.match(r"^define (.*?)@(?:" + NAME + r")\((.*)\)[^)]*\{$", head)
    lines = list(module.head) + [""]
    lines += [line for line in module.lines if re.match(r"^%(?:" + NAME + r") = type ", line)]
    tables = module.constants()
    for name in sorted({name for raw in function.body for name in re.findall(r"@(?:" + NAME + r")", raw) if name in tables}):
        lines.append(re.sub(r",? ![\w.]+ !\d+", "", tables[name][2]))
    lines.append("define %s @original(%s) {" % (function.result, found.group(2)))
    declared = set()
    for raw in function.body:
        if raw.strip().startswith("#dbg"):
            continue
        line = re.sub(r",? ![\w.]+ !\d+", "", raw)
        line = re.sub(r" #\d+", "", line)
        if "@llvm.dbg." in line or "@llvm.lifetime." in line:
            continue
        for name, width in re.findall(r"@llvm\.(fshl|fshr|bswap|umin|umax|smin|smax)\.i(\d+)", line):
            count = {"fshl": 3, "fshr": 3, "bswap": 1}.get(name, 2)
            declared.add("declare i%s @llvm.%s.i%s(%s)" % (width, name, width, ", ".join(["i" + width] * count)))
        lines.append(line)
    lines.append("}")
    lines += sorted(declared)
    return NL.join(lines) + NL


def model_text(definitions):
    head = [BS + "begin{lexlean}{Lifted}", BS + "useglossary{lexlean.std.nat@1.2.0}", BS + "useglossary{unit.titles@1.0.0}",
            BS + "title{Lifted function}", BS + "begin{semanticmodule}"]
    return NL.join(head) + NL + NL.join(definitions) + BS + "end{semanticmodule}" + NL + BS + "end{lexlean}" + NL


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(text)


def judge(module, name):
    """Lifted or refused, and why, with nothing written: what a survey of many functions asks."""
    row = {"symbol": name, "key": None, "lift": "refused", "causes": {}}
    try:
        function = Function(module, name)
        row["key"], row["body"] = function.key, function.body_key
        # The bits of all its inputs when they are numbers alone (no pointer): at most EVERY_BITS
        # and the comparison can take every input.
        if all(p["type"] != "ptr" for p in function.params):
            row["bits"] = sum(int(p["type"][1:]) for p in function.params)
        lifted = Lift(function)
        if not function.causes:
            lifted.check()
        definitions = lifted.build() if not function.causes else None
        if function.causes or definitions is None:
            row["causes"] = dict(sorted(function.causes.items()))
        else:
            row.update({"lift": "lifted", "definitions": len(definitions),
                        "memory": sum(1 for i in lifted.inputs if i[1] == "load") + sum(1 for o in lifted.outputs if o[0] == "store")})
    except Refused as why:
        row["causes"] = {str(why): 1}
    # A function that returns nothing and writes nothing has nothing to model. It is a class
    # of its own: not lifted, and not a line from a model.
    if set(row["causes"]) == {"no-effect"}:
        row["lift"], row["causes"] = "empty", {}
    return row


def lift(module_path, name, out, cases=200000):
    """Lift one function. Always writes OUT/row.json; the rest only when it lifts."""
    with open(module_path, encoding="utf-8", errors="replace") as handle:
        module = Module(handle.read())
    return lift_in(module, name, out, cases)


def lift_in(module, name, out, cases=200000):
    """The same, of a module already read."""
    row = {"symbol": name, "key": None, "lift": "refused", "causes": {}}
    try:
        function = Function(module, name)
        row["key"] = function.key
        lifted = Lift(function)
        if not function.causes:
            lifted.check()
        definitions = lifted.build() if not function.causes else None
        if function.causes or definitions is None:
            row["causes"] = dict(sorted(function.causes.items()))
        else:
            write(os.path.join(out, "project", "src", "Lifted.lex.tex"), model_text(definitions))
            write(os.path.join(out, "project", "lexlean.toml"), MANIFEST)
            write(os.path.join(out, "project", "lakefile.toml"), 'name = "lifted_function_host"' + NL + 'version = "0.1.0"' + NL)
            write(os.path.join(out, "project", "lake-manifest.json"),
                  '{"version": "1.2.0",' + NL + ' "packagesDir": ".lake/packages",' + NL + ' "packages": [],' + NL
                  + ' "name": "lifted_function_host",' + NL + ' "lakeDir": ".lake",' + NL + ' "fixedToolchain": false}' + NL)
            write(os.path.join(out, "project", "lean-toolchain"), "leanprover/lean4:v4.32.2" + NL)
            write(os.path.join(out, "project", "glossary", "unit.titles", "lexicon.toml"), LEXICON)
            write(os.path.join(out, "project", "glossary", "unit.titles", "entries", "lifted.toml"), ENTRY)
            write(os.path.join(out, "parts.json"), json.dumps({"shared": lifted.parts[0], "own": lifted.parts[1]}))
            write(os.path.join(out, "boundary.rs"), boundary(lifted, name))
            write(os.path.join(out, "differ.rs"), boundary(lifted, name) + harness(lifted, name, cases))
            write(os.path.join(out, "original.ll"), alone(module, function))
            row.update({
                "lift": "lifted",
                "definitions": len(definitions),
                "inputs": len(lifted.inputs),
                "reads": sum(1 for i in lifted.inputs if i[1] == "load"),
                "writes": sum(1 for o in lifted.outputs if o[0] == "store"),
                "words": len(lifted.groups()),
                "blocks": len(lifted.reach),
            })
    except Refused as why:
        row["causes"] = {str(why): 1}
    write(os.path.join(out, "row.json"), json.dumps(row, indent=1) + NL)
    return row


def axioms(model_path, said_path):
    """LexLean's axiom policy is exact and is its own to observe: where it says what a word
    uses, the model's line is set to that. Exit 0 if a line changed, 3 if none did."""
    with open(model_path, encoding="utf-8") as handle:
        text = handle.read()
    with open(said_path, encoding="utf-8", errors="replace") as handle:
        said = handle.read()
    changed = 0
    for name, observed in re.findall(r"`KernelUnit\.Lifted\.(\w+)` violates its exact axiom policy: observed \[([^\]]*)\]", said):
        pattern = re.compile(r"(  name: " + re.escape(name) + r",\n(?:(?!\n}\n).)*?\n  axioms: )\[[^\]]*\]", re.S)
        text, count = pattern.subn(lambda found: found.group(1) + "[" + observed + "]", text, count=1)
        changed += count
    with open(model_path, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(text)
    print(f"axiom lines set to what LexLean observed: {changed}")
    return 0 if changed else 3


def mutate(model_path, which):
    """A planted defect: one constant of one stage of the model changed by one bit; with no
    constant, one bit operation made another; with neither, one definition's result with its
    lowest bit flipped. Which one is fixed by `which`, so the same model gets the same defect."""
    with open(model_path, encoding="utf-8") as handle:
        text = handle.read()
    spots = []
    for found in re.finditer(r"  name: (b\w+s\d+),\n.*?\n  body: (.*?),\n  axioms", text, re.S):
        for constant in re.finditer(r"\((\d+) : UInt64\)", found.group(2)):
            spots.append((found.start(2) + constant.start(1), found.start(2) + constant.end(1), found.group(1)))
    if not spots:
        # A function with no constant: one of its bit operations becomes another.
        swaps = {"bit_xor": "bit_or", "bit_and": "bit_or", "bit_or": "bit_and"}
        for found in re.finditer(r"  name: (b\w+s\d+),\n.*?\n  body: (.*?),\n  axioms", text, re.S):
            for op in re.finditer(r"prim (bit_xor|bit_and|bit_or) ", found.group(2)):
                spots.append((found.start(2) + op.start(1), found.start(2) + op.end(1), found.group(1)))
        if not spots:
            # No constant and no bit operation (a function that passes a value through): one
            # definition's result gets its lowest bit flipped, (prim bit_xor BODY 1).
            bodies = [(found.start(2), found.end(2), found.group(1)) for found in
                      re.finditer(r"  name: (\w+),\n.*?\n  result: UInt64,\n  body: (.*?),\n  axioms", text, re.S)]
            if not bodies:
                print("no constant to change")
                return 3
            start, end, stage = bodies[which % len(bodies)]
            with open(model_path, "w", encoding="utf-8", newline=NL) as handle:
                handle.write(text[:start] + "(prim bit_xor %s (1 : UInt64) : UInt64)" % text[start:end] + text[end:])
            print(f"the planted defect: in {stage}, the result's lowest bit flipped (definition {which % len(bodies)} of {len(bodies)})")
            return 0
        start, end, stage = spots[which % len(spots)]
        with open(model_path, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(text[:start] + swaps[text[start:end]] + text[end:])
        print(f"the planted defect: in {stage}, {text[start:end]} becomes {swaps[text[start:end]]}")
        return 0
    start, end, stage = spots[which % len(spots)]
    value = int(text[start:end])
    with open(model_path, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(text[:start] + str(value ^ 1) + text[end:])
    print(f"the planted defect: in {stage}, {value} becomes {value ^ 1} (constant {which % len(spots)} of {len(spots)})")
    return 0


def main(argv):
    if len(argv) >= 5 and argv[1] == "lift":
        row = lift(argv[2], argv[3], argv[4], int(argv[5]) if len(argv) > 5 else 200000)
        print(json.dumps(row))
    elif len(argv) == 4 and argv[1] == "axioms":
        sys.exit(axioms(argv[2], argv[3]))
    elif len(argv) == 4 and argv[1] == "mutate":
        sys.exit(mutate(argv[2], int(argv[3])))
    else:
        sys.exit("usage: lift.py lift MODULE.ll NAME OUT [CASES] | axioms MODEL SAID | mutate MODEL WHICH")


if __name__ == "__main__":
    main(sys.argv)
