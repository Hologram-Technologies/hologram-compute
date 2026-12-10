"""A small evaluator of LexLean's lowered form, for the translator's tests.

It runs a definition of a semantic snapshot on given values, by the meanings the LexLean
specification (v0.4.6) gives each term and primitive. It is this track's own program, not
LexLean's and not Lean: a comparison against it shows that the translator and this reading of
the specification agree, nothing more. Memory is a dictionary from address to byte.

Values: an integer; True/False; ("none",) and ("some", v); ("pair", a, b);
("ctor", name, [fields]); a dict for a map.
"""
import sys

sys.setrecursionlimit(100000)

RANGE = {"uint8": (0, 1 << 8), "uint16": (0, 1 << 16), "uint32": (0, 1 << 32), "uint64": (0, 1 << 64),
         "int8": (-(1 << 7), 1 << 7), "int16": (-(1 << 15), 1 << 15), "int32": (-(1 << 31), 1 << 31), "int64": (-(1 << 63), 1 << 63)}
NONE = ("none",)


class Unknown(Exception):
    pass


class TooLong(Exception):
    """A test may give the evaluator a limit of steps: a model loop of billions of turns is
    then given up, and the call is not judged."""


def within(kind, value):
    low, high = RANGE[kind]
    return ("some", value) if low <= value < high else NONE


class Evaluator:
    def __init__(self, snapshot):
        self.declarations = {}
        for module in snapshot["modules"]:
            for declaration in module["semantic"]["declarations"]:
                self.declarations[declaration["name"]] = declaration
        self.steps, self.limit = 0, None

    def call(self, name, arguments):
        while True:
            self.steps += 1
            if self.limit and self.steps > self.limit:
                raise TooLong(name)
            declaration = self.declarations[name]
            env = {p["name"]: a for p, a in zip(declaration["parameters"], arguments)}
            result = self.term(declaration["body"], env, name)
            if isinstance(result, tuple) and result and result[0] == "again":
                name, arguments = result[1], result[2]
                continue
            return result

    def term(self, e, env, me=None, tail=True):
        kind = e["kind"]
        if kind == "var":
            return env[e["name"]]
        if kind in ("integer", "nat"):
            return int(e["value"])
        if kind == "bool":
            return bool(e["value"])
        if kind == "add":
            return self.term(e["left"], env, me, False) + self.term(e["right"], env, me, False)
        if kind == "if":
            chosen = e["then_value"] if self.term(e["condition"], env, me, False) else e["else_value"]
            return self.term(chosen, env, me, tail)
        if kind == "let":
            inner = dict(env)
            inner[e["binder"]["name"]] = self.term(e["value"], env, me, False)
            return self.term(e["body"], inner, me, tail)
        if kind == "pair":
            return ("pair", self.term(e["left"], env, me, False), self.term(e["right"], env, me, False))
        if kind == "constructor":
            name = e["constructor"]["name"]
            arguments = [self.term(a, env, me, False) for a in e["arguments"]]
            if name == "Option.none":
                return NONE
            if name == "Option.some":
                return ("some", arguments[0])
            return ("ctor", name, arguments)
        if kind == "match":
            value = self.term(e["scrutinee"], env, me, False)
            for branch in e["branches"]:
                name, binders = branch["constructor"]["name"], branch["binders"]
                if name == "Option.none" and value == NONE:
                    fields = []
                elif name == "Option.some" and isinstance(value, tuple) and value[0] == "some":
                    fields = [value[1]]
                elif name == "Nat.zero" and value == 0 and not isinstance(value, bool):
                    fields = []
                elif name == "Nat.succ" and isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    fields = [value - 1]
                elif isinstance(value, tuple) and value[0] == "ctor" and value[1] == name:
                    fields = value[2]
                else:
                    continue
                inner = dict(env)
                inner.update(zip(binders, fields))
                return self.term(branch["body"], inner, me, tail)
            raise Unknown("no branch matches")
        if kind == "call":
            name = e["function"]["name"]
            arguments = [self.term(a, env, me, False) for a in e["arguments"]]
            if tail:
                # A call that is the last thing done, of this definition or another: it is
                # made by the loop in `call`, so that a long count or a long chain of blocks
                # does not need a deep stack here either.
                return ("again", name, arguments)
            return self.call(name, arguments)
        if kind == "primitive":
            return self.primitive(e, [self.term(a, env, me, False) for a in e["arguments"]])
        raise Unknown("term " + kind)

    def primitive(self, e, a):
        operation, result = e["operation"], e["result"]
        inner = result["value"]["kind"] if result["kind"] == "option" else None
        if operation == "checked_add":
            return within(inner, a[0] + a[1])
        if operation == "checked_subtract":
            return within(inner, a[0] - a[1])
        if operation == "checked_multiply":
            return within(inner, a[0] * a[1])
        if operation == "checked_negate":
            return within(inner, -a[0])
        if operation == "checked_quotient":
            if a[1] == 0 or inner not in ("uint8", "uint16", "uint32", "uint64"):
                if a[1] == 0:
                    return NONE
                raise Unknown("signed quotient")
            return within(inner, a[0] // a[1])
        if operation == "checked_convert":
            return within(inner, a[0])
        if operation == "bit_and":
            return a[0] & a[1]
        if operation == "bit_or":
            return a[0] | a[1]
        if operation == "bit_xor":
            return a[0] ^ a[1]
        if operation == "bit_not":
            low, high = RANGE[result["kind"]]
            if low != 0:
                raise Unknown("signed complement")
            return (high - 1) ^ a[0]
        if operation in ("shift_left", "shift_right"):
            low, high = RANGE[inner]
            if low != 0:
                raise Unknown("signed shift")
            width = high.bit_length() - 1
            if a[1] >= width:
                return NONE
            return ("some", (a[0] << a[1]) & (high - 1) if operation == "shift_left" else a[0] >> a[1])
        if operation == "equal":
            return a[0] == a[1]
        if operation == "less_than":
            return a[0] < a[1]
        if operation == "to_nat":
            return a[0]
        if operation == "multiply" and result["kind"] == "nat":
            return a[0] * a[1]
        if operation == "subtract" and result["kind"] == "nat":
            return max(0, a[0] - a[1])
        if operation == "map_lookup":
            return ("some", a[0][a[1]]) if a[1] in a[0] else NONE
        if operation == "map_insert":
            changed = dict(a[0])
            changed[a[1]] = a[2]
            return changed
        raise Unknown("primitive " + operation)
