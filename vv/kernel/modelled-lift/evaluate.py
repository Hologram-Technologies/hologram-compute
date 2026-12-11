#!/usr/bin/env python3
"""A small evaluator for the definitions the lifter writes, for the lifter's own test.

It reads the part of LexLean's notation the lifter and its prelude use (definitions, `prim`,
`match`, `let`, `if`, `ctor`, `apply`, typed number literals, calls) and runs it. It is not
LexLean and proves nothing; `lexlean check` judges the notation and compiled Lean runs the
comparison that counts. It is here so that a mistake in the lifter shows in seconds.
"""
import re
import sys

TOKEN = re.compile(r"=>|:=|-?\d+|[A-Za-z_][\w.]*|[()\[\]{}|;:,*]")
WIDTH = {"UInt8": 8, "UInt16": 16, "UInt32": 32, "UInt64": 64}
NONE = ("Option.none",)


class Stream:
    def __init__(self, tokens):
        self.tokens = tokens
        self.at = 0

    def peek(self):
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def take(self, expected=None):
        token = self.tokens[self.at]
        assert expected is None or token == expected, (expected, token, self.tokens[max(0, self.at - 8):self.at + 4])
        self.at += 1
        return token


def read_kind(stream):
    """A type, as text."""
    token = stream.take()
    if token != "(":
        if token == "array" and stream.peek() == "{":
            while stream.take() != "}":
                pass
        return token
    parts = []
    depth = 1
    while depth:
        token = stream.take()
        depth += (token == "(") - (token == ")")
        if depth:
            parts.append(token)
    return " ".join(parts)


def read_term(stream):
    token = stream.take()
    if token != "(":
        if re.fullmatch(r"-?\d+", token):
            return ("number", int(token))
        return ("name", token)
    head = stream.peek()
    if head == "prim":
        stream.take()
        operation = stream.take()
        arguments = []
        while stream.peek() != ":":
            arguments.append(read_term(stream))
        stream.take(":")
        kind = read_kind(stream)
        stream.take(")")
        return ("prim", operation, arguments, kind)
    if head == "match":
        stream.take()
        subject = read_term(stream)
        arms = []
        while stream.peek() == "|":
            stream.take()
            pattern = [stream.take()]
            while stream.peek() != "=>":
                pattern.append(stream.take())
            stream.take("=>")
            arms.append((pattern, read_term(stream)))
        stream.take(")")
        return ("match", subject, arms)
    if head == "let":
        stream.take()
        name = stream.take()
        stream.take(":")
        read_kind(stream)
        stream.take(":=")
        value = read_term(stream)
        stream.take(";")
        body = read_term(stream)
        stream.take(")")
        return ("let", name, value, body)
    if head == "if":
        stream.take()
        test = read_term(stream)
        stream.take("then")
        yes = read_term(stream)
        stream.take("else")
        no = read_term(stream)
        stream.take(")")
        return ("if", test, yes, no)
    if head == "ctor":
        stream.take()
        name = stream.take()
        if stream.peek() == "[":
            depth = 0
            while True:
                token = stream.take()
                depth += (token == "[") - (token == "]")
                if depth == 0:
                    break
        arguments = []
        while stream.peek() != ")":
            arguments.append(read_term(stream))
        stream.take(")")
        return ("ctor", name, arguments)
    first = read_term(stream)
    if stream.peek() == ":":
        stream.take()
        kind = read_kind(stream)
        stream.take(")")
        return ("number", first[1])
    if stream.peek() == ",":  # a pair
        stream.take()
        second = read_term(stream)
        stream.take(")")
        return ("ctor", "pair", [first, second])
    arguments = []
    while stream.peek() != ")":
        arguments.append(read_term(stream))
    stream.take(")")
    if first == ("name", "apply"):
        return ("apply", arguments[0], arguments[1])
    return ("call", first, arguments) if arguments else first


def read_definitions(text):
    """name -> (parameter names, body term)"""
    found = {}
    for block in re.finditer(r"definition\{(.*?)\n\}", text, re.S):
        body = block.group(1)
        name = re.search(r"name: (\w+),", body).group(1)
        parameters = re.search(r"parameters: \[(.*?)\],\n  result:", body, re.S).group(1)
        names = re.findall(r"(?:^|, )(\w+) : ", parameters)
        term_text = re.search(r"\n  body: (.*),\n  axioms:", body, re.S).group(1)
        found[name] = (names, read_term(Stream(TOKEN.findall(term_text))))
    return found


class Machine:
    def __init__(self, definitions):
        self.definitions = definitions

    def call(self, name, values):
        names, body = self.definitions[name]
        assert len(names) == len(values), (name, len(names), len(values))
        return self.run(body, dict(zip(names, values)))

    def run(self, term, scope):
        while True:
            kind = term[0]
            if kind == "number":
                return term[1]
            if kind == "name":
                name = term[1]
                if name in scope:
                    return scope[name]
                if name in ("true", "false"):
                    return name == "true"
                if name in self.definitions:
                    return self.call(name, [])
                raise KeyError(name)
            if kind == "let":
                scope = dict(scope)
                scope[term[1]] = self.run(term[2], scope)
                term = term[3]
                continue
            if kind == "if":
                term = term[2] if self.run(term[1], scope) else term[3]
                continue
            if kind == "match":
                subject = self.run(term[1], scope)
                if isinstance(subject, int):  # a natural number
                    for pattern, body in term[2]:
                        if pattern[0] == "Nat.zero" and subject == 0:
                            term = body
                            break
                        if pattern[0] == "Nat.succ" and subject > 0:
                            scope = dict(scope)
                            scope[pattern[1]] = subject - 1
                            term = body
                            break
                    continue
                for pattern, body in term[2]:
                    if pattern[0] == subject[0]:
                        scope = dict(scope)
                        scope.update(zip(pattern[1:], subject[1:]))
                        term = body
                        break
                else:
                    raise ValueError("no arm for " + subject[0])
                continue
            if kind == "ctor":
                return (term[1],) + tuple(self.run(argument, scope) for argument in term[2])
            if kind == "apply":
                return self.run(term[1], scope)(self.run(term[2], scope))
            if kind == "call":
                values = [self.run(argument, scope) for argument in term[2]]
                names, body = self.definitions[term[1][1]]
                scope = dict(zip(names, values))
                term = body
                continue
            if kind == "prim":
                return self.primitive(term[1], [self.run(argument, scope) for argument in term[2]], term[3])
            raise ValueError(kind)

    @staticmethod
    def primitive(operation, values, kind):
        inner = kind.split()[-1]
        width = WIDTH.get(inner)
        top = (1 << width) - 1 if width else None

        def some(value):
            return ("Option.some", value) if 0 <= value <= top else NONE

        if operation == "checked_add":
            return some(values[0] + values[1])
        if operation == "checked_subtract":
            return some(values[0] - values[1])
        if operation == "checked_multiply":
            return some(values[0] * values[1])
        if operation == "checked_quotient":
            return NONE if values[1] == 0 else some(values[0] // values[1])
        if operation == "checked_convert":
            return some(values[0])
        if operation == "bit_and":
            return values[0] & values[1]
        if operation == "bit_or":
            return values[0] | values[1]
        if operation == "bit_xor":
            return values[0] ^ values[1]
        if operation == "bit_not":
            return values[0] ^ top
        if operation == "shift_left":
            return NONE if values[1] >= width else ("Option.some", (values[0] << values[1]) & top)
        if operation == "shift_right":
            return NONE if values[1] >= width else ("Option.some", values[0] >> values[1])
        if operation == "equal":
            return values[0] == values[1]
        if operation == "less_than":
            return values[0] < values[1]
        if operation == "map_lookup":
            return ("Option.some", values[0][values[1]]) if values[1] in values[0] else NONE
        if operation == "map_insert":
            changed = dict(values[0])
            changed[values[1]] = values[2]
            return changed
        if operation == "to_nat":
            return values[0]
        raise ValueError(operation)


def load(paths):
    text = "".join(open(path, encoding="utf-8").read() + chr(10) for path in paths)
    sys.setrecursionlimit(200000)
    return Machine(read_definitions(text))
