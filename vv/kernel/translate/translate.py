"""From a checked LexLean model to freestanding Rust.

Reads LexLean's semantic snapshot (`lexlean snapshot`, spec lexlean/semantic-snapshot/4 with
modules of lexlean/semantic-module/3) and writes one Rust file with no std and no allocation.

What it does, and nothing else:
- the eight load and store definitions, known by the content address of their declarations
  (memory.json), become raw reads and writes at their widths, least significant byte first;
- the memory value threaded through the model becomes a token of no size that cannot be
  copied, so a model that uses memory out of order does not translate and does not compile;
- integer operations keep their widths; a checked operation stays checked;
- a call to a trusted-base primitive, known by content address (a substitution table), is a
  call to the routine it stands for;
- where the model answers none, the entry stops the machine: the model makes no claim there;
- a result type that carries the memory and a value, or says the function trapped, is kept as
  it is, and at the entry a trap stops the machine;
- definitions that call each other round in a circle, each call the last thing done, become
  one loop over a state;
- a table of functions that is only ever handed on is left out.

Anything not listed in this file is refused with a named cause. Nothing is guessed.

This is a translation, tested against the original. It is not a projection by LexLean, and
nothing it writes is certified, verified or proved.

usage: translate.py ids SNAPSHOT
       translate.py rust SNAPSHOT MEMORY ENTRIES OUT [--trusted TABLE] [--defect NAME]
       translate.py module SNAPSHOT ROOT OUT [--defect NAME]

`module` is for a model that is a word over numbers, as the lane's lifter writes it: no
memory, every parameter and the result a fixed-width integer. It writes a Rust module with
`pub fn run`, taking the root's parameters and giving its result, to stand where LexLean's
projection of the same model stood.
"""
import hashlib
import json
import re
import sys
import threading

# What every address this file computes is, said wherever one is written. LexLean 0.4.6 defines
# a declaration ID (spec section 21.9: a blake3 label over the declaration's group, compiler,
# language and toolchain) and publishes it only from `lexlean build`, in a file of spec
# lexlean/declarations/2. The snapshot read here carries none, so this file computes its own.
ID_KIND = "translator's own hash, not a LexLean declaration ID"

sys.setrecursionlimit(200000)

SNAPSHOT_SPEC = "lexlean/semantic-snapshot/4"
MODULE_SPEC = "lexlean/semantic-module/3"
UNSIGNED = {"uint8": 8, "uint16": 16, "uint32": 32, "uint64": 64}
SIGNED = {"int8": 8, "int16": 16, "int32": 32, "int64": 64}
FIXED = dict(UNSIGNED, **SIGNED)
MEMORY = {"kind": "map", "key": {"kind": "uint64"}, "value": {"kind": "uint8"}}
# Planted defects, for the self-test only: each mistranslates one construct.
DEFECTS = ("shift-left-as-right", "store32-writes-16", "less-than-as-less-equal", "checked-add-wraps",
           "load16-reads-8", "convert-truncates", "xor-as-or", "drop-unlock", "succ-keeps-fuel", "equal-as-not-equal",
           "subtract-swapped", "load-big-endian", "if-swapped",
           "trapped-returns-zero", "fuel-starts-small", "block-arguments-swapped")
# Declared types that carry the memory, by name. Filled when a model is taken up.
CARRIERS = set()


class Refused(Exception):
    """A named cause. The first word is the cause; the rest says where."""


def refuse(cause, where=""):
    raise Refused(cause + (": " + where if where else ""))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# The prefix lane.through gives a function's own definitions in a bundle (f<n>x_), so many sit in
# one model. A hash must not depend on which bundle a function landed in.
BUNDLE_PREFIX = re.compile(r"(?<![A-Za-z0-9_])f[0-9]+x_")


class Model:
    def __init__(self, snapshot, bundled=False):
        if snapshot.get("spec") != SNAPSHOT_SPEC:
            refuse("unknown-snapshot-spec", str(snapshot.get("spec")))
        self.compiler = snapshot.get("compiler_semantics_id")
        self.declarations = {}
        for module in snapshot["modules"]:
            semantic = module["semantic"]
            if semantic.get("spec") != MODULE_SPEC:
                refuse("unknown-module-spec", str(semantic.get("spec")))
            for declaration in semantic["declarations"]:
                name = declaration.get("name")
                if name in self.declarations:
                    refuse("name-declared-twice", name)
                self.declarations[name] = declaration
        self._ids = {}
        self._groups = None
        self.bundled = bundled

    def plain(self, value):
        """What a hash is taken over: in a bundle's model, every name without its bundle prefix,
        so a function's hash equals the one its own project gives."""
        if not self.bundled:
            return value
        if isinstance(value, str):
            return BUNDLE_PREFIX.sub("", value)
        if isinstance(value, dict):
            return {self.plain(k): self.plain(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.plain(item) for item in value]
        return value

    def group_of(self, name):
        """The definitions that call each other round in a circle with this one, in the order
        they are declared. A definition in no circle, or one that only calls itself, is alone."""
        if self._groups is None:
            names = [n for n, d in self.declarations.items() if d["kind"] == "definition"]
            position = {n: i for i, n in enumerate(names)}
            edges = {n: [c for c in self.calls(self.declarations[n]) if c in position] for n in names}
            index, low, on, stack, groups = {}, {}, set(), [], {}

            def visit(n):
                index[n] = low[n] = len(index)
                stack.append(n)
                on.add(n)
                for c in edges[n]:
                    if c not in index:
                        visit(c)
                        low[n] = min(low[n], low[c])
                    elif c in on:
                        low[n] = min(low[n], index[c])
                if low[n] == index[n]:
                    members = []
                    while True:
                        m = stack.pop()
                        on.discard(m)
                        members.append(m)
                        if m == n:
                            break
                    members = tuple(sorted(members, key=position.get))
                    for m in members:
                        groups[m] = members
            for n in names:
                if n not in index:
                    visit(n)
            self._groups = groups
        return self._groups.get(name, (name,))

    def group_identity(self, members):
        """One address for a circle of definitions: their lowered forms in the order declared,
        each call inside the circle named by position, and the addresses of what they call
        outside it. A member's address is the circle's with its position."""
        place = {m: i for i, m in enumerate(members)}

        def anonymous(node):
            if isinstance(node, dict):
                if node.get("kind") == "call" and node["function"].get("name") in place:
                    return dict({k: anonymous(v) for k, v in node.items()}, function={"name": "@group:%d" % place[node["function"]["name"]]})
                return {k: anonymous(v) for k, v in node.items()}
            if isinstance(node, list):
                return [anonymous(item) for item in node]
            return node

        forms, callees = [], {}
        for m in members:
            declaration = self.declarations[m]
            # The label of the circle carries a name; it is left out as the name is.
            forms.append(anonymous({k: v for k, v in declaration.items() if k not in ("name", "mutual")}))
            for callee in self.calls(declaration):
                if callee not in place:
                    callees[callee] = self.identity(callee)
        digest = hashlib.sha256(canonical(self.plain({"group": forms, "calls": callees})).encode()).hexdigest()
        for m in members:
            self._ids[m] = "sha256:" + hashlib.sha256(("%s:%d" % (digest, place[m])).encode()).hexdigest()

    def calls(self, node, found=None):
        """Every definition a term names, in the order met."""
        found = [] if found is None else found
        if isinstance(node, dict):
            if node.get("kind") == "call":
                name = node["function"].get("name")
                if name not in found:
                    found.append(name)
            for key in sorted(node):
                self.calls(node[key], found)
        elif isinstance(node, list):
            for item in node:
                self.calls(item, found)
        return found

    def identity(self, name, stack=()):
        """The content address of a declaration: its own lowered form with its name left out,
        and the addresses of everything it calls. It is the translator's own hash, not a
        LexLean declaration ID: LexLean 0.4.6's snapshot carries none (see ID_KIND)."""
        if name in self._ids:
            return self._ids[name]
        if name not in self.declarations:
            refuse("call-to-undeclared", name)
        if self.declarations[name]["kind"] == "definition" and len(self.group_of(name)) > 1:
            self.group_identity(self.group_of(name))
            return self._ids[name]
        if name in stack:
            refuse("mutual-recursion", name)
        declaration = self.declarations[name]

        def anonymous(node):
            if isinstance(node, dict):
                if node.get("kind") == "call" and node["function"].get("name") == name:
                    return dict({k: anonymous(v) for k, v in node.items()}, function={"name": "@self"})
                return {k: anonymous(v) for k, v in node.items()}
            if isinstance(node, list):
                return [anonymous(item) for item in node]
            return node

        form = anonymous({k: v for k, v in declaration.items() if k != "name"})
        callees = {callee: self.identity(callee, stack + (name,)) for callee in self.calls(declaration) if callee != name}
        digest = hashlib.sha256(canonical(self.plain({"form": form, "calls": callees})).encode()).hexdigest()
        self._ids[name] = "sha256:" + digest
        return self._ids[name]


def holds_memory(t):
    if t == MEMORY:
        return True
    if t["kind"] == "option":
        return holds_memory(t["value"])
    if t["kind"] == "product":
        return holds_memory(t["left"]) or holds_memory(t["right"])
    if t["kind"] == "named":
        return t["member"]["name"] in CARRIERS
    return False


def dead(t):
    """A table from address to function: what a call through a pointer would look in. It is
    accepted only where it is handed on and never looked in, and then it is left out."""
    return bool(t) and t.get("kind") == "map" and t["value"].get("kind") == "function"


class Translator:
    def __init__(self, model, memory_table, trusted, defect=None):
        self.model = model
        self.defect = defect
        self.memory = {}       # definition name -> ("load"|"store", bits)
        self.trusted = {}      # definition name -> row of the substitution table
        self.done = {}         # definition name -> Rust text
        self.order = []
        self.inductives = []
        self.notes = []
        CARRIERS.clear()
        for name, declaration in model.declarations.items():
            if declaration["kind"] == "inductive" and any(f == MEMORY for c in declaration["constructors"] for f in c["fields"]):
                CARRIERS.add(name)
        by_id = {model.identity(name): name for name in model.declarations if model.declarations[name]["kind"] == "definition"}
        for operation, pinned in (memory_table or {"operations": {}})["operations"].items():
            kind, bits = ("load", int(operation[4:])) if operation.startswith("load") else ("store", int(operation[5:]))
            if pinned not in by_id:
                refuse("memory-operation-not-in-the-model", f"{operation} {pinned}")
            self.memory[by_id[pinned]] = (kind, bits)
        if memory_table is not None and len(self.memory) != 8:
            refuse("memory-table-is-not-eight", str(len(self.memory)))
        for row in trusted:
            if row["id"] not in by_id:
                refuse("trusted-primitive-not-in-the-model", f"{row['name']} {row['id']}")
            self.trusted[by_id[row["id"]]] = row

    # ---- types
    def rust_type(self, t, where):
        kind = t["kind"]
        if kind in UNSIGNED:
            return "u%d" % UNSIGNED[kind]
        if kind in SIGNED:
            return "i%d" % SIGNED[kind]
        if kind == "bool":
            return "bool"
        if kind == "nat":
            # A natural number is a count here (fuel, a length). It is held in 64 bits, and
            # arithmetic that would pass 64 bits stops the machine rather than wrap.
            return "u64"
        if t == MEMORY:
            return "Memory"
        if kind == "option":
            return "Option<%s>" % self.rust_type(t["value"], where)
        if kind == "product":
            return "(%s, %s)" % (self.rust_type(t["left"], where), self.rust_type(t["right"], where))
        if kind == "named":
            if t.get("arguments"):
                refuse("type-with-type-arguments", where)
            name = t["member"]["name"]
            self.inductive(name)
            return "T_" + name
        if kind == "map":
            refuse("call-through-a-pointer" if dead(t) else "map-that-is-not-memory", where)
        if kind == "function":
            refuse("function-value", where)
        refuse("type-" + kind, where)

    def inductive(self, name):
        if name in self.done:
            return
        declaration = self.model.declarations.get(name)
        if not declaration or declaration["kind"] != "inductive":
            refuse("type-not-declared", name)
        if declaration.get("type_parameters") or declaration.get("parameters"):
            refuse("type-with-type-arguments", name)
        self.done[name] = ""
        lines = ["#[derive(Clone, Copy)]", "enum T_%s {" % name]
        if name in CARRIERS:
            # One shape only: the function returned, with the memory and a 64-bit value, or
            # it trapped. Like the memory inside it, it cannot be copied.
            self.carrier(name)
            lines = lines[1:]
        for constructor in declaration["constructors"]:
            fields = []
            for field in constructor["fields"]:
                if holds_memory(field) and name not in CARRIERS:
                    refuse("memory-inside-a-declared-type", name)
                if field["kind"] == "named" and field["member"]["name"] == name:
                    refuse("recursive-type", name)
                fields.append(self.rust_type(field, name))
            lines.append("    C_%s%s," % (constructor["name"], "(" + ", ".join(fields) + ")" if fields else ""))
        lines.append("}")
        self.done[name] = "\n".join(lines)
        self.order.append(name)

    def carrier(self, name):
        """The names of a result type's two cases: (returned, trapped)."""
        shapes = {tuple(canonical(f) for f in c["fields"]): c["name"] for c in self.model.declarations[name]["constructors"]}
        wanted = (canonical(MEMORY), canonical({"kind": "uint64"}))
        if len(self.model.declarations[name]["constructors"]) != 2 or set(shapes) != {wanted, ()}:
            refuse("memory-inside-a-declared-type", name)
        return shapes[wanted], shapes[()]

    # ---- the type of a term, as far as the translation needs it
    def type_of(self, e, env):
        kind = e["kind"]
        if kind == "var":
            if e["name"] not in env:
                refuse("unbound-name", e["name"])
            return env[e["name"]]
        if kind == "integer":
            return {"kind": e["representation"]}
        if kind in ("nat", "add"):
            return {"kind": "nat"}
        if kind == "bool":
            return {"kind": "bool"}
        if kind == "if":
            return self.type_of(e["then_value"], env)
        if kind == "let":
            return self.type_of(e["body"], dict(env, **{e["binder"]["name"]: e["binder"]["type"]}))
        if kind == "match":
            branch = e["branches"][0]
            return self.type_of(branch["body"], self.bound(e, branch, env))
        if kind == "call":
            return self.model.declarations[e["function"]["name"]]["result"]
        if kind == "primitive":
            return e["result"]
        if kind == "constructor":
            name = e["constructor"]["name"]
            if name in ("Option.some", "Option.none"):
                return {"kind": "option", "value": e["type_arguments"][0]}
            return {"kind": "named", "arguments": [], "member": {"name": name.rsplit(".", 1)[0]}}
        if kind == "pair":
            return {"kind": "product", "left": self.type_of(e["left"], env), "right": self.type_of(e["right"], env)}
        refuse("term-" + kind)

    def bound(self, match, branch, env):
        """The names a branch binds, with their types."""
        scrutinee = self.type_of(match["scrutinee"], env)
        constructor, binders = branch["constructor"]["name"], branch["binders"]
        if scrutinee["kind"] == "option":
            types = [scrutinee["value"]] if constructor == "Option.some" else []
        elif scrutinee["kind"] == "nat":
            types = [{"kind": "nat"}] if constructor == "Nat.succ" else []
        elif scrutinee["kind"] == "named":
            owner = self.model.declarations[scrutinee["member"]["name"]]
            found = [c for c in owner["constructors"] if scrutinee["member"]["name"] + "." + c["name"] == constructor]
            if len(found) != 1:
                refuse("match-on-unknown-constructor", constructor)
            types = found[0]["fields"]
        else:
            refuse("match-on-" + scrutinee["kind"])
        if len(types) != len(binders):
            refuse("match-binder-count", constructor)
        return dict(env, **dict(zip(binders, types)))

    # ---- definitions
    def definition(self, name):
        if name in self.done or name in self.memory or name in self.trusted:
            return
        declaration = self.model.declarations.get(name)
        if not declaration:
            refuse("call-to-undeclared", name)
        if declaration["kind"] != "definition":
            refuse("call-to-" + declaration["kind"], name)
        members = self.model.group_of(name)
        if len(members) > 1:
            return self.group(members)
        self.done[name] = ""
        parameters, env, writer = self.taken(name)
        result = declaration["result"]
        fuel = declaration.get("recursive_argument")
        recursive = name in self.model.calls(declaration["body"])
        if recursive and not fuel:
            refuse("recursion-without-fuel", name)
        if recursive and not self.all_tail(declaration["body"], {name}, True):
            # A call that is not the last thing done needs a stack as deep as the count.
            refuse("recursion-not-in-tail-position", name)
        context = {"name": name, "writer": writer, "loop": recursive, "parameters": [p["name"] for p in parameters]}
        body = self.term(declaration["body"], env, context, tail=True)
        signature = []
        for p in parameters:
            t = self.rust_type(p["type"], name)
            if p["type"] == MEMORY and not writer:
                t = "&Memory"
            signature.append("%s%s: %s" % ("mut " if recursive else "", ident(p["name"]), t))
        text = "fn f_%s(%s) -> %s {\n" % (name, ", ".join(signature), self.rust_type(result, name))
        text += ("    loop {\n        return %s;\n    }\n" % body) if recursive else ("    %s\n" % body)
        self.done[name] = text + "}"
        self.order.append(name)

    def taken(self, name):
        """A definition's parameters as the Rust takes them (a table of functions that is only
        handed on is left out), the types of all its names, and whether it gives a memory back."""
        declaration = self.model.declarations[name]
        parameters = declaration["parameters"]
        writer = holds_memory(declaration["result"])
        memories = [p for p in parameters if holds_memory(p["type"])]
        if len(memories) > 1:
            refuse("more-than-one-memory", name)
        if writer and not memories:
            refuse("memory-from-nowhere", name)
        for p in memories:
            if p["type"] != MEMORY:
                refuse("memory-parameter-inside-another-type", name)
        env = {p["name"]: p["type"] for p in parameters}
        self.linear(declaration["body"], env, set(), name)
        return [p for p in parameters if not dead(p["type"])], env, writer

    def group(self, members):
        """Definitions that call each other round in a circle, each such call the last thing
        done: one loop over a state that says which of them runs next, and with what."""
        first = members[0]
        result = self.model.declarations[first]["result"]
        state = "S_" + first
        place = {m: i for i, m in enumerate(members)}
        for m in members:
            self.done[m] = ""
        kept = {}
        for m in members:
            declaration = self.model.declarations[m]
            if declaration["result"] != result:
                refuse("circle-with-more-than-one-result-type", m)
            if not declaration.get("recursive_argument"):
                refuse("recursion-without-fuel", m)
            if not self.all_tail(declaration["body"], set(members), True):
                refuse("recursion-not-in-tail-position", m)
            parameters, env, writer = self.taken(m)
            if not writer and any(p["type"] == MEMORY for p in parameters):
                refuse("circle-that-reads-memory-and-returns-none", m)
            kept[m] = (parameters, env, writer)
        types = {m: [self.rust_type(p["type"], m) for p in kept[m][0]] for m in members}
        variants, arms, wrappers = [], [], []
        for m in members:
            parameters, env, writer = kept[m]
            context = {"name": m, "writer": writer, "loop": True, "parameters": [p["name"] for p in parameters],
                       "group": place, "state": state, "types": types}
            body = self.term(self.model.declarations[m]["body"], env, context, tail=True)
            names = [ident(p["name"]) for p in parameters]
            variants.append("    B%d(%s)," % (place[m], ", ".join(types[m])))
            arms.append("            %s::B%d(%s) => { return %s; }" % (state, place[m], ", ".join(names), body))
            wrappers.append("fn f_%s(%s) -> %s {\n    g_%s(%s::B%d(%s))\n}" % (
                m, ", ".join("%s: %s" % pair for pair in zip(names, types[m])), self.rust_type(result, m), first, state, place[m], ", ".join(names)))
        text = "enum %s {\n%s\n}\n\n" % (state, "\n".join(variants))
        text += "fn g_%s(mut state: %s) -> %s {\n    loop {\n        match state {\n%s\n        }\n    }\n}\n\n" % (
            first, state, self.rust_type(result, first), "\n".join(arms))
        self.done[first] = text + "\n\n".join(wrappers)
        self.order.append(first)

    def all_tail(self, e, name, tail):
        kind = e.get("kind")
        if kind == "call":
            if e["function"]["name"] in name and not tail:
                return False
            return all(self.all_tail(a, name, False) for a in e["arguments"])
        if kind == "if":
            return self.all_tail(e["condition"], name, False) and self.all_tail(e["then_value"], name, tail) and self.all_tail(e["else_value"], name, tail)
        if kind == "match":
            return self.all_tail(e["scrutinee"], name, False) and all(self.all_tail(b["body"], name, tail) for b in e["branches"])
        if kind == "let":
            return self.all_tail(e["value"], name, False) and self.all_tail(e["body"], name, tail)
        return all(self.all_tail(v, name, False) for v in e.values() if isinstance(v, dict)) and all(
            self.all_tail(item, name, False) for v in e.values() if isinstance(v, list) for item in v if isinstance(item, dict) and "kind" in item)

    # ---- memory is used in order: once a memory has been given to something that may
    # write, its name is spent.
    def reads_memory(self, callee):
        if callee in self.memory:
            return self.memory[callee][0] == "load"
        return not holds_memory(self.model.declarations[callee]["result"])

    def linear(self, e, env, spent, where):
        kind = e["kind"]
        if kind == "var":
            if holds_memory(env.get(e["name"], {"kind": "?"})):
                if e["name"] in spent:
                    refuse("memory-used-after-it-was-written", f"{where}: {e['name']}")
                spent.add(e["name"])
            return
        if kind == "call":
            callee = e["function"]["name"]
            if callee not in self.model.declarations:
                refuse("call-to-undeclared", callee)
            parameters = self.model.declarations[callee]["parameters"]
            if len(parameters) != len(e["arguments"]):
                refuse("call-with-the-wrong-count", callee)
            for parameter, argument in zip(parameters, e["arguments"]):
                if dead(parameter["type"]):
                    continue
                if parameter["type"] == MEMORY and self.reads_memory(callee):
                    if argument["kind"] != "var":
                        refuse("memory-read-of-an-unnamed-value", f"{where}: call of {callee}")
                    if argument["name"] in spent:
                        refuse("memory-used-after-it-was-written", f"{where}: {argument['name']}")
                else:
                    self.linear(argument, env, spent, where)
            return
        if kind in ("if", "match"):
            first = e["condition"] if kind == "if" else e["scrutinee"]
            self.linear(first, env, spent, where)
            after = set(spent)
            if kind == "if":
                branches = [(e["then_value"], env), (e["else_value"], env)]
            else:
                branches = [(b["body"], self.bound(e, b, env), set(b["binders"])) for b in e["branches"]]
            for branch in branches:
                body, inner = branch[0], branch[1]
                # A name bound here hides an outer one of the same name for this branch only.
                hidden = branch[2] if len(branch) > 2 else set()
                mine = set(spent) - hidden
                self.linear(body, inner, mine, where)
                after |= (mine - hidden) | (spent & hidden)
            spent |= after
            return
        if kind == "let":
            self.linear(e["value"], env, spent, where)
            name = e["binder"]["name"]
            before = name in spent
            spent.discard(name)
            self.linear(e["body"], dict(env, **{name: e["binder"]["type"]}), spent, where)
            spent.discard(name)
            if before:
                spent.add(name)
            return
        for key in ("arguments", "left", "right", "head", "tail"):
            value = e.get(key)
            for item in (value if isinstance(value, list) else [value] if isinstance(value, dict) else []):
                self.linear(item, env, spent, where)

    # ---- terms
    def term(self, e, env, context, tail=False):
        kind = e["kind"]
        where = context["name"]
        if kind == "var":
            if dead(env.get(e["name"])):
                # Looked in, stored or given to something that is not handing it on.
                refuse("call-through-a-pointer", f"{where}: {e['name']}")
            return ident(e["name"])
        if kind == "integer":
            representation = e["representation"]
            if representation not in FIXED:
                refuse("integer-" + representation, where)
            return "(%s%s)" % (e["value"], self.rust_type({"kind": representation}, where))
        if kind == "nat":
            if int(e["value"]) >= 1 << 64:
                refuse("natural-number-over-64-bits", where)
            return "(%su64)" % e["value"]
        if kind == "bool":
            return "true" if e["value"] else "false"
        if kind == "add":
            return "nat_add(%s, %s)" % (self.term(e["left"], env, context), self.term(e["right"], env, context))
        if kind == "if":
            then_value, else_value = self.term(e["then_value"], env, context, tail), self.term(e["else_value"], env, context, tail)
            if self.defect == "if-swapped":
                then_value, else_value = else_value, then_value
            return "(if %s { %s } else { %s })" % (self.term(e["condition"], env, context), then_value, else_value)
        if kind == "let":
            binder = e["binder"]
            inner = dict(env, **{binder["name"]: binder["type"]})
            return "{ let %s: %s = %s; %s }" % (ident(binder["name"]), self.rust_type(binder["type"], where),
                                                 self.term(e["value"], env, context), self.term(e["body"], inner, context, tail))
        if kind == "pair":
            return "(%s, %s)" % (self.term(e["left"], env, context), self.term(e["right"], env, context))
        if kind == "constructor":
            name = e["constructor"]["name"]
            arguments = [self.term(a, env, context) for a in e["arguments"]]
            if name == "Option.none":
                return "(None::<%s>)" % self.rust_type(e["type_arguments"][0], where)
            if name == "Option.some":
                return "Some(%s)" % arguments[0]
            owner, constructor = name.rsplit(".", 1)
            self.inductive(owner)
            return "T_%s::C_%s%s" % (owner, constructor, "(" + ", ".join(arguments) + ")" if arguments else "")
        if kind == "match":
            return self.match(e, env, context, tail)
        if kind == "call":
            return self.call(e, env, context, tail)
        if kind == "primitive":
            return self.primitive(e, env, context)
        if kind == "apply":
            refuse("function-value", where)
        if kind in ("cons", "nil"):
            refuse("list", where)
        refuse("term-" + kind, where)

    def match(self, e, env, context, tail):
        scrutinee_type = self.type_of(e["scrutinee"], env)
        scrutinee = self.term(e["scrutinee"], env, context)
        arms = []
        seen = set()
        for branch in e["branches"]:
            name, binders = branch["constructor"]["name"], [ident(b) for b in branch["binders"]]
            inner = self.bound(e, branch, env)
            body = self.term(branch["body"], inner, context, tail)
            seen.add(name)
            if scrutinee_type["kind"] == "option":
                pattern = "None" if name == "Option.none" else "Some(%s)" % binders[0]
            elif scrutinee_type["kind"] == "nat":
                if name == "Nat.zero":
                    pattern = "0"
                else:
                    pattern = "n_"
                    step = "n_" if self.defect == "succ-keeps-fuel" else "n_ - 1"
                    body = "{ let %s: u64 = %s; %s }" % (binders[0], step, body)
            else:
                owner = scrutinee_type["member"]["name"]
                pattern = "T_%s::C_%s%s" % (owner, name.rsplit(".", 1)[1], "(" + ", ".join(binders) + ")" if binders else "")
            arms.append("%s => %s" % (pattern, body))
        if scrutinee_type["kind"] == "option" and seen != {"Option.none", "Option.some"}:
            refuse("match-not-exhaustive", context["name"])
        if scrutinee_type["kind"] == "nat" and seen != {"Nat.zero", "Nat.succ"}:
            refuse("match-not-exhaustive", context["name"])
        if scrutinee_type["kind"] == "named":
            owner = self.model.declarations[scrutinee_type["member"]["name"]]
            if seen != {scrutinee_type["member"]["name"] + "." + c["name"] for c in owner["constructors"]}:
                refuse("match-not-exhaustive", context["name"])
        return "(match %s { %s })" % (scrutinee, ", ".join(arms))

    def call(self, e, env, context, tail):
        callee = e["function"]["name"]
        where = context["name"]
        declaration = self.model.declarations.get(callee)
        if not declaration or declaration["kind"] != "definition":
            refuse("call-to-undeclared", callee)
        reads = self.reads_memory(callee)
        if not reads and not context["writer"]:
            # The written memory would be dropped while the write itself stayed done.
            refuse("write-in-a-function-that-returns-no-memory", f"{where}: call of {callee}")
        arguments = []
        for parameter, argument in zip(declaration["parameters"], e["arguments"]):
            if dead(parameter["type"]):
                if argument["kind"] != "var" or not dead(env.get(argument["name"])):
                    refuse("call-through-a-pointer", f"{where}: call of {callee}")
                continue
            text = self.term(argument, env, context)
            if parameter["type"] == MEMORY and reads and context["writer"]:
                text = "&" + text
            arguments.append(text)
        if callee in self.memory:
            op, bits = self.memory[callee]
            self.check_memory_signature(callee, op, bits)
            return "%s%d(%s)" % (op, bits, ", ".join(arguments))
        if callee in self.trusted:
            return self.substituted(callee, declaration, arguments)
        if callee in context.get("group", ()):
            if not tail:
                refuse("recursion-not-in-tail-position", where)
            if self.defect == "block-arguments-swapped":
                types = context["types"][callee]
                same = [(i, j) for i in range(len(types)) for j in range(i + 1, len(types)) if types[i] == types[j] and types[i] != "Memory"]
                if same:
                    i, j = same[-1]
                    arguments[i], arguments[j] = arguments[j], arguments[i]
            fresh = ["a%d_" % i for i in range(len(arguments))]
            binds = "".join("let %s = %s; " % pair for pair in zip(fresh, arguments))
            return "{ %sstate = %s::B%d(%s); continue; }" % (binds, context["state"], context["group"][callee], ", ".join(fresh))
        if callee == context["name"]:
            if not tail:
                refuse("recursion-not-in-tail-position", where)
            names = [ident(n) for n in context["parameters"]]
            fresh = ["a%d_" % i for i in range(len(names))]
            binds = "".join("let %s = %s; " % (f, a) for f, a in zip(fresh, arguments))
            return "{ %s%s continue; }" % (binds, "".join("%s = %s; " % (n, f) for n, f in zip(names, fresh)))
        self.definition(callee)
        return "f_%s(%s)" % (callee, ", ".join(arguments))

    def check_memory_signature(self, callee, op, bits):
        declaration = self.model.declarations[callee]
        types = [p["type"] for p in declaration["parameters"]]
        word = {"kind": "uint%d" % bits}
        if op == "load":
            wanted, result = [MEMORY, {"kind": "uint64"}], {"kind": "option", "value": word}
        else:
            wanted, result = [MEMORY, {"kind": "uint64"}, word], {"kind": "option", "value": MEMORY}
        if types != wanted or declaration["result"] != result:
            refuse("memory-operation-with-another-signature", callee)

    def substituted(self, callee, declaration, arguments):
        row = self.trusted[callee]
        result = declaration["result"]
        passed, types = [], []
        memory = None
        for parameter, argument in zip(declaration["parameters"], arguments):
            if parameter["type"] == MEMORY:
                memory = argument
            elif parameter["type"]["kind"] in FIXED:
                passed.append(argument)
                types.append(self.rust_type(parameter["type"], callee))
            else:
                refuse("trusted-primitive-with-an-argument-that-is-not-a-number", callee)
        row["_extern"] = "    fn %s(%s)%s;" % (row["symbol"], ", ".join("a%d: %s" % (i, t) for i, t in enumerate(types)),
                                               "" if holds_memory(result) else " -> " + self.rust_type(result, callee))
        call = "unsafe { %s(%s) }" % (row["symbol"], ", ".join(passed))
        if self.defect == "drop-unlock" and "unlock" in row["symbol"]:
            call = "()"
        if result == {"kind": "option", "value": MEMORY}:
            return "{ let m_ = %s; %s; Some(m_) }" % (memory, call)
        if result == MEMORY:
            return "{ let m_ = %s; %s; m_ }" % (memory, call)
        if result["kind"] in FIXED:
            return call
        refuse("trusted-primitive-with-another-result", callee)

    def primitive(self, e, env, context):
        operation, result, where = e["operation"], e["result"], context["name"]
        arguments = [self.term(a, env, context) for a in e["arguments"]]
        types = [self.type_of(a, env) for a in e["arguments"]]
        first = types[0]["kind"] if types else None
        option_of = result["value"]["kind"] if result["kind"] == "option" else None
        checked = {"checked_add": "checked_add", "checked_subtract": "checked_sub", "checked_multiply": "checked_mul"}
        if operation in checked:
            if first not in FIXED or types[1]["kind"] != first or option_of != first:
                refuse("primitive-" + operation + "-on-" + str(first), where)
            method = checked[operation]
            if self.defect == "checked-add-wraps" and operation == "checked_add":
                return "Some(%s.wrapping_add(%s))" % (arguments[0], arguments[1])
            if self.defect == "subtract-swapped" and operation == "checked_subtract":
                arguments = arguments[::-1]
            return "%s.%s(%s)" % (arguments[0], method, arguments[1])
        if operation == "checked_quotient":
            if first not in UNSIGNED or types[1]["kind"] != first or option_of != first:
                # How a signed quotient rounds is not established here.
                refuse("primitive-checked_quotient-on-" + str(first), where)
            return "%s.checked_div(%s)" % (arguments[0], arguments[1])
        if operation == "checked_negate":
            if first not in SIGNED or option_of != first:
                refuse("primitive-checked_negate-on-" + str(first), where)
            return "%s.checked_neg()" % arguments[0]
        if operation == "checked_convert":
            if first not in FIXED or option_of not in FIXED:
                refuse("primitive-checked_convert-on-" + str(first), where)
            target = self.rust_type(result["value"], where)
            if self.defect == "convert-truncates":
                return "Some(%s as %s)" % (arguments[0], target)
            return "<%s>::try_from(%s).ok()" % (target, arguments[0])
        if operation in ("bit_and", "bit_or", "bit_xor"):
            # On a signed type the meaning of a bitwise operation is not established here.
            if first not in UNSIGNED or types[1]["kind"] != first or result["kind"] != first:
                refuse("primitive-" + operation + "-on-" + str(first), where)
            sign = {"bit_and": "&", "bit_or": "|", "bit_xor": "^"}[operation]
            if self.defect == "xor-as-or" and operation == "bit_xor":
                sign = "|"
            return "(%s %s %s)" % (arguments[0], sign, arguments[1])
        if operation == "bit_not":
            if first not in UNSIGNED or result["kind"] != first:
                refuse("primitive-bit_not-on-" + str(first), where)
            return "(!%s)" % arguments[0]
        if operation in ("shift_left", "shift_right"):
            # None unless the amount is less than the width. A signed shift is not
            # established here, so it is refused.
            if first not in UNSIGNED or types[1]["kind"] != "uint32" or option_of != first:
                refuse("primitive-" + operation + "-on-" + str(first), where)
            method = "checked_shl" if operation == "shift_left" else "checked_shr"
            if self.defect == "shift-left-as-right" and operation == "shift_left":
                method = "checked_shr"
            return "%s.%s(%s)" % (arguments[0], method, arguments[1])
        if operation in ("equal", "less_than"):
            if not (first in FIXED or first == "nat" or (first == "bool" and operation == "equal")) or types[1] != types[0] or result["kind"] != "bool":
                refuse("primitive-" + operation + "-on-" + str(first), where)
            sign = "==" if operation == "equal" else "<"
            if self.defect == "less-than-as-less-equal" and operation == "less_than":
                sign = "<="
            if self.defect == "equal-as-not-equal" and operation == "equal":
                sign = "!="
            return "(%s %s %s)" % (arguments[0], sign, arguments[1])
        if operation == "to_nat":
            if first not in UNSIGNED or result["kind"] != "nat":
                refuse("primitive-to_nat-on-" + str(first), where)
            return "(%s as u64)" % arguments[0]
        if operation == "multiply" and first == "nat" and types[1]["kind"] == "nat" and result["kind"] == "nat":
            return "nat_multiply(%s, %s)" % (arguments[0], arguments[1])
        if operation == "subtract" and first == "nat" and types[1]["kind"] == "nat" and result["kind"] == "nat":
            # Subtraction of natural numbers stops at zero.
            return "%s.saturating_sub(%s)" % (arguments[0], arguments[1])
        if operation in ("map_lookup", "map_insert"):
            refuse("map-operation-outside-the-memory-definitions", where)
        refuse("primitive-" + operation + ("-on-" + str(first) if first else ""), where)

    # ---- entries
    def entry(self, row):
        name, symbol = row["definition"], row["symbol"]
        declaration = self.model.declarations.get(name)
        if not declaration or declaration["kind"] != "definition":
            refuse("entry-not-declared", name)
        self.definition(name)
        result = declaration["result"]
        writer = holds_memory(result)
        parameters, passed = [], []
        widths = list(row["widths"]) if "widths" in row else None
        for p in declaration["parameters"]:
            if p["type"] == MEMORY:
                passed.append("memory" if writer else "&memory")
            elif dead(p["type"]):
                continue
            elif p["type"]["kind"] == "nat" and p["name"] == row.get("fuel"):
                # The count that bounds the model's loops. The Rust is given the largest, so it
                # runs as long as the original would; where the model's count would have run
                # out the model says nothing, and nothing is claimed.
                passed.append("(20u64)" if self.defect == "fuel-starts-small" else "u64::MAX")
            elif p["type"]["kind"] in FIXED:
                given = self.rust_type(p["type"], name)
                if widths is not None:
                    # The model holds every argument in 64 bits, zero above its true width.
                    if not widths or p["type"]["kind"] != "uint64" or widths[0] not in (1, 8, 16, 32, 64):
                        refuse("entry-widths-do-not-fit-the-model", name)
                    width = widths.pop(0)
                    # A C bool comes in the low byte; only its lowest bit is the value.
                    given = "u8" if width == 1 else "u%d" % width
                    passed.append("((%s as u64) & 1)" % ident(p["name"]) if width == 1 else "(%s as u64)" % ident(p["name"]))
                else:
                    passed.append(ident(p["name"]))
                parameters.append("%s: %s" % (ident(p["name"]), given))
            else:
                refuse("entry-argument-that-is-not-a-number", name)
        if widths:
            refuse("entry-widths-do-not-fit-the-model", name)
        if len(parameters) > 6:
            refuse("entry-with-more-than-six-arguments", name)
        shape = result
        unwrap = "f_%s(%s)" % (name, ", ".join(passed))
        if shape["kind"] == "option" and shape["value"]["kind"] == "named" and shape["value"]["member"]["name"] in CARRIERS:
            owner = shape["value"]["member"]["name"]
            returned, trapped = self.carrier(owner)
            bits = row.get("returns", 64)
            if bits not in (0, 1, 8, 16, 32, 64):
                refuse("entry-widths-do-not-fit-the-model", name)
            value = "()" if bits == 0 else "((value & 1) as u8)" if bits == 1 else "(value as u%d)" % bits
            zero = "()" if bits == 0 else "0"
            # A trap in the model is the function's own trap: the machine stops, as it does
            # where the model says nothing.
            body = ("match %s { Some(T_%s::C_%s(_memory, value)) => %s, Some(T_%s::C_%s) => %s, None => stop() }"
                    % (unwrap, owner, returned, value, owner, trapped, zero if self.defect == "trapped-returns-zero" else "stop()"))
            return ("/// `%s`, from the checked model's `%s` (translator's own hash %s, not a LexLean declaration ID).\n#[no_mangle]\npub unsafe extern \"C\" fn %s(%s)%s {\n"
                    "    let memory = Memory(());\n    let _ = &memory;\n    %s\n}" % (symbol, name, self.model.identity(name), symbol, ", ".join(parameters),
                                                                                     "" if bits == 0 else " -> u8" if bits == 1 else " -> u%d" % bits, body))
        if shape["kind"] == "option":
            unwrap = "(match %s { Some(value) => value, None => stop() })" % unwrap
            shape = shape["value"]
        if shape == MEMORY:
            returns, body = "", "let _memory: Memory = %s;" % unwrap
        elif shape["kind"] == "product" and shape["left"] == MEMORY and shape["right"]["kind"] in FIXED:
            returns, body = " -> " + self.rust_type(shape["right"], name), "let (_memory, value) = %s; value" % unwrap
        elif shape["kind"] in FIXED:
            returns, body = " -> " + self.rust_type(shape, name), unwrap
        else:
            refuse("entry-with-another-result", name)
        return ("/// `%s`, from the checked model's `%s` (translator's own hash %s, not a LexLean declaration ID).\n#[no_mangle]\npub unsafe extern \"C\" fn %s(%s)%s {\n"
                "    let memory = Memory(());\n    let _ = &memory;\n    %s\n}" % (symbol, name, self.model.identity(name), symbol, ", ".join(parameters), returns, body))

    def prelude(self):
        lines = [
            "/// The model's memory. It has no size; the machine's own memory stands behind it.",
            "/// It cannot be copied, so a write always has exactly one memory to follow it.",
            "struct Memory(());",
            "",
            "/// Where the model answers none it makes no claim, and the machine stops.",
            "#[inline(never)]",
            "#[cold]",
            "fn stop() -> ! {",
            "    #[cfg(target_arch = \"x86_64\")]",
            "    unsafe { core::arch::asm!(\"ud2\", options(noreturn, nomem, nostack)) }",
            "    #[cfg(not(target_arch = \"x86_64\"))]",
            "    loop {}",
            "}",
            "",
            "#[inline(always)]",
            "fn nat_add(left: u64, right: u64) -> u64 { match left.checked_add(right) { Some(sum) => sum, None => stop() } }",
            "#[inline(always)]",
            "fn nat_multiply(left: u64, right: u64) -> u64 { match left.checked_mul(right) { Some(product) => product, None => stop() } }",
            "",
        ]
        for bits in (8, 16, 32, 64):
            read_bits = 8 if (self.defect == "load16-reads-8" and bits == 16) else bits
            order = "from_be" if self.defect == "load-big-endian" else "from_le"
            read = "u%d::%s(unsafe { core::ptr::read_unaligned(address as *const u%d) })" % (read_bits, order, read_bits)
            if read_bits != bits:
                read = "(%s as u%d)" % (read, bits)
            lines += ["#[inline(always)]",
                      "fn load%d(_memory: &Memory, address: u64) -> Option<u%d> { Some(%s) }" % (bits, bits, read)]
        for bits in (8, 16, 32, 64):
            write_bits = 16 if (self.defect == "store32-writes-16" and bits == 32) else bits
            value = "value.to_le()" if write_bits == bits else "(value as u%d).to_le()" % write_bits
            lines += ["#[inline(always)]",
                      "fn store%d(memory: Memory, address: u64, value: u%d) -> Option<Memory> { unsafe { core::ptr::write_unaligned(address as *mut u%d, %s) }; Some(memory) }"
                      % (bits, bits, write_bits, value)]
        return "\n".join(lines)


RUST_WORDS = {"as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop",
              "match", "mod", "move", "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type",
              "unsafe", "use", "where", "while", "async", "await", "dyn", "abstract", "become", "box", "do", "final", "macro", "override",
              "priv", "typeof", "unsized", "virtual", "yield", "try", "gen"}


def ident(name):
    if not name.replace("_", "a").isalnum() or name[0].isdigit():
        refuse("name-that-is-not-plain", name)
    return "v_" + name


def rust(snapshot, memory_table, entries, trusted, defect=None):
    """The Rust file, and for each entry either its content address or its named cause."""
    model = Model(snapshot)
    if memory_table.get("compiler_semantics_id") != model.compiler:
        # The eight were pinned under another compiler: their meaning is not known to be the same.
        refuse("memory-table-pinned-under-another-compiler", str(model.compiler))
    translator = Translator(model, memory_table, trusted, defect)
    wrappers, report = [], []
    for row in entries:
        kept = (dict(translator.done), list(translator.order))
        try:
            wrappers.append(translator.entry(row))
            report.append({"definition": row["definition"], "symbol": row["symbol"], "translated": True, "id": model.identity(row["definition"]), "id_kind": ID_KIND})
        except Refused as refused:
            translator.done, translator.order = kept
            cause = str(refused).split(":", 1)
            report.append({"definition": row["definition"], "symbol": row["symbol"], "translated": False,
                           "cause": cause[0], "where": cause[1].strip() if len(cause) > 1 else ""})
    externs = [row["_extern"] for row in translator.trusted.values() if "_extern" in row]
    parts = ["// Translated from a checked LexLean model, tested against the original.",
             "// Not projected, certified, verified or built by LexLean. Do not edit: translate again.",
             "#![no_std]", "#![allow(non_snake_case, non_camel_case_types, unused_parens, unused_braces, unused_mut, unused_variables, dead_code, unreachable_code, clippy::all)]",
             "", translator.prelude(), ""]
    if externs:
        parts += ["// The trusted base: routines this code calls and does not contain.", "extern \"C\" {"] + sorted(externs) + ["}", ""]
    parts += [translator.done[name] + "\n" for name in translator.order]
    parts += [wrapper + "\n" for wrapper in wrappers]
    return "\n".join(parts), report


def module(snapshot, root, defect=None, bundled=False):
    """A module with `pub fn run` for a model over numbers alone. Returns (text, address).
    bundled: the snapshot is a bundle's, its own names under lane.through's f<n>x_ prefix."""
    model = Model(snapshot, bundled)
    translator = Translator(model, None, [], defect)
    declaration = model.declarations.get(root)
    if not declaration or declaration["kind"] != "definition":
        refuse("entry-not-declared", root)
    for p in declaration["parameters"] + [{"name": "result", "type": declaration["result"]}]:
        if p["type"]["kind"] not in UNSIGNED:
            refuse("entry-argument-that-is-not-a-number", root)
    translator.definition(root)
    parameters = ", ".join("%s: %s" % (ident(p["name"]), translator.rust_type(p["type"], root)) for p in declaration["parameters"])
    passed = ", ".join(ident(p["name"]) for p in declaration["parameters"])
    parts = ["// Translated from a checked LexLean model, tested against the original.",
             "// Not projected, certified, verified or built by LexLean. Do not edit: translate again.",
             "#![allow(non_snake_case, non_camel_case_types, unused_parens, unused_braces, unused_mut, unused_variables, dead_code, unreachable_code, clippy::all)]",
             "", translator.prelude(), ""]
    parts += [translator.done[name] + "\n" for name in translator.order]
    parts += ["/// The model's `%s` (translator's own hash %s, not a LexLean declaration ID)." % (root, model.identity(root)),
              "#[inline(always)]",
              "pub fn run(%s) -> %s {\n    f_%s(%s)\n}" % (parameters, translator.rust_type(declaration["result"], root), root, passed)]
    return "\n".join(parts) + "\n", model.identity(root)


def main(argv):
    if len(argv) >= 5 and argv[1] == "module":
        defect = argv[argv.index("--defect") + 1] if "--defect" in argv else None
        if defect and defect not in DEFECTS:
            sys.exit("no such planted defect: " + defect)
        with open(argv[2], encoding="utf-8") as handle:
            snapshot = json.load(handle)
        try:
            text, address = module(snapshot, argv[3], defect)
        except Refused as refused:
            print(json.dumps({"refused": str(refused)}))
            return 1
        with open(argv[4], "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print(json.dumps({"root": argv[3], "id": address, "id_kind": ID_KIND}))
        return 0
    if len(argv) == 3 and argv[1] == "ids":
        with open(argv[2], encoding="utf-8") as handle:
            model = Model(json.load(handle))
        print(json.dumps({"id_kind": ID_KIND, "compiler_semantics_id": model.compiler,
                          "definitions": {name: model.identity(name) for name, d in model.declarations.items() if d["kind"] == "definition"}}, indent=1))
        return 0
    if len(argv) >= 6 and argv[1] == "rust":
        options = argv[6:]
        trusted, defect = [], None
        while options:
            if options[0] == "--trusted":
                with open(options[1], encoding="utf-8") as handle:
                    trusted = json.load(handle)["primitives"]
            elif options[0] == "--defect":
                if options[1] not in DEFECTS:
                    sys.exit("no such planted defect: " + options[1])
                defect = options[1]
            else:
                sys.exit(__doc__)
            options = options[2:]
        with open(argv[2], encoding="utf-8") as handle:
            snapshot = json.load(handle)
        with open(argv[3], encoding="utf-8") as handle:
            memory_table = json.load(handle)
        with open(argv[4], encoding="utf-8") as handle:
            entries = json.load(handle)["entries"]
        try:
            text, report = rust(snapshot, memory_table, entries, trusted, defect)
        except Refused as refused:
            print(json.dumps({"refused": str(refused)}))
            return 1
        with open(argv[5], "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print(json.dumps(report, indent=1))
        return 0 if all(row["translated"] for row in report) else 1
    sys.exit(__doc__)


if __name__ == "__main__":
    # A function of many blocks is a long chain of definitions: give the walk room.
    for megabytes in (512, 256, 128, 64, 32):
        try:
            threading.stack_size(megabytes * 1024 * 1024)
            break
        except ValueError:
            continue
    answer = []
    worker = threading.Thread(target=lambda: answer.append(main(sys.argv)))
    worker.start()
    worker.join()
    sys.exit(answer[0] if answer else 1)
