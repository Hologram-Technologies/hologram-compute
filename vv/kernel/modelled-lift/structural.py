#!/usr/bin/env python3
"""Structural κ of lifted models: identical structure addressed once.

    structural.py LIFTED.json OUT.tsv > table.md

The κ of a model is BLAKE3 over its text with every name the model itself makes (its own
definition names, block names, parameters, let and match binders, globals) replaced by its
position of first appearance. What the text means beyond its own names is kept: the prelude's
names, constructors, types, primitive operations, numbers, and each call boundary as its import
id (the callee's symbol, hashed) with its six registers. Two functions with one structural κ are
one model up to renaming, so one certification serves both.

OUT.tsv: census key, symbol, structural κ. It stays in the run (and the runner's κ store).

Planted defect: two lifted texts that differ only in names must get one κ; one changed constant
must part them. Hand-written test code: nothing here is proved.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kstore  # noqa: E402
import module  # noqa: E402

TOKEN = re.compile(r"@@[^@]*@@|[A-Za-z_][\w.]*|-?\d+|\S")
FIXED = {"match", "let", "if", "then", "else", "prim", "ctor", "definition", "name", "parameters",
         "result", "body", "axioms", "recursive_argument", "Quot.sound", "propext", "memory",
         "callbacks", "imports", "fuel", "Nat", "Bool", "Map", "Fn", "Option", "Ran", "true", "false",
         "UInt8", "UInt16", "UInt32", "UInt64"}


def vocabulary():
    known = set(FIXED)
    prelude = module.prelude()
    known.update(re.findall(r"name: (\w+),", prelude))
    return known


KNOWN = None


def normal(text, template=0):
    """template 0: names by position. 1: also every number but an import id (constants as
    parameters, callees kept). 2: every number, import ids too (callees as parameters)."""
    global KNOWN
    if KNOWN is None:
        KNOWN = vocabulary()
    names, out, after_prim = {}, [], False
    for token in TOKEN.findall(text):
        if re.fullmatch(r"[A-Za-z_][\w.]*", token) and not after_prim and "." not in token and token not in KNOWN:
            token = names.setdefault(token, f"_{len(names)}")
        elif template and re.fullmatch(r"-?\d+", token):
            is_import = len(out) >= 2 and out[-2] == "imports" and out[-1] == "("
            if template == 2 or not is_import:
                token = "#"
        after_prim = token == "prim"
        out.append(token)
    return " ".join(out)


def kappa_of(text, template=0):
    return kstore.kappa(normal(text, template).encode())


def planted():
    one = "definition{ name: k_f_u1, body: (let v3 : UInt64 := (kAdd v1 (5 : UInt64)); v3) }"
    two = "definition{ name: k_g_u9, body: (let v8 : UInt64 := (kAdd v2 (5 : UInt64)); v8) }"
    three = "definition{ name: k_g_u9, body: (let v8 : UInt64 := (kAdd v2 (6 : UInt64)); v8) }"
    return kappa_of(one) == kappa_of(two) and kappa_of(two) != kappa_of(three)


def main():
    lifted = json.load(open(sys.argv[1], encoding="utf-8"))
    rows, classes = [], {}
    for record in lifted:
        k = kappa_of(record["text"])
        rows.append((record.get("key", ""), record["symbol"], k))
        classes.setdefault(k, []).append(record)
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as out:
        out.write("".join(f"{key}\t{symbol}\t{k}\n" for key, symbol, k in rows))
    shared = [members for members in classes.values() if len(members) > 1]
    in_shared = sum(len(members) for members in shared)
    print(f"### Structural κ of the lifted models ({len(rows):,} functions)")
    print()
    print("| | Count |")
    print("|---|---|")
    print(f"| Functions lifted | {len(rows):,} |")
    print(f"| Distinct structural κ (certifications needed) | {len(classes):,} |")
    print(f"| Functions in a class of two or more | {in_shared:,} |")
    print(f"| Classes of two or more | {len(shared):,} |")
    print()
    print("| Largest classes | Functions | Lines of model | One of them |")
    print("|---|---|---|---|")
    for members in sorted(shared, key=len, reverse=True)[:15]:
        print(f"| {kstore.kappa(normal(members[0]['text']).encode())[:19]} | {len(members):,} | {members[0]['text'].count(chr(10)) + 1} | `{members[0]['symbol']}` |")
    print()
    # measured only: constants as parameters (one template certified for many constant sets)
    print("| Constants taken out (measured only) | Distinct templates | Functions in a class of two or more | Classes of two or more |")
    print("|---|---|---|---|")
    for mode, label in ((1, "every number but the callee"), (2, "every number, the callee too")):
        groups = {}
        for record in lifted:
            groups.setdefault(kappa_of(record["text"], mode), []).append(record)
        many = [g for g in groups.values() if len(g) > 1]
        print(f"| {label} | {len(groups):,} | {sum(len(g) for g in many):,} | {len(many):,} |")
    print()
    # exhaustive comparison: arguments totalling at most 16 bits, and no memory read or write
    small = [r for r in lifted if sum(r.get("widths", [64])) <= 16 and not r.get("accesses") and not r.get("pointers")]
    print(f"Functions whose arguments total at most 16 bits and that touch no memory (each can be compared on every input): {len(small):,}"
          + (f", in {len({kappa_of(r['text']) for r in small}):,} structural classes." if small else "."))
    print(f"Planted defect (two texts differing only in names, one differing in a constant): {'one κ and two κ, as they must' if planted() else 'NOT AS THEY MUST'}.")
    if not planted():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
