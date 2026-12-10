"""A function's translator hash is the same from a bundle as from its own project.

lane.through puts many functions in one LexLean model, each one's own definitions under a prefix
f<n>x_ (shared definitions keep their names). The translator's hash must not depend on that
prefix, or the same function would get another hash whenever the bundles change. A stand-in
model: a shared definition, a function's own helper, an inductive's constructor, a circle of two
definitions and the root; renamed as lane.through renames, then hashed both ways.

    python3 bundle_hash_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import translate  # noqa: E402

U64 = {"kind": "uint64"}


def var(name):
    return {"kind": "var", "name": name}


def call(name, *arguments):
    return {"kind": "call", "function": {"name": name}, "arguments": list(arguments)}


def add(a, b):
    return {"kind": "primitive", "operation": "add", "arguments": [a, b], "result": U64}


def definition(name, parameters, body):
    return {"kind": "definition", "name": name, "parameters": [{"name": p, "type": U64} for p in parameters],
            "result": U64, "body": body, "axioms": []}


def model(own_prefix, constant):
    """A function's model; its own definitions named under own_prefix, as lane.through does."""
    own = lambda name: own_prefix + name  # noqa: E731
    declarations = [
        definition("shared_step", ["x"], add(var("x"), {"kind": "integer", "representation": "uint64", "value": "1"})),
        definition(own("helper"), ["x"], add(call("shared_step", var("x")),
                                             {"kind": "integer", "representation": "uint64", "value": str(constant)})),
        definition(own("even"), ["n"], call(own("odd"), var("n"))),
        definition(own("odd"), ["n"], call(own("even"), var("n"))),
        definition(own("tagged"), ["x"], {"kind": "match", "scrutinee": var("x"), "branches": [
            {"binders": [], "constructor": {"name": own("Shape") + ".point"}, "body": var("x")}]}),
        definition(own("root"), ["a"], add(call(own("helper"), var("a")), call(own("even"), var("a")))),
    ]
    return {"spec": translate.SNAPSHOT_SPEC, "modules": [{"semantic": {"spec": translate.MODULE_SPEC, "declarations": declarations}}]}


def main():
    alone = translate.Model(model("", 7))
    failures = []
    for prefix in ("f0x_", "f3x_", "f12x_"):
        bundle = translate.Model(model(prefix, 7), bundled=True)
        for name in ("helper", "even", "odd", "tagged", "root"):
            if bundle.identity(prefix + name) != alone.identity(name):
                failures.append(f"{prefix}{name}: the bundle's hash differs from its own project's")
    # Normalising the prefix must not make two different functions one.
    other = translate.Model(model("f1x_", 8), bundled=True)
    if other.identity("f1x_root") == alone.identity("root"):
        failures.append("a different function took the same hash")
    # Outside a bundle nothing is renamed: a name that looks like a prefix keeps it.
    looks = translate.Model(model("f5x_", 7))
    if looks.plain({"f5x_a": "f5x_b"}) != {"f5x_a": "f5x_b"}:
        failures.append("a model not from a bundle had its names changed")
    for failure in failures:
        print("FAILED: " + failure)
    if failures:
        sys.exit(1)
    print("bundle hash: a function's hash is the same from 3 bundles as from its own project; "
          "a different function keeps a different hash")


if __name__ == "__main__":
    main()
