#!/usr/bin/env python3
"""The hand-written base's LexLean declaration IDs, as a language-1.2 build publishes them.

    base_ids.py WORK

`lexlean build` of the prelude and base.lex, then every file under the build root that is a
`lexlean/declarations/...` artifact is read, and the entries naming a base_ routine are printed
with their `blake3:` IDs. Only a build publishes these (0.4.6: not `check`, `snapshot` or
`lean-modules`), and a build elaborates through Lean, so this runs in CI only. Exits 1 when the
build fails or no base routine has an ID: a row is never given a hash in place of one.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import module  # noqa: E402
import run  # noqa: E402

NAMES = ("base_kfree", "base_kmalloc", "base_kzalloc", "base_mutex_lock", "base_mutex_unlock", "base_sound")


def entries(node, found):
    """Every object that names a base routine and carries a blake3 value, wherever it sits."""
    if isinstance(node, dict):
        names = [value for value in node.values() if isinstance(value, str) and value.split(".")[-1] in NAMES]
        ids = {key: value for key, value in node.items() if isinstance(value, str) and value.startswith("blake3:")}
        if names and ids:
            found.append((names[0].split(".")[-1], ids))
        for value in node.values():
            entries(value, found)
    elif isinstance(node, list):
        for value in node:
            entries(value, found)


def main():
    text = module.module([open(os.path.join(HERE, "base.lex"), encoding="utf-8").read()])
    folder, ok, said = run.project(sys.argv[1], "base", text)
    if not ok:
        raise SystemExit("the base does not pass lexlean check: " + said[-300:])
    built = subprocess.run(["lexlean", "build", "--all"], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(built.stdout[-1500:])
    if built.returncode != 0:
        raise SystemExit("lexlean build failed; no declaration ID is read")
    found, kinds = [], set()
    for root, _, files in os.walk(folder):
        for name in files:
            if not name.endswith(".json"):
                continue
            path = os.path.join(root, name)
            try:
                data = json.load(open(path, encoding="utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            spec = data.get("spec", "") if isinstance(data, dict) else ""
            if spec.startswith("lexlean/declarations/"):
                kinds.add(os.path.relpath(path, folder) + " (" + spec + ")")
                entries(data, found)
    print("Declarations artifacts: " + (", ".join(sorted(kinds)) or "NONE FOUND"))
    print("| Declaration | Field | ID |" + chr(10) + "|---|---|---|")
    seen = set()
    for name, ids in found:
        for field, value in sorted(ids.items()):
            if (name, field, value) not in seen:
                seen.add((name, field, value))
                print(f"| {name} | {field} | {value} |")
    missing = [name for name in NAMES if name not in {name for name, _ in found}]
    if missing:
        raise SystemExit("no declaration ID found for: " + ", ".join(missing))


if __name__ == "__main__":
    main()
