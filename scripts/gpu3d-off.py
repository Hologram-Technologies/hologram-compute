#!/usr/bin/env python3
"""Fails if hologram-hv's `gpu3d` feature is on in any build but the one that tests it.

The feature links a C renderer that reads a guest's drawing commands inside the engine's own
process. Until that renderer runs in a process of its own it is for CI only, so: no default
feature set reaches it, no crate of this workspace asks for it, and no workflow but the one
that tests it names it or builds with every feature on.

Reads `cargo metadata --format-version 1 --no-deps` on standard input.
"""
import json
import pathlib
import re
import sys

FEATURE = "gpu3d"
CRATE = "hologram-hv"
# The one workflow that builds the feature, to test it.
TESTS_IT = {"hv-gpu.yml", "gpu3d-off.yml"}

bad = []
meta = json.load(sys.stdin)
for p in meta["packages"]:
    feats = p["features"]
    # Everything `default` turns on, followed through the crate's own features.
    seen, todo = set(), ["default"]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo.extend(feats.get(f, []))
    if p["name"] == CRATE and FEATURE in seen:
        bad.append(f"{CRATE}: `{FEATURE}` is reached from its default features")
    for name, turns_on in feats.items():
        for t in turns_on:
            if re.fullmatch(rf"{CRATE}\??/{FEATURE}", t):
                bad.append(f"{p['name']}: feature `{name}` turns on {t}")
    for d in p["dependencies"]:
        if d["name"] == CRATE and FEATURE in d.get("features", []):
            bad.append(f"{p['name']}: depends on {CRATE} with `{FEATURE}`")

for w in sorted(pathlib.Path(".github/workflows").glob("*.y*ml")):
    if w.name in TESTS_IT:
        continue
    for n, line in enumerate(w.read_text(encoding="utf-8").splitlines(), 1):
        code = line.split("#", 1)[0]
        if FEATURE in code:
            bad.append(f"{w}:{n}: names `{FEATURE}`")
        if "--all-features" in code:
            bad.append(f"{w}:{n}: builds with every feature on, which turns on `{FEATURE}`")

for b in bad:
    print(f"::error::{b}")
print(f"{len(bad)} place(s) turn `{FEATURE}` on outside its own test")
sys.exit(1 if bad else 0)
