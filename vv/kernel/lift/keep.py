#!/usr/bin/env python3
"""Verdict rows kept where a cache eviction cannot reach them: the branch results/kernel-rows,
shared with the modelled lane. Layout `lane/<key[0:2]>/<key>.tsv`, one file a row, one line of
tab-separated cells, so parallel jobs never write the same file.

A row's key is sha256 (first 32 hex) of what its answer depends on: the lane's own code (the
lifter, which holds the side-by-side harness, and the lane), the LexLean release, and the model's
address (sha256 of the model's text as the lane wrote it). A row is names, counts and verdicts:
no model text, no kernel code. A test result, not a proof.

    keep.py code LIFTDIR                       the code key: every tool's version, the configuration, the lifter
    keep.py address FOLDER CODE                a verdict's address: the code key and the three files it rests on
    keep.py load STORE CODE TAG ROWSDIR        rows of this code and release into ROWSDIR/<address>.json
    keep.py save STORE CODE TAG ROWSDIR RUN    settled rows in ROWSDIR written to the store; a row there stays
    keep.py oldname LIFTDIR TAG                the earlier single-file store's path
    keep.py old FILE.tsv ROWSDIR               rows from the earlier single-file store (results/lane)
"""
import hashlib
import json
import os
import sys

NL, TAB = chr(10), chr(9)
LANE = "lane"
CELLS = ["key", "address", "code", "lexlean", "symbol", "source", "checked", "differential", "defect",
         "projected_lines", "unsafe_projected", "entry_lines", "unsafe_entry", "raw_pointers", "seconds", "run", "inputs"]
COUNTS = ("projected_lines", "unsafe_projected", "entry_lines", "unsafe_entry", "raw_pointers")
FLOATS = ("seconds",)


# Everything besides the model's own files that could change a verdict, each by its exact
# version: LexLean (its tag and its binary's sha256: the translation rules are in it), Lean,
# Rust, Debian's snapshot (which gives clang), the kernel configuration's sha256, and the whole
# text of the lifter and the lane. Any of them different, and every earlier row is a miss.
TOOLS = ("LEXLEAN_TAG", "LEXLEAN_BIN_SHA256", "LEAN_TOOLCHAIN", "RUST_VERSION", "DEBIAN_SNAPSHOT", "LANE_CONFIG_SHA256")


def code(lift_dir):
    digest = hashlib.sha256()
    for name in TOOLS:
        digest.update(("%s=%s;" % (name, os.environ.get(name, ""))).encode())
    for part in ("lift.py", "lane.py"):
        with open(os.path.join(lift_dir, part), "rb") as handle:
            digest.update(part.encode() + b"\0" + hashlib.sha256(handle.read()).digest())
    return digest.hexdigest()[:32]


def verdict_address(folder, code_key):
    """A verdict's address: the tools (code_key) and the three files it rests on, the model's text,
    the program that runs it beside the original, and the original alone (the function's own
    code, as the configuration and compiler made it)."""
    digest = hashlib.sha256(("code=%s;" % code_key).encode())
    for part in ("parts.json", "differ.rs", "original.ll"):
        path = os.path.join(folder, part)
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                digest.update(part.encode() + b"\0" + hashlib.sha256(handle.read()).digest())
    return digest.hexdigest()


def key(code_key, tag, address):
    return hashlib.sha256(("%s %s %s" % (code_key, tag, address)).encode()).hexdigest()[:32]


def settled(row):
    return row.get("checked") == "kernel-checked" and str(row.get("differential", "")).endswith(" differ")


def put(rows_dir, address, row):
    path = os.path.join(rows_dir, address + ".json")
    if os.path.exists(path) or not settled(row):
        return 0
    kept = {k: row[k] for k in CELLS[4:] if k != "run" and row.get(k, "") != ""}
    for count in COUNTS:
        if count in kept and str(kept[count]).lstrip("-").isdigit():
            kept[count] = int(kept[count])
    for name in FLOATS:
        try:
            kept[name] = float(kept[name])
        except (KeyError, ValueError):
            kept.pop(name, None)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(kept, handle)
    return 1


def main(argv):
    what = argv[1]
    if what == "code":
        print(code(argv[2]))
        return 0
    if what == "address":
        print(verdict_address(argv[2], argv[3]))
        return 0
    if what == "oldname":
        # The earlier single-file store's path for this code and release.
        digest = hashlib.sha256()
        for part in ("lift.py", "lane.py"):
            with open(os.path.join(argv[2], part), "rb") as handle:
                digest.update(hashlib.sha256(handle.read()).digest())
        print("lane/%s-%s.tsv" % (argv[3], digest.hexdigest()[:16]))
        return 0
    if what == "load":
        store, code_key, tag, rows_dir = argv[2:6]
        os.makedirs(rows_dir, exist_ok=True)
        added = 0
        for where, _, names in os.walk(os.path.join(store, LANE)):
            for name in names:
                if name.endswith(".tsv"):
                    with open(os.path.join(where, name), encoding="utf-8") as handle:
                        row = dict(zip(CELLS, handle.read().rstrip(NL).split(TAB)))
                    if row.get("code") == code_key and row.get("lexlean") == tag:
                        added += put(rows_dir, row["address"], row)
        print("rows from the store: %d" % added)
        return 0
    if what == "old":
        path, rows_dir = argv[2:4]
        os.makedirs(rows_dir, exist_ok=True)
        added = 0
        with open(path, encoding="utf-8") as handle:
            lines = [l for l in handle.read().split(NL) if l and not l.startswith("#")]
        header = lines[0].split(TAB) if lines else []
        for line in lines[1:]:
            row = dict(zip(header, line.split(TAB)))
            added += put(rows_dir, row["address"], row)
        print("rows from the earlier store: %d" % added)
        return 0
    if what == "save":
        store, code_key, tag, rows_dir, run = argv[2:7]
        written = 0
        for entry in sorted(os.listdir(rows_dir)) if os.path.isdir(rows_dir) else []:
            if not entry.endswith(".json"):
                continue
            address = entry[:-5]
            with open(os.path.join(rows_dir, entry), encoding="utf-8") as handle:
                row = json.load(handle)
            if not settled(row):
                continue
            k = key(code_key, tag, address)
            path = os.path.join(store, LANE, k[:2], k + ".tsv")
            if os.path.exists(path):
                continue
            row = {c: str(row.get(c, "")).replace(TAB, " ").replace(NL, " ") for c in CELLS}
            row.update({"key": k, "address": address, "code": code_key, "lexlean": tag, "run": run})
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline=NL) as handle:
                handle.write(TAB.join(row[c] for c in CELLS) + NL)
            written += 1
        print("rows written: %d" % written)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
