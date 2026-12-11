#!/usr/bin/env python3
"""Verdict rows kept where a cache eviction cannot reach them: the branch results/kernel-rows,
shared with the modelled lane. In the UOR Containers forms: one row is one canonical DAG-CBOR
block (at most 262,144 bytes), named by its own CID, at `lane/<cid[7:9]>/<cid>.cbor`, and read
back only after its bytes are hashed again and found canonical. All encoding is done by `kappa`
(KAPPA_BIN), so this lane and every reader share one encoder.

The reuse key folds into the block. The code key is the CID of the block of every tool's exact
version (LexLean's tag and binary, Lean, Rust, Debian's snapshot, the kernel configuration) and
the raw CIDs of the lifter and the lane; a verdict's address is the CID of the block linking the
code key and the three files the verdict rests on. Any of them different, and a row is a miss.
A row is names, counts, verdicts, CIDs and a run id: no model text, no kernel code. A test
result, not a proof. Rows written earlier as tab-separated text stay on the branch for the
commits that wrote them; this form never reads them (their code keys can never match).

    keep.py code LIFTDIR                       the code key (a CID)
    keep.py reuse LIFTDIR                      the code key's inputs, as JSON (ROWSDIR/reuse.json for save)
    keep.py address FOLDER CODE                a verdict's address (a CID)
    keep.py load STORE CODE TAG ROWSDIR        rows of this code and release into ROWSDIR/<address>.json
    keep.py save STORE CODE TAG ROWSDIR RUN    settled rows in ROWSDIR written to the store; a row there stays
                                               (ROWSDIR/reuse.json must be the code key's inputs)
    keep.py refused-load STORE BINSHA OUT      the refused-models register for this LexLean binary, as
                                               {model CID: entry} in OUT; and in OUT.heavy, from any
                                               binary, the models that passed 6 GB or 600 s (an order hint)
    keep.py refused-save STORE DIR RUN         new register entries in DIR (one JSON each) written to the store

The refused-models register, beside the rows at `refused/<cid[7:9]>/<cid>.cbor`, shared by both
lanes: one block a model that LexLean refused, or that passed a time or memory ceiling, on one
exact LexLean binary (spec hologram/kernel-refused/1: the model's raw CID, the binary's sha256,
the verdict, why, its peak and seconds, the run). Such a model is not built again on that
binary; a new binary retries it. Hashes, verdicts and run ids only.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

LANE = "lane"
REFUSED = "refused"
REFUSED_SPEC = "hologram/kernel-refused/1"
FIELDS = ["symbol", "source", "checked", "differential", "defect", "projected_lines", "unsafe_projected",
          "entry_lines", "unsafe_entry", "raw_pointers", "seconds", "inputs", "defect_in", "defect_kind"]
COUNTS = ("projected_lines", "unsafe_projected", "entry_lines", "unsafe_entry", "raw_pointers")
FLOATS = ("seconds",)

# Everything besides the model's own files that could change a verdict, each by its exact version.
TOOLS = ("LEXLEAN_TAG", "LEXLEAN_BIN_SHA256", "LEAN_TOOLCHAIN", "RUST_VERSION", "DEBIAN_SNAPSHOT", "LANE_CONFIG_SHA256")


def kappa(*words, check=True):
    binary = os.environ.get("KAPPA_BIN")
    if not binary:
        sys.exit("keep.py: KAPPA_BIN is not set: rows and keys are written by kappa alone")
    done = subprocess.run([binary, *words], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and done.returncode != 0:
        sys.exit("keep.py: kappa %s: %s" % (words[0], done.stderr.strip()))
    return done


def masked(text):
    """LexLean's words with anything that could quote a model taken out: every `backtick span`,
    and any token over 40 characters. Only codes and plain words reach a branch or artifact."""
    import re
    text = re.sub(r"`[^`]*`", "`...`", str(text))
    return re.sub(r"\S{41,}", "...", text)


def link(cid):
    return {"/": cid}


def block(value, out=None):
    """The CID of `value` as one canonical DAG-CBOR block (DAG-JSON in, links as {"/": CID});
    the block's bytes are written to `out` if given."""
    with tempfile.TemporaryDirectory() as work:
        source = os.path.join(work, "v.json")
        with open(source, "w", encoding="utf-8") as handle:
            json.dump(value, handle, separators=(",", ":"))
        return kappa("from-json", source, out or os.path.join(work, "v.cbor")).stdout.strip()


def reuse(lift_dir):
    """The reuse key's inputs, as they go into every row."""
    inputs = {name: os.environ.get(name, "") for name in TOOLS}
    for part in ("lift.py", "lane.py"):
        inputs[part] = link(kappa("of", os.path.join(lift_dir, part)).stdout.strip())
    return inputs


def code(lift_dir):
    return block(reuse(lift_dir))


def verdict_address(folder, code_key):
    """A verdict's address: the code key and the three files it rests on, the model's text, the
    program that runs it beside the original, and the original alone (the function's own code, as
    the configuration and compiler made it)."""
    value = {"code": link(code_key)}
    for role, part in (("model", "parts.json"), ("entry", "differ.rs"), ("original", "original.ll")):
        path = os.path.join(folder, part)
        if os.path.isfile(path):
            value[role] = link(kappa("of", path).stdout.strip())
    return block(value)


def settled(row):
    return row.get("checked") == "kernel-checked" and str(row.get("differential", "")).endswith(" differ")


def put(rows_dir, address, row):
    path = os.path.join(rows_dir, address + ".json")
    if os.path.exists(path) or not settled(row):
        return 0
    kept = {k: row[k] for k in FIELDS if row.get(k, "") not in ("", None)}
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


def read_rows(store):
    """Every row block on the branch, each read only if its bytes are its name and canonical."""
    for where, _, names in os.walk(os.path.join(store, LANE)):
        for name in sorted(names):
            if not name.endswith(".cbor"):
                continue
            done = kappa("to-json", os.path.join(where, name), name[:-5], check=False)
            if done.returncode != 0:
                print("refused: %s: %s" % (name, done.stderr.strip()), file=sys.stderr)
                continue
            yield json.loads(done.stdout)


def main(argv):
    what = argv[1] if len(argv) > 1 else ""
    if what == "code":
        print(code(argv[2]))
        return 0
    if what == "reuse":
        print(json.dumps(reuse(argv[2]), sort_keys=True))
        return 0
    if what == "address":
        print(verdict_address(argv[2], argv[3]))
        return 0
    if what == "load":
        store, code_key, tag, rows_dir = argv[2:6]
        os.makedirs(rows_dir, exist_ok=True)
        added = 0
        for row in read_rows(store):
            if row.get("code", {}).get("/") == code_key and row.get("lexlean") == tag:
                added += put(rows_dir, row["address"]["/"], row)
        print("rows from the store: %d" % added)
        return 0
    if what == "save":
        store, code_key, tag, rows_dir, run = argv[2:7]
        # The job that writes rows has no tree and other tools: the parts say what the key was made of.
        with open(os.path.join(rows_dir, "reuse.json"), encoding="utf-8") as handle:
            inputs = json.load(handle)
        if block(inputs) != code_key:
            sys.exit("keep.py: the code key given is not this lifter's and these tools': nothing written")
        have = {(row.get("code", {}).get("/"), row.get("address", {}).get("/")) for row in read_rows(store)}
        written = 0
        for entry in sorted(os.listdir(rows_dir)) if os.path.isdir(rows_dir) else []:
            if not entry.endswith(".json") or entry == "reuse.json":
                continue
            address = entry[:-5]
            with open(os.path.join(rows_dir, entry), encoding="utf-8") as handle:
                row = json.load(handle)
            if not settled(row) or (code_key, address) in have:
                continue
            # Whole numbers stay numbers; everything else is text (no floats in these blocks).
            value = {k: (row[k] if isinstance(row[k], int) and not isinstance(row[k], bool) else str(row[k]))
                     for k in FIELDS if row.get(k, "") not in ("", None)}
            for k in ("checked", "differential", "defect"):
                if k in value:
                    value[k] = masked(value[k])
            value.update({"address": link(address), "code": link(code_key), "reuse": inputs, "lexlean": tag, "run": run})
            with tempfile.TemporaryDirectory() as work:
                staged = os.path.join(work, "row.cbor")
                cid = block(value, staged)
                path = os.path.join(store, LANE, cid[7:9], cid + ".cbor")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                shutil.move(staged, path)
            have.add((code_key, address))
            written += 1
        print("rows written: %d" % written)
        return 0
    if what == "refused-load":
        store, binary, out = argv[2:5]
        known, heavy = {}, {}
        for where, _, names in os.walk(os.path.join(store, REFUSED)):
            for name in sorted(names):
                if not name.endswith(".cbor"):
                    continue
                done = kappa("to-json", os.path.join(where, name), name[:-5], check=False)
                if done.returncode != 0:
                    print("refused: %s: %s" % (name, done.stderr.strip()), file=sys.stderr)
                    continue
                entry = json.loads(done.stdout)
                if entry.get("spec") == REFUSED_SPEC and entry.get("lexlean_bin_sha256") == binary:
                    known[entry["model"]["/"]] = entry
                # Heavy on any binary: a hint to run it alone and last on this one, never a verdict.
                if entry.get("spec") == REFUSED_SPEC and (int(entry.get("peak_mb") or 0) > 6000 or int(entry.get("seconds") or 0) > 600):
                    model = entry["model"]["/"]
                    heavy[model] = max(heavy.get(model, 0), int(entry.get("peak_mb") or 0))
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(known, handle, sort_keys=True)
        with open(out + ".heavy", "w", encoding="utf-8") as handle:
            json.dump(heavy, handle, sort_keys=True)
        print("refused-models register: %d for LexLean binary %s" % (len(known), binary[:12]))
        return 0
    if what == "refused-save":
        store, entries, run = argv[2:5]
        written = 0
        for entry in sorted(os.listdir(entries)) if os.path.isdir(entries) else []:
            if not entry.endswith(".json"):
                continue
            with open(os.path.join(entries, entry), encoding="utf-8") as handle:
                found = json.load(handle)
            value = {k: (found[k] if isinstance(found[k], int) and not isinstance(found[k], bool) else str(found[k]))
                     for k in ("symbol", "verdict", "why", "peak_mb", "seconds", "lexlean", "lexlean_bin_sha256")
                     if found.get(k, "") not in ("", None)}
            if "verdict" in value:
                value["verdict"] = masked(value["verdict"])
            value.update({"spec": REFUSED_SPEC, "model": link(found["model"]), "run": run})
            with tempfile.TemporaryDirectory() as work:
                staged = os.path.join(work, "entry.cbor")
                cid = block(value, staged)
                path = os.path.join(store, REFUSED, cid[7:9], cid + ".cbor")
                if os.path.exists(path):
                    continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                shutil.move(staged, path)
            written += 1
        print("refused-models register: %d written" % written)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
