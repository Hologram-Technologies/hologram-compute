"""The lane's work named by κ, in hologram-compute's own file-per-κ store (crates/hologram-store,
FileKappaStore, through its `kappa` example). A step of work is named by the kernel track's shared
key: the CID of a DAG-CBOR block naming the step, its tool and the κ of every input; its result is stored
by its own κ and recorded in memo/<key>. Every κ is a CIDv1 over BLAKE3 (raw for files, dag-cbor
for blocks), all made by `kappa`. A step whose memo is there, with its outputs, is not done
again.

What may be kept: inputs a run then checks for itself (a unit's intermediate code, a built
tree), never a verdict. Every read computes the bytes' κ again and refuses a mismatch, so a
changed object is caught; a memo that points at a wrong but self-consistent object is not, which
is why no verdict is taken from the store and why only the kernel track's own workflows on the
owner's runner write memos.

Off unless KAPPA_BIN (the built `kappa`) and KAPPA_ROOT (the store's folder) are both set: on the
owner's machine the store is /__w/_kappa and outlives the job; nothing in it leaves that machine.
Every call that fails is a miss, never an error: the store only saves time."""

import json
import os
import subprocess
import sys
import tempfile
import zlib

BIN, ROOT = os.environ.get("KAPPA_BIN"), os.environ.get("KAPPA_ROOT")
SPEC = "hologram/kernel-step/1"
ON = bool(BIN and ROOT and os.path.isfile(BIN) and os.path.isdir(ROOT))


def _run(*words):
    done = subprocess.run([BIN, *words], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # "recall" and "get" answer 1 for "not there", an ordinary miss; anything else is said.
    if done.returncode != 0 and not (words[0] in ("recall", "get") and done.returncode == 1):
        print("kappa %s: exit %d: %s" % (words[0], done.returncode, done.stderr.strip()[:300]), file=sys.stderr, flush=True)
    return done.stdout.strip() if done.returncode == 0 else None


def of_file(path):
    return _run("of", path) if ON else None


def of_bytes(data):
    if not ON:
        return None
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(data)
    try:
        return of_file(handle.name)
    finally:
        os.unlink(handle.name)


def step(name, tool, inputs):
    """The key of a step, in the kernel track's shared layout: the CID of the canonical DAG-CBOR
    block {"inputs":{role:link},"spec":"hologram/kernel-step/1","step":name,"tool":tool}, made by
    `kappa step-key`, the one encoder every lane and reader shares."""
    if not ON or not all(inputs.values()):
        return None
    return _run("step-key", name, tool, *("%s=%s" % pair for pair in sorted(inputs.items())))


# Memo reads this process made: found, and asked for but not there.
READS = {"hit": 0, "miss": 0}


def look(work, role="result"):
    """The stored output `role` of the step keyed `work`, as bytes; None if not done."""
    if not ON or not work:
        return None
    said = _run("recall", ROOT, work)
    READS["hit" if said else "miss"] += 1
    if not said:
        return None
    found = json.loads(said).get("outputs", {}).get(role)
    if not found:
        return None
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        pass
    try:
        if _run("get", ROOT, found, handle.name) is None:
            return None
        with open(handle.name, "rb") as data:
            packed = data.read()
        return zlib.decompress(packed)
    except zlib.error:
        return None
    finally:
        os.unlink(handle.name)


def keep_files(work, files):
    """Store each file as it is (no packing, so a reader takes it straight from the store), then
    the step's memo naming them all by role."""
    if not ON or not work:
        return False
    pairs = []
    for role, path in sorted(files.items()):
        stored = _run("put", ROOT, path)
        if not stored:
            return False
        pairs.append("%s=%s" % (role, stored))
    return _run("memo", ROOT, work, *pairs) is not None


def keep(work, data, role="result"):
    """Store `data`, compressed, as the step's output `role`, then the step's memo."""
    if not ON or not work:
        return False
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(zlib.compress(data, 6))
    try:
        stored = _run("put", ROOT, handle.name)
        return bool(stored) and _run("memo", ROOT, work, "%s=%s" % (role, stored)) is not None
    finally:
        os.unlink(handle.name)
