"""Work settled once, found again by κ, in the kernel track's one store: hologram-compute's
FileKappaStore, written only through its `kappa` example (KAPPA_BIN, built by
vv/kernel/lift/kappa.sh setup), so every lane's files are byte-identical.

In the UOR Containers forms: every κ is a CIDv1 over BLAKE3 (raw for file bytes, dag-cbor for
records), made only by `kappa`. A step key is the CID of the block
{"inputs": {role: link}, "spec": "hologram/kernel-step/1", "step": name, "tool": tool},
made only by `kappa step-key`, the encoder every lane shares, so keys agree by construction.
memo/<key> binds it to its outputs' κs; outputs are ordinary blobs. A step counts as settled only
when `kappa recall` finds every output. Off unless KAPPA_BIN and KAPPA_ROOT are both set (the owner's
runner keeps the store at /__w/_kappa); every failure is a miss, never an error. What the store
holds never leaves that machine.
"""
import json
import os
import subprocess
import tempfile

SPEC = "hologram/kernel-step/1"
BIN, ROOT = os.environ.get("KAPPA_BIN"), os.environ.get("KAPPA_ROOT")
ON = bool(BIN and ROOT and os.path.isfile(BIN) and os.path.isdir(ROOT))
HAVE_KAPPA = bool(BIN and os.path.isfile(BIN))


def _run(*words):
    done = subprocess.run([BIN, *words], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def b3_file(path):
    """The κ of a file: its raw CID, from `kappa of`. Without kappa (a check with no store), the
    BLAKE3 label from b3sum, good only for comparing two files; no store key is made from it."""
    if HAVE_KAPPA:
        said = _run("of", path)
        if said:
            return said
    return "blake3:" + subprocess.run(["b3sum", "--no-names", path], stdout=subprocess.PIPE, check=True, text=True).stdout.split()[0]


def b3_bytes(data):
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(data)
    try:
        return b3_file(handle.name)
    finally:
        os.unlink(handle.name)


def record(fields, out=None):
    """A record as one canonical DAG-CBOR block, by `kappa from-json` (fields as DAG-JSON: a link
    is {"/": CID}); its CID, and the block in OUT if given. Without kappa, a BLAKE3 label of the
    compact JSON, for comparing only."""
    text = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    if HAVE_KAPPA:
        with tempfile.TemporaryDirectory() as place:
            given = os.path.join(place, "record.json")
            with open(given, "wb") as handle:
                handle.write(text)
            block = out or os.path.join(place, "record.cbor")
            said = _run("from-json", given, block)
            if said:
                return said
    return b3_bytes(text)


def link(kappa):
    return {"/": kappa} if kappa and not kappa.startswith("blake3:") else kappa


def tree(commit, config_path):
    """The base tree as one κ: the block {"commit": 40 hex, "config": link to .config's raw CID}."""
    return record({"commit": commit, "config": link(b3_file(config_path))})


def git_blob(path):
    """A tool's version: the git blob hash of its own file."""
    import hashlib
    with open(path, "rb") as handle:
        data = handle.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def step_key(step, inputs, tool):
    """The step's key, by `kappa step-key` only. Without kappa (the first job's planted check, where
    no store is read), a stand-in over the same fields that only tells keys apart."""
    if HAVE_KAPPA:
        said = _run("step-key", step, tool, *("%s=%s" % pair for pair in sorted(inputs.items())))
        if said:
            return said
    text = json.dumps({"spec": SPEC, "step": step, "inputs": inputs, "tool": tool}, sort_keys=True, separators=(",", ":"))
    return "stand-in:" + b3_bytes(text.encode())


COUNTS = {}  # step -> [hits, misses], for the run log


def counted(step, hit):
    pair = COUNTS.setdefault(step, [0, 0])
    pair[0 if hit else 1] += 1
    return hit


def report():
    """One line a step: how often the store had it."""
    for step, (hit, miss) in sorted(COUNTS.items()):
        print("κ store, step %s: %d hit, %d miss (%.0f%%)" % (step, hit, miss, 100.0 * hit / max(1, hit + miss)), flush=True)


def recall(key, outputs_to, root=None):
    """Copy a settled step's outputs to the given paths ({role: path}). True on a full hit.
    root: another store of the same layout (one restored from GitHub's cache); default ROOT."""
    root = root or ROOT
    if not (BIN and os.path.isfile(BIN) and root and os.path.isdir(root)):
        return False
    said = _run("recall", root, key)
    if not said:
        return False
    try:
        outputs = json.loads(said)["outputs"]
    except (ValueError, KeyError):
        return False
    if set(outputs) != set(outputs_to):
        return False
    for role, path in outputs_to.items():
        if _run("get", root, outputs[role], path) is None or b3_file(path) != outputs[role]:
            return False
    return True


def settle(key, outputs_from):
    """Store a step's outputs ({role: path}) and its memo. Returns {role: κ}."""
    if not ON:
        return {role: b3_file(path) for role, path in outputs_from.items()}
    outputs = {role: _run("put", ROOT, path) for role, path in outputs_from.items()}
    if all(outputs.values()):
        _run("memo", ROOT, key, *("%s=%s" % pair for pair in sorted(outputs.items())))
    return outputs

