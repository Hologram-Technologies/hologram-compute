"""Work settled once, found again by κ, in the kernel track's one store: hologram-compute's
FileKappaStore, written only through its `kappa` example (KAPPA_BIN, built by
vv/kernel/lift/kappa.sh setup), so every lane's files are byte-identical.

A step key is the κ of compact JSON, keys sorted:
{"inputs": {role: κ}, "spec": "hologram/kernel-step/1", "step": name, "tool": "name@version"}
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


def _run(*words):
    done = subprocess.run([BIN, *words], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def b3_file(path):
    """The κ of a file: through `kappa of` when the store is on, else b3sum (the same BLAKE3)."""
    if ON:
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


def tree(commit, config_path):
    """The base tree as one κ: {"commit": 40 hex, "config": κ of .config}, compact and sorted."""
    text = json.dumps({"commit": commit, "config": b3_file(config_path)}, sort_keys=True, separators=(",", ":"))
    return b3_bytes(text.encode())


def git_blob(path):
    """A tool's version: the git blob hash of its own file."""
    import hashlib
    with open(path, "rb") as handle:
        data = handle.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def step_key(step, inputs, tool):
    text = json.dumps({"spec": SPEC, "step": step, "inputs": inputs, "tool": tool}, sort_keys=True, separators=(",", ":"))
    return b3_bytes(text.encode())


def recall(key, outputs_to):
    """Copy a settled step's outputs to the given paths ({role: path}). True on a full hit."""
    if not ON:
        return False
    said = _run("recall", ROOT, key)
    if not said:
        return False
    try:
        outputs = json.loads(said)["outputs"]
    except (ValueError, KeyError):
        return False
    if set(outputs) != set(outputs_to):
        return False
    for role, path in outputs_to.items():
        if _run("get", ROOT, outputs[role], path) is None or b3_file(path) != outputs[role]:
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


# ---------------------------------------------------------------------------------------------
# Reusing a function Kernel units certified. The verdict comes only from their CI row; the store
# gives back the files. The key covers everything that could change the verdict: the function's
# IR as cut, the kernel's .config, and the lifter, LexLean, Lean, Rust and translation rules, each
# by version or κ. Any difference is a miss, and the function goes through the whole lane again.

CERTIFY_VERSIONS = ("lift", "lexlean", "lean", "rust", "rules")


def certify_key(ir, config, versions):
    """The "certify" step key. ir and config are κs; versions maps each CERTIFY_VERSIONS name to
    its version or κ. A missing name is an error, never a silent wildcard."""
    missing = [name for name in CERTIFY_VERSIONS if not versions.get(name)]
    if missing:
        raise ValueError("certify key without " + ", ".join(missing))
    tool = ";".join("%s@%s" % (name, versions[name]) for name in CERTIFY_VERSIONS)
    return step_key("certify", {"config": config, "ir": ir}, tool)


def reuse(row, key, outputs_to):
    """True only when the CI row names this very key and the store gives back every file by κ."""
    return bool(row) and row.get("certify_key") == key and recall(key, outputs_to)


def planted():
    """The planted test: one changed input must turn a reuse into a re-check, for every input."""
    base = {"lift": "1" * 40, "lexlean": "0.4.6", "lean": "v4.32.2", "rust": "1.97.1", "rules": "blake3:" + "2" * 64}
    ir, config = "blake3:" + "3" * 64, "blake3:" + "4" * 64
    first = certify_key(ir, config, base)
    assert first == certify_key(ir, config, dict(base)), "the key is not stable"
    changed = [("ir", certify_key("blake3:" + "5" * 64, config, base)),
               ("config", certify_key(ir, "blake3:" + "5" * 64, base))]
    for name in CERTIFY_VERSIONS:
        changed.append((name, certify_key(ir, config, dict(base, **{name: base[name] + "x"}))))
    # A stand-in store that gives back every file, so only the key decides.
    global recall
    real, recall = recall, (lambda key, outputs_to: True)
    try:
        row = {"certify_key": first}
        assert reuse(row, first, {}), "the unchanged key was not reused"
        for name, key in changed:
            assert key != first, "changing %s did not change the key" % name
            assert not reuse(row, key, {}), "changing %s still reused" % name
    finally:
        recall = real
    try:
        certify_key(ir, config, dict(base, rust=""))
        raise AssertionError("a key was made without the Rust version")
    except ValueError:
        pass
    print("planted: each of %d inputs changed turns reuse into a re-check" % len(changed))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["planted"]:
        planted()
