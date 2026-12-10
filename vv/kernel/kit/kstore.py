"""Work settled once, found again by κ: hologram-store's FileKappaStore layout, read and written
from Python.

blobs/blake3-<hex>   content, named by the BLAKE3 of its bytes
memo/blake3-<hex>    a step already done: {"outputs": {role: "blake3:<hex>"}}, named by the step key
tmp/                 in-flight writes; every file goes in by rename

A step key is the BLAKE3 of compact JSON, keys sorted:
{"spec": "hologram/kernel-step/1", "step": name, "inputs": {role: "blake3:<hex>"}, "tool": "name@version"}
A memo counts only when every output blob is present. The store is a cache on the runner: what
it holds never leaves the machine. With no store (KAPPA_STORE unset and /__w/_kappa absent)
every call is a miss and nothing is written.
"""
import hashlib
import json
import os
import shutil
import subprocess

SPEC = "hologram/kernel-step/1"


def root():
    found = os.environ.get("KAPPA_STORE") or "/__w/_kappa"
    return found if os.path.isdir(found) else None


def b3_bytes(data):
    try:
        import blake3  # type: ignore
        return "blake3:" + blake3.blake3(data).hexdigest()
    except ImportError:
        return "blake3:" + subprocess.run(["b3sum", "--no-names"], input=data, stdout=subprocess.PIPE, check=True).stdout.decode().split()[0]


def b3_file(path):
    try:
        import blake3  # type: ignore
        h = blake3.blake3()
        with open(path, "rb") as handle:
            for piece in iter(lambda: handle.read(1 << 20), b""):
                h.update(piece)
        return "blake3:" + h.hexdigest()
    except ImportError:
        return "blake3:" + subprocess.run(["b3sum", "--no-names", path], stdout=subprocess.PIPE, check=True, text=True).stdout.split()[0]


def git_blob(path):
    """The tool's version: the git blob hash of its own file (stable across checkouts)."""
    with open(path, "rb") as handle:
        data = handle.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def step_key(step, inputs, tool):
    text = json.dumps({"spec": SPEC, "step": step, "inputs": inputs, "tool": tool}, sort_keys=True, separators=(",", ":"))
    return b3_bytes(text.encode())


def _name(kappa):
    return kappa.replace(":", "-", 1)


def _put(folder, name, data=None, source=None):
    base = root()
    os.makedirs(os.path.join(base, "tmp"), exist_ok=True)
    os.makedirs(os.path.join(base, folder), exist_ok=True)
    tmp = os.path.join(base, "tmp", "%d-%s.tmp" % (os.getpid(), name))
    if source is not None:
        shutil.copyfile(source, tmp)
    else:
        with open(tmp, "wb") as handle:
            handle.write(data)
    os.replace(tmp, os.path.join(base, folder, name))


def put_file(path):
    kappa = b3_file(path)
    if root() and not os.path.exists(os.path.join(root(), "blobs", _name(kappa))):
        _put("blobs", _name(kappa), source=path)
    return kappa


def recall(key, outputs_to):
    """Copy a settled step's outputs to the given paths ({role: path}). True on a full hit."""
    base = root()
    if not base:
        return False
    memo = os.path.join(base, "memo", _name(key))
    try:
        with open(memo, encoding="utf-8") as handle:
            outputs = json.load(handle)["outputs"]
    except (OSError, ValueError, KeyError):
        return False
    if set(outputs) != set(outputs_to):
        return False
    blobs = {role: os.path.join(base, "blobs", _name(kappa)) for role, kappa in outputs.items()}
    if not all(os.path.isfile(p) for p in blobs.values()):
        return False
    for role, path in outputs_to.items():
        shutil.copyfile(blobs[role], path)
        if b3_file(path) != outputs[role]:
            return False
    return True


def settle(key, outputs_from):
    """Store a step's outputs ({role: path}) and its memo. Returns {role: κ}."""
    outputs = {role: put_file(path) for role, path in outputs_from.items()}
    if root():
        _put("memo", _name(key), data=json.dumps({"outputs": outputs}, sort_keys=True, separators=(",", ":")).encode())
    return outputs
