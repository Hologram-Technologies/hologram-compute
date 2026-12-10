#!/usr/bin/env python3
"""Finished rows kept in a κ store, in hologram-store's FileKappaStore layout.

A blob is stored under its κ, `blake3:<hex>` of its bytes, at `blobs/blake3-<hex>` (the colon
spelled as a dash, as crates/hologram-store's `file` backend does), so a κ made here is the one
the Rust store makes for the same bytes. Beside it, `names/<lane>/<key[0:2]>/<key>` holds the κ
line of the answer for a key; a name is written once by rename and never changed.

The root is KAPPA_STORE when set (the local runner's /__w/_kappa, kept across jobs), else none.
BLAKE3 comes from the `blake3` module when present, else the `b3sum` program.
"""
import os
import subprocess
import tempfile

ROOT = os.environ.get("KAPPA_STORE") or ""


def kappa(data):
    try:
        import blake3  # type: ignore
        return "blake3:" + blake3.blake3(data).hexdigest()
    except ImportError:
        done = subprocess.run(["b3sum", "--no-names"], input=data, stdout=subprocess.PIPE, check=True)
        return "blake3:" + done.stdout.decode().split()[0]


def _place(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return
    handle, temporary = tempfile.mkstemp(dir=os.path.dirname(path))
    with os.fdopen(handle, "wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    try:
        os.rename(temporary, path)
    except OSError:
        os.unlink(temporary)


def put(lane, key, data):
    """Keep data for key under its κ; returns the κ, or None with no store."""
    if not ROOT:
        return None
    label = kappa(data)
    _place(os.path.join(ROOT, "blobs", label.replace(":", "-", 1)), data)
    _place(os.path.join(ROOT, "names", lane, key[:2], key), (label + "\n").encode())
    return label


def get(lane, key):
    """The bytes kept for key, checked against their κ; None when absent or not matching."""
    if not ROOT:
        return None
    name = os.path.join(ROOT, "names", lane, key[:2], key)
    if not os.path.exists(name):
        return None
    label = open(name, encoding="utf-8").read().strip()
    blob = os.path.join(ROOT, "blobs", label.replace(":", "-", 1))
    if not os.path.exists(blob):
        return None
    data = open(blob, "rb").read()
    return data if kappa(data) == label else None
