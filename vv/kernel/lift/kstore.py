"""The lane's work named by κ, in hologram-compute's own file-per-κ store (crates/hologram-store,
FileKappaStore, through its `kappa` example). A piece of work is named by a key κ derived from the
κs of everything it depends on; its result is stored by its own κ and bound to that key. Work whose
key is bound is not done again.

Off unless KAPPA_BIN (the built `kappa`) and KAPPA_ROOT (the store's folder) are both set: on the
owner's machine the store is /__w/_kappa and outlives the job; nothing in it leaves that machine.
Every call that fails is a miss, never an error: the store only saves time."""

import os
import subprocess
import tempfile
import zlib

BIN, ROOT = os.environ.get("KAPPA_BIN"), os.environ.get("KAPPA_ROOT")
ON = bool(BIN and ROOT and os.path.isfile(BIN) and os.path.isdir(ROOT))


def _run(*words):
    done = subprocess.run([BIN, *words], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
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


def key(domain, *inputs):
    if not ON or not all(inputs):
        return None
    return _run("key", domain, *inputs)


def look(work):
    """The stored result bound to the key `work`, as bytes; None if there is none."""
    if not ON or not work:
        return None
    found = _run("look", ROOT, work)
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


def keep(work, data):
    """Store `data`, compressed, and bind it to the key `work`."""
    if not ON or not work:
        return False
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(zlib.compress(data, 6))
    try:
        stored = _run("put", ROOT, handle.name)
        return bool(stored) and _run("bind", ROOT, work, stored) is not None
    finally:
        os.unlink(handle.name)
