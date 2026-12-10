#!/usr/bin/env python3
"""The kernel track's κ store: hologram-store's FileKappaStore layout plus memos of work done.

Layout under the root (the format agreed by Kernel units, the translator and this lane):

    blobs/blake3-<hex>      content, <hex> the BLAKE3 of its bytes (as crates/hologram-store's
                            `file` backend spells a κ, the colon as a dash)
    memo/blake3-<hex>       this work was already done: compact JSON {"outputs":{role: κ}}
    tmp/                    in-flight writes; everything lands by rename

A step's key is the BLAKE3 of compact JSON with sorted keys and no spaces:
{"inputs":{role: κ, ...},"spec":"hologram/kernel-step/1","step":NAME,"tool":"name@version"}.
A memo is trusted only when every output blob is present and matches its κ; otherwise the work
is done again. The root is KAPPA_ROOT (or KAPPA_STORE) when set: the local runner's /__w/_kappa, else none.
With KAPPA_BIN set, every read and write goes through hologram-store's `kappa` program.

As a program, for a job's shell steps:
    kstore.py kappa FILE                          print FILE's κ
    kstore.py key STEP TOOL ROLE=κ...             print the step's key
    kstore.py get KEY ROLE=PATH...                write each output to PATH; exit 1 on a miss
    kstore.py put KEY ROLE=PATH...                keep each file and the memo
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.environ.get("KAPPA_ROOT") or os.environ.get("KAPPA_STORE") or ""
# the one writer the lanes agreed: hologram-store's `kappa` example, set up by
# vv/kernel/lift/kappa.sh setup into KAPPA_BIN; this file's own writer is for tests without it
BIN = os.environ.get("KAPPA_BIN") or ""


def _run(*args, data=None):
    return subprocess.run([BIN, *args], input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
SPEC = "hologram/kernel-step/1"


def kappa(data):
    try:
        import blake3  # type: ignore
        return "blake3:" + blake3.blake3(data).hexdigest()
    except ImportError:
        done = subprocess.run(["b3sum", "--no-names"], input=data, stdout=subprocess.PIPE, check=True)
        return "blake3:" + done.stdout.decode().split()[0]


def _file(folder, label):
    return os.path.join(ROOT, folder, label.replace(":", "-", 1))


def _place(path, data):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "tmp"), exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=os.path.join(ROOT, "tmp"))
    with os.fdopen(handle, "wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    try:
        os.rename(temporary, path)
    except OSError:
        os.unlink(temporary)


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def step_key(step, inputs, tool):
    return kappa(compact({"spec": SPEC, "step": step, "inputs": inputs, "tool": tool}))


def blob_put(data):
    if BIN and ROOT:
        with tempfile.NamedTemporaryFile(delete=False) as out:
            out.write(data)
        try:
            done = _run("put", ROOT, out.name)
        finally:
            os.unlink(out.name)
        if done.returncode:
            raise SystemExit("kappa put failed")
        return done.stdout.decode().strip()
    label = kappa(data)
    if ROOT:
        _place(_file("blobs", label), data)
    return label


def blob_get(label):
    if BIN and ROOT:
        with tempfile.NamedTemporaryFile(delete=False) as out:
            pass
        try:
            if _run("get", ROOT, label, out.name).returncode:
                return None
            return open(out.name, "rb").read()
        finally:
            os.unlink(out.name)
    path = _file("blobs", label)
    if not ROOT or not os.path.exists(path):
        return None
    data = open(path, "rb").read()
    return data if kappa(data) == label else None


def memo_get(key):
    """{role: bytes} for a step done before, or None."""
    if not ROOT:
        return None
    if BIN:
        done = _run("recall", ROOT, key)
        if done.returncode:
            return None
        outputs = json.loads(done.stdout)["outputs"]
    elif not os.path.exists(_file("memo", key)):
        return None
    else:
        try:
            outputs = json.load(open(_file("memo", key), encoding="utf-8"))["outputs"]
        except (ValueError, KeyError):
            return None
    found = {role: blob_get(label) for role, label in outputs.items()}
    return None if any(data is None for data in found.values()) else found


def memo_put(key, outputs):
    """Keep {role: bytes} and then the memo naming them."""
    if not ROOT:
        return None
    labels = {role: blob_put(data) for role, data in outputs.items()}
    if BIN:
        if _run("memo", ROOT, key, *(f"{role}={label}" for role, label in sorted(labels.items()))).returncode:
            raise SystemExit("kappa memo failed")
        return labels
    _place(_file("memo", key), compact({"outputs": labels}))
    return labels


# a comparison row: the step "modelled", its one input the κ of the row's key (the key
# covers the bodies of the function and everything it calls, with the lifter's files), its
# output the row's line
def _row_key(key, tool):
    return step_key("modelled", {"bodies": kappa(key.encode("ascii"))}, tool)


def put(lane, key, data, tool="modelled-lifter"):
    return memo_put(_row_key(key, tool), {"row": data})


def get(lane, key, tool="modelled-lifter"):
    found = memo_get(_row_key(key, tool))
    return found["row"] if found else None


def main(argv):
    command = argv[1]
    if command == "kappa":
        print(kappa(open(argv[2], "rb").read()))
        return 0
    if command == "key":
        print(step_key(argv[2], dict(pair.split("=", 1) for pair in argv[4:]), argv[3]))
        return 0
    if not ROOT:
        print("no KAPPA_STORE: nothing kept", file=sys.stderr)
        return 1
    pairs = [pair.split("=", 1) for pair in argv[3:]]
    if command == "get":
        found = memo_get(argv[2])
        if found is None or any(role not in found for role, _ in pairs):
            return 1
        for role, path in pairs:
            with open(path, "wb") as out:
                out.write(found[role])
        return 0
    if command == "put":
        memo_put(argv[2], {role: open(path, "rb").read() for role, path in pairs})
        return 0
    raise SystemExit("kstore.py kappa|key|get|put")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
