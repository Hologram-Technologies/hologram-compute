#!/usr/bin/env python3
"""Which units need a run. A unit's result is named by the content address of everything it is
made from: its description, its model, the kit, the workflows, the harness, the root and the
oracle's inputs. A unit whose address already passed, on any branch, is not run again.

    passed.py UNITS OWNER FORCE UNIT...    writes `units` and `keys` to $GITHUB_OUTPUT

FORCE is 1 where the units were asked for by name: those run whatever passed before."""
import hashlib
import json
import os
import subprocess
import sys
import tomllib

PINS = ["LINUX_COMMIT", "ALPINE_VERSION", "ALPINE_MINIROOTFS_SHA256", "APORTS_COMMIT", "ALPINE_CONFIG_SHA256",
        "DEBIAN_SNAPSHOT", "MODEL_REPOSITORY", "MODEL_REF", "PRISM_CODE", "KIT_RECIPE"]


def said(argv):
    return subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.strip()


def remote(repository, ref):
    """The commit a ref of a repository stands at now; the ref's name where it cannot be read
    is not an address, so an unreadable ref makes the unit run."""
    line = said(["git", "ls-remote", f"https://github.com/{repository}", ref])
    return line.split()[0] if line else None


def main(argv):
    units, owner, force, names = argv[1], argv[2], argv[3] == "1", argv[4:]
    shared = [f"{pin}={os.environ.get(pin, '')}" for pin in PINS]
    for path in ("vv/kernel/kit", "vv/kernel/alpine", ".github/workflows/kernel-units.yml", ".github/workflows/kernel-unit.yml",
                 "crates", "spaces", "Cargo.lock"):
        shared.append(path + "=" + said(["git", "rev-parse", "HEAD:" + path]))
    judge = remote(os.environ.get("MODEL_REPOSITORY", ""), os.environ.get("MODEL_REF", ""))
    shared.append(f"judge={judge}")
    run, keys = [], {}
    for name in names:
        with open(os.path.join(units, name, "unit.toml"), "rb") as handle:
            model = tomllib.load(handle).get("model", {})
        at = remote(f"{owner}/{model.get('repository', '')}", model.get("ref", ""))
        inputs = shared + [f"unit={said(['git', 'rev-parse', 'HEAD:' + units + '/' + name])}", f"model={at}"]
        key = f"unit-passed-{name}-" + hashlib.sha256(chr(10).join(inputs).encode()).hexdigest()
        keys[name] = key
        found = []
        if at and judge and not force:
            listed = said(["gh", "cache", "list", "--key", key, "--json", "key", "--limit", "5"])
            found = [c for c in (json.loads(listed) if listed else []) if c.get("key") == key]
        if found:
            print(f"{name}: not run. Nothing it is made from changed since it passed ({key[-16:]}).")
        else:
            print(f"{name}: to run ({key[-16:]}).")
            run.append(name)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
        handle.write("units=" + json.dumps(run) + chr(10) + "keys=" + json.dumps(keys) + chr(10))


if __name__ == "__main__":
    main(sys.argv)
