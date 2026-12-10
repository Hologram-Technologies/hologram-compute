#!/usr/bin/env python3
"""The prelude's eight load and store definitions are the translator's, to the letter.

    eight.py WORK TRANSLATE-FOLDER

The translator (vv/kernel/translate on its own branch, taken at a pinned commit) knows memory
only as eight definitions, each by the content address of its lowered form and of everything
it calls. The prelude carries them and their four helpers word for word. This takes
`lexlean snapshot` of the prelude, asks the translator's own `ids` for the addresses, and
compares them with its memory.json. Planted defect: one address of that list changed; the
comparison must then name it.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import module  # noqa: E402
import run  # noqa: E402


def differing(found, wanted):
    wrong = [] if found["compiler_semantics_id"] == wanted["compiler_semantics_id"] else ["the compiler-semantics ID"]
    return wrong + [name for name, address in wanted["operations"].items() if found["definitions"].get(name) != address]


def main():
    work, translate = sys.argv[1], sys.argv[2]
    folder, passed, said = run.project(work, "eight", module.module([]))
    if not passed:
        raise SystemExit("the prelude alone does not pass check: " + run.plain(said))
    snapshot = subprocess.run(["lexlean", "snapshot"], cwd=folder, stdout=subprocess.PIPE, text=True, check=True).stdout
    path = os.path.join(folder, "snapshot.json")
    with open(path, "w", encoding="utf-8") as out:
        out.write(snapshot[snapshot.index("{"):])
    found = json.loads(subprocess.run([sys.executable, os.path.join(translate, "translate.py"), "ids", path], stdout=subprocess.PIPE, text=True, check=True).stdout)
    wanted = json.load(open(os.path.join(translate, "memory.json"), encoding="utf-8"))
    wrong = differing(found, wanted)
    planted = json.loads(json.dumps(wanted))
    planted["operations"]["store16"] = "sha256:" + "0" * 64
    caught = differing(found, planted) == ["store16"]
    print(f"The eight memory definitions against the translator's list: {len(wanted['operations']) - len([w for w in wrong if w in wanted['operations']])} of {len(wanted['operations'])} have its content address"
          + (", and the compiler-semantics ID is the same." if "the compiler-semantics ID" not in wrong else "; the compiler-semantics ID DIFFERS."))
    print("Planted defect (one address of the list changed): " + ("named." if caught else "NOT CAUGHT."))
    if wrong or not caught:
        raise SystemExit("differs: " + ", ".join(wrong) if wrong else "the planted defect was not caught")


if __name__ == "__main__":
    main()
