"""direct.py's driver on stand-in functions: a read through a pointer found in a window, and a read
past a window's end, are each `trap:unread` with `fault:r:ADDRESS`; a write past the end is
`trap:unwritten` with `fault:w:`; a function that stays inside its window returns as before.

    python3 direct_faults.py
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import direct  # noqa: E402

TARGETS = {
    "through": ("unsigned long direct_target(unsigned char *m) { return **(unsigned long **)m; }", "trap:unread", "fault:r:"),
    "past": ("unsigned long direct_target(unsigned char *m) { return m[8]; }", "trap:unread", "fault:r:"),
    "write": ("void direct_target(unsigned char *m) { m[8] = 1; }", "trap:unwritten", "fault:w:"),
    "inside": ("unsigned long direct_target(unsigned char *m) { return m[7]; }", None, None),
}


def main():
    work, bad = tempfile.mkdtemp(), 0
    spec = {"arguments": ["mem:8"], "returns": "u64", "tune": [], "name": "t"}
    driver = direct.driver(spec)
    for name, (code, trap, fault) in TARGETS.items():
        folder = os.path.join(work, name)
        os.makedirs(folder)
        with open(os.path.join(folder, "driver.c"), "w") as handle:
            handle.write(driver)
        with open(os.path.join(folder, "target.c"), "w") as handle:
            handle.write(code + "\n")
        built = subprocess.run(["cc", "-O0", "-o", "run", "driver.c", "target.c"], cwd=folder, capture_output=True, text=True)
        if built.returncode != 0:
            print("%s: did not build: %s" % (name, built.stderr[-400:]))
            bad += 1
            continue
        subprocess.run(["./run", "calls"], cwd=folder, capture_output=True, check=True)
        with open(os.path.join(folder, "calls")) as handle:
            lines = handle.read().splitlines()
        # Case 0 fills the window with zeros: a pointer found there is 0, still outside every window.
        if trap:
            ok = all(trap in line.split() and any(w.startswith(fault) for w in line.split()) for line in lines)
        else:
            ok = not any("trap:" in line for line in lines)
        print("%s: %s (%d calls)" % (name, "as expected" if ok else "NOT as expected: " + lines[0][:200], len(lines)))
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
