"""direct.py's driver on stand-in functions: a read through a pointer found in a window, and a read
past a window's end, are each `trap:unread` with `fault:r:ADDRESS`; a write past the end is
`trap:unwritten` with `fault:w:`; a function that stays inside its window returns as before. A read
through a pointer is answered from a given page where one can be mapped, and the value read is the
page generator's (checked here in Python against the C driver).

    python3 direct_faults.py
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import direct  # noqa: E402

TARGETS = {
    # Through a pointer found in the window: answered from a given page where one can be mapped.
    "through": ("unsigned long direct_target(unsigned char *m) { return **(unsigned long **)m; }", "given", None),
    "past": ("unsigned long direct_target(unsigned char *m) { return m[8]; }", "trap:unread", "fault:r:"),
    "write": ("void direct_target(unsigned char *m) { m[8] = 1; }", "trap:unwritten", "fault:w:"),
    "inside": ("unsigned long direct_target(unsigned char *m) { return m[7]; }", None, None),
}


def smx(x):
    m = (1 << 64) - 1
    z = (x + 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def generated_ok(words, case):
    """The returned value is the 8 bytes the generator puts at the pointer the window held."""
    window = None
    for w in words:
        if ">" in w and not w.startswith(("call:",)):
            window = bytes.fromhex(w.split(">")[0])
    pointer = int.from_bytes(window[:8], "little")
    if pointer % 8:
        return True  # unaligned: spans two words; not checked here
    page = pointer & ~4095
    value = smx(pointer) ^ smx(case)
    return int(words[4], 16) == value and ("read:%x" % page) in words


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
        if trap == "given":
            given = [line for line in lines if "read:" in line]
            unread = [line for line in lines if "trap:unread" in line]
            # Address 0's page and all ones' page cannot be given; some others can.
            ok = len(given) > 0 and all("trap:" not in line for line in given) and lines[0].split()[4] == "trap:unread"
            # The value read is the generator's: case C, page P, word at the pointer's offset.
            for line in given[:50]:
                words = line.split()
                ok = ok and generated_ok(words, lines.index(line))
            print("  through: %d answered from a given page, %d left unread" % (len(given), len(unread)))
        elif trap:
            ok = all(trap in line.split() and any(w.startswith(fault) for w in line.split()) for line in lines)
        else:
            ok = not any("trap:" in line for line in lines)
        print("%s: %s (%d calls)" % (name, "as expected" if ok else "NOT as expected: " + lines[0][:200], len(lines)))
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
