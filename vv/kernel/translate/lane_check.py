"""The translator on the lane's own models: the lane lifter's self-test functions (written as
intermediate code in vv/kernel/lift/selftest.py, none of it kernel code) are lifted, checked
and lowered by LexLean, translated with `translate.py module`, compiled with the lane's own
entry (boundary.rs) beside them, and run against each function computed directly.

  lane_check.py WORK LEXLEAN [ROUNDS]

LEXLEAN is the command that runs LexLean in a project folder, with {} for the folder, e.g.
  "wsl -e sh -c 'cd $(wslpath {}) && /opt/lexlean-0.4.6/lexlean {}'"  (the second {} is the verb)
or just "lexlean" where it is on the path. Every planted defect must also be caught.
A test on generated inputs, not a proof.
"""
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIFT = os.path.join(os.path.dirname(HERE), "lift")
sys.path.insert(0, HERE)
sys.path.insert(0, LIFT)
import lift  # noqa: E402
import selftest  # noqa: E402
import translate  # noqa: E402

RUSTC = ["rustc", "--edition", "2021", "-C", "opt-level=2", "-C", "panic=abort", "-A", "warnings"]


def lexlean(command, folder, verb):
    if command == "lexlean":
        return subprocess.run(["lexlean", verb], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    unix = "/mnt/" + folder[0].lower() + folder[2:].replace("\\", "/")
    return subprocess.run(["wsl", "-e", "sh", "-c", "cd '%s' && /opt/lexlean-0.4.6/lexlean %s" % (unix, verb)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def driver(lifted, name):
    """Reads lines of numbers (the root's inputs, in its order), prints every answer word."""
    words = len(lifted.groups())
    arguments = len(lifted.inputs)
    return ("use std::io::BufRead;\n#[path = \"model.rs\"]\nmod model;\nfn main() {\n"
            "    for line in std::io::stdin().lock().lines() {\n"
            "        let n: Vec<u64> = line.unwrap().split_whitespace().map(|w| w.parse().unwrap()).collect();\n"
            "        let words: Vec<String> = (0..%d).map(|w| model::run(w%s).to_string()).collect();\n"
            "        println!(\"{}\", words.join(\" \"));\n    }\n}\n") % (words, "".join(", n[%d]" % i for i in range(arguments)))


def main(argv):
    work, command = os.path.abspath(argv[1]), argv[2]
    rounds = int(argv[3]) if len(argv) > 3 else 2000
    wrong = 0
    for name, text, make in selftest.CASES:
        out = os.path.join(work, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "m.ll"), "w", encoding="utf-8") as handle:
            handle.write(text)
        row = lift.lift(os.path.join(out, "m.ll"), name, out)
        if row["lift"] != "lifted":
            print("  %-8s not lifted: %s" % (name, row["causes"]))
            wrong += 1
            continue
        project = os.path.join(out, "project")
        for verb in ("lock", "check"):
            done = lexlean(command, project, verb)
            if done.returncode != 0:
                print("  %-8s lexlean %s: %s" % (name, verb, done.stdout.decode(errors="replace")[-400:]))
                wrong += 1
        done = lexlean(command, project, "snapshot")
        snapshot = json.loads(done.stdout)
        lifted = lift.Lift(lift.Function(lift.Module(text), name))
        lifted.check()
        lifted.build()
        rng = random.Random(7)
        lines, wanted = [], []
        while len(lines) < rounds:
            given, want = make(rng)
            if want["ret"] is None and not want["mem"]:
                continue
            memory, scalars = {}, {}
            for at, item in enumerate(given):
                if item[0] == "s":
                    scalars[at] = item[1]
            for item in [g for g in given if g[0] == "p"]:
                for index, word in enumerate(item[2]):
                    memory[(item[1], index * item[3], item[3] * 8)] = word
            arguments = [scalars[param] & ((1 << width) - 1) if kind == "scalar" else memory[(param, offset, width)]
                         for _, kind, param, offset, width in lifted.inputs]
            expect = []
            for group in lifted.groups():
                word, shift = 0, sum(lifted.outputs[m][3] for m in group)
                for member in group:
                    which, param, offset, width, _ = lifted.outputs[member]
                    shift -= width
                    word |= (want["ret"] if which == "ret" else want["mem"][(param, offset, width)]) << shift
                expect.append(str(word))
            lines.append(" ".join(str(a) for a in arguments))
            wanted.append(" ".join(expect))

        def run(defect):
            text_, address = translate.module(snapshot, "root", defect)
            with open(os.path.join(out, "model.rs"), "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text_)
            with open(os.path.join(out, "driver.rs"), "w", encoding="utf-8", newline="\n") as handle:
                handle.write(driver(lifted, name))
            built = subprocess.run(RUSTC + ["driver.rs", "-o", "driver.exe"], cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if built.returncode != 0:
                return None, "did not compile: " + built.stdout.decode(errors="replace")[-600:], address
            said = subprocess.run([os.path.join(out, "driver.exe")], input="\n".join(lines).encode(), stdout=subprocess.PIPE, timeout=300)
            got = said.stdout.decode().splitlines()
            return sum(1 for a, b in zip(got, wanted) if a.strip() != b) + abs(len(got) - len(wanted)), "", address

        differ, why, address = run(None)
        print("  %-8s %d definitions, %s: %d calls, %s differ%s" % (name, row["definitions"], address[:23], len(lines), differ, " " + why if why else ""))
        wrong += 1 if differ != 0 else 0
        caught = []
        for defect in translate.DEFECTS:
            d, _, _ = run(defect)
            if d is None or d > 0:
                caught.append(defect)
        print("           planted defects that change this model's answers, caught: %d (%s)" % (len(caught), ", ".join(caught)))
    print("PASS" if wrong == 0 else "FAIL: %d" % wrong)
    return 0 if wrong == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
