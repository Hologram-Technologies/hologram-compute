#!/usr/bin/env python3
"""The ten hand-written models against recorded calls, inside the run.

    compare.py build MODELS WORK          the evaluator, twice: from the models, and from the
                                          same models with one planted defect each
    compare.py run WORK CALLS LABEL       every NAME.calls in CALLS through both; one table

MODELS is holo-linux's `modelled/ten` (a LexLean project, and `defects/Trial.lex.tex`). The
models are written by hand from described behaviour. What the table says of a function is
"modelled, agrees with the kernel's compiled function on the calls given": a test, not a proof;
nothing is projected and nothing is verified. LABEL names where the calls came from, and each
source is a column of its own: calls made on the host on generated inputs are never added to
calls recorded in the kernel.

The run fails if any call differs from its model, or if a planted defect is not caught by any
call. A call outside a model's claim (the model answers nothing, for instance past a stated
bound, or a callee that was not recorded) is counted and printed; it is not agreement and does
not fail the run.
"""
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NL = chr(10)
NAMES = ["ext4_getfsmap_dev_compare", "chksum_final", "HUF_selectDecoder", "dim_turn", "hex2bin", "fscache_hash",
         "siphash_2u64", "zstd_is_error", "kobj_attr_show", "zlib_deflate_workspacesize"]


def sh(argv, cwd=None, out=None):
    print("+ " + " ".join(argv), flush=True)
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            subprocess.run(argv, cwd=cwd, check=True, stdout=handle)
    else:
        subprocess.run(argv, cwd=cwd, check=True)


def build(models, work):
    os.makedirs(work, exist_ok=True)
    for kind in ("models", "defects"):
        project = os.path.join(work, "project-" + kind)
        shutil.copytree(models, project)
        if kind == "defects":
            shutil.copy(os.path.join(models, "defects", "Trial.lex.tex"), os.path.join(project, "src", "Trial.lex.tex"))
            sh(["lexlean", "lock"], cwd=project)  # the changed source has an address of its own
        else:
            sh(["lexlean", "lock", "--check"], cwd=project)
        sh(["lexlean", "check"], cwd=project)
        sh(["lexlean", "lean-modules"], cwd=project, out=os.path.join(project, "ten-lean.json"))
        space = os.path.join(work, "space-" + kind)
        os.makedirs(space)
        for prefix in ("KernelTrial", "LexLeanRuntime"):
            sh(["python3", "-I", os.path.join(HERE, "extract_modules.py"), os.path.join(project, "ten-lean.json"), space, prefix])
        for name in ("lakefile.toml", "TenDriver.lean"):
            shutil.copy(os.path.join(HERE, name), space)
        shutil.copy(os.path.join(models, "lean-toolchain"), space)
        sh(["lake", "build", "tencalls"], cwd=space)


def judged(work, kind, name, calls):
    binary = os.path.join(work, "space-" + kind, ".lake", "build", "bin", "tencalls")
    done = subprocess.run([binary, name, calls], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    found = re.search(r"calls (\d+) agree (\d+) differ (\d+) no-claim (\d+) trapped (\d+)", done.stdout)
    return ({k: int(found.group(i + 1)) for i, k in enumerate(("calls", "agree", "differ", "outside", "trapped"))} if found else None), done.stdout


def run(work, folder, label):
    print("### The ten hand-written models against calls " + label + NL)
    print("Hand-written from described behaviour. Modelled, agrees with the kernel's compiled function on the calls given: by test, not proof. "
          "Not projected, not verified." + NL)
    print("| Function | Calls | Agree | Differ | Outside the model's claim | Did not return, not judged | Planted defect: calls that catch it | Verdict |")
    print("|---|---|---|---|---|---|---|---|")
    bad, said = False, []
    for name in NAMES:
        calls = os.path.join(folder, name + ".calls")
        if not os.path.isfile(calls):
            continue
        # The data word of a kernel recording (bytes the probe read at rsi) is not part of the
        # evaluator's line; it is emptied, and nothing else is touched.
        plain = os.path.join(work, name + ".plain")
        lines = 0
        with open(calls, encoding="utf-8") as source, open(plain, "w", encoding="utf-8") as target:
            for line in source:
                words = line.rstrip(NL).rstrip(chr(13)).split(" ")
                if len(words) >= 6:
                    words[4] = ""
                    target.write(" ".join(words) + NL)
                    lines += 1
        good, text = judged(work, "models", name, plain)
        defect, text2 = judged(work, "defects", name, plain)
        said.append((text.strip().splitlines() or ['%s: no answer' % name])[0])
        if not good or not defect or good["calls"] != lines or defect["calls"] != lines:
            print("| `%s` | %d | - | - | - | - | - | NOT JUDGED: the evaluator did not answer for every line |" % (name, lines))
            bad = True
            continue
        if lines == 0:
            print("| `%s` | 0 | - | - | - | - | - | no calls |" % name)
            continue
        judged_calls = good["agree"] + good["differ"]
        verdict = "agrees" if good["differ"] == 0 and good["agree"] > 0 else "DIFFERS" if good["differ"] else "%d call%s recorded, not judged" % (lines, "" if lines == 1 else "s")
        if good["differ"] == 0 and good["agree"] > 0 and defect["differ"] == 0:
            verdict = "agrees, but the planted defect was NOT CAUGHT"
        bad = bad or good["differ"] > 0 or (judged_calls > 0 and defect["differ"] == 0)
        print("| `%s` | %d | %d | %d | %d | %d | %d | %s |" % (name, lines, good["agree"], good["differ"], good["outside"], good["trapped"], defect["differ"], verdict))
    print(NL + "- Outside the model's claim: the model answers nothing for that call (past a stated bound, or a callee that was not recorded). Counted, not agreement.")
    print("- Did not return, not judged: the call ended in a trap the model does not speak of. For `zlib_deflate_workspacesize` the BUG trap is judged against the model's own bug outcome.")
    print("- Planted defect: the same calls through the same models with one constant or operand changed in each. A defect no call catches fails the run.")
    print(NL + "```" + NL + NL.join(said) + NL + "```")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]))
    else:
        run(os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]), " ".join(sys.argv[4:]))
