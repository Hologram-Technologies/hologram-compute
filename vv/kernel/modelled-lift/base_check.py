#!/usr/bin/env python3
"""The hand-written base (base.lex) with the prelude, held to `lexlean check`.

    base_check.py WORK
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import module  # noqa: E402
import run  # noqa: E402

text = module.module([open(os.path.join(HERE, "base.lex"), encoding="utf-8").read()])
_, ok, said = run.project(sys.argv[1], "base", text)
print(("The hand-written base passes `lexlean check`: " if ok else "The hand-written base is REFUSED by `lexlean check`: ") + said.strip().splitlines()[-1])
# planted defect: a body that names nothing must be refused
planted = text.replace("(bCurrent machine)", "(bNowhere machine)", 1)
if planted == text:
    raise SystemExit("the planted defect changed nothing: the check of the check is not made")
_, wrong, _ = run.project(sys.argv[1] + "-defect", "base", planted)
print("Planted defect (an undefined name): " + ("refused." if not wrong else "NOT REFUSED."))
raise SystemExit(0 if ok and not wrong else 1)
