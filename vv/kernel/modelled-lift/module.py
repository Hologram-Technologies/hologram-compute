#!/usr/bin/env python3
"""One LexLean module from the prelude and lifted definitions.

    module.py OUT [DEFINITIONS...]

The prelude (prelude.lex, written by hand, no kernel text in it) comes first; each further file
is appended as it is. With no further file the module is the prelude alone, which is how the
prelude itself is held to `lexlean check`.
"""
import os
import sys

BS = chr(92)
HEAD = (
    BS + "begin{lexlean}{Lifted}" + chr(10)
    + BS + "useglossary{lexlean.std.nat@1.2.0}" + chr(10)
    + BS + "useglossary{modelled.titles@1.0.0}" + chr(10)
    + BS + "title{Kernel functions lifted by machine}" + chr(10)
    + BS + "begin{semanticmodule}" + chr(10)
)
TAIL = BS + "end{semanticmodule}" + chr(10) + BS + "end{lexlean}" + chr(10)


def prelude():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "prelude.lex"), encoding="utf-8") as handle:
        text = handle.read()
    import lift
    if lift.BOUNDARY:
        # call boundaries: kImport, kept apart so models without imports keep their text
        with open(os.path.join(here, "imports.lex"), encoding="utf-8") as handle:
            text += chr(10) + handle.read()
    # the driver's verdict rule, a model with its theorems: what the driver decides is not hand-written
    with open(os.path.join(here, "judge.lex"), encoding="utf-8") as handle:
        text += chr(10) + handle.read()
    return text


def module(bodies):
    return HEAD + prelude() + "".join(chr(10) + body for body in bodies) + TAIL


if __name__ == "__main__":
    texts = [open(path, encoding="utf-8").read() for path in sys.argv[2:]]
    with open(sys.argv[1], "w", encoding="utf-8", newline=chr(10)) as out:
        out.write(module(texts))
