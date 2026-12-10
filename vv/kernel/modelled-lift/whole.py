#!/usr/bin/env python3
"""The parts of the tested run as one table, and the register's modelled column.

    whole.py PARTS-FOLDER HOW-MANY OUT.md MODELLED.tsv

Each part's rows.tsv holds one line a function: the row's key, the function's census key, its
symbol, its body lines, the verdict, then calls, agree, differ, outside the claim, calls that
catch the planted defect, and a word on why it was not run. Counts, keys and names only.

MODELLED.tsv is what the register's modelled column takes: census key, symbol, words. A row
has words only when its verdict is "modelled": calls agree, none differs, and a planted defect
was caught where there was a constant to plant. Fails when a part is missing or a call differs.
"""
import os
import re
import sys

NL, TAB = chr(10), chr(9)
WORDS = "lifted by machine; modelled, agrees with the kernel's compiled function on generated inputs"


def main():
    folder, parts, out_path, tsv_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    rows, missing = [], []
    for part in range(parts):
        path = os.path.join(folder, f"modelled-tested-{part}", "rows.tsv")
        if not os.path.exists(path):
            missing.append(part)
            continue
        for line in open(path, encoding="utf-8"):
            cells = line.rstrip(NL).split(TAB)
            if len(cells) >= 5:
                rows.append(cells + [""] * (11 - len(cells)))
    tallies = {}
    for cells in rows:
        entry = tallies.setdefault(cells[4], [0, 0, 0, 0, 0, 0])
        entry[0] += 1
        entry[1] += int(cells[3] or 0)
        for at in range(4):
            entry[2 + at] += int(cells[5 + at] or 0)
    total = len(rows)
    lines = sum(int(cells[3] or 0) for cells in rows)
    out = ["### Every lifted function beside the kernel's compiled function" + NL,
           f"{total:,} functions of this kernel lift with everything they call ({lines:,} body lines). Each was called on the host on generated inputs by the direct step, and its lifted definition run by compiled Lean on the same calls. "
           "None of these calls was recorded in the kernel. Nothing is proved; \"modelled\" is the claim \"agrees with the kernel's compiled function on generated inputs\", with a planted defect caught." + NL,
           "| Verdict | Functions | Share | Lines | Calls | Agree | Differ | Outside the model's claim |", "|---|---|---|---|---|---|---|---|"]
    for verdict, entry in sorted(tallies.items(), key=lambda item: -item[1][0]):
        out.append(f"| {verdict} | {entry[0]:,} | {100 * entry[0] / max(total, 1):.1f}% | {entry[1]:,} | {entry[2]:,} | {entry[3]:,} | {entry[4]:,} | {entry[5]:,} |")
    causes = {}
    for cells in rows:
        if cells[4] in ("not run", "not built"):
            said = re.sub(r"`[^`]*`|\b[\w./-]+\.[ch]\b", "...", cells[10])
            said = re.sub(r"(something left outside): .*", r"\1 (the kernel proper, or data that is not constant)", said)
            entry = causes.setdefault(said, [0, 0])
            entry[0] += 1
            entry[1] += int(cells[3] or 0)
    out += ["", "| Why a function was not run | Functions | Lines |", "|---|---|---|"]
    for said, (count, size) in sorted(causes.items(), key=lambda item: -item[1][0])[:20]:
        out.append(f"| {said} | {count:,} | {size:,} |")
    differing = sorted(cells[2] for cells in rows if cells[4] == "differs")
    loose = sorted(cells[2] for cells in rows if cells[4] == "agrees, defect not caught")
    out += ["", f"Functions where a call differs ({len(differing)}): " + (", ".join(f"`{name}`" for name in differing[:300]) or "none") + ".",
            "", f"Functions that agree but whose planted defect no call caught ({len(loose)}), not counted as modelled: " + (", ".join(f"`{name}`" for name in loose[:300]) or "none") + "."]
    if missing:
        out += ["", "MISSING parts: " + ", ".join(str(part) for part in missing)]
    with open(out_path, "w", encoding="utf-8", newline=NL) as handle:
        handle.write(NL.join(out) + NL)
    with open(tsv_path, "w", encoding="utf-8", newline=NL) as handle:
        for cells in sorted(rows, key=lambda cells: (cells[1], cells[2])):
            handle.write(f"{cells[1]}{TAB}{cells[2]}{TAB}{WORDS if cells[4].startswith('modelled') else ''}{TAB}{cells[4]}{NL}")
    print(NL.join(out))
    if missing or differing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
