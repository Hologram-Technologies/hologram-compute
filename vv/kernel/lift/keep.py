#!/usr/bin/env python3
"""Verdict rows kept where a cache eviction cannot reach them: a file on the branch
results/lane, one a lane, LexLean release and version of the lane's own code.

A row is a model's address (sha256 of the model's text as the lane wrote it), the function's
name and source file, and verdicts and counts. No model text, no kernel code. A row is a test
result, not a proof.

    keep.py name LIFTDIR LEXLEAN_TAG      the store's path for this code and release
    keep.py load STORE.tsv ROWSDIR        rows from the store into ROWSDIR/<address>.json (none overwritten)
    keep.py merge STORE.tsv ROWSDIR RUN   rows in ROWSDIR added to the store; a row already there stays
"""
import hashlib
import json
import os
import sys

NL, TAB = chr(10), chr(9)
LANE = "lane"
COLUMNS = ["address", "symbol", "source", "checked", "differential", "defect", "projected_lines",
           "unsafe_projected", "entry_lines", "unsafe_entry", "raw_pointers", "run"]
HEADER = "# kept rows: verdicts and counts by the model's address; a test, not a proof"


def name(lift_dir, tag):
    """The code a verdict depends on is the lifter (it holds the side-by-side harness) and the lane."""
    code = hashlib.sha256()
    for part in ("lift.py", "lane.py"):
        with open(os.path.join(lift_dir, part), "rb") as handle:
            code.update(hashlib.sha256(handle.read()).digest())
    return "%s/%s-%s.tsv" % (LANE, tag, code.hexdigest()[:16])


def read(path):
    rows = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle.read().split(NL):
                if not line or line.startswith("#") or line.startswith("address" + TAB):
                    continue
                cells = line.split(TAB)
                rows[cells[0]] = dict(zip(COLUMNS, cells + [""] * (len(COLUMNS) - len(cells))))
    return rows


def settled(row):
    return row.get("checked") == "kernel-checked" and row.get("differential", "").endswith(" differ")


def main(argv):
    if argv[1] == "name":
        print(name(argv[2], argv[3]))
        return 0
    store, rows_dir = argv[2], argv[3]
    if argv[1] == "load":
        os.makedirs(rows_dir, exist_ok=True)
        added = 0
        for address, row in read(store).items():
            path = os.path.join(rows_dir, address + ".json")
            if settled(row) and not os.path.exists(path):
                kept = {k: row[k] for k in COLUMNS[1:-1] if row.get(k, "") != ""}
                for count in ("projected_lines", "unsafe_projected", "entry_lines", "unsafe_entry", "raw_pointers"):
                    if count in kept and kept[count].lstrip("-").isdigit():
                        kept[count] = int(kept[count])
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(kept, handle)
                added += 1
        print("rows from the store: %d" % added)
        return 0
    if argv[1] == "merge":
        run = argv[4]
        rows = read(store)
        before = len(rows)
        for entry in sorted(os.listdir(rows_dir)) if os.path.isdir(rows_dir) else []:
            if not entry.endswith(".json"):
                continue
            address = entry[:-5]
            with open(os.path.join(rows_dir, entry), encoding="utf-8") as handle:
                row = json.load(handle)
            if address in rows or not settled(row):
                continue
            row = {k: str(row.get(k, "")).replace(TAB, " ").replace(NL, " ") for k in COLUMNS[1:-1]}
            row.update({"address": address, "run": run})
            rows[address] = row
        os.makedirs(os.path.dirname(store) or ".", exist_ok=True)
        with open(store, "w", encoding="utf-8", newline=NL) as handle:
            handle.write(HEADER + NL + TAB.join(COLUMNS) + NL)
            for address in sorted(rows):
                handle.write(TAB.join(rows[address].get(k, "") for k in COLUMNS) + NL)
        print("rows in the store: %d (%d new)" % (len(rows), len(rows) - before))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
