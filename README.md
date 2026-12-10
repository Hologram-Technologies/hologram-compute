# Kernel results: finished rows

Rows that the kernel lanes' jobs push as each function, or each small batch, finishes. A row
here is never computed again: a job reads this branch first and runs only what has no row.
Unlike the Actions cache, nothing here is evicted.

Rows only: keys, symbol names, counts and verdicts. No kernel source, intermediate code, object
or lifted text of a kernel function.

Layout: one folder a lane, then the first two characters of the key, then one file a row:
`<lane>/<key[0:2]>/<key>.tsv`, holding one line of tab-separated cells. A row's key is a hash
of everything its answer depends on, so a change to any of it is a new key and an old row is
simply not read.

## modelled (the modelled lifter, workflow kernel-modelled.yml)

key: sha256 (first 32 hex) of the lifter's own files, the direct step's pinned commit, and the
census key of the function and of everything it calls.

Cells: key, census key (32 hex), symbol, body lines, verdict, calls, agree, differ, outside the
model's claim, did not return, calls that catch the planted defect, why not run, where the loads and stores land (from run 48529506791's successor on: `calls=N regions=R kinds=A+B width=W stackless=R2 width2=W2`, see `footprint.py`, or `not measured: why`).

Verdicts: `modelled` (calls agree, none differs, a planted defect caught), `modelled, no
constant to plant`, `agrees, defect not caught`, `differs`, `no claim`, `not run` (the reason is
in the last cell). Calls are made on the host on generated inputs by the direct step; none is
recorded in a kernel.

Other lanes add a folder of their own and a section here saying their key and cells.

## lane (the projected lane, workflow kernel-lift.yml on lane/lift)

key: sha256 (first 32 hex) of the tools key, the LexLean release and the model's address. The
model's address is sha256 over the lifted model's text, the side-by-side program (with its entry)
and the original compiled alone; all three stay in the job. The tools key is sha256 (first 32 hex)
of the LexLean release and binary, the Lean toolchain, the Rust version, the Debian snapshot that
gives clang, and the planted-defect rule. A lifter change that leaves a function's model, program
and original the same leaves its row standing. Rows written before 2026-12-10 13:00 UTC used the
lifter's and lane's files as the code key instead; they are read by nothing now.

Cells: key, model address, tools key, LexLean release, symbol, source file, LexLean's check
(`kernel-checked` or its refusal), side by side (`N compared, M differ`, 200,000 generated
inputs against the function compiled alone on the host), planted defect, projected lines, unsafe
in the projection, entry lines, unsafe in the entry, raw pointers in the entry, seconds (LexLean's
bundle time shared evenly plus the function's own side-by-side time), run id.

Only settled rows are stored: checked by LexLean and run side by side. A row stopped by the job's
own reason (refused bundle, out of time, no build) is not stored, so a rerun tries it again.
