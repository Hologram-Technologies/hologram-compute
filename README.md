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
model's claim, did not return, calls that catch the planted defect, why not run.

Verdicts: `modelled` (calls agree, none differs, a planted defect caught), `modelled, no
constant to plant`, `agrees, defect not caught`, `differs`, `no claim`, `not run` (the reason is
in the last cell). Calls are made on the host on generated inputs by the direct step; none is
recorded in a kernel.

Other lanes add a folder of their own and a section here saying their key and cells.

## lane (the projected lane, workflow kernel-lift.yml on lane/lift)

key: sha256 (first 32 hex) of the lane's code key, the LexLean release and the model's address.
The code key is sha256 (first 32 hex) over the sha256 of `vv/kernel/lift/lift.py` and of
`vv/kernel/lift/lane.py` (the lifter holds the side-by-side harness). The model's address is
sha256 of the lifted model's text as the lane wrote it; the text itself stays in the job.

Cells: key, model address, code key, LexLean release, symbol, source file, LexLean's check
(`kernel-checked` or its refusal), side by side (`N compared, M differ`, 200,000 generated
inputs against the function compiled alone on the host), planted defect, projected lines, unsafe
in the projection, entry lines, unsafe in the entry, raw pointers in the entry, run id.

Only settled rows are stored: checked by LexLean and run side by side. A row stopped by the job's
own reason (refused bundle, out of time, no build) is not stored, so a rerun tries it again.
