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
