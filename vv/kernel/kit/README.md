# The unit kit

A kernel unit is held to the original kernel from one description. This folder is what turns that
description into everything the unit needs, so that several units can be worked at once without
two of them editing the same lines.

A unit that passes matches its model by test, on the calls the runs made. That is not a proof.

## Adding a unit

1. In holo-linux, on a branch named `unit/<name>`: `python3 units/kit/unit.py new units <name> <Module>`,
   then write `units/<name>/src/<Module>.lex.tex` from the algorithm's public definition (not from
   kernel code) and `units/<name>/unit.toml` (the definition's numbers). Push; the Unit model
   workflow writes the lock on the first run, to be committed.
2. Here, on a branch named `unit/<name>`: add `vv/kernel/units/<name>/unit.toml`. Push; the Kernel
   units workflow finds the folder and runs the unit as one row.

Nothing else is edited. No workflow names a unit.

## The description

`vv/kernel/units/<name>/unit.toml`:

| Field | What it states |
|---|---|
| `name` | The folder's name. |
| `upstream` | The file of torvalds/linux that gives way to the unit. Its name is the unit's file name. |
| `config` | The option whose line in the folder's Makefile builds that file. It must be `m` in the oracle. |
| `header` | The header that declares what the unit exports. |
| `says` | The unit's description of itself. |
| `[model]` | Where the model is: repository, ref, project folder, and the root word LexLean projects. |
| `[[export]]` | One exported entry: its symbol, its C signature, its shape, and the step's types. |
| `[table]` | Optional. An exported table of 256 entries, each the step's answer for that byte from 0. |
| `[defect]` | The planted defect: text found exactly once in `upstream`, and what it becomes. |
| `[workload]` | What calls the unit. `script`: a script of this repository drives the machine's own work. `caller`: nothing in the machine calls the unit, so the kit writes a unit that does. `refused` is what the console shows when the defect is caught. |

## What is written from it

`python3 vv/kernel/kit/unit.py gen vv/kernel/units <name> OUT` writes, on every run and never into
the repository:

- `boundary.rs`: the C-callable entry around the projected model.
- `<name>_glue.c`: the exports and the licence line.
- `table.rs`: prints the exported table from the model (when the unit has one).
- `vectors.rs`: replays a run's recorded calls against the projected model.
- `unit_exercise.c` and `expect.rs` (workload `caller`): 600 fixed calls, and what they add up to by the model.
- `exercise.script`: what drives the run.
- `unit.env`: the names the workflow's steps read.

For crc16 the first four are the same bytes as the hand-written files beside its description; the
workflow compares them on every run.

`init` here is the first program of a kit machine. It is one file for every unit.

## What a row does

`.github/workflows/kernel-unit.yml`, once a unit: project the model with the released LexLean and
require its record to say `kernel-checked`; build the kernel's own source for the unit again, as
other code, and with the planted defect; build the unit from the model; run six machines (the
kernel's own unit twice, and the four others); ask holo-linux's `Kernel.Lockstep` word about the
traces; replay every recorded call against the model; and print the unit's cost beside the kernel's
own.

## Limits

- One shape of entry is written: `T f(T value, const u8 *bytes, size_t len)`, answered by giving the
  model's step each byte in turn. It is the shape the harness's probe records. `crc8` (table first),
  `crc4` (no bytes) and `xxh32` (bytes first) need a template here and, for the last, a probe that
  reads the bytes at the first argument.
- One entry a unit is replayed.
- The unit must be a module in the oracle: it is swapped by loading another file.
- A `caller` workload shows the unit answers as its model does on the kit's calls. It does not show
  the machine's own work, because nothing in the machine calls such a unit.
- The oracle is built in this workflow under its own cache names, once a branch. The Kernel oracle
  workflow still builds its own and still holds crc16's hand-written path.
