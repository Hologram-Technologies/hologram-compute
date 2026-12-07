# The kernel oracle and the lockstep harness

What is here runs in the `Kernel oracle` workflow. No kernel source is in this
repository and nothing the workflow builds is published.

- `init`: the first program of a lockstep machine. It loads the 17 units in
  the native monitor's order and tells the run where the watched unit is.
- `exercise.script`: boots an unmodified Debian 13 root, makes an ext4 file
  system without `metadata_csum` (so its group descriptors are checked with
  `crc16`), writes to it, checks it, powers off.
- `units/crc16/`: the boundary between the kernel and the `crc16` unit built
  from its LexLean model: `boundary.rs` and `crc16_glue.c`. `table.rs` computes
  the unit's table from the model when the unit is built. `vectors.rs` decides
  whether every call a run recorded is what the model answers.

The harness is `spaces/holospaces/examples/lockstep.rs`; the probe is
`crates/hologram-emulator/src/emulator/x64_probe.rs`.

## What a trace is

The console, every `virtio-blk` request in order, the disk left behind and how
the machine stopped, each named by BLAKE3. Whether two traces are equal is
decided by the `Kernel.Lockstep` word of holo-linux's model, not here.

## What was found (2026-12-07)

**Same bytes, same trace.** The oracle (torvalds/linux v6.12, unpatched, built
twice with equal names) run twice gives the same console, the same block
requests, the same disk, the same clock and the same instruction count. A unit
rebuilt from the same source is the same bytes and gives the same trace.

**Other code, loaded by the guest's own loader, does not give the same
trace.** The same `crc16` source compiled at `-O1` without inlining makes the
same number of calls, and its first 138 calls are given the same values and
bytes and return the same answers. But its first call is given its buffer at
another address (`ffff888004604468` for `ffff8880046cf468`): the kernel's
loader allocates according to the unit's sections and symbols, so the
kernel's memory after the load depends on the unit's shape. From there the
guest's time drifts, and what a file system writes follows its time. Holding
the clocks while the unit runs and while it loads does not remove this: the
difference is in the kernel's state, not in its time.

So the first falsifier is settled in two parts. Lockstep on this emulator is
exact for the same bytes. It is not exact for a unit of another shape that the
guest loads itself, and no normalisation of time makes it so.

**What is compared instead.** Every call into the unit is recorded with its
value, its bytes and its answer. `vectors.rs` gives each to the unit's
projected model and compares. That is agreement call by call on the calls a
real workload made; it is not equality of traces and is not called that.

**What would make other code exact.** Let the guest load the oracle's unit, so
the kernel's state is the oracle's, and have the emulator put the candidate's
code in place of the unit's code. Not built.

## Limits of the unit from its model

- Its `ret` instructions are not return thunks and its entry has no `endbr64`;
  objtool warns of both. It is not a unit for a kernel that relies on those.
- The model states one byte's step. The loop over a buffer is the boundary's.
