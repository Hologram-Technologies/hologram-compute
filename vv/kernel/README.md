# The kernel oracle and the lockstep harness

What is here runs in the `Kernel oracle` workflow. No kernel source is in this
repository and nothing the workflow builds is published.

- `init`: the first program of a lockstep machine. It loads the 17 units in
  the native monitor's order and tells the run where the watched unit is.
- `exercise.script`: boots an unmodified Debian 13 root, reads how long the
  boot took and what memory is in use, makes an ext4 file system without
  `metadata_csum` (so its group descriptors are checked with `crc16`), writes
  to it, checks it, powers off.
- `measure.script`: the same reading on Debian's own kernel and initrd, so the
  two kernels are read on one machine.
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

## The unit from its model (run 47862197517, 2026-12-07)

The `crc16` unit built from its LexLean model (holo-linux `units/crc16`,
projected to Rust by LexLean 0.4.6) was loaded by the oracle kernel from the
initrd, booted Debian 13 to a login, and got through the exercise. Its 3,956
calls are Vector-agreed with the model, as are the 3,956 of the kernel's own
`crc16` and of the other-code build (1,981 distinct inputs). It ran 4,321,930
instructions inside the unit for the kernel's own 611,202: 7.1 times, because
the model steps one bit at a time where the kernel's unit reads a table.

The planted defect (one table entry changed by one bit) is seen three ways:
the kernel refuses the file system (`ext4_check_descriptors: Checksum for
group 1 failed`), the trace differs from the baseline's, and 2 of its 12
recorded calls do not answer as the model does. A unit the kernel refuses to
load, or a run with no call recorded, fails the verdict: it proves nothing.

The kernel's release is its version alone (`CONFIG_LOCALVERSION_AUTO=n`,
`LOCALVERSION=`): a unit built in another copy of the tree must carry the
release the kernel checks when it loads a unit.

## A Kubernetes node's check

`Kernel.Config` states the options `k3s check-config` names. The workflow
runs upstream's script (k3s v1.37.3+k3s1, by commit and by its bytes) on the
configuration the oracle was built with, and again on that configuration with
cpusets taken out, which it must name. It is a static read. What the script
says of the system it runs on is the runner's and is not judged; a node going
Ready on this kernel is not run here. The first program copies the kernel's
configuration to `/boot/config-<release>` in the root, where the check reads
it on a machine.

Five of the names (`CRYPTO_AEAD`, `CRYPTO_GCM`, `CRYPTO_GHASH`,
`CRYPTO_SEQIV`, `XFRM_ALGO`) are modules in Debian's kernel and built in here:
other built-in code of v6.12's default configuration selects them, and the
check takes either.

Cpusets need a kernel built for many processors, so the oracle is now built
with `CONFIG_SMP=y`. One processor is the machine's: the emulator has one.

## Limits of the unit from its model

- Its `ret` instructions are not return thunks and its entry has no `endbr64`;
  objtool warns of both. It is not a unit for a kernel that relies on those.
- The model states one byte's step. The loop over a buffer is the boundary's.
