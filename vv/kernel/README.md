# The kernel oracle and the lockstep harness

What is here runs in the `Kernel oracle` workflow. No kernel source is in this
repository and nothing the workflow builds is published.

- `init`: the first program of a lockstep machine. It loads the 17 units in
  the native monitor's order and tells the run where the watched unit is.
- `alpine/root.sh`: the root of a lockstep machine: Alpine's mini root file
  system by version and by its bytes, with `alpine-base` and `e2fsprogs` added by
  Alpine's own `apk`. `alpine/packages.txt` records every package and version;
  the verdict fails on another set.
- `exercise.script`: boots that root, reads the guest's seconds since boot at
  the first command after the login and what memory is in use, makes an ext4 file system without
  `metadata_csum` (so its group descriptors are checked with `crc16`), writes
  to it, checks it, powers off.
- `measure.script`: the same reading on Debian 13 with Debian's own kernel and
  initrd, so the two are read on one machine.
- `units/crc16/`: the boundary between the kernel and the `crc16` unit built
  from its LexLean model: `boundary.rs` and `crc16_glue.c`. `table.rs` computes
  the unit's table from the model when the unit is built. `vectors.rs` decides
  whether every call a run recorded is what the model answers.
- `units/crc32c/`: the same for the second unit, `crc32c` as the crypto API
  offers it: `boundary.rs`, `crc32c_glue.c`, `vectors.rs`, its own
  `exercise.script`, and `caller/`, a module that asks the unit for digests
  and prints them.
- `speed/`: what a unit from its model costs. `unit_speed.c` is a module that
  gives 256 MiB to `crc16()` and to the crypto API's `crc32c` and prints the
  nanoseconds and the answers; `expected.rs` computes the same answers from
  the projected models; `cost.py` judges the answers and prints the table.

The harness is `spaces/holospaces/examples/lockstep.rs`; the probe is
`crates/hologram-emulator/src/emulator/x64_probe.rs`.

## What a trace is

The console, every `virtio-blk` request in order, the disk left behind and how
the machine stopped, each named by BLAKE3. Whether two traces are equal is
decided by the `Kernel.Lockstep` word of holo-linux's model, not here.

## The base (run 47975344407, 2026-12-08)

The oracle is torvalds/linux v7.3 (`c03c1a14507d`), unpatched. Alpine 3.25.0
ships `linux-lts` 7.3.7-r1; 7.3.7 is a stable release and is not in
torvalds/linux, so the oracle is the tag it descends from and is without the
stable fixes Alpine's kernel has. Its configuration is Alpine's `virt`
configuration (aports by commit, the file by its bytes) with the 127 options
`Kernel.Config` states applied on top; the build fails if one does not stand.
The 17 units are modules, as Alpine's `virt` has them; `virtio-gpu` and
`virtio-input` are built in. The root is Alpine 3.25.0 (OpenRC, musl, busybox).

All 16 jobs passed. The two builds have equal names. Two baseline runs and the
run with the rebuilt unit are Lockstep-agreed: 7,332,921,112 instructions,
1,952 calls into `crc16`. The planted defect is seen three ways: the mount of
the file system is refused (`Data consistency error`; Alpine keeps the
kernel's own line off the console), the trace differs from the baseline's, and
2 of its 12 recorded calls do not answer as the model does. The baseline's
1,952 calls and the other-code build's 1,952 are Vector-agreed with the model
(979 distinct inputs), as are the 1,964 of the unit built from the model (985
distinct inputs). Inside the unit the kernel's own `crc16` ran 3,541,490
instructions and the model's 5,331,392: 1.5 times. On the earlier base the
ratio was 7.1 on another workload; why it differs was not looked into.

Beside Debian 13 on its own kernel (6.12.118), same machine, same emulator.
The first figure is the guest's own seconds since boot when the first command
after the login ran; it is the emulator's clock, not a person's wait.

| | v7.3, Alpine 3.25.0 | Debian 13, its own 6.12.118 |
|---|---|---|
| Guest seconds to the first command | 117.12 | 581.46 |
| Memory in use (`free -k`) | 54,524 kB | 141,940 kB |
| Slab | 12,964 kB | 16,328 kB |
| Instructions for the whole run | 7,332,921,112 | 11,830,820,568 |

The two runs do not do the same work after the login, so the last row is not a
comparison of kernels. The two rows above it compare a kernel and its
distribution together, not the kernel alone.

Alpine's configuration gives every exported symbol a version. A unit built
later in a kept copy of the tree needs the kernel's: `vmlinux.o` without its
debugging information and the archives that list the kernel's objects stay in
that copy. This release also names a unit by its sources, read from a command
file beside each object; the shipped object's is written by the workflow and
names the boundary and the projected model.

Not done on this base: a root file system built into the kernel. ext4 built in
selects `crc16` built in, and a built-in unit cannot be swapped as a module;
that needs a swap at link time or a live patch and is a separate step.

## Less work for the same answers (runs 47980331832 and 47987202664, 2026-12-08)

**The harness is built once.** Seven jobs each built the same harness. One job
now builds it, kept under a name made of the lock file and the workspace's
sources, and the six lockstep runs and the Debian run take that one.

**The unit's byte step without a loop over bits.** LexLean 0.4.6 has no
constant table a production root may read, so the model cannot be the
kernel's table form. The model's step is now a parity form: the high byte, the
low byte shifted by 6 and by 7, and `0xC001` when the low byte has odd parity.
In the model a theorem states it equals eight bitwise steps on each of the 256
values of a byte. The projected code of both forms gives the same answers on
all 16,777,216 pairs of a 16-bit value and a byte (one BLAKE3 of the answers,
on x86-64, arm64 and wasm32). That the high byte passes through is tested by
those answers and is not proved in the unit's model.

On one root and one kernel, instructions inside the unit:

| Unit | Calls | Instructions | A call |
|---|---|---|---|
| The kernel's own `crc16` (a table) | 1,964 | 3,550,822 | 1,808 |
| The model, bitwise step | 1,948 | 5,312,342 | 2,727 |
| The model, parity step | 1,948 | 4,234,124 | 2,174 |

The parity step takes 1.20 times the kernel's own instructions a call, where
the bitwise step took 1.51. It is still more than the kernel's own. These are
instructions counted by the emulator, not time on a processor, and the calls
are those one boot and one exercise made. The projected text defines a work
meter and this unit's code does not call it, so none of this is the meter.

**The root is not the same bytes twice.** The kernel is: two branches built
`vmlinux` with one name. The Alpine root built again on another branch has the
same 33 packages and another disk, and the baseline run on it differs (1,964
calls for 1,952). Within one run every leg uses one root. Figures of two runs
are compared only when the root is the same one. Not fixed here.

The sections below were found on the earlier base (v6.12, the default
configuration, a Debian 13 root) and are kept as found. The first falsifier's
result stands on this base: the other-code build is compared call by call.

## The second unit: crc32c (run 48018603175, 2026-12-08)

All 24 jobs passed. Six of the lockstep runs watch `crc16` as before and six
watch `crc32c-cryptoapi.ko`, which is what `crc32c_generic.ko` is on v7.3.

**What the unit is on this release.** It computes nothing. It registers
`crc32c` with the crypto API and calls the kernel's `crc32c()`, which is built
into the kernel. ext4 and jbd2 call that function themselves and do not go
through the crypto API. After a boot to a login, `/proc/modules` shows the unit
held by nothing (`crc32c_cryptoapi 12288 0 -`), and every one of the 98 calls
recorded into it came from the caller below. So the prompt's reason for a live
patch of this unit (the mounted root holds it) does not hold on v7.3.

**The caller.** Because nothing calls the unit, the runs load
`caller/crc32c_caller.c` after it. It asks the crypto API for 36 digests: six
inputs (nothing, the nine digits, and RFC 3720's four), each three ways
(digest; init, update, update, final; init, update, finup), each from the
usual start and from a key that was set. It prints each answer and judges none.

**The unit from its model.** holo-linux `units/crc32c` states crc32c bit by
bit, the value a digest starts from and the complement that finishes it. The
unit built from it calls the model and not the kernel's `crc32c()`.
`crc32c_glue.c` (129 lines) registers it and keeps the key and the running
value; `boundary.rs` (64 lines) turns a pointer and a length into bytes.

| Run | Result |
|---|---|
| The kernel's unit, twice | Lockstep-agreed |
| The kernel's unit, built again from the same source | Lockstep-agreed |
| The kernel's unit, the same source as other code | 36 of 36 digests Vector-agreed with the model |
| The kernel's unit | 36 of 36 digests Vector-agreed with the model |
| The unit from the model | 36 of 36 digests and 72 of 72 calls of its own entry Vector-agreed |
| A planted defect (the complement left out of a whole digest) | the run stops at the check value; the trace differs; 36 of 36 digests differ |

**Instructions inside the unit** for the same 36 digests: the kernel's own
3,481, the unit from the model 47,585. These are not the same work: the
kernel's count leaves out `crc32c()`, which runs outside the unit, and the
model's count includes computing every byte, eight steps a byte. How long the
model's crc32c takes beside the kernel's is not measured here.

**Limits.**
- The model's crc32c is not what ext4 and jbd2 use. They use the built-in
  function, and replacing a built-in function needs a swap at link time or a
  live patch. Not built.
- The crypto API of this release reached the unit's `final` through `finup`:
  `chksum_final` was called 0 times in every run, so that entry is untested.
- The runs record what an entry was given and what it returned. The kernel's
  own unit writes its answers through a pointer, so its calls are counted and
  its answers are read from what the caller printed.
- The probe holds the clocks only inside the watched unit, so the kernel's
  `crc32c()` costs guest time in the kernel's runs and the model's computing
  costs none in the model's run.

## What a unit from its model costs (run 48064414424, 2026-12-08)

The speed module gives each unit 256 MiB: one mebibyte of a stated sequence,
256 times, each call starting from the value the last returned. It is loaded
after all 17 units, once on a machine with the kernel's own `crc16` and
`crc32c-cryptoapi` and once on a machine with the two built from their models.
Each machine is run twice over: on the emulator, and under KVM on a runner's
processor (QEMU 8.2.2, the same `vmlinux` and the same initrd, started directly).
Both KVM machines ran on one runner, an Intel Xeon Platinum 8573C.

All eight answers are the models' (`crc16` 9363, `crc32c` de234285), computed
apart from the machines by `expected.rs`. Planted defect: one expected answer
changed, and the judgement fails.

| Machine | Unit | Kernel's own | From the model | Model / kernel |
|---|---|---|---|---|
| Emulator | crc16 | 134,657 ms | 437,651 ms | 3.3 |
| Emulator | crc32c | 109,427 ms | 892,085 ms | 8.2 |
| KVM | crc16 | 682.1 ms | 1,062.4 ms | 1.6 |
| KVM | crc32c | 3.7 ms | 2,909.6 ms | 787.8 |

How to read it:

- The emulator's clock advances by a fixed amount for each instruction, so its
  milliseconds are not time and its ratio is a ratio of instructions run. Its
  processor reports neither SSE4.2 nor PCLMULQDQ, so the kernel's `crc32c()`
  is the table there. The figures were the same to the nanosecond in run
  48057589865.
- The KVM figures are time on one shared runner, each measured once. Run
  48057589865 measured the kernel's units on an AMD EPYC 9V74 (599.8 ms and
  5.7 ms) and the models' on an Intel Xeon 6975P-C (845.3 ms and 2,267.0 ms);
  those two columns are not a ratio of units, which is why one runner now
  times both.
- Under KVM the processor reports SSE4.2 and PCLMULQDQ, and the kernel's
  `crc32c()` uses the processor's own instructions: 256 MiB in 3.7 ms. The
  model's unit goes bit by bit, eight steps a byte, and takes 2.9 seconds.
  That gap, 788 times, is the cost of a model that cannot state a table or
  name a processor's instruction.
- The kernel's `crc16` reads a table. The model's is eight steps
  a byte and costs 1.6 times the time and 3.3 times the instructions.

Limits:

- The model units carry the limits listed below (no return thunks, no
  `endbr64`). The measurement is of the units as they are loaded.
- The crc32c figure for the model includes the crypto API's path into the
  unit; the kernel's includes the same path into built-in `crc32c()`.
- One runner, one measurement each. Nothing here is a figure for another
  processor.

## A changed unit in a running guest: not measured (runs 48106594643 to 48147206502, 2026-12-08)

The job `live` and `vv/kernel/live/` are the real-time loop: a guest under KVM with a
shell on its serial line, a driver on the host that edits the unit (the kernel's own
source first, then the crc16 model), builds it, sends it in, loads it in place of the
one loaded, and times each stage. It has not produced a time. What five runs showed:

- The job's parts up to the guest work: `/dev/kvm` inside the job's container, the
  kept build tree, LexLean and Lean installed in the job, the asking module built
  against crc16's export, and the guest booting the oracle's `vmlinux` to its first
  program (`LIVE-READY` on the console).
- **The stage that fails is the first one after that: a line typed on the guest's
  serial line is never read by the guest.** The guest's shell reads `ttyS0` through
  `cat`; a copy of what `cat` receives is written back to the line, and nothing
  appears. The driver waits 120 s and stops. It is the same with QEMU's serial line
  on a socket and on QEMU's own input and output, and with the guest reading
  `/dev/console` or `/dev/ttyS0`. The cause is not found. No other run in this
  directory types anything into a guest, so this is the first time it was tried.
- Nothing after that stage ran: no reload, no resume from a snapshot, no edit of the
  model, so R1 to R4 have no result.
- Live patching cannot be run on this configuration whatever the above: Alpine's virt
  configuration has neither `CONFIG_LIVEPATCH` nor `CONFIG_DYNAMIC_FTRACE`. It has
  `CONFIG_MODULE_UNLOAD` and `CONFIG_KEXEC`.

**The 9p route (run 48147206502), as the code now stands, fails one stage earlier.**
Files and commands go through a directory the host and the guest share over 9p, on
QEMU's `microvm` machine, because the machine's units carry virtio over MMIO and not
over PCI. The guest loads `virtio_mmio`, `netfs`, `9pnet`, `9pnet_virtio` and `9p` from
the oracle's own units. On `microvm` the oracle's `vmlinux` prints nothing on the serial
line in 120 s: not one line of the kernel's own, where on the `pc` machine the same
`vmlinux` booted to its first program. So the share was never reached and is untested.

Ruled out: KVM in the container, the tree, LexLean in the job, the asking module's build
(all work); the serial line's carrier on the host (socket and QEMU's own input and
output behave the same); the guest's device name for the line. Not ruled out: why the
guest reads nothing from its serial line on `pc`; why `microvm` shows no console at all
(the `-nodefaults` argument, or something this configuration lacks for that machine).
Not tried: the `pc` machine with a share over virtio-pci, which needs `virtio_pci`, not
one of the oracle's kept units.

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

On the earlier base, five of the names (`CRYPTO_AEAD`, `CRYPTO_GCM`, `CRYPTO_GHASH`,
`CRYPTO_SEQIV`, `XFRM_ALGO`) are modules in Debian's kernel and built in here:
other built-in code of v6.12's default configuration selects them, and the
check takes either. On v7.3, of the 62 options the check
names, three are missing and none of those is one it requires:
`RT_GROUP_SCHED`, `CRYPTO_GHASH` and `INET_XFRM_MODE_TRANSPORT`. v7.3 has no
option of the last two names.

Cpusets need a kernel built for many processors, so the oracle is now built
with `CONFIG_SMP=y`. One processor is the machine's: the emulator has one.

## Limits of the unit from its model

- Its `ret` instructions are not return thunks and its entry has no `endbr64`;
  objtool warns of both. It is not a unit for a kernel that relies on those.
- The model states one byte's step. The loop over a buffer is the boundary's.
