# The lifter over the kernel, and beside the census

Run 48225585809 (hologram-compute, `lane/lift`), job "The lifter over every compiled function". torvalds/linux at the track's commit, the oracle's configuration. The rows (one a function: key, name, source, verdict, causes) are the run's artifact `survey`, sha256 `fe87ad00dd680bd72f347705f7c9f6610522f66934075b2b8cd7aa2cf95f1fbb`; they are not kept here.

## Beside the census's pure set

The census (PR 227, run 48189270807) prints 3,111 functions as pure or pure once their callees are lifted. Every one of their keys is in this survey: the two read the same code the same way.

| Of the census's 3,111 | Functions |
|---|---|
| Lift | 1,432 |
| Empty: the function returns nothing and writes nothing, so there is nothing to model | 1,369 |
| Refused for another cause | 310 |

What refuses the 310, by how many it touches (a function can have several): returns a pointer 159; a switch 58; reads a constant table 45; returns a struct 31; calls a pure function 23; division 21; a value joined from two paths in a form the lifter does not take 34; pointer chosen or compared 22; other 30 or fewer each.

Not done: none of the 1,432 was checked by LexLean or run beside its original here. The full chain takes about three minutes a function today.

## Every compiled function

This survey reads every module the configuration builds, not only the 17 the machine loads, so its total is larger than the census's 53,986. In vmlinux it reads 51,323 functions against the census's 51,352.

Some cause names below are the lifter's reading of a line it does not parse (`instruction:]`, `instruction:to`, `instruction:i32` are lines of a switch or of inline assembly's jump; `instruction:tail` is a call). They refuse correctly but are named badly.

5102 sources compiled again for intermediate code; 112726 functions; **2974 lift** (971 of them read or write through an argument); 109752 refused.

- In vmlinux: 51323 functions, 1771 lift.
- In the modules built: 61403 functions, 1203 lift.

| What stops a function | Functions it stops | Functions it alone stops |
|---|---|---|
| call | 89683 | 8715 |
| memory | 80979 | 686 |
| pointer:untracked | 71008 | 0 |
| pointer-compare | 57365 | 67 |
| pointer-read:untracked | 50804 | 0 |
| instruction:tail | 41829 | 335 |
| pointer-write:untracked | 35437 | 0 |
| intrinsic | 32439 | 460 |
| instruction:phi | 31980 | 0 |
| stack | 26541 | 0 |
| pointer-as-number | 23392 | 20 |
| global | 15299 | 288 |
| instruction:call | 13023 | 0 |
| instruction:] | 11323 | 0 |
| switch | 11323 | 0 |
| instruction:callbr | 10369 | 0 |
| instruction:to | 10369 | 0 |
| no-terminator | 10369 | 0 |
| returns | 7821 | 169 |
| instruction:i32 | 7568 | 0 |
| variable-offset | 6854 | 0 |
| pointer-select | 6092 | 0 |
| unreachable | 5653 | 0 |
| instruction:extractvalue | 5121 | 0 |
| negative-offset | 4834 | 0 |
| no-effect | 4054 | 4054 |
| division | 3854 | 78 |
| wide-multiply | 3392 | 28 |
| instruction:i8 | 2623 | 0 |
| instruction:i16 | 1573 | 0 |
| instruction:i64 | 686 | 0 |
| conditional-read | 318 | 199 |
| variadic | 240 | 1 |
| conditional-write | 169 | 51 |
| read-after-write | 136 | 92 |
| instruction:freeze | 116 | 0 |
| instruction:insertvalue | 74 | 0 |
| wide-integer | 71 | 2 |
| select | 11 | 0 |
| constant-expression | 4 | 4 |
| loop | 4 | 4 |
| too-many-inputs | 4 | 3 |
| overlapping-writes | 3 | 0 |
| variable-arithmetic-shift | 3 | 3 |
| instruction:extractelement | 2 | 0 |
| instruction:zext | 2 | 0 |
| type | 1 | 0 |

| Source (top 20 by functions that lift) | Functions that lift |
|---|---|
| `kernel/sys_ni.c` | 521 |
| `kernel/bpf/bpf_lsm.c` | 211 |
| `fs/nfsd/nfs4proc.c` | 32 |
| `drivers/pci/quirks.c` | 31 |
| `kernel/bpf/core.c` | 29 |
| `net/llc/llc_c_ev.c` | 29 |
| `kernel/bpf/cnum.c` | 24 |
| `net/llc/llc_c_ac.c` | 24 |
| `drivers/base/regmap/regmap.c` | 23 |
| `drivers/net/ethernet/mellanox/mlx5/core/fs_cmd.c` | 18 |
| `fs/bad_inode.c` | 18 |
| `net/vmw_vsock/hyperv_transport.c` | 17 |
| `arch/x86/net/bpf_jit_comp.c` | 14 |
| `fs/debugfs/file.c` | 14 |
| `net/vmw_vsock/virtio_transport_common.c` | 14 |
| `drivers/ata/libata-core.c` | 13 |
| `drivers/net/team/team_core.c` | 13 |
| `net/core/sock.c` | 13 |
| `fs/xfs/libxfs/xfs_bmap_btree.c` | 12 |
| `lib/zstd/compress/zstd_compress.c` | 12 |

- Lifted here means translated to a model. None of these was checked by LexLean, run beside its original, or run in the kernel by this survey.
- The code read is the shipped, optimised form, the census's: a function the compiler folded into its callers has no record.
- A function is counted under every cause it has; the second column is those with one cause only.
