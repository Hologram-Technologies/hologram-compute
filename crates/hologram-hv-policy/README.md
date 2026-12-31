# hologram-hv-policy

The decisions of Hologram's native machine (`hologram-hv`), as LexLean projected them. The model is `Closing`, `Device`, `Fits`, `Keeping`, `Keys`, `Mark`, `MayWake`, `Off`, `Points`, `Policy`, `Start`, `Stream`, `Sync`, `Time`, `Wake` and `Without` (`.lex.tex`) in `crates/hologram-hv/model/src` in hologram-compute, and the theorems of each are in the file of the same name with `Proofs` after it; Lean's kernel checks them. `lexlean production build` 0.4.6 projected sixty-four roots into certified Rust packages.

Each package's `src/lib.rs` is carried here unedited, as one module per root (`src/gen/<root>.rs`), next to its provenance record (`provenance/<root>.json`). A test holds every module to the BLAKE3 digest its provenance records, so a changed byte fails the build's tests.

| Module | Word | Target |
|---|---|---|
| `hv_engine` | which engine runs a machine | rust-core |
| `hv_call` | the answer to a call from a window in a state | rust-core |
| `hv_disk_fits` | whether a sleep may be woken over the disk as it is, or which refusal it answers | rust-core |
| `hv_grant` | whether a window is granted a call | rust-core |
| `hv_next` | the lifecycle's next state | rust-core |
| `hv_egress4`, `hv_egress6` | whether traffic may leave for an address and port | rust-core |
| `hv_listed` | whether a host name is on the allow list | rust-std |
| `hv_screen` | whether a screen size is one the machine offers | rust-core |
| `hv_settled` | the answer that counts at a point: the one given when it is in that point's row, else the row's safe answer | rust-core |
| `hv_input` | whether a key, pointer or wheel event is one the machine delivers | rust-core |
| `hv_keys` | whether the next report of a key or the pointer goes now or waits for the reader | rust-core |
| `hv_time_ask` | whether a packet is a time question that is answered | rust-core |
| `hv_time_says` | the time as such an answer writes it | rust-core |
| `hv_card_out` | whether the network card says that it is unplugged, for a moment after a wake | rust-core |
| `hv_forward` | whether a guest port may be forwarded to a host port | rust-core |
| `hv_gpu` | whether a guest draws with the computer's GPU or in software | rust-core |
| `hv_gpu_admit` | whether the 3D screen device passes a guest's command on, or which refusal it answers | rust-core |
| `hv_page` | whether a page asked for at a wake is filled from its piece, left as zeros, or stops the machine | rust-core |
| `hv_filled` | whether a fill call's answer counts as the page filled | rust-core |
| `hv_again` | whether a fill call is made again | rust-core |
| `hv_release` | whether a page that cannot be filled frees its waiters | rust-core |
| `hv_phase` | whether a pause runs on, saves or stops | rust-core |
| `hv_record` | what a pack record read at an open is taken for | rust-core |
| `hv_append` | whether a record may be appended to the pack | rust-core |
| `hv_mark` | whether a disk's mark is damaged, of the first form, of the second, or newer | rust-core |
| `hv_mark_form` | the form a disk's next mark is written in | rust-core |
| `hv_block` | the block size told to Linux, or 0 for a size no disk of ours has | rust-core |
| `hv_block_wake` | whether a sleep fits the disk's block size | rust-core |
| `hv_block_new` | the block size of a new machine's disk | rust-core |
| `hv_form`, `hv_start` | the form of a machine's record, and how a machine with that record starts | rust-core |
| `hv_byte`, `hv_line` | whether a system's own command line is allowed | rust-core |
| `hv_started` | whether a start is over: our helper answered, or, without one, the processors run | rust-core |
| `hv_sleep_form`, `hv_sleep_helper` | the form of a sleep's record, and whether a sleep was made as this machine runs, with our helper or without | rust-core |
| `hv_way_in` | whether the disk is the way in after a start without the last sleep | rust-core |
| `hv_read_code` | the refusal a failed read becomes | rust-core |
| `hv_image` | whether a disk is over this machine's image, over another, or not known | rust-core |
| `hv_start_without` | whether Linux may start without its last sleep | rust-core |
| `hv_sync`, `hv_sync_time` | whether files were written out before a sleep, and how long to wait for that | rust-core |
| `hv_say`, `hv_say_step` | the sentence a refusal is told in, and the step offered with it | rust-core |
| `hv_wake`, `hv_wake_do` | whether an app wakes a sleep or starts from the disk, and what it then does | rust-core |
| `hv_device_says` | whether this computer has room to start a Linux, or why not | rust-core |
| `hv_device_processors`, `hv_device_memory` | how many processors and how much memory that Linux gets | rust-core |
| `hv_device_screen` | whether the graphics card draws or the processor | rust-core |
| `hv_wake_says`, `hv_wake_missing` | whether there is room to wake a sleep of its own size, or why not, and how much memory is missing | rust-core |
| `hv_may_wake` | whether a Linux may be woken beside the others that run | rust-core |
| `hv_closing` | whether a closing window waits for its machines | rust-core |
| `hv_off` | what a call is told once Linux has switched itself off | rust-core |
| `hv_name` | whether a machine's name is used, made or refused | rust-core |
| `hv_same_processor` | whether a sleep was made on this processor, or how its wake is refused | rust-core |
| `hv_wake_fresh` | whether a waking machine may run, must first be given its fresh number, or is refused | rust-core |
| `hv_sleep_kept` | whether an earlier sleep is kept beside a new one | rust-core |
| `hv_stream_next` | what a guest's connection does next: goes on, tells one side of the end, is let go or broken off | rust-core |
| `hv_stream_say_again` | whether the guest is told again how much may be sent | rust-core |
| `hv_stream_takes` | whether bytes still fit into a connection's waiting room | rust-core |
| `hv_stream_window` | how much the guest may send now | rust-core |

Each module's entry point is `run`.

## The rules that answer from a fixed set

`Points.lex.tex` lists every rule here that answers from a fixed set: its number, the answers it may give, and the safe one. The numbers are kept: a new rule gets the next one.

Points 1 to 16 answer yes (1) or no (0), and no is the safe answer: 1 `hv_grant`, 2 `hv_listed`, 3 `hv_screen`, 4 `hv_input`, 5 `hv_filled`, 6 `hv_append`, 7 `hv_again`, 8 `hv_release`, 9 `hv_block_wake`, 10 `hv_byte`, 11 `hv_line`, 12 `hv_sleep_helper`, 13 `hv_stream_takes`, 14 `hv_stream_say_again`, 15 `hv_time_ask`, 16 `hv_card_out`.

| Point | Rule | Answers | Safe |
|---|---|---|---|
| 17 | `hv_engine` | 0, 1 | 1 |
| 18 | `hv_call` | 0, 1, 2, 3, 4, 5 | 2 |
| 19 | `hv_off` | 0, 1, 2, 3, 4, 5, 6 | 2 |
| 20 | `hv_next` | 0, 1, 2, 3, 4, 5 | 0 |
| 21 | `hv_egress4` | 0, 1, 2, 3 | 3 |
| 22 | `hv_egress6` | 0, 1, 2, 3 | 3 |
| 23 | `hv_forward` | 0, 1, 2 | 2 |
| 24 | `hv_gpu` | 0, 1 | 0 |
| 25 | `hv_gpu_admit` | 0, 1, 2, 3 | 3 |
| 26 | `hv_page` | 0, 1, 2 | 2 |
| 27 | `hv_phase` | 0, 1, 2 | 1 |
| 28 | `hv_record` | 0, 1, 2, 3 | 3 |
| 29 | `hv_closing` | 0, 1 | 0 |
| 30 | `hv_device_says` | 0, 1, 2, 3, 4 | 2 |
| 31 | `hv_device_screen` | 0, 1 | 0 |
| 32 | `hv_wake_says` | 0, 1, 2, 3, 5 | 5 |
| 33 | `hv_disk_fits` | 0, 3, 4, 5 | 5 |
| 34 | `hv_name` | 0, 1, 2 | 2 |
| 35 | `hv_sleep_kept` | 0, 1 | 1 |
| 36 | `hv_mark` | 0, 1, 2, 3 | 0 |
| 37 | `hv_mark_form` | 1, 2 | 2 |
| 38 | `hv_block` | 0, 512, 4096 | 0 |
| 39 | `hv_block_new` | 0, 512, 4096 | 0 |
| 40 | `hv_may_wake` | 1, 2 | 2 |
| 41 | `hv_form` | 1, 2 | 2 |
| 42 | `hv_start` | 0, 1 | 0 |
| 43 | `hv_started` | 1, 6, 7 | 7 |
| 44 | `hv_sleep_form` | 1, 2, 3 | 2 |
| 45 | `hv_way_in` | 0, 1 | 0 |
| 46 | `hv_stream_next` | 0, 1, 2, 3, 4 | 4 |
| 47 | `hv_sync` | 0, 1, 2, 3 | 3 |
| 48 | `hv_wake` | 0, 20, 21, 22 | 22 |
| 49 | `hv_wake_do` | 0, 1, 2 | 2 |
| 50 | `hv_wake_fresh` | 0, 1, 2 | 2 |
| 51 | `hv_same_processor` | 0, 23 | 23 |
| 52 | `hv_read_code` | 0, 8, 12, 13, 15, 100 | 0 |
| 53 | `hv_start_without` | 0, 1, 2 | 2 |
| 54 | `hv_image` | 0, 1, 2 | 2 |
| 55 | `hv_say` | 0 to 24 | 0 |
| 56 | `hv_say_step` | 0, 1, 2, 3, 4 | 0 |

Seven rules answer an amount, not one of a set, and are not points: `hv_device_memory`, `hv_device_processors`, `hv_keys`, `hv_stream_window`, `hv_sync_time`, `hv_time_says` and `hv_wake_missing`.

Proved for every input: each of the rules 17 to 56 answers inside its row (`hv_off` passes an answer on, so for it this holds when it is given one of the answers 0 to 6); an answer outside a row becomes that row's safe answer; a point that is not listed gets 255. Proved by computing all 56 rows: a safe answer is in its own row, and 255 is in none.

Not proved: that the safe answer is the right one to choose. That is a judgement, written down here. `hologram-hv` does not ask `hv_settled` while it runs; a test holds the state, call and egress answers its `policy.rs` turns into names to this list.

The list's name is the BLAKE3 digest of `src/gen/hv_settled.rs`, kept in `provenance/hv_settled.json`. A changed row changes the name.

## The mark of a disk

The file `mark` in a machine's disk folder says which list of blocks the disk is at. Two things hold in every form of it, now and later, so that an engine can tell a mark newer than itself from a damaged one:

- Bytes 0 to 5 are `HVMARK`, and bytes 6 and 7 are the form's version in two decimal digits.
- The last 32 bytes are the BLAKE3 digest of all bytes before them.

The second form is 112 bytes:

| Bytes | Content |
|---|---|
| 0 to 7 | `HVMARK02` |
| 8 to 39 | the list's BLAKE3 digest |
| 40 to 71 | the disk image's BLAKE3 digest |
| 72 to 79 | the block size told to Linux, in bytes, little endian |
| 80 to 111 | the check |

The first form, `HVMARK01`, is 72 bytes: the list's digest and the check. A disk that has it keeps it, until Linux is started without its last sleep. An engine from before the second form refuses a disk that has the second form, and changes nothing.

## The records of a system that starts from its own files

A machine with our helper inside keeps the records it has always had. A system that starts from its own files has a second form of both.

Its machine record is text, one item a line, in this order and in no other spelling: `hologram-hv base 2`, `kernel`, `initrd`, `disk`, `disk_tree` with their names, `start direct`, and `line` with the system's own command line. It doesn't say where the disk is on this computer, so the same system has the same name everywhere.

Its sleep's record says version 2, then whether our helper was inside (4 bytes) and the block size told to Linux (8 bytes), both little endian; the rest is as in version 1.

An engine from before these forms refuses both.

A sleep that lists what its machine was made of says version 3: the two fields of version 2, then three byte strings, each with its length before it (8 bytes): the devices' names (4 bytes each), the processor's maker and model, and its features. The rest is as in version 1. An engine from before version 3 calls such a sleep lost, though it is whole; from version 3 on, an engine calls a newer one `sleep.newer`.

## When a start is over

Proved: which event a start gives (`hv_started`), for every input, and where each of those events moves a starting machine (`hv_next`). That a starting machine is therefore awake exactly when its helper answered, and running exactly when it has no helper and its processors run, follows from the two by reading. It is not a theorem of its own.

## Decided by hand

Five choices about starts and sleeps are made in `hologram-hv`'s own code, not by a rule. Each is tested; none is proved. They are to become rules.

| Choice | Where | Test |
|---|---|---|
| A start without the last sleep is refused as `disk.missing` when the machine has no disk folder of its own | `native.rs`, `start_without_sleep` | `a_lost_sleep_starts_only_when_asked_and_another_images_never` |
| When a missing page stopped Linux, somebody is told before a wake tries the same sleep again | `native.rs`, `wake` and `wake_first` | `a_page_gone_while_linux_runs_is_told_once_and_never_tried_in_a_loop` |
| Bytes that are not their name's are read a second time before the piece counts as gone | `pack.rs`, `read_named` | `what_a_sleep_lacks_is_refused_by_its_own_name` |
| A lost sleep is refused as `disk.missing` when the disk was never saved in its own folder, since that sleep held its only saved blocks | `disk.rs`, `sleep_map` | `a_folder_without_a_mark_opens_at_the_named_last_sleep` |
| "Saved since" is measured from the disk's mark before the first start without the sleep, and stands until a new sleep; `hv_way_in` then decides | `native.rs`, `start_from_disk` | `a_disk_saved_after_a_start_without_the_sleep_is_the_way_in` |
