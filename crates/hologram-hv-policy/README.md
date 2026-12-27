# hologram-hv-policy

The decisions of Hologram's native machine (`hologram-hv`), as LexLean projected them. The model is `Policy`, `Fits`, `Mark`, `Sync`, `Without`, `Wake`, `Closing` and `Keeping` (`.lex.tex`) in `crates/hologram-hv/model/src` in hologram-compute, and the theorems of each are in the file of the same name with `Proofs` after it; Lean's kernel checks them. `lexlean production build` 0.4.6 projected thirty-six roots into certified Rust packages.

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
| `hv_input` | whether a key, pointer or wheel event is one the machine delivers | rust-core |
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
| `hv_read_code` | the refusal a failed read becomes | rust-core |
| `hv_image` | whether a disk is over this machine's image, over another, or not known | rust-core |
| `hv_start_without` | whether Linux may start without its last sleep | rust-core |
| `hv_sync`, `hv_sync_time` | whether files were written out before a sleep, and how long to wait for that | rust-core |
| `hv_say`, `hv_say_step` | the sentence a refusal is told in, and the step offered with it | rust-core |
| `hv_wake`, `hv_wake_do` | whether an app wakes a sleep or starts from the disk, and what it then does | rust-core |
| `hv_closing` | whether a closing window waits for its machines | rust-core |
| `hv_name` | whether a machine's name is used, made or refused | rust-core |
| `hv_sleep_kept` | whether an earlier sleep is kept beside a new one | rust-core |

Each module's entry point is `run`.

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

## Decided by hand

Four choices about starts and sleeps are made in `hologram-hv`'s own code, not by a rule. Each is tested; none is proved. They are to become rules.

| Choice | Where | Test |
|---|---|---|
| A start without the last sleep is refused as `disk.missing` when the machine has no disk folder of its own | `native.rs`, `start_without_sleep` | `a_lost_sleep_starts_only_when_asked_and_another_images_never` |
| When a missing page stopped Linux, somebody is told before a wake tries the same sleep again | `native.rs`, `wake` and `wake_first` | `a_page_gone_while_linux_runs_is_told_once_and_never_tried_in_a_loop` |
| Bytes that are not their name's are read a second time before the piece counts as gone | `pack.rs`, `read_named` | `what_a_sleep_lacks_is_refused_by_its_own_name` |
| A lost sleep is refused as `disk.missing` when the disk was never saved in its own folder, since that sleep held its only saved blocks | `disk.rs`, `sleep_map` | `a_folder_without_a_mark_opens_at_the_named_last_sleep` |
