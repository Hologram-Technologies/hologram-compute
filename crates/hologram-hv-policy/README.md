# hologram-hv-policy

The decisions of Hologram's native machine (`hologram-hv`), as LexLean projected them. The model is `Policy.lex.tex` and `Fits.lex.tex` in `crates/hologram-hv/model/src` in hologram-compute, and its theorems are in `PolicyProofs.lex.tex` and `FitsProofs.lex.tex`; Lean's kernel checks them. `lexlean production build` 0.4.6 projected twenty roots into certified Rust packages.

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

Each module's entry point is `run`.
