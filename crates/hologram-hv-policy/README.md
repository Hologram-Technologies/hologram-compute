# hologram-hv-policy

The decisions of Hologram's native machine (`hologram-hv`), as LexLean projected them. The model is `crates/hologram-hv/model/src/Policy.lex.tex` in hologram-compute, and its theorems are in `PolicyProofs.lex.tex`; Lean's kernel checks them. `lexlean production build` 0.4.6 projected ten roots into certified Rust packages.

Each package's `src/lib.rs` is carried here unedited, as one module per root (`src/gen/<root>.rs`), next to its provenance record (`provenance/<root>.json`). A test holds every module to the BLAKE3 digest its provenance records, so a changed byte fails the build's tests.

| Module | Word | Target |
|---|---|---|
| `hv_engine` | which engine runs a machine | rust-core |
| `hv_call` | the answer to a call from a window in a state | rust-core |
| `hv_grant` | whether a window is granted a call | rust-core |
| `hv_next` | the lifecycle's next state | rust-core |
| `hv_egress4`, `hv_egress6` | whether traffic may leave for an address and port | rust-core |
| `hv_listed` | whether a host name is on the allow list | rust-std |
| `hv_screen` | whether a screen size is one the machine offers | rust-core |
| `hv_input` | whether a key, pointer or wheel event is one the machine delivers | rust-core |
| `hv_forward` | whether a guest port may be forwarded to a host port | rust-core |
| `hv_gpu` | whether a guest draws with the computer's GPU or in software | rust-core |
| `hv_gpu_admit` | whether the 3D screen device passes a guest's command on, or which refusal it answers | rust-core |

Each module's entry point is `run`.
