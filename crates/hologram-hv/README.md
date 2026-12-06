# hologram-hv

Hologram's native machine: the pinned Debian on the computer's own hypervisor, with no QEMU and no firmware. Its memory and disk are named by κ (BLAKE3), and its policy is a proved LexLean model projected to Rust.

## Use

```rust
use hologram_hv::{kvm::{import, KvmMachine}, Config, Machine};

let (base_k, base) = import(store, vmlinuz, agent, modules_dir, disk)?;     // once
let mut m = KvmMachine::boot(Config { store: store.into(), ..Config::default() }, &base)?;
let out = m.run("uname -a", Duration::from_secs(10))?;                       // through the guest agent
m.write_file("notes.txt", b"hello")?;                                          // /workspace
let (snapshot, stats) = m.sleep()?;                                            // one κ
let mut m = KvmMachine::wake(cfg, &snapshot, disk)?;                           // pages arrive on first touch
```

`policy::engine(hypervisor_present, person_allowed)` decides native or emulator. Every `Machine` call is first put to the model (`policy::allowed`), and state changes follow `policy::next`.

## Layout

| Path | What |
|---|---|
| `model/src/Policy.lex.tex`, `PolicyProofs.lex.tex` | the LexLean model and its proofs |
| `policy/` | the Rust packages `lexlean production build` projected from it (do not edit; rebuild with `lexlean production build --request model/production-request.json`) |
| `src/policy.rs` | the only bridge to the projected words |
| `src/boot.rs` | vmlinuz → ELF, the PVH entry, the initrd (agent + modules), ACPI tables, `hvm_start_info` |
| `src/virtio/` | virtio-mmio, split queues, the 16550 console, blk, 9p, net, vsock (shared by every backend) |
| `src/disk.rs` | the published κ disk under a copy-on-write overlay |
| `src/kappa.rs`, `src/pack.rs` | the sleep manifest; the pack store for small pieces |
| `src/kvm/` | the Linux backend: VM, vCPUs, exits, dirty logging, the userfaultfd pager, seccomp |
| `src/whp.rs`, `src/vz.rs` | Windows (WHP) and macOS (Virtualization.framework) |
| `agent/` | the guest agent: the initrd's `/init`, then a command server on vsock |
| `src/bin/hv.rs` | `hv import`, `hv bench`, `hv wake`, `hv run` |

## Security

- `unsafe` is denied crate-wide and allowed only in `kvm/mem.rs` (the guest mapping and `userfaultfd`), one call each in `kvm/mod.rs` (the memory slot, the vCPU kick, one `poll`), and the Windows and macOS backends' FFI. Every block carries a `SAFETY` note. Device code reaches guest memory only through bounded copies (`virtio::GuestMem`), and machine state goes to bytes through `kvm-bindings`' own `zerocopy` derives.
- Every vCPU, device and pager thread runs under a seccomp allowlist (`kvm/seccomp.rs`). None may open a file, and only the device thread may use sockets.
- The guest sees no host directory at all. `/workspace` is an in-memory 9P tree, the same code and snapshot format as the tab's.
- The network ends in a userspace NAT. TCP leaves only through the policy proxy: the name must be listed, every resolved address must pass the model's rule (no private, loopback, link-local or reserved ranges; ports 80 and 443 only), and a bare IP is never listed.
- vsock is host-initiated only, and a guest connection request is reset.

## Snapshot portability

See `docs/hv/snapshot-portability.md`.
