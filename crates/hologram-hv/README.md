# hologram-hv

Hologram's native machine: the pinned Debian on the computer's own hypervisor, with no QEMU and no firmware. Its memory and disk are named by κ (BLAKE3), and its policy is a proved LexLean model projected to Rust.

## Use

```rust
use hologram_hv::{kvm::{import, native::NativeMachine}, Config, Machine, Window};

let (base_k, base) = import(store, vmlinuz, agent, modules_dir, disk)?;   // once per base
let mut m = NativeMachine::new(Config { store: store.into(), ..Config::default() }, base);
m.write_file(Window::Own, "notes.txt", b"hello")?;                          // asleep: answered, no wake
let out = m.run(Window::Own, "uname -a", "/workspace", timeout)?;           // wakes first, then runs
let id = m.listen(Window::Own, Box::new(|bytes| { /* to the page's channel */ }))?;
let slept = m.sleep(Window::Own)?;                                           // Slept { label, stats }
let woke = m.wake(Window::Own, Some(published_label))?;                      // Woke { restored, ms }
```

On Windows the same lines use `hologram_hv::whp` in place of `hologram_hv::kvm` (`whp::{import, NativeMachine}`); measured numbers for both are in `docs/hv/MEASURED.md`.

The handle's methods are what the desktop app's `machine` plugin calls; the plugin's commands keep the page's names (`engine`, `wake`, `run`, `type`, `console`, `files` with `op` list, read, write or remove, `sleep`, `stop`) and map onto `policy::engine`, `wake`, `run` (stdout, stderr and exit code apart, in a working directory), `type_keys`, `listen`, `list_files`/`read_file`/`write_file`/`remove_file`, `sleep` and `stop`. Every call names its window and is put to the model first (`policy::answer`). Only Hologram's own window is granted (`policy::granted`, from which the plugin's capability file is generated). A call to a sleeping machine is answered, never refused: files from the workspace kept at sleep, run and type after a wake. A refusal's name on the page is `MachineError::code()`: `machine.grant`, `machine.busy` (waking or sleeping), `machine.call`, or `machine.failed`. `policy::engine(app, hypervisor, allowed)` decides native or the tab's emulator.

## Layout

| Path | What |
|---|---|
| `model/src/Policy.lex.tex`, `PolicyProofs.lex.tex` | the LexLean model and its proofs |
| `../hologram-hv-policy` | the Rust words `lexlean production build --request model/production-request.json` projected from it, carried unedited and held to their provenance digests |
| `src/policy.rs` | the only bridge to the projected words |
| `src/boot.rs` | vmlinuz → ELF, the PVH entry, the initrd (agent + modules), ACPI tables, `hvm_start_info` |
| `src/virtio/` | virtio-mmio, split queues, the 16550 console, blk, 9p, net (with forwarded ports), vsock, gpu (the screen, 2D), input (keyboard and pointer), shared by every backend |
| `src/disk.rs` | the published κ disk under a copy-on-write overlay |
| `src/kappa.rs`, `src/pack.rs` | the sleep manifest; the pack store for small pieces |
| `src/kvm/` | the Linux backend: VM, vCPUs, exits, dirty logging, the userfaultfd pager, seccomp |
| `src/whp/` | the Windows backend (Windows Hypervisor Platform, no WSL2): the partition, vCPUs, exits, sleep and wake |
| `src/ioapic.rs`, `src/rtc.rs`, `src/insn.rs` | what WHP leaves to the monitor: the I/O APIC, the CMOS clock, and the instruction behind a device access |
| `src/native.rs`, `src/base.rs` | the handle the app's plugin calls and the base import, shared by both backends |
| `src/vz.rs` | macOS (Virtualization.framework), compile-checked only |
| `agent/` | the guest agent: the initrd's `/init`, then a command server on vsock |
| `src/bin/hv.rs` | `hv import`, `hv bench`, `hv wake`, `hv run` |

## Security

- `unsafe` is denied crate-wide and allowed only in `kvm/mem.rs` (the guest mapping and `userfaultfd`), one call each in `kvm/mod.rs` (the memory slot, the vCPU kick, one `poll`), and the Windows and macOS backends' FFI. Every block carries a `SAFETY` note. Device code reaches guest memory only through bounded copies (`virtio::GuestMem`), and machine state goes to bytes through `kvm-bindings`' own `zerocopy` derives.
- Every vCPU, device and pager thread runs under a seccomp allowlist (`kvm/seccomp.rs`). None may open a file, and only the device thread may use sockets.
- On Windows there is no such filter yet: the backend's threads are not confined by the system. Everything else in this list holds there.
- The guest sees no host directory at all. `/workspace` is an in-memory 9P tree, the same code and snapshot format as the tab's.
- The network ends in a userspace NAT. TCP leaves only through the policy proxy: the name must be listed, every resolved address must pass the model's rule (no private, loopback, link-local or reserved ranges; ports 80 and 443 only), and a bare IP is never listed.
- vsock is host-initiated only, and a guest connection request is reset.
- The screen keeps no copy of the guest's pixels: a look reads what the guest flushed straight from guest memory and returns only the 64-pixel tiles that differ from what it last returned (one 64-bit sum is kept per tile). Sizes, resources and backing lists are bounded, and a command past a bound is answered with an error.
- A key or pointer event is in the guest's buffer when the call that brought it returns. Nothing reaches the guest from outside until a port is forwarded; a forward listens on `127.0.0.1` only and ends with the machine's sleep.
- Screen sizes, input events and forwarded ports are each judged by a projected word (`hvScreen`, `hvInput`, `hvForward`) before the machine acts.
- Machines of one owner can share a link (`Config::link`, `hv --link DIR --seat N`): a seat's socket in a directory only the owner can write. Each machine is still a process of its own with its own NAT and allow-list. Every frame is judged by a projected word: `hvLinkOut` puts a frame on the wire only from a machine with a seat, only under the seat's own address, and never when it is for the gateway; `hvLinkIn` lets a machine hear only what is addressed to it, or an ARP question about the link's subnet (`10.0.3.0/24`). The link's socket is bound before the device thread is confined; a machine with no seat behaves exactly as before.

## Snapshot portability

See `docs/hv/snapshot-portability.md`.
