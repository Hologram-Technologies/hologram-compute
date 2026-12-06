# hologram-hv, measured

2026-12-06, on this desktop (AMD Ryzen AI Max 390, 24 threads, Windows 11), inside WSL2 (Ubuntu, kernel 6.6.87.2, KVM nested under Hyper-V). Both engines run the same pinned files: `/srv/holo/vmlinuz`, `/root/hdebian/disk.img` and, for QEMU, `/srv/holo/initrd.img`. Both use 4 vCPUs and 2 GiB of RAM.

- **QEMU** is the baseline script `kvmbench.py`: QEMU 10.2.1, q35, `-cpu host`, SeaBIOS, the disk with `snapshot=on`.
- **hologram-hv** is `hv bench` (cold boot) and `hv wake`, with `HV_SECCOMP=kill`: any system call outside a thread's allowlist ends the process, and none did. Its initrd is the guest agent plus the root's own modules (`boot::MODULES`, taken from the pinned disk).
- The workload is the baseline's, byte for byte (`WORKLOAD` in `src/bin/hv.rs`): a perl prime sieve, gzip of perl, and find over `/usr/share`, run twice; then SHA-256 of 16 MB, and a 256 MB `dd` with fsync.

Unless a row says otherwise, figures are the median of three runs with a warm host page cache. Ranges are min–max.

| | QEMU (q35, KVM) | hologram-hv (KVM) | Target | Met? |
|---|---|---|---|---|
| Cold boot to the first command (agent answers) | — | **0.78 s** (0.73–0.79) | < 1 s | yes |
| Cold boot to the login prompt | 4.35 s (3.88–4.47) | **3.81 s** (3.48–4.05) | | |
| Cold boot to a shell (log in as root on the console) | 4.42 s (3.94–4.54) | **3.86 s** (3.52–4.40) | < 1 s | no: missed by 2.9 s |
| Wake from a κ snapshot to the first command | — | **0.11 s** (0.108–0.129) | < 200 ms | yes |
| Wake to the shell prompt on the console | — | **0.13 s** (0.127–0.153) | | |
| Wake with a cold host page cache (`drop_caches`) | — | 0.74–0.91 s | < 200 ms | no: missed by 0.5–0.7 s |
| Workload, first run | 0.474 s (one run) | **0.354 s** (0.301–0.427) | | |
| Workload, run again | 0.157 s (one run) | **0.168 s** (0.150–0.203) | | |
| SHA-256 of 16 MB | 0.018 s (one run) | 0.027 s (0.026–0.033) | | |
| `dd` 256 MB with fsync | 0.378 s (one run) | 1.19 s (1.09–1.21) | | no: 3× slower |
| Monitor memory (RSS less guest RAM), cold boot | not measured | **3.9 MB** | < 10 MiB | yes |
| Monitor memory after a wake | not measured | **9.4–12.5 MB** | < 10 MiB | partly: over by up to 2 MB when many disk blocks are named |
| Binary | QEMU: tens of MB plus SeaBIOS | **1.23 MB** (1.05 MB stripped), plus the 1.6 MB static agent inside the initrd | | |
| Bytes written at the first sleep, fresh store | — | 194 MB (every non-zero page and every written disk block is new) | | |
| Bytes written at a sleep after a wake | — | **5.5–8.8 MB** (only pages and blocks changed since the wake) | | |
| Bytes read to wake, to the first command | — | **24–32 MB** (6–8k pages of the 50k named) | | |
| Store after a cold boot, four sleeps and the workload | — | 296 MB (pack, index, locators) | | |

## What the numbers say

- **The guest runs as fast as under QEMU.** The workload's first run is faster: the root disk is read in place, verified piece by piece, with no qcow2 layer. Repeated runs and CPU-bound work match. Both engines get the same hardware virtualisation.
- **Writes are slower.** The 256 MB `dd` takes 1.2 s against 0.38 s. Every write lands in a sparse overlay file through the vCPU thread that took the exit, 128 KiB at a time; QEMU writes from its own I/O thread. Moving blk to an I/O thread with ioeventfd is the next step.
- **The console login is not the machine.** The guest is ready for commands in 0.78 s. After that come systemd's 1.2 s of userspace and agetty's ~1.7 s before it prints its prompt. That time is inside the pinned Debian; QEMU spends the same plus its firmware. The < 1 s target is met for "a shell command runs" and missed for "a login shell on the console".
- **Wake follows the working set.** About 6–8k of the 50k named pages are touched before the guest answers, and nothing else is read. With the store in the host's page cache that takes 0.11 s; from disk (WSL2's virtual disk, random 4 KiB reads) 0.74–0.91 s. Prefetching the previous wake's working set in pack order did not help, because those pages are scattered across the pack. Laying them out together at sleep would.
- **Sleep writes only what changed.** A sleep looks at every resident page and hashes it; a page whose digest equals its name is not written. KVM's dirty log would avoid the hashing, but under nested virtualisation it made every first write to a page trap, which doubled the `dd` time and slowed the boot. It remains available as `HV_DIRTY_LOG=1`.
- **Monitor memory** is small until names are held: 48 bytes per named page or disk block. A machine whose overlay holds 66k written blocks (the workload's deleted 256 MB file) carries 3 MB of disk names. Passing discards through virtio-blk would let the guest drop them.

## What was fixed on the way (each found by measuring)

- The kernel calibrated its local APIC timer against the PIT, failed under nested virtualisation, and fell back to almost no timer interrupts: systemd stalled in an RCU grace period and getty never printed. KVM emulates the TSC-deadline timer but its supported CPUID does not list it. Setting CPUID.1:ECX[24], as Firecracker does, fixed it.
- The CMOS RTC probe spent 1.35 s waiting on an update-in-progress bit that an absent device never clears. The FADT now says there is no CMOS RTC; the wall clock comes from kvm-clock.
- A partial write to a block not yet in the overlay lost the rest of the block. The disk's unit test caught it.

## Windows (WHP), tried here

`hv whp` creates a WHP partition, loads the same kernel through the same PVH code, and runs it. The pinned kernel takes the PVH entry, switches to long mode and runs its own code until its first I/O APIC access (`exit reason 1`, memory access at `gpa 0xfec00000`). WHP has no in-kernel I/O APIC or PIT, and its MMIO exits need an instruction emulator (`WHvEmulator`). Those two pieces are what remain before the shared virtio devices can be attached on Windows. Until then, a Windows computer with WSL2 runs the machine on KVM there, as measured above.

## Reproduce

```sh
# inside WSL2, as root, with the pinned files in place and the disk's modules mounted at /mnt/hd
cargo build --release -p hologram-hv --bins
RUSTFLAGS="-C target-feature=+crt-static" cargo build --release -p hologram-hv-agent --target x86_64-unknown-linux-gnu
hv import --store /root/hvstore --vmlinuz /srv/holo/vmlinuz --agent <agent> \
   --modules /mnt/hd/usr/lib/modules/6.12.118+deb13-amd64/kernel --disk /root/hdebian/disk.img
HV_SECCOMP=kill hv bench --store /root/hvstore --base <base κ>
HV_SECCOMP=kill hv wake  --store /root/hvstore --snapshot <snapshot κ> --disk /root/hdebian/disk.img --workload
```
