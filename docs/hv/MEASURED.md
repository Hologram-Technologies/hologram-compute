# hologram-hv, measured

2026-12-06, on this desktop (AMD Ryzen AI Max 390, 24 threads, Windows 11), inside WSL2 (Ubuntu, kernel 6.6.87.2, KVM nested under Hyper-V). Both engines run the same pinned files: `/srv/holo/vmlinuz`, `/root/hdebian/disk.img` and, for QEMU, `/srv/holo/initrd.img`. Both use 4 vCPUs and 2 GiB of RAM.

- **QEMU** is the baseline script `kvmbench.py`: QEMU 10.2.1, q35, `-cpu host`, SeaBIOS, the disk with `snapshot=on`.
- **hologram-hv** is `hv bench` (cold boot) and `hv wake`, with `HV_SECCOMP=kill`: any system call outside a thread's allowlist ends the process, and none did. Its initrd is the guest agent plus the root's own modules (`boot::NEEDED`, resolved through the disk's own `modules.dep`).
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

## The screen, the keyboard, the pointer and a forwarded port

2026-12-07, same desktop, same WSL2. The guest is a Debian 13 image with GNOME Shell 48.7 (1002 packages plus `openssh-server`), started as a real session by GDM on the machine's own screen: Linux's unmodified `virtio_gpu` and `virtio_input` drivers on three new virtio-mmio devices. No GPU is passed to the guest, so GNOME draws in software (Mesa llvmpipe). 4 vCPUs, 3 GiB. The measuring runs used `HV_SECCOMP=kill`; none was killed. `hv screen` did the measuring; each phase lasted 4 s (the wake rows: 6 s runs, before tiles were compared).

| | 1920x1080 | 3840x2160 |
|---|---|---|
| Wake to the first command (warm cache) | 2.1 s | 1.7 s |
| Wake to the first frame on the screen | 5.7 s | 5.8 s |
| Guest adopts a size it did not sleep with | — | 8.8 s |
| A look at the whole screen | 8.3 MB in 3.5–4.7 ms | 33.2 MB in 15.5 ms |
| Idle desktop: frames, bytes | 0, 0 | 0, 0 |
| Pointer moving (125 positions a second): frames, bytes | 0, 0 | 0, 0 |
| Typing in the text editor: frames a second | 12.8 | 12.2 |
| Typing: bytes per look, median | 32 KB (2 tiles) | 64 KB (4 tiles) |
| Typing: frame finished to rectangles in the host, median (p95) | 1.5 ms (1.8–2.3) | 5.9 ms (9.3) |
| Dragging a 700x520 window: frames a second | 106 | 58 |
| Dragging: bytes per look, median | 1.1 MB | 1.2 MB |
| Dragging: frame finished to rectangles in the host, median (p95) | 1.8 ms (2.5) | 7.2 ms (13.0) |
| Bytes per look before tiles were compared, typing and dragging | 8.3 MB (the whole screen) | 33.2 MB (the whole screen) |
| The screen rebuilt from the looks' rectangles alone equals the screen | yes, every pixel | yes, every pixel |

- **Keys reach the guest.** 75 key presses typed "hologram " into GNOME's search and into the text editor; the screenshots show the text.
- **The pointer reaches the guest.** Sent to the centre, the guest reports its cursor at (949, 528) of 1920x1080 and (1909, 1068) of 3840x2160: the centre less the cursor's hot spot. The cursor is its own plane, so moving it changes no pixel of the frame; the host draws it from the 64x64 image the device hands over.
- **A forwarded port carries SSH.** Guest port 22 forwarded to a free port on `127.0.0.1`: the SSH banner arrived in 27.5 ms, and `ssh root@127.0.0.1 "uname -sr; hostname"` returned in 0.61 s. After the forward was closed, a new connection was refused. Nothing is forwarded until asked.
- **A machine that slept before these devices existed still wakes.** Its guest sees the four devices it knew.
- **Monitor memory** after a cold boot to the desktop at 1920x1080: 5.7 MB. The device keeps no pixels; it holds the page list of each guest buffer.

What the numbers say:

- **An idle screen and a moving pointer cost nothing.** No frame, no byte.
- **GNOME reports the whole screen as changed on every frame**, so the device does not trust that. A look cuts what was flushed into tiles of 64 pixels a side, keeps one 64-bit sum of each tile it has shown, and returns only the tiles whose sum differs. A typed letter then leaves the host as 32 KB, not 8.3 MB (about 250 times less); a moving window as 1.1 MB, not 8.3 MB (7 times less), and at 3840x2160 as 1.2 MB, not 33.2 MB (27 times less). The sums take 16 bytes a tile: 8 KB at 1920x1080.
- **Reading and summing what was flushed is now the cost of a frame in the host**: 1.5–1.8 ms at 1920x1080 and 6–7 ms at 3840x2160, less than the plain copy cost before. The 8 ms target for the app is met at the first size; at the second the median meets it and the slowest frame in twenty (9–13 ms) does not. The whole flushed screen is still read once from guest memory; a compositor that flushed only its own damage would remove that too.
- **A changed tile is returned whole**, 16 KB, even when the guest flushed a smaller rectangle inside it. Its sum covers all of it, and the guest may already have drawn elsewhere in the tile for a frame it has not flushed; cutting the tile to the flushed rectangle would leave that part stale.
- **The sum is not a proof.** Two different tiles share a sum with a chance of about one in 2^64; that tile would then stay stale until it next changed. A whole look always returns everything.
- **Frame rate is the guest's software drawing**, not the device: 58–106 frames a second while a window moves, 12 while typing (the editor redraws once a key). A local Linux desktop draws on a GPU. Reaching it at larger windows and sizes needs the guest to draw on the computer's GPU (virtio-gpu with Venus or virgl), which this device does not do.
- **The earlier drag figures were wrong.** The first version of this section gave 35–46 frames a second for a dragged window. The tool sent the held key and the button press together, the guest did not always take them in that order, and with every look a whole screen nothing showed whether the window moved. The tool now waits between the two and saves a picture mid-drag; the figures above are from runs where the window followed the pointer.

Not measured or not working:

- **7680x4320 does not work yet.** The guest took the size (its pointer range became 7680x4320), then the device refused one of its buffers (`RESOURCE_CREATE_2D` answered `INVALID_PARAMETER`) and the screen stayed blank. Not yet diagnosed.
- Time from a key press to the changed pixel. The parts are measured (delivery is in the call; a frame reaches the host in 3–12 ms) but not the sum.
- The path from these rectangles to pixels in the app's window (the Tauri side), and anything on macOS. Windows is measured below.
- The SSH test ran with seccomp in its default mode (a refused call fails), not `kill`.
- One wake of about a dozen did not reach the agent in 30 s; not reproduced, not diagnosed.

Reproduce:

```sh
hv screen --store S --base K --screen 1920x1080 --allow snapshot.debian.org --setup '<start gdm, install sshd>' --forward 22 --ssh KEY --sleep
HV_SECCOMP=kill hv screen --store S --snapshot K2 --disk disk.img --screen 3840x2160 --png shot --measure 4 --app '<start gnome-text-editor>'
```

## Alpine with Xfce, on Alpine's own kernel

Alpine 3.24.4 with Xfce 4.20 (lightdm logging one user in, Xorg on the modesetting driver, no GL), a 1.6 GB ext4
disk, on Alpine's `linux-virt` 6.18.66. That kernel differs from Debian's in three ways the import now handles: its
bzImage payload is gzip, not zstd; its modules are gzip files it cannot unpack itself (`CONFIG_MODULE_DECOMPRESS` is
off), so the import unpacks them and the agent loads them plain; and its module files have other names and places,
so the initrd's modules are found by name through the disk's own `modules.dep` (`boot::NEEDED`). The Debian machine
was imported, booted and run through its workload again with the same build (`workload_ok true`).

One run each, 2048 MiB, 4 vCPUs, WSL2 on KVM, the machine woken from a snapshot taken with the desktop up. The
drag is a terminal window moved on a circle with the pointer.

| | 1920x1080 | 3840x2160 |
|---|---|---|
| wake to the first frame | 0.29 s | 0.40 s |
| the new screen size taken by X | (unchanged) | 0.79 s |
| typing, bytes per look (median) | 16 KB | 32 KB |
| typing, look (median) | 1.7 ms | 7.9 ms |
| drag, looks with the guest's frames per second | 188 | 85 |
| drag, bytes per look (median) | 1.2 MB | 1.2 MB |
| drag, look (median) | 1.9 ms | 6.2 ms |
| guest memory resident | 271 MB | 555 MB |

The same image on Debian's 6.12 kernel, before this change, gave 209 and 126 looks per second for the drag and the
same bytes; the difference is within what one run on a loaded computer shows, and neither is a claim about the
kernels. X does not take a new screen size by itself: the image has a udev rule that runs `xrandr --auto` when the
display changes. The pointer's image arrives on the cursor queue and moving the pointer changes no tile.

Not exact once: at 3840x2160 on this run the screen rebuilt from the looks differed from a whole look in 41 of
8,294,400 pixels; at 1920x1080, and in every earlier run at either size, none differed. The comparison is made after
the drag ends, and something the guest drew between the last look and the whole look would show this way; that is
not established.

### How much of the screen the guest flushes

2026-12-07, the same image booted from its base (no snapshot woken), Xorg 21.1.26 on the modesetting driver
("Damage tracking initialized", no shadow buffer), 2048 MiB, 4 vCPUs, `HV_SECCOMP=kill`, one run each. A second
machine of the same size was running beside it on the same computer throughout. `hv screen --measure` now prints
two more lines per phase, from two counters the device keeps (`Display::work`): the pixels the guest flushed per
frame and the pixels a look read from guest memory, each as a share of the screen. The build that ran also printed
one line for every transfer, flush and scanout command.

| | 1920x1080 | 3840x2160 |
|---|---|---|
| Xfce's compositor off: typing, flushed per frame | 100% | 100% |
| compositor off: typing, read per look | 100% | 100% |
| compositor off: typing, look (median, p95) | 1.5 ms, 2.1 ms | 5.4 ms, 7.2 ms |
| compositor off: key to the frame that shows it (median) | 6.8 ms | 3.8 ms |
| compositor off: drag, flushed per frame | 100% | 100% |
| compositor off: drag, guest frames a second | 201 | 189 |
| compositor off: drag, look (median, p95) | 1.6 ms, 2.4 ms | 4.8 ms, 5.6 ms |
| compositor off: drag, bytes per look (median) | 1.2 MB | 0.6 MB |
| compositor on: typing, flushed per frame | 100% | 100% |
| compositor on: typing, look (median, p95) | 1.4 ms, 1.7 ms | 4.9 ms, 5.6 ms |
| compositor on: key to the frame that shows it (median) | 5.5 ms | 7.2 ms |
| compositor on: drag, flushed per frame | 100% | 100% |
| compositor on: drag, guest frames a second | 206 | 147 |
| compositor on: drag, look (median, p95) | 1.5 ms, 2.0 ms | 5.1 ms, 6.4 ms |
| compositor on: drag, bytes per look (median) | 1.2 MB | 1.0 MB |
| screen rebuilt from the looks equals the screen | yes, every pixel | yes, every pixel |

- **Xfce on X flushes the whole screen for every frame, as GNOME does**, with its compositor on or off. So every
  look still reads the whole screen once to compare its tiles; a typed letter costs the host the same read as a
  moved window.
- **It is the guest's kernel that sends the whole screen, from the first frame after boot.** Every transfer and
  every flush of the screen's buffer in the four runs covered the whole screen: 1082 of 1082 and 1122 of 1122 at
  1920x1080, 1013 of 1013 and 821 of 821 at 3840x2160. The only smaller transfers were the 64 by 64 pointer
  image. Each boot set the scanout four times; none of those was during typing or the drag in an earlier traced
  run, so the guest was not switching between two buffers.
- **The likely cause, read in the kernel's source and not confirmed by an experiment.** Xorg hands the kernel
  the rectangles it drew (`drmModeDirtyFB`). Linux's `virtio_gpu` sets `ignore_damage_clips` on the plane's state
  when the plane's framebuffer changes (`virtgpu_plane.c`), the next state is a copy of the last
  (`__drm_atomic_helper_plane_duplicate_state`), and nothing found in v6.12, v6.18 or the current tree sets the
  flag back. With it set, the damage helper answers with the whole plane. A kernel built with the flag cleared in
  the copy would show whether that is all of it.
- **What a guest that flushed only its rectangles would save**: the read and the sums of the unchanged part, which
  is nearly all of the 1.5 ms and 5 ms of a look while typing.
- **These are not a comparison with the table above.** The runs differ: a boot here and a wake there, the
  window's size and path, a second machine running beside this one, and a line printed per command.
- An earlier set of these runs woke a snapshot taken before the host computer restarted that day; machines woken
  from such snapshots were later seen to stall on input, so those figures are not given. They showed the same
  100%. Some long `--setup` commands did not return on that machine; that is not diagnosed and was not tried on
  this one.

## Windows (WHP)

2026-12-07, the same desktop, Windows 11 itself: `hv.exe` is a Windows program that runs the machine through the Windows Hypervisor Platform. WSL2 takes no part. The same pinned kernel, agent, modules and disks as above; the KVM column was measured again the same day, inside WSL2, from the same source.

The pinned Debian, 4 vCPUs, 2 GiB (`hv bench`, then `hv wake`):

| | WHP on Windows | KVM in WSL2 |
|---|---|---|
| Cold boot to the agent's first answer | 0.89 s | 0.67 s |
| Cold boot to the login prompt | 3.65 s | 3.27 s |
| Cold boot to a shell | 3.69 s | 3.31 s |
| Workload, first run / again | 0.293 s / 0.143 s | 0.320 s / 0.164 s |
| SHA-256 of 16 MB | 0.025 s | 0.036 s |
| Write 256 MB and sync | 0.73 s | 1.29 s |
| First sleep | 0.51 s | 2.10 s |
| Wake to a shell | 0.10–0.13 s (3 runs) | 0.13 s |
| Bytes read from the store by then | 196 MB (every named page) | 24 MB (the pages touched) |
| Monitor memory after the workload | 6.9 MB | 4.6 MB |
| Monitor memory after a wake | 12.4 MB | 10.2 MB |

The GNOME desktop (the Debian 13 image of the section above), 4 vCPUs, 3 GiB, 1920x1080, woken from sleep, each phase 4 s (`hv screen --measure 4`):

| | WHP on Windows | KVM in WSL2 (from above) |
|---|---|---|
| Wake to the first command | 0.49 s | 2.1 s |
| Wake to the first frame on the screen | 0.51 s | 5.7 s |
| A look at the whole screen | 8.3 MB in 4.4 ms | 8.3 MB in 3.5–4.7 ms |
| Idle desktop: frames, bytes | 0, 0 | 0, 0 |
| Idle desktop: host processor time | 4.7 % of one processor | not measured |
| Idle desktop: monitor memory / guest memory held | 46.9 MB / 1.65 GB | 5.7 MB / not recorded |
| Pointer moving: frames, bytes | 0, 0 | 0, 0 |
| Typing in the text editor: frames a second | 12.8 | 12.8 |
| Typing: frame finished to rectangles in the host, median (p95) | 1.1 ms (1.5) | 1.5 ms (1.8–2.3) |
| Dragging a 700x520 window: frames a second | 97 (93 in an earlier run) | 106 |
| Dragging: frame finished to rectangles in the host, median (p95) | 1.3 ms (1.6) | 1.8 ms (2.5) |
| The screen rebuilt from the looks' rectangles alone equals the screen | yes, every pixel | yes, every pixel |

Also checked on Windows: the guest sees 4 processors and can run on each; a listed name is reached and an unlisted one is refused; guest port 22 forwarded to `127.0.0.1` gave the SSH banner in 25.8 ms and was refused after the forward closed; the pointer sent to the centre is at (949, 528) in the guest; `hv api` (the plugin's handle: files while asleep, wake on first use, sleep, wake again, stop) passes every check; a machine that slept on WHP is refused by KVM by name, and the same check refuses the other direction.

How it differs from KVM, and what that costs:

- **The platform gives a processor and a local APIC, nothing else.** The I/O APIC, the CMOS clock and the decoding of the instruction behind a device access are this crate's (`ioapic.rs`, `rtc.rs`, `insn.rs`).
- **The guest's clock is Hyper-V's**, not KVM's, so the guest finds a different clock device. A machine therefore wakes only on the backend it slept on; the other refuses it by name (`whp.backend`). One snapshot for both needs a clock both offer; see `snapshot-portability.md`.
- **A wake reads every named page first** (1.65 GB in 0.5 s for the desktop, from a warm file cache). KVM fetches a page on first touch. With a cold cache or a store on another computer the Windows wake grows with the machine's size; fetching on first touch there is not built.
- **Guest memory is committed whole.** Windows charges all of the machine's RAM against the commit limit at boot, though physical memory is taken only as pages are touched.
- **No system-call filter.** Linux threads run under seccomp; Windows has no equivalent built here. The guest is still confined by the partition, the devices' bounds and the policy words.
- **The monitor holds more memory with a screen** (46.9 MB against 5.7 MB). The measuring tool's own copy of the screen and its PNGs are in that figure on Windows; the split was not taken.

Not measured or not working on Windows:

- A cold boot straight to the GNOME desktop (only the wake was timed; the one cold boot also installed packages).
- 3840x2160 and larger; resizing a woken screen.
- SSH through the forward (the banner arrived; no key was installed to log in).
- A wake with a cold file cache.
- In CI: the hosted Windows runner runs the crate's unit tests and one test that runs guest code in a partition if the platform is present there, and says so if it is not. The whole-machine test (`tests/whp_machine.rs`: boot, run, sleep, wake) needs the pinned files and runs on a computer that has them, as on Linux.

Reproduce:

```sh
cargo build --release -p hologram-hv --bin hv
hv import --store S --vmlinuz vmlinuz --agent hologram-hv-agent --modules <kernel modules dir> --disk disk.img
hv bench --store S --base <base κ> ; hv wake --store S --snapshot <κ> --disk disk.img --workload
hv api --store S --base <base κ>
HV_STORE=S HV_BASE=<base κ> HV_DISK=disk.img cargo test --release -p hologram-hv --test whp_machine
```

## The graphics card

The command is `scripts/hv-gpu-card.sh`. A real-card run needs Linux x86-64, `/dev/kvm`, a DRM render node, a host and guest renderer that is not a software driver, virglrenderer, and a guest (`HV_STORE`, `HV_BASE`, `HV_DISK`). `--require-card` fails if the host or the guest reports `llvmpipe`, `lavapipe` or another software driver.

2026-12-30, this cloud computer (Intel Xeon, 4 processors, Linux 6.12.120): no `/dev/kvm`, no DRM render node, host renderer `llvmpipe (LLVM 20.1.2, 256 bits)`. `scripts/hv-gpu-card.sh` labelled the run **software**. The software renderer test drew a 64×64 red pixel `[0, 0, 255, 255]` and, after the storm, green `[0, 255, 0, 255]`; both gpu3d tests passed in 15.91 s. `scripts/hv-gpu-card.sh --require-card` failed: `real-card run needs /dev/kvm; this host has none`. No guest was booted, so there is no guest renderer name, no image comparison, and no frame time at 1920×1080 or 3840×2160. These are not GPU figures.

## Reproduce

```sh
# inside WSL2, as root, with the pinned files in place and the disk's modules mounted at /mnt/hd
cargo build --release -p hologram-hv --bins
RUSTFLAGS="-C target-feature=+crt-static" cargo build --release -p hologram-hv-agent --target x86_64-unknown-linux-gnu
hv import --store /root/hvstore --vmlinuz /srv/holo/vmlinuz --agent <agent> \
   --modules /mnt/hd/usr/lib/modules/6.12.118+deb13-amd64/kernel --disk /root/hdebian/disk.img
# --modules is the kernel release's `kernel` folder; `modules.dep` is read from beside it
HV_SECCOMP=kill hv bench --store /root/hvstore --base <base κ>
HV_SECCOMP=kill hv wake  --store /root/hvstore --snapshot <snapshot κ> --disk /root/hdebian/disk.img --workload
```
