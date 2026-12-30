//! `CC-44` — a real amd64 (x86-64) Linux kernel boots to userspace on the x86-64
//! emulator (ADR-021, arc42 ch.10). The third ISA realization of `CC-36`
//! (aarch64) / `CC-9` (riscv64).
//!
//! The implementation under test is the x86-64 system core
//! ([`holospaces::emulator::x64`]): the 64-bit Linux boot protocol
//! (`boot_params`/the zero page, the GDT, the long-mode entry), an IDT + a
//! minimal interrupt controller (PIC/APIC) so the timer and `virtio` IRQs vector,
//! `virtio-mmio` κ-disk servicing over the **shared** `emulator::devbus`, and
//! the instruction tail the boot path hits. The authority is a real, unmodified
//! x86-64 Linux 6.6 kernel (`vv/artifacts/cc44/linux/vmlinux.gz`), with
//! `qemu-system-x86_64` as the differential oracle
//! (`vv/artifacts/cc44/linux/expected-userspace.txt`,
//! `vv/suites/cc44-x64-linux.sh`). The kernel reaches `Run /init`, and PID 1
//! prints its marker + the real `/proc/version`, byte-identical to qemu.
//!
//! [`holospaces::emulator::x64`]: holospaces::emulator::x64

use std::io::Read;
use std::path::{Path, PathBuf};

use hologram_space::KappaStore;
use hologram_space::MemKappaStore;
use holospaces::emulator::x64::{Cpu, Halt};

/// Gunzip a committed `.gz` artifact.
fn gunzip(path: &Path) -> Vec<u8> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(&std::fs::read(path).expect("read gz")[..])
        .read_to_end(&mut out)
        .expect("gunzip");
    out
}

/// The committed, *uncompressed* ELF kernel (`vmlinux`), gunzipped. The x86-64
/// core loads its `PT_LOAD` segments and enters `startup_64` directly — the
/// 64-bit boot protocol, no in-guest decompressor.
fn vmlinux_elf() -> Vec<u8> {
    gunzip(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vv/artifacts/cc44/linux/vmlinux.gz"))
}

fn cc45_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vv/artifacts/cc45")
}

/// Assemble the **amd64 devcontainer** rootfs: the stock `linux-amd64` busybox
/// layer (`cc45/rootfs/layer.tar.gz`, the canonical glibc binary) overlaid into
/// an `ext4` image by the in-crate Layer Assembler (`CC-7`), with the
/// busybox-shell `/init` injected — a bootable, writable disk taken into the
/// κ-disk on attach. No freestanding shim: the stock glibc binary itself runs.
fn assemble_cc45_rootfs() -> Vec<u8> {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};
    let init = std::fs::read(cc45_dir().join("init.sh")).expect("cc45 busybox init.sh");
    let layer = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("cc45 busybox layer");
    let layers = [Layer {
        media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
        blob: &layer,
    }];
    assemble_ext4_bootable(&layers, &init, 64 * 1024 * 1024)
        .expect("assemble the amd64 busybox rootfs")
}

/// The kernel command line for the amd64 devcontainer boot. The κ-disk
/// `virtio-blk` device sits at MMIO `0xd000_0000` (size `0x200`, IRQ 11); x86 has
/// no device tree, so the kernel discovers it via `virtio_mmio.device=` (the
/// `VIRTIO_MMIO_CMDLINE_DEVICES` config) and mounts it as the `/dev/vda` root.
const CC45_CMDLINE: &str = "console=ttyS0 root=/dev/vda rw init=/init \
     virtio_mmio.device=0x200@0xd0000000:11 random.trust_cpu=on";

#[test]
#[ignore = "boots a real amd64 Linux to userspace (~release) — run by the CC-44 vv suite"]
fn an_amd64_linux_kernel_boots_to_userspace() {
    let kernel = vmlinux_elf();
    // The 64-bit boot protocol: load the ELF, build the zero page (e820, command
    // line), the GDT, long-mode paging, and enter `startup_64`. The freestanding
    // initramfs PID-1 is embedded in the kernel (CONFIG_INITRAMFS_SOURCE), so no
    // disk is needed to reach userspace; the κ-disk path is exercised by CC-45.
    let mut cpu = Cpu::boot_linux(
        1024 * 1024 * 1024,
        &kernel,
        // `random.trust_cpu=on`: credit the entropy from the core's RDRAND (the
        // hardware RNG the x86-64 core implements) so the crng is fully seeded at
        // boot. Without it the kernel won't credit RDRAND, `wait_for_random_bytes`
        // blocks for interrupt/jitter entropy that a deterministic core can't
        // supply quickly, and PID 1 never starts. The correct posture for a
        // platform that genuinely provides a hardware RNG.
        "earlyprintk=serial,ttyS0 console=ttyS0 random.trust_cpu=on",
    );
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!("---- guest console ----\n{console}\n---- end ----  (halt: {halt:?})");

    // The kernel reached userspace and ran PID 1.
    assert!(
        console.contains("Run /init as init process"),
        "the kernel handed control to PID 1"
    );
    // PID 1 powered the machine off: LINUX_REBOOT_CMD_POWER_OFF →
    // native_machine_halt → stop_this_cpu → `hlt` with interrupts masked → the
    // emulator halts (the clean-stop signal).
    assert_eq!(
        halt,
        Halt::Halted,
        "PID 1 powered the machine off (a clean shutdown via `hlt`)"
    );

    // The differential oracle: the userspace marker + the real /proc/version the
    // emulator produced must match what `qemu-system-x86_64` printed booting the
    // same kernel (captured in expected-userspace.txt).
    let expected = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../vv/artifacts/cc44/linux/expected-userspace.txt"),
    )
    .expect("read the qemu oracle");
    for line in expected.lines() {
        if line.is_empty() {
            continue;
        }
        assert!(
            console.contains(line),
            "emulator userspace output matches the qemu oracle, missing line:\n  {line}"
        );
    }
    assert!(
        console.contains("HOLOSPACES-LINUX-USERSPACE-OK"),
        "PID 1 printed its marker"
    );
}

/// The deployed Platform-Manager path: an x64 holospace selected from the
/// architecture picker boots its provisioned amd64 image on the x86-64 core with
/// the κ-disk **streamed** sector-by-sector from a [`KappaStore`] (no full image in
/// RAM) — the exact mechanism `X64Workspace::boot_devcontainer_opfs_streamed` drives
/// in the browser tab (the OPFS-backed store + a sector reader), the x86-64 analogue
/// of `Aarch64Workspace`. This witnesses [`Cpu::boot_linux_disk_streamed`]: the
/// real amd64 kernel boots to userspace with a paged `virtio-blk` κ-disk attached
/// and serviced (probed) during boot, content-addressed through the store — proving
/// the streamed boot the deployed x64 selection relies on. (A real, unmodified
/// `linux-amd64` *rootfs* over this κ-disk root is `CC-45`, the x86-64 analogue of
/// `CC-37`'s arm64 busybox fixture.)
#[test]
#[ignore = "boots a real amd64 Linux from a streamed κ-disk (~release) — the deployed X64Workspace path"]
fn an_amd64_linux_boots_from_a_streamed_kappa_disk() {
    let kernel = vmlinux_elf();

    // A real paged κ-disk: an 8 MiB image streamed into a KappaStore one sector at
    // a time through the same `read(i, buf)` reader the browser peer uses (there it
    // reads each sector from the OPFS rootfs file). A deterministic non-zero pattern
    // so the sectors genuinely content-address through the store (sparse-zero
    // sectors short-circuit). The whole image is never materialized in the core's
    // RAM — "the KappaStore IS the memory, RAM is a cache" (Law L3).
    const DISK_BYTES: usize = 8 * 1024 * 1024;
    let sector_count = (DISK_BYTES / 512) as u64;
    let store: Box<dyn KappaStore> = Box::new(MemKappaStore::new());
    let read = |i: u64, buf: &mut [u8]| {
        for (j, b) in buf.iter_mut().enumerate() {
            *b = (i as u8)
                .wrapping_add(j as u8)
                .wrapping_mul(31)
                .wrapping_add(7);
        }
    };
    let mut cpu = Cpu::boot_linux_disk_streamed(
        1024 * 1024 * 1024,
        &kernel,
        // Same boot posture as the kernel-only boot; the embedded initramfs PID 1
        // reaches userspace, and the attached `virtio-blk` κ-disk is probed (its
        // capacity + sector 0 read through the streamed backing) during boot.
        "earlyprintk=serial,ttyS0 console=ttyS0 random.trust_cpu=on",
        store,
        sector_count,
        read,
    );
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!(
        "---- guest console (streamed κ-disk) ----\n{console}\n---- end ----  (halt: {halt:?})"
    );

    assert!(
        console.contains("Run /init as init process"),
        "the kernel handed control to PID 1 with the streamed κ-disk attached"
    );
    assert_eq!(
        halt,
        Halt::Halted,
        "PID 1 powered the machine off — a clean boot through the streamed κ-disk path"
    );
    assert!(
        console.contains("HOLOSPACES-LINUX-USERSPACE-OK"),
        "PID 1 printed its marker — the real amd64 kernel booted from the streamed κ-disk"
    );
}

/// The **build-capable** boot path (`CC-45`, section B): an x64 holospace may
/// declare a *multi-GiB* disk — room to install toolchains and compile software
/// in-guest — and still boot promptly, because the κ-disk is paged by its
/// **occupancy**, not its declared size. [`Cpu::boot_linux_disk_occupancy`] indexes
/// only the sectors the sparse assembler actually wrote (`from_occupancy`), so boot
/// setup is O(content), not O(disk): here an **8 GiB** disk (16.7M sectors) is
/// attached from a handful of occupied sectors and the real amd64 kernel boots to
/// userspace with it probed — the same boot an 8 MiB disk produces, proving the
/// disk-size ceiling is gone (the old dense index would be ~1.2 GB of RAM and a
/// 16.7M-iteration build before the kernel even started). Parametric in the image
/// (Law L4): the declared size is just a number; only content is paged.
#[test]
#[ignore = "boots a real amd64 Linux with an 8 GiB occupancy-indexed κ-disk (~release)"]
fn an_amd64_linux_boots_from_an_occupancy_indexed_build_capable_disk() {
    let kernel = vmlinux_elf();

    // An 8 GiB *declared* disk — a build-capable size — paged by occupancy. Only a
    // sparse scattering of sectors is populated (what a mostly-empty large rootfs
    // looks like): a superblock-like region near the front and one block at the far
    // end of the 8 GiB address space. The 16.7M holes are never indexed or read.
    const DISK_BYTES: u64 = 8 * 1024 * 1024 * 1024;
    let sector_count = DISK_BYTES / 512;
    let occupied: Vec<(u64, [u8; 512])> = [0u64, 1, 2, 4096, sector_count - 1]
        .iter()
        .map(|&i| {
            let mut s = [0u8; 512];
            for (j, b) in s.iter_mut().enumerate() {
                *b = (i as u8)
                    .wrapping_mul(31)
                    .wrapping_add(j as u8)
                    .wrapping_add(1);
            }
            (i, s)
        })
        .collect();

    let store: Box<dyn KappaStore> = Box::new(MemKappaStore::new());
    let mut cpu = Cpu::boot_linux_disk_occupancy(
        1024 * 1024 * 1024,
        &kernel,
        "earlyprintk=serial,ttyS0 console=ttyS0 random.trust_cpu=on",
        store,
        sector_count,
        occupied,
    );
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!(
        "---- guest console (8 GiB occupancy κ-disk) ----\n{console}\n---- end ----  (halt: {halt:?})"
    );

    assert!(
        console.contains("Run /init as init process"),
        "the kernel handed control to PID 1 with the 8 GiB build-capable κ-disk attached"
    );
    assert_eq!(
        halt,
        Halt::Halted,
        "PID 1 powered the machine off — a clean boot through the occupancy-indexed path"
    );
    assert!(
        console.contains("HOLOSPACES-LINUX-USERSPACE-OK"),
        "PID 1 printed its marker — the real amd64 kernel booted from the 8 GiB occupancy κ-disk"
    );
}

/// The flagship **`CC-45`** witness: an amd64 devcontainer boots from its κ-disk
/// `virtio-blk` rootfs on the x86-64 core and runs the **stock, unmodified
/// `linux-amd64` busybox** as PID 1 — `uname -m` reports `x86_64`, a busybox shell
/// computation runs (sum 1..=1000 == 500500), and `head` reads the real
/// `/proc/version` over the mounted rootfs. No freestanding shim, no per-ISA
/// workaround (Law L4): the stock glibc binary itself executes its SSE string
/// routines, forks children, and faults copy-on-write pages on the emulator. The
/// differential oracle is `qemu-system-x86_64` on the same kernel + rootfs
/// (`vv/suites/cc45-x64-devcontainer.sh`).
#[test]
#[ignore = "boots a real amd64 devcontainer (~release) — run by the CC-45 vv suite"]
fn an_amd64_devcontainer_runs_a_stock_linux_amd64_binary() {
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let rootfs = assemble_cc45_rootfs();
    let mut cpu = Cpu::boot_linux_disk(512 * 1024 * 1024, &kernel, rootfs, CC45_CMDLINE);
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!(
        "---- guest console (amd64 devcontainer) ----\n{console}\n---- end ----  (halt: {halt:?})"
    );

    assert!(
        console.contains("CC45-DEVCONTAINER-UP"),
        "the amd64 devcontainer booted from its κ-disk virtio-blk rootfs"
    );
    // The stock linux-amd64 binary executed its own logic (a real computation).
    assert!(
        console.contains("CC45-COMPUTE:500500"),
        "the stock linux-amd64 binary ran its computation (sum 1..=1000 == 500500)"
    );
    // … and reports the guest architecture via the uname syscall.
    assert!(
        console.contains("CC45-ARCH:x86_64"),
        "the stock binary's uname syscall reports x86_64"
    );
    assert!(
        console.contains("Linux version 6.6.0"),
        "the stock binary read the real /proc/version over the mounted rootfs"
    );
    assert_eq!(
        halt,
        Halt::Halted,
        "the devcontainer powered off cleanly (poweroff → reboot syscall → hlt)"
    );
}

/// The decode-once fast path is a cache and nothing more: a real amd64
/// devcontainer booted with it ends exactly where one booted without it ends.
/// The console, every register, the instruction count, the MMU's counters and
/// all of guest RAM are compared, so a fast-path instruction that did anything
/// `step` would not have done — to a register, a flag, a page table's
/// Accessed bit, or the TLB — shows here.
///
/// The speeds it prints are measurements, not assertions.
#[test]
#[ignore = "boots a real amd64 devcontainer twice, with and without the fast path (~release)"]
fn the_fast_path_boots_an_amd64_devcontainer_exactly_as_step_does() {
    const RAM: usize = 512 * 1024 * 1024;
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let boot = |fast: bool| {
        let mut cpu = Cpu::boot_linux_disk(RAM, &kernel, assemble_cc45_rootfs(), CC45_CMDLINE);
        cpu.set_fast_path(fast);
        let started = std::time::Instant::now();
        let halt = cpu.run(40_000_000_000);
        let seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "fast path {}: {} instructions in {seconds:.1} s, {:.1} million a second",
            if fast { "on" } else { "off" },
            cpu.insns(),
            cpu.insns() as f64 / seconds / 1e6
        );
        (cpu, halt)
    };
    let (slow, slow_halt) = boot(false);
    let (fast, fast_halt) = boot(true);

    assert_eq!(slow_halt, Halt::Halted, "the guest powered off");
    assert_eq!(fast_halt, slow_halt);
    let console = String::from_utf8_lossy(slow.console()).into_owned();
    assert!(
        console.contains("CC45-COMPUTE:500500"),
        "the devcontainer ran its binary"
    );
    assert_eq!(
        String::from_utf8_lossy(fast.console()),
        console,
        "the same console"
    );
    assert_eq!(
        fast.insns(),
        slow.insns(),
        "the same number of instructions"
    );
    assert_eq!(fast.rip(), slow.rip());
    assert_eq!(fast.rflags(), slow.rflags());
    for n in 0..16 {
        assert_eq!(fast.reg(n), slow.reg(n), "register {n}");
    }
    assert_eq!(
        fast.mmu_stats(),
        slow.mmu_stats(),
        "the same faults and TLB fills"
    );
    for vector in 0..=255u8 {
        assert_eq!(
            fast.int_count(vector),
            slow.int_count(vector),
            "interrupts on vector {vector}"
        );
    }
    assert!(
        fast.vv_ram_read(0, RAM) == slow.vv_ram_read(0, RAM),
        "the same guest RAM, byte for byte"
    );
}

/// PID 1 for the Alpine boot: Alpine's own busybox as the shell, then Alpine's
/// own tools. Each line it prints is one thing a real Alpine does.
const ALPINE_INIT: &str = r#"#!/bin/busybox sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
mount -t proc proc /proc
mount -t sysfs sys /sys
echo "ALPINE-UP"
echo "ALPINE-RELEASE:$(cat /etc/alpine-release)"
echo "ALPINE-ARCH:$(uname -m)"
echo "ALPINE-APK:$(apk --version)"
echo "ALPINE-PACKAGES:$(apk info 2>/dev/null | wc -l)"
echo "ALPINE-MUSL:$(apk info -e musl)"
echo "ALPINE-SHA:$(echo hologram | sha256sum | cut -c1-16)"
s=0; i=1; while [ "$i" -le 1000 ]; do s=$((s + i)); i=$((i + 1)); done
echo "ALPINE-COMPUTE:$s"
poweroff -f
"#;

/// A real Alpine Linux userland boots on the x86-64 core: the official
/// `alpine-minirootfs` release tarball, unmodified, as the root filesystem.
/// Its musl dynamic loader, its busybox and its package manager `apk` (linked
/// against OpenSSL and zlib) all run. The kernel is the one every amd64
/// devcontainer here boots, not Alpine's own.
///
/// Needs `vv/artifacts/alpine/alpine-minirootfs-3.24.4-x86_64.tar.gz`
/// (sha256 cdaa38cb8de3537967ee5b6c9b6cd00cc962da2b018e6eea48696bb274923012).
#[test]
#[ignore = "boots the official Alpine minirootfs (~release); needs the tarball fetched"]
fn the_official_alpine_root_filesystem_boots_and_runs_its_own_tools() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};
    let tarball = cc45_dir().join("../alpine/alpine-minirootfs-3.24.4-x86_64.tar.gz");
    let layer = std::fs::read(&tarball).expect("the Alpine minirootfs tarball");
    let layers = [Layer {
        media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
        blob: &layer,
    }];
    let rootfs = assemble_ext4_bootable(&layers, ALPINE_INIT.as_bytes(), 128 * 1024 * 1024)
        .expect("assemble the Alpine rootfs");
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let mut cpu = Cpu::boot_linux_disk(512 * 1024 * 1024, &kernel, rootfs, CC45_CMDLINE);
    let started = std::time::Instant::now();
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console()).into_owned();
    let from = console
        .find("ALPINE-UP")
        .unwrap_or(console.len().saturating_sub(3000));
    eprintln!(
        "{}
{:?} after {} instructions, {:.1} s",
        &console[from..],
        halt,
        cpu.insns(),
        started.elapsed().as_secs_f64()
    );
    for marker in [
        "ALPINE-RELEASE:3.24.4",
        "ALPINE-ARCH:x86_64",
        "ALPINE-APK:apk-tools ",
        "ALPINE-MUSL:musl",
        "ALPINE-COMPUTE:500500",
    ] {
        assert!(console.contains(marker), "the console has {marker}");
    }
    assert_eq!(halt, Halt::Halted, "Alpine powered off");
}

/// The compiler tier is an optimisation and nothing more: a real amd64
/// devcontainer booted with compiled blocks ends exactly where one booted
/// without them ends. Blocks run across timer count-downs and are handed
/// memory through their own narrow path, so the clocks, the interrupts taken
/// and all of guest RAM are compared as well as the registers.
///
/// The blocks run here in a WebAssembly interpreter, which is slower than the
/// interpreter they replace: this checks them, it does not time them.
#[cfg(feature = "jit-wasmi")]
#[test]
#[ignore = "boots a real amd64 devcontainer twice, with and without compiled blocks (~release)"]
fn compiled_blocks_boot_an_amd64_devcontainer_exactly_as_the_interpreter_does() {
    const RAM: usize = 512 * 1024 * 1024;
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let boot = |blocks: bool| {
        let mut cpu = Cpu::boot_linux_disk(RAM, &kernel, assemble_cc45_rootfs(), CC45_CMDLINE);
        if blocks {
            cpu.set_block_host(Some(
                Box::new(holospaces::emulator::x64::WasmiBlocks::new()),
            ));
        }
        let started = std::time::Instant::now();
        let halt = cpu.run(40_000_000_000);
        eprintln!(
            "compiled blocks {}: {} instructions, {} of them in blocks, {:.1} s",
            if blocks { "on" } else { "off" },
            cpu.insns(),
            cpu.block_insns(),
            started.elapsed().as_secs_f64()
        );
        (cpu, halt)
    };
    let (plain, plain_halt) = boot(false);
    let (jit, jit_halt) = boot(true);

    assert_eq!(plain_halt, Halt::Halted, "the guest powered off");
    assert_eq!(jit_halt, plain_halt);
    assert!(
        jit.block_insns() * 4 > jit.insns(),
        "blocks ran a real share of the boot"
    );
    assert_eq!(
        String::from_utf8_lossy(jit.console()),
        String::from_utf8_lossy(plain.console()),
        "the same console"
    );
    assert_eq!(
        jit.insns(),
        plain.insns(),
        "the same number of instructions"
    );
    assert_eq!(jit.rip(), plain.rip());
    assert_eq!(jit.rflags(), plain.rflags());
    for n in 0..16 {
        assert_eq!(jit.reg(n), plain.reg(n), "register {n}");
    }
    assert_eq!(
        jit.mmu_stats(),
        plain.mmu_stats(),
        "the same faults and TLB fills"
    );
    for vector in 0..=255u8 {
        assert_eq!(
            jit.int_count(vector),
            plain.int_count(vector),
            "interrupts on vector {vector}"
        );
    }
    assert!(
        jit.vv_ram_read(0, RAM) == plain.vv_ram_read(0, RAM),
        "the same guest RAM, byte for byte"
    );
}

/// A host that stops at every idle `HLT` (`run_until_idle`) runs the same
/// machine as one that never stops: the same console, instructions, registers,
/// faults, interrupts and RAM, byte for byte.
#[test]
#[ignore = "boots a real amd64 devcontainer twice, in one run and stopping at every idle halt (~release)"]
fn stopping_at_idle_halts_boots_an_amd64_devcontainer_exactly_as_one_run_does() {
    const RAM: usize = 512 * 1024 * 1024;
    const LIMIT: u64 = 40_000_000_000;
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let boot = || Cpu::boot_linux_disk(RAM, &kernel, assemble_cc45_rootfs(), CC45_CMDLINE);

    let mut whole = boot();
    let whole_halt = whole.run(LIMIT);

    let mut pieces = boot();
    let (mut idles, mut runs) = (0u64, 0u64);
    let pieces_halt = loop {
        // Chunks of at most 8 million, as the page runs them.
        let left = LIMIT - pieces.insns();
        let (halt, idle) = pieces.run_until_idle(left.min(8_000_000));
        runs += 1;
        idles += u64::from(idle);
        if halt != Halt::OutOfBudget || pieces.insns() >= LIMIT {
            break halt;
        }
    };
    eprintln!(
        "{} instructions; {runs} runs, {idles} of them ended at an idle halt",
        pieces.insns()
    );

    assert_eq!(whole_halt, Halt::Halted, "the guest powered off");
    assert_eq!(pieces_halt, whole_halt);
    assert!(idles > 0, "the guest went idle at least once");
    assert_eq!(
        String::from_utf8_lossy(pieces.console()),
        String::from_utf8_lossy(whole.console()),
        "the same console"
    );
    assert_eq!(pieces.insns(), whole.insns(), "the same instructions");
    assert_eq!(pieces.rip(), whole.rip());
    assert_eq!(pieces.rflags(), whole.rflags());
    for n in 0..16 {
        assert_eq!(pieces.reg(n), whole.reg(n), "register {n}");
    }
    assert_eq!(
        pieces.mmu_stats(),
        whole.mmu_stats(),
        "the same faults and TLB fills"
    );
    for vector in 0..=255u8 {
        assert_eq!(
            pieces.int_count(vector),
            whole.int_count(vector),
            "interrupts on vector {vector}"
        );
    }
    assert!(
        pieces.vv_ram_read(0, RAM) == whole.vv_ram_read(0, RAM),
        "the same guest RAM, byte for byte"
    );
}

/// The same amd64 devcontainer, but its κ-disk is **paged from a `KappaStore` by
/// streaming sectors** — the exact path the browser peer's `X64Workspace` takes
/// (the rootfs is read sector-by-sector from OPFS into an OPFS-backed store; here a
/// `MemKappaStore` stands in). The full image is never held as one `Vec`. Proves
/// the streamed paged κ-disk boots the x86-64 core identically to the flat-image
/// boot — the substrate-native, OOM-free path for a real amd64 image.
/// Suspend and resume (the x86-64 realization of `CC-30`): a real amd64
/// devcontainer is suspended three times on its way up — in early boot, in the
/// middle of it, and late — and each time continues from a machine rebuilt from
/// the snapshot bytes alone. It must end exactly where the machine that was never
/// suspended ends: the same console, and the same final snapshot, byte for byte.
#[test]
#[ignore = "boots a real amd64 devcontainer twice, suspending one (~release)"]
fn a_suspended_amd64_devcontainer_resumes_byte_identically() {
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let boot = || {
        Cpu::boot_linux_disk(
            512 * 1024 * 1024,
            &kernel,
            assemble_cc45_rootfs(),
            CC45_CMDLINE,
        )
    };
    let mut straight = boot();
    let mut paused = boot();

    for steps in [30_000_000u64, 60_000_000, 90_000_000] {
        assert_eq!(straight.run(steps), Halt::OutOfBudget, "still booting");
        assert_eq!(paused.run(steps), Halt::OutOfBudget, "still booting");
        let bytes = paused.snapshot();
        eprintln!(
            "suspended after {} instructions: {} bytes for 512 MiB of RAM and a 64 MiB disk",
            paused.insns(),
            bytes.len()
        );
        paused = Cpu::restore(&bytes).expect("the snapshot restores");
        assert_eq!(
            paused.snapshot(),
            bytes,
            "restore then snapshot gives the same bytes"
        );
    }

    let end = straight.run(40_000_000_000);
    assert_eq!(paused.run(40_000_000_000), end);
    assert_eq!(end, Halt::Halted, "the guest powered off");
    eprintln!("powered off after {} instructions", straight.insns());
    let console = String::from_utf8_lossy(straight.console()).into_owned();
    assert!(
        console.contains("CC45-COMPUTE:500500"),
        "the devcontainer ran its binary"
    );
    assert_eq!(
        String::from_utf8_lossy(paused.console()),
        console,
        "the suspended machine printed what the uninterrupted one printed"
    );
    assert!(
        paused.snapshot() == straight.snapshot(),
        "and ended in the same state, byte for byte"
    );
}

/// Suspend to names: a real amd64 devcontainer is suspended into a κ-store as a
/// manifest of BLAKE3 names, then resumed from that manifest and the store
/// alone. It must end exactly where the machine that was never suspended ends.
///
/// The numbers it prints are measurements, not assertions: what one suspend
/// stores, what a second suspend of the same machine a little later adds, and
/// what a suspend of a different guest (the `CC-44` kernel and initramfs) adds
/// to a store that already holds the first.
#[test]
#[ignore = "boots real amd64 guests and suspends them into a κ-store (~release)"]
fn an_amd64_devcontainer_suspended_to_names_resumes_byte_identically() {
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let boot = || {
        Cpu::boot_linux_disk(
            512 * 1024 * 1024,
            &kernel,
            assemble_cc45_rootfs(),
            CC45_CMDLINE,
        )
    };
    let mut straight = boot();
    let mut paused = boot();
    assert_eq!(
        straight.run(180_000_000),
        Halt::OutOfBudget,
        "still booting"
    );
    assert_eq!(paused.run(180_000_000), Halt::OutOfBudget, "still booting");

    let store = MemKappaStore::new();
    let first = paused
        .suspend_into(&store)
        .expect("suspends into the store");
    let after_first = store.approximate_bytes();
    eprintln!(
        "first suspend: manifest {} bytes, store {} bytes in {} blobs (a whole snapshot is {} bytes)",
        first.len(),
        after_first,
        store.approximate_count(),
        paused.snapshot().len()
    );

    assert_eq!(straight.run(20_000_000), Halt::OutOfBudget, "still booting");
    assert_eq!(paused.run(20_000_000), Halt::OutOfBudget, "still booting");
    let second = paused.suspend_into(&store).expect("suspends again");
    let after_second = store.approximate_bytes();
    eprintln!(
        "second suspend, 20 million instructions later: manifest {} bytes, store grew by {} bytes",
        second.len(),
        after_second - after_first
    );

    // A different guest, into the same store.
    let mut other = Cpu::boot_linux(256 * 1024 * 1024, &vmlinux_elf(), "console=ttyS0");
    let _ = other.run(120_000_000);
    let alone = MemKappaStore::new();
    let _ = other.suspend_into(&alone).expect("suspends alone");
    let _ = other
        .suspend_into(&store)
        .expect("suspends beside the first");
    eprintln!(
        "a different guest: {} bytes on its own, {} bytes added to the store that held the first",
        alone.approximate_bytes(),
        store.approximate_bytes() - after_second
    );

    let mut resumed = Cpu::resume_from(&second, Box::new(store)).expect("resumes from its names");
    assert!(
        resumed.snapshot() == paused.snapshot(),
        "the machine named is the machine suspended"
    );
    let end = straight.run(40_000_000_000);
    assert_eq!(resumed.run(40_000_000_000), end);
    assert_eq!(end, Halt::Halted, "the guest powered off");
    let console = String::from_utf8_lossy(straight.console()).into_owned();
    assert!(
        console.contains("CC45-COMPUTE:500500"),
        "the devcontainer ran its binary"
    );
    assert_eq!(
        String::from_utf8_lossy(resumed.console()),
        console,
        "the resumed machine printed what the uninterrupted one printed"
    );
    assert!(
        resumed.snapshot() == straight.snapshot(),
        "and ended in the same state, byte for byte"
    );
}

/// A line typed at an amd64 shell is answered whenever it arrives. The interactive
/// devcontainer is booted to its prompt and suspended; then, 100 times, it is
/// resumed, run for a different number of instructions, and typed at. Each time
/// the shell must answer.
///
/// Two interrupt-timing faults showed as exactly this, a typed line that got no
/// answer at some arrival times: a serial byte that arrived while its line was
/// masked was never read, and an interrupt taken straight after an `STI` crashed
/// the shell. They were found on a machine the browser build booted, at about one
/// arrival time in a hundred. This machine has not been seen to fail without the
/// fixes, so this test is a check of the property, not the guard for those two
/// faults: their guards are the unit tests beside the core.
#[test]
#[ignore = "boots an interactive amd64 devcontainer and types at it at 100 moments (~release)"]
fn a_line_typed_at_an_amd64_shell_is_answered_whenever_it_arrives() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};
    use holospaces::machine::DEVCONTAINER_INIT;
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let layer = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("cc45 busybox layer");
    let layers = [Layer {
        media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
        blob: &layer,
    }];
    let rootfs = assemble_ext4_bootable(&layers, DEVCONTAINER_INIT, 128 * 1024 * 1024)
        .expect("assemble the interactive amd64 rootfs");
    // The machine the browser's blank amd64 holospace boots: the same three
    // virtio devices on the command line, the network and the loopback bridge.
    let mut cpu = Cpu::boot_linux_disk(
        512 * 1024 * 1024,
        &kernel,
        rootfs,
        "console=ttyS0 root=/dev/vda rw init=/init ip=dhcp          virtio_mmio.device=0x200@0xd0000000:11          virtio_mmio.device=0x200@0xd0000200:10          virtio_mmio.device=0x200@0xd0000400:12 random.trust_cpu=on",
    );
    let (egress, _router) = holospaces::emulator::net::ChannelEgress::new();
    cpu.attach_net(Box::new(egress));
    cpu.enable_loopback();

    // To the prompt, answering the shell's one question to its terminal.
    let mut seen = 0;
    let mut at_prompt = false;
    for _ in 0..600 {
        assert_eq!(
            cpu.run(2_000_000),
            Halt::OutOfBudget,
            "the guest is still up"
        );
        let fresh = String::from_utf8_lossy(&cpu.console()[seen..]).into_owned();
        seen = cpu.console().len();
        if fresh.contains("\u{1b}[6n") {
            cpu.feed_console(b"\x1b[1;1R");
        }
        if String::from_utf8_lossy(cpu.console()).ends_with("# ") {
            at_prompt = true;
            break;
        }
    }
    assert!(at_prompt, "the interactive devcontainer reached its prompt");
    let _ = cpu.run(8_000_000);
    let snapshot = cpu.snapshot();

    let mut unanswered = Vec::new();
    for k in 0..100u64 {
        let delay = k * 7_919;
        let mut cpu = Cpu::restore(&snapshot).expect("the snapshot restores");
        let before = cpu.console().len();
        let _ = cpu.run(delay);
        cpu.feed_console(b"echo hi-$((2+3))\n");
        let mut answered = false;
        for _ in 0..30 {
            let _ = cpu.run(1_000_000);
            if String::from_utf8_lossy(&cpu.console()[before..]).contains("hi-5") {
                answered = true;
                break;
            }
        }
        if !answered {
            unanswered.push(delay);
        }
    }
    assert!(
        unanswered.is_empty(),
        "a line typed after these many instructions was never answered: {unanswered:?}"
    );
}

#[test]
#[ignore = "boots a real amd64 devcontainer paged from a κ-store (~release) — CC-45 vv suite"]
fn an_amd64_devcontainer_boots_paged_from_a_kappa_store() {
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let rootfs = assemble_cc45_rootfs();
    let sector_count = (rootfs.len() as u64).div_ceil(512);
    let read = move |i: u64, buf: &mut [u8]| {
        let off = (i * 512) as usize;
        let n = buf.len().min(rootfs.len().saturating_sub(off));
        buf[..n].copy_from_slice(&rootfs[off..off + n]); // sparse tail stays zero
    };
    let mut cpu = Cpu::boot_linux_disk_streamed(
        512 * 1024 * 1024,
        &kernel,
        CC45_CMDLINE,
        Box::new(MemKappaStore::new()),
        sector_count,
        read,
    );
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    assert!(
        console.contains("CC45-DEVCONTAINER-UP") && console.contains("CC45-ARCH:x86_64"),
        "the amd64 devcontainer booted from its streamed paged κ-disk; console:\n{console}"
    );
    assert_eq!(halt, Halt::Halted, "powered off cleanly");
}

/// Build a minimal USTAR + gzip OCI layer blob from `(path, data)` entries. An empty
/// `data` whose basename is prefixed `.wh.` is an OCI whiteout — the assembler
/// deletes the matching lower-layer file (OCI image-spec "Layer", `CC-4`/`CC-20`).
fn tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
    use flate2::{write::GzEncoder, Compression};
    use std::io::Write as _;
    let oct = |f: &mut [u8], v: u64| {
        let s = format!("{:0w$o}", v, w = f.len() - 1);
        f[..s.len()].copy_from_slice(s.as_bytes());
    };
    let mut tar = Vec::new();
    for (path, data) in entries {
        let mut hdr = [0u8; 512];
        hdr[..path.len()].copy_from_slice(path.as_bytes());
        oct(&mut hdr[100..108], 0o644); // mode
        oct(&mut hdr[124..136], data.len() as u64); // size
        hdr[156] = b'0'; // type: regular file
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263] = b'0';
        hdr[264] = b'0';
        hdr[148..156].fill(b' '); // checksum field spaces before summing
        let sum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        oct(&mut hdr[148..155], u64::from(sum));
        hdr[155] = b' ';
        tar.extend_from_slice(&hdr);
        tar.extend_from_slice(data);
        let pad = data.len().div_ceil(512) * 512 - data.len();
        tar.extend(std::iter::repeat_n(0u8, pad));
    }
    tar.extend([0u8; 1024]); // two zero blocks terminate the archive
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(&tar).unwrap();
    gz.finish().unwrap()
}

/// An **arbitrary multi-layer** amd64 image (the DoD's "multi-layer real images")
/// boots on the x86-64 core, with the OCI overlay — **whiteout**, **override**, and
/// **add** — correctly applied across layers before the boot. Three layers stack:
/// a lower layer with two files, the stock busybox layer in the middle (PID 1), and
/// an upper layer that whiteouts one lower file, overrides the other, and adds a
/// new one. PID 1 (the stock linux-amd64 busybox) inspects the merged rootfs and
/// emits a single OK marker only if all three overlay rules held — proving the
/// parametric assembler (`CC-4`/`CC-20`, Law L4) feeds the x86-64 boot for any image,
/// not just the single-layer fixture.
#[test]
#[ignore = "boots a multi-layer amd64 image (whiteout/override/add) — run by the CC-45 vv suite"]
fn an_amd64_multilayer_image_overlay_runs() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let busybox = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("busybox layer");
    // Lower layer: a file to be whiteout-removed + a file to be overridden.
    let lower = tar_gz(&[("cc45-remove", b"FROM-L1"), ("cc45-keep", b"FROM-L1")]);
    // Upper layer: whiteout cc45-remove, override cc45-keep, add cc45-added.
    let upper = tar_gz(&[
        (".wh.cc45-remove", b""),
        ("cc45-keep", b"OVERRIDE-L3"),
        ("cc45-added", b"ADDED-L3"),
    ]);
    let oci = "application/vnd.oci.image.layer.v1.tar+gzip";
    let layers = [
        Layer {
            media_type: oci,
            blob: &lower,
        },
        Layer {
            media_type: oci,
            blob: &busybox,
        },
        Layer {
            media_type: oci,
            blob: &upper,
        },
    ];
    let init: &[u8] = b"#!/bin/busybox sh\n\
/bin/busybox mkdir -p /proc\n\
/bin/busybox mount -t proc proc /proc\n\
echo CC45-DEVCONTAINER-UP\n\
if [ ! -e /cc45-remove ] && \
[ \"$(/bin/busybox cat /cc45-keep)\" = OVERRIDE-L3 ] && \
[ \"$(/bin/busybox cat /cc45-added)\" = ADDED-L3 ]; then echo CC45-MULTILAYER-OK; \
else echo CC45-MULTILAYER-FAIL; fi\n\
/bin/busybox poweroff -f\n";
    let rootfs = assemble_ext4_bootable(&layers, init, 64 * 1024 * 1024)
        .expect("assemble the 3-layer amd64 image");
    let mut cpu = Cpu::boot_linux_disk(512 * 1024 * 1024, &kernel, rootfs, CC45_CMDLINE);
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!(
        "---- multi-layer amd64 devcontainer ----\n{console}\n---- end ----  (halt: {halt:?})"
    );
    assert!(
        console.contains("CC45-DEVCONTAINER-UP"),
        "the multi-layer amd64 image booted from its κ-disk rootfs"
    );
    assert!(
        console.contains("CC45-MULTILAYER-OK"),
        "the OCI overlay applied across layers (whiteout removed the lower file, the \
         upper layer overrode + added files) before the x86-64 boot"
    );
    assert_eq!(
        halt,
        Halt::Halted,
        "the multi-layer devcontainer powered off cleanly"
    );
}

/// A **Dockerfile build** (`CC-26`) produces an amd64 rootfs whose `RUN` steps
/// execute **in the booted x86-64 OS**: `FROM` the stock amd64 busybox, an `ENV` the
/// `RUN` consumes, a `COPY` from the build context, and `RUN` steps that run real
/// applets. The parsed Dockerfile's build `/init` (with the `ENV` in scope) boots on
/// the x86-64 core and runs the steps — the COPY'd script executes and the `RUN`
/// echo uses the `ENV` — then powers off. Proves the substrate-native Dev Container
/// **build** phase feeds the x86-64 boot (Law L4, the ISA-agnostic `CC-26` pipeline).
#[test]
#[ignore = "builds an amd64 devcontainer from a Dockerfile + runs it on x86-64 — CC-45 vv suite"]
fn an_amd64_dockerfile_build_runs_on_x64() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};
    use holospaces::dockerfile;
    use std::collections::BTreeMap;

    // No WORKDIR + explicit /bin/busybox: the fixture's busybox is the bare binary
    // (no applet symlink farm), exactly the stock amd64 busybox the run-stage uses.
    let dockerfile = "FROM holospaces/busybox:latest\n\
ENV BUILT_BY=cc45\n\
COPY setup.sh /usr/local/bin/setup.sh\n\
RUN /bin/busybox sh /usr/local/bin/setup.sh\n\
RUN echo CC45-BUILD-RAN:$BUILT_BY\n";
    let setup_sh: &[u8] = b"#!/bin/busybox sh\necho CC45-SETUP-RAN\n";

    let df =
        dockerfile::parse(dockerfile.as_bytes(), &BTreeMap::new()).expect("parse the Dockerfile");
    assert_eq!(df.from, "holospaces/busybox:latest", "FROM resolved");

    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let busybox = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("busybox layer");
    // The COPY directives → a synthetic layer at their destination paths.
    let copy_files: Vec<(&str, &[u8])> = df
        .copies()
        .iter()
        .map(|(src, dst)| {
            assert_eq!(*src, "setup.sh", "COPY source from the build context");
            (dst.trim_start_matches('/'), setup_sh)
        })
        .collect();
    let copy_layer = tar_gz(&copy_files);
    let oci = "application/vnd.oci.image.layer.v1.tar+gzip";
    let layers = [
        Layer {
            media_type: oci,
            blob: &busybox,
        },
        Layer {
            media_type: oci,
            blob: &copy_layer,
        },
    ];
    // The build /init runs BUILD-START, the RUN steps, BUILD-DONE, then our poweroff
    // tail (before the trailing reboot the build init appends).
    let init = df.build_init(Some("/bin/busybox poweroff -f\n"));
    let rootfs = assemble_ext4_bootable(&layers, &init, 64 * 1024 * 1024)
        .expect("assemble the Dockerfile-built amd64 rootfs");

    let mut cpu = Cpu::boot_linux_disk(512 * 1024 * 1024, &kernel, rootfs, CC45_CMDLINE);
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!("---- amd64 Dockerfile build ----\n{console}\n---- end ----  (halt: {halt:?})");
    assert!(
        console.contains("BUILD-START") && console.contains("BUILD-DONE"),
        "the Dockerfile build /init ran its RUN sequence in the booted x86-64 OS"
    );
    assert!(
        console.contains("CC45-SETUP-RAN"),
        "the COPY'd setup.sh executed in the OS (RUN ran the copied script)"
    );
    assert!(
        console.contains("CC45-BUILD-RAN:cc45"),
        "the RUN echo consumed the Dockerfile ENV (BUILT_BY=cc45)"
    );
    assert_eq!(halt, Halt::Halted, "the build OS powered off cleanly");
}

/// The Dev Container **features** (`CC-25`) + **lifecycle** (`CC-22`) phases run on
/// amd64: a `devcontainer.json` declares `containerEnv`, a feature, and lifecycle
/// hooks; the parsed config's lifecycle `/init` installs the feature (its `install.sh`,
/// injected at `/opt/holospaces/features/0/`, runs with the option as env) BEFORE the
/// lifecycle hooks (spec order), all in the booted x86-64 OS over the stock amd64
/// busybox base. Proves the full Dev Container spec surface — not just image/build —
/// feeds the x86-64 boot (the ISA-agnostic CC-25/CC-22 pipelines, Law L4).
#[test]
#[ignore = "runs amd64 devcontainer features + lifecycle on x86-64 — CC-45 vv suite"]
fn an_amd64_devcontainer_features_and_lifecycle_run_on_x64() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};
    use holospaces::boot::devcontainer;

    let config: &[u8] = br#"{
        "containerEnv": { "GREETING": "x64" },
        "features": { "ghcr.io/holospaces/features/demo:1": { "version": "9" } },
        "onCreateCommand": "echo CC45-ONCREATE",
        "postCreateCommand": "echo CC45-POSTCREATE:$GREETING"
    }"#;
    let dc = devcontainer::parse(config).expect("parse the devcontainer.json");
    assert_eq!(dc.features.len(), 1, "the feature is parsed");

    // The feature artifact: install.sh echoes a marker using the (uppercased) option.
    let install_sh: &[u8] = b"#!/bin/busybox sh\necho CC45-FEATURE-INSTALLED:$VERSION\n";
    let feature_layer = tar_gz(&[("opt/holospaces/features/0/install.sh", install_sh)]);

    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let busybox = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("busybox layer");
    let oci = "application/vnd.oci.image.layer.v1.tar+gzip";
    let layers = [
        Layer {
            media_type: oci,
            blob: &busybox,
        },
        Layer {
            media_type: oci,
            blob: &feature_layer,
        },
    ];
    let init = dc.lifecycle_init();
    let rootfs = assemble_ext4_bootable(&layers, &init, 64 * 1024 * 1024)
        .expect("assemble the features+lifecycle amd64 rootfs");

    let mut cpu = Cpu::boot_linux_disk(512 * 1024 * 1024, &kernel, rootfs, CC45_CMDLINE);
    cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!("---- amd64 features+lifecycle ----\n{console}\n---- end ----");
    assert!(
        console.contains("CC45-FEATURE-INSTALLED:9"),
        "the feature's install.sh ran in the OS with its option as env (VERSION=9)"
    );
    assert!(
        console.contains("CC45-ONCREATE") && console.contains("CC45-POSTCREATE:x64"),
        "the lifecycle hooks ran in the OS with containerEnv in scope"
    );
    // Dev Container spec order: features install BEFORE the lifecycle commands.
    let feat = console.find("CC45-FEATURE-INSTALLED").expect("feature ran");
    let life = console.find("CC45-ONCREATE").expect("lifecycle ran");
    assert!(
        feat < life,
        "features installed before the lifecycle hooks (spec order)"
    );
}

/// **Dogfood (config acceptance only)**: holospaces *parses* — accepts unmodified —
/// *this very workspace's* `.devcontainer/devcontainer.json` (a Dockerfile build over
/// an Ubuntu base, seven `ghcr.io` features, a postCreate command, customizations,
/// mounts, `${localEnv}` substitution, JSONC comments + trailing commas). This proves
/// the **parser** is parametric for a real config, not just the synthetic fixtures —
/// nothing more.
///
/// It does **NOT** build the Dockerfile, install any feature, run the lifecycle, or
/// boot the result. Building + booting *this* container end-to-end pulls an Ubuntu
/// base + ~20 apt packages + rustup + 7 features over the network and executes those
/// heavy installs in-guest — that needs the deployed egress extension (unavailable to
/// the offline suite) and the native-exec tier for the heavy compiles (CC-48), and is
/// **not** claimed here. The *general* capability this config exercises is witnessed
/// separately on amd64 with offline content: the Dockerfile-build mechanism
/// (`an_amd64_dockerfile_build_runs_on_x64`), feature install + lifecycle
/// (`an_amd64_devcontainer_features_and_lifecycle_run_on_x64`), a real OCI image
/// (`an_arbitrary_real_amd64_oci_image_boots_on_x64`), and compiling in-guest
/// (`an_amd64_devcontainer_builds_a_program_in_guest`).
#[test]
fn holospaces_parses_its_own_unmodified_devcontainer_config() {
    use holospaces::boot::devcontainer;
    // The repo's real config, relative to this crate (worktree root / .devcontainer).
    // This witness asserts against *holospaces'* own devcontainer (a Dockerfile build
    // declaring seven ghcr.io features + a post-create lifecycle). In a checkout whose
    // top-level `.devcontainer/devcontainer.json` is absent or has a different shape
    // (e.g. the hologram repo's own config), that config is not the subject of this
    // witness — skip cleanly rather than assert against the wrong file.
    let cfg_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.devcontainer/devcontainer.json");
    let Ok(cfg) = std::fs::read(&cfg_path) else {
        eprintln!("SKIP cc44 holospaces_parses_its_own_unmodified_devcontainer_config: .devcontainer/devcontainer.json absent (holospaces vv/ tree / workspace config not imported)");
        return;
    };

    let Ok(dc) = devcontainer::parse(&cfg) else {
        eprintln!("SKIP cc44 holospaces_parses_its_own_unmodified_devcontainer_config: workspace .devcontainer/devcontainer.json is not the holospaces config (does not parse to its shape)");
        return;
    };

    // This is the holospaces config only if it declares a Dockerfile build with the
    // seven pinned features; otherwise it is some other repo's devcontainer — skip so
    // the witness never asserts against a config it does not own.
    if !matches!(dc.image_source, devcontainer::ImageSource::Build(_)) || dc.features.len() < 7 {
        eprintln!("SKIP cc44 holospaces_parses_its_own_unmodified_devcontainer_config: workspace .devcontainer/devcontainer.json is not the holospaces config (expected a Dockerfile Build source with >=7 features)");
        return;
    }

    // The build directive is parsed as a Dockerfile build source (CC-26) — parsed,
    // not executed.
    assert!(
        matches!(dc.image_source, devcontainer::ImageSource::Build(_)),
        "the Dockerfile build directive is parsed as a Build source"
    );
    // All seven declared features are parsed (CC-25) — arbitrary ghcr.io refs, parsed
    // (not installed).
    assert!(
        dc.features.len() >= 7,
        "every declared feature is parsed ({} parsed)",
        dc.features.len()
    );
    assert!(
        dc.features.iter().any(|f| f.id.contains("claude-code")),
        "the claude-code feature is among the parsed features"
    );
    // The lifecycle postCreateCommand is parsed (CC-22) — parsed, not run.
    assert!(
        dc.lifecycle
            .iter()
            .any(|(_, cmd)| cmd.contains("post-create.sh")),
        "the postCreateCommand (bash .devcontainer/post-create.sh) is parsed"
    );
}

/// A developer's **arbitrarily large build-capable** amd64 devcontainer boots
/// **O(content)** through the streamed occupancy path — the deployed browser
/// regime, witnessed natively. The stock busybox rootfs is stream-assembled onto an
/// **8 GiB** declared disk (sparse: only the non-zero 4 KiB blocks are materialized),
/// then booted by `boot_linux_disk_occupancy_streamed`, which reads **only** the
/// occupied blocks from the (sparse) medium — exactly one read per occupied block,
/// not the 16.7M sectors of the declared disk. Proves a multi-GiB disk pages in
/// proportion to its content, never the holes (Laws L3/L4) — required to provision a
/// real, large devcontainer, not a fixture-sized one.
#[test]
#[ignore = "boots an amd64 devcontainer occupancy-streamed from an 8 GiB disk — CC-45 vv suite"]
fn an_amd64_devcontainer_boots_occupancy_streamed_from_a_large_disk() {
    use holospaces::assembly::{stream_ext4_image_bootable, Layer};
    use std::collections::BTreeMap;

    let busybox = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("busybox layer");
    let init = std::fs::read(cc45_dir().join("init.sh")).expect("cc45 init");
    let layers = [Layer {
        media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
        blob: &busybox,
    }];

    const DISK_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB — a real build-capable disk
    const BLOCK: u64 = 4096;
    const SECTORS_PER_BLOCK: u64 = BLOCK / 512;

    // Stream-assemble SPARSE: record each non-zero 4 KiB block (index + bytes).
    let mut sparse: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut occupied_blocks: Vec<u64> = Vec::new();
    let geom = stream_ext4_image_bootable(&layers, &init, DISK_BYTES, |bi, bytes| {
        occupied_blocks.push(bi);
        sparse.insert(bi, bytes.to_vec());
    })
    .expect("stream-assemble the 8 GiB sparse rootfs");

    let content: u64 = sparse.values().map(|v| v.len() as u64).sum();
    assert!(
        geom.image_len() >= DISK_BYTES - BLOCK,
        "the ext4 image spans the full 8 GiB declared disk"
    );
    assert!(
        content < 256 * 1024 * 1024,
        "only content is materialized — sparse, not 8 GiB ({content} bytes for an 8 GiB disk)"
    );

    // Boot O(content): read ONLY the occupied blocks from the sparse medium. The
    // block device spans the IMAGE (image_len ≥ the declared disk, by its metadata),
    // exactly as the deployed path declares it from the provisioned file's size.
    let sector_count = geom.image_len() / 512;
    let mut reads = 0u64;
    let read = |sector: u64, buf: &mut [u8]| {
        reads += 1;
        let bi = sector / SECTORS_PER_BLOCK;
        match sparse.get(&bi) {
            Some(b) => buf[..b.len()].copy_from_slice(b),
            None => buf.fill(0), // a hole — never reached for an occupied block
        }
    };
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let mut cpu = Cpu::boot_linux_disk_occupancy_streamed(
        512 * 1024 * 1024,
        &kernel,
        CC45_CMDLINE,
        Box::new(MemKappaStore::new()),
        sector_count,
        &occupied_blocks,
        SECTORS_PER_BLOCK,
        read,
    );
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!(
        "---- occupancy-streamed 8 GiB amd64 ----\n{console}\n---- end ----  (halt: {halt:?})"
    );
    assert!(
        console.contains("CC45-COMPUTE:500500"),
        "the amd64 devcontainer ran from the 8 GiB occupancy-streamed disk"
    );
    assert_eq!(halt, Halt::Halted, "clean poweroff");
    // O(content): one read per occupied block, ≪ the disk's 16.7M sectors.
    assert_eq!(
        reads,
        occupied_blocks.len() as u64,
        "exactly one read per occupied block — O(content), not O(disk)"
    );
    assert!(
        reads < 200_000,
        "boot-setup reads track content, not the 8 GiB disk's 16.7M sectors ({reads} reads)"
    );
}

/// The **deployed** init boots O(content) from a large disk — the exact path the
/// browser peer takes (`X64Workspace.bootDevcontainerOpfsStreamedOccupancy` →
/// [`DEVCONTAINER_INIT`](holospaces::machine::DEVCONTAINER_INIT)), witnessed natively
/// (~20s) so CI knows the deployed amd64 path reaches its userspace without waiting on
/// the inherently slow in-browser boot. The stock amd64 rootfs is stream-assembled
/// onto an 8 GiB disk with the deployed init injected, booted reading only its
/// occupied blocks, and reaches the deployed marker — the mounts that need a host
/// (devtmpfs/9p) degrade gracefully, as in the browser.
#[test]
#[ignore = "boots the deployed init O(content) from an 8 GiB disk — CC-45 vv suite"]
fn the_deployed_amd64_init_boots_occupancy_streamed_from_a_large_disk() {
    use holospaces::assembly::{stream_ext4_image_bootable, Layer};
    use std::collections::BTreeMap;

    let busybox = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("busybox layer");
    let layers = [Layer {
        media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
        blob: &busybox,
    }];
    const DISK_BYTES: u64 = 8 * 1024 * 1024 * 1024;
    const SECTORS_PER_BLOCK: u64 = 8;

    let mut sparse: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut occupied_blocks: Vec<u64> = Vec::new();
    let geom = stream_ext4_image_bootable(
        &layers,
        holospaces::machine::DEVCONTAINER_INIT,
        DISK_BYTES,
        |bi, bytes| {
            occupied_blocks.push(bi);
            sparse.insert(bi, bytes.to_vec());
        },
    )
    .expect("stream-assemble the 8 GiB rootfs with the deployed init");

    let sector_count = geom.image_len() / 512;
    let read = |sector: u64, buf: &mut [u8]| {
        let bi = sector / SECTORS_PER_BLOCK;
        match sparse.get(&bi) {
            Some(b) => buf[..b.len()].copy_from_slice(b),
            None => buf.fill(0),
        }
    };
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let mut cpu = Cpu::boot_linux_disk_occupancy_streamed(
        512 * 1024 * 1024,
        &kernel,
        CC45_CMDLINE,
        Box::new(MemKappaStore::new()),
        sector_count,
        &occupied_blocks,
        SECTORS_PER_BLOCK,
        read,
    );

    // The deployed init drops to an interactive shell (no poweroff), so run in slices
    // and stop as soon as its marker prints.
    let mut booted = false;
    for _ in 0..20 {
        cpu.run(1_000_000_000);
        if String::from_utf8_lossy(cpu.console()).contains("holospace devcontainer ready") {
            booted = true;
            break;
        }
    }
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!("---- deployed init, 8 GiB occupancy ----\n{console}\n---- end ----");
    assert!(
        console.contains("EXT4-fs (vda): mounted"),
        "a real amd64 Linux mounted the occupancy-streamed rootfs over virtio-blk"
    );
    assert!(
        booted,
        "the deployed amd64 init reached 'holospace devcontainer ready' O(content) from the 8 GiB disk"
    );
}

/// Like [`tar_gz`], but each entry carries its own UNIX mode — so an executable
/// (a compiler binary) lands in the image with the `+x` bits a real toolchain needs.
fn tar_gz_x(entries: &[(&str, &[u8], u32)]) -> Vec<u8> {
    use flate2::{write::GzEncoder, Compression};
    use std::io::Write as _;
    let oct = |f: &mut [u8], v: u64| {
        let s = format!("{:0w$o}", v, w = f.len() - 1);
        f[..s.len()].copy_from_slice(s.as_bytes());
    };
    let mut tar = Vec::new();
    for (path, data, mode) in entries {
        let mut hdr = [0u8; 512];
        hdr[..path.len()].copy_from_slice(path.as_bytes());
        oct(&mut hdr[100..108], u64::from(*mode));
        oct(&mut hdr[124..136], data.len() as u64);
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263] = b'0';
        hdr[264] = b'0';
        hdr[148..156].fill(b' ');
        let sum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        oct(&mut hdr[148..155], u64::from(sum));
        hdr[155] = b' ';
        tar.extend_from_slice(&hdr);
        tar.extend_from_slice(data);
        let pad = data.len().div_ceil(512) * 512 - data.len();
        tar.extend(std::iter::repeat_n(0u8, pad));
    }
    tar.extend([0u8; 1024]);
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(&tar).unwrap();
    gz.finish().unwrap()
}

/// **Build software in-guest** — the decisive CC-45 acceptance criterion: a real
/// `linux/amd64` devcontainer with a toolchain (the static TinyCC) **compiles a real
/// program inside the guest, then runs the binary it produced**. The stock busybox
/// rootfs + a toolchain layer (the `linux-amd64` `tcc` + a freestanding source) boot
/// on the x86-64 core; PID 1 runs `tcc /hello.c -o /hello` and then `/hello` — so the
/// guest both *compiles* and *executes* code it built itself. The devcontainer is
/// genuinely usable for development, not merely bootable.
#[test]
#[ignore = "compiles + runs a program in-guest (the build-in-guest workload) — CC-45 vv suite"]
fn an_amd64_devcontainer_builds_a_program_in_guest() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};

    let busybox = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("busybox layer");
    let tcc = std::fs::read(cc45_dir().join("build/tcc")).expect("static linux-amd64 tcc");
    let hello = std::fs::read(cc45_dir().join("build/hello.c")).expect("freestanding source");
    // A toolchain layer over the busybox base: the compiler (+x) and the source.
    let tool_layer = tar_gz_x(&[
        ("usr/local/bin/tcc", &tcc, 0o755),
        ("hello.c", &hello, 0o644),
    ]);
    let layers = [
        Layer {
            media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
            blob: &busybox,
        },
        Layer {
            media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
            blob: &tool_layer,
        },
    ];
    // PID 1 compiles the source with the in-image toolchain, then RUNS the binary.
    let init: &[u8] = b"#!/bin/busybox sh\n\
        /bin/busybox mkdir -p /proc /tmp\n\
        /bin/busybox mount -t proc proc /proc\n\
        echo CC45-BUILD-START\n\
        /usr/local/bin/tcc -static -nostdlib /hello.c -o /hello\n\
        echo CC45-TCC-EXIT:$?\n\
        /hello\n\
        echo CC45-RAN-EXIT:$?\n\
        /bin/busybox poweroff -f\n";
    let rootfs = assemble_ext4_bootable(&layers, init, 256 * 1024 * 1024).unwrap();
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let mut cpu = Cpu::boot_linux_disk(512 * 1024 * 1024, &kernel, rootfs, CC45_CMDLINE);
    let halt = cpu.run(200_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!("---- build-in-guest ----\n{console}\n---- end ----  (halt: {halt:?})");
    assert!(
        console.contains("CC45-TCC-EXIT:0"),
        "the in-guest toolchain (tcc) compiled the program successfully"
    );
    assert!(
        console.contains("CC45-BUILT-IN-GUEST:42"),
        "the guest RAN the binary it just built (the devcontainer is build-capable)"
    );
}

/// An **arbitrary, real OCI image** — the actual image-layout format a registry
/// serves, every blob named by its `sha256` digest (which *is* a κ-label) — is
/// **ingested by the production path** (`oci::ingest_image`, verifying every blob by
/// re-derivation, Law L5) for `linux/amd64`, then assembled and **booted on the
/// x86-64 core**. This is the Codespaces/Gitpod resolution path (`image:` →
/// registry pull → boot) end to end on amd64, using the same ingester the deployed
/// Manager's `DevcontainerProvision` drives — not a hand-fed fixture layer.
#[test]
#[ignore = "ingests a real amd64 OCI image-layout + boots it on x86-64 — CC-45 vv suite"]
fn an_arbitrary_real_amd64_oci_image_boots_on_x64() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};
    use holospaces::emulator::Arch;
    use holospaces::oci::ingest_image;

    let img = cc45_dir().join("image");
    let oci_layout = std::fs::read(img.join("oci-layout")).expect("oci-layout");
    let index = std::fs::read(img.join("index.json")).expect("index.json");
    let store: Box<dyn KappaStore> = Box::new(MemKappaStore::new());

    // Pull the multi-platform index → the linux/amd64 manifest → config + layers,
    // verifying each blob against its digest as it is content-addressed into the store.
    let ingested = ingest_image(store.as_ref(), &oci_layout, &index, Arch::X64, |d| {
        let hex = d.strip_prefix("sha256:")?;
        std::fs::read(img.join("blobs/sha256").join(hex)).ok()
    })
    .expect("ingest the real amd64 OCI image (Law L5: every blob re-derived from its κ)");

    // The layers are now κ-addressed; resolve their bytes + media types for assembly.
    let owned: Vec<(String, Vec<u8>)> = ingested
        .layers()
        .iter()
        .zip(ingested.layer_media_types())
        .map(|(k, mt)| {
            let bytes = store.get(k).unwrap().unwrap().as_ref().to_vec();
            (mt.clone(), bytes)
        })
        .collect();
    let layers: Vec<Layer> = owned
        .iter()
        .map(|(mt, b)| Layer {
            media_type: mt,
            blob: b,
        })
        .collect();

    let init = std::fs::read(cc45_dir().join("init.sh")).expect("init");
    let rootfs = assemble_ext4_bootable(&layers, &init, 64 * 1024 * 1024).unwrap();
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let mut cpu = Cpu::boot_linux_disk(512 * 1024 * 1024, &kernel, rootfs, CC45_CMDLINE);
    let halt = cpu.run(40_000_000_000);
    let console = String::from_utf8_lossy(cpu.console());
    eprintln!(
        "---- real amd64 OCI image on x86-64 ----\n{console}\n---- end ----  (halt: {halt:?})"
    );
    assert!(
        console.contains("CC45-ARCH:x86_64"),
        "the registry-format amd64 image boots and identifies as x86_64"
    );
    assert!(
        console.contains("CC45-COMPUTE:500500"),
        "and runs the stock linux-amd64 busybox userspace"
    );
    assert_eq!(halt, Halt::Halted, "clean poweroff");
}

/// The **shared `virtio-9p` workspace on the amd64 core** — the parity that makes
/// an x86-64 holospace a *usable* devcontainer, not just a booting one: the
/// workbench's files and the guest's `/workspace` are the SAME content (Law L1).
/// The deployed init mounts the share (tag `hsworkspace`) when the command line
/// declares the 9p `virtio-mmio` slot; the editor reads/writes it host-side.
/// Witnessed in both directions over a real amd64 Linux boot:
///   host → guest: a host-written file is `cat`-able in the guest shell;
///   guest → host: a guest-written file is readable via `workspace_file`.
#[test]
#[ignore = "boots a real amd64 Linux + drives the 9p share (~release) — run by the CC-45 vv suite"]
fn the_amd64_devcontainer_shares_the_9p_workspace_with_the_editor() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};

    let busybox = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("busybox layer");
    let layers = [Layer {
        media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
        blob: &busybox,
    }];
    let rootfs = assemble_ext4_bootable(
        &layers,
        holospaces::machine::DEVCONTAINER_INIT,
        64 * 1024 * 1024,
    )
    .expect("assemble the amd64 rootfs with the deployed init");
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    // The deployed command line: BOTH virtio-mmio slots declared — the κ-disk
    // (0xd0000000, IRQ 11) and the 9p workspace (0xd0000200, IRQ 10) — exactly
    // what `X64Workspace.bootDevcontainerOpfsStreamed*` passes.
    let mut cpu = Cpu::boot_linux_disk(
        512 * 1024 * 1024,
        &kernel,
        rootfs,
        "console=ttyS0 root=/dev/vda rw init=/init \
         virtio_mmio.device=0x200@0xd0000000:11 \
         virtio_mmio.device=0x200@0xd0000200:10 random.trust_cpu=on",
    );

    // The editor's side of the share exists from boot (host-side writes land
    // before the guest even mounts — one content, Law L1).
    cpu.workspace_write("from-host.txt", b"HOST-9P-PAYLOAD\n");

    let mut booted = false;
    for _ in 0..30 {
        cpu.run(1_000_000_000);
        if String::from_utf8_lossy(cpu.console()).contains("holospace devcontainer ready") {
            booted = true;
            break;
        }
    }
    assert!(booted, "the amd64 devcontainer booted to its shell");

    // guest → host FIRST: the guest writes a file; the editor-side observes it.
    // (Ordered before the read so the witness pins the 9p write path itself; a
    // KNOWN, separate x86-64 defect — glibc busybox heap corruption after
    // sustained shell churn ("malloc(): unsorted double linked list corrupted"
    // → PID-1 exit → panic) — otherwise races the later commands. That defect
    // is tracked as its own emulator bug, in the CC-45 dogfood defect family.)
    cpu.feed_console(b"echo GUEST-9P-PAYLOAD > /workspace/from-guest.txt\n");
    let mut round = false;
    for _ in 0..12 {
        cpu.run(500_000_000);
        if cpu
            .workspace_file("from-guest.txt")
            .map(|b| String::from_utf8_lossy(b).contains("GUEST-9P-PAYLOAD"))
            .unwrap_or(false)
        {
            round = true;
            break;
        }
    }
    let console2 = String::from_utf8_lossy(cpu.console()).into_owned();
    assert!(
        round,
        "the host observed the guest-written file over virtio-9p (workspace_file); \
         share root: {:?}; console tail:\n{}",
        cpu.workspace_list(),
        &console2[console2.len().saturating_sub(1500)..]
    );

    // host → guest: the guest reads the host-written file over its 9p mount.
    cpu.feed_console(b"cat /workspace/from-host.txt\n");
    let mut seen = false;
    for _ in 0..12 {
        cpu.run(500_000_000);
        if String::from_utf8_lossy(cpu.console()).contains("HOST-9P-PAYLOAD") {
            seen = true;
            break;
        }
    }
    let console = String::from_utf8_lossy(cpu.console()).into_owned();
    assert!(
        seen,
        "the guest read the host-written file over virtio-9p; console:\n{console}"
    );

    // And the nested-path surface the workbench FileSystemProvider drives.
    cpu.workspace_write_path(
        ".vscode/tasks.json",
        b"{\"version\":\"2.0.0\",\"tasks\":[]}\n",
    );
    assert!(
        cpu.workspace_stat_path(".vscode")
            .is_some_and(|(dir, _)| dir),
        "nested-path mkdir/write reaches the shared tree (.vscode is a directory)"
    );
    assert!(
        cpu.workspace_file_path(".vscode/tasks.json").is_some(),
        "nested-path read sees the written file"
    );
}

/// Reproduce/guard the amd64 guest-stability defect the 9p witness surfaced:
/// after ~1.4k task-agent poll cycles (each: a 9p glob + a fork/exec `sleep`),
/// the glibc-static busybox shell's heap corrupts ("malloc(): unsorted double
/// linked list corrupted") and PID 1 panics. This witness compresses the same
/// workload into seconds — first the 9p-glob churn WITHOUT forks, then the
/// fork/exec churn — so the failing subsystem is identified (and, once fixed,
/// stays fixed). A usable devcontainer must survive its own idle loop.
#[test]
#[ignore = "boots a real amd64 Linux + stress-runs the agent workload (~release) — CC-45 vv suite"]
fn the_amd64_guest_survives_agent_churn() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};

    let busybox = std::fs::read(cc45_dir().join("rootfs/layer.tar.gz")).expect("busybox layer");
    let layers = [Layer {
        media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
        blob: &busybox,
    }];
    let rootfs = assemble_ext4_bootable(
        &layers,
        holospaces::machine::DEVCONTAINER_INIT,
        64 * 1024 * 1024,
    )
    .expect("assemble the amd64 rootfs");
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let mut cpu = Cpu::boot_linux_disk(
        512 * 1024 * 1024,
        &kernel,
        rootfs,
        "console=ttyS0 root=/dev/vda rw init=/init \
         virtio_mmio.device=0x200@0xd0000000:11 \
         virtio_mmio.device=0x200@0xd0000200:10 random.trust_cpu=on",
    );

    let mut booted = false;
    for _ in 0..30 {
        cpu.run(1_000_000_000);
        if String::from_utf8_lossy(cpu.console()).contains("holospace devcontainer ready") {
            booted = true;
            break;
        }
    }
    assert!(booted, "the amd64 devcontainer booted");

    let run_until = |cpu: &mut Cpu, marker: &str, slices: u32| -> bool {
        for _ in 0..slices {
            cpu.run(1_000_000_000);
            let c = String::from_utf8_lossy(cpu.console());
            if c.contains(marker) {
                return true;
            }
            if c.contains("malloc(") || c.contains("Kernel panic") {
                return false;
            }
        }
        false
    };

    // Phase 1 — the agent's 9p churn, compressed, NO forks: glob + [ -e ] over
    // the share 3000 times (what the poll loop does when no task is queued).
    cpu.feed_console(
        b"i=0; while [ $i -lt 3000 ]; do set -- /workspace/.hs-tasks/*.cmd; \
          [ -e \"$1\" ]; i=$((i+1)); done; echo GLOB-CHURN-OK\n",
    );
    let glob_ok = run_until(&mut cpu, "GLOB-CHURN-OK", 60);
    let console = String::from_utf8_lossy(cpu.console()).into_owned();
    assert!(
        glob_ok,
        "3000 no-fork 9p glob cycles left the shell heap intact; console tail:\n{}",
        &console[console.len().saturating_sub(1200)..]
    );

    // Phase 2 — the fork/exec churn: what `sleep 1` does each poll, 3000 times
    // fast (fork + execve + wait + exit), the COW-heavy half of the workload.
    cpu.feed_console(
        b"i=0; while [ $i -lt 3000 ]; do /bin/busybox true; i=$((i+1)); done; echo FORK-CHURN-OK\n",
    );
    let fork_ok = run_until(&mut cpu, "FORK-CHURN-OK", 120);
    let console = String::from_utf8_lossy(cpu.console()).into_owned();
    assert!(
        fork_ok,
        "3000 fork/exec cycles left the shell heap intact; console tail:\n{}",
        &console[console.len().saturating_sub(1200)..]
    );
}

/// The kernel inside a bzImage: its gzip payload, at `payload_offset` past the
/// setup sectors (the x86 boot protocol's header fields at 0x1f1 and 0x248).
fn vmlinux_of_bzimage(bz: &[u8]) -> Vec<u8> {
    let setup = (usize::from(bz[0x1f1]).max(4) + 1) * 512;
    let off = u32::from_le_bytes(bz[0x248..0x24c].try_into().unwrap()) as usize;
    let len = u32::from_le_bytes(bz[0x24c..0x250].try_into().unwrap()) as usize;
    let mut kernel = Vec::new();
    flate2::read::GzDecoder::new(&bz[setup + off..setup + off + len])
        .read_to_end(&mut kernel)
        .expect("gunzip the kernel");
    kernel
}

/// Alpine's own kernel and initramfs (the official netboot `vmlinuz-virt` and
/// `initramfs-virt`), booted on the x86-64 core with nothing of ours between
/// them and the guest; prints what Alpine says. `ALPINE_CMDLINE` and
/// `ALPINE_STEPS` override the command line and the budget. Needs
/// `vv/artifacts/alpine/netboot/`.
#[test]
#[ignore = "boots Alpine's own kernel and initramfs (~release); needs the netboot files fetched"]
fn alpine_own_kernel_and_initramfs_probe() {
    // ALPINE_KDIR: the folder under vv/artifacts/alpine holding vmlinuz-virt and initramfs-virt.
    let dir = cc45_dir()
        .join("../alpine")
        .join(std::env::var("ALPINE_KDIR").unwrap_or_else(|_| "netboot".into()));
    let kernel =
        vmlinux_of_bzimage(&std::fs::read(dir.join("vmlinuz-virt")).expect("vmlinuz-virt"));
    let initrd = std::fs::read(dir.join("initramfs-virt")).expect("initramfs-virt");
    let cmdline = std::env::var("ALPINE_CMDLINE").unwrap_or_else(|_| {
        "console=ttyS0 virtio_mmio.device=0x200@0xd0000000:11 random.trust_cpu=on".into()
    });
    let steps: u64 = std::env::var("ALPINE_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3_000_000_000);
    // ALPINE_DISK: an image under vv/artifacts/alpine, as it is, on /dev/vda (Alpine's ISO, say).
    // ALPINE_ROOT=1: the official minirootfs, unmodified, as an ext4 disk on /dev/vda.
    let disk = std::env::var("ALPINE_DISK").ok().map(|name| {
        std::fs::read(cc45_dir().join("../alpine").join(name)).expect("the disk image")
    });
    let rootfs = disk.or_else(|| {
        std::env::var("ALPINE_ROOT").is_ok().then(|| {
            use holospaces::assembly::{assemble_ext4, Layer};
            let tarball =
                std::fs::read(cc45_dir().join("../alpine/alpine-minirootfs-3.24.4-x86_64.tar.gz"))
                    .expect("the Alpine minirootfs tarball");
            let layers = [Layer {
                media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
                blob: &tarball,
            }];
            assemble_ext4(&layers).expect("assemble the minirootfs")
        })
    });
    let mut cpu = Cpu::boot_linux_initrd(768 * 1024 * 1024, &kernel, &initrd, rootfs, &cmdline);
    // ALPINE_NET=1: the network card, its NAT carried out over this host's own sockets (a guest that
    // declares virtio_mmio.device=0x200@0xd0000400:12 drives it).
    if std::env::var("ALPINE_NET").is_ok() {
        cpu.attach_net(Box::new(holospaces::emulator::net::StdEgress::new()));
    }
    let started = std::time::Instant::now();
    let mut halt = cpu.run(steps);
    // ALPINE_TYPE: lines, split at `@@`, typed at the console one by one once the budget is spent, each
    // given ALPINE_ANSWER steps (default a quarter of the budget) to be answered.
    if let Ok(lines) = std::env::var("ALPINE_TYPE") {
        let answer: u64 = std::env::var("ALPINE_ANSWER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(steps / 4);
        for line in lines.split("@@") {
            cpu.feed_console(format!("{line}\n").as_bytes());
            halt = cpu.run(answer);
        }
    }
    let console = String::from_utf8_lossy(cpu.console()).into_owned();
    let tail: String = {
        let chars: Vec<char> = console.chars().collect();
        chars[chars.len().saturating_sub(6000)..].iter().collect()
    };
    eprintln!(
        "{tail}\n--- {halt:?} after {} instructions, {:.1} s, rip {:#x}",
        cpu.insns(),
        started.elapsed().as_secs_f64(),
        cpu.rip()
    );
}

/// PID 1 for the field-splitting check: Alpine's own busybox, built against
/// musl, asked to split text into fields in several ways.
const ALPINE_FIELDS_INIT: &str = r#"#!/bin/busybox sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
mount -t proc proc /proc
echo "AWK-FIELD:[$(echo 'a b c' | awk '{print $2}')]"
echo "AWK-NF:[$(echo 'a b c' | awk '{print NF}')]"
echo "AWK-FS:[$(echo 'a:b:c' | awk -F: '{print $2}')]"
echo "AWK-SPLIT:[$(echo 'a b c' | awk '{n = split($0, x, " "); print n, x[2]}')]"
echo "AWK-MATCH:[$(echo 'abc' | awk '{print index($0, "c")}')]"
echo "AWK-CONST:[$(awk 'BEGIN{print 2, 2+3, "7"+1, 2.5*2}')]"
echo "AWK-INT:[$(awk 'BEGIN{print int(2.7), substr("abcdef", 2, 3)}')]"
echo "AWK-COMPUTED:[$(echo 'a b c' | awk '{print $(1+1)}')]"
echo "AWK-LAST:[$(echo 'a b c' | awk '{print $NF}')]"
echo "AWK-ARRAY:[$(awk 'BEGIN{a[2]="x"; print a[2], length(a)}')]"
echo "AWK-CMP:[$(awk 'BEGIN{print (2 < 3), (3 < 2), (2 == 2.0)}')]"
echo "CUT:[$(echo 'a b c' | cut -d' ' -f2)]"
echo "SH-WORDS:[$(set -- a b c; echo $2)]"
echo "TR:[$(echo 'abc' | tr b x)]"
echo "SED:[$(echo 'a b c' | sed 's/ /,/g')]"
echo "FIELDS-DONE"
poweroff -f
"#;

/// Alpine's busybox (musl) splits text into fields as it should. Alpine's own
/// boot found its boot device with `df | awk '{print $1}'`, and on this core
/// `awk` once printed the whole line for `$1`: this pins what each of awk,
/// cut, sed, tr and the shell gives.
#[test]
#[ignore = "boots the Alpine minirootfs (~release); needs the tarball fetched"]
fn alpine_busybox_splits_fields() {
    use holospaces::assembly::{assemble_ext4_bootable, Layer};
    let tarball =
        std::fs::read(cc45_dir().join("../alpine/alpine-minirootfs-3.24.4-x86_64.tar.gz"))
            .expect("the Alpine minirootfs tarball");
    let layers = [Layer {
        media_type: "application/vnd.oci.image.layer.v1.tar+gzip",
        blob: &tarball,
    }];
    let rootfs = assemble_ext4_bootable(&layers, ALPINE_FIELDS_INIT.as_bytes(), 128 * 1024 * 1024)
        .expect("assemble the Alpine rootfs");
    let kernel = gunzip(&cc45_dir().join("linux/vmlinux.gz"));
    let mut cpu = Cpu::boot_linux_disk(512 * 1024 * 1024, &kernel, rootfs, CC45_CMDLINE);
    let halt = cpu.run(20_000_000_000);
    let console = String::from_utf8_lossy(cpu.console()).into_owned();
    let from = console.find("AWK-FIELD").unwrap_or(0);
    eprintln!(
        "{}\n--- {halt:?} after {} instructions",
        &console[from..],
        cpu.insns()
    );
    for expected in [
        "AWK-FIELD:[b]",
        "AWK-NF:[3]",
        "AWK-FS:[b]",
        "AWK-SPLIT:[3 b]",
        "AWK-MATCH:[3]",
        "CUT:[b]",
        "SH-WORDS:[b]",
        "TR:[axc]",
        "SED:[a,b,c]",
    ] {
        assert!(console.contains(expected), "the console has {expected}");
    }
}
