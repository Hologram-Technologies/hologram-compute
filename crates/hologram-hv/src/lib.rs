//! # Hologram's native machine
//!
//! The pinned Debian, run on the computer's own hypervisor instead of in the tab's emulator, with
//! the same names for everything it is made of. Four ideas, each removing work:
//!
//! - **No firmware, no QEMU.** The kernel is entered at its PVH entry ([`boot`]) with a few
//!   hundred bytes of ACPI tables describing five devices, all of them this crate's own: a serial
//!   console, virtio-blk, virtio-net, virtio-vsock and virtio-9p, over virtio-mmio ([`virtio`]).
//! - **Memory by name.** At sleep every guest page becomes a κ piece (BLAKE3 of its 4 KiB), and
//!   only pages the guest or a device wrote since the last wake are hashed or written
//!   ([`kappa`]). A wake maps nothing: each page arrives on the guest's first touch.
//! - **Disk by name.** The base disk is the published κ blob, read through its 1 MiB piece table
//!   and verified piece by piece; what the guest writes is a copy-on-write overlay of 4 KiB
//!   blocks, named at sleep ([`disk`]).
//! - **Policy by proof.** Which engine runs, which calls the host may make in which state, how
//!   the lifecycle moves and where the guest's traffic may go are LexLean words projected to
//!   Rust ([`policy`]); the code here only does I/O around them.
//!
//! The KVM backend ([`kvm`], Linux x86-64) is the one that runs today. The macOS
//! (Virtualization.framework) and Windows (Hypervisor Platform) backends sit behind the same
//! [`Machine`] trait and are compile-checked.
#![cfg_attr(not(test), warn(missing_docs))]

pub mod agent_proto;
pub mod base;
pub mod boot;
pub mod disk;
pub mod insn;
pub mod ioapic;
pub mod kappa;
pub mod layout;
pub mod machine;
pub mod native;
pub mod pack;
pub mod policy;
pub mod rtc;
pub mod virtio;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod kvm;
#[cfg(target_os = "macos")]
pub mod vz;
#[cfg(windows)]
pub mod whp;

pub use machine::{
    Base, Config, Engine, Entry, Frame, Input, Listener, Machine, MachineError, Output, Pointer,
    Rect, Slept, Snapshot, Stats, Woke,
};
pub use policy::{Answer, Window};
