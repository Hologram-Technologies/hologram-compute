//! What a Hologram guest's devices serve, apart from any machine that runs the guest: the
//! userspace network NAT behind `virtio-net` ([`net`]), the 9P2000.L server and in-memory
//! filesystem behind the shared workspace ([`ninep`]), and the little-endian cursor their
//! snapshots are read back with.
//!
//! The system emulator (`hologram-emulator`) and the native machine (`hologram-hv`) both serve a
//! guest with this code, so a workspace or a connection behaves the same under either, and the
//! native machine does not build the emulator's processor cores to get it. The emulator
//! re-exports everything here at the paths it always had (`hologram_emulator::emulator::net`,
//! `::ninep`, `::WORKSPACE_TAG`, `::SnapshotError`).
//!
//! `no_std` + `alloc` by default, as the emulator's portable core is. The `std` feature (on by
//! default) turns on the host-only surfaces behind `#[cfg(feature = "std")]`: the native NAT
//! egress and ingress over `std::net`.
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod net;

/// The **9P2000.L** protocol + an in-memory backend filesystem — the shared
/// workspace the `virtio-9p` device serves (the protocol authority is the
/// 9P2000.L specification; the differential oracle is `qemu-system-riscv64`'s
/// own 9p server). Only the messages a Linux 9p client issues to mount, stat,
/// open, read, write, create, and read directories are implemented; anything
/// else replies `Rlerror(EOPNOTSUPP)`.
/// The shared workspace's 9P2000.L server, public so the native machine (`hologram-hv`)
/// serves `/workspace` with the same code and the same snapshot bytes as the tab.
pub mod ninep;

/// The `mount_tag` the guest selects the workspace 9P share by.
pub const WORKSPACE_TAG: &str = "hsworkspace";

/// A malformed `Emulator::snapshot` could not be restored (`Emulator::restore`)
/// — the bytes ended before a field could be read (never a valid snapshot this
/// emulator produced).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    /// The snapshot bytes were truncated mid-field.
    Truncated,
    /// A field held an invalid value (e.g. a non-UTF-8 9P path name).
    Malformed,
}

impl core::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SnapshotError::Truncated => write!(f, "snapshot is truncated"),
            SnapshotError::Malformed => write!(f, "snapshot field is malformed"),
        }
    }
}

impl core::error::Error for SnapshotError {}

/// A little-endian cursor over `Emulator::snapshot` bytes — the deserialization
/// dual of the `to_le_bytes` writes `snapshot` performs, in the same order.
pub struct SnapshotReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SnapshotReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], SnapshotError> {
        let end = self.pos.checked_add(n).ok_or(SnapshotError::Truncated)?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(SnapshotError::Truncated)?;
        self.pos = end;
        Ok(slice)
    }
    pub fn u8(&mut self) -> Result<u8, SnapshotError> {
        Ok(self.take(1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16, SnapshotError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    pub fn u32(&mut self) -> Result<u32, SnapshotError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> Result<u64, SnapshotError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], SnapshotError> {
        self.take(n)
    }
    /// An unsigned LEB128 number, as the emulator's `put_leb` writes it.
    pub fn leb(&mut self) -> Result<u64, SnapshotError> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.u8()?;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(SnapshotError::Malformed)
    }
    pub fn rest(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }
}
