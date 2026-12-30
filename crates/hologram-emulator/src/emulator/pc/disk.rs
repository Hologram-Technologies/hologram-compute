//! A legacy PC disk: bytes in 4 KiB blocks, each fetched from its source the
//! first time it is reached and kept, with the guest's writes held beside it.
//!
//! A block is the unit the machine names by BLAKE3, the same 4 KiB the x86-64
//! machine's manifest names, so a disk image, the guest's page cache of it and a
//! snapshot share their names.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// The block size every disk is named and fetched in.
pub const BLOCK: usize = 4096;

/// Where a disk's blocks come from.
pub trait BlockSource {
    /// Fill `out` with block `idx`. False when the block cannot be had.
    fn read_block(&mut self, idx: u64, out: &mut [u8; BLOCK]) -> bool;
    /// The BLAKE3 digest of each occupied block, when the source is named.
    fn block_names(&self) -> Option<&BTreeMap<u64, [u8; 32]>> {
        None
    }
}

/// A source with the BLAKE3 names of its occupied blocks beside it: what a
/// legacy PC's disk becomes once [`Cpu::pc_name_disks`] has named it.
///
/// [`Cpu::pc_name_disks`]: crate::emulator::x64::Cpu::pc_name_disks
pub struct Named {
    pub inner: Box<dyn BlockSource>,
    pub names: BTreeMap<u64, [u8; 32]>,
}

impl BlockSource for Named {
    fn read_block(&mut self, idx: u64, out: &mut [u8; BLOCK]) -> bool {
        self.inner.read_block(idx, out)
    }
    fn block_names(&self) -> Option<&BTreeMap<u64, [u8; 32]>> {
        Some(&self.names)
    }
}

/// A disk read from a store by the names of its blocks: each block is fetched
/// when the guest first reaches it, and refused unless it is what its name says.
pub struct StoreBlocks {
    pub store: alloc::rc::Rc<dyn hologram_space::KappaStore>,
    pub names: BTreeMap<u64, [u8; 32]>,
}

impl BlockSource for StoreBlocks {
    fn read_block(&mut self, idx: u64, out: &mut [u8; BLOCK]) -> bool {
        let Some(d) = self.names.get(&idx) else {
            out.fill(0);
            return true;
        };
        let k = hologram_space::piece::blake3_kappa(d);
        match self.store.get(&k) {
            Ok(Some(b))
                if b.as_ref().len() == BLOCK
                    && hologram_space::kappa::address_bytes(b.as_ref()) == k =>
            {
                out.copy_from_slice(b.as_ref());
                true
            }
            _ => false,
        }
    }
    fn block_names(&self) -> Option<&BTreeMap<u64, [u8; 32]>> {
        Some(&self.names)
    }
}

/// A whole image held in memory.
impl BlockSource for Vec<u8> {
    fn read_block(&mut self, idx: u64, out: &mut [u8; BLOCK]) -> bool {
        let start = idx as usize * BLOCK;
        if start >= self.len() {
            out.fill(0);
            return true;
        }
        let end = (start + BLOCK).min(self.len());
        out[..end - start].copy_from_slice(&self[start..end]);
        out[end - start..].fill(0);
        true
    }
}

/// Cylinders, heads and sectors per track, as the BIOS reports them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub cyls: u32,
    pub heads: u32,
    pub spt: u32,
}

/// A disk the BIOS serves.
pub struct Disk {
    pub len: u64,
    pub geom: Geometry,
    pub floppy: bool,
    /// Bytes per sector: 512, or 2048 for a CD-ROM.
    pub sector_size: u32,
    src: Box<dyn BlockSource>,
    blocks: BTreeMap<u64, Box<[u8; BLOCK]>>,
    /// Blocks the guest has written, so a snapshot carries them.
    pub dirty: BTreeMap<u64, ()>,
    /// A block could not be had.
    pub missing: Option<u64>,
}

impl core::fmt::Debug for Disk {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Disk")
            .field("len", &self.len)
            .field("geom", &self.geom)
            .field("floppy", &self.floppy)
            .finish()
    }
}

impl Disk {
    /// A floppy disk, its geometry read from its size.
    pub fn floppy(len: u64, src: Box<dyn BlockSource>) -> Self {
        let kb = len / 1024;
        let (cyls, heads, spt) = match kb {
            0..=160 => (40, 1, 8),
            161..=180 => (40, 1, 9),
            181..=320 => (40, 2, 8),
            321..=360 => (40, 2, 9),
            361..=720 => (80, 2, 9),
            721..=1200 => (80, 2, 15),
            1201..=1440 => (80, 2, 18),
            1441..=1680 => (80, 2, 21),
            1681..=1722 => (82, 2, 21),
            _ => (80, 2, 36),
        };
        Disk::new(len, Geometry { cyls, heads, spt }, true, src)
    }

    /// A hard disk, its geometry read from its partition table when it has one.
    pub fn hard(len: u64, mut src: Box<dyn BlockSource>) -> Self {
        let mut b0 = [0u8; BLOCK];
        let _ = src.read_block(0, &mut b0);
        let mut heads = 16;
        let mut spt = 63;
        let le16 = |o: usize| u16::from_le_bytes([b0[o], b0[o + 1]]) as u32;
        let entries: Vec<&[u8]> = (0..4)
            .map(|p| &b0[0x1be + p * 16..0x1be + p * 16 + 16])
            .collect();
        let table = b0[510] == 0x55
            && b0[511] == 0xaa
            && entries.iter().all(|e| e[0] & 0x7f == 0)
            && entries.iter().any(|e| e[4] != 0);
        if le16(0x0b) == 512 && (1..=63).contains(&le16(0x18)) && (1..=255).contains(&le16(0x1a)) {
            // A volume boot record (FAT across the whole disk): its own geometry.
            spt = le16(0x18);
            heads = le16(0x1a);
        } else if table {
            if let Some(e) = entries
                .iter()
                .find(|e| e[4] != 0 && e[5] > 0 && e[6] & 0x3f != 0)
            {
                heads = e[5] as u32 + 1;
                spt = (e[6] & 0x3f) as u32;
            }
        }
        let cyls = ((len / 512) / (heads as u64 * spt as u64)).clamp(1, 1024) as u32;
        Disk::new(len, Geometry { cyls, heads, spt }, false, src)
    }

    fn new(len: u64, geom: Geometry, floppy: bool, src: Box<dyn BlockSource>) -> Self {
        Disk {
            len,
            geom,
            floppy,
            sector_size: 512,
            src,
            blocks: BTreeMap::new(),
            dirty: BTreeMap::new(),
            missing: None,
        }
    }

    /// Sectors on the disk.
    pub fn sectors(&self) -> u64 {
        self.len / self.sector_size as u64
    }

    fn block(&mut self, idx: u64) -> Option<&mut [u8; BLOCK]> {
        if !self.blocks.contains_key(&idx) {
            let mut b = Box::new([0u8; BLOCK]);
            if !self.src.read_block(idx, &mut b) {
                self.missing = Some(idx);
                return None;
            }
            self.blocks.insert(idx, b);
        }
        self.blocks.get_mut(&idx).map(|b| &mut **b)
    }

    /// Read sector `lba` into `out`. False when its block cannot be had.
    pub fn read_sector(&mut self, lba: u64, out: &mut [u8; 512]) -> bool {
        let off = (lba % 8) as usize * 512;
        match self.block(lba / 8) {
            Some(b) => {
                out.copy_from_slice(&b[off..off + 512]);
                true
            }
            None => false,
        }
    }

    /// Write sector `lba`.
    pub fn write_sector(&mut self, lba: u64, data: &[u8; 512]) -> bool {
        let off = (lba % 8) as usize * 512;
        let idx = lba / 8;
        match self.block(idx) {
            Some(b) => {
                b[off..off + 512].copy_from_slice(data);
                self.dirty.insert(idx, ());
                true
            }
            None => false,
        }
    }

    /// A CD-ROM: 2048-byte sectors, served to the BIOS as drive `E0h`.
    pub fn cdrom(len: u64, src: Box<dyn BlockSource>) -> Self {
        let mut d = Disk::new(
            len,
            Geometry {
                cyls: 0,
                heads: 0,
                spt: 0,
            },
            false,
            src,
        );
        d.sector_size = 2048;
        d
    }

    /// Read `out.len()` bytes at byte offset `off`. False when a block cannot be had.
    pub fn read_at(&mut self, off: u64, out: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < out.len() {
            let pos = off + done as u64;
            let in_blk = (pos % BLOCK as u64) as usize;
            let n = (BLOCK - in_blk).min(out.len() - done);
            match self.block(pos / BLOCK as u64) {
                Some(b) => out[done..done + n].copy_from_slice(&b[in_blk..in_blk + n]),
                None => return false,
            }
            done += n;
        }
        true
    }

    /// Put a block the guest wrote back in place (resuming a snapshot).
    pub fn apply_block(&mut self, idx: u64, bytes: &[u8; BLOCK]) {
        self.blocks.insert(idx, Box::new(*bytes));
        self.dirty.insert(idx, ());
    }

    /// Block `idx` as the guest would read it now, without keeping it.
    pub fn current_block(&mut self, idx: u64, out: &mut [u8; BLOCK]) -> bool {
        if let Some(b) = self.blocks.get(&idx) {
            out.copy_from_slice(&b[..]);
            return true;
        }
        self.src.read_block(idx, out)
    }

    /// The source's block names, if it is named.
    pub fn block_names(&self) -> Option<&BTreeMap<u64, [u8; 32]>> {
        self.src.block_names()
    }

    /// Replace the source (the same bytes, now with names), keeping what the
    /// guest has read and written.
    pub fn set_source(&mut self, src: Box<dyn BlockSource>) {
        self.src = src;
    }

    /// Take the source out, leaving an empty one.
    pub fn take_source(&mut self) -> Box<dyn BlockSource> {
        core::mem::replace(&mut self.src, Box::new(Vec::new()))
    }

    /// The blocks fetched so far, by index.
    pub fn fetched(&self) -> usize {
        self.blocks.len()
    }

    /// Block `idx` as the guest sees it now, if it has been reached.
    pub fn block_bytes(&self, idx: u64) -> Option<&[u8; BLOCK]> {
        self.blocks.get(&idx).map(|b| &**b)
    }
}
