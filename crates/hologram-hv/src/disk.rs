//! The root disk: the published κ blob, read through its piece table, under a copy-on-write
//! overlay of 4 KiB blocks.
//!
//! - **Base.** The published disk is one κ (BLAKE3 of the whole image) with a 1 MiB
//!   [`PieceTree`]. A piece is verified against the tree the first time any byte of it is read
//!   and then read in place; nothing of the base is copied or held. These are the same pieces
//!   the tab fetches, so a machine that ran in the tab downloads nothing again.
//! - **Overlay.** A guest write lands in a sparse overlay file, block by block, and the block is
//!   marked fresh. At sleep each fresh block is hashed and put in the store if new, and becomes a
//!   name. A woken machine's disk is the base plus those names; a named block is read from the
//!   store and checked against its name.

use std::fs::File;
use std::io;
use std::sync::Arc;

use hologram_space::{KappaLabel71, PieceTree};

use crate::kappa::{self, Names};
use crate::pack::PackStore;

/// Bytes per disk block.
pub const BLOCK: u64 = 4096;

#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, buf, at)
}
#[cfg(unix)]
fn pwrite(f: &File, buf: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(f, buf, at)
}
#[cfg(windows)]
fn pread(f: &File, mut buf: &mut [u8], mut at: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_read(f, buf, at)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        at += n as u64;
    }
    Ok(())
}
#[cfg(windows)]
fn pwrite(f: &File, mut buf: &[u8], mut at: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(f, buf, at)?;
        buf = &buf[n..];
        at += n as u64;
    }
    Ok(())
}

struct Bits(Vec<u64>);
impl Bits {
    fn new(n: u64) -> Self {
        Self(vec![0; n.div_ceil(64) as usize])
    }
    fn get(&self, i: u64) -> bool {
        self.0
            .get((i / 64) as usize)
            .is_some_and(|w| w & (1 << (i % 64)) != 0)
    }
    fn set(&mut self, i: u64) {
        if let Some(w) = self.0.get_mut((i / 64) as usize) {
            *w |= 1 << (i % 64);
        }
    }
    fn clear_all(&mut self) {
        self.0.iter_mut().for_each(|w| *w = 0);
    }
    fn ones(&self) -> impl Iterator<Item = u64> + '_ {
        self.0.iter().enumerate().flat_map(|(i, w)| {
            let w = *w;
            (0..64)
                .filter(move |b| w & (1 << b) != 0)
                .map(move |b| i as u64 * 64 + b)
        })
    }
}

/// Counters for the measured table.
#[derive(Debug, Default, Clone, Copy)]
pub struct DiskStats {
    /// Base pieces verified (each read whole once).
    pub pieces_verified: u64,
    /// Bytes read from the base.
    pub base_bytes_read: u64,
    /// Bytes of named blocks read from the store.
    pub named_bytes_read: u64,
}

/// The disk (see the module).
pub struct KappaDisk {
    base: File,
    /// The published blob's κ.
    pub base_kappa: KappaLabel71,
    /// Its piece table's κ.
    pub tree_kappa: KappaLabel71,
    tree: PieceTree,
    verified: Bits,
    overlay: File,
    present: Bits,
    fresh: Bits,
    /// Blocks named over the base at the last wake or sleep, ascending: the block, its digest, and
    /// where its piece sits in the pack. A block written since is `present` and `fresh`, which
    /// take precedence; the list is rebuilt at sleep.
    named: Vec<(u64, [u8; 32], u64)>,
    store: Arc<PackStore>,
    /// Counters.
    pub stats: DiskStats,
}

/// Why the disk refused.
#[derive(Debug)]
pub enum DiskError {
    /// The filesystem's.
    Io(io::Error),
    /// A piece or a named block is not what its name names.
    Mismatch(u64),
    /// A named block is not in the store.
    Missing(u64),
    /// Past the end.
    OutOfRange,
}

impl From<io::Error> for DiskError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl KappaDisk {
    /// A disk over the published blob in `base` (whose piece table is `tree`), with an empty
    /// overlay in `overlay` and the blocks `named` written over it; `offsets`, when the pack has
    /// a locator for them, says where each named block's piece is (otherwise the index does).
    ///
    /// # Errors
    ///
    /// [`DiskError::Mismatch`] when the table does not hash to the blob's κ.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base: File,
        base_kappa: KappaLabel71,
        tree: PieceTree,
        tree_kappa: KappaLabel71,
        overlay: File,
        named: &Names,
        offsets: Option<&[u64]>,
        store: Arc<PackStore>,
    ) -> Result<Self, DiskError> {
        let mut map = Vec::with_capacity(named.len());
        for (i, (b, d)) in named.iter().enumerate() {
            let off = match offsets.and_then(|o| o.get(i)) {
                Some(o) => *o,
                None => store.locate(d).ok_or(DiskError::Missing(*b))?.0,
            };
            map.push((*b, *d, off));
        }
        tree.verify_root(&base_kappa)
            .map_err(|_| DiskError::Mismatch(u64::MAX))?;
        let blocks = tree.len().div_ceil(BLOCK);
        overlay.set_len(tree.len())?;
        Ok(Self {
            base,
            base_kappa,
            tree_kappa,
            verified: Bits::new(tree.piece_count()),
            overlay,
            present: Bits::new(blocks),
            fresh: Bits::new(blocks),
            named: map,
            tree,
            store,
            stats: DiskStats::default(),
        })
    }

    /// Capacity in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.tree.len()
    }

    /// Whether the disk has no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    fn ensure_piece(&mut self, piece: u64) -> Result<(), DiskError> {
        if self.verified.get(piece) {
            return Ok(());
        }
        let r = self
            .tree
            .piece_range(piece)
            .map_err(|_| DiskError::OutOfRange)?;
        let mut buf = vec![0u8; (r.end - r.start) as usize];
        pread(&self.base, &mut buf, r.start)?;
        self.tree
            .verify_piece(piece, &buf)
            .map_err(|_| DiskError::Mismatch(piece))?;
        self.verified.set(piece);
        self.stats.pieces_verified += 1;
        self.stats.base_bytes_read += buf.len() as u64;
        Ok(())
    }

    fn read_block(&mut self, b: u64, out: &mut [u8]) -> Result<(), DiskError> {
        let at = b * BLOCK;
        if self.present.get(b) {
            pread(&self.overlay, out, at)?;
            return Ok(());
        }
        if let Some((d, off)) = self.named_at(b) {
            self.store
                .read_into(off, out)
                .map_err(|_| DiskError::Missing(b))?;
            if kappa::digest(out) != d {
                return Err(DiskError::Mismatch(b));
            }
            self.stats.named_bytes_read += out.len() as u64;
            // Kept in the overlay so the next read is local; not fresh: its name stands.
            pwrite(&self.overlay, out, at)?;
            self.present.set(b);
            return Ok(());
        }
        self.ensure_piece(at / hologram_space::PIECE_LEN)?;
        pread(&self.base, out, at)?;
        Ok(())
    }

    /// Read `buf.len()` bytes at `offset`.
    ///
    /// # Errors
    ///
    /// [`DiskError`].
    pub fn read(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), DiskError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(DiskError::OutOfRange)?;
        if end > self.len() {
            return Err(DiskError::OutOfRange);
        }
        let mut done = 0usize;
        let mut block = [0u8; BLOCK as usize];
        while done < buf.len() {
            let pos = offset + done as u64;
            let b = pos / BLOCK;
            let within = (pos % BLOCK) as usize;
            let blen = (BLOCK.min(self.len() - b * BLOCK)) as usize;
            if within == 0 && self.is_base(b) {
                // A run of blocks still on the base: verify their pieces, then one read.
                let mut last = b;
                while (last + 1) * BLOCK < offset + buf.len() as u64 && self.is_base(last + 1) {
                    last += 1;
                }
                let run_end = ((last + 1) * BLOCK).min(offset + buf.len() as u64);
                let n = (run_end - pos) as usize;
                for piece in
                    pos / hologram_space::PIECE_LEN..=(run_end - 1) / hologram_space::PIECE_LEN
                {
                    self.ensure_piece(piece)?;
                }
                pread(&self.base, &mut buf[done..done + n], pos)?;
                done += n;
                continue;
            }
            let n = (blen - within).min(buf.len() - done);
            self.read_block(b, &mut block[..blen])?;
            buf[done..done + n].copy_from_slice(&block[within..within + n]);
            done += n;
        }
        Ok(())
    }

    fn is_base(&self, b: u64) -> bool {
        !self.present.get(b) && self.named_at(b).is_none()
    }

    fn named_at(&self, b: u64) -> Option<([u8; 32], u64)> {
        self.named
            .binary_search_by_key(&b, |n| n.0)
            .ok()
            .map(|i| (self.named[i].1, self.named[i].2))
    }

    /// Write `data` at `offset`.
    ///
    /// # Errors
    ///
    /// [`DiskError`].
    pub fn write(&mut self, offset: u64, data: &[u8]) -> Result<(), DiskError> {
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(DiskError::OutOfRange)?;
        if end > self.len() {
            return Err(DiskError::OutOfRange);
        }
        let mut done = 0usize;
        let mut block = [0u8; BLOCK as usize];
        while done < data.len() {
            let pos = offset + done as u64;
            let b = pos / BLOCK;
            let within = (pos % BLOCK) as usize;
            let blen = (BLOCK.min(self.len() - b * BLOCK)) as usize;
            let n = (blen - within).min(data.len() - done);
            if within == 0 && n == blen {
                // Whole blocks: the run goes to the overlay in one write.
                let whole = ((data.len() - done) as u64 / BLOCK).max(1);
                let len = ((whole * BLOCK) as usize).min(data.len() - done);
                pwrite(&self.overlay, &data[done..done + len], pos)?;
                for x in b..b + len.div_ceil(BLOCK as usize) as u64 {
                    self.present.set(x);
                    self.fresh.set(x);
                }
                done += len;
                continue;
            }
            if !self.present.get(b) {
                // A partial write over a block not yet here: the whole block goes to the overlay,
                // its old bytes around the new ones.
                self.read_block(b, &mut block[..blen])?;
                block[within..within + n].copy_from_slice(&data[done..done + n]);
                pwrite(&self.overlay, &block[..blen], b * BLOCK)?;
            } else {
                pwrite(&self.overlay, &data[done..done + n], pos)?;
            }
            self.present.set(b);
            self.fresh.set(b);
            done += n;
        }
        Ok(())
    }

    /// Name every block written since the last sleep, putting new ones in the store, and return
    /// every name over the base with its pack offset. Returns `(names, offsets, fresh blocks hashed)`.
    ///
    /// # Errors
    ///
    /// [`DiskError`].
    pub fn sleep_names(&mut self) -> Result<(Names, Vec<u64>, u64), DiskError> {
        let mut block = vec![0u8; BLOCK as usize];
        let fresh: Vec<u64> = self.fresh.ones().collect();
        let mut new = Vec::with_capacity(fresh.len());
        for &b in &fresh {
            let blen = (BLOCK.min(self.len() - b * BLOCK)) as usize;
            pread(&self.overlay, &mut block[..blen], b * BLOCK)?;
            let d = kappa::digest(&block[..blen]);
            let (off, _) = self
                .store
                .put_hashed(&d, &block[..blen])
                .map_err(|_| DiskError::Io(io::Error::other("store")))?;
            new.push((b, d, off));
        }
        // The old names not written over, merged with the new ones (both ascending).
        let mut merged = Vec::with_capacity(self.named.len() + new.len());
        let (mut i, mut j) = (0, 0);
        while i < self.named.len() || j < new.len() {
            let take_new = j < new.len() && (i >= self.named.len() || new[j].0 <= self.named[i].0);
            if take_new {
                if i < self.named.len() && self.named[i].0 == new[j].0 {
                    i += 1;
                }
                merged.push(new[j]);
                j += 1;
            } else {
                if !self.fresh.get(self.named[i].0) {
                    merged.push(self.named[i]);
                }
                i += 1;
            }
        }
        self.named = merged;
        self.fresh.clear_all();
        Ok((
            self.named.iter().map(|(b, d, _)| (*b, *d)).collect(),
            self.named.iter().map(|(_, _, o)| *o).collect(),
            fresh.len() as u64,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn base_overlay_and_names() {
        let dir = std::env::temp_dir().join(format!("hv-disk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img: Vec<u8> = (0..(3 << 20) + 4096).map(|i| (i % 251) as u8).collect();
        File::create(dir.join("img"))
            .unwrap()
            .write_all(&img)
            .unwrap();
        let tree = PieceTree::from_bytes(&img);
        let base_kappa = hologram_space::kappa::address_bytes(&img);
        let store = Arc::new(PackStore::open(dir.join("store")).unwrap());
        let open = |named: &Names, ov: &str| {
            KappaDisk::new(
                File::open(dir.join("img")).unwrap(),
                base_kappa,
                tree.clone(),
                base_kappa,
                std::fs::OpenOptions::new()
                    .create(true)
                    .truncate(true)
                    .read(true)
                    .write(true)
                    .open(dir.join(ov))
                    .unwrap(),
                named,
                None,
                store.clone(),
            )
            .unwrap()
        };
        let mut d = open(&Vec::new(), "ov1");
        let mut buf = vec![0u8; 100];
        d.read((1 << 20) + 7, &mut buf).unwrap();
        assert_eq!(&buf[..], &img[(1 << 20) + 7..(1 << 20) + 107]);
        assert_eq!(d.stats.pieces_verified, 1);
        d.write(4000, &[9u8; 200]).unwrap(); // spans blocks 0 and 1
        let (names, _, hashed) = d.sleep_names().unwrap();
        assert_eq!(hashed, 2);
        assert_eq!(names.iter().map(|n| n.0).collect::<Vec<_>>(), vec![0, 1]);
        // A new disk from the names sees the write; reads of named blocks come from the store.
        let mut e = open(&names, "ov2");
        let mut got = vec![0u8; 300];
        e.read(3950, &mut got).unwrap();
        let mut want = img[3950..4250].to_vec();
        want[50..250].fill(9);
        assert_eq!(got, want);
        assert_eq!(e.stats.named_bytes_read, 8192);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
