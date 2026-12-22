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
use std::path::Path;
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
    /// Test builds: the next save step to fail.
    #[cfg(test)]
    fail: Option<SaveStep>,
    /// Test builds: the save step after which the next save stops, as a stop would.
    #[cfg(test)]
    stop: Option<SaveStep>,
}

/// The steps of one save, in HCI-121's order; test builds name one to fail or to stop after.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaveStep {
    /// The blocks are written.
    Write,
    /// The blocks are synced.
    Sync,
    /// The list of names is written.
    List,
    /// The new mark is written, not yet in place.
    Mark,
    /// The new mark is renamed into place, its folder not yet synced.
    Rename,
}

/// The refusals of HCI-117 to HCI-123 (refusal group 45), by code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A piece the disk's state names is not held.
    Missing = 1,
    /// The last changes could not be saved.
    Unsaved = 2,
    /// The last saved state of the disk cannot be trusted.
    Mark = 3,
    /// A saved sleep does not match the disk any more.
    Wake = 4,
}

/// A refusal's name as the hub's rules give it (`Hci.Disk::stateRefusalName`), or "" for a code
/// that is not one.
#[must_use]
pub fn refusal_name(code: u8) -> &'static str {
    match code {
        1 => "disk.missing",
        2 => "disk.unsaved",
        3 => "disk.mark",
        4 => "disk.wake",
        _ => "",
    }
}

/// Whether a sleep made over the disk state `slept` may be woken while the disk's last save is
/// `now` (HCI-123): only when they are the same; otherwise it is refused as disk.wake and the
/// machine starts cold on the newer disk. The backends ask it before a wake.
///
/// Until the save is written (the next commit) it keeps today's behaviour: every sleep
/// may be woken.
///
/// # Errors
///
/// [`DiskError::Refused`] with [`Refusal::Wake`].
pub fn wake_allowed(_slept: &KappaLabel71, _now: &KappaLabel71) -> Result<(), DiskError> {
    Ok(())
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
    /// Refused by name (HCI-117 to HCI-123).
    Refused(Refusal),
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
            #[cfg(test)]
            fail: None,
            #[cfg(test)]
            stop: None,
        })
    }

    /// The disk at its last save: the blocks its mark (the file `mark`) names, over the base,
    /// under the empty `overlay`; a store made before marks opens at the blocks of `last_sleep`,
    /// its last sleep.
    ///
    /// Until the save is written (the next commit) it keeps today's behaviour: a cold
    /// start, the base under an empty overlay, whatever was saved.
    ///
    /// # Errors
    ///
    /// [`DiskError`]; [`DiskError::Refused`] for a state that cannot be trusted.
    #[allow(clippy::too_many_arguments)]
    pub fn reopen(
        base: File,
        base_kappa: KappaLabel71,
        tree: PieceTree,
        tree_kappa: KappaLabel71,
        overlay: File,
        store: Arc<PackStore>,
        _mark: &Path,
        _last_sleep: Option<&KappaLabel71>,
    ) -> Result<Self, DiskError> {
        Self::new(
            base,
            base_kappa,
            tree,
            tree_kappa,
            overlay,
            &Vec::new(),
            None,
            store,
        )
    }

    /// Save every block written since the last save, then the list of names, then the mark, in
    /// HCI-121's order, and say how many blocks were saved; the device answers a flush as done
    /// only when this is Ok (HCI-120).
    ///
    /// Until the save is written (the next commit) it keeps today's behaviour: nothing is
    /// saved before a sleep, and the answer is Ok.
    ///
    /// # Errors
    ///
    /// [`DiskError`]; [`DiskError::Refused`] with [`Refusal::Unsaved`] when the save failed.
    pub fn flush(&mut self) -> Result<u64, DiskError> {
        #[cfg(test)]
        let _stop = self.stop.take();
        Ok(0)
    }

    /// Test builds: make the next save fail at `step`.
    #[cfg(test)]
    pub(crate) fn fail_next(&mut self, step: SaveStep) {
        self.fail = Some(step);
    }

    /// Test builds: make the next save stop after `step`, as a stop would.
    #[cfg(test)]
    pub(crate) fn stop_after(&mut self, step: SaveStep) {
        self.stop = Some(step);
    }

    /// Write `bytes` at `at` in the overlay (test builds can make it fail halfway).
    fn put_overlay(&mut self, bytes: &[u8], at: u64) -> io::Result<()> {
        #[cfg(test)]
        if self.fail == Some(SaveStep::Write) {
            self.fail = None;
            pwrite(&self.overlay, &bytes[..bytes.len() / 2], at)?;
            return Err(io::Error::other("a write that fails halfway (test)"));
        }
        pwrite(&self.overlay, bytes, at)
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
                self.put_overlay(&data[done..done + len], pos)?;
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
                self.put_overlay(&block[..blen], b * BLOCK)?;
            } else {
                self.put_overlay(&data[done..done + n], pos)?;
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
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::time::Duration;

    use hologram_space::kappa::address_bytes;
    use hologram_space::KappaStore;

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

    // Never lose data: the tests of HCI-117 to HCI-123, written before the code. On the
    // commit that brings them, every test below but 17 fails at its own assertion, and the names
    // check passes; the stubs above keep today's behaviour.

    const B: usize = BLOCK as usize;
    const IMG_LEN: usize = (3 << 20) + 4096;

    fn image() -> Vec<u8> {
        (0..IMG_LEN).map(|i| (i % 251) as u8).collect()
    }

    fn image_block(b: usize) -> Vec<u8> {
        image()[b * B..(b + 1) * B].to_vec()
    }

    /// A fresh folder holding the image.
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hv-disk-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        File::create(dir.join("img"))
            .unwrap()
            .write_all(&image())
            .unwrap();
        dir
    }

    /// What a start finds in a folder: the image's table and κ, and the store, opened anew.
    struct Place {
        dir: PathBuf,
        tree: PieceTree,
        kappa: KappaLabel71,
        store: Arc<PackStore>,
    }

    fn place(dir: &Path) -> Place {
        let img = std::fs::read(dir.join("img")).unwrap();
        Place {
            dir: dir.to_path_buf(),
            tree: PieceTree::from_bytes(&img),
            kappa: address_bytes(&img),
            store: Arc::new(PackStore::open(dir.join("store")).unwrap()),
        }
    }

    fn empty_file(path: &Path) -> File {
        std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)
            .unwrap()
    }

    /// A new disk over the image, its overlay in the file `ov`.
    fn fresh(p: &Place) -> KappaDisk {
        KappaDisk::new(
            File::open(p.dir.join("img")).unwrap(),
            p.kappa,
            p.tree.clone(),
            p.kappa,
            empty_file(&p.dir.join("ov")),
            &Vec::new(),
            None,
            p.store.clone(),
        )
        .unwrap()
    }

    /// The disk a start after a stop opens.
    fn reopened(p: &Place, last_sleep: Option<&KappaLabel71>) -> Result<KappaDisk, DiskError> {
        KappaDisk::reopen(
            File::open(p.dir.join("img")).unwrap(),
            p.kappa,
            p.tree.clone(),
            p.kappa,
            empty_file(&p.dir.join("ov-again")),
            p.store.clone(),
            &p.dir.join("mark"),
            last_sleep,
        )
    }

    fn block(d: &mut KappaDisk, b: usize) -> Result<Vec<u8>, DiskError> {
        let mut v = vec![0u8; B];
        d.read((b * B) as u64, &mut v).map(|()| v)
    }

    fn write_block(d: &mut KappaDisk, b: usize, value: u8) {
        d.write((b * B) as u64, &[value; B]).unwrap();
    }

    /// Change one byte of `path` at `at`, if the file is there and that long.
    fn change_byte(path: &Path, at: u64) {
        use std::io::{Read, Seek, SeekFrom};
        let opened = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path);
        let Ok(mut f) = opened else {
            return;
        };
        if f.metadata().map(|m| m.len() <= at).unwrap_or(true) {
            return;
        }
        let mut one = [0u8; 1];
        f.seek(SeekFrom::Start(at)).unwrap();
        f.read_exact(&mut one).unwrap();
        f.seek(SeekFrom::Start(at)).unwrap();
        f.write_all(&[one[0] ^ 0xff]).unwrap();
    }

    fn pack_len(dir: &Path) -> u64 {
        std::fs::metadata(dir.join("store").join("pack")).map_or(0, |m| m.len())
    }

    /// A folder whose disk wrote 8s at block 6 and flushed, then stopped.
    fn saved_once(name: &str) -> PathBuf {
        let dir = folder(name);
        let p = place(&dir);
        let mut d = fresh(&p);
        write_block(&mut d, 6, 8);
        d.flush().unwrap();
        dir
    }

    // 1. HCI-120. A stop here is the disk and its store dropped: it shows the bytes reached the
    // system, not that they survive a power cut.
    #[test]
    fn a_flush_saves_without_a_sleep() {
        let dir = folder("t1");
        {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 3, 7);
        }
        {
            let p = place(&dir);
            let mut e = reopened(&p, None).unwrap();
            assert_eq!(
                block(&mut e, 3).unwrap(),
                image_block(3),
                "control: no flush, the state before"
            );
        }
        {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 3, 7);
            d.flush().unwrap();
        }
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 3).unwrap(),
            vec![7u8; B],
            "a flushed write is there after a stop"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The child half of test 2: does nothing unless `HV_TEST_DIR` names a folder.
    #[test]
    fn child_writes_and_flushes() {
        let Some(dir) = std::env::var_os("HV_TEST_DIR") else {
            return;
        };
        let p = place(Path::new(&dir));
        let mut d = fresh(&p);
        write_block(&mut d, 3, 7);
        if std::env::var_os("HV_TEST_NO_FLUSH").is_none() {
            d.flush().unwrap();
        }
        println!("hv-child-done");
        std::io::stdout().flush().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    /// Run the child half in a process of its own, wait for it to say it is done, kill it.
    fn run_child(dir: &Path, flush: bool) {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "disk::tests::child_writes_and_flushes",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("HV_TEST_DIR", dir)
        .stdout(std::process::Stdio::piped());
        if !flush {
            cmd.env("HV_TEST_NO_FLUSH", "1");
        }
        let mut child = cmd.spawn().unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::BufRead::lines(std::io::BufReader::new(out)) {
                if line.is_ok_and(|l| l.contains("hv-child-done")) {
                    let _ = tx.send(());
                    return;
                }
            }
        });
        let told = rx.recv_timeout(Duration::from_secs(30)).is_ok();
        let _ = child.kill();
        let _ = child.wait();
        assert!(told, "the child did not say it was done within 30 s");
    }

    // 2. HCI-120. A kill shows the bytes reached the system, not that they survive a power cut.
    #[test]
    fn a_flush_survives_a_kill() {
        let dir = folder("t2");
        run_child(&dir, false);
        {
            let p = place(&dir);
            let mut e = reopened(&p, None).unwrap();
            assert_eq!(
                block(&mut e, 3).unwrap(),
                image_block(3),
                "control: no flush, the state before"
            );
        }
        run_child(&dir, true);
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 3).unwrap(),
            vec![7u8; B],
            "a flushed write survives a kill"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 3. HCI-120: a save that fails is never answered as done, until one saves.
    #[test]
    fn a_failed_save_is_never_told_done() {
        const S_OK: u8 = 0;
        const S_IOERR: u8 = 1;
        let dir = folder("t3");
        {
            let p = place(&dir);
            let disk = Arc::new(Mutex::new(fresh(&p)));
            {
                let mut d = disk.lock().unwrap();
                write_block(&mut d, 3, 7);
                d.fail_next(SaveStep::Sync);
                assert!(d.flush().is_err(), "a flush whose save failed is an error");
                d.fail_next(SaveStep::Sync);
            }
            assert_eq!(
                crate::virtio::blk::flush_status(&disk),
                S_IOERR,
                "the device answers S_IOERR while the save fails"
            );
            assert_eq!(
                crate::virtio::blk::flush_status(&disk),
                S_OK,
                "the device answers done once one saves"
            );
        }
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 3).unwrap(),
            vec![7u8; B],
            "the write survives a stop after the save"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Where test 4 stops a save.
    #[derive(Clone, Copy, Debug)]
    enum Cut {
        After(SaveStep),
        OldIndex,
    }

    // 4. HCI-121: a stop between any two steps of a save leaves the old state or the new one,
    // whole; "done" is told only after the mark's rename, so a told flush never reads as old.
    #[test]
    fn a_stop_between_saves_leaves_old_or_new() {
        let old = vec![1u8; B];
        let new = vec![2u8; B];
        let cuts = [
            (Cut::After(SaveStep::Write), &old),
            (Cut::After(SaveStep::Sync), &old),
            (Cut::After(SaveStep::List), &old),
            (Cut::After(SaveStep::Mark), &old),
            (Cut::After(SaveStep::Rename), &new),
            (Cut::OldIndex, &new),
        ];
        let mut tried = 0;
        for (i, (cut, want)) in cuts.iter().enumerate() {
            let dir = folder(&format!("t4-{i}"));
            {
                let p = place(&dir);
                let mut d = fresh(&p);
                write_block(&mut d, 5, 1);
                d.flush().unwrap();
                let index = dir.join("store").join("index");
                let kept = std::fs::read(&index).ok();
                write_block(&mut d, 5, 2);
                match cut {
                    Cut::After(step) => {
                        d.stop_after(*step);
                        let _ = d.flush();
                    }
                    Cut::OldIndex => {
                        d.flush().unwrap();
                        if let Some(bytes) = kept {
                            std::fs::write(&index, bytes).unwrap();
                        }
                    }
                }
            }
            let p = place(&dir);
            let mut e = reopened(&p, None).unwrap();
            assert_eq!(&block(&mut e, 5).unwrap(), *want, "cut {i}, {cut:?}");
            tried += 1;
            drop((e, p));
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert_eq!(tried, 6, "every cut was tried");
    }

    // 5. HCI-118: an image byte changed after its first good read never reaches the guest.
    #[test]
    fn a_changed_image_byte_never_reaches_the_guest() {
        let dir = folder("t5");
        let p = place(&dir);
        let mut d = fresh(&p);
        assert_eq!(block(&mut d, 0).unwrap(), image_block(0));
        assert_eq!(
            block(&mut d, 0).unwrap(),
            image_block(0),
            "control: nothing changed"
        );
        change_byte(&dir.join("img"), 10);
        if let Ok(got) = block(&mut d, 0) {
            assert_eq!(
                got,
                image_block(0),
                "a changed image byte reached the guest"
            );
        }
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 6. HCI-118: a byte of the write file changed behind the disk never reaches the guest.
    #[test]
    fn a_changed_written_byte_never_reaches_the_guest() {
        let dir = folder("t6");
        let p = place(&dir);
        let mut d = fresh(&p);
        write_block(&mut d, 2, 3);
        assert_eq!(
            block(&mut d, 2).unwrap(),
            vec![3u8; B],
            "control: nothing changed"
        );
        change_byte(&dir.join("ov"), (2 * B + 5) as u64);
        if let Ok(got) = block(&mut d, 2) {
            assert_eq!(
                got,
                vec![3u8; B],
                "a changed written byte reached the guest"
            );
        }
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 7. HCI-118, HCI-119: a bad byte is never hashed again and named as good.
    #[test]
    fn a_bad_byte_is_never_named_as_good() {
        let bad = |name: &str| {
            let dir = folder(name);
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 2, 3);
            change_byte(&dir.join("ov"), (2 * B + 5) as u64);
            (dir, p, d)
        };
        let (dir, p, mut d) = bad("t7a");
        let _ = d.write((2 * B + 1024) as u64, &[4u8; 512]);
        assert!(
            block(&mut d, 2).is_err(),
            "(a) a bad byte under a small write is refused"
        );
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
        let (dir, p, mut d) = bad("t7b");
        assert!(
            d.flush().is_err(),
            "(b) a flush does not save a bad byte as good"
        );
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
        let (dir, p, mut d) = bad("t7c");
        assert!(
            d.sleep_names().is_err(),
            "(c) a sleep does not name a bad byte as good"
        );
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 8. HCI-117, HCI-122: after a stop, a damaged mark, list or piece is refused by name; never
    // zeros, never the image, and nothing is cut from the store.
    #[test]
    fn a_damaged_save_is_refused_by_name() {
        let dir = saved_once("t8m");
        change_byte(&dir.join("mark"), 0);
        let p = place(&dir);
        assert!(
            matches!(reopened(&p, None), Err(DiskError::Refused(Refusal::Mark))),
            "a damaged mark is refused as disk.mark"
        );
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);

        let dir = saved_once("t8l");
        change_byte(&dir.join("list"), 0);
        let p = place(&dir);
        assert!(
            matches!(reopened(&p, None), Err(DiskError::Refused(Refusal::Mark))),
            "a damaged list is refused as disk.mark"
        );
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);

        let dir = saved_once("t8p");
        {
            let p = place(&dir);
            if let Some((off, _)) = p.store.locate(&kappa::digest(&[8u8; B])) {
                drop(p);
                change_byte(&dir.join("store").join("pack"), off + 5);
            }
        }
        let len = pack_len(&dir);
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert!(
            matches!(block(&mut e, 6), Err(DiskError::Mismatch(_))),
            "a damaged piece is refused as disk.block when read"
        );
        assert_eq!(pack_len(&dir), len, "nothing is cut from the store");
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 9, engine half. HCI-117: a saved piece that is gone is refused as disk.missing.
    #[test]
    fn a_missing_piece_is_refused_by_name() {
        let dir = saved_once("t9");
        {
            let p = place(&dir);
            if let Some((off, _)) = p.store.locate(&kappa::digest(&[8u8; B])) {
                drop(p);
                // The record and every byte after it go; the index still names it.
                let pack = std::fs::OpenOptions::new()
                    .write(true)
                    .open(dir.join("store").join("pack"))
                    .unwrap();
                pack.set_len(off - 36).unwrap();
            }
        }
        let p = place(&dir);
        let read = reopened(&p, None).and_then(|mut e| block(&mut e, 6));
        assert!(
            matches!(read, Err(DiskError::Refused(Refusal::Missing))),
            "a piece that is gone is refused as disk.missing"
        );
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 10. HCI-123: a sleep made over an older disk state is refused as disk.wake. That kvm and
    // whp ask wake_allowed before a wake is checked by review and by the closing run on a real
    // machine, not by this test.
    #[test]
    fn an_older_sleep_is_not_woken_over_a_newer_disk() {
        let older = address_bytes(b"the disk state a sleep was made over");
        let newer = address_bytes(b"the disk state saved since");
        assert!(
            matches!(
                wake_allowed(&older, &newer),
                Err(DiskError::Refused(Refusal::Wake))
            ),
            "an older sleep is refused as disk.wake"
        );
        assert!(
            wake_allowed(&newer, &newer).is_ok(),
            "the sleep of the last save wakes"
        );
    }

    // 12. HCI-120: a flush saves what is new, and a flush with nothing new saves nothing.
    #[test]
    fn a_flush_with_nothing_new_saves_nothing() {
        let dir = folder("t12");
        let p = place(&dir);
        let mut d = fresh(&p);
        write_block(&mut d, 3, 7);
        assert_eq!(d.flush().unwrap(), 1, "the first flush saves the one block");
        assert_eq!(d.flush().unwrap(), 0, "the second flush saves nothing");
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 13. HCI-120, HCI-121: a damaged copy already held under a block's name is not taken as
    // that block saved.
    #[test]
    fn a_damaged_copy_is_not_taken_as_saved() {
        let dir = folder("t13");
        let good = vec![5u8; B];
        let mut damaged = good.clone();
        damaged[100] ^= 0xff;
        let digest = kappa::digest(&good);
        {
            let p = place(&dir);
            p.store.put_hashed(&digest, &damaged).unwrap();
            let (off, _) = p.store.put_hashed(&digest, &good).unwrap();
            assert_eq!(
                p.store.get_at(off, B).unwrap(),
                good,
                "the copy held under the name is the good block"
            );
            let mut d = fresh(&p);
            write_block(&mut d, 9, 5);
            d.flush().unwrap();
        }
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 9).unwrap(),
            good,
            "the good bytes come back after a stop"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 14. HCI-122: a damaged record does not cut off the saves after it.
    #[test]
    fn a_damaged_record_does_not_cut_later_saves() {
        let dir = folder("t14");
        let (first, second) = (vec![1u8; B], vec![2u8; B]);
        let off = {
            let s = PackStore::open(dir.join("store")).unwrap();
            let (off, _) = s.put_hashed(&kappa::digest(&first), &first).unwrap();
            s.put_hashed(&kappa::digest(&second), &second).unwrap();
            off
        };
        change_byte(&dir.join("store").join("pack"), off + 5);
        let len = pack_len(&dir);
        {
            let s = PackStore::open(dir.join("store")).unwrap();
            assert_eq!(
                pack_len(&dir),
                len,
                "opening the store keeps every record after a damaged one"
            );
            assert!(
                s.locate(&kappa::digest(&second)).is_some(),
                "the later record is still found"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);

        let dir = folder("t14d");
        {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 1, 1);
            d.flush().unwrap();
            write_block(&mut d, 2, 2);
            d.flush().unwrap();
        }
        {
            let p = place(&dir);
            if let Some((off, _)) = p.store.locate(&kappa::digest(&first)) {
                drop(p);
                change_byte(&dir.join("store").join("pack"), off + 5);
            }
        }
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 2).unwrap(),
            second,
            "the second flush's block reads back"
        );
        assert!(
            matches!(block(&mut e, 1), Err(DiskError::Mismatch(_))),
            "only the block whose newest copy is damaged is refused, as disk.block"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 15. HCI-119, HCI-120: a write that fails halfway is not taken.
    #[test]
    fn a_half_write_is_not_taken() {
        let dir = folder("t15");
        let p = place(&dir);
        let mut d = fresh(&p);
        write_block(&mut d, 4, 1);
        d.fail_next(SaveStep::Write);
        assert!(
            d.write((4 * B) as u64, &[2u8; B]).is_err(),
            "the failed write is answered with an error"
        );
        assert!(
            block(&mut d, 4).is_err(),
            "a half-written block is refused until a whole write replaces it"
        );
        write_block(&mut d, 4, 3);
        assert_eq!(
            block(&mut d, 4).unwrap(),
            vec![3u8; B],
            "a whole write replaces it"
        );
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 16. HCI-122, HCI-123: a store made by today's code opens under the new code: once slept,
    // at that sleep's blocks; never slept, at the image.
    #[test]
    fn a_store_of_today_opens() {
        let dir = folder("t16s");
        let slept = {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 7, 6);
            let (names, offsets, _) = d.sleep_names().unwrap();
            let man = kappa::Manifest {
                mem_bytes: 0,
                vcpus: 1,
                backend: b"test".to_vec(),
                machine: Vec::new(),
                devices: Vec::new(),
                disk_base: p.kappa,
                disk_tree: p.kappa,
                disk_bytes: d.len(),
                disk_blocks: names,
                ram: Vec::new(),
            };
            let k = p.store.put("blake3", &man.encode()).unwrap();
            p.store.write_locator(&k, &offsets, &[]).unwrap();
            p.store.flush().unwrap();
            k
        };
        let p = place(&dir);
        let mut e = reopened(&p, Some(&slept)).unwrap();
        assert_eq!(
            block(&mut e, 7).unwrap(),
            vec![6u8; B],
            "a store slept by today's code opens at that sleep's blocks"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);

        let dir = folder("t16n");
        {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 7, 6);
        }
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 7).unwrap(),
            image_block(7),
            "a store never slept opens at the image"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 17. HCI-120: a write answered while a flush is saving stays unsaved for the next flush.
    #[test]
    #[ignore = "needs a flush apart from the device's queue; this change does not bring one"]
    fn a_write_during_a_flush_waits_for_the_next() {
        let dir = folder("t17");
        let p = place(&dir);
        let disk = Arc::new(Mutex::new(fresh(&p)));
        write_block(&mut disk.lock().unwrap(), 1, 1);
        let saver = {
            let disk = disk.clone();
            std::thread::spawn(move || disk.lock().unwrap().flush().unwrap())
        };
        write_block(&mut disk.lock().unwrap(), 1, 2);
        write_block(&mut disk.lock().unwrap(), 2, 2);
        saver.join().unwrap();
        assert!(
            disk.lock().unwrap().flush().unwrap() > 0,
            "the next flush saves the writes made during the first"
        );
        drop((disk, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 18. HCI-122: a machine made by the new code whose mark is removed is refused as disk.mark;
    // it is never taken for a machine from before marks, never given the image.
    #[test]
    fn a_new_machine_without_its_mark_is_refused() {
        let dir = saved_once("t18");
        let _ = std::fs::remove_file(dir.join("mark"));
        let p = place(&dir);
        assert!(
            matches!(reopened(&p, None), Err(DiskError::Refused(Refusal::Mark))),
            "a mark that is gone is refused as disk.mark"
        );
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // The refusals' names are the hub's (Hci.Disk::stateRefusalName), so the two cannot drift.
    #[test]
    fn refusal_names_match_the_hub() {
        assert_eq!(
            [1u8, 2, 3, 4].map(refusal_name),
            ["disk.missing", "disk.unsaved", "disk.mark", "disk.wake"]
        );
        assert_eq!(refusal_name(0), "");
        assert_eq!(refusal_name(5), "");
        assert_eq!(refusal_name(Refusal::Wake as u8), "disk.wake");
    }
}
