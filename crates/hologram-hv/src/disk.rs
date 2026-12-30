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
//! - **Save.** A flush saves the fresh blocks into the store, then writes the list of every name
//!   over the base (`list`) and the mark that names the list (`mark`) into the machine's own disk
//!   folder ([`KappaDisk::flush`]). A start after a stop reads the disk through the list its mark
//!   names ([`KappaDisk::reopen`]).
//! - **Journal.** Every write that reaches a disk with a folder is appended to `journal` beside
//!   the mark, without waiting for a guest flush (`hvJournal`). The bytes already written are
//!   journalled in one append; they are not read back from the overlay. A start after a kill
//!   replays that journal over the last save (`hvReplay`): a torn or unmatched record stops
//!   replay, and the journal is cut back to the last whole record. A successful flush still
//!   reads each fresh block from the overlay, then truncates the journal to its header
//!   (`hvClear`). The overlay read stays so a bad byte is never named as good. The mark and list
//!   formats are unchanged. When the guest never flushes, the journal grows by one record per
//!   written block until the disk is full; a write that cannot append is refused.
//! - **Checked bytes.** Every block the overlay holds carries its digest, checked on each read: an
//!   image block once its piece is verified (copied in, never fresh), a written block when it is
//!   written. A block whose write failed is refused until a whole write replaces it.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hologram_space::piece::blake3_digest;
use hologram_space::{KappaLabel71, PieceTree};

use crate::kappa::{self, Names};
use crate::pack::{Found, PackStore};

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
    fn clear(&mut self, i: u64) {
        if let Some(w) = self.0.get_mut((i / 64) as usize) {
            *w &= !(1 << (i % 64));
        }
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
    /// The digest of each block the overlay holds, recorded when it is written or copied in and
    /// checked on every read (HCI-118).
    digests: HashMap<u64, [u8; 32]>,
    /// Blocks whose last write failed: refused until a whole write replaces them (HCI-119).
    torn: Bits,
    /// The machine's mark, its list beside it; `None` is a disk that keeps nothing once closed.
    mark: Option<PathBuf>,
    /// What its mark says now: every save copies the block size as it is.
    kept: Kept,
    /// Whether the machine slept before this open, and whether it was started without that sleep: with the mark's
    /// version, what `hvMarkForm` decides the next mark's form by.
    slept: bool,
    without: bool,
    /// The lock on the machine's disk folder, held for as long as the disk is open.
    _lock: Option<File>,
    /// Append-only record of writes since the last save, kept beside the mark. `None` when the
    /// disk has no folder and keeps nothing.
    journal: Option<File>,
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
    /// Within the renames: the new list is in place, the new mark not yet.
    ListIn,
    /// The new mark is renamed into place, its folder not yet synced.
    Rename,
}

/// The refusals of HCI-117 to HCI-123 (refusal group 45), by code: 1 to 4. The others, from 11, are the engine's own,
/// and each carries its number in `hvSay`'s table.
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
    /// The sleep, or the disk's own mark, is over another image than the machine's.
    SleepImage = 11,
    /// The sleep's record is gone, damaged, or cannot be understood.
    SleepLost = 12,
    /// A memory page of the sleep is gone or damaged, and Linux has not run.
    SleepPart = 13,
    /// The same, met while Linux ran: it was stopped.
    SleepStopped = 14,
    /// The sleep cannot be read now; it may be there.
    SleepRead = 15,
    /// The sleep and the disk name different block sizes.
    Block = 17,
    /// The disk was last saved by a newer Hologram.
    Newer = 19,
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
        11 => "sleep.image",
        12 => "sleep.lost",
        13 | 14 => "sleep.part",
        15 => "sleep.read",
        17 => "disk.block",
        19 => "disk.newer",
        _ => "",
    }
}

/// What was read, in the words `hvReadCode` takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Piece {
    /// A sleep's record.
    Record = 1,
    /// A memory page of a sleep.
    Page = 2,
    /// A block of the disk.
    Block = 3,
}

/// `hvReadCode`: what a read of `what` that found `found` becomes, a refusal by its own name or nothing.
///
/// # Errors
///
/// [`DiskError::Refused`]; [`DiskError::Io`] for a block of the disk that cannot be read now.
pub(crate) fn read_answer(what: Piece, found: Found) -> Result<(), DiskError> {
    let refusal = match hologram_hv_policy::hv_read_code::run(what as u64, found as u64) {
        100 => return Ok(()),
        8 => Refusal::Missing,
        12 => Refusal::SleepLost,
        13 => Refusal::SleepPart,
        15 => Refusal::SleepRead,
        _ => return Err(io::Error::other("a part of the disk cannot be read now").into()),
    };
    Err(DiskError::Refused(refusal))
}

/// Whether a disk whose mark names `image` (or none) may be opened over the image `base`: `hvDiskFits`, asked about the
/// image alone.
fn image_fits(image: Option<[u8; 32]>, base: &KappaLabel71) -> Result<(), DiskError> {
    let other = image.is_some() && image != blake3_digest(base).ok();
    match hologram_hv_policy::hv_disk_fits::run(0, 0, u64::from(other), 0, 0, 0) {
        0 => Ok(()),
        _ => Err(DiskError::OtherImage),
    }
}

/// Whether a sleep that names the disk blocks `named` may be woken over the machine's disk, whose mark is the file
/// `mark` (its list beside it): the sleep's names and the list's are compared, and `hvDiskFits` answers. Where a piece
/// sits in the pack is no part of it. `other_image`: the sleep is over another disk image than the machine's.
/// `slept_block`: the block size Linux was told when it slept. The caller holds the folder's lock.
///
/// # Errors
///
/// [`DiskError::Refused`]: [`Refusal::Wake`] for a disk saved since the sleep, [`Refusal::Mark`] for a disk whose last
/// save cannot be trusted; [`DiskError::OtherImage`]; the filesystem's for a list that cannot be read now.
pub(crate) fn wake_check(
    store: &PackStore,
    slept: &KappaLabel71,
    mark: &Path,
    named: &Names,
    other_image: bool,
    slept_block: u64,
) -> Result<(), DiskError> {
    let (folder, kept, list) = match read_mark(mark) {
        Ok(Some((kept, list))) => (0, kept, list),
        Ok(None) => (1, Kept::default(), Vec::new()),
        Err(DiskError::Refused(Refusal::Mark)) => (3, Kept::default(), Vec::new()),
        Err(e) => return Err(e),
    };
    if folder == 0 && !hologram_hv_policy::hv_block_wake::run(kept.block, slept_block) {
        return Err(DiskError::Refused(Refusal::Block));
    }
    // The sleep's own copy of the mark counts only where the folder holds neither mark nor list. A sleep with no
    // locator is one that came from elsewhere, and is taken as having recorded none. Its limit: a sleep made here whose
    // locator was lost is taken so too, so if the folder's mark and list are lost as well, nothing here says so.
    let had_mark = match store.locator_mark(slept) {
        Ok(None) => 0,
        Ok(Some(_)) => 1,
        Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
        Err(_) => 2,
    };
    let differ = named
        .iter()
        .zip(&list)
        .filter(|(s, l)| s.0 != l.0 || s.1 != l.1)
        .count();
    let (in_sleep, in_list) = (named.len() as u64, list.len() as u64);
    match hologram_hv_policy::hv_disk_fits::run(
        folder,
        had_mark,
        u64::from(other_image),
        in_sleep,
        in_list,
        differ as u64,
    ) {
        0 => Ok(()),
        3 => Err(DiskError::Refused(Refusal::Mark)),
        4 => Err(DiskError::Refused(Refusal::Wake)),
        // Not known: with a folder read whole, as here, only another image. Its own answer, since the caller starts
        // cold on `disk.wake` and must not on this.
        5 => Err(DiskError::OtherImage),
        _ => Err(io::Error::other("the disk rule gave no known answer").into()),
    }
}

/// The κ of the mark in the file `mark` (the whole file's bytes), or `None` when there is none.
///
/// # Errors
///
/// [`DiskError::Io`] for a mark that is there but cannot be read.
pub fn mark_kappa(mark: &Path) -> Result<Option<KappaLabel71>, DiskError> {
    match fs::read(mark) {
        Ok(b) => Ok(Some(hologram_space::kappa::address_bytes(&b))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// The files of a machine's disk folder beside its mark.
const LIST: &str = "list";
const LIST_TMP: &str = "list.tmp";
const LIST_PREV: &str = "list.prev";
const MARK_TMP: &str = "mark.tmp";
const JOURNAL: &str = "journal";
const JOURNAL_MAGIC: &[u8; 8] = b"HVJNL01\n";
const MARK_MAGIC: &[u8; 8] = b"HVMARK01";
const MARK_MAGIC_2: &[u8; 8] = b"HVMARK02";
/// One name in a list: the block, its digest, its piece's offset in the pack.
const ENTRY: usize = 48;

type Entry = (u64, [u8; 32], u64);

fn list_bytes(named: &[Entry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(named.len() * ENTRY);
    for (b, d, off) in named {
        out.extend_from_slice(&b.to_le_bytes());
        out.extend_from_slice(d);
        out.extend_from_slice(&off.to_le_bytes());
    }
    out
}

/// A list's names, or `None` for bytes that are not a list of ascending blocks.
fn parse_list(bytes: &[u8]) -> Option<Vec<Entry>> {
    if !bytes.len().is_multiple_of(ENTRY) {
        return None;
    }
    let mut out: Vec<Entry> = Vec::with_capacity(bytes.len() / ENTRY);
    for e in bytes.as_chunks::<ENTRY>().0 {
        let b = u64::from_le_bytes(e[..8].try_into().ok()?);
        let d: [u8; 32] = e[8..40].try_into().ok()?;
        let off = u64::from_le_bytes(e[40..].try_into().ok()?);
        if out.last().is_some_and(|l| l.0 >= b) {
            return None;
        }
        out.push((b, d, off));
    }
    Some(out)
}

/// A mark of the first form: the magic, the list's digest, and the digest of those two, so a damaged mark is seen.
fn mark_bytes(list_digest: &[u8; 32]) -> Vec<u8> {
    checked([&MARK_MAGIC[..], list_digest].concat())
}

/// A mark of the second form: the magic, the list's digest, the disk image's digest, the block size told to Linux, and
/// the digest of all of them.
fn mark_bytes_2(list_digest: &[u8; 32], image: &[u8; 32], block: u64) -> Vec<u8> {
    checked([&MARK_MAGIC_2[..], list_digest, image, &block.to_le_bytes()].concat())
}

/// `mark` with the digest of its bytes after them: the end of every form of the mark.
fn checked(mut mark: Vec<u8>) -> Vec<u8> {
    let check = kappa::digest(&mark);
    mark.extend_from_slice(&check);
    mark
}

/// What a mark says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Kept {
    /// Its form's version; 0 for a disk with no mark.
    version: u64,
    /// The list's digest.
    list: [u8; 32],
    /// The disk image's digest, from the second form on.
    image: Option<[u8; 32]>,
    /// The block size told to Linux.
    block: u64,
}

/// What the bytes of a mark say. In every form, now and later, bytes 0 to 5 are `HVMARK`, bytes 6 and 7 the version in
/// two digits, and the last 32 bytes the digest of all before them; so `hvMark` can tell a newer mark from a damaged
/// one.
///
/// # Errors
///
/// [`DiskError::Refused`]: [`Refusal::Mark`] for bytes that are not a whole mark, [`Refusal::Newer`] for a newer one.
fn parse_mark(bytes: &[u8]) -> Result<Kept, DiskError> {
    let version = match bytes.get(..8) {
        Some([b'H', b'V', b'M', b'A', b'R', b'K', a @ b'0'..=b'9', b @ b'0'..=b'9']) => {
            u64::from(a - b'0') * 10 + u64::from(b - b'0')
        }
        _ => 0,
    };
    // A form this engine knows has its own length; a newer one only has to hold its version and its check.
    let length = match version {
        1 => 72,
        2 => 112,
        _ => bytes.len().max(40),
    };
    let whole = bytes.len() == length && {
        let (body, check) = bytes.split_at(length - 32);
        kappa::digest(body)[..] == *check
    };
    let digest = |at: usize| <[u8; 32]>::try_from(&bytes[at..at + 32]).unwrap_or_default();
    let (image, recorded) = match hologram_hv_policy::hv_mark::run(u64::from(whole), version) {
        1 => (None, 0),
        2 => {
            let block = bytes[72..80].try_into().unwrap_or_default();
            (Some(digest(40)), u64::from_le_bytes(block))
        }
        3 => return Err(DiskError::Refused(Refusal::Newer)),
        _ => return Err(DiskError::Refused(Refusal::Mark)),
    };
    // A size no disk of ours has is never guessed at.
    let block = match hologram_hv_policy::hv_block::run(version, recorded) {
        0 => return Err(DiskError::Refused(Refusal::Mark)),
        block => block,
    };
    Ok(Kept {
        version,
        list: digest(8),
        image,
        block,
    })
}

/// The disk image the mark in the file `mark` names; `None` for a mark of the first form, and where there is no whole
/// mark to ask.
pub(crate) fn mark_image(mark: &Path) -> Option<[u8; 32]> {
    parse_mark(&fs::read(mark).ok()?).ok()?.image
}

/// What the mark `mark` says and the names its list holds, or `None` when the disk was never saved; the folder is then
/// put back to what was decided, before anything else writes in it (the caller holds its lock).
///
/// A mark that is gone while its list is there, with no new mark being written, is a mark
/// removed (disk.mark). A first save that stopped before its mark was in place leaves the state
/// before it: its list and mark are removed. The list the mark names is `list`, or `list.prev`
/// when a save stopped between its renames: then `list.prev` is renamed back to `list`, so the
/// next save cannot write over the only list the mark names. Files a stopped save left are
/// removed.
fn read_mark(mark: &Path) -> Result<Option<(Kept, Vec<Entry>)>, DiskError> {
    let dir = mark.parent().unwrap_or(Path::new("."));
    let (list_path, prev) = (dir.join(LIST), dir.join(LIST_PREV));
    let bytes = match fs::read(mark) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if list_path.try_exists()? && !dir.join(MARK_TMP).try_exists()? {
                return Err(DiskError::Refused(Refusal::Mark));
            }
            for name in [LIST, LIST_TMP, MARK_TMP] {
                let _ = fs::remove_file(dir.join(name));
            }
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };
    let kept = parse_mark(&bytes)?;
    // Matched and parsed before the folder is touched: a refusal leaves it as found.
    // A list that cannot be read now is an error, never a list that is not there.
    let named = |p: &Path| match fs::read(p) {
        Ok(l) if kappa::digest(&l) == kept.list => Ok(parse_list(&l)),
        Ok(_) => Ok(None),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    };
    let list = match named(&list_path)? {
        Some(l) => l,
        None => {
            let l = named(&prev)?.ok_or(DiskError::Refused(Refusal::Mark))?;
            fs::rename(&prev, &list_path)?;
            l
        }
    };
    for name in [LIST_PREV, LIST_TMP, MARK_TMP] {
        let _ = fs::remove_file(dir.join(name));
    }
    Ok(Some((kept, list)))
}

/// The disk names of the sleep `slept`, with where each sits in the pack.
fn sleep_map(
    store: &PackStore,
    slept: &KappaLabel71,
    base: &KappaLabel71,
) -> Result<Vec<Entry>, DiskError> {
    // Here the sleep holds the disk's only saved blocks, so a sleep that is lost is a disk that is missing.
    let (man, places) = crate::base::read_record(store, slept).map_err(|e| match e {
        DiskError::Refused(Refusal::SleepLost) => DiskError::Refused(Refusal::Missing),
        _ => io::Error::other("the last sleep cannot be read now").into(),
    })?;
    // Blocks saved over one image never lie over another: a sleep of another image is refused.
    // Not a second decision: the machine asks `hvDiskFits` about its last sleep's image before it opens the disk.
    if man.disk_base != *base {
        return Err(DiskError::Refused(Refusal::Wake));
    }
    let disk_offsets = places.map(|(o, _)| o[man.ram.len()..].to_vec());
    map_of(&man.disk_blocks, disk_offsets.as_deref(), store)
}

/// `named` with where each block's piece sits: from `offsets` when given, else the index.
fn map_of(
    named: &Names,
    offsets: Option<&[u64]>,
    store: &PackStore,
) -> Result<Vec<Entry>, DiskError> {
    let mut map = Vec::with_capacity(named.len());
    for (i, (b, d)) in named.iter().enumerate() {
        let off = match offsets.and_then(|o| o.get(i)) {
            Some(o) => *o,
            None => {
                let at = store.locate(d);
                at.map_err(|e| io::Error::other(format!("index: {e:?}")))?
                    .ok_or(DiskError::Missing(*b))?
                    .0
            }
        };
        map.push((*b, *d, off));
    }
    Ok(map)
}

fn write_synced(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut f = File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}

/// Make the renames in `dir` durable. On Windows a folder cannot be opened for this through the
/// standard library, so there it does nothing, and the renames rest on the file system's own
/// journal of its metadata.
fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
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
    /// The sleep is over another disk image than the machine's: never woken here, and nothing is started for it.
    OtherImage,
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
    /// A flush saves it under `mark`; with no mark it keeps nothing once closed.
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
        mark: Option<&Path>,
    ) -> Result<Self, DiskError> {
        let map = map_of(named, offsets, &store)?;
        Self::build(
            base,
            base_kappa,
            tree,
            tree_kappa,
            overlay,
            map,
            store,
            mark.map(Path::to_path_buf),
        )
        .and_then(|mut d| {
            d.attach_journal()?;
            Ok(d)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        base: File,
        base_kappa: KappaLabel71,
        tree: PieceTree,
        tree_kappa: KappaLabel71,
        overlay: File,
        named: Vec<Entry>,
        store: Arc<PackStore>,
        mark: Option<PathBuf>,
    ) -> Result<Self, DiskError> {
        tree.verify_root(&base_kappa)
            .map_err(|_| DiskError::Mismatch(u64::MAX))?;
        let blocks = tree.len().div_ceil(BLOCK);
        // A pack cut short is seen here, before Linux runs, by where each block sits; its bytes are checked as it is
        // read.
        let end = store.length()?;
        for (b, _, off) in named.iter().filter(|n| n.0 < blocks) {
            let len = BLOCK.min(tree.len() - b * BLOCK);
            if off.checked_add(len).is_none_or(|e| e > end) {
                read_answer(Piece::Block, Found::Gone)?;
            }
        }
        overlay.set_len(tree.len())?;
        Ok(Self {
            // A disk opened with no mark and no word of its own is the first form's, as every disk was.
            kept: Kept {
                block: hologram_hv_policy::hv_block::run(0, 0),
                ..Kept::default()
            },
            slept: true,
            without: false,
            base,
            base_kappa,
            tree_kappa,
            verified: Bits::new(tree.piece_count()),
            overlay,
            present: Bits::new(blocks),
            fresh: Bits::new(blocks),
            named,
            digests: HashMap::new(),
            torn: Bits::new(blocks),
            mark,
            _lock: None,
            journal: None,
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
    /// under the empty `overlay`; a disk never saved opens at the blocks of `last_sleep`, its last
    /// sleep, when given, else at the base. `new_block` is the block size of a disk whose mark names none.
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
        mark: &Path,
        last_sleep: Option<&KappaLabel71>,
        new_block: u64,
    ) -> Result<Self, DiskError> {
        let (kept, named) = match (read_mark(mark)?, last_sleep) {
            (Some((kept, list)), _) => (Some(kept), list),
            (None, Some(k)) => (None, sleep_map(&store, k, &base_kappa)?),
            (None, None) => (None, Vec::new()),
        };
        image_fits(kept.and_then(|k| k.image), &base_kappa)?;
        let mut disk = Self::build(
            base,
            base_kappa,
            tree,
            tree_kappa,
            overlay,
            named,
            store,
            Some(mark.to_path_buf()),
        )?;
        disk.slept = last_sleep.is_some();
        disk.set_block(new_block);
        match kept {
            Some(kept) => disk.kept = kept,
            // A new disk has its mark, with an empty list, before Linux first runs.
            None if !disk.slept => disk.first_mark(mark)?,
            None => {}
        }
        disk.attach_journal()?;
        Ok(disk)
    }

    /// Take what the mark says now, for a disk a sleep opened: its form, its image and its block size.
    ///
    /// # Errors
    ///
    /// [`DiskError::OtherImage`] for a mark over another image; [`DiskError`].
    pub(crate) fn take_mark(&mut self) -> Result<(), DiskError> {
        if let Some(mark) = &self.mark {
            match fs::read(mark) {
                Ok(b) => self.kept = parse_mark(&b)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        image_fits(self.kept.image, &self.base_kappa)
    }

    /// This start passes over the machine's sleep, so the next save's mark names the disk image (`hvMarkForm`).
    pub(crate) fn start_without(&mut self) {
        self.without = true;
    }

    /// The block size of a disk with no mark to name it.
    pub(crate) fn set_block(&mut self, block: u64) {
        self.kept.block = block;
    }

    /// The block size told to Linux.
    pub(crate) fn block(&self) -> u32 {
        u32::try_from(self.kept.block).unwrap_or(0)
    }

    /// What the mark of a save of the list with digest `list` says, and its bytes, in the form `hvMarkForm` gives.
    fn next_mark(&self, list: [u8; 32]) -> Result<(Kept, Vec<u8>), DiskError> {
        let image = blake3_digest(&self.base_kappa).map_err(|_| DiskError::Mismatch(u64::MAX))?;
        let version = hologram_hv_policy::hv_mark_form::run(
            self.kept.version,
            u64::from(self.slept),
            u64::from(self.without),
        );
        let block = self.kept.block;
        let (image, bytes) = match version {
            1 => (None, mark_bytes(&list)),
            _ => (Some(image), mark_bytes_2(&list, &image, block)),
        };
        let kept = Kept {
            version,
            list,
            image,
            block,
        };
        Ok((kept, bytes))
    }

    /// Write a new disk's mark, with an empty list. The mark is written beside its place first: a stop before it is in
    /// place leaves it there, and the next open then takes the disk as new (`read_mark`).
    fn first_mark(&mut self, mark: &Path) -> Result<(), DiskError> {
        let dir = mark.parent().unwrap_or(Path::new("."));
        let list = list_bytes(&self.named);
        let (kept, bytes) = self.next_mark(kappa::digest(&list))?;
        write_synced(&dir.join(MARK_TMP), &bytes)?;
        // The folder's entry for the mark is made to last before the list exists: a power cut between the two may never
        // leave a list alone, which reads as a disk whose mark was lost.
        sync_dir(dir)?;
        write_synced(&dir.join(LIST), &list)?;
        fs::rename(dir.join(MARK_TMP), mark)?;
        sync_dir(dir)?;
        self.kept = kept;
        Ok(())
    }

    /// Hold `lock`, the machine folder's lock, for as long as the disk is open.
    pub(crate) fn hold(&mut self, lock: File) {
        self._lock = Some(lock);
    }

    /// The κ of this disk's mark now, or `None` when it has none.
    ///
    /// # Errors
    ///
    /// [`DiskError::Io`].
    pub fn mark_kappa(&self) -> Result<Option<KappaLabel71>, DiskError> {
        self.mark.as_deref().map_or(Ok(None), mark_kappa)
    }

    /// Save every block written since the last save, then the list of names, then the mark, in
    /// HCI-121's order, and say how many blocks were saved; the device answers a flush as done
    /// only when this is Ok (HCI-120). A save that fails leaves every block it did not save
    /// fresh. A disk with no mark keeps nothing, and saves nothing.
    ///
    /// # Errors
    ///
    /// [`DiskError`]; [`DiskError::Refused`] with [`Refusal::Unsaved`] when the save failed.
    pub fn flush(&mut self) -> Result<u64, DiskError> {
        #[cfg(test)]
        let stop = self.stop.take();
        let Some(mark) = self.mark.clone() else {
            return Ok(0);
        };
        if self.fresh.ones().next().is_none() {
            return Ok(0);
        }
        let dir = mark.parent().unwrap_or(Path::new(".")).to_path_buf();
        // Write: the fresh blocks, each checked against its digest, into the pack.
        #[cfg(test)]
        self.cut(SaveStep::Write)?;
        let (named, saved) = self.name_fresh()?;
        let count = saved.len() as u64;
        #[cfg(test)]
        Self::stopped(stop, SaveStep::Write)?;
        // Sync: the pack. Its index is written at the sleep; an open reads past it again.
        #[cfg(test)]
        self.cut(SaveStep::Sync)?;
        self.store.sync()?;
        #[cfg(test)]
        Self::stopped(stop, SaveStep::Sync)?;
        // A save that failed after its list moved in, while this disk ran on, left `list.prev` as
        // the list the mark names: put the folder back first, as an open does, so this save
        // cannot write over it.
        if dir.join(LIST_PREV).exists() {
            read_mark(&mark)?;
        }
        // List: every name over the base.
        #[cfg(test)]
        self.cut(SaveStep::List)?;
        let list = list_bytes(&named);
        write_synced(&dir.join(LIST_TMP), &list)?;
        #[cfg(test)]
        Self::stopped(stop, SaveStep::List)?;
        // Mark: the list's digest, not yet in place.
        #[cfg(test)]
        self.cut(SaveStep::Mark)?;
        let (kept, bytes) = self.next_mark(kappa::digest(&list))?;
        write_synced(&dir.join(MARK_TMP), &bytes)?;
        #[cfg(test)]
        Self::stopped(stop, SaveStep::Mark)?;
        // Rename: the old list kept aside until the folder is synced, then the new list and mark.
        #[cfg(test)]
        self.cut(SaveStep::Rename)?;
        let (list_path, prev) = (dir.join(LIST), dir.join(LIST_PREV));
        if list_path.exists() {
            fs::rename(&list_path, &prev)?;
        }
        fs::rename(dir.join(LIST_TMP), &list_path)?;
        #[cfg(test)]
        Self::stopped(stop, SaveStep::ListIn)?;
        fs::rename(dir.join(MARK_TMP), &mark)?;
        #[cfg(test)]
        Self::stopped(stop, SaveStep::Rename)?;
        sync_dir(&dir)?;
        let _ = fs::remove_file(&prev);
        self.named = named;
        self.kept = kept;
        // Exactly the blocks this save named are no longer fresh.
        for b in saved {
            self.fresh.clear(b);
        }
        // The store, list and mark are in place: only then may the journal be cut (`hvClear`).
        #[cfg(test)]
        if std::env::var_os("HV_HOLD_AFTER_SAVE").is_some() {
            println!("hv-saved");
            let _ = std::io::stdout().flush();
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
        if crate::policy::clear(true) {
            self.clear_journal()?;
        }
        Ok(count)
    }

    /// Test builds: fail this save at `step` when asked to.
    #[cfg(test)]
    fn cut(&mut self, step: SaveStep) -> Result<(), DiskError> {
        if self.fail == Some(step) {
            self.fail = None;
            return Err(DiskError::Refused(Refusal::Unsaved));
        }
        Ok(())
    }

    /// Test builds: stop this save after `step`, as a stop would, when asked to.
    #[cfg(test)]
    fn stopped(stop: Option<SaveStep>, step: SaveStep) -> Result<(), DiskError> {
        if stop == Some(step) {
            return Err(DiskError::Io(io::Error::other("stopped (test)")));
        }
        Ok(())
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

    fn block_len(&self, b: u64) -> usize {
        (BLOCK.min(self.len() - b * BLOCK)) as usize
    }

    /// Verify `piece` the first time any byte of it is read, and copy its blocks still on the base
    /// into the overlay with their digests: checked once and kept, never read from the image
    /// again, and never fresh (HCI-118).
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
        for b in r.start / BLOCK..r.end.div_ceil(BLOCK) {
            if !self.present.get(b) && self.named_at(b).is_none() {
                let at = (b * BLOCK - r.start) as usize;
                let bytes = &buf[at..at + self.block_len(b)];
                self.keep(b, bytes, kappa::digest(bytes))?;
            }
        }
        self.verified.set(piece);
        self.stats.pieces_verified += 1;
        self.stats.base_bytes_read += buf.len() as u64;
        Ok(())
    }

    /// Hold `bytes`, whose digest is `digest`, as block `b` of the overlay; not fresh.
    fn keep(&mut self, b: u64, bytes: &[u8], digest: [u8; 32]) -> Result<(), DiskError> {
        pwrite(&self.overlay, bytes, b * BLOCK)?;
        self.present.set(b);
        self.digests.insert(b, digest);
        Ok(())
    }

    /// Block `b` from the overlay, checked against its digest; a torn block is refused.
    fn read_overlay(&self, b: u64, out: &mut [u8]) -> Result<(), DiskError> {
        if self.torn.get(b) {
            return Err(DiskError::Mismatch(b));
        }
        pread(&self.overlay, out, b * BLOCK)?;
        match self.digests.get(&b) {
            Some(d) if *d == kappa::digest(out) => Ok(()),
            _ => Err(DiskError::Mismatch(b)),
        }
    }

    fn read_block(&mut self, b: u64, out: &mut [u8]) -> Result<(), DiskError> {
        if self.present.get(b) {
            return self.read_overlay(b, out);
        }
        if let Some((d, off)) = self.named_at(b) {
            if off + out.len() as u64 > self.store.end() {
                return Err(DiskError::Refused(Refusal::Missing));
            }
            self.store
                .read_into(off, out)
                .map_err(|_| DiskError::Missing(b))?;
            if kappa::digest(out) != d {
                return Err(DiskError::Mismatch(b));
            }
            self.stats.named_bytes_read += out.len() as u64;
            // Kept in the overlay so the next read is local; not fresh: its name stands.
            return self.keep(b, out, d);
        }
        self.ensure_piece(b * BLOCK / hologram_space::PIECE_LEN)?;
        self.read_overlay(b, out)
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
            let blen = self.block_len(b);
            let n = (blen - within).min(buf.len() - done);
            self.read_block(b, &mut block[..blen])?;
            buf[done..done + n].copy_from_slice(&block[within..within + n]);
            done += n;
        }
        Ok(())
    }

    fn named_at(&self, b: u64) -> Option<([u8; 32], u64)> {
        self.named
            .binary_search_by_key(&b, |n| n.0)
            .ok()
            .map(|i| (self.named[i].1, self.named[i].2))
    }

    /// Mark the blocks `blocks` as written whole from `bytes`, in order.
    fn written(&mut self, blocks: std::ops::Range<u64>, bytes: &[u8]) {
        for (i, x) in blocks.enumerate() {
            let at = i * BLOCK as usize;
            let chunk = &bytes[at..(at + BLOCK as usize).min(bytes.len())];
            self.digests.insert(x, kappa::digest(chunk));
            self.present.set(x);
            self.fresh.set(x);
            self.torn.clear(x);
        }
    }

    /// Mark the blocks `blocks` torn: their write failed (HCI-119).
    fn tear(&mut self, blocks: std::ops::Range<u64>) {
        for x in blocks {
            self.torn.set(x);
            self.present.set(x);
        }
    }

    /// Write `data` at `offset`. A part of a block is written over the whole block, read and
    /// checked first; a write that fails leaves its blocks refused until a whole write replaces
    /// them.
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
            let blen = self.block_len(b);
            let n = (blen - within).min(data.len() - done);
            if within == 0 && n == blen {
                // Whole blocks: the run goes to the overlay in one write.
                let whole = ((data.len() - done) as u64 / BLOCK).max(1);
                let len = ((whole * BLOCK) as usize).min(data.len() - done);
                let blocks = b..b + len.div_ceil(BLOCK as usize) as u64;
                if let Err(e) = self.put_overlay(&data[done..done + len], pos) {
                    self.tear(blocks);
                    return Err(e.into());
                }
                self.written(blocks.clone(), &data[done..done + len]);
                if let Err(e) = self.journal_bytes(b, &data[done..done + len]) {
                    self.tear(blocks);
                    return Err(e);
                }
                done += len;
                continue;
            }
            self.read_block(b, &mut block[..blen])?;
            block[within..within + n].copy_from_slice(&data[done..done + n]);
            if let Err(e) = self.put_overlay(&block[..blen], b * BLOCK) {
                self.tear(b..b + 1);
                return Err(e.into());
            }
            self.written(b..b + 1, &block[..blen]);
            if let Err(e) = self.journal_bytes(b, &block[..blen]) {
                self.tear(b..b + 1);
                return Err(e);
            }
            done += n;
        }
        Ok(())
    }

    /// Open the journal beside the mark, creating it when missing, and replay every whole record
    /// over the last save. A torn or unmatched record stops replay (`hvReplay`); the journal is
    /// then cut back to the last whole record so a later write is not hidden behind the tear.
    fn attach_journal(&mut self) -> Result<(), DiskError> {
        let Some(mark) = self.mark.clone() else {
            return Ok(());
        };
        if hologram_hv_policy::hv_journal::run(1) != 1 {
            return Ok(());
        }
        let path = mark.parent().unwrap_or(Path::new(".")).join(JOURNAL);
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        let len = file.metadata()?.len();
        if len == 0 {
            file.write_all(JOURNAL_MAGIC)?;
        } else {
            self.replay_journal(&mut file)?;
        }
        file.seek(SeekFrom::End(0))?;
        self.journal = Some(file);
        Ok(())
    }

    fn replay_journal(&mut self, file: &mut File) -> Result<(), DiskError> {
        file.seek(SeekFrom::Start(0))?;
        let mut magic = [0u8; 8];
        if file.read_exact(&mut magic).is_err() || magic != *JOURNAL_MAGIC {
            return Ok(());
        }
        let mut kept = JOURNAL_MAGIC.len() as u64;
        loop {
            let mut head = [0u8; 12];
            let whole_head = file.read_exact(&mut head).is_ok();
            if !whole_head {
                break;
            }
            let block = u64::from_le_bytes(head[..8].try_into().unwrap_or_default());
            let len = u32::from_le_bytes(head[8..].try_into().unwrap_or_default()) as usize;
            let in_range = block < self.tree.len().div_ceil(BLOCK) && len == self.block_len(block);
            let mut bytes = vec![0u8; if in_range { len } else { 0 }];
            let mut check = [0u8; 32];
            let whole = in_range
                && file.read_exact(&mut bytes).is_ok()
                && file.read_exact(&mut check).is_ok();
            let matches = whole && {
                let d = kappa::digest(&bytes);
                let mut hashed = [0u8; 44];
                hashed[..12].copy_from_slice(&head);
                hashed[12..].copy_from_slice(&d);
                kappa::digest(&hashed) == check
            };
            if !crate::policy::replay(whole, matches) {
                break;
            }
            self.put_overlay(&bytes, block * BLOCK)?;
            self.written(block..block + 1, &bytes);
            kept = file.stream_position()?;
        }
        file.set_len(kept)?;
        Ok(())
    }

    /// Append the blocks just written, in one buffer, from the bytes already in hand.
    fn journal_bytes(&mut self, first: u64, bytes: &[u8]) -> Result<(), DiskError> {
        if hologram_hv_policy::hv_journal::run(u64::from(self.journal.is_some())) != 1 {
            return Ok(());
        }
        let n = bytes.len().div_ceil(BLOCK as usize);
        let mut recs = Vec::with_capacity(n * (12 + BLOCK as usize + 32));
        let mut at = 0usize;
        for i in 0..n {
            let b = first + i as u64;
            let blen = self.block_len(b).min(bytes.len() - at);
            recs.extend_from_slice(&b.to_le_bytes());
            recs.extend_from_slice(&(blen as u32).to_le_bytes());
            recs.extend_from_slice(&bytes[at..at + blen]);
            // The block digest was recorded by `written`; the record check covers the header and
            // that digest, so the 4 KiB are not hashed a second time on the write path.
            let d = *self.digests.get(&b).ok_or(DiskError::Mismatch(b))?;
            let mut hashed = [0u8; 44];
            hashed[..8].copy_from_slice(&b.to_le_bytes());
            hashed[8..12].copy_from_slice(&(blen as u32).to_le_bytes());
            hashed[12..].copy_from_slice(&d);
            recs.extend_from_slice(&kappa::digest(&hashed));
            at += blen;
        }
        let journal = self
            .journal
            .as_mut()
            .ok_or_else(|| DiskError::Io(io::Error::other("the disk journal is not open")))?;
        journal.write_all(&recs)?;
        Ok(())
    }

    fn clear_journal(&mut self) -> Result<(), DiskError> {
        let Some(journal) = self.journal.as_mut() else {
            return Ok(());
        };
        journal.set_len(JOURNAL_MAGIC.len() as u64)?;
        journal.seek(SeekFrom::End(0))?;
        Ok(())
    }

    /// Put every fresh block in the store, each checked against its digest first, and return the
    /// names over the base that would result, with the count of fresh blocks; nothing is
    /// changed until the caller takes them. A flush and a sleep both name through this.
    fn name_fresh(&mut self) -> Result<(Vec<Entry>, Vec<u64>), DiskError> {
        let mut block = vec![0u8; BLOCK as usize];
        let fresh: Vec<u64> = self.fresh.ones().collect();
        let mut new = Vec::with_capacity(fresh.len());
        for &b in &fresh {
            let blen = self.block_len(b);
            // Always read the overlay so a bad byte there is refused (HCI-118), even when the
            // same bytes were kept from the write.
            self.read_overlay(b, &mut block[..blen])?;
            let d = *self.digests.get(&b).ok_or(DiskError::Mismatch(b))?;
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
        Ok((merged, fresh))
    }

    /// Name every block written since the last sleep, putting new ones in the store, and return
    /// every name over the base with its pack offset. Returns `(names, offsets, fresh blocks hashed)`.
    ///
    /// # Errors
    ///
    /// [`DiskError`].
    pub fn sleep_names(&mut self) -> Result<(Names, Vec<u64>, u64), DiskError> {
        let (named, hashed) = self.name_fresh()?;
        self.named = named;
        for &b in &hashed {
            self.fresh.clear(b);
        }
        let hashed = hashed.len() as u64;
        Ok((
            self.named.iter().map(|(b, d, _)| (*b, *d)).collect(),
            self.named.iter().map(|(_, _, o)| *o).collect(),
            hashed,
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
                None,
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

    // Never lose data: the tests of HCI-117 to HCI-123, written before the code.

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
            Some(&p.dir.join("mark")),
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
            4096,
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
                vec![7u8; B],
                "a write that reached the disk survives a stop even without a flush"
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
                vec![7u8; B],
                "a write that reached the disk survives a kill even without a flush"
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

    /// One request of each kind, as Linux sends it: through the device's own queue, each within a
    /// time limit, so a request that waits on itself fails here instead of freezing the machine.
    #[test]
    fn each_request_kind_passes_once_through_the_device() {
        use crate::virtio::testmem::VecMem;
        use crate::virtio::{blk::Blk, Device, GuestMem, Queue};
        const T_IN: u32 = 0;
        const T_OUT: u32 = 1;
        const T_FLUSH: u32 = 4;
        const T_GET_ID: u32 = 8;
        let dir = folder("through-the-queue");
        let p = place(&dir);
        let disk = Arc::new(Mutex::new(fresh(&p)));
        let mut dev = Blk::new(disk);
        let mem = Arc::new(VecMem(Mutex::new(vec![0; 0x20000])));
        // Twelve descriptors (three per request), so sixteen slots.
        let mut q = vec![Queue {
            size: 16,
            ready: true,
            desc: 0x1000,
            avail: 0x2000,
            used: 0x3000,
            ..Queue::default()
        }];
        let desc = |m: &VecMem, i: u64, addr: u64, len: u32, flags: u16, next: u16| {
            let mut d = addr.to_le_bytes().to_vec();
            d.extend_from_slice(&len.to_le_bytes());
            d.extend_from_slice(&flags.to_le_bytes());
            d.extend_from_slice(&next.to_le_bytes());
            m.write(0x1000 + i * 16, &d).unwrap();
        };
        let (next, write) = (1u16, 2u16);
        // Each request: a 16-byte header, a 512-byte buffer when it has one, then the status byte.
        let mut status_of = Vec::new();
        for (n, (ty, data)) in [
            (T_OUT, Some(false)),
            (T_IN, Some(true)),
            (T_FLUSH, None),
            (T_GET_ID, Some(true)),
        ]
        .into_iter()
        .enumerate()
        {
            let n = n as u64;
            let base = 0x4000 + n * 0x1000;
            let mut hdr = ty.to_le_bytes().to_vec();
            hdr.extend_from_slice(&[0; 4]);
            hdr.extend_from_slice(&2u64.to_le_bytes());
            mem.write(base, &hdr).unwrap();
            if ty == T_OUT {
                mem.write(base + 0x100, &[0x5a; 512]).unwrap();
            }
            let head = (n * 3) as u16;
            let status = base + 0x800;
            match data {
                Some(writable) => {
                    desc(&mem, u64::from(head), base, 16, next, head + 1);
                    desc(
                        &mem,
                        u64::from(head) + 1,
                        base + 0x100,
                        512,
                        next | if writable { write } else { 0 },
                        head + 2,
                    );
                    desc(&mem, u64::from(head) + 2, status, 1, write, 0);
                }
                None => {
                    desc(&mem, u64::from(head), base, 16, next, head + 2);
                    desc(&mem, u64::from(head) + 2, status, 1, write, 0);
                }
            }
            mem.write(status, &[0xff]).unwrap();
            mem.write(0x2004 + n * 2, &head.to_le_bytes()).unwrap();
            mem.write(0x2002, &((n + 1) as u16).to_le_bytes()).unwrap();
            status_of.push((ty, status, base + 0x100));
        }
        let (done, seen) = std::sync::mpsc::channel();
        let m = mem.clone();
        std::thread::spawn(move || {
            let _ = done.send(dev.notify(0, &mut q, &*m));
        });
        assert_eq!(
            seen.recv_timeout(Duration::from_secs(10)),
            Ok(true),
            "the four requests are answered within 10 s"
        );
        for (ty, status, buf) in status_of {
            let mut s = [0xffu8];
            mem.read(status, &mut s).unwrap();
            assert_eq!(s[0], 0, "request kind {ty} is answered done");
            let mut b = vec![0u8; 512];
            mem.read(buf, &mut b).unwrap();
            if ty == T_IN {
                assert_eq!(b, vec![0x5a; 512], "the read gives back what was written");
            }
            if ty == T_GET_ID {
                assert_eq!(&b[..11], b"hologram-hv");
            }
        }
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
                crate::virtio::blk::flush_status(&mut disk.lock().unwrap()),
                S_IOERR,
                "the device answers S_IOERR while the save fails"
            );
            assert_eq!(
                crate::virtio::blk::flush_status(&mut disk.lock().unwrap()),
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
        let new = vec![2u8; B];
        // A stop before the mark is in place still leaves the last save whole, and the journal
        // then puts back the write that reached the disk, so every cut now opens at the new block.
        let cuts = [
            (Cut::After(SaveStep::Write), &new),
            (Cut::After(SaveStep::Sync), &new),
            (Cut::After(SaveStep::List), &new),
            (Cut::After(SaveStep::Mark), &new),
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
            if let Some((off, _)) = p.store.locate(&kappa::digest(&[8u8; B])).unwrap() {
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

    /// Every file of a machine's folder but the disks' working files, with its bytes.
    fn saved_files(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap())
            .filter(|e| e.file_type().unwrap().is_file())
            .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
            .filter(|(name, _)| !name.starts_with("ov"))
            .map(|(name, path)| (name, std::fs::read(path).unwrap()))
            .collect();
        v.sort();
        v
    }

    // A disk saved by an engine from before the second form loses nothing under this one: every block it saved is read
    // back, it is saved again, and its mark keeps the first form, so that the older engine still opens it.
    #[test]
    fn a_first_form_disk_keeps_its_blocks_and_its_form() {
        let dir = folder("first-form");
        let mark = dir.join("mark");
        {
            let p = place(&dir);
            // The names and the mark as such an engine wrote them.
            let mut named = Vec::new();
            for (b, value) in [(2u64, 5u8), (6, 8), (9, 1)] {
                let d = kappa::digest(&[value; B]);
                let (off, _) = p.store.put_hashed(&d, &[value; B]).unwrap();
                named.push((b, d, off));
            }
            p.store.flush().unwrap();
            let list = list_bytes(&named);
            std::fs::write(dir.join(LIST), &list).unwrap();
            let mut old = b"HVMARK01".to_vec();
            old.extend_from_slice(&kappa::digest(&list));
            let check = kappa::digest(&old);
            old.extend_from_slice(&check);
            std::fs::write(&mark, &old).unwrap();
        }
        for again in [3u8, 4] {
            let p = place(&dir);
            let before = std::fs::read(&mark).unwrap();
            let mut d = reopened(&p, None).unwrap();
            assert_eq!(std::fs::read(&mark).unwrap(), before, "an open writes none");
            assert_eq!(d.block(), 4096);
            for (b, value) in [(2, 5u8), (6, 8), (9, 1)] {
                assert_eq!(block(&mut d, b).unwrap(), vec![value; B], "block {b}");
            }
            assert_eq!(block(&mut d, 3).unwrap(), image_block(3));
            write_block(&mut d, 7, again);
            assert_eq!(d.flush().unwrap(), 1);
            let after = std::fs::read(&mark).unwrap();
            assert_eq!((after.len(), &after[..8]), (72, &b"HVMARK01"[..]));
            assert_ne!(after, before, "it names the new list");
            assert_eq!(mark_image(&mark), None);
            drop((d, p));
            let p = place(&dir);
            assert_eq!(
                block(&mut reopened(&p, None).unwrap(), 7).unwrap(),
                vec![again; B]
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A new disk has a mark of the second form before Linux first runs; its bytes are the ones the policy crate's
    // README states, and every save copies the image and the block size unchanged.
    #[test]
    fn a_new_disk_names_its_image_and_its_block_size() {
        let dir = folder("second-form");
        let mark = dir.join("mark");
        let p = place(&dir);
        let mut d = reopened(&p, None).unwrap();
        let image = blake3_digest(&p.kappa).unwrap();
        let stated = |dir: &Path| {
            let mut m = b"HVMARK02".to_vec();
            m.extend_from_slice(&kappa::digest(&std::fs::read(dir.join(LIST)).unwrap()));
            m.extend_from_slice(&image);
            m.extend_from_slice(&4096u64.to_le_bytes());
            let check = kappa::digest(&m);
            m.extend_from_slice(&check);
            m
        };
        let first = std::fs::read(&mark).unwrap();
        assert_eq!((first.len(), &first), (112, &stated(&dir)));
        assert_eq!((mark_image(&mark), d.block()), (Some(image), 4096));
        for value in [1u8, 2] {
            write_block(&mut d, 4, value);
            assert_eq!(d.flush().unwrap(), 1);
            let saved = std::fs::read(&mark).unwrap();
            assert_eq!(saved, stated(&dir));
            assert_eq!(saved[40..80], first[40..80], "copied unchanged");
        }
        drop(d);
        let mut d = reopened(&p, None).unwrap();
        assert_eq!(block(&mut d, 4).unwrap(), vec![2u8; B]);
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // The disk of a system that starts from its own files says 512: its first mark records it, every open after that
    // reads it from there, and a sleep made with another size is refused.
    #[test]
    fn a_small_block_size_is_recorded_and_kept() {
        let dir = folder("small-blocks");
        let p = place(&dir);
        let mark = dir.join("mark");
        let open = |new_block| {
            KappaDisk::reopen(
                File::open(dir.join("img")).unwrap(),
                p.kappa,
                p.tree.clone(),
                p.kappa,
                empty_file(&dir.join("ov-small")),
                p.store.clone(),
                &mark,
                None,
                new_block,
            )
            .unwrap()
        };
        let mut d = open(512);
        assert_eq!(d.block(), 512);
        assert_eq!(std::fs::read(&mark).unwrap()[72..80], 512u64.to_le_bytes());
        write_block(&mut d, 4, 7);
        d.flush().unwrap();
        let named = d.sleep_names().unwrap().0;
        drop(d);
        // The mark's word stands, whatever a new disk would get.
        let d = open(4096);
        assert_eq!(d.block(), 512);
        drop(d);
        let slept = p.store.put("blake3", b"a sleep").unwrap();
        assert!(wake_check(&p.store, &slept, &mark, &named, false, 512).is_ok());
        for other in [0, 4096] {
            let e = wake_check(&p.store, &slept, &mark, &named, false, other);
            assert!(matches!(e, Err(DiskError::Refused(Refusal::Block))));
        }
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A disk never saved, opened again before anything was written, is that same new disk; and a stop while its first
    // mark was being written leaves a new disk, never a refusal.
    #[test]
    fn a_stop_around_the_first_mark_leaves_a_new_disk() {
        let dir = folder("first-mark");
        let p = place(&dir);
        drop(reopened(&p, None).unwrap());
        let whole = std::fs::read(dir.join("mark")).unwrap();
        drop(reopened(&p, None).unwrap());
        assert_eq!(std::fs::read(dir.join("mark")).unwrap(), whole);
        // Both files written, the mark not yet in its place.
        std::fs::rename(dir.join("mark"), dir.join(MARK_TMP)).unwrap();
        let mut d = reopened(&p, None).unwrap();
        assert_eq!(block(&mut d, 1).unwrap(), image_block(1));
        assert_eq!(std::fs::read(dir.join("mark")).unwrap(), whole);
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Only a start that passes over the last sleep brings an older disk to the second form, at its first save.
    #[test]
    fn a_start_without_the_sleep_writes_the_image_at_its_first_save() {
        let dir = saved_once("without");
        let mark = dir.join("mark");
        let before = std::fs::read(&mark).unwrap();
        assert_eq!(&before[..8], b"HVMARK01");
        let p = place(&dir);
        let mut d = reopened(&p, None).unwrap();
        d.start_without();
        assert_eq!(std::fs::read(&mark).unwrap(), before, "nothing before it");
        write_block(&mut d, 7, 9);
        d.flush().unwrap();
        assert_eq!(&std::fs::read(&mark).unwrap()[..8], b"HVMARK02");
        assert_eq!(mark_image(&mark), blake3_digest(&p.kappa).ok());
        drop(d);
        let mut d = reopened(&p, None).unwrap();
        for (b, value) in [(6, 8u8), (7, 9)] {
            assert_eq!(block(&mut d, b).unwrap(), vec![value; B]);
        }
        drop((d, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A mark this engine cannot use is refused by its own name, by an open and by a wake, and every file of the folder
    // stays as it was. One newer than this engine is `disk.newer` only while its check holds.
    #[test]
    fn a_mark_that_cannot_be_used_is_refused_and_nothing_changes() {
        let dir = saved_once("marks");
        let mark = dir.join("mark");
        let p = place(&dir);
        let slept = p.store.put("blake3", b"a sleep").unwrap();
        let named: Names = vec![(6, kappa::digest(&[8u8; B]))];
        let list = kappa::digest(&std::fs::read(dir.join(LIST)).unwrap());
        let image = blake3_digest(&p.kappa).unwrap();
        let newer = checked([&b"HVMARK03"[..], &[7u8; 200]].concat());
        let mut damaged = newer.clone();
        damaged[20] ^= 1;
        let mut second = mark_bytes_2(&list, &image, 4096);
        second[75] ^= 1;
        let long = checked([&b"HVMARK02"[..], &[7u8; 200]].concat());
        for (what, bytes, name) in [
            ("a newer mark", newer, "disk.newer"),
            ("a newer mark, damaged", damaged, "disk.mark"),
            ("a second form, damaged", second, "disk.mark"),
            ("a second form too long", long, "disk.mark"),
            ("no version", checked(vec![7u8; 80]), "disk.mark"),
            ("nothing", Vec::new(), "disk.mark"),
            (
                "a size no disk has",
                mark_bytes_2(&list, &image, 1024),
                "disk.mark",
            ),
            (
                "another image",
                mark_bytes_2(&list, &[9; 32], 4096),
                "sleep.image",
            ),
        ] {
            std::fs::write(&mark, &bytes).unwrap();
            let before = saved_files(&dir);
            let e = reopened(&p, None).err().expect(what);
            assert_eq!(crate::machine::MachineError::from(e).code(), name, "{what}");
            assert_eq!(saved_files(&dir), before, "{what}: a file was changed");
            if name != "sleep.image" {
                let e = wake_check(&p.store, &slept, &mark, &named, false, 4096).expect_err(what);
                assert_eq!(crate::machine::MachineError::from(e).code(), name, "{what}");
            }
        }
        // 512 bytes is a size a disk may have; a sleep, which names none, was made with 4,096 and does not fit it.
        std::fs::write(&mark, mark_bytes_2(&list, &image, 512)).unwrap();
        assert_eq!(reopened(&p, None).unwrap().block(), 512);
        assert!(matches!(
            wake_check(&p.store, &slept, &mark, &named, false, 4096),
            Err(DiskError::Refused(Refusal::Block))
        ));
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 9, engine half. HCI-117: a saved piece that is gone is refused as disk.missing.
    #[test]
    fn a_missing_piece_is_refused_by_name() {
        let dir = saved_once("t9");
        {
            let p = place(&dir);
            if let Some((off, _)) = p.store.locate(&kappa::digest(&[8u8; B])).unwrap() {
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

    // 9, the page's half, moved to the engine: a disk refusal reaches the page under its own
    // name.
    #[test]
    fn a_disk_refusal_is_named_on_the_page() {
        for r in [
            Refusal::Missing,
            Refusal::Unsaved,
            Refusal::Mark,
            Refusal::Wake,
            Refusal::SleepImage,
            Refusal::SleepLost,
            Refusal::SleepPart,
            Refusal::SleepStopped,
            Refusal::SleepRead,
            Refusal::Block,
            Refusal::Newer,
        ] {
            let e = crate::machine::MachineError::from(DiskError::Refused(r));
            assert_eq!(e.code(), refusal_name(r as u8));
            // From 11 on a refusal's own number is the one `hvSay` knows it by; a part of a sleep has one name and one
            // number, whether Linux ran or not.
            let number = match r {
                Refusal::Missing => 8,
                Refusal::Mark => 9,
                Refusal::Unsaved => 10,
                Refusal::Wake => 0,
                Refusal::SleepStopped => 13,
                r => r as u64,
            };
            assert_eq!(e.number(), number, "{r:?}");
        }
    }

    // 10. HCI-123: a sleep made over an older disk state is refused as disk.wake, by the blocks the sleep names and
    // those the disk's list names. That kvm and whp ask before a wake is `open_disk`'s, checked by the closing run on a
    // real machine, not by this test.
    #[test]
    fn an_older_sleep_is_not_woken_over_a_newer_disk() {
        let dir = folder("t10");
        let p = place(&dir);
        let mark = dir.join("mark");
        let k = p.store.put("blake3", b"a sleep").unwrap();
        p.store.write_locator(&k, &[], &[]).unwrap();
        let (older, newer): (Names, Names) = (
            vec![(3, [1; 32]), (9, [2; 32])],
            vec![(3, [1; 32]), (9, [4; 32])],
        );
        let saved = |n: &Names| {
            let l = list_bytes(&n.iter().map(|n| (n.0, n.1, 0)).collect::<Vec<Entry>>());
            std::fs::write(dir.join(LIST), &l).unwrap();
            std::fs::write(&mark, mark_bytes(&kappa::digest(&l))).unwrap();
        };
        saved(&older);
        assert!(
            wake_check(&p.store, &k, &mark, &older, false, 4096).is_ok(),
            "the sleep of the last save wakes"
        );
        for now in [
            &newer,
            &vec![(3, [1; 32])],
            &vec![(3, [1; 32]), (9, [2; 32]), (11, [5; 32])],
            &vec![(3, [1; 32]), (10, [2; 32])],
            &vec![],
        ] {
            saved(now);
            let e = wake_check(&p.store, &k, &mark, &older, false, 4096);
            assert!(
                matches!(e, Err(DiskError::Refused(Refusal::Wake))),
                "{now:?}: {e:?}"
            );
        }
        drop(p);
        let _ = std::fs::remove_dir_all(&dir);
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
        assert_eq!(block(&mut d, 20).unwrap(), image_block(20));
        assert_eq!(
            d.flush().unwrap(),
            0,
            "a block copied in from the image is never saved as new"
        );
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
                s.locate(&kappa::digest(&second)).unwrap().is_some(),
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
            if let Some((off, _)) = p.store.locate(&kappa::digest(&first)).unwrap() {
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
                helper: true,
                block: 4096,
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
            vec![6u8; B],
            "a store never slept still opens at the journalled write"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 16b. A last sleep made over another image is refused by name, never laid over this one.
    #[test]
    fn a_last_sleep_of_another_image_is_refused() {
        let dir = folder("t17");
        let slept = {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 7, 6);
            let (names, offsets, _) = d.sleep_names().unwrap();
            let other = address_bytes(b"another image");
            let man = kappa::Manifest {
                helper: true,
                block: 4096,
                mem_bytes: 0,
                vcpus: 1,
                backend: b"test".to_vec(),
                machine: Vec::new(),
                devices: Vec::new(),
                disk_base: other,
                disk_tree: other,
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
        assert!(
            matches!(
                reopened(&p, Some(&slept)),
                Err(DiskError::Refused(Refusal::Wake))
            ),
            "a sleep of another image is refused as disk.wake"
        );
        drop(p);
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

    // HCI-121: a save stopped between its list and its mark leaves the last saved state, even
    // twice in a row (the open after the first stop puts the folder back, so the second cannot
    // write over the only list the mark names); on a first save, the state before it.
    // A save that fails after its list moved in, while the disk runs on, then a save stopped at
    // the same place: the open after gives the last save that was whole.
    #[test]
    fn a_save_failed_after_its_list_then_stopped_keeps_the_last_save() {
        let dir = folder("tfl");
        {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 5, 1);
            d.flush().unwrap();
            write_block(&mut d, 5, 2);
            d.stop_after(SaveStep::ListIn);
            assert!(d.flush().is_err(), "the mark is not put in place");
            write_block(&mut d, 5, 3);
            d.stop_after(SaveStep::ListIn);
            assert!(d.flush().is_err());
        }
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 5).unwrap(),
            vec![3u8; B],
            "the journal keeps the last write that reached the disk"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_save_stopped_between_list_and_mark_keeps_the_last_save() {
        let dir = folder("tlm");
        {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 5, 1);
            d.flush().unwrap();
            write_block(&mut d, 5, 2);
            d.stop_after(SaveStep::ListIn);
            assert!(d.flush().is_err());
        }
        {
            let p = place(&dir);
            let mut e = reopened(&p, None).unwrap();
            assert_eq!(
                block(&mut e, 5).unwrap(),
                vec![2u8; B],
                "one stop: the journal keeps the write"
            );
            write_block(&mut e, 5, 3);
            e.stop_after(SaveStep::ListIn);
            assert!(e.flush().is_err());
        }
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 5).unwrap(),
            vec![3u8; B],
            "two stops in a row: the journal keeps the last write"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);

        let dir = folder("tlm1");
        {
            let p = place(&dir);
            let mut d = fresh(&p);
            write_block(&mut d, 5, 1);
            d.stop_after(SaveStep::ListIn);
            assert!(d.flush().is_err());
        }
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(
            block(&mut e, 5).unwrap(),
            vec![1u8; B],
            "a first save stopped there: the journal keeps the write"
        );
        drop((e, p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // HCI-123: a disk with neither mark nor list. A sleep that recorded a mark, or whose own record of it cannot be
    // read, is refused as disk.mark: a saved state was removed. One that recorded none, or has no locator, wakes
    // whatever it names. A mark whose list is gone, or a list whose mark is, is disk.mark whatever the sleep recorded.
    #[test]
    fn a_wake_is_checked_against_the_mark() {
        let dir = folder("twk");
        let p = place(&dir);
        let mark = dir.join("mark");
        let names: Names = vec![(3, [1; 32])];
        let none: Names = Vec::new();
        let refused =
            |k: &KappaLabel71, n: &Names| match wake_check(&p.store, k, &mark, n, false, 4096) {
                Ok(()) => "",
                Err(DiskError::Refused(r)) => refusal_name(r as u8),
                Err(e) => panic!("{e:?}"),
            };
        let sleep = |label: &[u8]| {
            let k = p.store.put("blake3", label).unwrap();
            p.store.write_locator(&k, &[], &[]).unwrap();
            k
        };
        let (unmarked, marked) = (sleep(b"recorded no mark"), sleep(b"recorded a mark"));
        p.store
            .mark_locator(&marked, &hologram_space::kappa::address_bytes(b"a mark"))
            .unwrap();
        let elsewhere = p.store.put("blake3", b"has no locator").unwrap();
        for k in [&unmarked, &elsewhere] {
            assert_eq!(
                refused(k, &none),
                "",
                "never saved, and nothing in the sleep"
            );
        }
        // Never saved in this folder: woken whatever the sleep names, as after a sleep with no save.
        assert_eq!(refused(&unmarked, &names), "");
        assert!(matches!(
            wake_check(&p.store, &unmarked, &mark, &names, true, 4096),
            Err(DiskError::OtherImage)
        ));
        assert_eq!(refused(&marked, &none), "disk.mark");
        assert_eq!(refused(&marked, &names), "disk.mark");
        let damaged = sleep(b"its locator cannot be read");
        std::fs::write(
            p.dir
                .join("store")
                .join("loc")
                .join(damaged.as_str().replacen(":", "-", 1)),
            b"cut",
        )
        .unwrap();
        assert_eq!(refused(&damaged, &none), "disk.mark");
        let l = list_bytes(&[(3, [1; 32], 0)]);
        std::fs::write(dir.join(LIST), &l).unwrap();
        for k in [&unmarked, &marked, &damaged, &elsewhere] {
            assert_eq!(refused(k, &names), "disk.mark", "a list without its mark");
        }
        // Over a disk that has both, the blocks decide, whatever the sleep recorded.
        std::fs::write(&mark, mark_bytes(&kappa::digest(&l))).unwrap();
        for k in [&unmarked, &marked, &damaged, &elsewhere] {
            assert_eq!(refused(k, &names), "");
            assert_eq!(refused(k, &none), "disk.wake");
        }
        // The mark is whole and its list is gone; then the list is there and cannot be read (a folder in its place).
        std::fs::remove_file(dir.join(LIST)).unwrap();
        assert_eq!(refused(&marked, &names), "disk.mark");
        std::fs::create_dir(dir.join(LIST)).unwrap();
        assert!(matches!(
            wake_check(&p.store, &marked, &mark, &names, false, 4096),
            Err(DiskError::Io(_))
        ));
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

    /// Disk-layer stand-in for a guest that writes numbered records, some synced and some not.
    /// `/dev/kvm` is not required: this is the host disk, not a running Linux.
    ///
    /// The child does nothing unless `HV_KILL_DIR` names a folder.
    #[test]
    fn child_writes_numbered_records() {
        let Some(dir) = std::env::var_os("HV_KILL_DIR") else {
            return;
        };
        let dir = PathBuf::from(dir);
        let kill_after: usize = std::env::var("HV_KILL_AFTER")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let p = place(&dir);
        let mut d = fresh(&p);
        for n in 1..=kill_after {
            write_block(&mut d, 10 + n, n as u8);
            let synced = n % 2 == 0;
            if synced {
                d.flush().unwrap();
            }
            println!(
                "hv-record {n} {}",
                if synced { "synced" } else { "unsynced" }
            );
            std::io::stdout().flush().unwrap();
        }
        println!("hv-child-ready {kill_after}");
        std::io::stdout().flush().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    /// Run the numbered-record child, wait until it has written `kill_after` records, SIGKILL it.
    fn kill_after_records(dir: &Path, kill_after: usize) {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "disk::tests::child_writes_numbered_records",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("HV_KILL_DIR", dir)
        .env("HV_KILL_AFTER", kill_after.to_string())
        .stdout(std::process::Stdio::piped());
        let mut child = cmd.spawn().unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::BufRead::lines(std::io::BufReader::new(out)) {
                if line.is_ok_and(|l| l.contains("hv-child-ready")) {
                    let _ = tx.send(());
                    return;
                }
            }
        });
        let told = rx.recv_timeout(Duration::from_secs(60)).is_ok();
        // On Unix this is SIGKILL: the child cannot flush or unlink on the way out.
        let _ = child.kill();
        let _ = child.wait();
        assert!(told, "the child did not finish its writes within 60 s");
    }

    /// A kill of the host process: synced records always survive; unsynced records that reached
    /// the disk must also survive; the last save stays consistent. Today unsynced records are lost
    /// because the overlay is unlinked and only a flush names blocks.
    #[test]
    fn numbered_records_survive_sigkill_at_varied_points() {
        let cuts = [1usize, 2, 3, 5, 7, 8];
        let mut unsynced_lost = Vec::new();
        for kill_after in cuts {
            let dir = folder(&format!("kill-{kill_after}"));
            kill_after_records(&dir, kill_after);
            let p = place(&dir);
            let mut e = reopened(&p, None).expect("the last save is consistent after SIGKILL");
            let mut survived = Vec::new();
            let mut lost = Vec::new();
            for n in 1..=kill_after {
                let got = block(&mut e, 10 + n).unwrap();
                let want = vec![n as u8; B];
                if got == want {
                    survived.push(n);
                } else {
                    lost.push(n);
                    assert_eq!(
                        got,
                        image_block(10 + n),
                        "record {n} after kill at {kill_after} is neither the write nor the image"
                    );
                }
                if n % 2 == 0 {
                    assert_eq!(
                        got, want,
                        "synced record {n} must survive SIGKILL at {kill_after}"
                    );
                }
            }
            println!(
                "kill_after={kill_after} survived={survived:?} lost={lost:?} (disk layer, no KVM)"
            );
            for n in 1..=kill_after {
                if n % 2 == 1 && !survived.contains(&n) {
                    unsynced_lost.push((kill_after, n));
                }
            }
            drop((e, p));
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(
            unsynced_lost.is_empty(),
            "unsynced records that reached the disk must survive host SIGKILL; lost={unsynced_lost:?}"
        );
    }

    /// Disk-layer cost. Runs only when `HV_DISK_COST` is set. No KVM.
    #[test]
    fn disk_layer_cost() {
        if std::env::var_os("HV_DISK_COST").is_none() {
            return;
        }
        let run: u32 = std::env::var("HV_DISK_COST_RUN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        let dir = std::env::temp_dir().join(format!("hv-disk-cost-{}-{run}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img_len = (256 << 20) + 4096;
        {
            let mut f = File::create(dir.join("img")).unwrap();
            let chunk = vec![0x5au8; 1 << 20];
            let mut left = img_len;
            while left > 0 {
                let n = left.min(chunk.len());
                f.write_all(&chunk[..n]).unwrap();
                left -= n;
            }
        }
        let img = std::fs::read(dir.join("img")).unwrap();
        let tree = PieceTree::from_bytes(&img);
        let kappa = address_bytes(&img);
        let store = Arc::new(PackStore::open(dir.join("store")).unwrap());
        let mut d = KappaDisk::new(
            File::open(dir.join("img")).unwrap(),
            kappa,
            tree,
            kappa,
            empty_file(&dir.join("ov")),
            &Vec::new(),
            None,
            store,
            Some(&dir.join("mark")),
        )
        .unwrap();

        let rss_kb = || {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmRSS:"))
                        .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
                })
                .unwrap_or(0)
        };
        let cpu_ticks = || {
            std::fs::read_to_string("/proc/self/stat")
                .ok()
                .and_then(|s| {
                    let rest = s.rsplit(')').next()?;
                    let f: Vec<&str> = rest.split_whitespace().collect();
                    let utime: u64 = f.get(11)?.parse().ok()?;
                    let stime: u64 = f.get(12)?.parse().ok()?;
                    Some(utime + stime)
                })
                .unwrap_or(0)
        };

        let t0 = std::time::Instant::now();
        let chunk = vec![0xa5u8; 1 << 20];
        for i in 0..256u64 {
            d.write(i << 20, &chunk).unwrap();
        }
        d.flush().unwrap();
        let seq_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let mut seed = 0x9e37_79b9_u64.wrapping_add(u64::from(run));
        let blocks = (img_len as u64 / BLOCK) - 1;
        for _ in 0..4096 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = seed % blocks;
            d.write(b * BLOCK, &[0x3c; B]).unwrap();
        }
        d.flush().unwrap();
        let rand_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let rss_before = rss_kb();
        let cpu_before = cpu_ticks();
        std::thread::sleep(Duration::from_secs(2));
        let rss_after = rss_kb();
        let cpu_after = cpu_ticks();
        println!(
            "cost run={run} seq256_ms={seq_ms:.1} rand4k_ms={rand_ms:.1} idle_rss_kb={rss_after} idle_rss_delta_kb={} idle_cpu_ticks={}",
            rss_after as i64 - rss_before as i64,
            cpu_after.saturating_sub(cpu_before)
        );
        drop(d);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Split of the journalled write path. Runs only when `HV_DISK_PROFILE` is set.
    #[test]
    fn disk_layer_profile() {
        if std::env::var_os("HV_DISK_PROFILE").is_none() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("hv-disk-profile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img_len = (256 << 20) + 4096;
        {
            let mut f = File::create(dir.join("img")).unwrap();
            let chunk = vec![0x5au8; 1 << 20];
            let mut left = img_len;
            while left > 0 {
                let n = left.min(chunk.len());
                f.write_all(&chunk[..n]).unwrap();
                left -= n;
            }
        }
        let img = std::fs::read(dir.join("img")).unwrap();
        let tree = PieceTree::from_bytes(&img);
        let kappa = address_bytes(&img);
        let open = |mark: Option<&Path>, ov: &str, store: Arc<PackStore>| {
            KappaDisk::new(
                File::open(dir.join("img")).unwrap(),
                kappa,
                tree.clone(),
                kappa,
                empty_file(&dir.join(ov)),
                &Vec::new(),
                None,
                store,
                mark,
            )
            .unwrap()
        };
        let chunk = vec![0xa5u8; 1 << 20];

        // No mark: overlay write and block digest only, the path before the journal.
        let store = Arc::new(PackStore::open(dir.join("store-plain")).unwrap());
        let mut plain = open(None, "ov-plain", store);
        let t = std::time::Instant::now();
        for i in 0..256u64 {
            plain.write(i << 20, &chunk).unwrap();
        }
        plain.flush().unwrap();
        let plain_write_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = std::time::Instant::now();
        let mut seed = 0x9e37_79b9_u64;
        let blocks = (img_len as u64 / BLOCK) - 1;
        for _ in 0..4096 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = seed % blocks;
            plain.write(b * BLOCK, &[0x3c; 4096]).unwrap();
        }
        plain.flush().unwrap();
        let plain_rand_ms = t.elapsed().as_secs_f64() * 1000.0;
        drop(plain);

        let store = Arc::new(PackStore::open(dir.join("store-j")).unwrap());
        let mark = dir.join("mark");
        let mut d = open(Some(&mark), "ov-j", store);
        let t = std::time::Instant::now();
        for i in 0..256u64 {
            d.write(i << 20, &chunk).unwrap();
        }
        let journal_write_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = std::time::Instant::now();
        d.flush().unwrap();
        let flush_ms = t.elapsed().as_secs_f64() * 1000.0;
        let journal_len = std::fs::metadata(dir.join("journal"))
            .map(|m| m.len())
            .unwrap_or(0);
        drop(d);

        // Replay cost: write 256 MiB without flush, drop, reopen. Own folder so its journal
        // is not the one the flush above already truncated.
        let rdir = dir.join("replay");
        std::fs::create_dir_all(&rdir).unwrap();
        let store = Arc::new(PackStore::open(rdir.join("store")).unwrap());
        let mark_r = rdir.join("mark");
        {
            let mut d = KappaDisk::new(
                File::open(dir.join("img")).unwrap(),
                kappa,
                tree.clone(),
                kappa,
                empty_file(&rdir.join("ov")),
                &Vec::new(),
                None,
                store.clone(),
                Some(&mark_r),
            )
            .unwrap();
            for i in 0..256u64 {
                d.write(i << 20, &chunk).unwrap();
            }
        }
        let journal_r = std::fs::metadata(rdir.join("journal"))
            .map(|m| m.len())
            .unwrap_or(0);
        let t = std::time::Instant::now();
        let d = KappaDisk::reopen(
            File::open(dir.join("img")).unwrap(),
            kappa,
            tree,
            kappa,
            empty_file(&rdir.join("ov2")),
            store,
            &mark_r,
            None,
            4096,
        )
        .unwrap();
        let replay_ms = t.elapsed().as_secs_f64() * 1000.0;
        drop(d);
        println!(
            "profile plain_seq_ms={plain_write_ms:.1} plain_rand_ms={plain_rand_ms:.1} journal_write_ms={journal_write_ms:.1} flush_ms={flush_ms:.1} journal_after_flush={journal_len} journal_before_replay={journal_r} replay_256mib_ms={replay_ms:.1}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn journal_path(dir: &Path) -> PathBuf {
        dir.join("journal")
    }

    /// A torn last record is not applied; earlier whole records are. Replay then cuts the tear
    /// so a later write is not hidden behind it.
    #[test]
    fn a_torn_journal_record_is_not_applied() {
        let dir = folder("torn");
        let p = place(&dir);
        {
            let mut d = fresh(&p);
            write_block(&mut d, 10, 1);
            write_block(&mut d, 11, 2);
            write_block(&mut d, 12, 3);
        }
        let path = journal_path(&dir);
        let len = std::fs::metadata(&path).unwrap().len();
        // Cut inside the last record (header 8 + two whole records, then a few bytes of the third).
        let rec = 12 + B as u64 + 32;
        let cut = 8 + 2 * rec + 10;
        assert!(cut < len);
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(cut)
            .unwrap();
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(block(&mut e, 10).unwrap(), vec![1; B]);
        assert_eq!(block(&mut e, 11).unwrap(), vec![2; B]);
        assert_eq!(block(&mut e, 12).unwrap(), image_block(12));
        write_block(&mut e, 13, 4);
        drop(e);
        let mut f = reopened(&p, None).unwrap();
        assert_eq!(block(&mut f, 10).unwrap(), vec![1; B]);
        assert_eq!(block(&mut f, 13).unwrap(), vec![4; B]);
        assert_eq!(block(&mut f, 12).unwrap(), image_block(12));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A bit-flipped record stops replay: that record and every later one stay unapplied.
    #[test]
    fn a_bit_flipped_journal_record_stops_replay() {
        let dir = folder("flip");
        let p = place(&dir);
        {
            let mut d = fresh(&p);
            write_block(&mut d, 10, 1);
            write_block(&mut d, 11, 2);
            write_block(&mut d, 12, 3);
        }
        let path = journal_path(&dir);
        let rec = 12 + B as u64 + 32;
        // Flip a payload byte of the second record.
        change_byte(&path, 8 + rec + 20);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(block(&mut e, 10).unwrap(), vec![1; B]);
        assert_eq!(block(&mut e, 11).unwrap(), image_block(11));
        assert_eq!(block(&mut e, 12).unwrap(), image_block(12));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Child: reopen a disk whose journal is large, so the parent can kill during replay.
    #[test]
    fn child_replays_journal() {
        let Some(dir) = std::env::var_os("HV_REPLAY_DIR") else {
            return;
        };
        let dir = PathBuf::from(dir);
        println!("hv-replay-start");
        std::io::stdout().flush().unwrap();
        let p = place(&dir);
        let _d = reopened(&p, None).expect("replay");
        println!("hv-replay-done");
        std::io::stdout().flush().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    /// A kill during replay leaves the last save and the journal; the next start finishes replay.
    #[test]
    fn a_kill_during_replay_still_recovers() {
        let dir = folder("replay-kill");
        let p = place(&dir);
        {
            let mut d = fresh(&p);
            for n in 1..=64 {
                write_block(&mut d, 20 + n, n as u8);
            }
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "disk::tests::child_replays_journal",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("HV_REPLAY_DIR", &dir)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::BufRead::lines(std::io::BufReader::new(out)) {
                if line.is_ok_and(|l| l.contains("hv-replay-start")) {
                    let _ = tx.send(());
                    return;
                }
            }
        });
        let _ = rx.recv_timeout(Duration::from_secs(30));
        // Kill as soon as replay has begun; if it already finished, the next open still holds.
        let _ = child.kill();
        let _ = child.wait();
        let mut e = reopened(&p, None).expect("a start after a kill during replay");
        for n in 1..=64 {
            assert_eq!(
                block(&mut e, 20 + n).unwrap(),
                vec![n as u8; B],
                "record {n}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Child: write, flush, then hold after the save and before the journal is cut.
    #[test]
    fn child_holds_after_save() {
        let Some(dir) = std::env::var_os("HV_HOLD_DIR") else {
            return;
        };
        let dir = PathBuf::from(dir);
        let p = place(&dir);
        let mut d = fresh(&p);
        write_block(&mut d, 10, 7);
        write_block(&mut d, 11, 8);
        d.flush().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    /// A kill between the save and the journal being cleared: the save is already on disk, and
    /// replaying the leftover journal names the same blocks.
    #[test]
    fn a_kill_between_save_and_journal_clear_keeps_the_save() {
        let dir = folder("save-hold");
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "disk::tests::child_holds_after_save",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("HV_HOLD_DIR", &dir)
            .env("HV_HOLD_AFTER_SAVE", "1")
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::BufRead::lines(std::io::BufReader::new(out)) {
                if line.is_ok_and(|l| l.contains("hv-saved")) {
                    let _ = tx.send(());
                    return;
                }
            }
        });
        let told = rx.recv_timeout(Duration::from_secs(60)).is_ok();
        let _ = child.kill();
        let _ = child.wait();
        assert!(told, "the child did not reach the save within 60 s");
        let journal_len = std::fs::metadata(journal_path(&dir)).unwrap().len();
        assert!(
            journal_len > 8,
            "the journal should still hold records when killed before it is cleared"
        );
        let p = place(&dir);
        let mut e = reopened(&p, None).expect("the save is consistent");
        assert_eq!(block(&mut e, 10).unwrap(), vec![7; B]);
        assert_eq!(block(&mut e, 11).unwrap(), vec![8; B]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// When the journal cannot grow, the write is refused and earlier records still replay.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_full_journal_refuses_the_write() {
        let dir = std::env::temp_dir().join(format!("hv-disk-full-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // A short image so the overlay stays under the file-size cap; the journal is then the
        // file that fills. bash `ulimit -f` is in 1024-byte units. SIGXFSZ is ignored so the
        // write returns an error.
        let img: Vec<u8> = (0..(8 * B)).map(|i| (i % 251) as u8).collect();
        std::fs::write(dir.join("img"), &img).unwrap();
        let cap_kib = (img.len() as u64).div_ceil(1024) + 24;
        let exe = std::env::current_exe().unwrap();
        let script = format!(
            "trap '' XFSZ; ulimit -f {cap_kib}; exec \"$0\" --exact disk::tests::child_fills_until_journal_full --nocapture --test-threads=1"
        );
        let child = std::process::Command::new("bash")
            .arg("-c")
            .arg(&script)
            .arg(&exe)
            .env("HV_FULL_DIR", &dir)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "the full-journal child failed: {}\n{}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let p = place(&dir);
        let mut e = reopened(&p, None).unwrap();
        assert_eq!(block(&mut e, 1).unwrap(), vec![1; B]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Child for [`a_full_journal_refuses_the_write`]: write until the journal cannot grow, and
    /// leave the first record in place.
    #[cfg(target_os = "linux")]
    #[test]
    fn child_fills_until_journal_full() {
        let Some(dir) = std::env::var_os("HV_FULL_DIR") else {
            return;
        };
        let dir = PathBuf::from(dir);
        let p = place(&dir);
        let mut d = KappaDisk::new(
            File::open(p.dir.join("img")).unwrap(),
            p.kappa,
            p.tree.clone(),
            p.kappa,
            empty_file(&p.dir.join("ov")),
            &Vec::new(),
            None,
            p.store.clone(),
            Some(&p.dir.join("mark")),
        )
        .unwrap();
        write_block(&mut d, 1, 1);
        let mut refused = false;
        for n in 2..32 {
            if d.write((2 * B) as u64, &[n as u8; B]).is_err() {
                refused = true;
                break;
            }
        }
        assert!(refused, "a capped journal should refuse a later write");
        drop(d);
    }

    /// A guest virtio-blk write is often 512 bytes, not a whole 4 KiB block.
    #[test]
    fn a_512_byte_write_on_a_folder_disk_survives_reopen() {
        let dir = folder("w512");
        let p = place(&dir);
        {
            let mut d = fresh(&p);
            let mut sector = image_block(0);
            sector[..512].fill(0x5a);
            d.write(0, &sector[..512]).unwrap();
            let mut got = vec![0u8; 512];
            d.read(0, &mut got).unwrap();
            assert_eq!(got, vec![0x5a; 512]);
            d.flush().unwrap();
        }
        let mut e = reopened(&p, None).unwrap();
        let mut got = vec![0u8; 512];
        e.read(0, &mut got).unwrap();
        assert_eq!(got, vec![0x5a; 512]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
