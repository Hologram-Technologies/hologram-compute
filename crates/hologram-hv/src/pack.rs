//! A [`KappaStore`] for many small pieces: one append-only pack file and an index.
//!
//! A machine's sleep names tens of thousands of 4 KiB pages; one file per piece (the
//! [`hologram_store::file`] layout) would cost a create, an fsync and a rename each. Here a put
//! is an append to the pack (a 36-byte header — the BLAKE3 digest and the length — then the
//! bytes), a get is one positioned read, [`PackStore::sync`] makes the puts so far durable with
//! one fsync (a guest's flush), and [`PackStore::flush`] does that and writes the index (a sleep,
//! an import, and a stop that put something). A pack that ends after its index (saves since it,
//! or a crash) is recovered by scanning the tail on open, re-hashing every record found there.
//!
//! The index of every piece is loaded only when something asks for a piece by its name alone. A
//! woken machine never does: the sleep that named its pages also wrote a **locator**, the pack
//! offset of every name in manifest order ([`PackStore::write_locator`]), and the pager reads each
//! page at its offset and checks it against its name. The locator is a cache of this pack, not
//! part of the machine's identity; without it a wake falls back to the index. So the monitor's
//! memory does not grow with the store.
//!
//! Only the BLAKE3 σ-axis is stored, as in the other native stores.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use hologram_space::piece::{blake3_digest, blake3_kappa};
use hologram_space::{Bytes, KappaLabel71, KappaStore, StoreError};

use crate::policy::{self, After, Record};

const HEADER: u64 = 36;
const INDEX_MAGIC: &[u8; 8] = b"HVPACK01";

type Index = HashMap<[u8; 32], (u64, u32)>;

fn io_err(e: &io::Error) -> StoreError {
    match e.kind() {
        io::ErrorKind::StorageFull => StoreError::QuotaExceeded,
        _ => StoreError::BackendFailure("pack"),
    }
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, buf, at)
}

#[cfg(windows)]
fn read_at(f: &File, mut buf: &mut [u8], mut at: u64) -> io::Result<()> {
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

/// What a read of a named piece found, in the words `hvReadCode` takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Found {
    /// Its bytes, and they are its name's.
    Whole = 0,
    /// Not held any more, or not what its name says.
    Gone = 1,
    /// The computer could not read it now; it may be there.
    NotNow = 2,
}

/// The pack store (see the module).
pub struct PackStore {
    dir: PathBuf,
    pack: File,
    append: Mutex<(File, u64)>,
    index: RwLock<Option<Index>>,
    /// Pieces appended since open, kept so a later index load cannot miss them.
    recent: Mutex<Vec<([u8; 32], u64, u32)>>,
    pins: Mutex<HashSet<[u8; 32]>>,
    written: AtomicU64,
    read: AtomicU64,
    /// The end of the pack's last whole record this store knows, set only with `append` held; read
    /// without it, so loading the index never waits on a put (one lock order: `append`, then
    /// `index`).
    end: AtomicU64,
    /// The writer lock's file, once this store has taken it (at its first put); dropped with it.
    writer: Mutex<Option<File>>,
    /// What is known to be on the disk: the pack before this end. It starts at the index's end at
    /// the open (the index is written only after a sync), and moves only for the writer: once it
    /// has written the records past it again and synced them ([`PackStore::take_writer`]), and
    /// with each good sync after that. A store that isn't the writer syncs too, but learns nothing
    /// from it: an earlier store's failed sync may have lost records past this end. That bytes past
    /// it read back well shows nothing: after a failed sync a system may still read lost bytes back
    /// from its memory.
    synced: AtomicU64,
    /// Set by a failed sync: every later put, sync and flush refuses (see
    /// [`PackStore::sync_held`]).
    broken: AtomicBool,
    /// Test builds: how many of the next syncs fail, and how many records were written again.
    #[cfg(test)]
    fail_syncs: AtomicU64,
    #[cfg(test)]
    rewritten: AtomicU64,
}

/// What a store refuses with once a sync of its pack has failed.
const BROKEN: &str = "the store's last sync failed: nothing more is saved until every machine using this store is stopped and started again";

#[cfg(unix)]
fn write_at(f: &File, buf: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(f, buf, at)
}

#[cfg(windows)]
fn write_at(f: &File, mut buf: &[u8], mut at: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(f, buf, at)?;
        if n == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        buf = &buf[n..];
        at += n as u64;
    }
    Ok(())
}

/// The store's writer lock (the system's own, on `writer` beside the pack), or `None` when another
/// program holds it. It is released when its file closes, also when the program is killed.
fn writer_lock(dir: &Path) -> io::Result<Option<File>> {
    let f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join("writer"))?;
    match f.try_lock() {
        Ok(()) => Ok(Some(f)),
        Err(fs::TryLockError::WouldBlock) => Ok(None),
        Err(fs::TryLockError::Error(e)) => Err(e),
    }
}

/// A sleep cut short left a torn last record (`hvRecord`'s tail, never after damage). Its bytes
/// are kept aside under their own κ and read back before the pack is set to end before them, so
/// the next append starts on a record boundary and nothing is lost; if the aside cannot be
/// written and read back, nothing is cut. (On Windows an append-only handle cannot truncate, so a
/// write handle does it.) Called only with the writer lock held.
fn cut_tail(dir: &Path, path: &Path, good: u64, end: u64) -> io::Result<()> {
    keep_aside(dir, path, good, end)?;
    OpenOptions::new().write(true).open(path)?.set_len(good)
}

/// Keep the pack's bytes from `from` to `end` aside, in `aside-<κ>` beside it, written and read
/// back equal before anything is cut. An aside already there under that name holds the same bytes.
fn keep_aside(dir: &Path, pack_path: &Path, from: u64, end: u64) -> io::Result<()> {
    // A tail is cut only when it is at most `TAIL_MAX` (`nothing_follows`), so this read is small.
    let mut f = File::open(pack_path)?;
    io::Seek::seek(&mut f, io::SeekFrom::Start(from))?;
    let mut bytes = Vec::with_capacity((end - from) as usize);
    (&mut f).take(end - from).read_to_end(&mut bytes)?;
    let name = dir.join(format!("aside-{}", blake3::hash(&bytes).to_hex()));
    // Written and made durable through one handle that may write (Windows flushes only such a
    // handle), then read back; on Unix the folder too, so the name is kept with the bytes.
    {
        let mut w = File::create(&name)?;
        w.write_all(&bytes)?;
        w.sync_all()?;
    }
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    if fs::read(&name)? != bytes {
        return Err(io::Error::other("the torn tail could not be kept aside"));
    }
    Ok(())
}

/// The most a torn tail may hold for it to be cut: beyond this the pack is refused untouched, and
/// the tail is never read whole into memory.
const TAIL_MAX: u64 = 1 << 20;

/// Whether the bytes from `at` to `end` hold no whole record that is its name, starting after
/// `at`: the evidence that a record running past the end is the last one torn, and not a
/// damaged length with good records behind it. False when there is more than [`TAIL_MAX`].
fn nothing_follows(f: &mut File, at: u64, end: u64) -> io::Result<bool> {
    if end - at > TAIL_MAX {
        return Ok(false);
    }
    io::Seek::seek(f, io::SeekFrom::Start(at))?;
    let mut tail = Vec::with_capacity((end - at) as usize);
    f.take(end - at).read_to_end(&mut tail)?;
    let h = HEADER as usize;
    Ok(!(1..tail.len().saturating_sub(h - 1)).any(|i| {
        let len = u32::from_le_bytes(tail[i + 32..i + h].try_into().unwrap_or_default()) as usize;
        tail.get(i + h..i + h + len)
            .is_some_and(|body| blake3::hash(body).as_bytes()[..] == tail[i..i + 32])
    }))
}

/// One record read whole at `at`: its digest, its length and whether its bytes are that digest;
/// `None` when the record runs past `end` (or its header does).
fn record_at(f: &mut File, at: u64, end: u64) -> io::Result<Option<([u8; 32], u32, bool)>> {
    if at + HEADER > end {
        return Ok(None);
    }
    io::Seek::seek(f, io::SeekFrom::Start(at))?;
    let mut h = [0u8; HEADER as usize];
    f.read_exact(&mut h)?;
    let len = u32::from_le_bytes(h[32..36].try_into().unwrap_or_default());
    if at + HEADER + u64::from(len) > end {
        return Ok(None);
    }
    let mut body = vec![0u8; len as usize];
    f.read_exact(&mut body)?;
    let d: [u8; 32] = h[..32].try_into().unwrap_or_default();
    Ok(Some((d, len, *blake3::hash(&body).as_bytes() == d)))
}

/// The index, the offset where the pack's sound records end, and whether a torn last record lies
/// beyond it. What each record leads to is `hvRecord`'s answer: a damaged record is read past
/// only when the pack ends right after it or the record after it is whole and its name; a torn
/// record at the end is the tail only when no damage came before it; anything else refuses the
/// store with the offset named, and nothing is cut or written.
fn load_index(dir: &Path, pack_path: &Path, end: u64) -> io::Result<(Index, u64, bool)> {
    let mut index = HashMap::new();
    let mut covered = 0u64;
    // An index that is absent is none; one that cannot be read now refuses the open (failed now).
    let read = match fs::read(dir.join("index")) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        other => Some(other?),
    };
    if let Some(bytes) = read {
        if bytes.len() < 16 || &bytes[..8] != INDEX_MAGIC || (bytes.len() - 16) % 44 != 0 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        covered = u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default());
        index.reserve((bytes.len() - 16) / 44);
        for e in bytes[16..].as_chunks::<44>().0 {
            let mut d = [0u8; 32];
            d.copy_from_slice(&e[..32]);
            let off = u64::from_le_bytes(e[32..40].try_into().unwrap_or_default());
            let len = u32::from_le_bytes(e[40..44].try_into().unwrap_or_default());
            index.insert(d, (off, len));
        }
    }
    // Records after the index: re-read and re-hashed, never trusted.
    let mut at = covered.min(end);
    let mut f = File::open(pack_path)?;
    let mut damaged = false;
    while at < end {
        let here = record_at(&mut f, at, end)?;
        let (read, matches, len) = here.map_or((false, false, 0), |(_, len, ok)| (true, ok, len));
        let next = at + HEADER + u64::from(len);
        let after = if !read || matches || next == end {
            After::AtEnd
        } else if matches!(record_at(&mut f, next, end)?, Some((_, _, true))) {
            After::Good
        } else {
            After::Unknown
        };
        let alone = !read && nothing_follows(&mut f, at, end)?;
        match policy::record(read, matches, after, damaged, alone) {
            Record::Good => {
                if let Some((d, len, _)) = here {
                    index.insert(d, (at + HEADER, len));
                }
            }
            Record::Skip => damaged = true,
            Record::Tail => return Ok((index, at, true)),
            Record::Unreadable => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("the pack cannot be read past its damaged record at offset {at}"),
                ))
            }
        }
        at = next;
    }
    Ok((index, at, false))
}

impl PackStore {
    /// The one store of `dir` in this process: an instance already open there is shared, so its
    /// count of the pack's end and its index are the only ones; otherwise the store is opened.
    /// Folders are told apart by their canonical path, so one folder named two ways is one store.
    /// The process keeps no instance alive: once every holder drops it, the next caller opens
    /// the folder again. Every opener in hologram-hv uses this; [`PackStore::open`] makes a
    /// second instance, which can lose records when both put to one folder.
    ///
    /// # Errors
    ///
    /// The filesystem's, as [`PackStore::open`].
    pub fn shared(dir: impl AsRef<Path>) -> io::Result<Arc<Self>> {
        static OPEN: OnceLock<Mutex<HashMap<PathBuf, Weak<PackStore>>>> = OnceLock::new();
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let key = fs::canonicalize(dir)?;
        let mut open = OPEN
            .get_or_init(Mutex::default)
            .lock()
            .map_err(|_| io::Error::other("poisoned"))?;
        if let Some(s) = open.get(&key).and_then(Weak::upgrade) {
            return Ok(s);
        }
        open.retain(|_, w| w.strong_count() > 0);
        let s = Arc::new(Self::open(dir)?);
        open.insert(key, Arc::downgrade(&s));
        Ok(s)
    }

    /// Open (or create) the store in `dir`. The index is not read unless the pack holds records
    /// written after it (a crash), which are then verified and recovered.
    ///
    /// # Errors
    ///
    /// The filesystem's, or [`io::ErrorKind::InvalidData`] for an index that is not one.
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let path = dir.join("pack");
        let append = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&path)?;
        let pack = File::open(&path)?;
        let end = append.metadata()?.len();
        // Only an index that is absent is none: one that cannot be read now refuses the open.
        let covered = match File::open(dir.join("index")) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            other => {
                let mut h = [0u8; 16];
                match other?.read_exact(&mut h) {
                    Err(e) if e.kind() != io::ErrorKind::UnexpectedEof => return Err(e),
                    read => (read.is_ok() && &h[..8] == INDEX_MAGIC)
                        .then(|| u64::from_le_bytes(h[8..16].try_into().unwrap_or_default())),
                }
            }
        };
        let (index, good, _) = if covered == Some(end) {
            (None, end, false)
        } else {
            let (i, good, tail) = load_index(&dir, &path, end)?;
            (Some(i), good, tail)
        };
        // The records after the index are read, not trusted: they count as on the disk only once
        // the writer has written them again (`take_writer`).
        let on_disk = covered.unwrap_or(0).min(good);
        // An open never cuts: a torn tail may be a record another program is finishing now. It
        // works up to the last whole record; the first put takes the writer lock, reads the pack
        // again and cuts a tail still torn then (`take_writer`).
        Ok(Self {
            dir,
            pack,
            append: Mutex::new((append, good)),
            index: RwLock::new(index),
            recent: Mutex::new(Vec::new()),
            pins: Mutex::new(HashSet::new()),
            written: AtomicU64::new(0),
            read: AtomicU64::new(0),
            end: AtomicU64::new(good),
            writer: Mutex::new(None),
            synced: AtomicU64::new(on_disk),
            broken: AtomicBool::new(false),
            #[cfg(test)]
            fail_syncs: AtomicU64::new(0),
            #[cfg(test)]
            rewritten: AtomicU64::new(0),
        })
    }

    /// One fsync of the pack, with its append handle `g` held. On success, and if this store is the
    /// writer, its end is on the disk; the locks are taken in a put's order, append then writer.
    /// On a failure the store is broken: a system may have dropped the bytes written since the
    /// last good sync while still reading them back from its memory, so nothing past that end is
    /// counted as saved. Every later put, sync and flush refuses; the stop's own index write too.
    /// Nothing is cut: what lies there was never promised (its flush said error), and the next
    /// writer writes it again before it counts. What the person meets: Linux gets a disk error,
    /// and saving stops until every machine using this store is stopped and started again.
    fn sync_held(&self, g: &mut (File, u64)) -> io::Result<()> {
        if self.broken.load(Ordering::SeqCst) {
            return Err(io::Error::other(BROKEN));
        }
        match self.sync_data(&g.0) {
            Ok(()) => {
                if self.writer.lock().is_ok_and(|w| w.is_some()) {
                    self.synced.store(g.1, Ordering::SeqCst);
                }
                Ok(())
            }
            Err(e) => {
                self.broken.store(true, Ordering::SeqCst);
                Err(e)
            }
        }
    }

    fn sync_data(&self, f: &File) -> io::Result<()> {
        #[cfg(test)]
        if self
            .fail_syncs
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            return Err(io::Error::other("a planted failed sync"));
        }
        f.sync_data()
    }

    /// Writes again, in place, every record of `index` between the disk's end and `good` whose
    /// bytes are its name, then syncs the pack. The price: after a kill, the first put writes the
    /// records since the last index once more. Assumed, not shown here: a disk writes each sector
    /// whole at a power cut, so writing the same bytes again never damages a record already on it.
    /// The hash check here guards bytes that change after `load_index` read them; no test catches
    /// its removal alone, since a record damaged before that is already left out of `index`.
    fn write_again(&self, index: &Index, good: u64) -> io::Result<()> {
        let from = self.synced.load(Ordering::SeqCst);
        let mut past: Vec<(u64, u32)> = index
            .values()
            .filter(|(off, len)| *off >= from + HEADER && off + u64::from(*len) <= good)
            .copied()
            .collect();
        past.sort_unstable();
        let w = OpenOptions::new().write(true).open(self.dir.join("pack"))?;
        let mut rec = Vec::new();
        for (off, len) in past {
            rec.resize(HEADER as usize + len as usize, 0);
            read_at(&self.pack, &mut rec, off - HEADER)?;
            let (head, body) = rec.split_at(HEADER as usize);
            if blake3::hash(body).as_bytes()[..] != head[..32] || head[32..36] != len.to_le_bytes()
            {
                continue;
            }
            write_at(&w, &rec, off - HEADER)?;
            #[cfg(test)]
            self.rewritten.fetch_add(1, Ordering::SeqCst);
        }
        self.sync_data(&w)
    }

    /// Whether the piece at `off`, `len` long, is one this store may count as held: it lies wholly
    /// on the disk, or this store is the writer (which wrote again everything past the disk's end
    /// when it took the lock, and whose own later puts the next sync covers or breaks).
    fn counts(&self, off: u64, len: u32) -> bool {
        off + u64::from(len) <= self.synced.load(Ordering::SeqCst)
            || self.writer.lock().is_ok_and(|w| w.is_some())
    }

    fn with_index<T>(&self, f: impl FnOnce(&Index) -> T) -> Result<T, StoreError> {
        {
            let g = self
                .index
                .read()
                .map_err(|_| StoreError::BackendFailure("pack"))?;
            if let Some(i) = g.as_ref() {
                return Ok(f(i));
            }
        }
        let mut g = self
            .index
            .write()
            .map_err(|_| StoreError::BackendFailure("pack"))?;
        if g.is_none() {
            // Never `append` here: a put holds it while it waits for `index`.
            let end = self.end.load(Ordering::SeqCst);
            let (mut i, _, _) =
                load_index(&self.dir, &self.dir.join("pack"), end).map_err(|e| io_err(&e))?;
            for (d, off, len) in self
                .recent
                .lock()
                .map_err(|_| StoreError::BackendFailure("pack"))?
                .iter()
            {
                i.insert(*d, (*off, *len));
            }
            *g = Some(i);
        }
        Ok(f(g.as_ref().expect("loaded above")))
    }

    /// Drop the in-memory index (it is read again when next needed), for every holder of a
    /// shared store.
    pub fn forget_index(&self) {
        if let Ok(mut g) = self.index.write() {
            *g = None;
        }
    }

    /// Make every put so far durable: one fsync of the pack, then the index, written whole and
    /// renamed into place.
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn flush(&self) -> io::Result<()> {
        let end = {
            let mut g = self
                .append
                .lock()
                .map_err(|_| io::Error::other("poisoned"))?;
            self.sync_held(&mut g)?;
            g.1
        };
        // Only the writer rewrites the index (one name, `index.tmp`, for every program); for any
        // other the pack is synced and the records after the index are read again at an open.
        if self.writer.lock().map_or(true, |w| w.is_none()) {
            return Ok(());
        }
        let mut entries: Vec<([u8; 32], u64, u32)> = self
            .with_index(|i| i.iter().map(|(d, (o, l))| (*d, *o, *l)).collect())
            .map_err(|_| io::Error::other("index"))?;
        entries.sort_unstable_by_key(|e| e.1);
        let mut out = Vec::with_capacity(16 + entries.len() * 44);
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&end.to_le_bytes());
        for (d, off, len) in entries {
            out.extend_from_slice(&d);
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
        }
        let tmp = self.dir.join("index.tmp");
        let mut f = File::create(&tmp)?;
        f.write_all(&out)?;
        f.sync_data()?;
        fs::rename(tmp, self.dir.join("index"))?;
        if let Ok(mut r) = self.recent.lock() {
            r.clear();
        }
        Ok(())
    }

    /// Make every put so far durable, as a guest's flush asks: one fsync of the pack, and nothing
    /// else. The index is written by [`PackStore::flush`] alone (a sleep, an import, and the store's
    /// drop if it put something); an open after a kill reads the records after it again and checks
    /// each against its name.
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn sync(&self) -> io::Result<()> {
        let mut g = self
            .append
            .lock()
            .map_err(|_| io::Error::other("poisoned"))?;
        self.sync_held(&mut g)
    }

    /// Bytes appended to the pack since open (pieces only, headers excluded).
    pub fn bytes_written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }

    /// Bytes read out of the pack since open.
    pub fn bytes_read(&self) -> u64 {
        self.read.load(Ordering::Relaxed)
    }

    /// Where the piece named by `digest` is: its body's offset in the pack, and its length.
    ///
    /// # Errors
    ///
    /// An index that cannot be read now: never the same as a piece that is not held.
    pub fn locate(&self, digest: &[u8; 32]) -> Result<Option<(u64, u32)>, StoreError> {
        self.with_index(|i| i.get(digest).copied())
    }

    /// Whether the piece named by `digest` is held.
    ///
    /// # Errors
    ///
    /// As [`PackStore::locate`].
    pub fn has_digest(&self, digest: &[u8; 32]) -> Result<bool, StoreError> {
        Ok(self.locate(digest)?.is_some())
    }

    /// Put `bytes` already known to hash to `digest` (the caller hashed them): skips the second
    /// hash on the hot path of a sleep. Returns the body's offset and whether the piece was new.
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn put_hashed(&self, digest: &[u8; 32], bytes: &[u8]) -> Result<(u64, bool), StoreError> {
        // After a failed sync a piece read back well may not be on the disk: nothing is held.
        if self.broken.load(Ordering::SeqCst) {
            return Err(StoreError::BackendFailure(BROKEN));
        }
        if let Some(off) = self.held(digest)? {
            return Ok((off, false));
        }
        let len = u32::try_from(bytes.len()).map_err(|_| StoreError::OutOfRange)?;
        let mut g = self
            .append
            .lock()
            .map_err(|_| StoreError::BackendFailure("pack"))?;
        // A sync may have failed while this put waited for the lock.
        if self.broken.load(Ordering::SeqCst) {
            return Err(StoreError::BackendFailure(BROKEN));
        }
        // Another thread may have put it between the check and the lock.
        if let Some(off) = self.held(digest)? {
            return Ok((off, false));
        }
        // One program writes to a store at a time: the first put takes the writer lock (the
        // system's own, released when the program ends, even killed) and then reads what another
        // program appended since this store opened, so its end is the pack's. `hvAppend` lets a
        // record go only with the lock held and the pack's length the end this store knows.
        let locked = self.take_writer(&mut g)?;
        // A copy past the disk's end counts once the writer has written it again.
        if let Some(off) = self.held(digest)? {
            return Ok((off, false));
        }
        let same = g.0.metadata().map_err(|e| io_err(&e))?.len() == g.1;
        if !policy::append(locked, same) {
            return Err(StoreError::BackendFailure(if locked {
                "the pack changed outside this store; nothing was written"
            } else {
                "another program is writing to this store; nothing was written"
            }));
        }
        let mut rec = Vec::with_capacity(HEADER as usize + bytes.len());
        rec.extend_from_slice(digest);
        rec.extend_from_slice(&len.to_le_bytes());
        rec.extend_from_slice(bytes);
        g.0.write_all(&rec).map_err(|e| io_err(&e))?;
        let off = g.1 + HEADER;
        g.1 += rec.len() as u64;
        self.end.store(g.1, Ordering::SeqCst);
        self.with_index_mut(|i| {
            i.insert(*digest, (off, len));
        })?;
        self.recent
            .lock()
            .map_err(|_| StoreError::BackendFailure("pack"))?
            .push((*digest, off, len));
        self.written.fetch_add(u64::from(len), Ordering::Relaxed);
        Ok((off, true))
    }

    /// Whether this store holds the writer lock, taking it if no program does. On taking it, the
    /// pack is read again as an open reads it (`hvRecord` for each record after the index), so
    /// what another program appended since this store opened is in the index; a torn tail it left
    /// is kept aside and cut now, by the lock's holder; and the end moves to the pack's last
    /// whole record. A pack that cannot be read past a damaged record is refused, and nothing is
    /// written.
    fn take_writer(&self, g: &mut (File, u64)) -> Result<bool, StoreError> {
        let mut w = self
            .writer
            .lock()
            .map_err(|_| StoreError::BackendFailure("pack"))?;
        if w.is_some() {
            return Ok(true);
        }
        let Some(lock) = writer_lock(&self.dir).map_err(|e| io_err(&e))? else {
            return Ok(false);
        };
        let path = self.dir.join("pack");
        let end = g.0.metadata().map_err(|e| io_err(&e))?.len();
        let (mut index, good, tail) = load_index(&self.dir, &path, end).map_err(|e| io_err(&e))?;
        if tail {
            cut_tail(&self.dir, &path, good, end).map_err(|e| io_err(&e))?;
        }
        // Before anything past the disk's end counts: each whole record there that is its name is
        // written again in place, the same bytes, then one sync, so the system sends them to the
        // disk anew whatever it forgot. A damaged record is not written again. If the write or the
        // sync fails, the store is broken and the lock let go: the next open does it all again.
        if self.write_again(&index, good).is_err() {
            self.broken.store(true, Ordering::SeqCst);
            return Err(StoreError::BackendFailure(BROKEN));
        }
        self.synced.store(good, Ordering::SeqCst);
        // Every record this store put is in the pack before `good`, so the read index holds them.
        for (d, off, len) in self
            .recent
            .lock()
            .map_err(|_| StoreError::BackendFailure("pack"))?
            .iter()
        {
            index.insert(*d, (*off, *len));
        }
        *self
            .index
            .write()
            .map_err(|_| StoreError::BackendFailure("pack"))? = Some(index);
        g.1 = good;
        self.end.store(good, Ordering::SeqCst);
        *w = Some(lock);
        Ok(true)
    }

    /// Where a good copy of the piece named by `digest` is held: the copy the index names is read
    /// and hashed, and a damaged one is not taken as held (the caller then appends a new one).
    fn held(&self, digest: &[u8; 32]) -> Result<Option<u64>, StoreError> {
        let Some((off, len)) = self.locate(digest)? else {
            return Ok(None);
        };
        if !self.counts(off, len) {
            return Ok(None);
        }
        let copy = self.get_at(off, len as usize).ok();
        Ok(copy.and_then(|c| (blake3::hash(&c).as_bytes() == digest).then_some(off)))
    }

    /// The pack's length: where the next record goes.
    pub fn end(&self) -> u64 {
        self.end.load(Ordering::SeqCst)
    }

    fn with_index_mut(&self, f: impl FnOnce(&mut Index)) -> Result<(), StoreError> {
        self.with_index(|_| ())?;
        let mut g = self
            .index
            .write()
            .map_err(|_| StoreError::BackendFailure("pack"))?;
        if let Some(i) = g.as_mut() {
            f(i);
        }
        Ok(())
    }

    /// `len` bytes at pack offset `off`, unverified (the caller checks them against the name).
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn get_at(&self, off: u64, len: usize) -> Result<Vec<u8>, StoreError> {
        let mut buf = vec![0u8; len];
        self.read_into(off, &mut buf)?;
        Ok(buf)
    }

    /// Fill `buf` from pack offset `off`, unverified.
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn read_into(&self, off: u64, buf: &mut [u8]) -> Result<(), StoreError> {
        read_at(&self.pack, buf, off).map_err(|e| match e.kind() {
            // The pack ends before the piece does: it is gone, whatever a later read would say.
            io::ErrorKind::UnexpectedEof => StoreError::OutOfRange,
            _ => io_err(&e),
        })?;
        self.read.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Fill `buf` with the piece named `digest`, which sits at pack offset `off`, and say what was found. Bytes that
    /// are not their name's are read once more before the piece counts as gone.
    pub(crate) fn read_named(&self, off: u64, buf: &mut [u8], digest: &[u8; 32]) -> Found {
        for _ in 0..2 {
            match self.read_into(off, buf) {
                Ok(()) if blake3::hash(buf).as_bytes() == digest => return Found::Whole,
                Ok(()) => {}
                Err(StoreError::OutOfRange) => return Found::Gone,
                Err(_) => return Found::NotNow,
            }
        }
        Found::Gone
    }

    /// The pack file's length now, with what another program added since this store opened.
    pub(crate) fn length(&self) -> io::Result<u64> {
        Ok(self.pack.metadata()?.len())
    }

    /// The bytes named by `digest`, unverified (the caller checks them against the name).
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn get_digest(&self, digest: &[u8; 32]) -> Result<Option<Vec<u8>>, StoreError> {
        match self.locate(digest)? {
            Some((off, len)) => self.get_at(off, len as usize).map(Some),
            None => Ok(None),
        }
    }

    fn locator_path(&self, manifest: &KappaLabel71) -> PathBuf {
        self.dir
            .join("loc")
            .join(manifest.as_str().replacen(':', "-", 1))
    }

    /// Record where a manifest and its named pieces sit in this pack (`offsets` in manifest
    /// order), and `hot`, the pages the guest needed first after its last wake: a cache of this
    /// pack and a hint, never part of the machine's identity.
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn write_locator(
        &self,
        manifest: &KappaLabel71,
        offsets: &[u64],
        hot: &[u64],
    ) -> io::Result<()> {
        let (moff, mlen) = self
            .locate(&blake3_digest(manifest).map_err(|_| io::Error::other("label"))?)
            .map_err(|e| io::Error::other(format!("index: {e:?}")))?
            .ok_or_else(|| io::Error::other("manifest not stored"))?;
        let p = self.locator_path(manifest);
        let loc = p.parent().unwrap_or(&self.dir);
        if !loc.try_exists()? {
            fs::create_dir_all(loc)?;
            // The new folder's own name, once; Windows opens no folder for this.
            #[cfg(unix)]
            File::open(&self.dir)?.sync_all()?;
        }
        let mut b = Vec::with_capacity(8 * (4 + offsets.len() + hot.len()));
        for v in [moff, u64::from(mlen), offsets.len() as u64]
            .into_iter()
            .chain(offsets.iter().copied())
            .chain([hot.len() as u64])
            .chain(hot.iter().copied())
        {
            b.extend_from_slice(&v.to_le_bytes());
        }
        // Whole and on the disk before it has its name: a cut file under it would refuse the sleep.
        let tmp = p.with_extension("tmp");
        let mut f = File::create(&tmp)?;
        f.write_all(&b)?;
        f.sync_all()?;
        drop(f);
        fs::rename(tmp, &p)?;
        // The name too, before the sleep is told; Windows opens no folder for this.
        #[cfg(unix)]
        File::open(loc)?.sync_all()?;
        Ok(())
    }

    /// Record, after the locator of `manifest`, the κ of the disk's mark when the sleep was made,
    /// so a wake can tell whether the disk was saved since (`disk::wake_check`).
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn mark_locator(&self, manifest: &KappaLabel71, mark: &KappaLabel71) -> io::Result<()> {
        let d = blake3_digest(mark).map_err(|_| io::Error::other("label"))?;
        let mut f = OpenOptions::new()
            .append(true)
            .open(self.locator_path(manifest))?;
        f.write_all(&d)?;
        // On the disk before the sleep is told: the mark is kept nowhere else.
        f.sync_all()
    }

    /// The κ of the disk's mark recorded with the sleep `manifest`, or `None` when none was: the
    /// locator is whole and ends right after its hot pages.
    ///
    /// # Errors
    ///
    /// A locator that cannot be read now, or is cut or damaged: never the same as no mark. An absent one is
    /// [`io::ErrorKind::NotFound`], and what it means is the caller's to say.
    pub fn locator_mark(&self, manifest: &KappaLabel71) -> io::Result<Option<KappaLabel71>> {
        let b = fs::read(self.locator_path(manifest))?;
        let word = |i: usize| -> Option<usize> {
            let at = i.checked_mul(8)?;
            let w: [u8; 8] = b.get(at..at.checked_add(8)?)?.try_into().ok()?;
            usize::try_from(u64::from_le_bytes(w)).ok()
        };
        let tail = || -> Option<&[u8]> {
            let n = word(2)?;
            let h = word(n.checked_add(3)?)?;
            b.get(n.checked_add(h)?.checked_add(4)?.checked_mul(8)?..)
        };
        match tail() {
            Some([]) => Ok(None),
            Some(t) if t.len() == 32 => Ok(t.try_into().ok().map(|d: [u8; 32]| blake3_kappa(&d))),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the sleep's locator is cut or damaged",
            )),
        }
    }

    /// What [`PackStore::write_locator`] recorded for `manifest`, if this pack has it: the
    /// manifest's own bytes (unverified), the offsets, and the hot pages. `None` for a locator
    /// that is absent or damaged: one whose counts reach past its file or its pack.
    ///
    /// # Errors
    ///
    /// The filesystem's, for a locator or a pack that cannot be read now.
    #[allow(clippy::type_complexity)]
    pub fn read_locator(
        &self,
        manifest: &KappaLabel71,
    ) -> io::Result<Option<(Vec<u8>, Vec<u64>, Vec<u64>)>> {
        let b = match fs::read(self.locator_path(manifest)) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            read => read?,
        };
        let v: Vec<u64> = b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        let end = self.pack.metadata()?.len();
        // Every count is held against what is there before it is added to, or room is made for it.
        let parts = || {
            let (moff, mlen, n) = (*v.first()?, *v.get(1)?, *v.get(2)? as usize);
            v.get(n..)?;
            let offsets = v.get(3..3 + n)?.to_vec();
            let h = *v.get(3 + n)? as usize;
            v.get(h..)?;
            let hot = v.get(4 + n..4 + n + h)?.to_vec();
            moff.checked_add(mlen).filter(|e| *e <= end)?;
            Some((moff, usize::try_from(mlen).ok()?, offsets, hot))
        };
        let Some((moff, mlen, offsets, hot)) = parts() else {
            return Ok(None);
        };
        let mut man = vec![0u8; mlen];
        read_at(&self.pack, &mut man, moff)?;
        self.read.fetch_add(mlen as u64, Ordering::Relaxed);
        Ok(Some((man, offsets, hot)))
    }
}

impl KappaStore for PackStore {
    fn put(&self, axis: &str, canonical_bytes: &[u8]) -> Result<KappaLabel71, StoreError> {
        if axis != "blake3" {
            return Err(StoreError::UnknownAxis);
        }
        let d = *blake3::hash(canonical_bytes).as_bytes();
        self.put_hashed(&d, canonical_bytes)?;
        Ok(blake3_kappa(&d))
    }

    fn get(&self, kappa: &KappaLabel71) -> Result<Option<Bytes>, StoreError> {
        let d = blake3_digest(kappa).map_err(|_| StoreError::UnknownAxis)?;
        Ok(self.get_digest(&d)?.map(Bytes::from))
    }

    /// `false` also when the index cannot be read now, which the trait's answer cannot say; the put or get that follows
    /// says it.
    fn contains(&self, kappa: &KappaLabel71) -> bool {
        blake3_digest(kappa).is_ok_and(|d| self.has_digest(&d).unwrap_or(false))
    }

    fn pin(&self, kappa: &KappaLabel71) -> Result<(), StoreError> {
        let d = blake3_digest(kappa).map_err(|_| StoreError::UnknownAxis)?;
        self.pins
            .lock()
            .map_err(|_| StoreError::BackendFailure("pack"))?
            .insert(d);
        Ok(())
    }

    fn unpin(&self, kappa: &KappaLabel71) -> Result<(), StoreError> {
        let d = blake3_digest(kappa).map_err(|_| StoreError::UnknownAxis)?;
        if self
            .pins
            .lock()
            .map_err(|_| StoreError::BackendFailure("pack"))?
            .remove(&d)
        {
            Ok(())
        } else {
            Err(StoreError::NotPinned)
        }
    }

    fn iterate(&self) -> Vec<KappaLabel71> {
        self.with_index(|i| i.keys().map(blake3_kappa).collect())
            .unwrap_or_default()
    }

    fn pinned_roots(&self) -> Vec<KappaLabel71> {
        self.pins
            .lock()
            .map(|p| p.iter().map(blake3_kappa).collect())
            .unwrap_or_default()
    }

    fn approximate_count(&self) -> usize {
        self.with_index(HashMap::len).unwrap_or(0)
    }

    fn approximate_bytes(&self) -> u64 {
        self.end.load(Ordering::SeqCst)
    }
}

impl Drop for PackStore {
    /// A stop writes the index once, if anything was put since it was last written: best effort,
    /// since a failure, or a program killed before this runs, loses nothing (an open reads the
    /// records after the index again). After a sleep's flush nothing is left to write.
    fn drop(&mut self) {
        if self.recent.get_mut().is_ok_and(|r| !r.is_empty()) {
            let _ = self.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_get_flush_reopen_torn_tail_and_locator() {
        let dir = std::env::temp_dir().join(format!("hv-pack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let k1;
        let off;
        {
            let s = PackStore::open(&dir).unwrap();
            k1 = s.put("blake3", b"one page").unwrap();
            assert_eq!(s.put("blake3", b"one page").unwrap(), k1);
            assert_eq!(s.bytes_written(), 8);
            s.flush().unwrap();
            off = s
                .put_hashed(
                    blake3::hash(b"after the index").as_bytes(),
                    b"after the index",
                )
                .unwrap()
                .0;
            s.write_locator(&k1, &[off], &[7]).unwrap();
        }
        // A clean reopen reads no index; a lookup by name loads it.
        {
            let s = PackStore::open(&dir).unwrap();
            assert_eq!(
                s.read_locator(&k1).unwrap(),
                Some((b"one page".to_vec(), vec![off], vec![7]))
            );
            assert_eq!(s.get_at(off, 15).unwrap(), b"after the index");
        }
        // A torn record at the end is cut; the good one after the index is recovered.
        {
            let mut f = OpenOptions::new()
                .append(true)
                .open(dir.join("pack"))
                .unwrap();
            f.write_all(&[1, 2, 3]).unwrap();
        }
        let s = PackStore::open(&dir).unwrap();
        assert_eq!(&*s.get(&k1).unwrap().unwrap(), b"one page");
        assert!(s.contains(&hologram_space::kappa::address_bytes(b"after the index")));
        assert_eq!(s.approximate_count(), 2);
        // The open cut nothing; the first put, under the writer lock, cuts.
        s.put("blake3", b"the first put").unwrap();
        // The torn bytes were kept aside under their own κ before the cut.
        let aside = dir.join(format!("aside-{}", blake3::hash(&[1, 2, 3]).to_hex()));
        assert_eq!(fs::read(aside).unwrap(), vec![1, 2, 3]);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Three records after the index; the middle one's bytes are changed. The pack goes on soundly
    /// after it, so it is read past (`hvRecord`'s skip): the other two stay, it is not listed, and
    /// nothing is cut.
    #[test]
    fn a_damaged_record_is_read_past_and_nothing_is_cut() {
        let dir = folder("read-past");
        let records: [&[u8]; 3] = [b"first record", b"middle record", b"last record"];
        {
            let s = PackStore::open(&dir).unwrap();
            for r in records {
                s.put("blake3", r).unwrap();
            }
            kill(s, &dir);
        }
        let pack = dir.join("pack");
        let mut bytes = fs::read(&pack).unwrap();
        let at = HEADER as usize + records[0].len() + HEADER as usize;
        bytes[at] ^= 0xff;
        fs::write(&pack, &bytes).unwrap();
        let s = PackStore::open(&dir).unwrap();
        for (i, r) in records.iter().enumerate() {
            let k = hologram_space::kappa::address_bytes(r);
            assert_eq!(s.contains(&k), i != 1, "record {i}");
        }
        assert_eq!(fs::metadata(&pack).unwrap().len(), bytes.len() as u64);
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The middle record's length gets a new top byte, so it runs past the end of the pack: it is
    /// not taken for a torn tail, since a whole record follows it. The open is refused and the
    /// pack, with the last record, stays exactly as it was.
    #[test]
    fn a_length_damaged_past_the_end_is_not_a_torn_tail() {
        let dir = folder("long-length");
        let records: [&[u8]; 3] = [b"first record", b"middle record", b"last record"];
        {
            let s = PackStore::open(&dir).unwrap();
            for r in records {
                s.put("blake3", r).unwrap();
            }
            kill(s, &dir);
        }
        let pack = dir.join("pack");
        let mut bytes = fs::read(&pack).unwrap();
        let top = HEADER as usize + records[0].len() + 35;
        bytes[top] ^= 0x40;
        fs::write(&pack, &bytes).unwrap();
        assert!(PackStore::open(&dir).is_err());
        assert_eq!(fs::read(&pack).unwrap(), bytes);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The middle record's length is changed, so what follows it cannot be shown sound: the open
    /// is refused, naming the offset, and the pack is left exactly as it was.
    #[test]
    fn a_damaged_length_refuses_the_store_and_changes_nothing() {
        let dir = folder("bad-length");
        let records: [&[u8]; 3] = [b"first record", b"middle record", b"last record"];
        {
            let s = PackStore::open(&dir).unwrap();
            for r in records {
                s.put("blake3", r).unwrap();
            }
            kill(s, &dir);
        }
        let pack = dir.join("pack");
        let mut bytes = fs::read(&pack).unwrap();
        let at = HEADER as usize + records[0].len() + 32;
        bytes[at] = bytes[at].wrapping_add(3);
        fs::write(&pack, &bytes).unwrap();
        let e = PackStore::open(&dir).err().expect("refused");
        assert!(e
            .to_string()
            .contains(&format!("offset {}", HEADER as usize + records[0].len())));
        assert_eq!(fs::read(&pack).unwrap(), bytes);
        assert!(!fs::read_dir(&dir).unwrap().any(|e| e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("aside-")));
        let _ = fs::remove_dir_all(&dir);
    }

    /// An index that cannot be read is an error to whoever asks for a piece, and to the open, never a piece not held;
    /// only `contains`, a yes or no, cannot say it.
    #[test]
    fn an_unreadable_index_is_never_a_piece_not_held() {
        let dir = std::env::temp_dir().join(format!("hv-pack-unread-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let k = {
            let s = PackStore::open(&dir).unwrap();
            let k = s.put("blake3", b"held").unwrap();
            s.flush().unwrap();
            k
        };
        let s = PackStore::open(&dir).unwrap();
        let whole = fs::read(dir.join("index")).unwrap();
        fs::write(dir.join("index"), &whole[..whole.len() - 1]).unwrap();
        let before = s.end();
        assert!(s.get(&k).is_err() && s.locate(&blake3_digest(&k).unwrap()).is_err());
        assert!(s.has_digest(&blake3_digest(&k).unwrap()).is_err());
        assert!(!s.contains(&k), "a yes or no cannot say it");
        assert!(s.put("blake3", b"new").is_err());
        assert_eq!(s.end(), before, "the refused put wrote nothing");
        fs::write(dir.join("index"), &whole).unwrap();
        assert_eq!(s.get(&k).unwrap().unwrap().as_ref(), b"held");
        drop(s);
        // The same at the open: eight bytes, or a folder in the index's place, refuse it until the index is back.
        fs::write(dir.join("index"), &whole[..8]).unwrap();
        assert!(PackStore::open(&dir).is_err(), "a cut index");
        fs::remove_file(dir.join("index")).unwrap();
        fs::create_dir(dir.join("index")).unwrap();
        assert!(PackStore::open(&dir).is_err(), "an index not readable now");
        fs::remove_dir(dir.join("index")).unwrap();
        fs::write(dir.join("index"), &whole).unwrap();
        let s = PackStore::open(&dir).unwrap();
        assert_eq!(s.get(&k).unwrap().unwrap().as_ref(), b"held");
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A sleep's mark, after its locator: the locator still reads the same; an old locator
    /// reads as unmarked; one absent, cut, or that cannot be read is an error.
    #[test]
    fn a_locator_mark_and_old_locators() {
        let dir = std::env::temp_dir().join(format!("hv-pack-mark-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let s = PackStore::open(&dir).unwrap();
        let k = s.put("blake3", b"a sleep").unwrap();
        s.write_locator(&k, &[11, 12], &[3]).unwrap();
        assert_eq!(
            s.locator_mark(&k).unwrap(),
            None,
            "an old locator is unmarked"
        );
        let mark = hologram_space::kappa::address_bytes(b"a mark");
        s.mark_locator(&k, &mark).unwrap();
        assert_eq!(s.locator_mark(&k).unwrap(), Some(mark));
        assert_eq!(
            s.read_locator(&k).unwrap(),
            Some((b"a sleep".to_vec(), vec![11, 12], vec![3])),
            "a marked locator reads the same"
        );
        let path = s.locator_path(&k);
        let whole = fs::read(&path).unwrap();
        for cut in [whole.len() - 1, whole.len() + 1] {
            let mut b = whole.clone();
            b.resize(cut, 0);
            fs::write(&path, &b).unwrap();
            let e = s
                .locator_mark(&k)
                .expect_err("a cut mark is an error, never no mark");
            assert_eq!(e.kind(), io::ErrorKind::InvalidData);
        }
        // A damaged count, too large to be one: an error, never a panic. Its third word says how many offsets follow.
        let mut b = whole.clone();
        b[16..24].copy_from_slice(&(1u64 << 61).to_le_bytes());
        fs::write(&path, &b).unwrap();
        let e = s.locator_mark(&k).expect_err("a damaged count");
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);
        b[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&path, &b).unwrap();
        assert_eq!(
            s.read_locator(&k).unwrap(),
            None,
            "a damaged count is no locator"
        );
        // The manifest's own length, far past the pack: no room is made for it.
        let mut b = whole.clone();
        b[8..16].copy_from_slice(&(1u64 << 45).to_le_bytes());
        fs::write(&path, &b).unwrap();
        assert_eq!(
            s.read_locator(&k).unwrap(),
            None,
            "a damaged length is no locator"
        );
        // Absent is only "no such file"; one that is there and cannot be read is another error.
        let absent =
            |s: &PackStore| s.locator_mark(&k).unwrap_err().kind() == io::ErrorKind::NotFound;
        fs::remove_file(&path).unwrap();
        assert!(absent(&s), "an absent locator");
        fs::create_dir(&path).unwrap();
        assert!(!absent(&s), "one that cannot be read");
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// How hologram-hv opens a store, as each machine start, image load and import does.
    fn opener(dir: &Path) -> Arc<PackStore> {
        PackStore::shared(dir).unwrap()
    }

    /// Two openers of one folder in one process (two machines running at once), each putting in
    /// turn and flushing: after a reopen every record is present.
    #[test]
    fn two_openers_of_one_folder_keep_every_record() {
        let dir = folder("two");
        let records: [&[u8]; 4] = [
            b"first machine, one",
            b"second machine, one",
            b"first, two",
            b"second, two!",
        ];
        {
            let (a, b) = (opener(&dir), opener(&dir));
            for (i, r) in records.iter().enumerate() {
                let s = if i % 2 == 0 { &a } else { &b };
                s.put("blake3", r).unwrap();
            }
            a.flush().unwrap();
            b.flush().unwrap();
        }
        all_present(&dir, &records);
    }

    /// A fresh folder for one test.
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hv-pack-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    /// Reopens `dir` and asserts every record is present by its κ, then removes the folder.
    fn all_present(dir: &Path, records: &[&[u8]]) {
        let s = PackStore::open(dir).unwrap();
        for r in records {
            let k = hologram_space::kappa::address_bytes(r);
            assert_eq!(
                s.get(&k).unwrap().as_deref(),
                Some(*r),
                "{:?} after the reopen",
                String::from_utf8_lossy(r)
            );
        }
        drop(s);
        let _ = fs::remove_dir_all(dir);
    }

    /// A later opener (a new machine's birth while another runs): it joins the store already
    /// open, with that store's put not yet flushed.
    #[test]
    fn a_later_opener_keeps_every_record() {
        let dir = folder("later");
        let records: [&[u8]; 3] = [b"running machine", b"a birth", b"running again"];
        {
            let a = opener(&dir);
            a.put("blake3", records[0]).unwrap();
            let c = opener(&dir);
            c.put("blake3", records[1]).unwrap();
            a.put("blake3", records[2]).unwrap();
            a.flush().unwrap();
            c.flush().unwrap();
        }
        all_present(&dir, &records);
    }

    /// One folder named two ways is one store.
    #[test]
    fn two_spellings_of_one_folder_keep_every_record() {
        let dir = folder("spelled");
        let records: [&[u8]; 4] = [
            b"spelled one way",
            b"spelled another",
            b"one way, two",
            b"another, two",
        ];
        {
            let (a, b) = (opener(&dir), opener(&dir.join(".")));
            for (i, r) in records.iter().enumerate() {
                let s = if i % 2 == 0 { &a } else { &b };
                s.put("blake3", r).unwrap();
            }
            a.flush().unwrap();
            b.flush().unwrap();
        }
        all_present(&dir, &records);
    }

    /// A put after the other opener's flush: the second flush keeps the first one's records.
    #[test]
    fn a_put_after_the_other_s_flush_keeps_every_record() {
        let dir = folder("after");
        let records: [&[u8]; 2] = [b"flushed first", b"flushed second"];
        {
            let (a, b) = (opener(&dir), opener(&dir));
            a.put("blake3", records[0]).unwrap();
            a.flush().unwrap();
            b.put("blake3", records[1]).unwrap();
            b.flush().unwrap();
        }
        all_present(&dir, &records);
    }

    /// Two openers of one folder read each other's puts before any flush.
    #[test]
    fn two_openers_read_each_other_s_puts() {
        let dir = folder("across");
        let (a, b) = (opener(&dir), opener(&dir));
        let k = a.put("blake3", b"put by the first").unwrap();
        assert_eq!(
            b.get(&k).unwrap().as_deref(),
            Some(&b"put by the first"[..])
        );
        drop((a, b));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Once every opener is gone, the next opener reads the folder again: a put made meanwhile
    /// by another program is seen.
    #[test]
    fn after_every_opener_is_gone_the_next_reads_the_folder_again() {
        let dir = folder("again");
        let records: [&[u8]; 2] = [b"before the drop", b"made meanwhile"];
        {
            let a = opener(&dir);
            a.put("blake3", records[0]).unwrap();
            a.flush().unwrap();
        }
        {
            let other = PackStore::open(&dir).unwrap();
            other.put("blake3", records[1]).unwrap();
            other.flush().unwrap();
        }
        let c = opener(&dir);
        for r in records {
            let k = hologram_space::kappa::address_bytes(r);
            assert_eq!(c.get(&k).unwrap().as_deref(), Some(r));
        }
        drop(c);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Two programs, played by two instances: B opens, A writes and ends, then B writes. B reads
    /// what A appended when it takes the lock, so after a reopen both pieces read back right.
    #[test]
    fn a_writer_after_another_program_ended_reads_its_records_first() {
        let dir = folder("after-another");
        let (a_bytes, b_bytes): (&[u8], &[u8]) = (b"written by program A", b"then by program B");
        let b = PackStore::open(&dir).unwrap();
        {
            let a = PackStore::open(&dir).unwrap();
            a.put("blake3", a_bytes).unwrap();
            a.flush().unwrap();
        }
        b.put("blake3", b_bytes).unwrap();
        b.flush().unwrap();
        drop(b);
        let c = PackStore::open(&dir).unwrap();
        for r in [a_bytes, b_bytes] {
            let k = hologram_space::kappa::address_bytes(r);
            assert_eq!(
                c.get(&k).unwrap().as_deref(),
                Some(r),
                "each piece reads back right"
            );
        }
        drop(c);
        let _ = fs::remove_dir_all(&dir);
    }

    /// While program A holds the store, program B's write is refused by name and nothing of it is
    /// written; A's record stays where it was.
    #[test]
    fn a_second_program_writing_is_refused_by_name() {
        let dir = folder("second-writer");
        let a = PackStore::open(&dir).unwrap();
        a.put("blake3", b"A holds the store").unwrap();
        let len = fs::metadata(dir.join("pack")).unwrap().len();
        let b = PackStore::open(&dir).unwrap();
        let refused = b.put("blake3", b"B tries to write").unwrap_err();
        assert!(
            matches!(refused, StoreError::BackendFailure(why) if why.contains("another program")),
            "refused by name, not {refused:?}"
        );
        assert_eq!(
            fs::metadata(dir.join("pack")).unwrap().len(),
            len,
            "nothing of B is written"
        );
        drop((a, b));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Half a record stands at the end while program A holds the store (A may be writing it):
    /// program B's open cuts nothing and reads the whole records.
    #[test]
    fn an_opener_without_the_lock_cuts_nothing() {
        let dir = folder("no-cut");
        let a = PackStore::open(&dir).unwrap();
        let k = a.put("blake3", b"a whole record").unwrap();
        a.flush().unwrap();
        let mut half = OpenOptions::new()
            .append(true)
            .open(dir.join("pack"))
            .unwrap();
        half.write_all(&[0xAB; 20]).unwrap();
        drop(half);
        let len = fs::metadata(dir.join("pack")).unwrap().len();
        let b = PackStore::open(&dir).unwrap();
        assert_eq!(
            fs::metadata(dir.join("pack")).unwrap().len(),
            len,
            "the pack is as it was"
        );
        assert_eq!(b.get(&k).unwrap().as_deref(), Some(&b"a whole record"[..]));
        drop((a, b));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Half a record stands at the end when program B opens; program A then finishes it. B's
    /// first put reads the pack again under the lock, so A's record is kept, not cut on the old
    /// look, and after a reopen both read back.
    #[test]
    fn a_record_finished_after_an_open_is_kept() {
        let (dir, other) = (folder("finished"), folder("finished-record"));
        let a_bytes: &[u8] = b"finished by program A";
        let record = {
            let s = PackStore::open(&other).unwrap();
            s.put("blake3", a_bytes).unwrap();
            drop(s);
            fs::read(other.join("pack")).unwrap()
        };
        fs::create_dir_all(&dir).unwrap();
        let half = record.len() / 2;
        fs::write(dir.join("pack"), &record[..half]).unwrap();
        let b = PackStore::open(&dir).unwrap();
        let mut f = OpenOptions::new()
            .append(true)
            .open(dir.join("pack"))
            .unwrap();
        f.write_all(&record[half..]).unwrap();
        drop(f);
        b.put("blake3", b"then B's first put").unwrap();
        b.flush().unwrap();
        drop(b);
        let c = PackStore::open(&dir).unwrap();
        for r in [a_bytes, &b"then B's first put"[..]] {
            let k = hologram_space::kappa::address_bytes(r);
            assert_eq!(
                c.get(&k).unwrap().as_deref(),
                Some(r),
                "each record reads back"
            );
        }
        drop(c);
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&other);
    }

    /// One thread puts, one reads, one forgets the index, for two seconds: none waits on another
    /// for good (loading the index once took `append` while a put held it and waited for `index`).
    #[test]
    fn put_read_and_forget_together_never_hang() {
        let dir = folder("no-hang");
        let s = Arc::new(PackStore::open(&dir).unwrap());
        let k = s.put("blake3", b"read me").unwrap();
        let (done, all) = std::sync::mpsc::channel();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut threads = Vec::new();
        for job in 0..3u8 {
            let (s, done) = (Arc::clone(&s), done.clone());
            threads.push(std::thread::spawn(move || {
                let mut n = 0u64;
                while std::time::Instant::now() < until {
                    match job {
                        0 => {
                            s.put("blake3", &n.to_le_bytes()).unwrap();
                        }
                        1 => assert!(s.get(&k).unwrap().is_some()),
                        _ => s.forget_index(),
                    }
                    n += 1;
                }
                let _ = done.send(());
            }));
        }
        drop(done);
        for _ in 0..3 {
            all.recv_timeout(std::time::Duration::from_secs(20))
                .expect("a thread hung on the store's locks");
        }
        for t in threads {
            t.join().unwrap();
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Puts `r` by its digest: its offset, and whether it was written new.
    fn put_r(s: &PackStore, r: &[u8]) -> Result<(u64, bool), StoreError> {
        s.put_hashed(blake3::hash(r).as_bytes(), r)
    }

    /// The pack's first records for the tests below: "A" in the index, then "B" put and its sync
    /// failed (the system may have lost it, though it reads back well), then the store dropped.
    fn a_indexed_b_lost(dir: &Path) {
        let s = PackStore::open(dir).unwrap();
        put_r(&s, b"A, in the index").unwrap();
        s.flush().unwrap();
        put_r(&s, b"B, its sync failed").unwrap();
        s.fail_syncs.store(1, Ordering::SeqCst);
        assert!(s.sync().is_err(), "the planted sync fails");
    }

    /// (1) A failed sync: a second sync, a flush and a put never say saved.
    #[test]
    fn after_a_failed_sync_nothing_is_counted_saved() {
        let dir = folder("failed-sync");
        let s = PackStore::open(&dir).unwrap();
        put_r(&s, b"A").unwrap();
        s.sync().unwrap();
        put_r(&s, b"B").unwrap();
        s.fail_syncs.store(1, Ordering::SeqCst);
        assert!(s.sync().is_err(), "the planted sync fails");
        assert!(s.sync().is_err(), "a second sync never says saved");
        assert!(s.flush().is_err(), "nor a flush");
        assert!(put_r(&s, b"B").is_err(), "nor is B taken as held");
        assert!(put_r(&s, b"C").is_err(), "nor is anything new put");
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// (7) A sync or a flush by a store that is not yet the writer says nothing about B, whose sync
    /// failed before this open: B is still written again before it counts as held.
    #[test]
    fn a_sync_before_the_first_put_does_not_count_the_lost_record() {
        for (name, save) in [
            (
                "sync-first",
                PackStore::sync as fn(&PackStore) -> io::Result<()>,
            ),
            ("flush-first", PackStore::flush),
        ] {
            let dir = folder(name);
            a_indexed_b_lost(&dir);
            let s = PackStore::open(&dir).unwrap();
            assert!(
                !put_r(&s, b"A, in the index").unwrap().1,
                "held, nothing new"
            );
            save(&s).unwrap();
            assert!(!put_r(&s, b"B, its sync failed").unwrap().1);
            let again = s.rewritten.load(Ordering::SeqCst);
            assert_eq!(again, 1, "{name}: B written again");
            drop(s);
            all_present(&dir, &[b"A, in the index", b"B, its sync failed"]);
        }
    }

    /// (2) Opened again in the same process, B reads back well, but it is written again and
    /// synced before it counts as held.
    #[test]
    fn a_record_past_the_index_is_written_again_before_it_counts() {
        let dir = folder("written-again");
        a_indexed_b_lost(&dir);
        let s = PackStore::open(&dir).unwrap();
        assert_eq!(
            s.rewritten.load(Ordering::SeqCst),
            0,
            "an open writes nothing"
        );
        let (_, new) = put_r(&s, b"B, its sync failed").unwrap();
        assert!(!new, "held once written again");
        assert_eq!(
            s.rewritten.load(Ordering::SeqCst),
            1,
            "B, and not A, written again"
        );
        s.sync().unwrap();
        drop(s);
        all_present(&dir, &[b"A, in the index", b"B, its sync failed"]);
    }

    /// (3) The sync after writing B again fails too: refused, and the next open does it all again.
    #[test]
    fn a_failed_sync_of_the_writing_again_is_refused_and_done_again() {
        let dir = folder("again-fails");
        a_indexed_b_lost(&dir);
        let s = PackStore::open(&dir).unwrap();
        s.fail_syncs.store(1, Ordering::SeqCst);
        assert!(put_r(&s, b"B, its sync failed").is_err());
        assert!(put_r(&s, b"D").is_err(), "broken: nothing is put");
        drop(s);
        let s = PackStore::open(&dir).unwrap();
        assert!(!put_r(&s, b"B, its sync failed").unwrap().1);
        assert_eq!(s.rewritten.load(Ordering::SeqCst), 1);
        put_r(&s, b"D").unwrap();
        s.sync().unwrap();
        drop(s);
        all_present(&dir, &[b"A, in the index", b"B, its sync failed", b"D"]);
    }

    /// (4) A stop while broken writes no index: the one before stays, so an open never trusts an
    /// index that names records a failed sync lost.
    #[test]
    fn a_stop_after_a_failed_sync_leaves_the_old_index() {
        let dir = folder("broken-stop");
        let s = PackStore::open(&dir).unwrap();
        put_r(&s, b"A, in the index").unwrap();
        s.flush().unwrap();
        let before = fs::read(dir.join("index")).unwrap();
        put_r(&s, b"B, its sync failed").unwrap();
        s.fail_syncs.store(1, Ordering::SeqCst);
        assert!(s.sync().is_err());
        drop(s);
        assert_eq!(fs::read(dir.join("index")).unwrap(), before);
        let _ = fs::remove_dir_all(&dir);
    }

    /// (5) An opener without the writer lock counts a piece before the index's end as held, and
    /// refuses one past it by name: only the writer may write it again.
    #[test]
    fn an_opener_without_the_lock_counts_only_what_is_before_the_index() {
        let dir = folder("no-lock-counts");
        let a = PackStore::open(&dir).unwrap();
        put_r(&a, b"A, in the index").unwrap();
        a.flush().unwrap();
        put_r(&a, b"B, past it").unwrap();
        a.sync().unwrap();
        let b = PackStore::open(&dir).unwrap();
        assert!(!put_r(&b, b"A, in the index").unwrap().1, "held");
        let refused = put_r(&b, b"B, past it").unwrap_err();
        assert!(
            matches!(refused, StoreError::BackendFailure(why) if why.contains("another program")),
            "refused by name, not {refused:?}"
        );
        drop((a, b));
        let _ = fs::remove_dir_all(&dir);
    }

    /// (6) A damaged record past the index is not written again, and does not count as held.
    #[test]
    fn a_damaged_record_is_not_written_again() {
        let dir = folder("damaged-not-again");
        let s = PackStore::open(&dir).unwrap();
        put_r(&s, b"A, in the index").unwrap();
        s.flush().unwrap();
        let (off, _) = put_r(&s, b"B, to be damaged").unwrap();
        put_r(&s, b"C, whole").unwrap();
        s.sync().unwrap();
        kill(s, &dir);
        let f = OpenOptions::new()
            .write(true)
            .open(dir.join("pack"))
            .unwrap();
        write_at(&f, b"b", off).unwrap();
        drop(f);
        let s = PackStore::open(&dir).unwrap();
        put_r(&s, b"D").unwrap();
        assert_eq!(
            s.rewritten.load(Ordering::SeqCst),
            1,
            "C alone is written again"
        );
        assert!(
            put_r(&s, b"B, to be damaged").unwrap().1,
            "B is put anew, not taken as held"
        );
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Where the index on disk says the pack ended when it was written; None with no index.
    fn index_end(dir: &Path) -> Option<u64> {
        let b = fs::read(dir.join("index")).ok()?;
        Some(u64::from_le_bytes(b[8..16].try_into().unwrap()))
    }

    /// What a killed program leaves: the store gone with no stop of its own, so its index is the
    /// last one written before. The tests drop the store and then put that index back.
    fn kill(s: PackStore, dir: &Path) {
        let before = fs::read(dir.join("index")).ok();
        drop(s);
        match before {
            Some(b) => fs::write(dir.join("index"), b).unwrap(),
            None => {
                let _ = fs::remove_file(dir.join("index"));
            }
        }
    }

    /// A guest that flushes after every small write: 1,000 syncs write no index, and every piece
    /// is still there after a stop with no index (read again past it and checked).
    #[test]
    fn a_thousand_small_syncs_write_no_index_and_keep_every_piece() {
        let dir = folder("small-syncs");
        let pieces: Vec<Vec<u8>> = (0u32..1000)
            .map(|i| format!("page {i}").into_bytes())
            .collect();
        {
            let s = PackStore::open(&dir).unwrap();
            for p in &pieces {
                s.put("blake3", p).unwrap();
                s.sync().unwrap();
            }
            assert_eq!(index_end(&dir), None, "a save writes no index");
            kill(s, &dir);
        }
        let s = PackStore::open(&dir).unwrap();
        assert_eq!(index_end(&dir), None, "the kill left no index");
        for p in &pieces {
            let k = hologram_space::kappa::address_bytes(p);
            assert_eq!(&*s.get(&k).unwrap().unwrap(), &p[..]);
        }
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A stop in the middle of writing the index leaves a part of `index.tmp` beside the old index:
    /// the open keeps the old one (it ends where the last whole index said), reads the records
    /// after it again, and finds every piece.
    #[test]
    fn a_stop_while_the_index_is_written_leaves_the_old_index() {
        let dir = folder("torn-index");
        let (first, later) = (b"first, indexed", b"later, synced");
        let end;
        {
            let s = PackStore::open(&dir).unwrap();
            s.put("blake3", first).unwrap();
            s.flush().unwrap();
            end = index_end(&dir).unwrap();
            s.put("blake3", later).unwrap();
            s.sync().unwrap();
            kill(s, &dir);
        }
        fs::write(dir.join("index.tmp"), &INDEX_MAGIC[..5]).unwrap();
        let s = PackStore::open(&dir).unwrap();
        assert_eq!(
            index_end(&dir),
            Some(end),
            "the old index, never a part of the new"
        );
        for p in [&first[..], &later[..]] {
            assert_eq!(
                &*s.get(&hologram_space::kappa::address_bytes(p))
                    .unwrap()
                    .unwrap(),
                p
            );
        }
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The price of writing again after a kill: 256 MiB of 4 KiB pages put and synced after the
    /// index, the program killed, then opened and one new piece put, which writes every record past
    /// the index again and syncs. Prints the seconds. Run by name: `--ignored --nocapture`.
    #[test]
    #[ignore = "a measurement of 256 MiB on disk"]
    fn measure_the_writing_again_after_a_kill() {
        let dir = std::env::var_os("HV_PACK_MEASURE_DIR").map_or_else(
            || folder("measure-again"),
            |d| PathBuf::from(d).join("measure-again"),
        );
        let _ = fs::remove_dir_all(&dir);
        let pages = (256u64 << 20) / 4096;
        {
            let s = PackStore::open(&dir).unwrap();
            s.put("blake3", b"in the index").unwrap();
            s.flush().unwrap();
            let mut page = vec![0u8; 4096];
            for i in 0..pages {
                page[..8].copy_from_slice(&i.to_le_bytes());
                s.put("blake3", &page).unwrap();
            }
            s.sync().unwrap();
            kill(s, &dir);
        }
        let s = PackStore::open(&dir).unwrap();
        let t = std::time::Instant::now();
        s.put("blake3", b"the first put after the kill").unwrap();
        let took = t.elapsed();
        println!(
            "MEASURE|records written again {}|pack bytes {}|first put {:.3} s",
            s.rewritten.load(Ordering::SeqCst),
            fs::metadata(dir.join("pack")).unwrap().len(),
            took.as_secs_f64()
        );
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The price of saving with no index: 1 GiB of 4 KiB pages, synced, the store dropped as a
    /// stop would leave it, then opened and one page asked by name, which reads every record after
    /// the index again. Prints the seconds. A measurement, run by name: `--ignored --nocapture`.
    #[test]
    #[ignore = "a measurement of 1 GiB on disk"]
    fn measure_an_open_after_one_gib_of_syncs() {
        // HV_PACK_MEASURE_DIR names a folder the run may fill with 1 GiB; else the temp folder.
        let dir = std::env::var_os("HV_PACK_MEASURE_DIR").map_or_else(
            || folder("measure-gib"),
            |d| PathBuf::from(d).join("measure-gib"),
        );
        let _ = fs::remove_dir_all(&dir);
        let pages = (1u64 << 30) / 4096;
        {
            let s = PackStore::open(&dir).unwrap();
            let mut page = vec![0u8; 4096];
            for i in 0..pages {
                page[..8].copy_from_slice(&i.to_le_bytes());
                s.put("blake3", &page).unwrap();
                if i % 64 == 63 {
                    s.sync().unwrap();
                }
            }
            s.sync().unwrap();
            assert_eq!(index_end(&dir), None);
            kill(s, &dir);
        }
        let mut page = vec![0u8; 4096];
        page[..8].copy_from_slice(&(pages - 1).to_le_bytes());
        let t = std::time::Instant::now();
        let s = PackStore::open(&dir).unwrap();
        let opened = t.elapsed();
        assert_eq!(
            &*s.get(&hologram_space::kappa::address_bytes(&page))
                .unwrap()
                .unwrap(),
            &page[..]
        );
        let found = t.elapsed();
        println!(
            "MEASURE|pages {pages}|pack bytes {}|open {:.3} s|open and first lookup by name {:.3} s",
            fs::metadata(dir.join("pack")).unwrap().len(),
            opened.as_secs_f64(),
            found.as_secs_f64()
        );
        drop(s);
        // The stop's cost: one more piece, then the stop writes the index. First with no index on
        // disk (a stop after a killed run reads the whole tail again), then with one.
        for case in ["after a kill, no index", "with an index"] {
            let s = PackStore::open(&dir).unwrap();
            s.put("blake3", case.as_bytes()).unwrap();
            let t = std::time::Instant::now();
            drop(s);
            println!("MEASURE|stop {case}|{:.3} s", t.elapsed().as_secs_f64());
            assert_eq!(
                index_end(&dir),
                Some(fs::metadata(dir.join("pack")).unwrap().len())
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// A stop without a sleep after saves: the index ends where the pack ends.
    #[test]
    fn a_stop_after_saves_writes_the_index() {
        let dir = folder("stop-writes");
        {
            let s = PackStore::open(&dir).unwrap();
            s.put("blake3", b"saved, then stopped").unwrap();
            s.sync().unwrap();
            assert_eq!(index_end(&dir), None);
        }
        assert_eq!(
            index_end(&dir),
            Some(fs::metadata(dir.join("pack")).unwrap().len())
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A stop with nothing put writes no index; a stop after a sleep's flush writes nothing more.
    #[test]
    fn a_stop_with_nothing_new_writes_nothing() {
        let dir = folder("stop-nothing");
        drop(PackStore::open(&dir).unwrap());
        assert_eq!(index_end(&dir), None);
        let s = PackStore::open(&dir).unwrap();
        s.put("blake3", b"before the sleep").unwrap();
        s.flush().unwrap();
        s.forget_index();
        // The sleep's index is taken away, so a write by the stop would show as a new one.
        fs::remove_file(dir.join("index")).unwrap();
        drop(s);
        assert!(
            !dir.join("index").exists(),
            "the stop after a sleep wrote again"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A sleep's flush still writes the whole index, whatever the syncs before it skipped.
    #[test]
    fn a_flush_after_syncs_writes_the_whole_index() {
        let dir = folder("flush-after-syncs");
        let s = PackStore::open(&dir).unwrap();
        s.put("blake3", b"before").unwrap();
        s.sync().unwrap();
        assert_eq!(index_end(&dir), None);
        s.flush().unwrap();
        assert_eq!(index_end(&dir), Some(s.end.load(Ordering::SeqCst)));
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Syncs, then a torn record: the reopen keeps every synced piece and cuts only the tear.
    #[test]
    fn synced_pieces_survive_a_torn_tail() {
        let dir = folder("sync-torn");
        let pieces: [&[u8]; 3] = [b"one", b"two", b"three"];
        {
            let s = PackStore::open(&dir).unwrap();
            for p in pieces {
                s.put("blake3", p).unwrap();
                s.sync().unwrap();
            }
            kill(s, &dir);
        }
        OpenOptions::new()
            .append(true)
            .open(dir.join("pack"))
            .unwrap()
            .write_all(&[9, 9])
            .unwrap();
        let s = PackStore::open(&dir).unwrap();
        for p in pieces {
            assert_eq!(
                &*s.get(&hologram_space::kappa::address_bytes(p))
                    .unwrap()
                    .unwrap(),
                p
            );
        }
        drop(s);
        let _ = fs::remove_dir_all(&dir);
    }
}
