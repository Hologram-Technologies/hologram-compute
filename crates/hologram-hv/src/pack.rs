//! A [`KappaStore`] for many small pieces: one append-only pack file and an index.
//!
//! A machine's sleep names tens of thousands of 4 KiB pages; one file per piece (the
//! [`hologram_store::file`] layout) would cost a create, an fsync and a rename each. Here a put
//! is an append to the pack (a 36-byte header — the BLAKE3 digest and the length — then the
//! bytes), a get is one positioned read, and [`PackStore::flush`] makes the whole batch durable
//! with one fsync and one index write. A pack that ends after its index (a crash between append
//! and flush) is recovered by scanning the tail on open, re-hashing every record found there.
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
use std::sync::atomic::{AtomicU64, Ordering};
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
        let covered = fs::File::open(dir.join("index")).ok().and_then(|mut f| {
            let mut h = [0u8; 16];
            f.read_exact(&mut h).ok()?;
            (&h[..8] == INDEX_MAGIC)
                .then(|| u64::from_le_bytes(h[8..16].try_into().unwrap_or_default()))
        });
        let (index, good, _) = if covered == Some(end) {
            (None, end, false)
        } else {
            let (i, good, tail) = load_index(&dir, &path, end)?;
            (Some(i), good, tail)
        };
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
        })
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
            let g = self
                .append
                .lock()
                .map_err(|_| io::Error::other("poisoned"))?;
            g.0.sync_data()?;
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

    /// Bytes appended to the pack since open (pieces only, headers excluded).
    pub fn bytes_written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }

    /// Bytes read out of the pack since open.
    pub fn bytes_read(&self) -> u64 {
        self.read.load(Ordering::Relaxed)
    }

    /// Where the piece named by `digest` is: its body's offset in the pack, and its length.
    pub fn locate(&self, digest: &[u8; 32]) -> Option<(u64, u32)> {
        self.with_index(|i| i.get(digest).copied()).ok().flatten()
    }

    /// Whether the piece named by `digest` is held.
    pub fn has_digest(&self, digest: &[u8; 32]) -> bool {
        self.locate(digest).is_some()
    }

    /// Put `bytes` already known to hash to `digest` (the caller hashed them): skips the second
    /// hash on the hot path of a sleep. Returns the body's offset and whether the piece was new.
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn put_hashed(&self, digest: &[u8; 32], bytes: &[u8]) -> Result<(u64, bool), StoreError> {
        if let Some(off) = self.held(digest) {
            return Ok((off, false));
        }
        let len = u32::try_from(bytes.len()).map_err(|_| StoreError::OutOfRange)?;
        let mut g = self
            .append
            .lock()
            .map_err(|_| StoreError::BackendFailure("pack"))?;
        // Another thread may have put it between the check and the lock.
        if let Some(off) = self.held(digest) {
            return Ok((off, false));
        }
        // One program writes to a store at a time: the first put takes the writer lock (the
        // system's own, released when the program ends, even killed) and then reads what another
        // program appended since this store opened, so its end is the pack's. `hvAppend` lets a
        // record go only with the lock held and the pack's length the end this store knows.
        let locked = self.take_writer(&mut g)?;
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
    fn held(&self, digest: &[u8; 32]) -> Option<u64> {
        let (off, len) = self.locate(digest)?;
        let copy = self.get_at(off, len as usize).ok()?;
        (blake3::hash(&copy).as_bytes() == digest).then_some(off)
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
        read_at(&self.pack, buf, off).map_err(|e| io_err(&e))?;
        self.read.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// The bytes named by `digest`, unverified (the caller checks them against the name).
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn get_digest(&self, digest: &[u8; 32]) -> Result<Option<Vec<u8>>, StoreError> {
        match self.locate(digest) {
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
            .ok_or_else(|| io::Error::other("manifest not stored"))?;
        let p = self.locator_path(manifest);
        fs::create_dir_all(p.parent().unwrap_or(&self.dir))?;
        let mut b = Vec::with_capacity(8 * (4 + offsets.len() + hot.len()));
        for v in [moff, u64::from(mlen), offsets.len() as u64]
            .into_iter()
            .chain(offsets.iter().copied())
            .chain([hot.len() as u64])
            .chain(hot.iter().copied())
        {
            b.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(p, b)
    }

    /// Record, after the locator of `manifest`, the κ of the disk's mark when the sleep was made,
    /// so a wake can tell whether the disk was saved since ([`crate::disk::wake_check`]).
    ///
    /// # Errors
    ///
    /// The filesystem's.
    pub fn mark_locator(&self, manifest: &KappaLabel71, mark: &KappaLabel71) -> io::Result<()> {
        let d = blake3_digest(mark).map_err(|_| io::Error::other("label"))?;
        OpenOptions::new()
            .append(true)
            .open(self.locator_path(manifest))?
            .write_all(&d)
    }

    /// The κ of the disk's mark recorded with the sleep `manifest`, if one was.
    #[must_use]
    pub fn locator_mark(&self, manifest: &KappaLabel71) -> Option<KappaLabel71> {
        let b = fs::read(self.locator_path(manifest)).ok()?;
        let word = |i: usize| -> Option<usize> {
            let w: [u8; 8] = b.get(i * 8..i * 8 + 8)?.try_into().ok()?;
            usize::try_from(u64::from_le_bytes(w)).ok()
        };
        let n = word(2)?;
        let h = word(3 + n)?;
        let tail = b.get((4 + n + h) * 8..)?;
        let d: [u8; 32] = tail.try_into().ok()?;
        Some(blake3_kappa(&d))
    }

    /// What [`PackStore::write_locator`] recorded for `manifest`, if this pack has it: the
    /// manifest's own bytes (unverified), the offsets, and the hot pages.
    #[must_use]
    pub fn read_locator(&self, manifest: &KappaLabel71) -> Option<(Vec<u8>, Vec<u64>, Vec<u64>)> {
        let b = fs::read(self.locator_path(manifest)).ok()?;
        let v: Vec<u64> = b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        let (moff, mlen, n) = (*v.first()?, *v.get(1)?, *v.get(2)? as usize);
        let offsets = v.get(3..3 + n)?.to_vec();
        let h = *v.get(3 + n)? as usize;
        let hot = v.get(4 + n..4 + n + h)?.to_vec();
        let man = self.get_at(moff, usize::try_from(mlen).ok()?).ok()?;
        Some((man, offsets, hot))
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

    fn contains(&self, kappa: &KappaLabel71) -> bool {
        blake3_digest(kappa).is_ok_and(|d| self.has_digest(&d))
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
                s.read_locator(&k1),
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

    /// A sleep's mark, after its locator: the locator still reads the same; an old locator, or a
    /// tail that is not 32 bytes, reads as unmarked and never past the end.
    #[test]
    fn a_locator_mark_and_old_locators() {
        let dir = std::env::temp_dir().join(format!("hv-pack-mark-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let s = PackStore::open(&dir).unwrap();
        let k = s.put("blake3", b"a sleep").unwrap();
        s.write_locator(&k, &[11, 12], &[3]).unwrap();
        assert_eq!(s.locator_mark(&k), None, "an old locator is unmarked");
        let mark = hologram_space::kappa::address_bytes(b"a mark");
        s.mark_locator(&k, &mark).unwrap();
        assert_eq!(s.locator_mark(&k), Some(mark));
        assert_eq!(
            s.read_locator(&k),
            Some((b"a sleep".to_vec(), vec![11, 12], vec![3])),
            "a marked locator reads the same"
        );
        let path = s.locator_path(&k);
        let whole = fs::read(&path).unwrap();
        for cut in [whole.len() - 1, whole.len() + 1] {
            let mut b = whole.clone();
            b.resize(cut, 0);
            fs::write(&path, &b).unwrap();
            assert_eq!(
                s.locator_mark(&k),
                None,
                "a tail of {} bytes",
                cut + 32 - whole.len()
            );
        }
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
}
