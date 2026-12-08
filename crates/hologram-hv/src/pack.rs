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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use hologram_space::piece::{blake3_digest, blake3_kappa};
use hologram_space::{Bytes, KappaLabel71, KappaStore, StoreError};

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
    /// Whether this store has taken the pack's writer lock (its first put does).
    writer: AtomicBool,
    written: AtomicU64,
    read: AtomicU64,
}

fn load_index(dir: &Path, pack_path: &Path, end: u64) -> io::Result<(Index, u64)> {
    let mut index = HashMap::new();
    let mut covered = 0u64;
    if let Ok(bytes) = fs::read(dir.join("index")) {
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
    io::Seek::seek(&mut f, io::SeekFrom::Start(at))?;
    let mut f = io::BufReader::new(f);
    loop {
        let mut h = [0u8; HEADER as usize];
        if f.read_exact(&mut h).is_err() {
            break;
        }
        let len = u32::from_le_bytes(h[32..36].try_into().unwrap_or_default());
        let mut body = vec![0u8; len as usize];
        if f.read_exact(&mut body).is_err() {
            break;
        }
        let d: [u8; 32] = h[..32].try_into().unwrap_or_default();
        if *blake3::hash(&body).as_bytes() != d {
            break;
        }
        index.insert(d, (at + HEADER, len));
        at += HEADER + u64::from(len);
    }
    Ok((index, at))
}

impl PackStore {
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
        let (index, good) = if covered == Some(end) {
            (None, end)
        } else {
            let (i, good) = load_index(&dir, &path, end)?;
            (Some(i), good)
        };
        if good < end {
            // A torn tail: cut it, so the next append starts on a record boundary.
            // (On Windows an append-only handle cannot truncate, so a write handle does it.)
            OpenOptions::new().write(true).open(&path)?.set_len(good)?;
        }
        Ok(Self {
            dir,
            pack,
            append: Mutex::new((append, good)),
            index: RwLock::new(index),
            recent: Mutex::new(Vec::new()),
            pins: Mutex::new(HashSet::new()),
            writer: AtomicBool::new(false),
            written: AtomicU64::new(0),
            read: AtomicU64::new(0),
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
            let end = self
                .append
                .lock()
                .map_err(|_| StoreError::BackendFailure("pack"))?
                .1;
            let (mut i, _) =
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

    /// Drop the in-memory index (it is read again when next needed).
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
        if let Some((off, _)) = self.locate(digest) {
            return Ok((off, false));
        }
        let len = u32::try_from(bytes.len()).map_err(|_| StoreError::OutOfRange)?;
        let mut g = self
            .append
            .lock()
            .map_err(|_| StoreError::BackendFailure("pack"))?;
        // Another thread may have put it between the check and the lock.
        if let Some((off, _)) = self.locate(digest) {
            return Ok((off, false));
        }
        // A pack has one writer. Each store appends from where the pack ended when it was
        // opened, so a second writer's index would name the wrong bytes: its pieces would be
        // lost with no error until something read them. The first put takes the pack's lock
        // for as long as this store is open, and every put holds the pack to the length this
        // store left it at.
        #[cfg(unix)]
        if !self.writer.load(Ordering::Relaxed) {
            g.0.try_lock()
                .map_err(|_| StoreError::BackendFailure("another writer has this store"))?;
            self.writer.store(true, Ordering::Relaxed);
        }
        if g.0.metadata().map_err(|e| io_err(&e))?.len() != g.1 {
            return Err(StoreError::BackendFailure(
                "this store was written by another since it was opened",
            ));
        }
        let mut rec = Vec::with_capacity(HEADER as usize + bytes.len());
        rec.extend_from_slice(digest);
        rec.extend_from_slice(&len.to_le_bytes());
        rec.extend_from_slice(bytes);
        g.0.write_all(&rec).map_err(|e| io_err(&e))?;
        let off = g.1 + HEADER;
        g.1 += rec.len() as u64;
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
        self.append.lock().map(|g| g.1).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_writer_is_refused_and_nothing_of_the_first_is_lost() {
        let dir = std::env::temp_dir().join(format!("hv-pack-two-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let first = PackStore::open(&dir).unwrap();
        let second = PackStore::open(&dir).unwrap();
        let page = b"the first writer's page";
        let (off, _) = first
            .put_hashed(blake3::hash(page).as_bytes(), page)
            .unwrap();
        // The second store opened before that put: it is refused, at once and by name.
        assert!(matches!(
            second.put("blake3", b"the second writer's page"),
            Err(StoreError::BackendFailure(_))
        ));
        // So is one that opens afterwards, while the first is still open (the lock is Unix's).
        #[cfg(unix)]
        assert!(PackStore::open(&dir)
            .unwrap()
            .put("blake3", b"a third")
            .is_err());
        first.flush().unwrap();
        drop(first);
        drop(second);
        // With the first closed the store has no writer: another may write, and reads both.
        let later = PackStore::open(&dir).unwrap();
        assert_eq!(later.get_at(off, page.len()).unwrap(), page);
        later.put("blake3", b"a later writer's page").unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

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
        let _ = fs::remove_dir_all(&dir);
    }
}
