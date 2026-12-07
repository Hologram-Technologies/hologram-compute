use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

// 9P2000.L message types.
const RLERROR: u8 = 7;
const TSTATFS: u8 = 8;
const TLOPEN: u8 = 12;
const TLCREATE: u8 = 14;
const TGETATTR: u8 = 24;
const TSETATTR: u8 = 26;
const TREADDIR: u8 = 40;
const TRENAMEAT: u8 = 74;
const TUNLINKAT: u8 = 76;
const TMKDIR: u8 = 72;

// `Tsetattr.valid` bits (9P2000.L) — which attributes the request changes.
const SETATTR_MODE: u32 = 0x0000_0001;
const SETATTR_SIZE: u32 = 0x0000_0008;
// The mode's file-type bits (preserved when only permissions change).
const S_IFMT: u32 = 0xf000;
const TVERSION: u8 = 100;
const TATTACH: u8 = 104;
const TFLUSH: u8 = 108;
const TWALK: u8 = 110;
const TREAD: u8 = 116;
const TWRITE: u8 = 118;
const TCLUNK: u8 = 120;

// POSIX file-type bits.
const S_IFDIR: u32 = 0x4000;
const S_IFREG: u32 = 0x8000;
// Directory-entry types.
const DT_DIR: u8 = 4;
const DT_REG: u8 = 8;
// errno values the backend returns.
const ENOENT: u32 = 2;
const EINVAL: u32 = 22;
const EFBIG: u32 = 27;
const ENOSPC: u32 = 28;
const EOPNOTSUPP: u32 = 95;

/// Per-workspace byte quota for the 9p backend. A guest `Twrite` may not grow
/// the workspace beyond this; a single write whose `offset + count` exceeds it
/// is rejected (`EFBIG`/`ENOSPC`) rather than letting a guest-controlled
/// offset balloon host RAM by resizing an inode's backing `Vec`.
const WORKSPACE_QUOTA_BYTES: usize = 1usize << 30; // 1 GiB

/// A backend inode: a directory (name → child inode) or a file (bytes).
struct Inode {
    is_dir: bool,
    mode: u32,
    data: Vec<u8>,
    children: BTreeMap<String, u64>,
}

/// The shared workspace filesystem. Inode 1 is the root directory.
pub struct Fs9p {
    inodes: BTreeMap<u64, Inode>,
    next: u64,
    /// Bytes backing all file inodes, kept as they change, so a `Twrite`
    /// checks the quota without walking every inode.
    bytes: usize,
}

impl Default for Fs9p {
    fn default() -> Self {
        Self::new()
    }
}

impl Fs9p {
    /// A new filesystem with an empty root directory.
    pub fn new() -> Self {
        let mut inodes = BTreeMap::new();
        inodes.insert(
            1,
            Inode {
                is_dir: true,
                mode: S_IFDIR | 0o755,
                data: Vec::new(),
                children: BTreeMap::new(),
            },
        );
        Fs9p {
            inodes,
            next: 2,
            bytes: 0,
        }
    }

    /// Total bytes backing all file inodes — the live workspace footprint a
    /// guest `Twrite` is bounded against ([`WORKSPACE_QUOTA_BYTES`]).
    fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// The same total, counted inode by inode (what `bytes` must equal).
    #[cfg(test)]
    fn counted_bytes(&self) -> usize {
        self.inodes
            .values()
            .map(|n| n.data.len())
            .fold(0usize, |a, b| a.saturating_add(b))
    }

    /// Seed a regular file `name` in the root with `data` — content
    /// holospaces places on the share for the guest to read.
    pub fn seed_file(&mut self, name: &str, data: &[u8]) {
        self.bytes = self.bytes.saturating_add(data.len());
        let id = self.next;
        self.next += 1;
        self.inodes.insert(
            id,
            Inode {
                is_dir: false,
                mode: S_IFREG | 0o644,
                data: data.to_vec(),
                children: BTreeMap::new(),
            },
        );
        self.inodes
            .get_mut(&1)
            .unwrap()
            .children
            .insert(name.into(), id);
    }

    /// Read a root file's bytes back (what the guest wrote) — how holospaces
    /// observes the guest's edits to the shared workspace.
    pub fn read_file(&self, name: &str) -> Option<&[u8]> {
        let id = *self.inodes.get(&1)?.children.get(name)?;
        let n = self.inodes.get(&id)?;
        (!n.is_dir).then_some(n.data.as_slice())
    }

    /// List the root directory — `(name, is_dir, size)` per entry. The
    /// editor-side enumeration of the shared workspace (the workbench's
    /// `FileSystemProvider.readDirectory`; `CC-17`).
    pub fn list_root(&self) -> Vec<(String, bool, usize)> {
        let mut out = Vec::new();
        if let Some(root) = self.inodes.get(&1) {
            for (name, &id) in &root.children {
                if let Some(n) = self.inodes.get(&id) {
                    out.push((name.clone(), n.is_dir, n.data.len()));
                }
            }
        }
        out
    }

    /// Serialize the filesystem into a machine snapshot — every inode (the
    /// `BTreeMap` iterates in id order, and each inode's children in name
    /// order, so the bytes are deterministic and the snapshot κ reproducible,
    /// Law L1). The dual of [`from_snapshot`].
    pub fn snapshot_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.next.to_le_bytes());
        out.extend_from_slice(&(self.inodes.len() as u64).to_le_bytes());
        for (id, node) in &self.inodes {
            out.extend_from_slice(&id.to_le_bytes());
            out.push(u8::from(node.is_dir));
            out.extend_from_slice(&node.mode.to_le_bytes());
            out.extend_from_slice(&(node.data.len() as u64).to_le_bytes());
            out.extend_from_slice(&node.data);
            out.extend_from_slice(&(node.children.len() as u64).to_le_bytes());
            for (name, child) in &node.children {
                out.extend_from_slice(&(name.len() as u64).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(&child.to_le_bytes());
            }
        }
    }

    /// Reconstruct a filesystem from snapshot bytes (the inverse of
    /// [`Fs9p::snapshot_into`]).
    ///
    /// # Errors
    ///
    /// [`super::SnapshotError`] if the bytes are truncated or a path name is
    /// not valid UTF-8.
    pub fn restore(r: &mut super::SnapshotReader) -> Result<Self, super::SnapshotError> {
        let next = r.u64()?;
        let count = r.u64()?;
        let mut inodes = BTreeMap::new();
        for _ in 0..count {
            let id = r.u64()?;
            let is_dir = r.u8()? != 0;
            let mode = r.u32()?;
            let data_len = r.u64()? as usize;
            let data = r.bytes(data_len)?.to_vec();
            let nchild = r.u64()?;
            let mut children = BTreeMap::new();
            for _ in 0..nchild {
                let name_len = r.u64()? as usize;
                let name = String::from_utf8(r.bytes(name_len)?.to_vec())
                    .map_err(|_| super::SnapshotError::Malformed)?;
                children.insert(name, r.u64()?);
            }
            inodes.insert(
                id,
                Inode {
                    is_dir,
                    mode,
                    data,
                    children,
                },
            );
        }
        let bytes = inodes
            .values()
            .map(|n: &Inode| n.data.len())
            .fold(0usize, |a, b| a.saturating_add(b));
        Ok(Fs9p {
            inodes,
            next,
            bytes,
        })
    }

    /// Write a root file (update in place, or create) — the editor saving
    /// into the *same* shared content the guest OS reads over `virtio-9p`
    /// (one content, Law L1; the workbench's `FileSystemProvider.writeFile`,
    /// `CC-17`). Returns the bytes' content address (κ on the blake3 axis) —
    /// the file's identity (Law L1/L2).
    pub fn write_file(&mut self, name: &str, data: &[u8]) {
        if let Some(&id) = self.inodes.get(&1).and_then(|r| r.children.get(name)) {
            if let Some(n) = self.inodes.get_mut(&id) {
                if !n.is_dir {
                    self.bytes = self.bytes - n.data.len() + data.len();
                    n.data = data.to_vec();
                    return;
                }
            }
        }
        let id = self.alloc(false, S_IFREG | 0o644);
        self.inodes.get_mut(&id).unwrap().data = data.to_vec();
        self.bytes += data.len();
        self.inodes
            .get_mut(&1)
            .unwrap()
            .children
            .insert(name.into(), id);
    }

    fn alloc(&mut self, is_dir: bool, mode: u32) -> u64 {
        let id = self.next;
        self.next += 1;
        self.inodes.insert(
            id,
            Inode {
                is_dir,
                mode,
                data: Vec::new(),
                children: BTreeMap::new(),
            },
        );
        id
    }

    /// Recursively drop an inode and its whole subtree (a removed directory's
    /// descendants), so an unlinked tree leaves no orphaned inodes.
    fn free_subtree(&mut self, id: u64) {
        if let Some(node) = self.inodes.remove(&id) {
            self.bytes -= node.data.len();
            for child in node.children.values() {
                self.free_subtree(*child);
            }
        }
    }

    /// Delete a root entry (and its subtree) — the editor removing a file or
    /// folder from the shared workspace (`FileSystemProvider.delete`, `CC-17`),
    /// the host-side dual of `Tunlinkat`. `true` if it existed.
    pub fn delete_file(&mut self, name: &str) -> bool {
        let Some(id) = self
            .inodes
            .get_mut(&1)
            .and_then(|r| r.children.remove(name))
        else {
            return false;
        };
        self.free_subtree(id);
        true
    }

    /// Rename a root entry — the editor moving a file or folder in the shared
    /// workspace (`FileSystemProvider.rename`, `CC-17`), the host-side dual of
    /// `Trenameat`. `true` if the source existed.
    pub fn rename(&mut self, from: &str, to: &str) -> bool {
        let Some(id) = self
            .inodes
            .get_mut(&1)
            .and_then(|r| r.children.remove(from))
        else {
            return false;
        };
        if let Some(displaced) = self
            .inodes
            .get_mut(&1)
            .and_then(|r| r.children.insert(to.into(), id))
        {
            self.free_subtree(displaced);
        }
        true
    }

    /// Create a root directory — the editor making a new folder in the shared
    /// workspace (`FileSystemProvider.createDirectory`, `CC-17`), the host-side
    /// dual of `Tmkdir`. A no-op if a directory of that name already exists.
    pub fn make_dir(&mut self, name: &str) {
        if let Some(&id) = self.inodes.get(&1).and_then(|r| r.children.get(name)) {
            if self.inodes.get(&id).is_some_and(|n| n.is_dir) {
                return;
            }
        }
        let id = self.alloc(true, S_IFDIR | 0o755);
        self.inodes
            .get_mut(&1)
            .unwrap()
            .children
            .insert(name.into(), id);
    }

    // ── Nested-path API (`CC-15` parity with the guest's `Twalk`/`Tcreate`) ──
    //
    // The flat helpers above operate only on the root directory; a real
    // repository (a `.git` object tree, `src/…` sources) is *nested*. These
    // walk the same inode tree the guest's 9P server walks (by `children`
    // name), so a tree the host writes here is the *same content* the guest
    // reads over `virtio-9p`, and vice-versa (one content, Law L1) — the
    // substrate primitive the Source Control provider (`CC-51`) builds on.
    // Paths are POSIX, relative to the share root; empty and `.` components
    // are ignored.

    /// Split a path into its non-empty, non-`.` components.
    fn split_components(path: &str) -> impl Iterator<Item = &str> {
        path.split('/').filter(|c| !c.is_empty() && *c != ".")
    }

    /// The parent-directory path and final component of `path`
    /// (`("a/b", "c")` for `a/b/c`; `("", "c")` for `c`). `None` final
    /// component for an empty path.
    fn split_parent(path: &str) -> (&str, Option<&str>) {
        let trimmed = path.trim_end_matches('/');
        match trimmed.rfind('/') {
            Some(i) => {
                let last = &trimmed[i + 1..];
                (&trimmed[..i], (!last.is_empty()).then_some(last))
            }
            None => ("", (!trimmed.is_empty()).then_some(trimmed)),
        }
    }

    /// Resolve a path to its inode id, walking from the root. `None` if any
    /// component is missing or a non-final component is not a directory.
    fn resolve_path(&self, path: &str) -> Option<u64> {
        let mut id = 1u64;
        for comp in Self::split_components(path) {
            let node = self.inodes.get(&id)?;
            if !node.is_dir {
                return None;
            }
            id = *node.children.get(comp)?;
        }
        Some(id)
    }

    /// Ensure the directory at `path` exists, creating every parent (`mkdir
    /// -p`). A non-directory occupying a path component is replaced by a
    /// directory (the caller is creating a tree). Returns the directory id.
    fn ensure_dir(&mut self, path: &str) -> u64 {
        let mut id = 1u64;
        for comp in Self::split_components(path) {
            let existing = self
                .inodes
                .get(&id)
                .and_then(|n| n.children.get(comp))
                .copied();
            id = match existing {
                Some(child) if self.inodes.get(&child).is_some_and(|n| n.is_dir) => child,
                other => {
                    if let Some(child) = other {
                        self.free_subtree(child);
                    }
                    let nid = self.alloc(true, S_IFDIR | 0o755);
                    self.inodes
                        .get_mut(&id)
                        .unwrap()
                        .children
                        .insert(comp.into(), nid);
                    nid
                }
            };
        }
        id
    }

    /// Read a file by nested path. `None` if absent or a directory.
    pub fn read_path(&self, path: &str) -> Option<&[u8]> {
        let id = self.resolve_path(path)?;
        let n = self.inodes.get(&id)?;
        (!n.is_dir).then_some(n.data.as_slice())
    }

    /// Stat a path: `(is_dir, size)`. `None` if absent.
    pub fn stat_path(&self, path: &str) -> Option<(bool, usize)> {
        let id = self.resolve_path(path)?;
        let n = self.inodes.get(&id)?;
        Some((n.is_dir, n.data.len()))
    }

    /// List a directory by nested path — `(name, is_dir, size)` per entry,
    /// in name order. `None` if the path is absent or not a directory.
    pub fn list_path(&self, path: &str) -> Option<Vec<(String, bool, usize)>> {
        let id = self.resolve_path(path)?;
        let node = self.inodes.get(&id)?;
        if !node.is_dir {
            return None;
        }
        let mut out = Vec::new();
        for (name, &cid) in &node.children {
            if let Some(c) = self.inodes.get(&cid) {
                out.push((name.clone(), c.is_dir, c.data.len()));
            }
        }
        Some(out)
    }

    /// Write a file at a nested path, creating parent directories (`mkdir
    /// -p` + write). A directory occupying the target name is replaced by the
    /// file.
    pub fn write_path(&mut self, path: &str, data: &[u8]) {
        let (dir, Some(file)) = Self::split_parent(path) else {
            return;
        };
        let parent = self.ensure_dir(dir);
        let existing = self
            .inodes
            .get(&parent)
            .and_then(|n| n.children.get(file))
            .copied();
        match existing {
            Some(cid) if self.inodes.get(&cid).is_some_and(|n| !n.is_dir) => {
                let n = self.inodes.get_mut(&cid).unwrap();
                self.bytes = self.bytes - n.data.len() + data.len();
                n.data = data.to_vec();
            }
            other => {
                if let Some(cid) = other {
                    self.free_subtree(cid);
                }
                let nid = self.alloc(false, S_IFREG | 0o644);
                self.inodes.get_mut(&nid).unwrap().data = data.to_vec();
                self.bytes += data.len();
                self.inodes
                    .get_mut(&parent)
                    .unwrap()
                    .children
                    .insert(file.into(), nid);
            }
        }
    }

    /// `mkdir -p` at a nested path.
    pub fn make_dir_path(&mut self, path: &str) {
        self.ensure_dir(path);
    }

    /// Delete a file or directory subtree at a nested path. `true` if it
    /// existed.
    pub fn delete_path(&mut self, path: &str) -> bool {
        let (dir, Some(file)) = Self::split_parent(path) else {
            return false;
        };
        let Some(parent) = self.resolve_path(dir) else {
            return false;
        };
        let Some(cid) = self
            .inodes
            .get_mut(&parent)
            .and_then(|n| n.children.remove(file))
        else {
            return false;
        };
        self.free_subtree(cid);
        true
    }

    /// Rename a nested path, creating the destination's parent directories.
    /// `true` if the source existed; a displaced destination subtree is freed.
    pub fn rename_path(&mut self, from: &str, to: &str) -> bool {
        let (fdir, Some(fname)) = Self::split_parent(from) else {
            return false;
        };
        let Some(fparent) = self.resolve_path(fdir) else {
            return false;
        };
        let Some(id) = self
            .inodes
            .get_mut(&fparent)
            .and_then(|n| n.children.remove(fname))
        else {
            return false;
        };
        let (tdir, Some(tname)) = Self::split_parent(to) else {
            return false;
        };
        let tparent = self.ensure_dir(tdir);
        if let Some(displaced) = self
            .inodes
            .get_mut(&tparent)
            .unwrap()
            .children
            .insert(tname.into(), id)
        {
            self.free_subtree(displaced);
        }
        true
    }
}

/// A little-endian cursor over a 9P message body.
struct R<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> R<'a> {
    fn new(b: &'a [u8]) -> Self {
        R { b, p: 0 }
    }
    fn u8(&mut self) -> u8 {
        let v = self.b.get(self.p).copied().unwrap_or(0);
        self.p += 1;
        v
    }
    fn u16(&mut self) -> u16 {
        let mut a = [0u8; 2];
        a.copy_from_slice(self.b.get(self.p..self.p + 2).unwrap_or(&[0, 0]));
        self.p += 2;
        u16::from_le_bytes(a)
    }
    fn u32(&mut self) -> u32 {
        let mut a = [0u8; 4];
        if let Some(s) = self.b.get(self.p..self.p + 4) {
            a.copy_from_slice(s);
        }
        self.p += 4;
        u32::from_le_bytes(a)
    }
    fn u64(&mut self) -> u64 {
        let mut a = [0u8; 8];
        if let Some(s) = self.b.get(self.p..self.p + 8) {
            a.copy_from_slice(s);
        }
        self.p += 8;
        u64::from_le_bytes(a)
    }
    fn str(&mut self) -> String {
        let n = self.u16() as usize;
        let s = self.b.get(self.p..self.p + n).unwrap_or(&[]);
        self.p += n;
        String::from_utf8_lossy(s).into_owned()
    }
    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let s = self.b.get(self.p..self.p + n).unwrap_or(&[]);
        self.p += n;
        s
    }
}

/// A little-endian 9P message body builder.
struct W(Vec<u8>);
impl W {
    fn new() -> Self {
        W(Vec::new())
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u16(s.len() as u16);
        self.0.extend_from_slice(s.as_bytes());
    }
    /// A `qid[13]`: type, version, path.
    fn qid(&mut self, is_dir: bool, path: u64) {
        self.u8(if is_dir { 0x80 } else { 0x00 });
        self.u32(0);
        self.u64(path);
    }
}

/// Wrap a reply body in the `size[4] type[1] tag[2] body` envelope.
fn envelope(rtype: u8, tag: u16, body: &[u8]) -> Vec<u8> {
    let size = 7 + body.len() as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_le_bytes());
    out.push(rtype);
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(body);
    out
}

fn rlerror(tag: u16, ecode: u32) -> Vec<u8> {
    let mut w = W::new();
    w.u32(ecode);
    envelope(RLERROR, tag, &w.0)
}

/// The dual of [`Fs9p::snapshot_into`] over plain bytes, for hosts outside this crate.
pub fn from_snapshot(bytes: &[u8]) -> Option<Fs9p> {
    Fs9p::restore(&mut super::SnapshotReader::new(bytes)).ok()
}

/// Handle one T-message against `fs`/`fids`, returning the R-message bytes.
pub fn handle(fs: &mut Fs9p, fids: &mut BTreeMap<u32, u64>, msg: &[u8]) -> Vec<u8> {
    let mut r = R::new(msg);
    let _size = r.u32();
    let ttype = r.u8();
    let tag = r.u16();

    match ttype {
        TVERSION => {
            let msize = r.u32();
            let _ver = r.str();
            let mut w = W::new();
            w.u32(msize.min(64 * 1024));
            w.str("9P2000.L");
            envelope(TVERSION + 1, tag, &w.0)
        }
        TATTACH => {
            let fid = r.u32();
            fids.insert(fid, 1); // the root inode
            let mut w = W::new();
            w.qid(true, 1);
            envelope(TATTACH + 1, tag, &w.0)
        }
        TWALK => {
            let fid = r.u32();
            let newfid = r.u32();
            let nwname = r.u16() as usize;
            let Some(&start) = fids.get(&fid) else {
                return rlerror(tag, ENOENT);
            };
            let mut cur = start;
            let mut qids: Vec<(bool, u64)> = Vec::new();
            for i in 0..nwname {
                let name = r.str();
                let next = match fs.inodes.get(&cur) {
                    Some(n) if n.is_dir => resolve_child(n, &name),
                    _ => None,
                };
                match next {
                    Some(id) => {
                        cur = id;
                        let isd = fs.inodes.get(&id).map(|n| n.is_dir).unwrap_or(false);
                        qids.push((isd, id));
                    }
                    None => {
                        if i == 0 {
                            return rlerror(tag, ENOENT);
                        }
                        break; // partial walk
                    }
                }
            }
            if qids.len() == nwname {
                fids.insert(newfid, cur);
            }
            let mut w = W::new();
            w.u16(qids.len() as u16);
            for (isd, id) in &qids {
                w.qid(*isd, *id);
            }
            envelope(TWALK + 1, tag, &w.0)
        }
        TGETATTR => {
            let fid = r.u32();
            let _mask = r.u64();
            let Some(n) = fids.get(&fid).and_then(|id| fs.inodes.get(id)) else {
                return rlerror(tag, ENOENT);
            };
            let id = *fids.get(&fid).unwrap();
            let mut w = W::new();
            w.u64(0x0000_07ff); // valid: the basic fields
            w.qid(n.is_dir, id);
            w.u32(n.mode);
            w.u32(0); // uid
            w.u32(0); // gid
            w.u64(if n.is_dir { 2 } else { 1 }); // nlink
            w.u64(0); // rdev
            w.u64(n.data.len() as u64); // size
            w.u64(4096); // blksize
            w.u64(n.data.len().div_ceil(512) as u64); // blocks
            for _ in 0..8 {
                w.u64(0); // atime/mtime/ctime/btime sec+nsec
            }
            w.u64(0); // gen
            w.u64(0); // data_version
            envelope(TGETATTR + 1, tag, &w.0)
        }
        TLOPEN => {
            let fid = r.u32();
            let _flags = r.u32();
            let Some(&id) = fids.get(&fid) else {
                return rlerror(tag, ENOENT);
            };
            let isd = fs.inodes.get(&id).map(|n| n.is_dir).unwrap_or(false);
            let mut w = W::new();
            w.qid(isd, id);
            w.u32(0); // iounit (0 = no limit)
            envelope(TLOPEN + 1, tag, &w.0)
        }
        TLCREATE => {
            let dfid = r.u32();
            let name = r.str();
            let _flags = r.u32();
            let mode = r.u32();
            let _gid = r.u32();
            let Some(&dir) = fids.get(&dfid) else {
                return rlerror(tag, ENOENT);
            };
            let id = fs.alloc(false, S_IFREG | (mode & 0o7777));
            if let Some(d) = fs.inodes.get_mut(&dir) {
                d.children.insert(name, id);
            }
            fids.insert(dfid, id); // the fid now refers to the new file
            let mut w = W::new();
            w.qid(false, id);
            w.u32(0);
            envelope(TLCREATE + 1, tag, &w.0)
        }
        TMKDIR => {
            let dfid = r.u32();
            let name = r.str();
            let mode = r.u32();
            let _gid = r.u32();
            let Some(&dir) = fids.get(&dfid) else {
                return rlerror(tag, ENOENT);
            };
            let id = fs.alloc(true, S_IFDIR | (mode & 0o7777));
            if let Some(d) = fs.inodes.get_mut(&dir) {
                d.children.insert(name, id);
            }
            let mut w = W::new();
            w.qid(true, id);
            envelope(TMKDIR + 1, tag, &w.0)
        }
        TREAD => {
            let fid = r.u32();
            let offset = r.u64() as usize;
            let count = r.u32() as usize;
            let Some(n) = fids.get(&fid).and_then(|id| fs.inodes.get(id)) else {
                return rlerror(tag, ENOENT);
            };
            let slice = n.data.get(offset..).unwrap_or(&[]);
            let take = slice.len().min(count);
            let mut w = W::new();
            w.u32(take as u32);
            w.0.extend_from_slice(&slice[..take]);
            envelope(TREAD + 1, tag, &w.0)
        }
        TWRITE => {
            let fid = r.u32();
            let offset = r.u64() as usize;
            let count = r.u32() as usize;
            let data = r.bytes(count);
            let Some(&id) = fids.get(&fid) else {
                return rlerror(tag, ENOENT);
            };
            // The reader returns the actual body slice (empty on a truncated
            // message). A declared `count` that disagrees with the body length
            // is a malformed frame: reject it instead of panicking in
            // `copy_from_slice`, which would crash the guest's tab.
            if data.len() != count {
                return rlerror(tag, EINVAL);
            }
            // `offset` is guest-controlled; a sparse write at a huge offset
            // would resize the inode's backing Vec and balloon host RAM. Bound
            // the resulting size with checked arithmetic (no wasm32 overflow)
            // against the per-workspace quota, accounting for the growth this
            // write would add beyond the inode's current length.
            let Some(end) = offset.checked_add(count) else {
                return rlerror(tag, EFBIG);
            };
            let cur_len = fs.inodes.get(&id).map(|n| n.data.len()).unwrap_or(0);
            let growth = end.saturating_sub(cur_len);
            if end > WORKSPACE_QUOTA_BYTES
                || fs.total_bytes().saturating_add(growth) > WORKSPACE_QUOTA_BYTES
            {
                return rlerror(tag, ENOSPC);
            }
            if let Some(n) = fs.inodes.get_mut(&id) {
                if n.data.len() < end {
                    fs.bytes += end - n.data.len();
                    n.data.resize(end, 0);
                }
                n.data[offset..end].copy_from_slice(data);
            }
            let mut w = W::new();
            w.u32(count as u32);
            envelope(TWRITE + 1, tag, &w.0)
        }
        TREADDIR => {
            let fid = r.u32();
            let offset = r.u64();
            let count = r.u32() as usize;
            let Some(&id) = fids.get(&fid) else {
                return rlerror(tag, ENOENT);
            };
            let mut body = W::new();
            let mut entries: Vec<(String, u64, bool)> = Vec::new();
            if let Some(n) = fs.inodes.get(&id) {
                // "." and ".." then the children, with sequential cookies.
                entries.push((".".into(), id, true));
                entries.push(("..".into(), 1, true));
                for (name, cid) in &n.children {
                    let isd = fs.inodes.get(cid).map(|c| c.is_dir).unwrap_or(false);
                    entries.push((name.clone(), *cid, isd));
                }
            }
            let mut data = W::new();
            for (i, (name, cid, isd)) in entries.iter().enumerate() {
                let cookie = (i + 1) as u64;
                if cookie <= offset {
                    continue;
                }
                let mut e = W::new();
                e.qid(*isd, *cid);
                e.u64(cookie);
                e.u8(if *isd { DT_DIR } else { DT_REG });
                e.str(name);
                if data.0.len() + e.0.len() > count {
                    break;
                }
                data.0.extend_from_slice(&e.0);
            }
            body.u32(data.0.len() as u32);
            body.0.extend_from_slice(&data.0);
            envelope(TREADDIR + 1, tag, &body.0)
        }
        TCLUNK => {
            let fid = r.u32();
            fids.remove(&fid);
            envelope(TCLUNK + 1, tag, &[])
        }
        TSTATFS => {
            let _fid = r.u32();
            let mut w = W::new();
            w.u32(0x0102_1997); // f_type (V9FS_MAGIC)
            w.u32(4096); // bsize
            w.u64(1 << 20); // blocks
            w.u64(1 << 20); // bfree
            w.u64(1 << 20); // bavail
            w.u64(1 << 16); // files
            w.u64(1 << 16); // ffree
            w.u64(0); // fsid
            w.u32(255); // namelen
            envelope(TSTATFS + 1, tag, &w.0)
        }
        TSETATTR => {
            // Apply the attribute change so it persists (a guest `chmod +x`
            // on a workspace file is honoured, not silently dropped): update
            // the mode's permission bits and/or truncate to the new size, as
            // the `valid` mask selects.
            let fid = r.u32();
            let valid = r.u32();
            let mode = r.u32();
            let _uid = r.u32();
            let _gid = r.u32();
            let size = r.u64();
            let Some(&id) = fids.get(&fid) else {
                return rlerror(tag, ENOENT);
            };
            if let Some(n) = fs.inodes.get_mut(&id) {
                if valid & SETATTR_MODE != 0 {
                    n.mode = (n.mode & S_IFMT) | (mode & 0o7777);
                }
                if valid & SETATTR_SIZE != 0 && !n.is_dir {
                    fs.bytes = fs
                        .bytes
                        .saturating_sub(n.data.len())
                        .saturating_add(size as usize);
                    n.data.resize(size as usize, 0);
                }
            }
            envelope(TSETATTR + 1, tag, &[])
        }
        TUNLINKAT => {
            // Remove `name` from the directory `dfid` (a guest `rm` / `rmdir`
            // on the workspace) — honoured, not dropped.
            let dfid = r.u32();
            let name = r.str();
            let _flags = r.u32();
            let Some(&dir) = fids.get(&dfid) else {
                return rlerror(tag, ENOENT);
            };
            let child = fs
                .inodes
                .get(&dir)
                .and_then(|d| d.children.get(&name).copied());
            match child {
                Some(cid) => {
                    if let Some(d) = fs.inodes.get_mut(&dir) {
                        d.children.remove(&name);
                    }
                    fs.free_subtree(cid);
                    envelope(TUNLINKAT + 1, tag, &[])
                }
                None => rlerror(tag, ENOENT),
            }
        }
        TRENAMEAT => {
            // Move `oldname` under `olddirfid` to `newname` under `newdirfid`
            // (a guest `mv` on the workspace) — honoured, not dropped.
            let olddir = r.u32();
            let oldname = r.str();
            let newdir = r.u32();
            let newname = r.str();
            let (Some(&od), Some(&nd)) = (fids.get(&olddir), fids.get(&newdir)) else {
                return rlerror(tag, ENOENT);
            };
            let child = fs
                .inodes
                .get(&od)
                .and_then(|d| d.children.get(&oldname).copied());
            match child {
                Some(cid) => {
                    if let Some(d) = fs.inodes.get_mut(&od) {
                        d.children.remove(&oldname);
                    }
                    // Replace any existing target so a `mv -f` is faithful.
                    let displaced = fs
                        .inodes
                        .get_mut(&nd)
                        .and_then(|d| d.children.insert(newname, cid));
                    if let Some(old) = displaced {
                        fs.free_subtree(old);
                    }
                    envelope(TRENAMEAT + 1, tag, &[])
                }
                None => rlerror(tag, ENOENT),
            }
        }
        TFLUSH => envelope(TFLUSH + 1, tag, &[]),
        _ => rlerror(tag, EOPNOTSUPP),
    }
}

fn resolve_child(dir: &Inode, name: &str) -> Option<u64> {
    match name {
        "." => None, // handled by the caller's current fid
        _ => dir.children.get(name).copied(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Build a T-message envelope (`size[4] type[1] tag[2] body`).
    fn msg(ttype: u8, tag: u16, body: &[u8]) -> Vec<u8> {
        let size = 7 + body.len() as u32;
        let mut m = size.to_le_bytes().to_vec();
        m.push(ttype);
        m.extend_from_slice(&tag.to_le_bytes());
        m.extend_from_slice(body);
        m
    }
    fn rtype(reply: &[u8]) -> u8 {
        reply[4]
    }

    // Attach (root fid=1) and walk fid=1 → newfid=2 to a named root child.
    fn attach_and_walk(fs: &mut Fs9p, fids: &mut BTreeMap<u32, u64>, name: &str) {
        let mut att = W::new();
        att.u32(1); // fid
        att.u32(0); // afid
        att.str("u");
        att.str("");
        att.u32(0);
        handle(fs, fids, &msg(TATTACH, 0, &att.0));
        let mut wlk = W::new();
        wlk.u32(1); // fid (root)
        wlk.u32(2); // newfid
        wlk.u16(1); // nwname
        wlk.str(name);
        handle(fs, fids, &msg(TWALK, 0, &wlk.0));
    }

    #[test]
    fn tsetattr_persists_a_mode_change() {
        let mut fs = Fs9p::new();
        fs.seed_file("script.sh", b"#!/bin/sh\n");
        let mut fids = BTreeMap::new();
        attach_and_walk(&mut fs, &mut fids, "script.sh");
        // chmod 0755 on fid 2.
        let mut b = W::new();
        b.u32(2); // fid
        b.u32(SETATTR_MODE); // valid: mode only
        b.u32(0o755); // mode
        b.u32(0); // uid
        b.u32(0); // gid
        b.u64(0); // size
        for _ in 0..4 {
            b.u64(0); // atime/mtime sec+nsec
        }
        let reply = handle(&mut fs, &mut fids, &msg(TSETATTR, 0, &b.0));
        assert_eq!(rtype(&reply), TSETATTR + 1);
        // Tgetattr: mode is at body offset 8 (valid u64) + 13 (qid) = 21.
        let mut g = W::new();
        g.u32(2);
        g.u64(0x07ff);
        let attr = handle(&mut fs, &mut fids, &msg(TGETATTR, 0, &g.0));
        let mode_off = 7 + 8 + 13;
        let mode = u32::from_le_bytes(attr[mode_off..mode_off + 4].try_into().unwrap());
        assert_eq!(mode & 0o7777, 0o755, "the chmod persisted (not dropped)");
        assert_eq!(mode & S_IFMT, S_IFREG, "the file-type bits are preserved");
    }

    #[test]
    fn tunlinkat_removes_a_root_entry() {
        let mut fs = Fs9p::new();
        fs.seed_file("gone.txt", b"x");
        let mut fids = BTreeMap::new();
        attach_and_walk(&mut fs, &mut fids, "gone.txt"); // also attaches root fid 1
        let mut b = W::new();
        b.u32(1); // dfid = root
        b.str("gone.txt");
        b.u32(0); // flags
        let reply = handle(&mut fs, &mut fids, &msg(TUNLINKAT, 0, &b.0));
        assert_eq!(rtype(&reply), TUNLINKAT + 1);
        assert!(fs.read_file("gone.txt").is_none(), "the file was removed");
    }

    #[test]
    fn trenameat_moves_a_root_entry() {
        let mut fs = Fs9p::new();
        fs.seed_file("old.txt", b"data");
        let mut fids = BTreeMap::new();
        attach_and_walk(&mut fs, &mut fids, "old.txt");
        let mut b = W::new();
        b.u32(1); // olddirfid = root
        b.str("old.txt");
        b.u32(1); // newdirfid = root
        b.str("new.txt");
        let reply = handle(&mut fs, &mut fids, &msg(TRENAMEAT, 0, &b.0));
        assert_eq!(rtype(&reply), TRENAMEAT + 1);
        assert!(fs.read_file("old.txt").is_none());
        assert_eq!(fs.read_file("new.txt"), Some(&b"data"[..]));
    }

    // A guest can frame a Twrite whose declared count disagrees with the
    // body it actually supplies. The handler must not panic in
    // copy_from_slice (which would crash the guest's tab) — it must reply
    // with an Rlerror.
    #[test]
    fn twrite_with_mismatched_count_errors_not_panics() {
        let mut fs = Fs9p::new();
        fs.seed_file("f", b"");
        let mut fids = BTreeMap::new();
        attach_and_walk(&mut fs, &mut fids, "f");
        let mut b = W::new();
        b.u32(2); // fid
        b.u64(0); // offset
        b.u32(64); // count says 64...
        b.0.extend_from_slice(b"short"); // ...but only 5 bytes of body
        let reply = handle(&mut fs, &mut fids, &msg(TWRITE, 0, &b.0));
        assert_eq!(
            rtype(&reply),
            RLERROR,
            "a count/body mismatch is rejected, not a panic"
        );
        assert_eq!(
            fs.read_file("f"),
            Some(&b""[..]),
            "no partial write applied"
        );
    }

    // A guest-controlled offset must not balloon host RAM: a sparse write
    // far beyond the per-workspace quota is rejected rather than resizing
    // the inode's backing Vec to gigabytes.
    #[test]
    fn twrite_at_huge_offset_is_quota_rejected() {
        let mut fs = Fs9p::new();
        fs.seed_file("f", b"");
        let mut fids = BTreeMap::new();
        attach_and_walk(&mut fs, &mut fids, "f");
        let mut b = W::new();
        b.u32(2); // fid
        b.u64((WORKSPACE_QUOTA_BYTES as u64) + 1); // offset past the quota
        b.u32(1); // count
        b.0.push(0xAA); // one byte of body
        let reply = handle(&mut fs, &mut fids, &msg(TWRITE, 0, &b.0));
        assert_eq!(
            rtype(&reply),
            RLERROR,
            "an oversized sparse write is rejected, not allocated"
        );
        assert_eq!(
            fs.read_file("f"),
            Some(&b""[..]),
            "the inode was not resized to the quota"
        );
    }

    // The running byte total a Twrite is checked against stays what counting
    // every inode gives, through writes, growth, truncation, removal and the
    // host-side writes.
    #[test]
    fn the_running_byte_total_matches_a_count() {
        let mut fs = Fs9p::new();
        fs.seed_file("f", b"abc");
        let mut fids = BTreeMap::new();
        attach_and_walk(&mut fs, &mut fids, "f");
        let mut b = W::new();
        b.u32(2); // fid
        b.u64(10); // offset: grows the file to 15
        b.u32(5); // count
        b.0.extend_from_slice(b"hello");
        assert_eq!(
            rtype(&handle(&mut fs, &mut fids, &msg(TWRITE, 0, &b.0))),
            TWRITE + 1
        );
        assert_eq!((fs.total_bytes(), fs.counted_bytes()), (15, 15));
        let mut t = W::new();
        t.u32(2); // fid
        t.u32(SETATTR_SIZE); // truncate
        t.u32(0);
        t.u32(0);
        t.u32(0);
        t.u64(4); // size
        for _ in 0..4 {
            t.u64(0);
        }
        assert_eq!(
            rtype(&handle(&mut fs, &mut fids, &msg(TSETATTR, 0, &t.0))),
            TSETATTR + 1
        );
        assert_eq!((fs.total_bytes(), fs.counted_bytes()), (4, 4));
        fs.write_file("g", b"0123456789");
        fs.write_file("g", b"01");
        fs.write_path("d/e/h", b"xyz");
        fs.write_path("d/e/h", b"x");
        assert_eq!(fs.total_bytes(), fs.counted_bytes());
        assert_eq!(fs.total_bytes(), 4 + 2 + 1);
        assert!(fs.delete_file("d"));
        assert!(fs.delete_file("f"));
        assert_eq!((fs.total_bytes(), fs.counted_bytes()), (2, 2));
        let mut snap = Vec::new();
        fs.snapshot_into(&mut snap);
        let back = Fs9p::restore(&mut super::super::SnapshotReader::new(&snap)).unwrap();
        assert_eq!((back.total_bytes(), back.counted_bytes()), (2, 2));
    }

    #[test]
    fn host_side_duals_match_the_wire_ops() {
        let mut fs = Fs9p::new();
        fs.make_dir("src");
        assert!(fs.list_root().iter().any(|(n, d, _)| n == "src" && *d));
        fs.seed_file("a", b"1");
        assert!(fs.rename("a", "b"));
        assert_eq!(fs.read_file("b"), Some(&b"1"[..]));
        assert!(fs.delete_file("b"));
        assert!(fs.read_file("b").is_none());
        assert!(!fs.delete_file("missing"));
    }
}
