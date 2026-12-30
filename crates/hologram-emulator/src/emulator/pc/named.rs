//! Content addressing for the legacy PC: every 4 KiB block of a disk, page of
//! RAM and page of video memory is named by its BLAKE3 digest, and a region is
//! a two-level tree of those names.
//!
//! - A **name page** is 4 KiB: 128 block names of 32 bytes. An all-zero name
//!   stands for an all-zero block, which is never stored or fetched.
//! - A **region root** is the region's length and the names of its name pages
//!   (an all-zero name for a page of zero blocks).
//!
//! Opening a region costs its root; a block costs its name page (once per 128
//! blocks) and itself, each checked against its name before it is used. A
//! piece that is not what its name says is refused, never used.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::disk::{BlockSource, BLOCK};

/// A BLAKE3 digest naming a piece.
pub type Name = [u8; 32];

/// The name that stands for an all-zero block or page of names.
pub const ZERO: Name = [0; 32];

/// Names per name page.
pub const PER_PAGE: usize = BLOCK / 32;

/// The BLAKE3 name of `bytes`.
pub fn name_of(bytes: &[u8]) -> Name {
    *blake3::hash(bytes).as_bytes()
}

/// Lowercase hex of a name.
pub fn hex(n: &Name) -> alloc::string::String {
    let mut s = alloc::string::String::with_capacity(64);
    for b in n {
        s.push(char::from_digit((b >> 4) as u32, 16).unwrap());
        s.push(char::from_digit((b & 15) as u32, 16).unwrap());
    }
    s
}

/// A named region: its length and the names of its name pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub len: u64,
    pub pages: Vec<Name>,
}

/// Every piece of a region, by name, ready to be stored.
pub type Pieces = BTreeMap<Name, Vec<u8>>;

impl Region {
    /// Name `bytes` in 4 KiB blocks, adding each non-zero block and name page to `out`.
    pub fn build(bytes: &[u8], out: &mut Pieces) -> Self {
        let blocks = bytes.len().div_ceil(BLOCK);
        let mut pages = Vec::with_capacity(blocks.div_ceil(PER_PAGE));
        for p in 0..blocks.div_ceil(PER_PAGE) {
            let mut page = vec![0u8; BLOCK];
            let mut any = false;
            for i in 0..PER_PAGE {
                let b = p * PER_PAGE + i;
                if b >= blocks {
                    break;
                }
                let start = b * BLOCK;
                let end = (start + BLOCK).min(bytes.len());
                let chunk = &bytes[start..end];
                if chunk.iter().all(|&x| x == 0) {
                    continue;
                }
                let mut full = [0u8; BLOCK];
                full[..chunk.len()].copy_from_slice(chunk);
                let n = name_of(&full);
                out.entry(n).or_insert_with(|| full.to_vec());
                page[i * 32..i * 32 + 32].copy_from_slice(&n);
                any = true;
            }
            if any {
                let n = name_of(&page);
                out.entry(n).or_insert(page);
                pages.push(n);
            } else {
                pages.push(ZERO);
            }
        }
        Region {
            len: bytes.len() as u64,
            pages,
        }
    }

    /// The root's bytes: `HPCR`, the length, the page count, the page names.
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(16 + self.pages.len() * 32);
        o.extend_from_slice(b"HPCR");
        o.extend_from_slice(&self.len.to_le_bytes());
        o.extend_from_slice(&(self.pages.len() as u32).to_le_bytes());
        for p in &self.pages {
            o.extend_from_slice(p);
        }
        o
    }

    /// Read a root back; `None` when it is not one.
    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < 16 || &b[..4] != b"HPCR" {
            return None;
        }
        let len = u64::from_le_bytes(b[4..12].try_into().ok()?);
        let n = u32::from_le_bytes(b[12..16].try_into().ok()?) as usize;
        if b.len() != 16 + n * 32 || n != (len as usize).div_ceil(BLOCK).div_ceil(PER_PAGE) {
            return None;
        }
        let pages = (0..n)
            .map(|i| b[16 + i * 32..48 + i * 32].try_into().unwrap())
            .collect();
        Some(Region { len, pages })
    }

    /// The region's own name: the name of its root.
    pub fn name(&self) -> Name {
        name_of(&self.encode())
    }
}

/// Where named pieces come from: a store, a cache, the network.
pub trait Fetch {
    /// The bytes named `n`, if they can be had. The caller checks them.
    fn fetch(&mut self, n: &Name) -> Option<Vec<u8>>;
}

impl Fetch for Pieces {
    fn fetch(&mut self, n: &Name) -> Option<Vec<u8>> {
        self.get(n).cloned()
    }
}

/// A closure as a [`Fetch`].
pub struct FetchFn<F>(pub F);

impl<F: FnMut(&Name) -> Option<Vec<u8>>> Fetch for FetchFn<F> {
    fn fetch(&mut self, n: &Name) -> Option<Vec<u8>> {
        (self.0)(n)
    }
}

/// A borrowed [`Fetch`].
pub struct ByRef<'a>(pub &'a mut dyn Fetch);

impl Fetch for ByRef<'_> {
    fn fetch(&mut self, n: &Name) -> Option<Vec<u8>> {
        self.0.fetch(n)
    }
}

/// Counts of what a named source did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Pieces fetched and accepted.
    pub fetched: u64,
    /// Bytes of those pieces.
    pub bytes: u64,
    /// Pieces refused: absent, or not what their name says.
    pub refused: u64,
}

/// A disk whose blocks are fetched by name and checked before use.
pub struct NamedDisk<F: Fetch> {
    pub region: Region,
    fetch: F,
    names: BTreeMap<usize, Box<[u8; BLOCK]>>,
    pub traffic: Traffic,
}

impl<F: Fetch> NamedDisk<F> {
    pub fn new(region: Region, fetch: F) -> Self {
        NamedDisk {
            region,
            fetch,
            names: BTreeMap::new(),
            traffic: Traffic::default(),
        }
    }

    fn get(&mut self, n: &Name, out: &mut [u8; BLOCK]) -> bool {
        match self.fetch.fetch(n) {
            Some(b) if b.len() == BLOCK && name_of(&b) == *n => {
                out.copy_from_slice(&b);
                self.traffic.fetched += 1;
                self.traffic.bytes += BLOCK as u64;
                true
            }
            _ => {
                self.traffic.refused += 1;
                false
            }
        }
    }

    /// The name of block `idx`, fetching its name page on first need.
    pub fn block_name(&mut self, idx: u64) -> Option<Name> {
        let p = idx as usize / PER_PAGE;
        let pn = *self.region.pages.get(p)?;
        if pn == ZERO {
            return Some(ZERO);
        }
        if !self.names.contains_key(&p) {
            let mut page = Box::new([0u8; BLOCK]);
            if !self.get(&pn, &mut page) {
                return None;
            }
            self.names.insert(p, page);
        }
        let i = idx as usize % PER_PAGE;
        Some(self.names[&p][i * 32..i * 32 + 32].try_into().unwrap())
    }
}

impl<F: Fetch> BlockSource for NamedDisk<F> {
    fn read_block(&mut self, idx: u64, out: &mut [u8; BLOCK]) -> bool {
        match self.block_name(idx) {
            None => false,
            Some(ZERO) => {
                out.fill(0);
                true
            }
            Some(n) => self.get(&n, out),
        }
    }
}

/// Read a whole region back through `fetch`, checking every piece.
pub fn read_region(region: &Region, fetch: &mut dyn Fetch) -> Option<Vec<u8>> {
    let mut d = NamedDisk::new(region.clone(), ByRef(fetch));
    let mut out = vec![0u8; region.len as usize];
    let mut blk = [0u8; BLOCK];
    for i in 0..(region.len as usize).div_ceil(BLOCK) {
        if !d.read_block(i as u64, &mut blk) {
            return None;
        }
        let start = i * BLOCK;
        let end = (start + BLOCK).min(out.len());
        out[start..end].copy_from_slice(&blk[..end - start]);
    }
    Some(out)
}
