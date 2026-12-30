//! A sleeping machine as names.
//!
//! The [`Manifest`] is everything that decides what the machine does next: the processor and
//! interrupt-controller state, the devices, and two lists of names — the non-zero RAM pages and
//! the disk blocks written over the published base — each a page or block index (written as
//! its gap from the one before, LEB128) and the BLAKE3 digest of its 4 KiB. The pieces live in
//! a [`KappaStore`](hologram_space::KappaStore); the manifest is itself one piece, so a whole
//! machine is one κ label.
//!
//! The RAM and disk sections are encoded as the tab's emulator encodes its own (gap, digest);
//! the processor section is not, because a hardware vCPU's state and the emulator's are
//! different things (see `docs/hv/snapshot-portability.md`).

use hologram_space::KappaLabel71;

/// The first bytes of a native machine's manifest.
pub const MAGIC: &[u8; 4] = b"HVK1";
/// The manifest's version for a machine with our helper inside and 4,096-byte blocks (`hvSleepForm`).
pub const VERSION: u32 = 1;
/// The version of any other machine's: it says whether the helper is inside and what block size Linux was told.
pub const VERSION_2: u32 = 2;
/// The version of a machine that lists its devices and its processor ([`Made`]).
pub const VERSION_3: u32 = 3;

/// Names by index: `(index, BLAKE3 digest of the 4 KiB at that index)`, ascending.
pub type Names = Vec<(u64, [u8; 32])>;

/// What a machine was made of when it slept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Made {
    /// Its devices by name, in the order of their states in [`Manifest::devices`].
    pub parts: Vec<[u8; 4]>,
    /// Its processor's maker and model, as the processor names them.
    pub kind: Vec<u8>,
    /// Its processor's features, as the processor lists them.
    pub features: Vec<u8>,
}

/// A sleeping machine (see the module).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// Our helper was inside.
    pub helper: bool,
    /// The disk's block size told to Linux, in bytes.
    pub block: u64,
    /// Guest RAM in bytes.
    pub mem_bytes: u64,
    /// Virtual processors.
    pub vcpus: u32,
    /// The backend that wrote [`Manifest::machine`] (`b"kvm-x86_64"`, …).
    pub backend: Vec<u8>,
    /// Processor and interrupt-controller state, in the backend's encoding.
    pub machine: Vec<u8>,
    /// Its devices and its processor; `None` in a sleep from before they were recorded.
    pub made: Option<Made>,
    /// The devices' state (serial, virtio transports, the workspace).
    pub devices: Vec<u8>,
    /// The published base disk.
    pub disk_base: KappaLabel71,
    /// Its piece table.
    pub disk_tree: KappaLabel71,
    /// The disk's capacity in bytes (the base's length).
    pub disk_bytes: u64,
    /// Blocks written over the base.
    pub disk_blocks: Names,
    /// Non-zero RAM pages.
    pub ram: Names,
}

/// Why bytes are not a manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifestError {
    /// Wrong magic or version.
    NotManifest,
    /// A form this engine does not know yet: a newer one wrote it.
    Newer,
    /// Cut short, or a field does not agree with itself.
    Malformed,
}

fn leb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u64).to_le_bytes());
    out.extend_from_slice(b);
}

fn put_names(out: &mut Vec<u8>, names: &Names) {
    out.extend_from_slice(&(names.len() as u64).to_le_bytes());
    let mut next = 0u64;
    for (i, d) in names {
        leb(out, i - next);
        out.extend_from_slice(d);
        next = i + 1;
    }
}

/// A cursor over manifest bytes that refuses to read past the end.
pub struct Reader<'a> {
    b: &'a [u8],
}

impl<'a> Reader<'a> {
    /// A reader over `b`.
    #[must_use]
    pub fn new(b: &'a [u8]) -> Self {
        Self { b }
    }
    /// Whether nothing is left.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.b.is_empty()
    }
    /// The next `n` bytes.
    ///
    /// # Errors
    ///
    /// [`ManifestError::Malformed`] when fewer remain.
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], ManifestError> {
        if self.b.len() < n {
            return Err(ManifestError::Malformed);
        }
        let (h, t) = self.b.split_at(n);
        self.b = t;
        Ok(h)
    }
    /// A little-endian `u32`.
    ///
    /// # Errors
    ///
    /// When cut short.
    pub fn u32(&mut self) -> Result<u32, ManifestError> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| ManifestError::Malformed)?,
        ))
    }
    /// A little-endian `u64`.
    ///
    /// # Errors
    ///
    /// When cut short.
    pub fn u64(&mut self) -> Result<u64, ManifestError> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| ManifestError::Malformed)?,
        ))
    }
    /// A length-prefixed byte string.
    ///
    /// # Errors
    ///
    /// When cut short.
    pub fn bytes(&mut self) -> Result<&'a [u8], ManifestError> {
        let n = usize::try_from(self.u64()?).map_err(|_| ManifestError::Malformed)?;
        self.take(n)
    }
    fn leb(&mut self) -> Result<u64, ManifestError> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.take(1)?[0];
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(ManifestError::Malformed)
    }
    fn names(&mut self, limit: u64) -> Result<Names, ManifestError> {
        let n = self.u64()?;
        // Every name takes at least 33 bytes: refuse a count the rest cannot hold.
        if n > (self.b.len() / 33) as u64 {
            return Err(ManifestError::Malformed);
        }
        let mut out = Vec::with_capacity(n as usize);
        let mut next = 0u64;
        for _ in 0..n {
            let i = next
                .checked_add(self.leb()?)
                .ok_or(ManifestError::Malformed)?;
            if i >= limit {
                return Err(ManifestError::Malformed);
            }
            let d: [u8; 32] = self
                .take(32)?
                .try_into()
                .map_err(|_| ManifestError::Malformed)?;
            out.push((i, d));
            next = i + 1;
        }
        Ok(out)
    }
    fn label(&mut self) -> Result<KappaLabel71, ManifestError> {
        KappaLabel71::from_bytes(self.take(71)?).map_err(|_| ManifestError::Malformed)
    }
}

impl Manifest {
    /// The record's version (`hvSleepForm`).
    #[must_use]
    pub fn form(&self) -> u32 {
        match hologram_hv_policy::hv_sleep_form::run(
            u64::from(self.made.is_some()),
            u64::from(self.helper),
            self.block,
        ) {
            1 => VERSION,
            3 => VERSION_3,
            _ => VERSION_2,
        }
    }

    /// The manifest as bytes. The same machine always gives the same bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(
            64 + self.machine.len() + 40 * (self.ram.len() + self.disk_blocks.len()),
        );
        o.extend_from_slice(MAGIC);
        o.extend_from_slice(&self.form().to_le_bytes());
        if self.form() != VERSION {
            o.extend_from_slice(&u32::from(self.helper).to_le_bytes());
            o.extend_from_slice(&self.block.to_le_bytes());
        }
        if let Some(made) = &self.made {
            put_bytes(&mut o, made.parts.as_flattened());
            put_bytes(&mut o, &made.kind);
            put_bytes(&mut o, &made.features);
        }
        o.extend_from_slice(&self.mem_bytes.to_le_bytes());
        o.extend_from_slice(&self.vcpus.to_le_bytes());
        put_bytes(&mut o, &self.backend);
        put_bytes(&mut o, &self.machine);
        put_bytes(&mut o, &self.devices);
        o.extend_from_slice(self.disk_base.as_array());
        o.extend_from_slice(self.disk_tree.as_array());
        o.extend_from_slice(&self.disk_bytes.to_le_bytes());
        put_names(&mut o, &self.disk_blocks);
        put_names(&mut o, &self.ram);
        o
    }

    /// The manifest from its bytes.
    ///
    /// # Errors
    ///
    /// [`ManifestError`] when they are not one this crate wrote. Nothing is allocated from a
    /// count the bytes merely claim.
    pub fn decode(b: &[u8]) -> Result<Self, ManifestError> {
        let mut r = Reader::new(b);
        if r.take(4)? != MAGIC {
            return Err(ManifestError::NotManifest);
        }
        let form = r.u32()?;
        let (helper, block) = match form {
            VERSION => (true, 4096),
            VERSION_2 | VERSION_3 => match r.u32()? {
                h @ (0 | 1) => (h == 1, r.u64()?),
                _ => return Err(ManifestError::Malformed),
            },
            0 => return Err(ManifestError::NotManifest),
            _ => return Err(ManifestError::Newer),
        };
        let made = if form == VERSION_3 {
            let (parts, rest) = r.bytes()?.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(ManifestError::Malformed);
            }
            Some(Made {
                parts: parts.to_vec(),
                kind: r.bytes()?.to_vec(),
                features: r.bytes()?.to_vec(),
            })
        } else {
            None
        };
        let mem_bytes = r.u64()?;
        let vcpus = r.u32()?;
        let backend = r.bytes()?.to_vec();
        let machine = r.bytes()?.to_vec();
        let devices = r.bytes()?.to_vec();
        let disk_base = r.label()?;
        let disk_tree = r.label()?;
        let disk_bytes = r.u64()?;
        let disk_blocks = r.names(disk_bytes.div_ceil(4096))?;
        let ram = r.names(mem_bytes.div_ceil(4096))?;
        if !r.b.is_empty() {
            return Err(ManifestError::Malformed);
        }
        let man = Self {
            helper,
            block,
            mem_bytes,
            vcpus,
            backend,
            machine,
            made,
            devices,
            disk_base,
            disk_tree,
            disk_bytes,
            disk_blocks,
            ram,
        };
        // One spelling: what the first version says is never written in the second.
        if man.form() != form {
            return Err(ManifestError::Malformed);
        }
        Ok(man)
    }
}

/// Whether a page is all zeros (a zero page is never named: it is what an absent name means).
#[must_use]
pub fn is_zero(page: &[u8]) -> bool {
    let (words, tail) = page.as_chunks::<8>();
    words.iter().all(|c| *c == [0u8; 8]) && tail.iter().all(|b| *b == 0)
}

/// The BLAKE3 digest of a page.
#[must_use]
pub fn digest(page: &[u8]) -> [u8; 32] {
    *blake3::hash(page).as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_refusals() {
        let k = hologram_space::kappa::address_bytes(b"disk");
        let m = Manifest {
            helper: true,
            block: 4096,
            mem_bytes: 1 << 30,
            vcpus: 4,
            backend: b"kvm-x86_64".to_vec(),
            machine: vec![1, 2, 3],
            made: None,
            devices: vec![4],
            disk_base: k,
            disk_tree: k,
            disk_bytes: 1 << 20,
            disk_blocks: vec![(3, [7; 32]), (200, [8; 32])],
            ram: vec![(0, [1; 32]), (1, [2; 32]), (100_000, [3; 32])],
        };
        let b = m.encode();
        assert_eq!(Manifest::decode(&b).unwrap(), m);
        assert_eq!(
            Manifest::decode(&b[..b.len() - 1]),
            Err(ManifestError::Malformed)
        );
        let mut bad = b.clone();
        bad[0] = b'X';
        assert_eq!(Manifest::decode(&bad), Err(ManifestError::NotManifest));
        // Today's machine keeps its bytes; any other says its helper and its block size, in one spelling.
        assert_eq!(
            b[4..16],
            [&1u32.to_le_bytes()[..], &(1u64 << 30).to_le_bytes()].concat()
        );
        for (helper, block) in [(false, 512), (false, 4096), (true, 512)] {
            let own = Manifest {
                helper,
                block,
                ..m.clone()
            };
            let mut b = own.encode();
            assert_eq!(b[4..8], 2u32.to_le_bytes());
            assert_eq!(Manifest::decode(&b).unwrap(), own);
            b[8] = 2;
            assert_eq!(Manifest::decode(&b), Err(ManifestError::Malformed));
        }
        let mut twice = b[..4].to_vec();
        twice.extend_from_slice(&2u32.to_le_bytes());
        twice.extend_from_slice(&1u32.to_le_bytes());
        twice.extend_from_slice(&4096u64.to_le_bytes());
        twice.extend_from_slice(&b[8..]);
        assert_eq!(Manifest::decode(&twice), Err(ManifestError::Malformed));
        // A sleep that lists its devices and its processor, and one from a newer engine.
        let listed = Manifest {
            made: Some(Made {
                parts: vec![*b"VBLK", *b"VGEN"],
                kind: b"kind".to_vec(),
                features: vec![1, 2, 3, 4],
            }),
            ..m.clone()
        };
        let mut b = listed.encode();
        assert_eq!(b[4..8], 3u32.to_le_bytes());
        assert_eq!(Manifest::decode(&b).unwrap(), listed);
        assert_eq!(
            Manifest::decode(&b[..b.len() - 1]),
            Err(ManifestError::Malformed)
        );
        b[4] = 4;
        assert_eq!(Manifest::decode(&b), Err(ManifestError::Newer));
        assert!(is_zero(&[0u8; 4096]));
        let mut p = [0u8; 4096];
        p[4095] = 1;
        assert!(!is_zero(&p));
    }
}
