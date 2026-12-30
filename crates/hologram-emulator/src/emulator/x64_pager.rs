//! **RAM by name, on demand.**
//!
//! A machine resumed with [`Cpu::resume_lazy`] starts with its state and its
//! devices, but its RAM is a list of names: each non-zero 4 KiB page of the
//! suspended machine, by the BLAKE3 digest of its bytes. A page arrives when
//! something first reaches it, from a [`PageSource`] the host supplies, and the
//! core takes it only if its bytes are what its name names (Law L5). A shell at
//! its prompt reaches a few MiB of a machine whose RAM holds a hundred, so the
//! machine opens after those few, not after all of them.
//!
//! What reaches RAM, and so makes a page present first:
//! - the processor, through a translation: a TLB fill (the TLB is flushed on a
//!   lazy resume, so every page is reached through one) and the page-table walk
//!   before it, and the paging-off path;
//! - the processor's own descriptor-table reads during interrupt delivery;
//! - the devices, through the virtqueue view of RAM (a device writing into a
//!   page that has not arrived fetches it first, so stale bytes can never land
//!   on fresh ones);
//! - the tooling hooks.
//!
//! The host may also push pages ahead of need ([`Cpu::provide_page`]); a page
//! already present is left alone. A suspend needs every page:
//! [`Cpu::materialize`] fetches the rest.

use super::*;

/// Where a lazily resumed machine's pages come from.
pub trait PageSource {
    /// The bytes of RAM page `index`, which the manifest names by `digest`
    /// (BLAKE3 of the page); `None` when they cannot be had. The core checks
    /// them against the name, so the source need not.
    fn page(&mut self, index: u64, digest: &[u8; 32]) -> Option<Vec<u8>>;
}

/// The pages a lazily resumed machine is still waiting for.
pub(super) struct Pager {
    /// Bit `i` set: page `i` has not arrived.
    absent: Vec<u64>,
    /// The name of every page that was absent at resume.
    names: BTreeMap<u64, [u8; 32]>,
    /// How many are still absent.
    left: u64,
    source: Box<dyn PageSource>,
    /// A page that could not be had, or was not what its name names.
    pub(super) failed: Option<u64>,
}

impl Pager {
    pub(super) fn is_absent(&self, page: u64) -> bool {
        self.absent
            .get((page / 64) as usize)
            .is_some_and(|w| w & (1 << (page % 64)) != 0)
    }
    fn clear(&mut self, page: u64) {
        if let Some(w) = self.absent.get_mut((page / 64) as usize) {
            if *w & (1 << (page % 64)) != 0 {
                *w &= !(1 << (page % 64));
                self.left -= 1;
            }
        }
    }
    /// Make page `page` present in `ram`: from the source, checked against its name.
    pub(super) fn ensure(&mut self, ram: &mut [u8], page: u64) {
        if !self.is_absent(page) {
            return;
        }
        let Some(digest) = self.names.get(&page).copied() else {
            self.clear(page);
            return;
        };
        let at = page as usize * SNAPSHOT_PAGE;
        let n = SNAPSHOT_PAGE.min(ram.len().saturating_sub(at));
        match self.source.page(page, &digest) {
            Some(bytes)
                if bytes.len() == n
                    && hologram_space::kappa::address_bytes(&bytes)
                        == hologram_space::piece::blake3_kappa(&digest) =>
            {
                ram[at..at + n].copy_from_slice(&bytes);
                self.clear(page);
            }
            _ => {
                self.failed.get_or_insert(page);
            }
        }
    }
    /// Make every page of `[pa, pa + len)` present.
    pub(super) fn ensure_range(&mut self, ram: &mut [u8], pa: u64, len: u64) {
        if len == 0 {
            return;
        }
        let last = pa.saturating_add(len - 1) / SNAPSHOT_PAGE as u64;
        for page in pa / SNAPSHOT_PAGE as u64..=last {
            self.ensure(ram, page);
        }
    }
}

impl Cpu {
    /// Resume from the manifest [`Cpu::suspend_into`] gave, with RAM by name:
    /// no page is read now; each arrives from `source` when it is first reached
    /// (see the module). The disk is rebuilt as names over `store`, as in
    /// [`Cpu::resume_from`], and reads a sector when the guest first does.
    ///
    /// # Errors
    ///
    /// [`ResumeError`](super::super::ResumeError) as for [`Cpu::resume_from`],
    /// except that no page is read here, so none can be missing yet.
    pub fn resume_lazy(
        manifest: &[u8],
        store: Box<dyn hologram_space::KappaStore>,
        source: Box<dyn PageSource>,
    ) -> Result<Self, super::super::ResumeError> {
        let (mut cpu, names) = Self::resume_named(manifest, store, false)?;
        let pages = cpu.ram.len().div_ceil(SNAPSHOT_PAGE) as u64;
        let mut absent = vec![0u64; pages.div_ceil(64) as usize];
        for page in names.keys() {
            absent[(page / 64) as usize] |= 1 << (page % 64);
        }
        cpu.pager = Some(Box::new(Pager {
            absent,
            left: names.len() as u64,
            names,
            source,
            failed: None,
        }));
        // The restored TLB and code-page cache may name pages that have not arrived;
        // from here every page is reached through a translation that fetches it.
        cpu.flush_tlb();
        Ok(cpu)
    }

    /// Install RAM page `index` ahead of need, if it is still absent and `bytes`
    /// are what its name names. Returns whether it was installed.
    pub fn provide_page(&mut self, index: u64, bytes: &[u8]) -> bool {
        let Some(pager) = self.pager.as_mut() else {
            return false;
        };
        if !pager.is_absent(index) {
            return false;
        }
        let Some(digest) = pager.names.get(&index) else {
            return false;
        };
        let at = index as usize * SNAPSHOT_PAGE;
        let n = SNAPSHOT_PAGE.min(self.ram.len().saturating_sub(at));
        if bytes.len() != n
            || hologram_space::kappa::address_bytes(bytes)
                != hologram_space::piece::blake3_kappa(digest)
        {
            return false;
        }
        self.ram[at..at + n].copy_from_slice(bytes);
        pager.clear(index);
        if pager.left == 0 {
            self.pager = None;
        }
        true
    }

    /// The names of the RAM pages still to arrive, `(page index, BLAKE3 digest)`
    /// in index order: what a host fetches ahead of need.
    #[must_use]
    pub fn absent_page_names(&self) -> Vec<(u64, [u8; 32])> {
        self.pager.as_ref().map_or_else(Vec::new, |p| {
            p.names
                .iter()
                .filter(|(i, _)| p.is_absent(**i))
                .map(|(i, d)| (*i, *d))
                .collect()
        })
    }

    /// The names of the disk's named 4 KiB blocks not yet split by a write,
    /// `(block, BLAKE3 digest)` in block order: what a disk resumed by name
    /// reads when the guest does.
    #[must_use]
    pub fn disk_block_names(&self) -> Vec<(u64, [u8; 32])> {
        let Some(dev) = self.sys.as_ref().and_then(|s| s.virtio.as_ref()) else {
            return Vec::new();
        };
        dev.disk
            .blocks
            .iter()
            .filter_map(|(i, k)| {
                hologram_space::piece::blake3_digest(k)
                    .ok()
                    .map(|d| (*i, d))
            })
            .collect()
    }

    /// How many pages a lazily resumed machine is still waiting for (0 when it has them all).
    #[must_use]
    pub fn absent_pages(&self) -> u64 {
        self.pager.as_ref().map_or(0, |p| p.left)
    }

    /// The page a lazily resumed machine could not have, if any: the machine
    /// stops when that happens ([`Halt::PageMissing`]).
    #[must_use]
    pub fn missing_page(&self) -> Option<u64> {
        self.pager.as_ref().and_then(|p| p.failed)
    }

    /// Fetch every page still absent. Returns whether all arrived; a suspend
    /// of a lazily resumed machine needs this first.
    pub fn materialize(&mut self) -> bool {
        let Some(mut pager) = self.pager.take() else {
            return true;
        };
        let pages: Vec<u64> = pager.names.keys().copied().collect();
        for page in pages {
            pager.ensure(&mut self.ram, page);
        }
        let complete = pager.left == 0 && pager.failed.is_none();
        if !complete {
            self.pager = Some(pager);
        }
        complete
    }

    /// Make the page holding `pa` present, when pages are arriving by name.
    #[inline]
    pub(super) fn ensure_page(&mut self, pa: u64) {
        if let Some(pager) = self.pager.as_mut() {
            pager.ensure(&mut self.ram, pa / SNAPSHOT_PAGE as u64);
        }
    }

    /// Before a page-table walk for `vaddr`: make each table it will read, and
    /// the page it ends on, present. The walk itself reads RAM through `&self`.
    pub(super) fn ensure_walk(&mut self, vaddr: u64) {
        if self.pager.is_none() {
            return;
        }
        // A legacy PC outside long mode pages with 32-bit or PAE tables.
        if self.in_legacy() {
            self.ensure_walk_legacy(vaddr);
            return;
        }
        let mut table = self.cr3 & 0x000f_ffff_ffff_f000;
        for level in (0..4u32).rev() {
            self.ensure_page(table);
            let entry_at = table + ((vaddr >> (12 + 9 * level)) & 0x1ff) * 8;
            let entry = self.rd_phys(entry_at, 8);
            if entry & 1 == 0 {
                return;
            }
            let next = entry & 0x000f_ffff_ffff_f000;
            // A large page (bit 7 at the PDPT or PD level) ends the walk here.
            if level == 0 || (level < 3 && entry & (1 << 7) != 0) {
                let size_bits = 12 + 9 * level;
                let frame = next & !((1u64 << size_bits) - 1);
                self.ensure_page(frame | (vaddr & ((1u64 << size_bits) - 1) & !0xfff));
                return;
            }
            table = next;
        }
    }
}

impl super::super::devbus::Present for Pager {
    fn ensure_range(&mut self, ram: &mut [u8], at: u64, len: u64) {
        Pager::ensure_range(self, ram, at, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gives every page as 4 KiB of `0xee`, its stale snapshot content.
    struct Stale;
    impl PageSource for Stale {
        fn page(&mut self, _index: u64, _digest: &[u8; 32]) -> Option<Vec<u8>> {
            Some(vec![0xee; SNAPSHOT_PAGE])
        }
    }

    /// A device that writes into a page that has not arrived gets the page
    /// first, so what it wrote survives: without that, the page's later arrival
    /// would put the snapshot's stale bytes over the device's fresh ones.
    #[test]
    fn a_device_write_into_a_page_not_yet_arrived_survives_its_arrival() {
        let digest = hologram_space::piece::blake3_digest(&hologram_space::kappa::address_bytes(
            &[0xee; SNAPSHOT_PAGE],
        ))
        .unwrap();
        let mut cpu = Cpu::new(4 * SNAPSHOT_PAGE);
        let mut names = BTreeMap::new();
        names.insert(1u64, digest);
        cpu.pager = Some(Box::new(Pager {
            absent: vec![0b10],
            left: 1,
            names,
            source: Box::new(Stale),
            failed: None,
        }));
        {
            let mut mem = cpu.guest_ram();
            mem.write_bytes(SNAPSHOT_PAGE as u64 + 16, &[1, 2, 3, 4, 5, 6, 7, 8]);
        }
        cpu.ensure_page(SNAPSHOT_PAGE as u64 + 16);
        let page = &cpu.ram[SNAPSHOT_PAGE..2 * SNAPSHOT_PAGE];
        assert_eq!(
            &page[16..24],
            &[1, 2, 3, 4, 5, 6, 7, 8],
            "the device's bytes"
        );
        assert!(
            page[..16].iter().chain(&page[24..]).all(|&b| b == 0xee),
            "the rest of the page as it was named"
        );
        assert_eq!(cpu.absent_pages(), 0);
    }
}
