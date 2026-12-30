//! Guest RAM: one anonymous mapping, what the host wrote into it, and the pager that fills it on
//! first touch after a wake.
//!
//! This module and `vcpu.rs` hold the crate's `unsafe`: the mapping itself, copies in and out of
//! it, and the `userfaultfd` calls. Each block states what it relies on.
#![allow(unsafe_code)]

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::disk::Piece;
use crate::kappa;
use crate::layout::PAGE;
use crate::pack::{Found, PackStore};
use crate::policy;
use crate::virtio::{GuestMem, OutOfRange};

/// Keep the monitor's heap small: one malloc arena (the threads allocate little and briefly),
/// so freed memory is not stranded in per-thread arenas.
pub fn tune_allocator() {
    // SAFETY: mallopt only changes the allocator's parameters.
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, 1);
        // A fixed threshold: large buffers are mapped and given back when freed, never kept.
        libc::mallopt(libc::M_MMAP_THRESHOLD, 128 * 1024);
    }
}

/// Give freed heap memory back to the system (after a boot or a wake has dropped its inputs).
pub fn trim() {
    // SAFETY: malloc_trim only releases free memory.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Guest RAM.
pub struct GuestRam {
    ptr: *mut u8,
    len: u64,
    /// Pages the host (a loader or a device) wrote since the last [`GuestRam::take_host_dirty`].
    host_dirty: Vec<AtomicU64>,
}

// SAFETY: the mapping is plain memory shared with the guest, which writes it concurrently
// anyway; every host access is a bounded copy, never a reference held across calls.
unsafe impl Send for GuestRam {}
// SAFETY: as above.
unsafe impl Sync for GuestRam {}

impl GuestRam {
    /// Map `len` bytes of zeroed, unbacked memory (nothing is allocated until touched).
    ///
    /// # Errors
    ///
    /// The kernel's.
    pub fn new(len: u64) -> io::Result<Self> {
        // SAFETY: a fresh private anonymous mapping; no existing memory is affected.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        // 4 KiB pages throughout: the unit of naming, of dirty logging and of lazy fetch.
        // SAFETY: advice on the mapping just made.
        unsafe { libc::madvise(ptr, len as usize, libc::MADV_NOHUGEPAGE) };
        let pages = len.div_ceil(PAGE);
        Ok(Self {
            ptr: ptr.cast(),
            len,
            host_dirty: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        })
    }

    /// Bytes of RAM.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether there is no RAM.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The host address of guest physical 0, for the KVM memory slot and `userfaultfd`.
    #[must_use]
    pub fn host_addr(&self) -> u64 {
        self.ptr as u64
    }

    /// The place in this RAM of the `n` bytes at guest physical `gpa` (`layout::ram_offset`).
    fn place(&self, gpa: u64, n: usize) -> Result<u64, OutOfRange> {
        crate::layout::ram_offset(self.len, gpa, n as u64).ok_or(OutOfRange)
    }

    /// `n` bytes from `at`, a place in this RAM, are inside it.
    fn within(&self, at: u64, n: usize) -> Result<(), OutOfRange> {
        match at.checked_add(n as u64) {
            Some(end) if end <= self.len => Ok(()),
            _ => Err(OutOfRange),
        }
    }

    /// Mark the pages of `n` bytes from `at`, a place in this RAM, as written by the host.
    fn mark(&self, at: u64, n: usize) {
        if n == 0 {
            return;
        }
        for p in at / PAGE..=(at + n as u64 - 1) / PAGE {
            self.host_dirty[(p / 64) as usize].fetch_or(1 << (p % 64), Ordering::Relaxed);
        }
    }

    /// The host-written bitmap since the last call, cleared.
    pub fn take_host_dirty(&self) -> Vec<u64> {
        self.host_dirty
            .iter()
            .map(|w| w.swap(0, Ordering::Relaxed))
            .collect()
    }

    /// Pages present in the mapping (touched by the guest, a device, the loader or the pager), as
    /// a bitmap: what a sleep must look at. Untouched pages are either still named (a wake that
    /// never reached them) or zero.
    ///
    /// # Errors
    ///
    /// The kernel's.
    pub fn resident(&self) -> io::Result<Vec<u64>> {
        let pages = self.len.div_ceil(PAGE) as usize;
        let mut v = vec![0u8; pages];
        // SAFETY: `v` has one byte per page of our mapping, as mincore requires.
        if unsafe { libc::mincore(self.ptr.cast(), self.len as usize, v.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut bits = vec![0u64; pages.div_ceil(64)];
        for (i, b) in v.iter().enumerate() {
            if b & 1 != 0 {
                bits[i / 64] |= 1 << (i % 64);
            }
        }
        Ok(bits)
    }

    /// Copy page `i` out.
    pub fn read_page(&self, i: u64, out: &mut [u8; PAGE as usize]) -> Result<(), OutOfRange> {
        self.within(i * PAGE, out.len())?;
        // SAFETY: the page is inside the mapping (checked above) and `out` is ours.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr.add((i * PAGE) as usize),
                out.as_mut_ptr(),
                out.len(),
            );
        };
        Ok(())
    }
}

impl GuestMem for GuestRam {
    fn read(&self, gpa: u64, buf: &mut [u8]) -> Result<(), OutOfRange> {
        let at = self.place(gpa, buf.len())?;
        // SAFETY: the range is inside the mapping (checked above) and `buf` is ours.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(at as usize), buf.as_mut_ptr(), buf.len())
        };
        Ok(())
    }

    fn write(&self, gpa: u64, data: &[u8]) -> Result<(), OutOfRange> {
        let at = self.place(gpa, data.len())?;
        // SAFETY: as for `read`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(at as usize), data.len())
        };
        self.mark(at, data.len());
        Ok(())
    }

    fn host(&self, gpa: u64, len: usize) -> Option<*mut u8> {
        // Above 4 GiB a guest address is not its place in this memory: `place` gives the place,
        // and only for a range that lies whole in one part of it.
        let at = self.place(gpa, len).ok()?;
        // SAFETY: the range is inside the mapping (checked above); the address is only formed.
        Some(unsafe { self.ptr.add(at as usize) })
    }

    fn wrote(&self, gpa: u64, len: usize) {
        if let Ok(at) = self.place(gpa, len) {
            self.mark(at, len);
        }
    }
}

impl Drop for GuestRam {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `new`, unmapped once; nothing borrows it past `self`.
        unsafe { libc::munmap(self.ptr.cast(), self.len as usize) };
    }
}

// `userfaultfd` (linux/userfaultfd.h), x86-64.
const UFFD_API: u64 = 0xAA;
const UFFDIO_API: libc::c_ulong = 0xC018_AA3F;
const UFFDIO_REGISTER: libc::c_ulong = 0xC020_AA00;
const UFFDIO_COPY: libc::c_ulong = 0xC028_AA03;
const UFFDIO_ZEROPAGE: libc::c_ulong = 0xC020_AA04;
const UFFDIO_REGISTER_MODE_MISSING: u64 = 1;
const UFFD_EVENT_PAGEFAULT: u8 = 0x12;

#[repr(C)]
struct UffdioApi {
    api: u64,
    features: u64,
    ioctls: u64,
}
#[repr(C)]
struct UffdioRegister {
    start: u64,
    len: u64,
    mode: u64,
    ioctls: u64,
}
#[repr(C)]
struct UffdioCopy {
    dst: u64,
    src: u64,
    len: u64,
    mode: u64,
    copy: i64,
}
#[repr(C)]
struct UffdioZeropage {
    start: u64,
    len: u64,
    mode: u64,
    zeropage: i64,
}

/// Named pages brought in per fault, the faulting one included.
pub const READ_AROUND: usize = 16;

/// What the pager did.
#[derive(Default)]
pub struct PagerStats {
    /// Named pages fetched from the store.
    pub fetched: AtomicU64,
    /// Their bytes.
    pub bytes: AtomicU64,
    /// Unnamed pages supplied as zeros.
    pub zeroed: AtomicU64,
    /// A page that could not be had or was not what its name says (index + 1; 0 = none).
    pub failed: AtomicU64,
    /// `hvReadCode`'s answer for that page, the number of `sleep.part` or `sleep.read` (0 = none).
    pub refused: AtomicU64,
}

/// Fills RAM on first touch from named pages (see the module).
pub struct Pager {
    uffd: OwnedFd,
    stop: Arc<AtomicBool>,
    /// Pages already in RAM, shared by the fault server and the prefetcher.
    filled: Arc<Vec<AtomicU64>>,
    /// Counters.
    pub stats: Arc<PagerStats>,
}

fn is_set(f: &[AtomicU64], p: u64) -> bool {
    f.get((p / 64) as usize)
        .is_some_and(|w| w.load(Ordering::Relaxed) & (1 << (p % 64)) != 0)
}

fn set_bit(f: &[AtomicU64], p: u64) {
    if let Some(w) = f.get((p / 64) as usize) {
        w.fetch_or(1 << (p % 64), Ordering::Relaxed);
    }
}

/// The label of a fill call's return, for `hvFilled`: 0 is done, `EEXIST` is a page another
/// thread filled first, anything else a refusal that left the waiting processor asleep.
fn fill_answer(r: libc::c_int) -> policy::Fill {
    match (r, io::Error::last_os_error().raw_os_error()) {
        (0, _) => policy::Fill::Done,
        (_, Some(libc::EEXIST)) => policy::Fill::There,
        // The range's mapping was changing, or only part was filled: made again.
        (_, Some(libc::EAGAIN)) => policy::Fill::Again,
        _ => policy::Fill::Other,
    }
}

/// How many times a fill call is made again on "try again" before it counts as refused.
const AGAIN: u32 = 1000;

impl Pager {
    /// Register all of `ram` for missing-page faults. Call before the memory is given to KVM.
    ///
    /// # Errors
    ///
    /// The kernel's (no `userfaultfd`, or not permitted).
    pub fn register(ram: &GuestRam) -> io::Result<Self> {
        // SAFETY: a plain syscall returning a new descriptor or -1.
        let fd =
            unsafe { libc::syscall(libc::SYS_userfaultfd, libc::O_CLOEXEC | libc::O_NONBLOCK) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` was just returned and is owned by nothing else.
        let uffd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
        let mut api = UffdioApi {
            api: UFFD_API,
            features: 0,
            ioctls: 0,
        };
        // SAFETY: the ioctl reads and writes exactly this struct.
        if unsafe { libc::ioctl(uffd.as_raw_fd(), UFFDIO_API, &mut api) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut reg = UffdioRegister {
            start: ram.host_addr(),
            len: ram.len(),
            mode: UFFDIO_REGISTER_MODE_MISSING,
            ioctls: 0,
        };
        // SAFETY: as above; the range is our own mapping.
        if unsafe { libc::ioctl(uffd.as_raw_fd(), UFFDIO_REGISTER, &mut reg) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let filled = Arc::new(
            (0..ram.len().div_ceil(PAGE).div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
        );
        Ok(Self {
            uffd,
            stop: Arc::new(AtomicBool::new(false)),
            filled,
            stats: Arc::new(PagerStats::default()),
        })
    }

    /// Serve faults on a thread until [`Pager::stop`]. A named page is read from `store` at its
    /// offset and checked against its name; up to [`READ_AROUND`] named pages after it are brought
    /// in the same pass, since a guest that touches one page tends to touch its neighbours. An
    /// unnamed page is zero, and so is the whole run of unnamed, unfilled pages around it, filled
    /// with one call.
    ///
    /// `names` is `(page, digest, pack offset)`, ascending by page.
    ///
    /// What becomes of each page is `hvPage`'s answer, and whether the machine may go on after a
    /// fill call is `hvFilled`'s: a touched page whose piece is missing or is not its name, or a
    /// fill the kernel refused, stops the machine through `halt` with the page named. Such a page
    /// is never given to the guest blank. A neighbour read around the touched page that cannot be
    /// had is left for its own first touch.
    ///
    /// # Errors
    ///
    /// When the thread cannot start.
    pub fn serve(
        &self,
        base: u64,
        len: u64,
        names: Arc<Vec<(u64, [u8; 32], u64)>>,
        store: Arc<PackStore>,
        halt: Arc<dyn Fn(&str) + Send + Sync>,
        machine: Arc<dyn Fn() -> (bool, u32) + Send + Sync>,
    ) -> io::Result<std::thread::JoinHandle<()>> {
        let fd = self.uffd.try_clone()?;
        let stop = self.stop.clone();
        let stats = self.stats.clone();
        let filled = self.filled.clone();
        let pages = len / PAGE;
        std::thread::Builder::new()
            .name("hv-pager".into())
            .stack_size(256 << 10)
            .spawn(move || {
                crate::kvm::seccomp::confine(crate::kvm::seccomp::Role::Pager);
                let is = |f: &[AtomicU64], p: u64| is_set(f, p);
                let set = |f: &[AtomicU64], p: u64| set_bit(f, p);
                let mut msg = [0u8; 32];
                let mut page = Box::new([0u8; PAGE as usize]);
                let raw = fd.as_raw_fd();
                // One page from `bytes`, asked again while the kernel answers "try again"
                // (`hvAgain`), at most `AGAIN` times.
                let copy = |p: u64, bytes: &[u8]| {
                    for _ in 0..AGAIN {
                        let mut c = UffdioCopy {
                            dst: base + p * PAGE,
                            src: bytes.as_ptr() as u64,
                            len: PAGE,
                            mode: 0,
                            copy: 0,
                        };
                        // SAFETY: copies one page from our buffer into the registered range.
                        let answer = fill_answer(unsafe { libc::ioctl(raw, UFFDIO_COPY, &mut c) });
                        if !policy::again(answer) {
                            return answer;
                        }
                    }
                    policy::Fill::Other
                };
                // Zero pages over `lo..hi`: each page the call reports done is marked through
                // `mark`; a page found already there is passed; "try again" goes on from where it
                // stopped. Gives how many were zeroed and the last answer.
                let zero = |lo: u64, hi: u64, mark: &mut dyn FnMut(u64)| {
                    let (mut p, mut done, mut tries) = (lo, 0, 0);
                    while p < hi && tries < AGAIN {
                        tries += 1;
                        let mut z =
                            UffdioZeropage { start: base + p * PAGE, len: (hi - p) * PAGE, mode: 0, zeropage: 0 };
                        // SAFETY: maps zero pages over a range of the registered mapping.
                        let answer = fill_answer(unsafe { libc::ioctl(raw, UFFDIO_ZEROPAGE, &mut z) });
                        let n = u64::try_from(z.zeropage).unwrap_or(0) / PAGE;
                        for q in p..p + n {
                            mark(q);
                        }
                        (p, done) = (p + n, done + n);
                        match answer {
                            policy::Fill::Done => return (done, answer),
                            policy::Fill::There => {
                                mark(p);
                                p += 1;
                            }
                            a if policy::again(a) => {}
                            a => return (done, a),
                        }
                    }
                    (done, if p >= hi { policy::Fill::Done } else { policy::Fill::Other })
                };
                // A page that cannot be had is given blank only to free our own threads asleep on
                // it, and only once `hvRelease` says no processor can step (`machine`); until then
                // whoever touched it stays asleep.
                let free = |p: u64| {
                    while !stop.load(Ordering::Relaxed) {
                        let (halted, running) = machine();
                        if policy::release(halted, running) {
                            let _ = zero(p, p + 1, &mut |_| {});
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                };
                while !stop.load(Ordering::Relaxed) {
                    let mut pfd = libc::pollfd {
                        fd: fd.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: one pollfd, ours.
                    if unsafe { libc::poll(&mut pfd, 1, 100) } <= 0 {
                        continue;
                    }
                    // SAFETY: reads at most 32 bytes into `msg`.
                    let n =
                        unsafe { libc::read(fd.as_raw_fd(), msg.as_mut_ptr().cast(), msg.len()) };
                    if n != 32 || msg[0] != UFFD_EVENT_PAGEFAULT {
                        continue;
                    }
                    let addr = u64::from_le_bytes(msg[16..24].try_into().unwrap_or_default())
                        & !(PAGE - 1);
                    let index = (addr - base) / PAGE;
                    match names.binary_search_by_key(&index, |n| n.0) {
                        Ok(at) => {
                            // This page and the named, unfilled pages right after it.
                            let mut i = at;
                            while i < names.len()
                                && i < at + READ_AROUND
                                && (i == at || !is(&filled, names[i].0))
                            {
                                let (p, d, off) = names[i];
                                if is(&filled, p) {
                                    i += 1;
                                    continue;
                                }
                                let found = store.read_named(off, &mut page[..], &d);
                                let whole = found == Found::Whole;
                                if policy::page(true, whole, whole) != policy::Page::Fill {
                                    // Not had, or not its name: the touched page stops the machine,
                                    // a neighbour waits for its own touch. Nothing is filled while
                                    // the guest can step; then only our own waiting threads are freed.
                                    if i == at {
                                        let _ = stats.failed.compare_exchange(
                                            0,
                                            p + 1,
                                            Ordering::Relaxed,
                                            Ordering::Relaxed,
                                        );
                                        // Before the stop, so whoever sees the stop sees its name.
                                        let code = hologram_hv_policy::hv_read_code::run(
                                            Piece::Page as u64,
                                            found as u64,
                                        );
                                        stats.refused.store(code, Ordering::Relaxed);
                                        halt(&format!(
                                            "page {p} is missing from the store or is not what its name names"
                                        ));
                                        free(p);
                                    }
                                    break;
                                }
                                let answer = copy(p, &page[..]);
                                if !policy::filled(answer) {
                                    halt(&format!("page {p} could not be filled: {answer:?}"));
                                    free(p);
                                    break;
                                }
                                set(&filled, p);
                                stats.fetched.fetch_add(1, Ordering::Relaxed);
                                stats.bytes.fetch_add(PAGE, Ordering::Relaxed);
                                i += 1;
                            }
                        }
                        Err(at) => {
                            // The run of unnamed pages between the named neighbours, within 2 MiB.
                            let lo_named = if at == 0 { 0 } else { names[at - 1].0 + 1 };
                            let hi_named = names.get(at).map_or(pages, |n| n.0);
                            let window = index & !511;
                            let (mut lo, mut hi) = (index, index + 1);
                            while lo > lo_named.max(window) && !is(&filled, lo - 1) {
                                lo -= 1;
                            }
                            while hi < hi_named.min(window + 512) && !is(&filled, hi) {
                                hi += 1;
                            }
                            // Only the pages the call reports done are marked; an existing page
                            // is passed, and the rest asked again.
                            let (done, answer) = zero(lo, hi, &mut |p| set(&filled, p));
                            stats.zeroed.fetch_add(done, Ordering::Relaxed);
                            if !policy::filled(answer) {
                                halt(&format!("pages {lo} to {hi} could not be filled: {answer:?}"));
                            }
                        }
                    }
                }
            })
    }

    /// Named pages already in RAM: the working set so far.
    #[must_use]
    pub fn filled_named(&self, names: &[(u64, [u8; 32], u64)]) -> Vec<u64> {
        names
            .iter()
            .filter(|n| is_set(&self.filled, n.0))
            .map(|n| n.0)
            .collect()
    }

    /// Bring `hot` (pages a previous wake touched before its guest was ready) in ahead of the
    /// guest, in pack order, reading runs of adjacent pieces in one read each. A page the guest
    /// reaches first is served by the fault thread; whichever fills it first wins.
    ///
    /// # Errors
    ///
    /// When the thread cannot start.
    pub fn prefetch(
        &self,
        base: u64,
        names: Arc<Vec<(u64, [u8; 32], u64)>>,
        hot: Vec<u64>,
        store: Arc<PackStore>,
    ) -> io::Result<std::thread::JoinHandle<()>> {
        let fd = self.uffd.try_clone()?;
        let stats = self.stats.clone();
        let filled = self.filled.clone();
        let stop = self.stop.clone();
        std::thread::Builder::new()
            .name("hv-prefetch".into())
            .stack_size(256 << 10)
            .spawn(move || {
                crate::kvm::seccomp::confine(crate::kvm::seccomp::Role::Pager);
                let mut want: Vec<(u64, [u8; 32], u64)> = hot
                    .iter()
                    .filter_map(|p| {
                        names
                            .binary_search_by_key(p, |n| n.0)
                            .ok()
                            .map(|i| names[i])
                    })
                    .collect();
                want.sort_unstable_by_key(|n| n.2);
                const STRIDE: u64 = PAGE + 36;
                let mut buf = vec![0u8; (64 * STRIDE) as usize];
                let mut i = 0;
                while i < want.len() && !stop.load(Ordering::Relaxed) {
                    // A run of pieces laid out back to back in the pack.
                    let mut j = i + 1;
                    while j < want.len() && j - i < 64 && want[j].2 == want[j - 1].2 + STRIDE {
                        j += 1;
                    }
                    let span = ((j - i) as u64 - 1) * STRIDE + PAGE;
                    if store
                        .read_into(want[i].2, &mut buf[..span as usize])
                        .is_ok()
                    {
                        for (k, (p, d, _)) in want[i..j].iter().enumerate() {
                            if is_set(&filled, *p) {
                                continue;
                            }
                            let at = k * STRIDE as usize;
                            let page = &buf[at..at + PAGE as usize];
                            // `hvPage`: only a page that is its name is brought ahead; any other
                            // is left for its first touch, where the fault server stops the machine.
                            if policy::page(true, true, kappa::digest(page) == *d)
                                != policy::Page::Fill
                            {
                                continue;
                            }
                            let mut c = UffdioCopy {
                                dst: base + p * PAGE,
                                src: page.as_ptr() as u64,
                                len: PAGE,
                                mode: 0,
                                copy: 0,
                            };
                            // SAFETY: copies one page from our buffer into the registered range; a
                            // page the fault thread filled first is refused with EEXIST, harmlessly.
                            if unsafe { libc::ioctl(fd.as_raw_fd(), UFFDIO_COPY, &mut c) } == 0 {
                                set_bit(&filled, *p);
                                stats.fetched.fetch_add(1, Ordering::Relaxed);
                                stats.bytes.fetch_add(PAGE, Ordering::Relaxed);
                            }
                        }
                    }
                    i = j;
                }
            })
    }

    /// End the serving and the prefetching thread.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for Pager {
    /// A wake refused after its pager started ends both threads too.
    fn drop(&mut self) {
        self.stop();
    }
}
