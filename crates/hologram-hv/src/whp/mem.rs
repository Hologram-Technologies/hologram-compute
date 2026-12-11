//! Guest RAM on Windows: one committed allocation, and what the host wrote into it.
#![allow(unsafe_code)]

use std::ffi::c_void;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};

use windows::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, K32QueryWorkingSetEx, PROCESS_MEMORY_COUNTERS,
    PSAPI_WORKING_SET_EX_INFORMATION,
};
use windows::Win32::System::Threading::GetCurrentProcess;

use crate::layout::PAGE;
use crate::virtio::{GuestMem, OutOfRange};

/// Guest RAM.
pub struct GuestRam {
    ptr: *mut u8,
    len: u64,
    /// Pages the host (a loader or a device) wrote since the last [`GuestRam::take_host_dirty`].
    host_dirty: Vec<AtomicU64>,
}

// SAFETY: the allocation is plain memory shared with the guest, which writes it concurrently
// anyway; every host access is a bounded copy, never a reference held across calls.
unsafe impl Send for GuestRam {}
// SAFETY: as above.
unsafe impl Sync for GuestRam {}

impl GuestRam {
    /// Allocate `len` bytes of zeroed memory. Windows charges the whole size against the
    /// commit limit at once, and gives each page physical memory when it is first touched.
    ///
    /// # Errors
    ///
    /// The system's (most often: not enough commit left for a machine this size).
    pub fn new(len: u64) -> io::Result<Self> {
        // SAFETY: a fresh allocation; no existing memory is affected.
        let ptr =
            unsafe { VirtualAlloc(None, len as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        if ptr.is_null() {
            return Err(io::Error::last_os_error());
        }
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

    /// The host address of guest physical 0, for the partition's mapping.
    #[must_use]
    pub fn host_ptr(&self) -> *const c_void {
        self.ptr.cast()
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

    fn mark(&self, at: u64, n: usize) {
        if n == 0 {
            return;
        }
        for p in at / PAGE..=(at + n as u64 - 1) / PAGE {
            self.host_dirty[(p / 64) as usize].fetch_or(1 << (p % 64), Ordering::Relaxed);
        }
    }

    /// Put back a page a wake read from the store, at `at`, its place in this RAM (a page's
    /// number times its size): written, but not marked as changed (its name is already known).
    ///
    /// # Errors
    ///
    /// [`OutOfRange`].
    pub fn load(&self, at: u64, data: &[u8]) -> Result<(), OutOfRange> {
        self.within(at, data.len())?;
        // SAFETY: the range is inside the allocation (checked above).
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(at as usize), data.len());
        };
        Ok(())
    }

    /// Bytes of guest RAM that hold physical memory now (pages in this process's working set).
    #[must_use]
    pub fn resident(&self) -> u64 {
        const STEP: u64 = 1 << 16;
        let pages = self.len / PAGE;
        let mut held = 0u64;
        let mut first = 0u64;
        while first < pages {
            let n = STEP.min(pages - first);
            let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = (first..first + n)
                .map(|p| PSAPI_WORKING_SET_EX_INFORMATION {
                    // SAFETY: the address is inside the allocation; it is only asked about.
                    VirtualAddress: unsafe { self.ptr.add((p * PAGE) as usize) }.cast(),
                    ..Default::default()
                })
                .collect();
            // SAFETY: `info` is ours, of the size given; the call only reads page states.
            let ok = unsafe {
                K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    info.as_mut_ptr().cast(),
                    std::mem::size_of_val(info.as_slice()) as u32,
                )
            };
            if ok.as_bool() {
                // SAFETY: the union's `Flags` view is plain bits; bit 0 says the page is held.
                held += info
                    .iter()
                    .filter(|i| unsafe { i.VirtualAttributes.Flags } & 1 != 0)
                    .count() as u64;
            }
            first += n;
        }
        held * PAGE
    }

    /// The host-written bitmap since the last call, cleared.
    pub fn take_host_dirty(&self) -> Vec<u64> {
        self.host_dirty
            .iter()
            .map(|w| w.swap(0, Ordering::Relaxed))
            .collect()
    }

    /// Copy page `i` out.
    ///
    /// # Errors
    ///
    /// [`OutOfRange`].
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
        // SAFETY: the range is inside the allocation (checked above) and `buf` is ours.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(at as usize), buf.as_mut_ptr(), buf.len());
        };
        Ok(())
    }

    fn write(&self, gpa: u64, data: &[u8]) -> Result<(), OutOfRange> {
        let at = self.place(gpa, data.len())?;
        // SAFETY: as for `read`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(at as usize), data.len());
        };
        self.mark(at, data.len());
        Ok(())
    }
}

impl Drop for GuestRam {
    fn drop(&mut self) {
        // SAFETY: the allocation made in `new`, released once; the partition that mapped it is
        // dropped first (field order in the machine).
        let _ = unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE) };
    }
}

/// This process's working set, in bytes: every page of it that holds physical memory.
#[must_use]
pub fn working_set() -> Option<u64> {
    let mut c = PROCESS_MEMORY_COUNTERS::default();
    // SAFETY: `c` is ours and of the size given.
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut c,
            std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        )
    };
    ok.as_bool().then_some(c.WorkingSetSize as u64)
}
