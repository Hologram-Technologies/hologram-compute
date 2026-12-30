//! Guest RAM for the Mac backend: one anonymous mapping, copied in and out by bounds.
#![allow(unsafe_code)]

use crate::layout_arm::PAGE;
use crate::virtio::{GuestMem, OutOfRange};

/// Guest RAM, mapped into the VM at [`crate::layout_arm::RAM_BASE`].
pub struct GuestRam {
    ptr: *mut u8,
    len: u64,
}

// SAFETY: the mapping is plain bytes shared with the guest; host access is a bounded copy.
unsafe impl Send for GuestRam {}
// SAFETY: as above.
unsafe impl Sync for GuestRam {}

impl GuestRam {
    /// Map `len` bytes of zeroed RAM.
    ///
    /// # Errors
    ///
    /// The kernel's `mmap` failure.
    pub fn new(len: u64) -> std::io::Result<Self> {
        let n = usize::try_from(len).map_err(|_| std::io::Error::other("ram too large"))?;
        // SAFETY: anonymous private mapping of `n` bytes; no existing memory is replaced.
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                n,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            ptr: ptr.cast(),
            len,
        })
    }

    /// Host address of the mapping.
    #[must_use]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Bytes of RAM.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    fn off(&self, gpa: u64, n: u64) -> Result<usize, OutOfRange> {
        let base = crate::layout_arm::RAM_BASE;
        let end = gpa.checked_add(n).ok_or(OutOfRange)?;
        if gpa < base || end > base + self.len {
            return Err(OutOfRange);
        }
        usize::try_from(gpa - base).map_err(|_| OutOfRange)
    }
}

impl Drop for GuestRam {
    fn drop(&mut self) {
        if let Ok(n) = usize::try_from(self.len) {
            // SAFETY: this mapping was made by `new` and is unmapped once.
            unsafe {
                libc::munmap(self.ptr.cast(), n);
            }
        }
    }
}

impl GuestMem for GuestRam {
    fn read(&self, gpa: u64, buf: &mut [u8]) -> Result<(), OutOfRange> {
        let off = self.off(gpa, buf.len() as u64)?;
        // SAFETY: `off` and `buf.len()` lie inside the mapping.
        unsafe {
            core::ptr::copy_nonoverlapping(self.ptr.add(off), buf.as_mut_ptr(), buf.len());
        }
        Ok(())
    }

    fn write(&self, gpa: u64, data: &[u8]) -> Result<(), OutOfRange> {
        let off = self.off(gpa, data.len() as u64)?;
        // SAFETY: `off` and `data.len()` lie inside the mapping.
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(off), data.len());
        }
        Ok(())
    }
}

const _: () = assert!(PAGE == 4096);
