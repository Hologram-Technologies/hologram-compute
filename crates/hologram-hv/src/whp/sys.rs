//! The Windows Hypervisor Platform's calls, each behind a safe function.
//!
//! This file and `mem.rs` hold the backend's `unsafe`. Every block states what it relies on. A
//! register value crosses the boundary as two 64-bit words in a 16-byte aligned cell ([`Val`]):
//! the platform reads register arrays with aligned 128-bit moves, and the `windows` crate's own
//! union is only 8-byte aligned on this toolchain (an unaligned array is an access violation
//! inside `WHvSetVirtualProcessorRegisters`, which is how this backend first failed).
#![allow(unsafe_code)]

use std::ffi::c_void;
use std::sync::Mutex;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Security::Cryptography::{
    BCryptGenRandom, BCRYPT_ALG_HANDLE, BCRYPT_USE_SYSTEM_PREFERRED_RNG,
};
use windows::Win32::System::Hypervisor::{
    WHvCancelRunVirtualProcessor, WHvCapabilityCodeHypervisorPresent,
    WHvCapabilityCodeSyntheticProcessorFeaturesBanks, WHvCreatePartition,
    WHvCreateVirtualProcessor, WHvDeletePartition, WHvGetCapability, WHvGetPartitionProperty,
    WHvGetVirtualProcessorInterruptControllerState2, WHvGetVirtualProcessorRegisters,
    WHvGetVirtualProcessorXsaveState, WHvMapGpaRange, WHvMapGpaRangeFlagExecute,
    WHvMapGpaRangeFlagRead, WHvMapGpaRangeFlagTrackDirtyPages, WHvMapGpaRangeFlagWrite,
    WHvPartitionPropertyCodeLocalApicEmulationMode, WHvPartitionPropertyCodeProcessorCount,
    WHvPartitionPropertyCodeReferenceTime, WHvPartitionPropertyCodeSyntheticProcessorFeaturesBanks,
    WHvQueryGpaRangeDirtyBitmap, WHvRequestInterrupt, WHvRunVirtualProcessor,
    WHvSetPartitionProperty, WHvSetVirtualProcessorInterruptControllerState2,
    WHvSetVirtualProcessorRegisters, WHvSetVirtualProcessorXsaveState, WHvSetupPartition,
    WHvSuspendPartitionTime, WHvX64LocalApicEmulationModeXApic, WHV_INTERRUPT_CONTROL,
    WHV_PARTITION_HANDLE, WHV_PARTITION_PROPERTY_CODE, WHV_REGISTER_NAME, WHV_REGISTER_VALUE,
    WHV_RUN_VP_EXIT_CONTEXT,
};
use windows::Win32::System::Power::{
    PowerRegisterSuspendResumeNotification, PowerUnregisterSuspendResumeNotification,
    DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS, HPOWERNOTIFY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    DEVICE_NOTIFY_CALLBACK, PBT_APMRESUMEAUTOMATIC, PBT_APMSUSPEND,
};

/// A register's name (the platform's number for it).
pub type Name = i32;

/// The general registers are numbered as the processor encodes them: `rax` is 0, `r15` is 15.
pub const RAX: Name = 0;
/// `rcx`.
pub const RCX: Name = 1;
/// `rdx`.
pub const RDX: Name = 2;
/// `rbx`.
pub const RBX: Name = 3;
/// `rip`.
pub const RIP: Name = 16;
/// `rflags`.
pub const RFLAGS: Name = 17;
/// `es`, then `cs, ss, ds, fs, gs, ldtr, tr` follow in order.
pub const ES: Name = 18;
/// `cs`.
pub const CS: Name = 19;
/// `ss`.
pub const SS: Name = 20;
/// `ds`.
pub const DS: Name = 21;
/// `fs`.
pub const FS: Name = 22;
/// `gs`.
pub const GS: Name = 23;
/// `tr`.
pub const TR: Name = 25;
/// `idtr`.
pub const IDTR: Name = 26;
/// `gdtr`.
pub const GDTR: Name = 27;
/// `cr0`.
pub const CR0: Name = 28;
/// `cr3`.
pub const CR3: Name = 30;
/// `cr4`.
pub const CR4: Name = 31;
/// `IA32_EFER`.
pub const EFER: Name = 0x2001;

/// A register's value: two words, aligned as the platform needs.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Val {
    /// The low word (all of a 64-bit register).
    pub lo: u64,
    /// The high word.
    pub hi: u64,
}

const _: () = assert!(std::mem::size_of::<Val>() == std::mem::size_of::<WHV_REGISTER_VALUE>());

impl Val {
    /// A 64-bit register.
    #[must_use]
    pub fn r64(v: u64) -> Self {
        Self { lo: v, hi: 0 }
    }
    /// A segment register: base, limit, selector and attributes.
    #[must_use]
    pub fn segment(base: u64, limit: u32, selector: u16, attributes: u16) -> Self {
        Self {
            lo: base,
            hi: u64::from(limit) | (u64::from(selector) << 32) | (u64::from(attributes) << 48),
        }
    }
    /// A descriptor table register: base and limit.
    #[must_use]
    pub fn table(base: u64, limit: u16) -> Self {
        Self {
            lo: u64::from(limit) << 48,
            hi: base,
        }
    }
}

/// The synthetic processor features asked for: hypervisor present, Hv1, the partition
/// reference counter, the interrupt-control and hypercall registers, the processor index, the
/// reference TSC page and the frequency registers (bits 0, 1, 3, 6, 7, 8, 9, 11 of bank 0).
const SYNTHETIC: u64 = 0xbcb;

fn err(what: &'static str) -> impl Fn(windows::core::Error) -> String {
    move |e| format!("{what}: {e}")
}

/// Whether the Windows Hypervisor Platform is enabled on this computer.
#[must_use]
pub fn present() -> bool {
    let mut present = 0u32;
    let mut written = 0u32;
    // SAFETY: the capability is a BOOL written into `present`, whose size is passed.
    let r = unsafe {
        WHvGetCapability(
            WHvCapabilityCodeHypervisorPresent,
            std::ptr::addr_of_mut!(present).cast(),
            4,
            Some(&mut written),
        )
    };
    r.is_ok() && present != 0
}

/// Why a virtual processor stopped running.
#[derive(Clone, Copy, Debug)]
pub enum Exit {
    /// An `in` or `out`.
    Io {
        /// The port.
        port: u16,
        /// Bytes moved (1, 2 or 4).
        size: u8,
        /// `out` rather than `in`.
        write: bool,
        /// `rax` at the instruction.
        rax: u64,
        /// A string or repeated form, which this backend does not carry out.
        string: bool,
        /// Where the next instruction is.
        next: u64,
    },
    /// An access to guest-physical memory nothing is mapped at.
    Memory {
        /// The address.
        gpa: u64,
        /// A write rather than a read.
        write: bool,
        /// The instruction's bytes (as many as the platform fetched).
        bytes: [u8; 16],
        /// How many of `bytes` are valid.
        n: u8,
        /// The instruction's address.
        rip: u64,
        /// Whether the processor is in 64-bit mode.
        long: bool,
    },
    /// `hlt` with nothing pending.
    Halt,
    /// The run was cancelled ([`Partition::cancel`]).
    Canceled,
    /// The guest cannot go on (a triple fault).
    Shutdown,
    /// Anything else: the platform's reason number and where it happened.
    Other {
        /// The exit reason.
        reason: i32,
        /// The instruction's address.
        rip: u64,
    },
}

#[repr(C, align(16))]
struct ExitCell(WHV_RUN_VP_EXIT_CONTEXT);

/// The most bytes of XSAVE or local APIC state this backend carries for one processor.
const AREA: usize = 16 << 10;

#[repr(C, align(64))]
struct Area([u8; AREA]);

/// Mark `file` sparse: a part never written takes no space and reads as zeros. Unmarked, Windows
/// writes zeros up to the first place written, gigabytes before that one write is answered.
///
/// # Errors
///
/// The system's: a file system without sparse files refuses.
pub fn set_sparse(file: &std::fs::File) -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    /// `FSCTL_SET_SPARSE`.
    const SET_SPARSE: u32 = 0x0009_00c4;
    let mut n = 0u32;
    let h = windows::Win32::Foundation::HANDLE(file.as_raw_handle());
    // SAFETY: the handle is the open file's and outlives the call; no buffer is passed, and the
    // count is a live local.
    unsafe {
        windows::Win32::System::IO::DeviceIoControl(
            h,
            SET_SPARSE,
            None,
            0,
            None,
            0,
            Some(&mut n),
            None,
        )
    }
    .map_err(|e| std::io::Error::from_raw_os_error(e.code().0 & 0xffff))
}

/// The host's time-stamp counter, now.
#[must_use]
pub fn host_tsc() -> u64 {
    // SAFETY: `rdtsc` reads a counter; every x86-64 processor has it.
    #[allow(unused_unsafe)]
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
}

/// Fill `out` from the system's own random source; `false` when it gives nothing.
#[must_use]
pub fn random(out: &mut [u8]) -> bool {
    // SAFETY: `out` is ours and its length is passed with it; the preferred source needs no handle.
    unsafe {
        BCryptGenRandom(
            BCRYPT_ALG_HANDLE::default(),
            out,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    }
    .is_ok()
}

/// Processor time this process has used so far, in seconds (kernel and user, every thread;
/// time its virtual processors spend running the guest counts).
#[must_use]
pub fn cpu_seconds() -> Option<f64> {
    use windows::Win32::Foundation::FILETIME;
    use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let (mut made, mut ended, mut kernel, mut user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    // SAFETY: the four out values are ours; the call only writes them.
    unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut made,
            &mut ended,
            &mut kernel,
            &mut user,
        )
    }
    .ok()?;
    let ticks = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    Some((ticks(kernel) + ticks(user)) as f64 / 1e7)
}

/// A partition: the platform's virtual machine.
pub struct Partition(WHV_PARTITION_HANDLE);

// SAFETY: a partition handle names a kernel object; the platform's calls on it may be made from
// any thread, and each virtual processor is run by one thread at a time (the backend's rule).
unsafe impl Send for Partition {}
// SAFETY: as above.
unsafe impl Sync for Partition {}

impl Partition {
    fn property<T>(
        &self,
        code: WHV_PARTITION_PROPERTY_CODE,
        v: &T,
        what: &'static str,
    ) -> Result<(), String> {
        // SAFETY: `v` is a live value of the size passed; the platform copies it.
        unsafe {
            WHvSetPartitionProperty(
                self.0,
                code,
                std::ptr::from_ref(v).cast(),
                std::mem::size_of::<T>() as u32,
            )
        }
        .map_err(err(what))
    }

    /// A partition of `vcpus` processors whose local APICs the platform emulates.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn new(vcpus: u32) -> Result<Self, String> {
        // SAFETY: no arguments; the handle is owned by the value returned.
        let p = Self(unsafe { WHvCreatePartition() }.map_err(err("create partition"))?);
        p.property(
            WHvPartitionPropertyCodeProcessorCount,
            &vcpus,
            "processor count",
        )?;
        p.property(
            WHvPartitionPropertyCodeLocalApicEmulationMode,
            &WHvX64LocalApicEmulationModeXApic,
            "apic emulation",
        )?;
        // Hyper-V's clock interface, so the guest calibrates nothing: the hypervisor's
        // identity, the reference counter and its TSC page, the frequency registers, and the
        // registers Linux sets up beside them (hypercall page, processor index, assist page).
        let mut cap = [0u64; 2];
        // SAFETY: a buffer of the size passed; the platform writes a bank count and one bank.
        unsafe {
            WHvGetCapability(
                WHvCapabilityCodeSyntheticProcessorFeaturesBanks,
                cap.as_mut_ptr().cast(),
                16,
                None,
            )
        }
        .map_err(err("synthetic features"))?;
        if cap[1] & SYNTHETIC != SYNTHETIC {
            return Err(format!(
                "whp.clock: this Windows does not offer Hyper-V's clock interface to a                  partition (wanted {SYNTHETIC:#x}, offered {:#x})",
                cap[1]
            ));
        }
        p.property(
            WHvPartitionPropertyCodeSyntheticProcessorFeaturesBanks,
            &[1u64, SYNTHETIC],
            "synthetic features",
        )?;
        // SAFETY: the partition is ours and not yet set up.
        unsafe { WHvSetupPartition(p.0) }.map_err(err("setup partition"))?;
        for i in 0..vcpus {
            // SAFETY: a processor index below the count just set.
            unsafe { WHvCreateVirtualProcessor(p.0, i, 0) }.map_err(err("create processor"))?;
        }
        Ok(p)
    }

    /// Map `len` bytes at host address `host` to guest-physical `gpa`, tracking writes when
    /// `track`.
    ///
    /// # Errors
    ///
    /// The platform's.
    ///
    /// # Safety
    ///
    /// `host..host + len` must be committed, page-aligned memory that stays mapped for as long
    /// as the partition exists.
    pub unsafe fn map(
        &self,
        host: *const c_void,
        gpa: u64,
        len: u64,
        track: bool,
    ) -> Result<(), String> {
        let mut flags =
            WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite | WHvMapGpaRangeFlagExecute;
        if track {
            flags |= WHvMapGpaRangeFlagTrackDirtyPages;
        }
        // SAFETY: the caller's contract.
        unsafe { WHvMapGpaRange(self.0, host, gpa, len, flags) }.map_err(err("map memory"))
    }

    /// The pages of `gpa..gpa + len` written since the last call, one bit a page.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn dirty(&self, gpa: u64, len: u64) -> Result<Vec<u64>, String> {
        let pages = len.div_ceil(4096) as usize;
        let mut bits = vec![0u64; pages.div_ceil(64)];
        // SAFETY: the bitmap is ours and its size in bytes is passed.
        unsafe {
            WHvQueryGpaRangeDirtyBitmap(
                self.0,
                gpa,
                len,
                Some(bits.as_mut_ptr()),
                (bits.len() * 8) as u32,
            )
        }
        .map_err(err("dirty bitmap"))?;
        Ok(bits)
    }

    /// Set registers of processor `vp`.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn set(&self, vp: u32, names: &[Name], values: &[Val]) -> Result<(), String> {
        assert_eq!(names.len(), values.len());
        // SAFETY: two arrays of equal length alive for the call; `Name` and `Val` have the
        // layout of the platform's register name and (aligned) register value.
        unsafe {
            WHvSetVirtualProcessorRegisters(
                self.0,
                vp,
                names.as_ptr().cast::<WHV_REGISTER_NAME>(),
                names.len() as u32,
                values.as_ptr().cast::<WHV_REGISTER_VALUE>(),
            )
        }
        .map_err(err("set registers"))
    }

    /// Read registers of processor `vp`.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn get(&self, vp: u32, names: &[Name]) -> Result<Vec<Val>, String> {
        let mut values = vec![Val::default(); names.len()];
        // SAFETY: as for `set`; the platform writes `names.len()` values.
        unsafe {
            WHvGetVirtualProcessorRegisters(
                self.0,
                vp,
                names.as_ptr().cast::<WHV_REGISTER_NAME>(),
                names.len() as u32,
                values.as_mut_ptr().cast::<WHV_REGISTER_VALUE>(),
            )
        }
        .map_err(err("get registers"))?;
        Ok(values)
    }

    /// Ask the local APICs to take an interrupt.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn interrupt(
        &self,
        mode: u8,
        logical: bool,
        level: bool,
        dest: u8,
        vector: u8,
    ) -> Result<(), String> {
        // Type:8, DestinationMode:4, TriggerMode:4.
        let c = WHV_INTERRUPT_CONTROL {
            _bitfield: u64::from(mode) | (u64::from(logical) << 8) | (u64::from(level) << 12),
            Destination: u32::from(dest),
            Vector: u32::from(vector),
        };
        // SAFETY: a live struct of the size passed.
        unsafe { WHvRequestInterrupt(self.0, &c, std::mem::size_of_val(&c) as u32) }
            .map_err(err("request interrupt"))
    }

    /// The floating-point and vector state of processor `vp` (the processor's XSAVE area).
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn xsave(&self, vp: u32) -> Result<Vec<u8>, String> {
        let mut area = Box::new(Area([0u8; AREA]));
        let mut written = 0u32;
        // SAFETY: the buffer is ours, 64-byte aligned, and its size is passed.
        unsafe {
            WHvGetVirtualProcessorXsaveState(
                self.0,
                vp,
                area.0.as_mut_ptr().cast(),
                AREA as u32,
                &mut written,
            )
        }
        .map_err(err("get xsave"))?;
        Ok(area.0[..(written as usize).min(AREA)].to_vec())
    }

    /// Restore what [`Partition::xsave`] gave.
    ///
    /// # Errors
    ///
    /// The platform's, or a state larger than this backend carries.
    pub fn set_xsave(&self, vp: u32, state: &[u8]) -> Result<(), String> {
        if state.len() > AREA {
            return Err("set xsave: the saved state is larger than this backend carries".into());
        }
        let mut area = Box::new(Area([0u8; AREA]));
        area.0[..state.len()].copy_from_slice(state);
        // SAFETY: an aligned buffer of ours holding `state.len()` bytes.
        unsafe {
            WHvSetVirtualProcessorXsaveState(self.0, vp, area.0.as_ptr().cast(), state.len() as u32)
        }
        .map_err(err("set xsave"))
    }

    /// The local APIC of processor `vp`, as the platform encodes it.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn apic(&self, vp: u32) -> Result<Vec<u8>, String> {
        let mut area = Box::new(Area([0u8; AREA]));
        let mut written = 0u32;
        // SAFETY: as for `xsave`.
        unsafe {
            WHvGetVirtualProcessorInterruptControllerState2(
                self.0,
                vp,
                area.0.as_mut_ptr().cast(),
                AREA as u32,
                Some(&mut written),
            )
        }
        .map_err(err("get apic"))?;
        Ok(area.0[..(written as usize).min(AREA)].to_vec())
    }

    /// Restore what [`Partition::apic`] gave.
    ///
    /// # Errors
    ///
    /// The platform's, or a state larger than this backend carries.
    pub fn set_apic(&self, vp: u32, state: &[u8]) -> Result<(), String> {
        if state.len() > AREA {
            return Err("set apic: the saved state is larger than this backend carries".into());
        }
        let mut area = Box::new(Area([0u8; AREA]));
        area.0[..state.len()].copy_from_slice(state);
        // SAFETY: as for `set_xsave`.
        unsafe {
            WHvSetVirtualProcessorInterruptControllerState2(
                self.0,
                vp,
                area.0.as_ptr().cast(),
                state.len() as u32,
            )
        }
        .map_err(err("set apic"))
    }

    /// Stop the partition's clocks (its reference time and the processors' time-stamp
    /// counters), so that what a sleep reads from them is one instant.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn suspend_time(&self) -> Result<(), String> {
        // SAFETY: a plain call on our partition.
        unsafe { WHvSuspendPartitionTime(self.0) }.map_err(err("suspend time"))
    }

    /// The partition's reference time, in units of 100 ns since it started.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn reference_time(&self) -> Result<u64, String> {
        let mut t = 0u64;
        // SAFETY: a `u64` of ours, whose size is passed.
        unsafe {
            WHvGetPartitionProperty(
                self.0,
                WHvPartitionPropertyCodeReferenceTime,
                std::ptr::addr_of_mut!(t).cast(),
                8,
                None,
            )
        }
        .map_err(err("get reference time"))?;
        Ok(t)
    }

    /// Set the partition's reference time (a wake continues the sleeping machine's).
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn set_reference_time(&self, t: u64) -> Result<(), String> {
        self.property(
            WHvPartitionPropertyCodeReferenceTime,
            &t,
            "set reference time",
        )
    }

    /// Make a running (or the next) [`Partition::run`] of `vp` return [`Exit::Canceled`].
    pub fn cancel(&self, vp: u32) {
        // SAFETY: plain values.
        let _ = unsafe { WHvCancelRunVirtualProcessor(self.0, vp, 0) };
    }

    /// Run processor `vp` until it exits. One thread at a time per processor.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn run(&self, vp: u32) -> Result<Exit, String> {
        let mut cell = ExitCell(WHV_RUN_VP_EXIT_CONTEXT::default());
        // SAFETY: the context is ours, aligned, and its size is passed.
        unsafe {
            WHvRunVirtualProcessor(
                self.0,
                vp,
                std::ptr::addr_of_mut!(cell.0).cast(),
                std::mem::size_of::<WHV_RUN_VP_EXIT_CONTEXT>() as u32,
            )
        }
        .map_err(err("run processor"))?;
        let x = &cell.0;
        let rip = x.VpContext.Rip;
        let next = rip + u64::from(x.VpContext._bitfield & 0xf);
        Ok(match x.ExitReason.0 {
            1 => {
                // SAFETY: the member the platform filled for a memory-access exit.
                let m = unsafe { x.Anonymous.MemoryAccess };
                // SAFETY: both views of the union are plain integers.
                let info = unsafe { m.AccessInfo.AsUINT32 };
                // SAFETY: as above.
                let state = unsafe { x.VpContext.ExecutionState.AsUINT16 };
                // SAFETY: as above.
                let cs = unsafe { x.VpContext.Cs.Anonymous.Attributes };
                Exit::Memory {
                    gpa: m.Gpa,
                    write: info & 3 == 1,
                    bytes: m.InstructionBytes,
                    n: m.InstructionByteCount.min(16),
                    rip,
                    // EFER.LMA and a code segment with the L bit.
                    long: state & (1 << 4) != 0 && cs & (1 << 13) != 0,
                }
            }
            2 => {
                // SAFETY: the member the platform filled for a port exit.
                let io = unsafe { x.Anonymous.IoPortAccess };
                // SAFETY: both views of the union are plain integers.
                let info = unsafe { io.AccessInfo.AsUINT32 };
                Exit::Io {
                    port: io.PortNumber,
                    size: ((info >> 1) & 7) as u8,
                    write: info & 1 != 0,
                    rax: io.Rax,
                    string: info & 0x30 != 0,
                    next,
                }
            }
            4 => Exit::Shutdown,
            8 => Exit::Halt,
            0x2001 => Exit::Canceled,
            reason => Exit::Other { reason, rip },
        })
    }
}

impl Drop for Partition {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and deleted once; its processors go with it.
        let _ = unsafe { WHvDeletePartition(self.0) };
    }
}

/// What hears of this computer's own sleep: `true` as it begins, `false` after it.
type Tell = Box<dyn Fn(bool) + Send + Sync>;

/// While this lives, Windows says when the computer goes to sleep and when it is back. It waits
/// for the answer to the first for about two seconds.
pub struct PowerWatch {
    handle: HPOWERNOTIFY,
    /// What Windows calls into. It is never freed, only emptied: Microsoft does not say that the
    /// end of a registration waits for a call on its way, and a late one must find it empty.
    told: &'static Mutex<Option<Tell>>,
}

impl PowerWatch {
    /// Tell `tell` from now on.
    ///
    /// # Errors
    ///
    /// The platform's.
    pub fn new(tell: Tell) -> Result<Self, String> {
        let told: &'static Mutex<Option<Tell>> = Box::leak(Box::new(Mutex::new(Some(tell))));
        let ask: &'static _ = Box::leak(Box::new(DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS {
            Callback: Some(on_power),
            Context: std::ptr::from_ref(told).cast_mut().cast(),
        }));
        let mut handle = std::ptr::null_mut();
        // SAFETY: `ask` and what it points to are never freed.
        let asked = unsafe {
            PowerRegisterSuspendResumeNotification(
                DEVICE_NOTIFY_CALLBACK,
                HANDLE(std::ptr::from_ref(ask).cast_mut().cast()),
                &raw mut handle,
            )
        };
        if let Err(e) = asked.ok() {
            empty(told);
            return Err(err("hear of the computer's sleep")(e));
        }
        Ok(Self {
            handle: HPOWERNOTIFY(handle as isize),
            told,
        })
    }
}

impl Drop for PowerWatch {
    fn drop(&mut self) {
        // SAFETY: registered in `new`, ended once.
        let _ = unsafe { PowerUnregisterSuspendResumeNotification(self.handle) };
        empty(self.told);
    }
}

/// Nothing is told any more. A call that runs now is waited for.
fn empty(told: &Mutex<Option<Tell>>) {
    *told
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

unsafe extern "system" fn on_power(told: *const c_void, what: u32, _: *const c_void) -> u32 {
    // SAFETY: what `PowerWatch::new` registered; it is never freed.
    let told = unsafe { &*told.cast::<Mutex<Option<Tell>>>() };
    let told = told
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(tell) = told.as_ref() {
        match what {
            PBT_APMSUSPEND => tell(true),
            PBT_APMRESUMEAUTOMATIC => tell(false),
            _ => {}
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::{on_power, present, Exit, Partition, PowerWatch, Val, CS, RFLAGS, RIP};
    use super::{PBT_APMRESUMEAUTOMATIC, PBT_APMSUSPEND};
    use crate::virtio::GuestMem;
    use crate::whp::mem::GuestRam;

    /// Windows may still be on its way when the watch ends: a late call finds nothing to tell.
    #[test]
    fn a_late_word_of_the_computers_sleep_tells_nothing() {
        let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let h = heard.clone();
        let Ok(watch) = PowerWatch::new(Box::new(move |s| h.lock().unwrap().push(s))) else {
            eprintln!("this computer does not say when it sleeps; not run");
            return;
        };
        let told = std::ptr::from_ref(watch.told).cast();
        let say = |what| {
            // SAFETY: what is told is never freed.
            assert_eq!(unsafe { on_power(told, what, std::ptr::null()) }, 0);
        };
        say(PBT_APMSUSPEND);
        say(PBT_APMRESUMEAUTOMATIC);
        drop(watch);
        assert_eq!(
            std::sync::Arc::strong_count(&heard),
            1,
            "what was told is gone"
        );
        say(PBT_APMSUSPEND);
        assert_eq!(*heard.lock().unwrap(), [true, false]);
    }

    /// A partition runs guest code and hands back its port write. Where the platform is not
    /// present (a computer or a CI runner without it), the test says so and checks nothing.
    #[test]
    fn a_partition_runs_guest_code() {
        if !present() {
            eprintln!("whp.absent: the Windows Hypervisor Platform is not present; not run");
            return;
        }
        let ram = GuestRam::new(1 << 20).expect("guest memory");
        // mov al, 0x41; out 0xf8, al; hlt
        ram.write(0x1000, &[0xb0, 0x41, 0xe6, 0xf8, 0xf4])
            .expect("in range");
        let part = Partition::new(1).expect("partition");
        // SAFETY: `ram` is committed and outlives `part` (declared first, dropped last).
        unsafe { part.map(ram.host_ptr(), 0, ram.len(), true) }.expect("map");
        part.set(
            0,
            &[CS, RIP, RFLAGS],
            &[
                Val::segment(0, 0xffff, 0, 0x9b),
                Val::r64(0x1000),
                Val::r64(2),
            ],
        )
        .expect("registers");
        match part.run(0).expect("run") {
            Exit::Io {
                port, write, rax, ..
            } => {
                assert_eq!(port, 0xf8);
                assert!(write);
                assert_eq!(rax as u8, 0x41);
            }
            _ => panic!("the guest's port write did not come back"),
        }
    }
}
