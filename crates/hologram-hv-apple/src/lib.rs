//! Hypervisor.framework on Apple silicon: the C calls, and wrappers that return the framework's code.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
#![allow(unsafe_code)]

#[link(name = "Hypervisor", kind = "framework")]
extern "C" {
    fn hv_vm_create(config: *mut core::ffi::c_void) -> i32;
    fn hv_vm_destroy() -> i32;
    fn hv_vm_map(addr: *mut core::ffi::c_void, ipa: u64, size: usize, flags: u64) -> i32;
    fn hv_vm_unmap(ipa: u64, size: usize) -> i32;
    fn hv_vcpu_create(vcpu: *mut u64, exit: *mut *mut Exit, config: *mut core::ffi::c_void) -> i32;
    fn hv_vcpu_destroy(vcpu: u64) -> i32;
    fn hv_vcpu_run(vcpu: u64) -> i32;
    fn hv_vcpu_get_reg(vcpu: u64, reg: u32, value: *mut u64) -> i32;
    fn hv_vcpu_set_reg(vcpu: u64, reg: u32, value: u64) -> i32;
    fn hv_vcpus_exit(vcpus: *mut u64, count: u32) -> i32;
    fn hv_gic_config_create() -> *mut core::ffi::c_void;
    fn hv_gic_config_set_distributor_base(config: *mut core::ffi::c_void, base: u64) -> i32;
    fn hv_gic_config_set_redistributor_base(config: *mut core::ffi::c_void, base: u64) -> i32;
    fn hv_gic_create(config: *mut core::ffi::c_void) -> i32;
    fn hv_gic_set_spi(intid: u32, level: bool) -> i32;
}

/// `HV_SUCCESS`.
pub const OK: i32 = 0;
/// Guest memory may be read, written and executed.
pub const MEM_RWX: u64 = 7;
/// `HV_REG_PC`.
pub const REG_PC: u32 = 31;
/// `HV_REG_CPSR`.
pub const REG_CPSR: u32 = 34;
/// `HV_EXIT_REASON_EXCEPTION`.
pub const EXIT_EXCEPTION: u32 = 1;
/// `HV_EXIT_REASON_CANCELED`.
pub const EXIT_CANCELED: u32 = 0;

/// The exit record the framework writes.
#[repr(C)]
pub struct Exit {
    /// Why the vCPU left the guest.
    pub reason: u32,
    _pad: u32,
    /// The exception that caused the exit.
    pub exception: Exception,
}

/// Syndrome and fault addresses of an exception exit.
#[repr(C)]
pub struct Exception {
    /// ESR_EL2 value.
    pub syndrome: u64,
    /// Guest virtual address.
    pub virtual_address: u64,
    /// Guest physical address.
    pub physical_address: u64,
}

fn check(rc: i32) -> Result<(), i32> {
    if rc == OK {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Create the process's VM.
///
/// # Errors
///
/// The framework's `hv_return_t`.
pub fn vm_create() -> Result<(), i32> {
    // SAFETY: a null config asks for the default VM; this process owns at most one.
    check(unsafe { hv_vm_create(core::ptr::null_mut()) })
}

/// Destroy the process's VM.
pub fn vm_destroy() {
    // SAFETY: paired with `vm_create`; failure is ignored at teardown.
    let _ = unsafe { hv_vm_destroy() };
}

/// Map host pages into the guest at `ipa`.
///
/// # Errors
///
/// The framework's `hv_return_t`.
pub fn vm_map(addr: *mut u8, ipa: u64, size: usize) -> Result<(), i32> {
    // SAFETY: `addr` is a live mapping of `size` bytes owned by the caller.
    check(unsafe { hv_vm_map(addr.cast(), ipa, size, MEM_RWX) })
}

/// Unmap guest pages at `ipa`.
pub fn vm_unmap(ipa: u64, size: usize) {
    // SAFETY: paired with `vm_map` of the same range.
    let _ = unsafe { hv_vm_unmap(ipa, size) };
}

/// Create the in-kernel GICv3 at the given bases.
///
/// # Errors
///
/// The framework's `hv_return_t`, or `-1` when the config object is missing.
pub fn gic_create(dist: u64, redist: u64) -> Result<(), i32> {
    // SAFETY: the config object is created by the framework and used only here.
    unsafe {
        let cfg = hv_gic_config_create();
        if cfg.is_null() {
            return Err(-1);
        }
        check(hv_gic_config_set_distributor_base(cfg, dist))?;
        check(hv_gic_config_set_redistributor_base(cfg, redist))?;
        check(hv_gic_create(cfg))
    }
}

/// Create a vCPU; returns its id and the exit record the framework owns.
///
/// # Errors
///
/// The framework's `hv_return_t`.
pub fn vcpu_create() -> Result<(u64, *mut Exit), i32> {
    let mut id = 0u64;
    let mut exit = core::ptr::null_mut();
    // SAFETY: out-pointers are to locals; a null config asks for the default vCPU.
    check(unsafe { hv_vcpu_create(&mut id, &mut exit, core::ptr::null_mut()) })?;
    Ok((id, exit))
}

/// Destroy vCPU `id`.
pub fn vcpu_destroy(id: u64) {
    // SAFETY: `id` was returned by `vcpu_create` on this thread.
    let _ = unsafe { hv_vcpu_destroy(id) };
}

/// Run vCPU `id` until it exits.
///
/// # Errors
///
/// The framework's `hv_return_t`.
pub fn vcpu_run(id: u64) -> Result<(), i32> {
    // SAFETY: `id` is this thread's vCPU.
    check(unsafe { hv_vcpu_run(id) })
}

/// Read a general register.
///
/// # Errors
///
/// The framework's `hv_return_t`.
pub fn get_reg(id: u64, reg: u32) -> Result<u64, i32> {
    let mut v = 0u64;
    // SAFETY: `id` is this thread's vCPU; `v` is a local.
    check(unsafe { hv_vcpu_get_reg(id, reg, &mut v) })?;
    Ok(v)
}

/// Write a general register.
///
/// # Errors
///
/// The framework's `hv_return_t`.
pub fn set_reg(id: u64, reg: u32, value: u64) -> Result<(), i32> {
    // SAFETY: `id` is this thread's vCPU.
    check(unsafe { hv_vcpu_set_reg(id, reg, value) })
}

/// Kick a running vCPU out of the guest.
pub fn vcpu_exit(id: u64) {
    let mut one = id;
    // SAFETY: `one` is a live vCPU id.
    let _ = unsafe { hv_vcpus_exit(&mut one, 1) };
}

/// Raise or lower a GIC SPI.
pub fn set_spi(intid: u32, level: bool) {
    // SAFETY: the GIC was created for this VM; `intid` is one the caller advertised.
    let _ = unsafe { hv_gic_set_spi(intid, level) };
}

/// Xn register number.
#[must_use]
pub fn x(n: u32) -> u32 {
    n
}

/// Reason, syndrome and guest physical address of the last exit.
#[must_use]
pub fn exit_view(exit: *mut Exit) -> Option<(u32, u64, u64)> {
    if exit.is_null() {
        return None;
    }
    // SAFETY: the framework owns `exit` for the life of the vCPU that created it.
    let e = unsafe { &*exit };
    Some((e.reason, e.exception.syndrome, e.exception.physical_address))
}
