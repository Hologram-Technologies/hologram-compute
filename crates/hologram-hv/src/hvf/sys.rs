//! Hypervisor.framework wrappers: framework codes become [`MachineError`].

use crate::machine::MachineError;

pub use hologram_hv_apple::{Exit, EXIT_CANCELED, EXIT_EXCEPTION, REG_CPSR, REG_PC};

fn host(what: &'static str) -> impl Fn(i32) -> MachineError {
    move |rc| MachineError::Host(format!("{what}: {rc}"))
}

/// Create the process's VM.
pub fn vm_create() -> Result<(), MachineError> {
    hologram_hv_apple::vm_create().map_err(host("hv_vm_create"))
}

/// Destroy the process's VM.
pub fn vm_destroy() {
    hologram_hv_apple::vm_destroy();
}

/// Map host pages into the guest at `ipa`.
pub fn vm_map(addr: *mut u8, ipa: u64, size: usize) -> Result<(), MachineError> {
    hologram_hv_apple::vm_map(addr, ipa, size).map_err(host("hv_vm_map"))
}

/// Unmap guest pages at `ipa`.
pub fn vm_unmap(ipa: u64, size: usize) {
    hologram_hv_apple::vm_unmap(ipa, size);
}

/// Create the in-kernel GICv3 at the given bases.
pub fn gic_create(dist: u64, redist: u64) -> Result<(), MachineError> {
    hologram_hv_apple::gic_create(dist, redist).map_err(host("hv_gic_create"))
}

/// Create a vCPU; returns its id and the exit record the framework owns.
pub fn vcpu_create() -> Result<(u64, *mut Exit), MachineError> {
    hologram_hv_apple::vcpu_create().map_err(host("hv_vcpu_create"))
}

/// Destroy vCPU `id`.
pub fn vcpu_destroy(id: u64) {
    hologram_hv_apple::vcpu_destroy(id);
}

/// Run vCPU `id` until it exits.
pub fn vcpu_run(id: u64) -> Result<(), MachineError> {
    hologram_hv_apple::vcpu_run(id).map_err(host("hv_vcpu_run"))
}

/// Read a general register.
pub fn get_reg(id: u64, reg: u32) -> Result<u64, MachineError> {
    hologram_hv_apple::get_reg(id, reg).map_err(host("hv_vcpu_get_reg"))
}

/// Write a general register.
pub fn set_reg(id: u64, reg: u32, value: u64) -> Result<(), MachineError> {
    hologram_hv_apple::set_reg(id, reg, value).map_err(host("hv_vcpu_set_reg"))
}

/// Kick a running vCPU out of the guest.
pub fn vcpu_exit(id: u64) {
    hologram_hv_apple::vcpu_exit(id);
}

/// Raise or lower a GIC SPI.
pub fn set_spi(intid: u32, level: bool) {
    hologram_hv_apple::set_spi(intid, level);
}

/// Xn register number.
#[must_use]
pub fn x(n: u32) -> u32 {
    hologram_hv_apple::x(n)
}

/// Reason, syndrome and guest physical address of the last exit.
#[must_use]
pub fn exit_view(exit: *mut Exit) -> Option<(u32, u64, u64)> {
    hologram_hv_apple::exit_view(exit)
}
