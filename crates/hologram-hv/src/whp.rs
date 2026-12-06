//! The Windows backend: the Windows Hypervisor Platform (WHP), in process.
//!
//! What runs today: the platform probe, a partition with xAPIC emulation, RAM mapped from one
//! `VirtualAlloc`, the kernel and initrd loaded by the same [`crate::boot`] code as on KVM, the
//! boot processor entered at the PVH entry, and a run loop serving the console's port exits.
//! Measured on this desktop (`hv whp`): the pinned kernel takes the PVH entry, enters long mode
//! and runs until its first I/O APIC access (a memory-access exit at `0xfec00000`). WHP has no
//! in-kernel I/O APIC or PIT, and its MMIO exits need an instruction emulator (`WHvEmulator`);
//! those two are what remain before the virtio devices (shared with KVM in [`crate::virtio`])
//! can be attached here.
#![allow(unsafe_code)]

use std::ffi::c_void;

use windows::Win32::System::Hypervisor::{
    WHvCapabilityCodeHypervisorPresent, WHvCreatePartition, WHvCreateVirtualProcessor,
    WHvDeletePartition, WHvGetCapability, WHvMapGpaRange, WHvMapGpaRangeFlagExecute,
    WHvMapGpaRangeFlagRead, WHvMapGpaRangeFlagWrite,
    WHvPartitionPropertyCodeLocalApicEmulationMode, WHvPartitionPropertyCodeProcessorCount,
    WHvRunVirtualProcessor, WHvRunVpExitReasonX64Halt, WHvRunVpExitReasonX64IoPortAccess,
    WHvSetPartitionProperty, WHvSetVirtualProcessorRegisters, WHvSetupPartition,
    WHvX64LocalApicEmulationModeXApic, WHvX64RegisterCr0, WHvX64RegisterCr4, WHvX64RegisterCs,
    WHvX64RegisterDs, WHvX64RegisterEfer, WHvX64RegisterEs, WHvX64RegisterFs, WHvX64RegisterGdtr,
    WHvX64RegisterGs, WHvX64RegisterRax, WHvX64RegisterRbx, WHvX64RegisterRflags,
    WHvX64RegisterRip, WHvX64RegisterSs, WHvX64RegisterTr, WHV_PARTITION_HANDLE, WHV_REGISTER_NAME,
    WHV_REGISTER_VALUE, WHV_RUN_VP_EXIT_CONTEXT, WHV_X64_SEGMENT_REGISTER, WHV_X64_TABLE_REGISTER,
};
use windows::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};

use crate::boot;
use crate::layout;
use crate::machine::MachineError;
use crate::virtio::serial::Serial;

fn host(what: &'static str) -> impl Fn(windows::core::Error) -> MachineError {
    move |e| MachineError::Host(format!("{what}: {e}"))
}

/// Whether the Windows Hypervisor Platform is enabled on this computer.
#[must_use]
pub fn available() -> bool {
    let mut present = 0u32;
    let mut written = 0u32;
    // SAFETY: the capability is a BOOL written into `present`.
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

/// A partition booting the kernel (see the module for what is not there yet).
pub struct WhpMachine {
    partition: WHV_PARTITION_HANDLE,
    ram: *mut c_void,
    len: u64,
    serial: Serial,
}

impl WhpMachine {
    /// Create a one-processor partition with `mem` bytes of RAM and load `elf` and `initrd`.
    ///
    /// # Errors
    ///
    /// [`MachineError`].
    pub fn new(mem: u64, elf: &[u8], initrd: &[u8]) -> Result<Self, MachineError> {
        if !available() {
            return Err(MachineError::NoHypervisor(
                "the Windows Hypervisor Platform is not enabled".into(),
            ));
        }
        let kernel = boot::Kernel::parse(elf).map_err(|e| MachineError::Boot(format!("{e:?}")))?;
        // SAFETY: plain WHP calls on a partition we own; buffers are locals of the right size.
        let partition = unsafe { WHvCreatePartition() }.map_err(host("create partition"))?;
        let mut m = Self {
            partition,
            ram: std::ptr::null_mut(),
            len: mem,
            serial: Serial::new(),
        };
        let count = 1u32;
        // SAFETY: as above.
        unsafe {
            WHvSetPartitionProperty(
                partition,
                WHvPartitionPropertyCodeProcessorCount,
                std::ptr::addr_of!(count).cast(),
                4,
            )
            .map_err(host("processor count"))?;
            let mode = WHvX64LocalApicEmulationModeXApic;
            WHvSetPartitionProperty(
                partition,
                WHvPartitionPropertyCodeLocalApicEmulationMode,
                std::ptr::addr_of!(mode).cast(),
                std::mem::size_of_val(&mode) as u32,
            )
            .map_err(host("apic mode"))?;
            WHvSetupPartition(partition).map_err(host("setup partition"))?;
            m.ram = VirtualAlloc(None, mem as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if m.ram.is_null() {
                return Err(MachineError::Host("VirtualAlloc".into()));
            }
            WHvMapGpaRange(
                partition,
                m.ram,
                0,
                mem,
                WHvMapGpaRangeFlagRead | WHvMapGpaRangeFlagWrite | WHvMapGpaRangeFlagExecute,
            )
            .map_err(host("map ram"))?;
            WHvCreateVirtualProcessor(partition, 0, 0).map_err(host("create vp"))?;
        }
        for &(paddr, off, n) in &kernel.segments {
            m.write(paddr, &elf[off..off + n])?;
        }
        let initrd_at = (mem - initrd.len() as u64) & !(layout::PAGE - 1);
        m.write(initrd_at, initrd)?;
        for (at, b) in boot::start_info(mem, initrd_at, initrd.len() as u64, layout::CMDLINE)
            .into_iter()
            .chain(boot::acpi_tables(1))
        {
            m.write(at, &b)?;
        }
        let gdt: Vec<u8> = boot::gdt().iter().flat_map(|g| g.to_le_bytes()).collect();
        m.write(layout::GDT_ADDR, &gdt)?;
        m.enter(kernel.pvh_entry)?;
        Ok(m)
    }

    fn write(&self, gpa: u64, data: &[u8]) -> Result<(), MachineError> {
        if gpa
            .checked_add(data.len() as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(MachineError::Boot("outside RAM".into()));
        }
        // SAFETY: inside our allocation (checked above).
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.ram.cast::<u8>().add(gpa as usize),
                data.len(),
            )
        };
        Ok(())
    }

    fn set(
        &self,
        names: &[WHV_REGISTER_NAME],
        values: &[WHV_REGISTER_VALUE],
    ) -> Result<(), MachineError> {
        // SAFETY: two arrays of equal length, alive for the call.
        unsafe {
            WHvSetVirtualProcessorRegisters(
                self.partition,
                0,
                names.as_ptr(),
                names.len() as u32,
                values.as_ptr(),
            )
        }
        .map_err(host("set registers"))
    }

    fn enter(&self, entry: u32) -> Result<(), MachineError> {
        let seg = |selector: u16, attributes: u16| {
            let mut s = WHV_X64_SEGMENT_REGISTER {
                Base: 0,
                Limit: 0xffff_ffff,
                Selector: selector,
                ..Default::default()
            };
            s.Anonymous.Attributes = attributes;
            WHV_REGISTER_VALUE { Segment: s }
        };
        let r64 = |v: u64| WHV_REGISTER_VALUE { Reg64: v };
        let names = [
            WHvX64RegisterCs,
            WHvX64RegisterDs,
            WHvX64RegisterEs,
            WHvX64RegisterFs,
            WHvX64RegisterGs,
            WHvX64RegisterSs,
            WHvX64RegisterTr,
            WHvX64RegisterGdtr,
            WHvX64RegisterCr0,
            WHvX64RegisterCr4,
            WHvX64RegisterEfer,
            WHvX64RegisterRflags,
            WHvX64RegisterRbx,
            WHvX64RegisterRip,
        ];
        let tr = {
            let mut s = WHV_X64_SEGMENT_REGISTER {
                Base: 0,
                Limit: 0x67,
                Selector: 0x18,
                ..Default::default()
            };
            s.Anonymous.Attributes = 0x8b;
            WHV_REGISTER_VALUE { Segment: s }
        };
        let gdtr = WHV_REGISTER_VALUE {
            Table: WHV_X64_TABLE_REGISTER {
                Pad: [0; 3],
                Limit: 31,
                Base: layout::GDT_ADDR,
            },
        };
        let values = [
            seg(0x08, 0xc09b),
            seg(0x10, 0xc093),
            seg(0x10, 0xc093),
            seg(0x10, 0xc093),
            seg(0x10, 0xc093),
            seg(0x10, 0xc093),
            tr,
            gdtr,
            r64(0x11),
            r64(0),
            r64(0),
            r64(0x2),
            r64(layout::START_INFO_ADDR),
            r64(u64::from(entry)),
        ];
        self.set(&names, &values)
    }

    /// Run until the processor halts with nothing to wake it, or `max_exits` exits pass. Returns
    /// the console output.
    ///
    /// # Errors
    ///
    /// WHP's.
    pub fn run(&mut self, max_exits: usize) -> Result<Vec<u8>, MachineError> {
        for _ in 0..max_exits {
            let mut exit = WHV_RUN_VP_EXIT_CONTEXT::default();
            // SAFETY: the exit context is written by WHP, sized as it expects.
            unsafe {
                WHvRunVirtualProcessor(
                    self.partition,
                    0,
                    std::ptr::addr_of_mut!(exit).cast(),
                    std::mem::size_of_val(&exit) as u32,
                )
            }
            .map_err(host("run vp"))?;
            match exit.ExitReason {
                r if r == WHvRunVpExitReasonX64IoPortAccess => {
                    // SAFETY: the union member WHP filled for this exit reason.
                    let io = unsafe { exit.Anonymous.IoPortAccess };
                    // SAFETY: as above.
                    let info = unsafe { io.AccessInfo.AsUINT32 };
                    let write = info & 1 != 0;
                    let port = io.PortNumber;
                    let mut rax = io.Rax;
                    if (layout::COM1_PORT..layout::COM1_PORT + 8).contains(&port) {
                        if write {
                            self.serial.write(port - layout::COM1_PORT, rax as u8);
                        } else {
                            rax = (rax & !0xff)
                                | u64::from(self.serial.read(port - layout::COM1_PORT).0);
                        }
                    } else if !write {
                        rax |= 0xff;
                    }
                    let len = u64::from(exit.VpContext._bitfield & 0xf);
                    let rip = exit.VpContext.Rip + len;
                    self.set(
                        &[WHvX64RegisterRip, WHvX64RegisterRax],
                        &[
                            WHV_REGISTER_VALUE { Reg64: rip },
                            WHV_REGISTER_VALUE { Reg64: rax },
                        ],
                    )?;
                }
                r if r == WHvRunVpExitReasonX64Halt => break,
                r => {
                    // SAFETY: for a memory-access exit WHP filled this member; for others the
                    // value is only printed.
                    let gpa = unsafe { exit.Anonymous.MemoryAccess.Gpa };
                    return Err(MachineError::Host(format!(
                        "exit reason {:#x} at rip {:#x} (gpa {gpa:#x}) after {} console bytes",
                        r.0,
                        exit.VpContext.Rip,
                        self.serial.tail.len()
                    )));
                }
            }
        }
        Ok(self.console())
    }

    /// The console's output so far.
    #[must_use]
    pub fn console(&self) -> Vec<u8> {
        self.serial.tail.iter().copied().collect()
    }
}

impl Drop for WhpMachine {
    fn drop(&mut self) {
        // SAFETY: the partition and allocation are ours and released once.
        unsafe {
            let _ = WHvDeletePartition(self.partition);
            if !self.ram.is_null() {
                let _ = VirtualFree(self.ram, 0, MEM_RELEASE);
            }
        }
    }
}
