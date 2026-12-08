//! Where everything sits in the guest's physical address space.
//!
//! RAM starts at 0 and is one region up to [`MAX_RAM`], below the device window, so one KVM
//! memory slot covers it and one dirty bitmap names it. The boot structures sit in the first
//! megabyte, under the kernel's 16 MiB load address, where the kernel reserves them.

/// Bytes per page: the unit of κ naming, dirty tracking and lazy fetch.
pub const PAGE: u64 = 4096;

/// The guest's GDT for the PVH entry (null, code, data, TSS).
pub const GDT_ADDR: u64 = 0x500;
/// `hvm_start_info`, whose address the PVH entry receives in `ebx`.
pub const START_INFO_ADDR: u64 = 0x6000;
/// The initrd's module entry, after `hvm_start_info`.
pub const MODLIST_ADDR: u64 = 0x6040;
/// The E820 map handed to the kernel.
pub const MEMMAP_ADDR: u64 = 0x7000;
/// The kernel command line (at most [`CMDLINE_MAX`] bytes).
pub const CMDLINE_ADDR: u64 = 0x2_0000;
/// The longest command line.
pub const CMDLINE_MAX: u64 = 0x1000;
/// The ACPI root pointer, where the tab's emulator puts it; the tables follow it.
pub const RSDP_ADDR: u64 = 0xF_0000;
/// The PM1a event block a full FADT names (status and enable), as in the emulator.
pub const PM1A_EVT_PORT: u16 = 0x600;
/// The PM1a control block (reads `SCI_EN`: always in ACPI mode).
pub const PM1A_CNT_PORT: u16 = 0x604;
/// The end of conventional memory below 1 MiB that the kernel may use.
pub const EBDA_START: u64 = 0x9_FC00;
/// The start of high memory.
pub const HIMEM_START: u64 = 0x10_0000;

/// The most RAM one region holds: everything below the device window.
pub const MAX_RAM: u64 = 0xC000_0000;

/// The first virtio-mmio window; each device has [`MMIO_SIZE`] bytes after the one before.
/// The windows and their interrupt lines are the tab emulator's (`x64.rs`), so a guest's
/// drivers bind to the same addresses on either engine.
pub const MMIO_BASE: u64 = 0xD000_0000;
/// Bytes per virtio-mmio window.
pub const MMIO_SIZE: u64 = 0x200;

/// The I/O APIC.
pub const IOAPIC_ADDR: u64 = 0xFEC0_0000;
/// The local APICs.
pub const LAPIC_ADDR: u64 = 0xFEE0_0000;

/// COM1's I/O ports and interrupt line.
pub const COM1_PORT: u16 = 0x3F8;
/// COM1's interrupt line (GSI).
pub const COM1_GSI: u32 = 4;

/// The devices, in window order, with their interrupt lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// virtio-blk: the root disk.
    Blk = 0,
    /// virtio-9p: `/workspace`.
    Fs = 1,
    /// virtio-net: the guest's only way out, through the host's proxy.
    Net = 2,
    /// virtio-vsock: the guest agent's channel (native only; the emulator has none).
    Vsock = 3,
    /// virtio-gpu: the screen (native only).
    Gpu = 4,
    /// virtio-input: the keyboard (native only).
    Keys = 5,
    /// virtio-input: the absolute pointer (native only).
    Pointer = 6,
    /// virtio-blk: a volume, a second disk whose writes are kept in the owner's file (native
    /// only). A machine has this device only when it is started with a volume; it is not in
    /// [`Slot::ALL`], so a machine without one is described and saved exactly as before.
    Volume = 7,
}

impl Slot {
    /// Every slot, in window order.
    pub const ALL: [Slot; 7] = [
        Slot::Blk,
        Slot::Fs,
        Slot::Net,
        Slot::Vsock,
        Slot::Gpu,
        Slot::Keys,
        Slot::Pointer,
    ];
    /// The slots of a machine: [`Slot::ALL`], and the volume's after them when it has one.
    #[must_use]
    pub fn of(volume: bool) -> &'static [Slot] {
        const WITH: [Slot; 8] = [
            Slot::Blk,
            Slot::Fs,
            Slot::Net,
            Slot::Vsock,
            Slot::Gpu,
            Slot::Keys,
            Slot::Pointer,
            Slot::Volume,
        ];
        if volume {
            &WITH
        } else {
            &WITH[..7]
        }
    }
    /// The ACPI device name.
    #[must_use]
    pub fn name(self) -> [u8; 4] {
        [
            *b"VBLK", *b"V9PF", *b"VNET", *b"VSCK", *b"VGPU", *b"VKBD", *b"VPTR", *b"VVOL",
        ][self as usize]
    }
    /// The slot's MMIO window.
    #[must_use]
    pub fn base(self) -> u64 {
        MMIO_BASE + self as u64 * MMIO_SIZE
    }
    /// The slot's interrupt line: an ISA-numbered GSI, edge, active high, as in the emulator.
    /// The screen, keyboard and pointer, which the emulator does not have, take lines of the
    /// I/O APIC that no ISA device can claim.
    #[must_use]
    pub fn gsi(self) -> u32 {
        [11, 10, 12, 13, 16, 17, 18, 19][self as usize]
    }
}

/// The kernel command line: the serial console, the root disk, and no probing of hardware the
/// machine does not have. `quiet` as in the QEMU baseline.
pub const CMDLINE: &str = "console=ttyS0 root=/dev/vda rw quiet random.trust_cpu=on 8250.nr_uarts=1 \
i8042.noaux i8042.nomux i8042.nopnp i8042.dumbkbd tsc=reliable no_timer_check pci=off panic=-1 reboot=t";
