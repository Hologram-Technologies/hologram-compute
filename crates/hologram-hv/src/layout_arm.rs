//! Where everything sits in an arm64 guest's physical address space.
//!
//! The map is the one QEMU `virt` uses, so a distribution kernel that reads a device tree
//! finds RAM, the GIC, the console and virtio-mmio at the addresses that tree names.

/// Bytes per page.
pub const PAGE: u64 = 4096;
/// Guest RAM starts here.
pub const RAM_BASE: u64 = 0x4000_0000;
/// GICv3 distributor.
pub const GICD_BASE: u64 = 0x0800_0000;
/// GICv3 redistributors.
pub const GICR_BASE: u64 = 0x080A_0000;
/// PL011 console.
pub const UART_BASE: u64 = 0x0900_0000;
/// PL011 window size.
pub const UART_SIZE: u64 = 0x1000;
/// First virtio-mmio window.
pub const MMIO_BASE: u64 = 0x0a00_0000;
/// Bytes per virtio-mmio window.
pub const MMIO_SIZE: u64 = 0x200;
/// Device tree is placed this far above RAM base.
pub const DTB_OFFSET: u64 = 0x0400_0000;
/// Initrd is placed this far above RAM base.
pub const INITRD_OFFSET: u64 = 0x0600_0000;
/// SPI INTID of the PL011.
pub const UART_INTID: u32 = 33;
/// First virtio SPI INTID (slot 0).
pub const VIRTIO_INTID: u32 = 48;

/// Kernel command line: PL011 console, a shell as init, virtio-mmio named on the command line
/// so the unmodified virt kernel loads its modules.
pub const CMDLINE: &str = "console=ttyAMA0 rdinit=/usr/bin/sh panic=-1";
