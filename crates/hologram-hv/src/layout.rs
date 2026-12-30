//! Where everything sits in the guest's physical address space.
//!
//! RAM starts at 0 and runs up to [`LOW_RAM`], below the device window; what a machine has
//! past that continues at [`HIGH_RAM`], above the processor's own addresses under 4 GiB. On the
//! host it is one run of bytes all the same: a page's number is its place in that run, so a
//! sleep names pages as before, and a machine of [`LOW_RAM`] or less is laid out exactly as it
//! always was ([`ram_offset`], [`ram_parts`]). The boot structures sit in the first megabyte,
//! under the kernel's 16 MiB load address, where the kernel reserves them.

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
/// The sleep type the DSDT's `\_S5` names for switch off, written with `SLP_EN` to the control block.
/// No other sleep type is named, so any other one is not switch off.
pub const S5_TYPE: u16 = 5;
/// Where the machine's fresh number is: 16 bytes in a page of their own, in the memory the kernel
/// is told not to use. A wake writes a new one there before any processor runs.
pub const FRESH_ADDR: u64 = 0xF_F000;
/// The fresh number's bytes.
pub const FRESH_BYTES: usize = 16;
/// The interrupt line that says the fresh number changed, after the pointer's.
pub const FRESH_GSI: u32 = 19;
/// The fresh number's name among a machine's devices, in the tables and in a sleep's record.
pub const FRESH_NAME: [u8; 4] = *b"VGEN";
/// The end of conventional memory below 1 MiB that the kernel may use.
pub const EBDA_START: u64 = 0x9_FC00;
/// The start of high memory.
pub const HIMEM_START: u64 = 0x10_0000;

/// The most RAM below the device window.
pub const LOW_RAM: u64 = 0xC000_0000;
/// Where RAM past [`LOW_RAM`] continues in the guest's addresses.
pub const HIGH_RAM: u64 = 0x1_0000_0000;
/// The most RAM a machine has. Its last byte is under 33 GiB, inside the 36 bits of physical
/// address every x86-64 processor has.
pub const MAX_RAM: u64 = 32 << 30;

// The parts' places are whole words of a page bitmap, so the parts' bitmaps join end to end.
const _: () = assert!((LOW_RAM / PAGE).is_multiple_of(64));
// The most RAM ends inside 36 bits of address.
const _: () = assert!(HIGH_RAM + (MAX_RAM - LOW_RAM) <= 1 << 36);

/// A machine's RAM of `mem` bytes as its parts: `(guest physical address, place in RAM, bytes)`,
/// the part below the device window and, when there is more, the part from [`HIGH_RAM`].
#[must_use]
pub fn ram_parts(mem: u64) -> Vec<(u64, u64, u64)> {
    let low = mem.min(LOW_RAM);
    let mut parts = vec![(0, 0, low)];
    if mem > low {
        parts.push((HIGH_RAM, low, mem - low));
    }
    parts
}

/// The place in a machine's `mem` bytes of RAM of the `n` bytes at guest physical `gpa`; `None`
/// when any of them is not RAM (past its end, or in the gap under 4 GiB).
#[must_use]
pub fn ram_offset(mem: u64, gpa: u64, n: u64) -> Option<u64> {
    // Asked on every read and write of guest memory, so nothing is allocated here.
    let end = gpa.checked_add(n)?;
    let low = mem.min(LOW_RAM);
    if end <= low {
        Some(gpa)
    } else if gpa >= HIGH_RAM && end - HIGH_RAM <= mem - low {
        Some(gpa - HIGH_RAM + low)
    } else {
        None
    }
}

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
    /// The ACPI device name.
    #[must_use]
    pub fn name(self) -> [u8; 4] {
        [
            *b"VBLK", *b"V9PF", *b"VNET", *b"VSCK", *b"VGPU", *b"VKBD", *b"VPTR",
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
        [11, 10, 12, 13, 16, 17, 18][self as usize]
    }
}

/// The kernel command line: the serial console, the root disk, and no probing of hardware the
/// machine does not have. `quiet` as in the QEMU baseline.
pub const CMDLINE: &str = "console=ttyS0 root=/dev/vda rw quiet random.trust_cpu=on 8250.nr_uarts=1 \
i8042.noaux i8042.nomux i8042.nopnp i8042.dumbkbd tsc=reliable no_timer_check pci=off panic=-1 reboot=t";

#[cfg(test)]
mod ram_tests {
    use super::*;

    #[test]
    fn ram_of_the_low_part_or_less_is_one_part_laid_out_as_before() {
        for mem in [1 << 30, LOW_RAM] {
            assert_eq!(ram_parts(mem), vec![(0, 0, mem)]);
            assert_eq!(ram_offset(mem, 0x1234, 8), Some(0x1234));
            assert_eq!(ram_offset(mem, mem - 8, 8), Some(mem - 8));
            assert_eq!(ram_offset(mem, mem - 7, 8), None);
            assert_eq!(ram_offset(mem, HIGH_RAM, 1), None);
        }
    }

    #[test]
    fn ram_past_the_low_part_continues_at_four_gib() {
        let mem = 8 << 30;
        assert_eq!(
            ram_parts(mem),
            vec![(0, 0, LOW_RAM), (HIGH_RAM, LOW_RAM, mem - LOW_RAM)]
        );
        assert_eq!(ram_offset(mem, LOW_RAM - 8, 8), Some(LOW_RAM - 8));
        assert_eq!(ram_offset(mem, HIGH_RAM, 8), Some(LOW_RAM));
        let last = HIGH_RAM + (mem - LOW_RAM) - 8;
        assert_eq!(ram_offset(mem, last, 8), Some(mem - 8));
        // The gap under 4 GiB, a run across the end of the low part, and past the end: not RAM.
        assert_eq!(ram_offset(mem, LOW_RAM, 1), None);
        assert_eq!(ram_offset(mem, MMIO_BASE, 4), None);
        assert_eq!(ram_offset(mem, LOW_RAM - 4, 8), None);
        assert_eq!(ram_offset(mem, last + 1, 8), None);
        assert_eq!(ram_offset(mem, u64::MAX, 2), None);
    }

    #[test]
    fn a_place_agrees_with_the_parts() {
        // The same answer as looking the address up in the parts, at and around every edge.
        for mem in [1u64 << 30, LOW_RAM, LOW_RAM + PAGE, 8 << 30, MAX_RAM] {
            let parts = ram_parts(mem);
            let edges = [0, PAGE, LOW_RAM, MMIO_BASE, HIGH_RAM, HIGH_RAM + mem];
            for edge in edges {
                for gpa in [
                    edge.saturating_sub(8),
                    edge.saturating_sub(4),
                    edge,
                    edge + 4,
                ] {
                    let by_parts = parts
                        .iter()
                        .find(|&&(at, _, len)| gpa >= at && gpa + 8 <= at + len)
                        .map(|&(at, place, _)| gpa - at + place);
                    assert_eq!(
                        ram_offset(mem, gpa, 8),
                        by_parts,
                        "mem {mem:#x} gpa {gpa:#x}"
                    );
                }
            }
        }
    }
}
