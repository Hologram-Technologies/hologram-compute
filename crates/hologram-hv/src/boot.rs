//! Booting with no firmware: the kernel's own ELF entered at its PVH entry.
//!
//! - [`vmlinux_from_bzimage`] unpacks the pinned `vmlinuz` (a bzImage whose payload is a zstd
//!   frame) to the ELF inside it. That is done once per kernel; the ELF is itself a κ piece.
//! - [`Kernel::parse`] finds the loadable segments and the PVH entry
//!   (`XEN_ELFNOTE_PHYS32_ENTRY`), which starts the kernel in 32-bit protected mode with paging
//!   off and `ebx` pointing at an `hvm_start_info`.
//! - [`initrd`] writes a `newc` cpio holding the guest agent as `/init` and the modules the root
//!   needs, all taken from the pinned disk's own module tree, so kernel and modules agree.
//! - [`acpi_tables`] describes the machine as the tab's emulator does (an RSDP at `0xF0000`, a
//!   full FADT, a MADT, and a DSDT with one `LNRO0005` device per virtio-mmio window), because
//!   Debian's kernel learns virtio-mmio devices only from ACPI.
//! - [`start_info`] and [`e820`] are the rest of what the PVH entry reads.

use crate::layout::{self, Slot};

/// Why a boot input was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BootError {
    /// Not a bzImage, or its payload is not where its header says.
    NotBzImage,
    /// The payload did not decompress.
    Payload(String),
    /// Not a 64-bit little-endian x86-64 ELF executable.
    NotElf,
    /// The ELF has no PVH entry note.
    NoPvhEntry,
    /// A segment, the initrd or the command line does not fit in RAM.
    TooBig,
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}
fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// The ELF inside a bzImage (Linux boot protocol 2.08+: `payload_offset` and `payload_length`
/// at `0x248` and `0x24c`, relative to the protected-mode code after the setup sectors).
///
/// # Errors
///
/// [`BootError::NotBzImage`] or [`BootError::Payload`].
pub fn vmlinux_from_bzimage(bz: &[u8]) -> Result<Vec<u8>, BootError> {
    if bz.get(0x202..0x206) != Some(b"HdrS") {
        return Err(BootError::NotBzImage);
    }
    let setup_sects = match bz.get(0x1f1).copied().ok_or(BootError::NotBzImage)? {
        0 => 4,
        n => usize::from(n),
    };
    let pm = (setup_sects + 1) * 512;
    let off = u32_at(bz, 0x248).ok_or(BootError::NotBzImage)? as usize;
    let len = u32_at(bz, 0x24c).ok_or(BootError::NotBzImage)? as usize;
    let payload = bz
        .get(pm + off..pm + off + len)
        .ok_or(BootError::NotBzImage)?;
    if payload.starts_with(&[0x1f, 0x8b]) {
        return gunzip(payload);
    }
    if !payload.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        return Err(BootError::Payload(
            "the payload is neither a zstd frame nor gzip".into(),
        ));
    }
    let mut out = Vec::new();
    let mut dec = ruzstd::decoding::StreamingDecoder::new(payload)
        .map_err(|e| BootError::Payload(e.to_string()))?;
    std::io::Read::read_to_end(&mut dec, &mut out)
        .map_err(|e| BootError::Payload(e.to_string()))?;
    Ok(out)
}

/// The bytes a gzip member holds (RFC 1952): its header skipped, its deflate stream inflated.
/// Bytes after the stream (the checksum and length, and whatever follows a kernel's payload)
/// are not read.
///
/// # Errors
///
/// [`BootError::Payload`] when the header is not gzip's or the stream does not inflate.
pub fn gunzip(b: &[u8]) -> Result<Vec<u8>, BootError> {
    let bad = || BootError::Payload("not a gzip member".into());
    if b.get(..3) != Some(&[0x1f, 0x8b, 8]) {
        return Err(bad());
    }
    let flags = *b.get(3).ok_or_else(bad)?;
    let mut at = 10;
    if flags & 4 != 0 {
        at += 2 + usize::from(u16_at(b, at).ok_or_else(bad)?);
    }
    for bit in [8, 16] {
        if flags & bit != 0 {
            at += b
                .get(at..)
                .ok_or_else(bad)?
                .iter()
                .position(|&c| c == 0)
                .ok_or_else(bad)?
                + 1;
        }
    }
    if flags & 2 != 0 {
        at += 2;
    }
    miniz_oxide::inflate::decompress_to_vec(b.get(at..).ok_or_else(bad)?)
        .map_err(|e| BootError::Payload(format!("gzip: {:?}", e.status)))
}

/// A loadable kernel: its segments and its PVH entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    /// `(guest physical address, file offset, bytes in file)` of every `PT_LOAD`.
    pub segments: Vec<(u64, usize, usize)>,
    /// The 32-bit PVH entry point (physical).
    pub pvh_entry: u32,
    /// The highest physical address the segments reach (memory size included).
    pub end: u64,
}

impl Kernel {
    /// Parse an x86-64 ELF and find its PVH entry.
    ///
    /// # Errors
    ///
    /// [`BootError::NotElf`] or [`BootError::NoPvhEntry`].
    pub fn parse(elf: &[u8]) -> Result<Self, BootError> {
        if elf.get(..4) != Some(b"\x7fELF") || elf.get(4) != Some(&2) || elf.get(5) != Some(&1) {
            return Err(BootError::NotElf);
        }
        if u16_at(elf, 18) != Some(62) {
            return Err(BootError::NotElf);
        }
        let phoff = u64_at(elf, 32).ok_or(BootError::NotElf)? as usize;
        let phentsize = usize::from(u16_at(elf, 54).ok_or(BootError::NotElf)?);
        let phnum = usize::from(u16_at(elf, 56).ok_or(BootError::NotElf)?);
        let mut segments = Vec::new();
        let mut pvh_entry = None;
        let mut end = 0u64;
        for i in 0..phnum {
            let p = phoff + i * phentsize;
            let ty = u32_at(elf, p).ok_or(BootError::NotElf)?;
            let off = u64_at(elf, p + 8).ok_or(BootError::NotElf)? as usize;
            let paddr = u64_at(elf, p + 24).ok_or(BootError::NotElf)?;
            let filesz = u64_at(elf, p + 32).ok_or(BootError::NotElf)? as usize;
            let memsz = u64_at(elf, p + 40).ok_or(BootError::NotElf)?;
            match ty {
                1 => {
                    if elf.len() < off + filesz {
                        return Err(BootError::NotElf);
                    }
                    segments.push((paddr, off, filesz));
                    end = end.max(paddr + memsz);
                }
                4 => {
                    pvh_entry = pvh_entry.or(find_pvh_note(
                        elf.get(off..off + filesz).ok_or(BootError::NotElf)?,
                    ))
                }
                _ => {}
            }
        }
        Ok(Self {
            segments,
            pvh_entry: pvh_entry.ok_or(BootError::NoPvhEntry)?,
            end,
        })
    }
}

/// `XEN_ELFNOTE_PHYS32_ENTRY` in a note segment: name `"Xen"`, type 18, a 32-bit address.
fn find_pvh_note(mut notes: &[u8]) -> Option<u32> {
    while notes.len() >= 12 {
        let namesz = u32_at(notes, 0)? as usize;
        let descsz = u32_at(notes, 4)? as usize;
        let ty = u32_at(notes, 8)?;
        let name_end = 12 + namesz.div_ceil(4) * 4;
        let desc_end = name_end + descsz.div_ceil(4) * 4;
        if ty == 18 && notes.get(12..12 + namesz) == Some(b"Xen\0") {
            return u32_at(notes, name_end);
        }
        notes = notes.get(desc_end..)?;
    }
    None
}

/// The modules the guest loads before it can mount its root, then the ones its devices need,
/// by name. Each is loaded after what it depends on, as the kernel's own `modules.dep` says; a
/// name the kernel has built in, or does not have, is not in `modules.dep` and is passed over
/// (`crc32c_generic` is one ext4 asks for by name on kernels that still build it as a module).
pub const NEEDED: &[&str] = &[
    "crc32c_generic",
    "ext4",
    "virtio_mmio",
    "virtio_blk",
    "vmw_vsock_virtio_transport",
    "9p",
    "9pnet_virtio",
    "virtio_net",
];

/// A module file's name as the kernel knows the module: no folder, no `.ko`, no compression
/// suffix, `-` as `_`.
fn module_name(path: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    let file = [".xz", ".gz", ".zst"]
        .iter()
        .find_map(|s| file.strip_suffix(s))
        .unwrap_or(file);
    file.strip_suffix(".ko").unwrap_or(file).replace('-', "_")
}

/// The files to load for `needed`, in load order, as paths under the kernel release's folder.
/// `dep` is that folder's `modules.dep`: each line a module's path, a colon, and the modules it
/// needs, the one to load first written last.
#[must_use]
pub fn module_order(dep: &str, needed: &[&str]) -> Vec<String> {
    let lines: Vec<(&str, Vec<&str>)> = dep
        .lines()
        .filter_map(|l| l.split_once(':'))
        .map(|(p, d)| (p.trim(), d.split_whitespace().collect()))
        .collect();
    let mut out: Vec<String> = Vec::new();
    for want in needed {
        let Some((path, deps)) = lines.iter().find(|(p, _)| module_name(p) == *want) else {
            continue;
        };
        for p in deps.iter().rev().chain(std::iter::once(path)) {
            if !out.iter().any(|o| o == p) {
                out.push((*p).to_string());
            }
        }
    }
    out
}

/// A module as the initrd carries it: `(file name, bytes)`. A gzip module is unpacked here and
/// named `.ko`, since a kernel that packs its modules with gzip need not be able to unpack them
/// (Alpine's is not); any other is carried as the disk ships it, for the kernel to unpack.
///
/// # Errors
///
/// [`BootError::Payload`] when a `.gz` module is not gzip.
pub fn module_file(path: &str, bytes: Vec<u8>) -> Result<(String, Vec<u8>), BootError> {
    let file = path.rsplit('/').next().unwrap_or(path);
    match file.strip_suffix(".gz") {
        Some(plain) => Ok((plain.to_string(), gunzip(&bytes)?)),
        None => Ok((file.to_string(), bytes)),
    }
}

fn cpio_entry(out: &mut Vec<u8>, ino: u32, name: &str, mode: u32, rdev: (u32, u32), data: &[u8]) {
    let hdr = format!(
        "070701{ino:08x}{mode:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
        0, 0, 1, 0, data.len(), 0, 0, rdev.0, rdev.1, name.len() + 1, 0
    );
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out.extend_from_slice(data);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

/// The initrd: an uncompressed `newc` cpio with the agent as `/init`, a console node, and the
/// modules (each `(file name, bytes)`, in load order) under `/m/`, listed in `/m/order`. Every
/// timestamp and owner is zero, so the same inputs give the same bytes, and the same κ.
#[must_use]
pub fn initrd(agent: &[u8], modules: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut ino = 1;
    let mut next = || {
        ino += 1;
        ino
    };
    for d in ["dev", "proc", "sys", "m", "newroot"] {
        cpio_entry(&mut out, next(), d, 0o040_755, (0, 0), &[]);
    }
    cpio_entry(&mut out, next(), "dev/console", 0o020_600, (5, 1), &[]);
    cpio_entry(&mut out, next(), "init", 0o100_755, (0, 0), agent);
    let mut order = String::new();
    for (name, bytes) in modules {
        cpio_entry(
            &mut out,
            next(),
            &format!("m/{name}"),
            0o100_644,
            (0, 0),
            bytes,
        );
        order.push_str(name);
        order.push('\n');
    }
    cpio_entry(
        &mut out,
        next(),
        "m/order",
        0o100_644,
        (0, 0),
        order.as_bytes(),
    );
    cpio_entry(&mut out, 0, "TRAILER!!!", 0, (0, 0), &[]);
    out
}

/// The E820 map: conventional memory below the EBDA, high memory to the end of the RAM below
/// the device window, and the RAM past that from 4 GiB when the machine has more.
#[must_use]
pub fn e820(mem_bytes: u64) -> Vec<(u64, u64, u32)> {
    let mut map = vec![
        (0, layout::EBDA_START, 1),
        (
            layout::EBDA_START,
            layout::HIMEM_START - layout::EBDA_START,
            2,
        ),
    ];
    for (at, _, len) in layout::ram_parts(mem_bytes) {
        let from = at.max(layout::HIMEM_START);
        map.push((from, at + len - from, 1));
    }
    map
}

/// `hvm_start_info` (version 1) with one module (the initrd), the command line, the RSDP and
/// the memory map, and the memory map itself. Returns `(address, bytes)` pairs to write.
#[must_use]
pub fn start_info(
    mem_bytes: u64,
    initrd_at: u64,
    initrd_len: u64,
    cmdline: &str,
) -> Vec<(u64, Vec<u8>)> {
    let map = e820(mem_bytes);
    let mut si = Vec::with_capacity(56);
    si.extend_from_slice(&0x336e_c578u32.to_le_bytes()); // magic
    si.extend_from_slice(&1u32.to_le_bytes()); // version
    si.extend_from_slice(&0u32.to_le_bytes()); // flags
    si.extend_from_slice(&1u32.to_le_bytes()); // nr_modules
    si.extend_from_slice(&layout::MODLIST_ADDR.to_le_bytes());
    si.extend_from_slice(&layout::CMDLINE_ADDR.to_le_bytes());
    si.extend_from_slice(&layout::RSDP_ADDR.to_le_bytes());
    si.extend_from_slice(&layout::MEMMAP_ADDR.to_le_bytes());
    si.extend_from_slice(&(map.len() as u32).to_le_bytes());
    si.extend_from_slice(&0u32.to_le_bytes()); // reserved
    let mut module = Vec::with_capacity(32);
    module.extend_from_slice(&initrd_at.to_le_bytes());
    module.extend_from_slice(&initrd_len.to_le_bytes());
    module.extend_from_slice(&0u64.to_le_bytes()); // its command line: none
    module.extend_from_slice(&0u64.to_le_bytes());
    let mut mm = Vec::with_capacity(24 * map.len());
    for (addr, size, ty) in map {
        mm.extend_from_slice(&addr.to_le_bytes());
        mm.extend_from_slice(&size.to_le_bytes());
        mm.extend_from_slice(&ty.to_le_bytes());
        mm.extend_from_slice(&0u32.to_le_bytes());
    }
    let mut cl = cmdline.as_bytes().to_vec();
    cl.push(0);
    vec![
        (layout::START_INFO_ADDR, si),
        (layout::MODLIST_ADDR, module),
        (layout::MEMMAP_ADDR, mm),
        (layout::CMDLINE_ADDR, cl),
    ]
}

/// The boot GDT: null, a flat 32-bit code segment (selector `0x08`), a flat data segment
/// (`0x10`), and a TSS descriptor (`0x18`), as the PVH entry expects to be able to reload.
#[must_use]
pub fn gdt() -> [u64; 4] {
    [
        0,
        0x00cf_9b00_0000_ffff,
        0x00cf_9300_0000_ffff,
        0x0000_8b00_0000_0067,
    ]
}

/// What a write to the PM1a control block asks of the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pm1 {
    /// Nothing to do.
    Nothing,
    /// Switch the machine off.
    Off,
    /// A sleep of a type the tables don't name: recorded, and Linux runs on.
    Unknown(u16),
}

/// The PM1a control word `w` read as the guest meant it.
#[must_use]
pub fn pm1_write(w: u16) -> Pm1 {
    match (w & (1 << 13) != 0, (w >> 10) & 7) {
        (false, _) => Pm1::Nothing,
        (true, layout::S5_TYPE) => Pm1::Off,
        (true, other) => Pm1::Unknown(other),
    }
}

/// Whether this is the machine's first ask for sleep type `t` (0 to 7), marked in `asked`, one bit
/// a type: an ask the tables don't name is recorded once.
pub fn first_ask(asked: &std::sync::atomic::AtomicU8, t: u16) -> bool {
    let bit = 1u8 << (t & 7);
    asked.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit == 0
}

fn checksum(t: &[u8]) -> u8 {
    0u8.wrapping_sub(t.iter().fold(0u8, |a, &b| a.wrapping_add(b)))
}

fn header(sig: &[u8; 4], revision: u8) -> Vec<u8> {
    let mut h = Vec::with_capacity(36);
    h.extend_from_slice(sig);
    h.extend_from_slice(&0u32.to_le_bytes());
    h.push(revision);
    h.push(0);
    h.extend_from_slice(b"HOLOS\0");
    h.extend_from_slice(b"HOLOSPCS");
    h.extend_from_slice(&1u32.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    h.extend_from_slice(&1u32.to_le_bytes());
    h
}

fn finalize(t: &mut [u8]) {
    let len = t.len() as u32;
    t[4..8].copy_from_slice(&len.to_le_bytes());
    t[9] = 0;
    t[9] = checksum(t);
}

fn pkg_length(body: usize) -> Vec<u8> {
    if body + 1 < 0x40 {
        return vec![(body + 1) as u8];
    }
    let total = body + 2;
    vec![0x40 | (total & 0xf) as u8, (total >> 4) as u8]
}

fn aml_device(name: &[u8; 4], uid: u8, base: u64, len: u32, irq: u32) -> Vec<u8> {
    let mut crs = vec![0x86, 0x09, 0x00, 0x01];
    crs.extend_from_slice(&(base as u32).to_le_bytes());
    crs.extend_from_slice(&len.to_le_bytes());
    crs.extend_from_slice(&[0x89, 0x06, 0x00, 0x03, 0x01]);
    crs.extend_from_slice(&irq.to_le_bytes());
    crs.extend_from_slice(&[0x79, 0x00]);
    let mut buffer = vec![0x0a, crs.len() as u8];
    buffer.extend_from_slice(&crs);
    let mut body = name.to_vec();
    body.extend_from_slice(b"\x08_HID\x0dLNRO0005\x00");
    body.extend_from_slice(b"\x08_UID\x0a");
    body.push(uid);
    body.extend_from_slice(b"\x08_CRS\x11");
    body.extend_from_slice(&pkg_length(buffer.len()));
    body.extend_from_slice(&buffer);
    let mut dev = vec![0x5b, 0x82];
    dev.extend_from_slice(&pkg_length(body.len()));
    dev.extend_from_slice(&body);
    dev
}

fn aml_named(op: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = op.to_vec();
    out.extend_from_slice(&pkg_length(body.len()));
    out.extend_from_slice(body);
    out
}

/// The fresh number's two devices: the one that says where its 16 bytes are (`ADDR`, low and high
/// half), and the generic event device that tells the kernel, by its interrupt, that they changed.
fn aml_fresh() -> Vec<u8> {
    let mut number = layout::FRESH_NAME.to_vec();
    number.extend_from_slice(b"\x08_HID\x0dVMGENCTR\x00");
    let mut place = vec![2, 0x0c];
    place.extend_from_slice(&(layout::FRESH_ADDR as u32).to_le_bytes());
    place.push(0x00);
    number.extend_from_slice(b"\x08ADDR");
    number.extend_from_slice(&aml_named(&[0x12], &place));

    let mut event = b"GEVT\x08_HID\x0dACPI0013\x00".to_vec();
    let mut crs = vec![0x89, 0x06, 0x00, 0x03, 0x01];
    crs.extend_from_slice(&layout::FRESH_GSI.to_le_bytes());
    crs.extend_from_slice(&[0x79, 0x00]);
    let mut buffer = vec![0x0a, crs.len() as u8];
    buffer.extend_from_slice(&crs);
    event.extend_from_slice(b"\x08_CRS");
    event.extend_from_slice(&aml_named(&[0x11], &buffer));
    // Method(_EVT, 1, Serialized) { Notify(VGEN, 0x80) }
    let mut method = b"_EVT\x09\x86".to_vec();
    method.extend_from_slice(&layout::FRESH_NAME);
    method.extend_from_slice(&[0x0a, 0x80]);
    event.extend_from_slice(&aml_named(&[0x14], &method));

    let mut out = aml_named(&[0x5b, 0x82], &number);
    out.extend_from_slice(&aml_named(&[0x5b, 0x82], &event));
    out
}

/// The ACPI tables, laid out from [`layout::RSDP_ADDR`]: `(address, bytes)` pairs.
///
/// The shape is the tab emulator's `build_acpi_tables` + `describe_devices_in_acpi`: an
/// ACPI 1.0 RSDP, an RSDT listing the MADT and a full revision-6 FADT (PIT and 8259 kept,
/// SCI on IRQ 9 never raised, PM1 blocks at `0x600`/`0x604`, no 8042), a FACS, and a DSDT with
/// one `LNRO0005` device per virtio-mmio window and the fresh number's two devices. The MADT lists `vcpus` local APICs.
#[must_use]
pub fn acpi_tables(vcpus: u32) -> Vec<(u64, Vec<u8>)> {
    let rsdp_at = layout::RSDP_ADDR;
    let rsdt_at = rsdp_at + 0x40;
    let fadt_at = rsdp_at + 0x100;
    let facs_at = rsdp_at + 0x240;
    let madt_at = rsdp_at + 0x280;
    let dsdt_at = rsdp_at + 0x400;

    let mut madt = header(b"APIC", 4);
    madt.extend_from_slice(&(layout::LAPIC_ADDR as u32).to_le_bytes());
    madt.extend_from_slice(&1u32.to_le_bytes()); // PCAT_COMPAT: the 8259 pair is there
    for id in 0..vcpus {
        madt.extend_from_slice(&[0, 8, id as u8, id as u8]);
        madt.extend_from_slice(&1u32.to_le_bytes());
    }
    madt.extend_from_slice(&[1, 12, 0, 0]);
    madt.extend_from_slice(&(layout::IOAPIC_ADDR as u32).to_le_bytes());
    madt.extend_from_slice(&0u32.to_le_bytes());
    madt.extend_from_slice(&[2, 10, 0, 0]); // ISA IRQ0 → GSI 2
    madt.extend_from_slice(&2u32.to_le_bytes());
    madt.extend_from_slice(&0u16.to_le_bytes());
    madt.extend_from_slice(&[4, 6, 0xff, 0, 0, 1]); // NMI on LINT1, every CPU
    finalize(&mut madt);

    let mut scope = b"\\_SB_".to_vec();
    for (uid, s) in Slot::ALL.iter().enumerate() {
        scope.extend_from_slice(&aml_device(
            &s.name(),
            uid as u8,
            s.base(),
            layout::MMIO_SIZE as u32,
            s.gsi(),
        ));
    }
    scope.extend_from_slice(&aml_fresh());
    let mut dsdt = header(b"DSDT", 2);
    dsdt.push(0x10); // ScopeOp
    dsdt.extend_from_slice(&pkg_length(scope.len()));
    dsdt.extend_from_slice(&scope);
    // Name(_S5_, Package(4) { S5_TYPE, S5_TYPE, 0, 0 }): switch off, the one sleep type named.
    let s5 = layout::S5_TYPE as u8;
    dsdt.extend_from_slice(&[
        0x08, b'_', b'S', b'5', b'_', 0x12, 0x08, 0x04, 0x0a, s5, 0x0a, s5, 0x00, 0x00,
    ]);
    finalize(&mut dsdt);

    let mut facs = vec![0u8; 64];
    facs[0..4].copy_from_slice(b"FACS");
    facs[4..8].copy_from_slice(&64u32.to_le_bytes());
    facs[32] = 2;

    let mut fadt = header(b"FACP", 6);
    fadt.resize(276, 0);
    let put32 =
        |t: &mut Vec<u8>, at: usize, v: u32| t[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let put64 =
        |t: &mut Vec<u8>, at: usize, v: u64| t[at..at + 8].copy_from_slice(&v.to_le_bytes());
    put32(&mut fadt, 36, facs_at as u32); // FIRMWARE_CTRL
    put32(&mut fadt, 40, dsdt_at as u32); // DSDT
    fadt[46..48].copy_from_slice(&9u16.to_le_bytes()); // SCI_INT
    put32(&mut fadt, 56, u32::from(layout::PM1A_EVT_PORT)); // PM1a_EVT_BLK
    put32(&mut fadt, 64, u32::from(layout::PM1A_CNT_PORT)); // PM1a_CNT_BLK
    fadt[88] = 4; // PM1_EVT_LEN
    fadt[89] = 2; // PM1_CNT_LEN
                  // IAPC_BOOT_ARCH: no VGA, and no CMOS RTC, so the kernel does not spend a second waiting on
                  // an update-in-progress bit that never clears; the wall clock comes from kvm-clock.
    fadt[109..111].copy_from_slice(&0x0024u16.to_le_bytes());
    put32(&mut fadt, 112, (1 << 4) | (1 << 5)); // no power button, no sleep button
    fadt[131] = 0; // FADT minor version
    put64(&mut fadt, 132, facs_at); // X_FIRMWARE_CTRL
    put64(&mut fadt, 140, dsdt_at); // X_DSDT
                                    // X_PM1a_EVT_BLK / X_PM1a_CNT_BLK: system I/O space generic addresses.
    let gas = |t: &mut Vec<u8>, at: usize, port: u16, bits: u8| {
        t[at] = 1;
        t[at + 1] = bits;
        t[at + 2] = 0;
        t[at + 3] = 2;
        t[at + 4..at + 12].copy_from_slice(&u64::from(port).to_le_bytes());
    };
    gas(&mut fadt, 148, layout::PM1A_EVT_PORT, 32);
    gas(&mut fadt, 172, layout::PM1A_CNT_PORT, 16);
    finalize(&mut fadt);

    let mut rsdt = header(b"RSDT", 1);
    rsdt.extend_from_slice(&(madt_at as u32).to_le_bytes());
    rsdt.extend_from_slice(&(fadt_at as u32).to_le_bytes());
    finalize(&mut rsdt);

    let mut rsdp = Vec::with_capacity(20);
    rsdp.extend_from_slice(b"RSD PTR ");
    rsdp.push(0);
    rsdp.extend_from_slice(b"HOLOS\0");
    rsdp.push(0);
    rsdp.extend_from_slice(&(rsdt_at as u32).to_le_bytes());
    rsdp[8] = checksum(&rsdp);

    vec![
        (rsdp_at, rsdp),
        (rsdt_at, rsdt),
        (fadt_at, fadt),
        (facs_at, facs),
        (madt_at, madt),
        (dsdt_at, dsdt),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The \_S5 entry's two sleep types, read from the DSDT: `Name(_S5_, Package(4) { a, b, 0, 0 })`.
    fn s5_of(dsdt: &[u8]) -> Option<(u8, u8)> {
        let at = dsdt.windows(5).position(|w| w == b"\x08_S5_")?;
        let p = &dsdt[at + 5..];
        (p.first() == Some(&0x12) && p.get(3) == Some(&0x0a) && p.get(5) == Some(&0x0a))
            .then(|| (p[4], p[6]))
    }

    #[test]
    fn the_tables_name_the_switch_off_type() {
        let t = acpi_tables(2);
        let dsdt = &t.iter().find(|(_, b)| b.starts_with(b"DSDT")).unwrap().1;
        let (a, b) = s5_of(dsdt).expect("a \\_S5 entry");
        assert_eq!(
            (u16::from(a), u16::from(b)),
            (layout::S5_TYPE, layout::S5_TYPE)
        );
    }

    #[test]
    fn only_the_named_switch_off_type_switches_off() {
        let en = 1u16 << 13;
        let typed = |t: u16| en | (t << 10);
        assert_eq!(pm1_write(typed(layout::S5_TYPE)), Pm1::Off);
        assert_eq!(
            pm1_write(typed(layout::S5_TYPE) | 1),
            Pm1::Off,
            "SCI_EN beside it changes nothing"
        );
        for t in (0..8).filter(|t| *t != layout::S5_TYPE) {
            assert_eq!(
                pm1_write(typed(t)),
                Pm1::Unknown(t),
                "type {t} is not switch off"
            );
        }
        assert_eq!(
            pm1_write(layout::S5_TYPE << 10),
            Pm1::Nothing,
            "no SLP_EN, nothing asked"
        );
        assert_eq!(pm1_write(1), Pm1::Nothing);
    }

    #[test]
    fn an_unnamed_sleep_is_recorded_once_a_type() {
        let asked = std::sync::atomic::AtomicU8::new(0);
        assert!(first_ask(&asked, 3), "the first ask for type 3 is recorded");
        assert!(
            (0..1000).all(|_| !first_ask(&asked, 3)),
            "asked again, it is not"
        );
        assert!(first_ask(&asked, 1), "another type is its own first");
        assert!(!first_ask(&asked, 1));
    }

    #[test]
    fn tables_sum_to_zero_and_fit() {
        let t = acpi_tables(4);
        for (at, b) in &t {
            if b.starts_with(b"FACS") {
                continue;
            }
            let n = if b.starts_with(b"RSD PTR ") {
                20
            } else {
                b.len()
            };
            assert_eq!(
                b[..n].iter().fold(0u8, |a, x| a.wrapping_add(*x)),
                0,
                "{:?}",
                &b[..4]
            );
            assert!(*at + b.len() as u64 <= layout::FRESH_ADDR);
        }
        for w in t.windows(2) {
            assert!(w[0].0 + w[0].1.len() as u64 <= w[1].0, "tables overlap");
        }
        let dsdt = &t.last().unwrap().1;
        assert_eq!(
            dsdt.windows(8).filter(|w| w == b"LNRO0005").count(),
            Slot::ALL.len()
        );
        // The fresh number: its device names its place, and its event names its line.
        let place = [
            &b"VGEN\x08_HID\x0dVMGENCTR\x00\x08ADDR\x12\x08\x02\x0c"[..],
            &(layout::FRESH_ADDR as u32).to_le_bytes(),
            &[0x00],
        ]
        .concat();
        assert_eq!(dsdt.windows(place.len()).filter(|w| *w == place).count(), 1);
        let event = b"\x14\x0d_EVT\x09\x86VGEN\x0a\x80";
        assert_eq!(dsdt.windows(event.len()).filter(|w| w == event).count(), 1);
        assert!(Slot::ALL.iter().all(|s| s.gsi() != layout::FRESH_GSI));
    }

    #[test]
    fn pvh_note_found() {
        let mut n = Vec::new();
        n.extend_from_slice(&4u32.to_le_bytes());
        n.extend_from_slice(&4u32.to_le_bytes());
        n.extend_from_slice(&18u32.to_le_bytes());
        n.extend_from_slice(b"Xen\0");
        n.extend_from_slice(&0x0100_0abcu32.to_le_bytes());
        assert_eq!(find_pvh_note(&n), Some(0x0100_0abc));
    }

    #[test]
    fn modules_load_after_what_they_need() {
        let dep = "kernel/fs/ext4/ext4.ko.xz: kernel/fs/jbd2/jbd2.ko.xz kernel/fs/mbcache.ko.xz\n\
                   kernel/fs/jbd2/jbd2.ko.xz:\n\
                   kernel/fs/mbcache.ko.xz:\n\
                   kernel/drivers/gpu/drm/virtio/virtio-gpu.ko.gz: kernel/fs/mbcache.ko.xz\n";
        assert_eq!(
            module_order(dep, &["crc32c_generic", "ext4", "virtio_gpu"]),
            [
                "kernel/fs/mbcache.ko.xz",
                "kernel/fs/jbd2/jbd2.ko.xz",
                "kernel/fs/ext4/ext4.ko.xz",
                "kernel/drivers/gpu/drm/virtio/virtio-gpu.ko.gz",
            ]
        );
    }

    #[test]
    fn a_gzip_module_is_unpacked_and_any_other_is_carried() {
        let plain = b"a module's bytes, a module's bytes, a module's bytes".to_vec();
        let mut gz = vec![0x1f, 0x8b, 8, 8, 0, 0, 0, 0, 0, 3];
        gz.extend_from_slice(b"name\0");
        gz.extend_from_slice(&miniz_oxide::deflate::compress_to_vec(&plain, 6));
        gz.extend_from_slice(&[0; 8]);
        assert_eq!(
            module_file("kernel/fs/x.ko.gz", gz).unwrap(),
            ("x.ko".to_string(), plain)
        );
        assert_eq!(
            module_file("kernel/fs/y.ko.xz", vec![1, 2]).unwrap(),
            ("y.ko.xz".to_string(), vec![1, 2])
        );
        assert!(module_file("z.ko.gz", vec![1, 2, 3]).is_err());
    }

    #[test]
    fn initrd_is_deterministic_newc() {
        let a = initrd(b"agent", &[("x.ko.xz".into(), vec![1, 2, 3])]);
        assert_eq!(a, initrd(b"agent", &[("x.ko.xz".into(), vec![1, 2, 3])]));
        assert!(a.starts_with(b"070701"));
        assert!(a.windows(10).any(|w| w == b"TRAILER!!!"));
        assert_eq!(a.len() % 4, 0);
    }

    #[test]
    fn the_memory_map_names_ram_past_the_device_window_from_four_gib() {
        let small = e820(2 << 30);
        assert_eq!(small.len(), 3);
        assert_eq!(
            small[2],
            (layout::HIMEM_START, (2 << 30) - layout::HIMEM_START, 1)
        );
        let large = e820(8 << 30);
        assert_eq!(
            large[2],
            (
                layout::HIMEM_START,
                layout::LOW_RAM - layout::HIMEM_START,
                1
            )
        );
        assert_eq!(large[3], (layout::HIGH_RAM, (8 << 30) - layout::LOW_RAM, 1));
        let ram: u64 = large.iter().filter(|e| e.2 == 1).map(|e| e.1).sum();
        assert_eq!(ram, (8 << 30) - (layout::HIMEM_START - layout::EBDA_START));
    }
}
