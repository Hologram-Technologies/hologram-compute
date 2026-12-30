//! The legacy PC: boot, determinism, suspend and resume by name, and refusal of
//! a piece that is not what its name says.
//!
//! The tests marked `#[ignore]` boot real images from the Hologram app shelf;
//! they need `PC_IMAGES` to name a folder of them (`<app>.img`), which this
//! repository does not ship.

use hologram_emulator::emulator::pc::named::{self, FetchFn, NamedDisk, Pieces, Region};
use hologram_emulator::emulator::pc::{BootDrive, Machine};

const MS: u64 = 1_000_000;

/// A boot sector: prints "Hi", then 6 * 7 through MUL and AAM, then echoes
/// every key it reads.
fn echo_floppy() -> Vec<u8> {
    let code: [u8; 42] = [
        0xb8, 0x48, 0x0e, // mov ax, 0e48h ('H')
        0xcd, 0x10, // int 10h
        0xb0, 0x69, // mov al, 'i'
        0xcd, 0x10, // int 10h
        0xb0, 0x06, // mov al, 6
        0xb3, 0x07, // mov bl, 7
        0xf6, 0xe3, // mul bl
        0xd4, 0x0a, // aam
        0x05, 0x30, 0x30, // add ax, 3030h
        0x50, // push ax
        0x88, 0xe0, // mov al, ah
        0xb4, 0x0e, // mov ah, 0eh
        0xcd, 0x10, // int 10h
        0x58, // pop ax
        0xb4, 0x0e, // mov ah, 0eh
        0xcd, 0x10, // int 10h
        0xb4, 0x00, // L: mov ah, 0
        0xcd, 0x16, // int 16h
        0xb4, 0x0e, // mov ah, 0eh
        0xcd, 0x10, // int 10h
        0xeb, 0xf6, // jmp L
    ];
    let mut img = vec![0u8; 1_474_560];
    img[..code.len()].copy_from_slice(&code);
    img[510] = 0x55;
    img[511] = 0xaa;
    img
}

fn machine_with(img: Vec<u8>) -> Machine {
    let mut m = Machine::new(4);
    m.attach_floppy(img.len() as u64, Box::new(img));
    m.power_on(BootDrive::Floppy);
    m
}

fn root_name(m: &Machine) -> named::Name {
    named::name_of(&m.snapshot().0)
}

#[test]
fn a_boot_sector_runs_through_the_bios() {
    let mut m = machine_with(echo_floppy());
    m.run_for(100 * MS, u64::MAX);
    assert_eq!(m.screen_text(), "Hi42");
    m.type_text("abc");
    m.run_for(100 * MS, u64::MAX);
    assert_eq!(m.screen_text(), "Hi42abc");
}

#[test]
fn a_machine_waiting_for_a_key_runs_almost_nothing() {
    let mut m = machine_with(echo_floppy());
    m.run_for(10_000 * MS, u64::MAX);
    // Ten virtual seconds idle at the keyboard: the processor halts between
    // timer ticks instead of spinning.
    assert!(m.cpu.insns < 10_000, "{} instructions", m.cpu.insns);
}

#[test]
fn the_same_inputs_give_the_same_machine() {
    let run = || {
        let mut m = machine_with(echo_floppy());
        m.run_for(50 * MS, u64::MAX);
        m.type_text("hologram");
        m.run_for(500 * MS, u64::MAX);
        root_name(&m)
    };
    assert_eq!(run(), run());
}

#[test]
fn a_machine_resumed_by_name_runs_on_as_the_original() {
    let mut a = machine_with(echo_floppy());
    a.run_for(200 * MS, u64::MAX);
    let (root, pieces) = a.snapshot();

    let mut b = Machine::new(4);
    let img = echo_floppy();
    b.attach_floppy(img.len() as u64, Box::new(img));
    b.resume(&root, pieces.clone()).expect("resume");
    assert_eq!(named::name_of(&b.snapshot().0), named::name_of(&root));

    for m in [&mut a, &mut b] {
        m.type_text("same");
        m.run_for(300 * MS, u64::MAX);
    }
    assert_eq!(a.screen_text(), "Hi42same");
    assert_eq!(root_name(&a), root_name(&b));
}

#[test]
fn a_snapshot_shares_its_rom_pages_with_every_other() {
    let a = machine_with(echo_floppy());
    let mut other = echo_floppy();
    other[5..9].copy_from_slice(&[0xb0, 0x6f, 0xcd, 0x10]); // prints "Ho"
    let mut b = machine_with(other);
    b.run_for(10 * MS, u64::MAX);
    let (_, pa) = a.snapshot();
    let (_, pb) = b.snapshot();
    // Two different machines: the BIOS ROM page (the stubs at F000:E000) is
    // one piece, stored once, whatever runs above it.
    let rom = named::name_of(&a.board.ram[0xfe000..0xff000]);
    assert!(pa.contains_key(&rom) && pb.contains_key(&rom));
    assert_ne!(
        named::name_of(&a.board.ram[0x7000..0x8000]),
        named::name_of(&b.board.ram[0x7000..0x8000])
    );
    // A machine is a handful of pieces: everything else is zero and never stored.
    assert!(pa.len() < 16, "{} pieces", pa.len());
}

#[test]
fn a_block_that_is_not_its_name_is_refused() {
    let img = echo_floppy();
    let mut pieces = Pieces::new();
    let region = Region::build(&img, &mut pieces);
    assert_eq!(Region::decode(&region.encode()), Some(region.clone()));

    // Honest pieces boot.
    let mut ok = Machine::new(4);
    ok.attach_floppy(
        img.len() as u64,
        Box::new(NamedDisk::new(region.clone(), pieces.clone())),
    );
    ok.power_on(BootDrive::Floppy);
    ok.run_for(100 * MS, u64::MAX);
    assert_eq!(ok.screen_text(), "Hi42");

    // A forged boot block, served under the real block's name, is refused.
    let mut forged = pieces.clone();
    let mut d = NamedDisk::new(region.clone(), pieces);
    let boot_name = d.block_name(0).unwrap();
    let mut bad = img[..4096].to_vec();
    bad[1] = 0x4e; // 'N'
    forged.insert(boot_name, bad);
    let mut nd = NamedDisk::new(
        region,
        FetchFn(move |n: &named::Name| forged.get(n).cloned()),
    );
    let mut out = [0u8; 4096];
    assert!(!hologram_emulator::emulator::pc::BlockSource::read_block(
        &mut nd, 0, &mut out
    ));
    assert_eq!(nd.traffic.refused, 1);
}

// ---- real images ---------------------------------------------------------------

fn image(app: &str) -> Option<Vec<u8>> {
    let dir = std::env::var("PC_IMAGES").ok()?;
    std::fs::read(format!("{dir}/{app}.img")).ok()
}

fn boot_real(app: &str, drive: BootDrive, ms: u64) -> Machine {
    let img = image(app).expect("PC_IMAGES must hold the image");
    let mut m = Machine::new(32);
    let len = img.len() as u64;
    match drive {
        BootDrive::Floppy => m.attach_floppy(len, Box::new(img)),
        BootDrive::Hard => m.attach_hard(len, Box::new(img)),
        BootDrive::Cdrom => m.attach_cdrom(len, Box::new(img)),
    }
    m.power_on(drive);
    m.run_for(ms * MS, u64::MAX);
    m
}

#[test]
#[ignore = "needs PC_IMAGES"]
fn real_images_reach_their_first_screen() {
    let cases: &[(&str, BootDrive, u64, &str)] = &[
        ("freedos", BootDrive::Floppy, 12_000, "A:\\>"),
        ("86dos", BootDrive::Floppy, 2_000, "Enter today's date"),
        (
            "msdos4",
            BootDrive::Floppy,
            6_000,
            "Current date is Thu 11-26-2026",
        ),
        ("pcmos", BootDrive::Floppy, 8_000, "is the current date"),
        ("leetos", BootDrive::Floppy, 8_000, "KERNEL>"),
        ("chip4504", BootDrive::Floppy, 4_000, "Everything OK"),
        ("bootos", BootDrive::Floppy, 1_000, "bootOS"),
        ("ibm-exploring", BootDrive::Floppy, 6_000, "P e r s o n a l"),
        ("elks", BootDrive::Hard, 10_000, "login:"),
        ("mikeos", BootDrive::Cdrom, 6_000, "MikeOS"),
    ];
    for (app, drive, ms, want) in cases {
        let m = boot_real(app, *drive, *ms);
        assert!(
            m.screen_text().contains(want),
            "{app}:\n{}",
            m.screen_text()
        );
    }
}

#[test]
#[ignore = "needs PC_IMAGES"]
fn freedos_resumed_by_name_takes_a_command_as_the_original() {
    let mut a = boot_real("freedos", BootDrive::Floppy, 12_000);
    let (root, pieces) = a.snapshot();
    let img = image("freedos").unwrap();
    let mut b = Machine::new(32);
    b.attach_floppy(img.len() as u64, Box::new(img));
    b.resume(&root, pieces).expect("resume");
    for m in [&mut a, &mut b] {
        m.type_text("ver\r");
        m.run_for(3_000 * MS, u64::MAX);
    }
    assert!(
        a.screen_text().contains("FreeCom version"),
        "{}",
        a.screen_text()
    );
    assert_eq!(a.screen_text(), b.screen_text());
    assert_eq!(root_name(&a), root_name(&b));
}

// ---- the canonical engine ------------------------------------------------------------

use hologram_emulator::emulator::x64::Cpu as Canonical;

fn canonical_run_to(c: &mut Canonical, ms: u64) {
    while c.guest_nanos() < ms * MS {
        let _ = c.run_until_idle(200_000);
    }
}

#[test]
fn the_canonical_engine_runs_a_boot_sector_through_the_bios() {
    let img = echo_floppy();
    let mut m = Machine::new(4);
    m.attach_floppy(img.len() as u64, Box::new(img));
    let mut c = Canonical::from_pc(m, BootDrive::Floppy);
    canonical_run_to(&mut c, 100);
    assert_eq!(c.pc_screen_text(), "Hi42");
    c.pc_type_text("abc");
    canonical_run_to(&mut c, 300);
    assert_eq!(c.pc_screen_text(), "Hi42abc");
    // Waiting at the keyboard, the processor sleeps between timer ticks.
    let before = c.insns();
    canonical_run_to(&mut c, 10_300);
    assert!(
        c.insns() - before < 20_000,
        "{} instructions idle",
        c.insns() - before
    );
}

#[test]
#[ignore = "needs PC_IMAGES"]
fn real_images_reach_their_first_screen_on_the_canonical_engine() {
    let cases: &[(&str, BootDrive, u64, &str)] = &[
        ("freedos", BootDrive::Floppy, 12_000, r"A:\>"),
        (
            "msdos4",
            BootDrive::Floppy,
            6_000,
            "Current date is Thu 11-26-2026",
        ),
        ("elks", BootDrive::Hard, 10_000, "login:"),
        ("mikeos", BootDrive::Cdrom, 6_000, "MikeOS"),
        ("snowdrop", BootDrive::Floppy, 6_000, "snowshell"),
        ("bluejay", BootDrive::Floppy, 8_000, "About Blue Jay"),
        ("linux26", BootDrive::Cdrom, 40_000, "/root%"),
    ];
    for (app, drive, ms, want) in cases {
        let img = image(app).expect("PC_IMAGES must hold the image");
        let mut m = Machine::new(if app.starts_with("linux") { 128 } else { 32 });
        let len = img.len() as u64;
        match drive {
            BootDrive::Floppy => m.attach_floppy(len, Box::new(img)),
            BootDrive::Hard => m.attach_hard(len, Box::new(img)),
            BootDrive::Cdrom => m.attach_cdrom(len, Box::new(img)),
        }
        let mut c = Canonical::from_pc(m, *drive);
        canonical_run_to(&mut c, *ms);
        let text = c.pc_screen_text();
        assert!(
            text.contains(want),
            "{app}:
{text}"
        );
    }
}

#[test]
fn a_legacy_pc_on_the_canonical_engine_resumes_as_it_was() {
    let img = echo_floppy();
    // 32 MiB: the display takes the top 8 MiB, so it is in the snapshot too.
    let mut m = Machine::new(32);
    m.attach_floppy(img.len() as u64, Box::new(img.clone()));
    let mut a = Canonical::from_pc(m, BootDrive::Floppy);
    canonical_run_to(&mut a, 200);

    // As bytes.
    let bytes = a.snapshot();
    let mut b = Canonical::restore(&bytes).expect("restore");
    b.pc_attach(BootDrive::Floppy, img.len() as u64, Box::new(img.clone()));
    assert_eq!(b.snapshot(), bytes);

    // By name: the pages in a store, the manifest naming them.
    // By name: the disk's blocks and RAM's pages in a store, the manifest naming
    // them. The disk comes back from the store, with nothing attached by hand.
    let store = hologram_space::MemKappaStore::new();
    a.pc_name_disks(&store).expect("names the disk");
    let manifest = a.suspend_into(&store).expect("suspends");
    let mut c = Canonical::resume_from(&manifest, Box::new(store)).expect("resumes");
    assert_eq!(c.snapshot(), bytes);
    let _ = img;

    for m in [&mut a, &mut b, &mut c] {
        m.pc_type_text("same");
        canonical_run_to(m, 500);
    }
    assert_eq!(a.pc_screen_text(), "Hi42same");
    assert_eq!(b.snapshot(), a.snapshot());
    assert_eq!(c.snapshot(), a.snapshot());
}

#[test]
fn the_ps2_mouse_answers_its_driver_and_reports_movement() {
    use hologram_emulator::emulator::pc::dev::Kbc;
    let mut k = Kbc::new();
    k.cmd_byte |= 2; // the mouse's interrupt, IRQ 12
                     // Nothing is reported until the driver turns reporting on.
    k.mouse_move(5, 5, 0);
    assert_eq!(k.pump(), None);
    k.write_cmd(0xd4);
    k.write_data(0xf4);
    assert_eq!(k.pump(), Some(12));
    assert_eq!(k.status() & 0x21, 0x21, "the byte is the mouse's");
    assert_eq!(k.read_data(), 0xfa);
    // 300 right, 2 down, left button: two packets of at most 255 counts.
    k.mouse_move(300, -2, 1);
    let mut bytes = Vec::new();
    while k.pump().is_some() {
        bytes.push(k.read_data());
    }
    assert_eq!(bytes, [0x29, 255, 0xfe, 0x09, 45, 0]);
}

#[test]
#[ignore = "needs PC_IMAGES"]
fn freedos_resumed_by_name_on_the_canonical_engine_reads_its_disk_from_the_store() {
    let img = image("freedos").expect("PC_IMAGES must hold the image");
    let mut m = Machine::new(32);
    m.attach_floppy(img.len() as u64, Box::new(img));
    let mut a = Canonical::from_pc(m, BootDrive::Floppy);
    canonical_run_to(&mut a, 12_000);
    let store = hologram_space::MemKappaStore::new();
    a.pc_name_disks(&store).expect("names the disk");
    let manifest = a.suspend_into(&store).expect("suspends");
    let mut b = Canonical::resume_from(&manifest, Box::new(store)).expect("resumes");
    for m in [&mut a, &mut b] {
        // DIR reads the floppy's directory: on b, blocks come from the store.
        m.pc_type_text(
            "dir
",
        );
        canonical_run_to(m, 16_000);
    }
    let text = a.pc_screen_text();
    assert!(text.contains("COMMAND"), "{text}");
    assert_eq!(b.pc_screen_text(), text);
    assert_eq!(b.snapshot(), a.snapshot());
}

/// A paging guest resumed with its RAM arriving page by page: the page tables
/// its walks read (32-bit, two levels) are fetched before they are read, so it
/// runs on as the original.
#[test]
#[ignore = "needs PC_IMAGES"]
fn linux_resumed_lazily_on_the_canonical_engine_runs_on_as_the_original() {
    use hologram_emulator::emulator::x64::PageSource;
    use hologram_space::KappaStore as _;
    struct Source(hologram_space::MemKappaStore);
    impl PageSource for Source {
        fn page(&mut self, _index: u64, digest: &[u8; 32]) -> Option<Vec<u8>> {
            self.0
                .get(&hologram_space::piece::blake3_kappa(digest))
                .ok()
                .flatten()
                .map(|b| b.as_ref().to_vec())
        }
    }
    let img = image("linux26").expect("PC_IMAGES must hold the image");
    let mut m = Machine::new(128);
    m.attach_cdrom(img.len() as u64, Box::new(img));
    let mut a = Canonical::from_pc(m, BootDrive::Cdrom);
    canonical_run_to(&mut a, 40_000);
    let stores: Vec<_> = (0..2)
        .map(|_| hologram_space::MemKappaStore::new())
        .collect();
    let mut manifests = stores.iter().map(|s| {
        a.pc_name_disks(s).expect("names the disk");
        a.suspend_into(s).expect("suspends")
    });
    let (manifest, again) = (manifests.next().unwrap(), manifests.next().unwrap());
    assert_eq!(manifest, again);
    let mut stores = stores.into_iter();
    let mut b = Canonical::resume_lazy(
        &manifest,
        Box::new(stores.next().unwrap()),
        Box::new(Source(stores.next().unwrap())),
    )
    .expect("resumes");
    let at = a.guest_nanos() / MS;
    for m in [&mut a, &mut b] {
        m.pc_type_text("echo $((6*7))\r");
        canonical_run_to(m, at + 5_000);
    }
    let text = a.pc_screen_text();
    assert!(text.contains("\n42\n"), "{text}");
    assert_eq!(b.missing_page(), None);
    assert_eq!(b.pc_screen_text(), text);
}
