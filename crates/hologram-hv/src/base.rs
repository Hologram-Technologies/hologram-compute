//! What every backend does the same way, with no hypervisor in it: importing the pinned files
//! into a κ store, reading a base record back, opening the published disk under its overlay,
//! and reading a sleeping machine's workspace out of its manifest.

use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use hologram_space::{KappaLabel71, KappaStore, PieceTree, StoreError};

use crate::boot;
use crate::disk::{self, DiskError, KappaDisk, Piece};
use crate::kappa::{self, Made, Manifest, ManifestError, Reader};
use crate::layout::{self, Slot, PAGE};
use crate::machine::{Base, Config, MachineError, Snapshot};
use crate::pack::{Found, PackStore};
use crate::virtio::serial::Serial;
use crate::virtio::{GuestMem, Transport};

pub(crate) fn host<E: std::fmt::Display>(what: &'static str) -> impl Fn(E) -> MachineError {
    move |e| MachineError::Host(format!("{what}: {e}"))
}
pub(crate) fn store_err<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> MachineError {
    move |e| MachineError::Store(format!("{what}: {e:?}"))
}

/// Open the published disk `base` (its bytes at `path`, its piece table `tree_k`) under a fresh
/// copy-on-write overlay, with the blocks a sleep `named`.
///
/// With a disk folder (`cfg.disk_dir`) the folder is locked for as long as the disk is open (a
/// second machine on it is refused), overlays left there are removed, the overlay is made there,
/// and the disk is saved there: a cold start (`woken` is `None`) opens at its last save, and a
/// wake of the sleep `woken` is first checked against it. Without one, the overlay is made in the
/// scratch folder and the disk keeps nothing.
///
/// `block` is the block size told to Linux: the sleep's own at a wake; at a cold start a new disk's (`hvBlockNew`),
/// where the disk's mark names none.
///
/// # Errors
///
/// [`MachineError`]; [`MachineError::Disk`] for a disk refused by name.
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_disk(
    cfg: &Config,
    store: &Arc<PackStore>,
    base: KappaLabel71,
    tree_k: KappaLabel71,
    path: &Path,
    named: &kappa::Names,
    offsets: Option<&[u64]>,
    woken: Option<&KappaLabel71>,
    block: u64,
) -> Result<KappaDisk, MachineError> {
    let tree_bytes = store
        .get(&tree_k)
        .map_err(store_err("disk tree"))?
        .ok_or_else(|| MachineError::Store("disk tree not in the store".into()))?;
    let tree = PieceTree::decode(&tree_bytes).map_err(store_err("disk tree"))?;
    let file = File::open(path).map_err(host("open base disk"))?;
    let lock = match &cfg.disk_dir {
        Some(dir) => Some(lock_folder(dir)?),
        None => None,
    };
    let folder = cfg.disk_dir.as_ref().unwrap_or(&cfg.scratch);
    std::fs::create_dir_all(folder).map_err(host("disk folder"))?;
    // Each overlay's name is new within this process (a counter) and between processes (the pid).
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let ov_path = folder.join(format!(
        "hv-overlay-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut options = OpenOptions::new();
    // Created new: a file already there is refused, never truncated and shared.
    options.create_new(true).read(true).write(true);
    // The overlay is the machine's alone and disappears with the process: on Windows the system
    // deletes it when its last handle closes (FILE_FLAG_DELETE_ON_CLOSE); elsewhere it is
    // unlinked now.
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::custom_flags(&mut options, 0x0400_0000);
    let overlay = options.open(&ov_path).map_err(host("overlay"))?;
    // On a file system that has no sparse files the overlay still works, slower, and says so.
    #[cfg(windows)]
    if let Err(e) = crate::whp::sys::set_sparse(&overlay) {
        eprintln!("hv: the disk's working file is not sparse ({e}): first writes will be slow");
    }
    #[cfg(not(windows))]
    let _ = std::fs::remove_file(&ov_path);
    let mark = cfg.disk_dir.as_ref().map(|d| d.join("mark"));
    let opened = match (&mark, woken) {
        (Some(m), None) => {
            let last = cfg.last_sleep.as_ref();
            KappaDisk::reopen(
                file,
                base,
                tree,
                tree_k,
                overlay,
                store.clone(),
                m,
                last,
                block,
            )
            .map(|mut d| {
                // Given at a cold start only when it passes over the machine's sleep (`Config::image`).
                if cfg.image == Some(base) {
                    d.start_without();
                }
                d
            })
        }
        (Some(m), Some(k)) => {
            let other = cfg.image.is_some_and(|i| i != base);
            disk::wake_check(store, k, m, named, other, block).and_then(|()| {
                let mut d = KappaDisk::new(
                    file,
                    base,
                    tree,
                    tree_k,
                    overlay,
                    named,
                    offsets,
                    store.clone(),
                    Some(m),
                )?;
                d.set_block(block);
                d.take_mark()?;
                Ok(d)
            })
        }
        (None, woken) => {
            // No folder to compare: the rule is asked about the image alone.
            let other = woken.is_some() && cfg.image.is_some_and(|i| i != base);
            match hologram_hv_policy::hv_disk_fits::run(0, 0, u64::from(other), 0, 0, 0) {
                0 => KappaDisk::new(
                    file,
                    base,
                    tree,
                    tree_k,
                    overlay,
                    named,
                    offsets,
                    store.clone(),
                    None,
                )
                .map(|mut d| {
                    d.set_block(block);
                    d
                }),
                _ => Err(disk::DiskError::OtherImage),
            }
        }
    };
    let mut disk = opened.map_err(MachineError::from)?;
    if let Some(l) = lock {
        disk.hold(l);
    }
    Ok(disk)
}

/// Lock the machine's disk folder `dir` (a lock the system holds on the open file, dropped when
/// the process ends, never a file whose presence means locked), then remove the overlays left in
/// it: with the lock held, none of them is a live disk's. On Windows the system already deletes
/// a closed overlay, so this matters there only after a power loss or a system crash; elsewhere
/// it covers a stop between an overlay's creation and its unlink.
fn lock_folder(dir: &Path) -> Result<File, MachineError> {
    std::fs::create_dir_all(dir).map_err(host("disk folder"))?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("lock"))
        .map_err(host("disk folder lock"))?;
    lock.try_lock()
        .map_err(|_| MachineError::Host("the disk folder is in use by another machine".into()))?;
    for e in std::fs::read_dir(dir).map_err(host("disk folder"))? {
        let e = e.map_err(host("disk folder"))?;
        if is_overlay(&e.file_name().to_string_lossy()) {
            // One that cannot be removed is only space; the new overlay has a new name.
            let _ = std::fs::remove_file(e.path());
        }
    }
    Ok(lock)
}

/// Whether `name` is an overlay's: `hv-overlay-<digits>-<digits>`, and nothing else.
fn is_overlay(name: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    name.strip_prefix("hv-overlay-")
        .and_then(|r| r.split_once('-'))
        .is_some_and(|(a, b)| digits(a) && digits(b))
}

/// Import the pinned files into `store` and return the base record's κ and the base: the
/// kernel's ELF (unpacked from `vmlinuz`), an initrd built from `agent` and the modules under
/// `modules` (the disk's own `/usr/lib/modules/<release>/kernel`), and the disk's piece table.
///
/// # Errors
///
/// [`MachineError`].
pub fn import(
    store_dir: &Path,
    vmlinuz: &Path,
    agent: &Path,
    modules: &Path,
    disk: &Path,
) -> Result<(KappaLabel71, Base), MachineError> {
    let agent = std::fs::read(agent).map_err(host("read agent"))?;
    let mut mods = Vec::new();
    // `modules` is the release's `kernel` folder; its `modules.dep` is beside it and names its
    // files from there.
    let release = modules.parent().unwrap_or(modules);
    let dep =
        std::fs::read_to_string(release.join("modules.dep")).map_err(host("read modules.dep"))?;
    for m in boot::module_order(&dep, boot::NEEDED) {
        let b = std::fs::read(release.join(&m)).map_err(host("read module"))?;
        mods.push(boot::module_file(&m, b).map_err(|e| MachineError::Boot(format!("{e:?}")))?);
    }
    let initrd = boot::initrd(&agent, &mods);
    record(store_dir, vmlinuz, &initrd, disk, None)
}

/// Import a system's own files into `store`, none of them changed: its kernel (`vmlinuz`, unpacked), its first files
/// (`initrd`, stored byte for byte), the command line it starts with, and its whole disk. The machine starts as the
/// system does by itself, with no helper of ours inside.
///
/// # Errors
///
/// [`MachineError::Boot`] for a command line `hvLine` refuses; else as [`import`].
pub fn import_own(
    store_dir: &Path,
    vmlinuz: &Path,
    initrd: &Path,
    line: &str,
    disk: &Path,
) -> Result<(KappaLabel71, Base), MachineError> {
    if !Base::line_allowed(line) {
        return Err(MachineError::Boot(
            "the command line is empty, too long, or not plain text".into(),
        ));
    }
    let initrd = std::fs::read(initrd).map_err(host("read initrd"))?;
    record(store_dir, vmlinuz, &initrd, disk, Some(line.to_string()))
}

/// Store the parts of a machine and its record: what both imports share.
fn record(
    store_dir: &Path,
    vmlinuz: &Path,
    initrd: &[u8],
    disk: &Path,
    own_line: Option<String>,
) -> Result<(KappaLabel71, Base), MachineError> {
    let store = PackStore::shared(store_dir).map_err(store_err("open store"))?;
    let bz = std::fs::read(vmlinuz).map_err(host("read vmlinuz"))?;
    let elf = boot::vmlinux_from_bzimage(&bz).map_err(|e| MachineError::Boot(format!("{e:?}")))?;
    boot::Kernel::parse(&elf).map_err(|e| MachineError::Boot(format!("{e:?}")))?;
    let kernel = store.put("blake3", &elf).map_err(store_err("kernel"))?;
    let initrd = store.put("blake3", initrd).map_err(store_err("initrd"))?;
    let mut f = File::open(disk).map_err(host("open disk"))?;
    let mut b = hologram_space::PieceTreeBuilder::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf).map_err(host("read disk"))?;
        if n == 0 {
            break;
        }
        b.update(&buf[..n]);
    }
    let tree = b.finish();
    let disk_k = tree.kappa();
    let disk_tree = store
        .put("blake3", &tree.encode())
        .map_err(store_err("tree"))?;
    let base = Base {
        kernel,
        initrd,
        disk: disk_k,
        disk_tree,
        disk_path: disk.to_path_buf(),
        own_line,
    };
    let bk = store
        .put("blake3", &base.encode())
        .map_err(store_err("base"))?;
    store.flush().map_err(store_err("flush"))?;
    Ok((bk, base))
}

/// Where a sleep's named pieces sit in the pack, in its record's order, and the pages its guest needed first.
type Places = (Vec<u64>, Vec<u64>);

/// The record of the sleep `slept`, checked against its name, and the places its locator gives when they are for this
/// record. It is read where the locator says, then by the index.
///
/// # Errors
///
/// [`DiskError::Refused`]: `hvReadCode`'s answer for a record that is gone, damaged or cannot be understood
/// ([`disk::Refusal::SleepLost`]), or that cannot be read now ([`disk::Refusal::SleepRead`]).
pub(crate) fn read_record(
    store: &PackStore,
    slept: &Snapshot,
) -> Result<(Manifest, Option<Places>), DiskError> {
    let whole = |b: &[u8]| hologram_space::kappa::address_bytes(b) == *slept;
    // Gone only where the locator too was read and leads to no such record: one that cannot be read now may lead to it.
    let mut found = Found::Gone;
    let mut record = None;
    match store.read_locator(slept) {
        Ok(Some((b, offsets, hot))) if whole(&b) => record = Some((b, Some((offsets, hot)))),
        Ok(_) => {}
        Err(_) => found = Found::NotNow,
    }
    if record.is_none() {
        match store.get(slept) {
            Ok(Some(b)) if whole(&b) => record = Some((b.to_vec(), None)),
            Ok(_) | Err(StoreError::OutOfRange) => {}
            Err(_) => found = Found::NotNow,
        }
    }
    if let Some((bytes, places)) = record {
        match Manifest::decode(&bytes) {
            Ok(man) => {
                let named = man.ram.len() + man.disk_blocks.len();
                return Ok((man, places.filter(|(o, _)| o.len() == named)));
            }
            Err(ManifestError::Newer) => {
                return Err(DiskError::Refused(disk::Refusal::SleepNewer));
            }
            Err(_) => {}
        }
        found = Found::Gone;
    }
    disk::read_answer(Piece::Record, found)?;
    Err(DiskError::Refused(disk::Refusal::SleepLost))
}

/// Whether the sleep `man` was made as this machine runs, with our helper inside or without (`hvSleepHelper`).
///
/// # Errors
///
/// [`MachineError::Disk`] with `sleep.image`: it is another machine's sleep.
pub(crate) fn same_helper(cfg: &Config, man: &Manifest) -> Result<(), MachineError> {
    let (now, slept) = (u64::from(cfg.helper), u64::from(man.helper));
    if hologram_hv_policy::hv_sleep_helper::run(now, u64::from(man.form()), slept) {
        return Ok(());
    }
    Err(MachineError::Disk(disk::Refusal::SleepImage))
}

/// This computer's processor: its maker and model, and its features, as it lists them itself. The
/// words that differ from one of its cores to another are left out.
#[cfg(target_arch = "x86_64")]
fn processor() -> (Vec<u8>, Vec<u8>) {
    let ask = |leaf: u32, sub: u32| {
        // SAFETY: every x86-64 processor has the instruction; it changes nothing.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe {
            std::arch::x86_64::__cpuid_count(leaf, sub)
        }
    };
    let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let (first, one) = (ask(0, 0), ask(1, 0));
    let mut features = vec![one.ecx, one.edx];
    if first.eax >= 7 {
        let (seven, more) = (ask(7, 0), ask(7, 1));
        features.extend([seven.ebx, seven.ecx, seven.edx, more.eax]);
    }
    if first.eax >= 0xd {
        let (state, how) = (ask(0xd, 0), ask(0xd, 1));
        features.extend([state.eax, state.edx, how.eax]);
    }
    let far = ask(0x8000_0000, 0).eax;
    if far >= 0x8000_0001 {
        let more = ask(0x8000_0001, 0);
        features.extend([more.ecx, more.edx]);
    }
    if far >= 0x8000_0008 {
        features.push(ask(0x8000_0008, 0).ebx);
    }
    (
        bytes(&[first.ebx, first.edx, first.ecx, one.eax]),
        bytes(&features),
    )
}

/// No backend runs on another architecture's processor yet: nothing is known of it.
#[cfg(not(target_arch = "x86_64"))]
fn processor() -> (Vec<u8>, Vec<u8>) {
    (Vec::new(), Vec::new())
}

/// What a machine with the devices `parts` is made of, for its sleep's record.
pub(crate) fn made(parts: &[[u8; 4]]) -> Made {
    let (kind, features) = processor();
    Made {
        parts: parts.to_vec(),
        kind,
        features,
    }
}

/// The devices of a machine that starts now.
pub(crate) fn parts_now() -> Vec<[u8; 4]> {
    Slot::ALL
        .iter()
        .map(|s| s.name())
        .chain([layout::FRESH_NAME])
        .collect()
}

/// Whether this engine and this computer can wake `man`, asked before anything of it is put back: every device it
/// lists is one of ours, in our order, and its processor is this one (`hvSameProcessor`). Returns its devices.
///
/// # Errors
///
/// [`MachineError::Disk`] with `sleep.newer` or `sleep.processor`; the sleep stays as it is.
pub(crate) fn same_made(man: &Manifest) -> Result<Vec<[u8; 4]>, MachineError> {
    let Some(slept) = &man.made else {
        // From before the list: the devices every machine then had, and no fresh number.
        return Ok(Slot::ALL.iter().map(|s| s.name()).collect());
    };
    // The transports' states are put back in this order: any other list is not one this engine wrote.
    let ours = parts_now();
    if slept.parts != ours && slept.parts != ours[..Slot::ALL.len()] {
        return Err(MachineError::Disk(disk::Refusal::SleepNewer));
    }
    let (kind, features) = processor();
    match hologram_hv_policy::hv_same_processor::run(
        1,
        u64::from(kind == slept.kind),
        u64::from(features == slept.features),
    ) {
        0 => Ok(slept.parts.clone()),
        _ => Err(MachineError::Disk(disk::Refusal::SleepProcessor)),
    }
}

/// Sixteen bytes of this computer's own random source; `false` when it gives none.
pub(crate) fn drawn(number: &mut [u8; layout::FRESH_BYTES]) -> bool {
    #[cfg(windows)]
    {
        crate::whp::sys::random(number)
    }
    #[cfg(not(windows))]
    {
        use std::io::Read;
        File::open("/dev/urandom").is_ok_and(|mut f| f.read_exact(number).is_ok())
    }
}

/// Give a machine with the devices `parts` its fresh number, before any processor runs (`hvWakeFresh`). `draw` is
/// the computer's random source. Returns whether the machine has a place for one.
///
/// # Errors
///
/// [`MachineError::Host`]: no fresh number was to be had, or it could not be written. The machine must not run.
pub(crate) fn fresh_number(
    ram: &dyn GuestMem,
    parts: &[[u8; 4]],
    draw: impl FnOnce(&mut [u8; layout::FRESH_BYTES]) -> bool,
) -> Result<bool, MachineError> {
    let has = parts.contains(&layout::FRESH_NAME);
    let none = || MachineError::Host("no fresh random number for this wake".into());
    let (mut before, mut number) = ([0; layout::FRESH_BYTES], [0; layout::FRESH_BYTES]);
    if has {
        ram.read(layout::FRESH_ADDR, &mut before)
            .map_err(|_| none())?;
    }
    let got = has && draw(&mut number);
    let ask = |written: bool| {
        hologram_hv_policy::hv_wake_fresh::run(
            u64::from(has),
            u64::from(got),
            u64::from(number == before),
            u64::from(written),
        )
    };
    if ask(false) == 1 {
        ram.write(layout::FRESH_ADDR, &number).map_err(|_| none())?;
    }
    let mut there = [0; layout::FRESH_BYTES];
    if has {
        ram.read(layout::FRESH_ADDR, &mut there)
            .map_err(|_| none())?;
    }
    match ask(there == number) {
        0 => Ok(has),
        _ => Err(none()),
    }
}

/// Where each piece `man` names sits in the pack, pages first: as its locator says (`known`), else by the index. A
/// piece that is not in the index, or that the pack ends before, refuses the wake here, before any page is read.
///
/// # Errors
///
/// [`DiskError`]: `hvReadCode`'s answer, for a page of memory or a block of the disk.
pub(crate) fn places(
    store: &PackStore,
    man: &Manifest,
    known: Option<Vec<u64>>,
) -> Result<Vec<u64>, DiskError> {
    let end = store.length()?;
    let pages = man.ram.iter().map(|(_, d)| (Piece::Page, d, PAGE));
    // A disk's last block may be shorter than the others; its own length is checked when the disk opens.
    let blocks = man.disk_blocks.iter().map(|(_, d)| (Piece::Block, d, 1));
    let mut out = Vec::with_capacity(man.ram.len() + man.disk_blocks.len());
    for (i, (what, digest, len)) in pages.chain(blocks).enumerate() {
        let at = match known.as_ref().and_then(|k| k.get(i)) {
            Some(at) => Ok(Some(*at)),
            None => store.locate(digest).map(|l| l.map(|l| l.0)),
        };
        let at = at.map(|a| a.filter(|a| a.checked_add(len).is_some_and(|e| e <= end)));
        let found = match at {
            Ok(Some(at)) => {
                out.push(at);
                continue;
            }
            Ok(None) => Found::Gone,
            Err(_) => Found::NotNow,
        };
        disk::read_answer(what, found)?;
        return Err(DiskError::Missing(i as u64));
    }
    Ok(out)
}

/// The workspace a sleeping machine holds, in the emulator's encoding, read from its manifest.
///
/// # Errors
///
/// [`MachineError::Disk`] with the refusal of a sleep that cannot be read; a workspace that cannot be understood counts
/// as a lost sleep, never as an empty folder.
pub fn workspace_of(store_dir: &Path, snapshot: &Snapshot) -> Result<Vec<u8>, MachineError> {
    let store = PackStore::shared(store_dir).map_err(store_err("open store"))?;
    let (man, _) = read_record(&store, snapshot)?;
    let bad = || MachineError::Disk(disk::Refusal::SleepLost);
    let mut r = Reader::new(&man.devices);
    Serial::new().restore(&mut r).ok_or_else(bad)?;
    Transport::device_state(&mut r).ok_or_else(bad)?; // virtio-blk
    let p9 = Transport::device_state(&mut r).ok_or_else(bad)?;
    let mut r = Reader::new(p9);
    let n = r.u32().map_err(|_| bad())? as usize;
    r.take(12 * n).map_err(|_| bad())?;
    Ok(r.take(p9.len() - 4 - 12 * n).map_err(|_| bad())?.to_vec())
}

/// The base record named `k`.
///
/// # Errors
///
/// [`MachineError::Store`].
pub fn load_base(store_dir: &Path, k: &KappaLabel71) -> Result<Base, MachineError> {
    let store = PackStore::shared(store_dir).map_err(store_err("open store"))?;
    let b = store
        .get(k)
        .map_err(store_err("base"))?
        .ok_or_else(|| MachineError::Store("base not in the store".into()))?;
    // The store hands its bytes back unverified: they are the base only if they are its name's.
    if hologram_space::piece::blake3_kappa(blake3::hash(&b).as_bytes()) != *k {
        return Err(MachineError::Store(
            "the base record's bytes are not its name's".into(),
        ));
    }
    Base::decode(&b).ok_or_else(|| MachineError::Store("not a base record".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::OutOfRange;
    use std::io::Write;
    use std::sync::Mutex;

    /// A system's own files are stored as they are, and its record says how it starts and nothing of this computer:
    /// the same files from another folder give the same name. Any other spelling is refused.
    #[test]
    fn a_systems_own_files_are_kept_and_named_alike_everywhere() {
        let dir = std::env::temp_dir().join(format!("hv-own-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let k = hologram_space::kappa::address_bytes;
        let record = |place: &str| Base {
            kernel: k(b"kernel"),
            initrd: k(b"first files"),
            disk: k(b"disk"),
            disk_tree: k(b"tree"),
            disk_path: dir.join(place),
            own_line: Some("root=PARTUUID=1 ro console=ttyS0,115200 ".into()),
        };
        let (here, there) = (record("here"), record("there"));
        assert_eq!((here.form(), here.helper()), (2, false));
        let bytes = here.encode();
        assert_eq!(bytes, there.encode());
        let read = Base::decode(&bytes).unwrap();
        assert_eq!(read.line(), here.line(), "every space of the line is kept");
        assert_eq!(
            read,
            Base {
                disk_path: std::path::PathBuf::new(),
                ..here.clone()
            }
        );
        let text = String::from_utf8(bytes).unwrap();
        for (from, to) in [
            ("base 2", "base 3"),
            ("start direct", "start firmware"),
            ("start direct\n", ""),
            ("ro console", "ro\u{7}console"),
            ("line root", "line  root"),
            ("115200 \n", "115200 \nmore\n"),
            ("115200 \n", "115200 "),
        ] {
            let other = text.replacen(from, to, 1);
            assert_ne!(other, text);
            let same = Base::decode(other.as_bytes()).is_some_and(|b| b.line() == here.line());
            assert!(!same, "{to:?}");
        }
        for line in ["", &"x".repeat(2048), "a\nb", "caf\u{e9}"] {
            assert!(!Base::line_allowed(line));
            let none = Path::new("none");
            assert!(matches!(
                import_own(&dir, none, none, line, none),
                Err(MachineError::Boot(_))
            ));
        }
        assert!(Base::line_allowed(&"x".repeat(2047)));
        // Today's machine: its record keeps its bytes, the disk's place included.
        let ours = Base {
            own_line: None,
            ..here
        };
        assert_eq!((ours.form(), ours.helper()), (1, true));
        assert_eq!(ours.line(), crate::layout::CMDLINE);
        let bytes = ours.encode();
        assert!(bytes.starts_with(b"hologram-hv base 1\nkernel "));
        assert_eq!(Base::decode(&bytes).unwrap(), ours);
        // A sleep wakes only as it slept: with the helper inside, or without.
        for (now, slept, same) in [
            (true, true, true),
            (false, false, true),
            (true, false, false),
            (false, true, false),
        ] {
            let man = Manifest {
                helper: slept,
                block: 4096,
                mem_bytes: 0,
                vcpus: 1,
                backend: Vec::new(),
                machine: Vec::new(),
                made: None,
                devices: Vec::new(),
                disk_base: k(b"disk"),
                disk_tree: k(b"tree"),
                disk_bytes: 0,
                disk_blocks: Vec::new(),
                ram: Vec::new(),
            };
            let cfg = Config {
                helper: now,
                ..Config::default()
            };
            assert_eq!(same_helper(&cfg, &man).is_ok(), same);
        }
    }

    /// HK-1087: a machine with a place for it gets a number other than the one it slept with, or does not run; one
    /// from before the place is left as it is.
    #[test]
    fn a_wake_gets_a_fresh_number_or_is_refused() {
        struct Ram(Mutex<Vec<u8>>);
        impl GuestMem for Ram {
            fn read(&self, at: u64, buf: &mut [u8]) -> Result<(), OutOfRange> {
                let at = at as usize;
                buf.copy_from_slice(&self.0.lock().unwrap()[at..at + buf.len()]);
                Ok(())
            }
            fn write(&self, at: u64, data: &[u8]) -> Result<(), OutOfRange> {
                let at = at as usize;
                self.0.lock().unwrap()[at..at + data.len()].copy_from_slice(data);
                Ok(())
            }
        }
        let ram = Ram(Mutex::new(vec![0; layout::HIMEM_START as usize]));
        let there = || {
            let mut b = [0; layout::FRESH_BYTES];
            ram.read(layout::FRESH_ADDR, &mut b).unwrap();
            b
        };
        let give = |with: [u8; layout::FRESH_BYTES], got: bool| {
            move |n: &mut [u8; layout::FRESH_BYTES]| {
                *n = with;
                got
            }
        };
        let parts = parts_now();
        assert!(fresh_number(&ram, &parts, give([7; 16], true)).unwrap());
        assert_eq!(there(), [7; 16]);
        // The number it slept with, and no number: refused, and nothing is written.
        assert!(fresh_number(&ram, &parts, give([7; 16], true)).is_err());
        assert!(fresh_number(&ram, &parts, give([8; 16], false)).is_err());
        assert_eq!(there(), [7; 16]);
        // From before the place: nothing is drawn or written, and it wakes.
        let old = &parts[..Slot::ALL.len()];
        assert!(!fresh_number(&ram, old, |_| panic!("drawn")).unwrap());
        assert_eq!(there(), [7; 16]);
        // This computer's own source gives two different numbers.
        let (mut a, mut b) = ([0; 16], [0; 16]);
        assert!(drawn(&mut a) && drawn(&mut b));
        assert_ne!(a, b);
    }

    /// A sleep wakes only on the processor it was made on, with devices this engine has; one from before the list
    /// wakes as before.
    #[test]
    fn a_sleep_wakes_only_on_its_processor_with_devices_we_have() {
        let k = hologram_space::kappa::address_bytes;
        let here = made(&parts_now());
        assert_eq!(here, made(&parts_now()), "the same at every asking");
        let answer = |made: Option<Made>| {
            let man = Manifest {
                helper: true,
                block: 4096,
                mem_bytes: 0,
                vcpus: 1,
                backend: Vec::new(),
                machine: Vec::new(),
                made,
                devices: Vec::new(),
                disk_base: k(b"disk"),
                disk_tree: k(b"tree"),
                disk_bytes: 0,
                disk_blocks: Vec::new(),
                ram: Vec::new(),
            };
            same_made(&man).map_err(|e| e.code())
        };
        assert_eq!(answer(Some(here.clone())), Ok(parts_now()));
        assert_eq!(answer(None).unwrap(), parts_now()[..Slot::ALL.len()]);
        let with = |change: fn(&mut Made)| {
            let mut m = here.clone();
            change(&mut m);
            answer(Some(m))
        };
        assert_eq!(with(|m| m.kind.push(1)), Err("sleep.processor"));
        assert_eq!(with(|m| m.features.push(1)), Err("sleep.processor"));
        assert_eq!(with(|m| m.parts.push(*b"VSND")), Err("sleep.newer"));
        assert_eq!(with(|m| m.parts.swap(0, 1)), Err("sleep.newer"));
    }

    /// A base record whose stored bytes no longer match its name is refused, never decoded:
    /// one changed byte inside the pack, behind the index, where opening the store doesn't look.
    #[test]
    fn a_base_record_with_one_changed_byte_is_refused() {
        let dir = std::env::temp_dir().join(format!("hv-base-changed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let k = |n: u8| hologram_space::piece::blake3_kappa(&[n; 32]);
        let base = Base {
            kernel: k(1),
            initrd: k(2),
            disk: k(3),
            disk_tree: k(4),
            disk_path: dir.join("disk-aaaa.img"),
            own_line: None,
        };
        let bk = {
            let store = PackStore::shared(&dir).unwrap();
            let bk = store.put("blake3", &base.encode()).unwrap();
            store.flush().unwrap();
            bk
        };
        assert_eq!(load_base(&dir, &bk).unwrap().disk_path, base.disk_path);
        let pack = dir.join("pack");
        let mut bytes = std::fs::read(&pack).unwrap();
        let at = bytes.windows(9).position(|w| w == b"disk-aaaa").unwrap() + 8;
        bytes[at] = b'b';
        std::fs::write(&pack, &bytes).unwrap();
        assert!(
            load_base(&dir, &bk).is_err(),
            "a record that isn't its name's bytes is not a base"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Each machine's overlay is created new: two disks opened in one process never see each
    /// other's writes.
    #[test]
    fn two_disks_in_one_process_never_share_an_overlay() {
        let dir = std::env::temp_dir().join(format!("hv-base-two-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img: Vec<u8> = (0..(1usize << 20)).map(|i| (i % 251) as u8).collect();
        File::create(dir.join("img"))
            .unwrap()
            .write_all(&img)
            .unwrap();
        let store = Arc::new(PackStore::open(dir.join("store")).unwrap());
        let tree_k = store
            .put("blake3", &PieceTree::from_bytes(&img).encode())
            .unwrap();
        let base = hologram_space::kappa::address_bytes(&img);
        let cfg = Config {
            scratch: dir.join("scratch"),
            ..Config::default()
        };
        let (img_path, names) = (dir.join("img"), Vec::new());
        let open = || {
            open_disk(
                &cfg, &store, base, tree_k, &img_path, &names, None, None, 4096,
            )
        };
        let mut got = vec![0u8; 4096];
        for i in 0..64 {
            let mut a = open().unwrap();
            a.write(3 * 4096, &[7u8; 4096]).unwrap();
            let mut b = open().unwrap();
            b.write(3 * 4096, &[9u8; 4096]).unwrap();
            a.read(3 * 4096, &mut got).unwrap();
            assert_eq!(
                got,
                vec![7u8; 4096],
                "pair {i}: a write to one machine's disk was seen by another's"
            );
        }
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A folder with a 1 MiB image and a store holding its table: the image's κ and the table's.
    fn image_place(
        name: &str,
    ) -> (
        std::path::PathBuf,
        Arc<PackStore>,
        KappaLabel71,
        KappaLabel71,
    ) {
        let dir = std::env::temp_dir().join(format!("hv-base-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img: Vec<u8> = (0..(1usize << 20)).map(|i| (i % 251) as u8).collect();
        File::create(dir.join("img"))
            .unwrap()
            .write_all(&img)
            .unwrap();
        let store = Arc::new(PackStore::open(dir.join("store")).unwrap());
        let tree_k = store
            .put("blake3", &PieceTree::from_bytes(&img).encode())
            .unwrap();
        (
            dir,
            store,
            hologram_space::kappa::address_bytes(&img),
            tree_k,
        )
    }

    fn files(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    /// One machine's disk folder cannot be opened twice; the refused open removes nothing, and
    /// the open disk's overlay is still its own.
    #[test]
    fn a_second_open_of_a_disk_folder_is_refused() {
        let (dir, store, base, tree_k) = image_place("twice");
        let cfg = Config {
            disk_dir: Some(dir.join("m")),
            ..Config::default()
        };
        let img = dir.join("img");
        let names = Vec::new();
        let open = || open_disk(&cfg, &store, base, tree_k, &img, &names, None, None, 4096);
        let mut a = open().unwrap();
        a.write(3 * 4096, &[7u8; 4096]).unwrap();
        let before = files(&dir.join("m"));
        assert!(
            open().is_err(),
            "a second open of the same folder is refused"
        );
        assert_eq!(
            files(&dir.join("m")),
            before,
            "the refused open removed nothing"
        );
        let mut got = vec![0u8; 4096];
        a.read(3 * 4096, &mut got).unwrap();
        assert_eq!(
            got,
            vec![7u8; 4096],
            "the open disk still reads its own write"
        );
        drop(a);
        assert!(open().is_ok(), "once closed, the folder opens again");
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A cold start of a folder with no mark opens at the machine's last sleep when one is named:
    /// a sleep the store does not hold is refused, where without one the disk opens as the image.
    #[test]
    fn a_folder_without_a_mark_opens_at_the_named_last_sleep() {
        let (dir, store, base, tree_k) = image_place("last-sleep");
        let img = dir.join("img");
        let names = Vec::new();
        let plain = Config {
            disk_dir: Some(dir.join("m")),
            ..Config::default()
        };
        assert!(open_disk(&plain, &store, base, tree_k, &img, &names, None, None, 4096).is_ok());
        let named = Config {
            disk_dir: Some(dir.join("n")),
            last_sleep: Some(hologram_space::kappa::address_bytes(
                b"a sleep not in the store",
            )),
            ..Config::default()
        };
        assert!(
            matches!(
                open_disk(&named, &store, base, tree_k, &img, &names, None, None, 4096),
                Err(MachineError::Disk(disk::Refusal::Missing))
            ),
            "the named last sleep is read, not passed over"
        );
        // Once saved in its own folder, the same lost sleep locks nothing out: the disk opens at its save.
        let block = {
            let mut d =
                open_disk(&plain, &store, base, tree_k, &img, &names, None, None, 4096).unwrap();
            d.write(3 * 4096, &[7u8; 4096]).unwrap();
            assert_eq!(d.flush().unwrap(), 1);
            [7u8; 4096]
        };
        let saved = Config {
            disk_dir: plain.disk_dir.clone(),
            ..named
        };
        let mut d =
            open_disk(&saved, &store, base, tree_k, &img, &names, None, None, 4096).unwrap();
        let mut got = [0u8; 4096];
        d.read(3 * 4096, &mut got).unwrap();
        assert!(got == block, "the saved block is read back");
        drop(d);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A wake of a sleep over another image than the machine's is refused in its own words, with a disk folder and
    /// without one: never as `disk.wake`, which starts cold.
    #[test]
    fn a_sleep_of_another_image_is_refused_in_its_own_words() {
        let (dir, store, base, tree_k) = image_place("other-image");
        let img = dir.join("img");
        let names = Vec::new();
        let slept = store.put("blake3", b"a sleep").unwrap();
        for disk_dir in [Some(dir.join("m")), None] {
            for (image, wakes) in [(Some(base), true), (None, true), (Some(tree_k), false)] {
                let cfg = Config {
                    disk_dir: disk_dir.clone(),
                    scratch: dir.join("scratch"),
                    image,
                    ..Config::default()
                };
                let woken = Some(&slept);
                match open_disk(&cfg, &store, base, tree_k, &img, &names, None, woken, 4096) {
                    Ok(_) => assert!(wakes, "another image is not opened"),
                    Err(e) => {
                        assert_eq!((e.code(), wakes), ("sleep.image", false));
                    }
                }
            }
        }
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A sleep's record and its pieces are had or refused by name before anything of Linux is read: a record that is
    /// gone or damaged, a page or a block that is not in the store, and a locator that points past the pack's end.
    #[test]
    fn what_a_sleep_lacks_is_refused_by_its_own_name() {
        let dir = std::env::temp_dir().join(format!("hv-base-lacks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = PackStore::open(dir.join("store")).unwrap();
        let k = hologram_space::kappa::address_bytes;
        let (page, block) = ([1u8; PAGE as usize], [2u8; PAGE as usize]);
        let held = |b: &[u8]| {
            let d = kappa::digest(b);
            let (off, _) = store.put_hashed(&d, b).unwrap();
            (d, off)
        };
        let ((page, page_at), (block, block_at)) = (held(&page), held(&block));
        let sleep = |ram: [u8; 32], disk: [u8; 32]| Manifest {
            helper: true,
            block: 4096,
            mem_bytes: PAGE,
            vcpus: 1,
            backend: b"test".to_vec(),
            machine: Vec::new(),
            made: None,
            devices: Vec::new(),
            disk_base: k(b"image"),
            disk_tree: k(b"tree"),
            disk_bytes: PAGE,
            disk_blocks: vec![(0, disk)],
            ram: vec![(0, ram)],
        };
        let name = |e: DiskError| MachineError::from(e).code();
        let whole = store.put("blake3", &sleep(page, block).encode()).unwrap();
        let (man, known) = read_record(&store, &whole).unwrap();
        assert!(known.is_none(), "no locator was written");
        assert_eq!(places(&store, &man, None).unwrap(), [page_at, block_at]);
        store
            .write_locator(&whole, &[page_at, block_at], &[])
            .unwrap();
        let (man, known) = read_record(&store, &whole).unwrap();
        let known = known.unwrap().0;
        assert_eq!(known, [page_at, block_at]);
        // The locator points past the pack's end: for the page, then for the block.
        let end = store.length().unwrap();
        for (at, code) in [
            ([end, block_at], "sleep.part"),
            ([page_at, end], "disk.missing"),
            ([u64::MAX, block_at], "sleep.part"),
        ] {
            let e = places(&store, &man, Some(at.to_vec())).err().unwrap();
            assert_eq!(name(e), code);
        }
        // The index does not hold the page, or the block.
        for (ram, disk, code) in [
            ([9; 32], block, "sleep.part"),
            (page, [9; 32], "disk.missing"),
        ] {
            let e = places(&store, &sleep(ram, disk), None).err().unwrap();
            assert_eq!(name(e), code);
        }
        // Gone, and whole bytes that are no record: both a lost sleep.
        let noise = store.put("blake3", b"not a record").unwrap();
        for lost in [k(b"never held"), noise] {
            assert_eq!(
                name(read_record(&store, &lost).err().unwrap()),
                "sleep.lost"
            );
        }
        // One changed byte of the page in the pack: read twice, and gone.
        store.flush().unwrap();
        drop(store);
        let pack = dir.join("store").join("pack");
        let mut bytes = std::fs::read(&pack).unwrap();
        bytes[page_at as usize + 7] ^= 1;
        std::fs::write(&pack, &bytes).unwrap();
        let store = PackStore::open(dir.join("store")).unwrap();
        let mut got = vec![0u8; PAGE as usize];
        let read = |at, digest, got: &mut Vec<u8>| {
            let before = store.bytes_read();
            let found = store.read_named(at, got, digest);
            (found, (store.bytes_read() - before) / PAGE)
        };
        assert_eq!(read(page_at, &page, &mut got), (Found::Gone, 2), "twice");
        assert_eq!(read(block_at, &block, &mut got), (Found::Whole, 1));
        assert_eq!(store.read_named(end + PAGE, &mut got, &page), Found::Gone);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Overlays left in a disk folder are removed at open; its saved state, and any other file,
    /// is kept.
    #[test]
    fn left_overlays_are_removed_and_the_save_kept() {
        let (dir, store, base, tree_k) = image_place("left");
        let m = dir.join("m");
        let cfg = Config {
            disk_dir: Some(m.clone()),
            ..Config::default()
        };
        let img = dir.join("img");
        let names = Vec::new();
        let open = || open_disk(&cfg, &store, base, tree_k, &img, &names, None, None, 4096);
        {
            let mut a = open().unwrap();
            a.write(3 * 4096, &[7u8; 4096]).unwrap();
            assert_eq!(a.flush().unwrap(), 1);
        }
        for name in ["hv-overlay-1-2", "hv-overlay-x-1", "hv-overlay-3", "other"] {
            File::create(m.join(name)).unwrap();
        }
        let mut b = open().unwrap();
        let left = files(&m);
        assert!(
            !left.contains(&"hv-overlay-1-2".to_string()),
            "a left overlay is removed"
        );
        for kept in [
            "mark",
            "list",
            "lock",
            "hv-overlay-x-1",
            "hv-overlay-3",
            "other",
        ] {
            assert!(left.contains(&kept.to_string()), "{kept} is kept");
        }
        let mut got = vec![0u8; 4096];
        b.read(3 * 4096, &mut got).unwrap();
        assert_eq!(got, vec![7u8; 4096], "the saved write reads back");
        drop((b, store));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
