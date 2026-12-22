//! What every backend does the same way, with no hypervisor in it: importing the pinned files
//! into a κ store, reading a base record back, opening the published disk under its overlay,
//! and reading a sleeping machine's workspace out of its manifest.

use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use hologram_space::{KappaLabel71, KappaStore, PieceTree};

use crate::boot;
use crate::disk::KappaDisk;
use crate::kappa::{self, Manifest, Reader};
use crate::machine::{Base, Config, MachineError, Snapshot};
use crate::pack::PackStore;
use crate::virtio::serial::Serial;
use crate::virtio::Transport;

pub(crate) fn host<E: std::fmt::Display>(what: &'static str) -> impl Fn(E) -> MachineError {
    move |e| MachineError::Host(format!("{what}: {e}"))
}
pub(crate) fn store_err<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> MachineError {
    move |e| MachineError::Store(format!("{what}: {e:?}"))
}

/// Open the published disk `base` (its bytes at `path`, its piece table `tree_k`) under a fresh
/// copy-on-write overlay in the scratch directory, with the blocks a sleep `named`.
///
/// # Errors
///
/// [`MachineError`].
pub(crate) fn open_disk(
    cfg: &Config,
    store: &Arc<PackStore>,
    base: KappaLabel71,
    tree_k: KappaLabel71,
    path: &Path,
    named: &kappa::Names,
    offsets: Option<&[u64]>,
) -> Result<KappaDisk, MachineError> {
    let tree_bytes = store
        .get(&tree_k)
        .map_err(store_err("disk tree"))?
        .ok_or_else(|| MachineError::Store("disk tree not in the store".into()))?;
    let tree = PieceTree::decode(&tree_bytes).map_err(store_err("disk tree"))?;
    let file = File::open(path).map_err(host("open base disk"))?;
    std::fs::create_dir_all(&cfg.scratch).map_err(host("scratch"))?;
    // Each overlay's name is new within this process (a counter) and between processes (the pid).
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let ov_path = cfg.scratch.join(format!(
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
    #[cfg(not(windows))]
    let _ = std::fs::remove_file(&ov_path);
    KappaDisk::new(
        file,
        base,
        tree,
        tree_k,
        overlay,
        named,
        offsets,
        store.clone(),
    )
    .map_err(|e| MachineError::Store(format!("disk: {e:?}")))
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
    let store = PackStore::open(store_dir).map_err(store_err("open store"))?;
    let bz = std::fs::read(vmlinuz).map_err(host("read vmlinuz"))?;
    let elf = boot::vmlinux_from_bzimage(&bz).map_err(|e| MachineError::Boot(format!("{e:?}")))?;
    boot::Kernel::parse(&elf).map_err(|e| MachineError::Boot(format!("{e:?}")))?;
    let kernel = store.put("blake3", &elf).map_err(store_err("kernel"))?;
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
    let initrd = store
        .put("blake3", &boot::initrd(&agent, &mods))
        .map_err(store_err("initrd"))?;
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
    };
    let bk = store
        .put("blake3", &base.encode())
        .map_err(store_err("base"))?;
    store.flush().map_err(store_err("flush"))?;
    Ok((bk, base))
}

/// The workspace a sleeping machine holds, in the emulator's encoding, read from its manifest.
///
/// # Errors
///
/// [`MachineError::Store`].
pub fn workspace_of(store_dir: &Path, snapshot: &Snapshot) -> Result<Vec<u8>, MachineError> {
    let store = PackStore::open(store_dir).map_err(store_err("open store"))?;
    let bytes = match store.read_locator(snapshot) {
        Some((m, _, _)) => m,
        None => store
            .get(snapshot)
            .map_err(store_err("manifest"))?
            .ok_or_else(|| MachineError::Store("manifest not in the store".into()))?
            .to_vec(),
    };
    if hologram_space::kappa::address_bytes(&bytes) != *snapshot {
        return Err(MachineError::Store(
            "the manifest is not what its name names".into(),
        ));
    }
    let man = Manifest::decode(&bytes).map_err(store_err("manifest"))?;
    let bad = || MachineError::Store("device state".into());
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
    let store = PackStore::open(store_dir).map_err(store_err("open store"))?;
    let b = store
        .get(k)
        .map_err(store_err("base"))?
        .ok_or_else(|| MachineError::Store("base not in the store".into()))?;
    Base::decode(&b).ok_or_else(|| MachineError::Store("not a base record".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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
        let open = || open_disk(&cfg, &store, base, tree_k, &img_path, &names, None);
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
}
