//! What suspending a large x86-64 machine costs in memory, measured by the
//! allocator. The browser's core is wasm32: RAM, the disk and whatever a
//! suspend makes must all fit in 4 GiB. A machine whose disk is over an image
//! the host keeps, suspended by name to a callback or snapshotted in pieces,
//! must cost next to nothing beyond its RAM, however large its RAM and disk.
//!
//! One test, so nothing else allocates while it measures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use hologram_emulator::emulator::x64::{Cpu, DiskImage};
use hologram_space::{KappaStore, MemKappaStore};

struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is passed straight to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            PEAK.fetch_max(NOW.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            PEAK.fetch_max(NOW.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        NOW.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            // Both are held while realloc copies.
            PEAK.fetch_max(NOW.load(Relaxed) + new, Relaxed);
            if new >= l.size() {
                NOW.fetch_add(new - l.size(), Relaxed);
            } else {
                NOW.fetch_sub(l.size() - new, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static A: Counting = Counting;

/// The bytes allocated at the peak of `f`, beyond what was allocated before it.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = NOW.load(Relaxed);
    PEAK.store(before, Relaxed);
    let out = f();
    (out, PEAK.load(Relaxed) - before)
}

/// A disk image made up as it is read: every 4 KiB block distinct and full,
/// none of it held anywhere. It stands for an image the host keeps.
struct Made(u64);

impl DiskImage for Made {
    fn len(&self) -> u64 {
        self.0
    }
    fn read(&self, at: u64, buf: &mut [u8]) {
        for (i, chunk) in buf.chunks_mut(8).enumerate() {
            let word = (at + i as u64 * 8) | 1 << 63;
            let bytes = word.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

/// A machine with `ram` bytes of RAM, every page distinct and non-zero.
fn machine(ram: usize) -> Cpu {
    let mut cpu = Cpu::new(ram);
    for p in 0..ram / 4096 {
        cpu.load_at(p as u64 * 4096, &(p as u64 + 1).to_le_bytes());
    }
    cpu
}

const MIB: usize = 1 << 20;

fn measure(ram: usize, disk: u64) {
    let mut cpu = machine(ram);
    let ((), attached) = peak_of(|| cpu.attach_disk_image(Box::new(Made(disk))));
    let blocks = disk.div_ceil(4096) as usize;
    let pages = ram / 4096;
    // The disk is its blocks' names and its caches, not their bytes.
    assert!(
        attached < 8 * MIB + blocks * 200,
        "a disk over a {} MiB image took {} MiB",
        disk >> 20,
        attached / MIB
    );

    let mut seen = 0usize;
    let mut bytes = 0u64;
    let (manifest, named) = peak_of(|| {
        cpu.suspend_named_to(|_, b| {
            seen += 1;
            bytes += b.len() as u64;
            Ok(())
        })
        .expect("suspends")
    });
    assert_eq!(seen, blocks + pages, "every page and block, once");
    // The manifest (33 bytes a piece or so) and the names it has seen, nothing
    // of RAM or the disk.
    assert!(
        named < 4 * MIB + (blocks + pages) * 200,
        "suspending by name took {} MiB",
        named / MIB
    );

    let mut total = 0u64;
    let ((), snapped) = peak_of(|| cpu.snapshot_to(&mut |b| total += b.len() as u64));
    assert!(total > bytes, "a snapshot carries the content");
    assert!(
        snapped < 4 * MIB,
        "snapshotting in pieces took {} MiB",
        snapped / MIB
    );
    // A whole snapshot is allocated once, at its length.
    let (whole, held) = peak_of(|| cpu.snapshot());
    assert_eq!(whole.len() as u64, total);
    assert!(
        held < whole.len() + 4 * MIB,
        "a snapshot of {} MiB took {} MiB",
        whole.len() / MIB,
        held / MIB
    );
    drop(whole);
    println!(
        "{} MiB RAM, {} MiB disk: the disk {} MiB, suspend by name {} MiB ({} pieces, manifest {} KiB), snapshot of {} MiB in pieces {} MiB",
        ram / MIB,
        disk >> 20,
        attached / MIB,
        named / MIB,
        seen,
        manifest.len() >> 10,
        total >> 20,
        snapped / MIB
    );
}

#[test]
fn suspending_a_large_machine_costs_next_to_nothing_beyond_its_ram() {
    measure(64 * MIB, 96 << 20);

    // What the old ways cost, for the contrast: the image loaded into the
    // disk, and every piece again in a store.
    let mut cpu = machine(64 * MIB);
    let image: Vec<u8> = {
        let mut v = vec![0u8; 96 << 20];
        Made(96 << 20).read(0, &mut v);
        v
    };
    let ((), loaded) = peak_of(|| cpu.attach_disk(image));
    let (_, stored) = peak_of(|| {
        let store = MemKappaStore::new();
        cpu.suspend_into(&store).expect("suspends");
        store.approximate_bytes()
    });
    assert!(
        stored > 160 * MIB,
        "a store holds RAM and disk again: {} MiB",
        stored / MIB
    );
    println!(
        "the same loaded into its disk: the disk {} MiB; suspended into a store {} MiB",
        loaded / MIB,
        stored / MIB
    );

    // The machine the browser could not suspend: 1.5 GiB of RAM, a 1.6 GB disk.
    if std::env::var_os("LARGE").is_some() {
        measure(1536 * MIB, 1_600_000_000);
    }
}
