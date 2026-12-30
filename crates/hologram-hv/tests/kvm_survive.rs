//! A real Linux guest: numbered files across a host SIGKILL.
//!
//! Runs only when `HV_KVM_SURVIVE` is set and `/dev/kvm` opens. The guest kernel, initrd and
//! disk are named by `HV_GUEST_VMLINUZ`, `HV_GUEST_INITRD` and `HV_GUEST_DISK`. Elsewhere the
//! test says so and checks nothing.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::{Path, PathBuf};
use std::time::Duration;

use hologram_hv::kvm::{import_own, load_base, KvmMachine};
use hologram_hv::Config;

fn guest_paths() -> Option<(PathBuf, PathBuf, PathBuf)> {
    Some((
        PathBuf::from(std::env::var_os("HV_GUEST_VMLINUZ")?),
        PathBuf::from(std::env::var_os("HV_GUEST_INITRD")?),
        PathBuf::from(std::env::var_os("HV_GUEST_DISK")?),
    ))
}

fn cfg(root: &Path, disk_dir: &Path) -> Config {
    Config {
        mem_mib: 512,
        vcpus: 1,
        store: root.join("store"),
        scratch: root.join("scratch"),
        disk_dir: Some(disk_dir.to_path_buf()),
        helper: false,
        echo_console: true,
        ..Config::default()
    }
}

fn boot_guest(root: &Path, disk_dir: &Path, line: &str) -> KvmMachine {
    let (vmlinuz, initrd, disk) = guest_paths().expect("guest files");
    std::fs::create_dir_all(root.join("store")).unwrap();
    std::fs::create_dir_all(root.join("scratch")).unwrap();
    std::fs::create_dir_all(disk_dir).unwrap();
    let (k, _) = import_own(&root.join("store"), &vmlinuz, &initrd, line, &disk)
        .unwrap_or_else(|e| panic!("import: {e}"));
    let mut loaded = load_base(&root.join("store"), &k).unwrap_or_else(|e| panic!("load: {e}"));
    loaded.disk_path = disk;
    KvmMachine::boot(cfg(root, disk_dir), &loaded).unwrap_or_else(|e| panic!("boot: {e}"))
}

fn wait(m: &KvmMachine, needle: &str, secs: u64) {
    assert!(
        m.wait_console(needle.as_bytes(), Duration::from_secs(secs)),
        "guest did not print {needle:?}; console:\n{}",
        String::from_utf8_lossy(&m.console_tail())
    );
}

/// Child: boot, wait until `HV_KILL_AFTER` numbered files are written, then sleep until killed.
#[test]
fn child_writes_guest_files() {
    if std::env::var_os("HV_GUEST_CHILD").is_none() {
        return;
    }
    let root = PathBuf::from(std::env::var_os("HV_GUEST_ROOT").unwrap());
    let disk_dir = root.join("disk");
    let n: usize = std::env::var("HV_KILL_AFTER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let sync = std::env::var("HV_GUEST_SYNC").ok().as_deref() == Some("1");
    let line = format!(
        "console=ttyS0 hv=write hvn={n} hvsync={}",
        if sync { 1 } else { 0 }
    );
    let m = boot_guest(&root, &disk_dir, &line);
    wait(&m, "HV-MOUNTED", 90);
    for i in 1..=n {
        wait(&m, &format!("HV-WROTE {i}"), 60);
        println!("hv-record {i} {}", if sync { "synced" } else { "unsynced" });
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }
    println!("hv-child-ready {n}");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    std::thread::sleep(Duration::from_secs(120));
    drop(m);
}

fn kill_after(root: &Path, n: usize, sync: bool) {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "--exact",
        "child_writes_guest_files",
        "--nocapture",
        "--test-threads=1",
    ])
    .env("HV_GUEST_CHILD", "1")
    .env("HV_GUEST_ROOT", root)
    .env("HV_KILL_AFTER", n.to_string())
    .env("HV_GUEST_SYNC", if sync { "1" } else { "0" })
    .env(
        "HV_GUEST_VMLINUZ",
        std::env::var_os("HV_GUEST_VMLINUZ").unwrap(),
    )
    .env(
        "HV_GUEST_INITRD",
        std::env::var_os("HV_GUEST_INITRD").unwrap(),
    )
    .env("HV_GUEST_DISK", std::env::var_os("HV_GUEST_DISK").unwrap())
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::inherit());
    let mut child = cmd.spawn().unwrap();
    let out = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for l in std::io::BufRead::lines(std::io::BufReader::new(out)).map_while(Result::ok) {
            println!("{l}");
            if l.contains("hv-child-ready") {
                let _ = tx.send(());
                return;
            }
        }
    });
    let told = rx.recv_timeout(Duration::from_secs(180)).is_ok();
    let _ = child.kill();
    let _ = child.wait();
    assert!(told, "the guest child did not finish its writes");
}

fn check_files(root: &Path, n: usize) -> (bool, Vec<usize>) {
    let disk_dir = root.join("disk");
    let m = boot_guest(root, &disk_dir, "console=ttyS0 hv=check hvn=16");
    let mounted = m.wait_console(b"HV-MOUNTED", Duration::from_secs(90));
    if !mounted {
        eprintln!(
            "check boot console:\n{}",
            String::from_utf8_lossy(&m.console_tail())
        );
        return (false, Vec::new());
    }
    wait(&m, "HV-CHECK-DONE", 60);
    let console = String::from_utf8_lossy(&m.console_tail()).replace('\r', "");
    let mut have = Vec::new();
    for i in 1..=n {
        if console.contains(&format!("HV-HAVE {i} record-{i}")) {
            have.push(i);
        }
    }
    drop(m);
    (true, have)
}

#[test]
fn numbered_guest_files_across_host_sigkill() {
    if std::env::var_os("HV_KVM_SURVIVE").is_none() {
        eprintln!("not run: set HV_KVM_SURVIVE and the guest files to boot a real Linux guest");
        return;
    }
    assert!(
        KvmMachine::available(),
        "kvm.absent: /dev/kvm did not open on this runner"
    );
    assert!(
        guest_paths().is_some(),
        "guest kernel, initrd and disk must be named"
    );

    let cuts = [1usize, 3, 5];
    let repeats = 3usize;
    println!(
        "guest survival: {repeats} repeats; kill after N files; synced bytes must match; unsynced counted apart"
    );
    for repeat in 1..=repeats {
        for sync in [true, false] {
            for n in cuts {
                let root = std::env::temp_dir().join(format!(
                    "hv-guest-{}-{}-{}-{repeat}",
                    std::process::id(),
                    if sync { "sync" } else { "nosync" },
                    n
                ));
                let _ = std::fs::remove_dir_all(&root);
                std::fs::create_dir_all(&root).unwrap();
                kill_after(&root, n, sync);
                let (mounted, have) = check_files(&root, n);
                assert!(mounted, "guest file system did not mount after kill at {n}");
                let lost: Vec<usize> = (1..=n).filter(|i| !have.contains(i)).collect();
                println!(
                    "repeat={repeat} kill_after={n} sync={} mounted=yes survived={have:?} lost={lost:?}",
                    if sync { "yes" } else { "no" }
                );
                if sync {
                    assert!(
                        lost.is_empty(),
                        "synced guest files lost or changed after SIGKILL at {n}: {lost:?}"
                    );
                }
                let _ = std::fs::remove_dir_all(&root);
            }
        }
    }
}

/// Child: write and start a sync, then sleep so the parent can kill during the flush.
#[test]
fn child_starts_guest_flush() {
    if std::env::var_os("HV_FLUSH_CHILD").is_none() {
        return;
    }
    let root = PathBuf::from(std::env::var_os("HV_GUEST_ROOT").unwrap());
    let m = boot_guest(
        &root,
        &root.join("disk"),
        "console=ttyS0 hv=write hvn=4 hvsync=1",
    );
    wait(&m, "HV-FLUSH-START", 90);
    println!("hv-flush-started");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    std::thread::sleep(Duration::from_secs(120));
    drop(m);
}

#[test]
fn a_kill_during_guest_flush_still_mounts() {
    if std::env::var_os("HV_KVM_SURVIVE").is_none() {
        return;
    }
    assert!(KvmMachine::available(), "kvm.absent");
    let repeats = 3usize;
    for repeat in 1..=repeats {
        let root = std::env::temp_dir().join(format!(
            "hv-guest-flushkill-{}-{repeat}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "child_starts_guest_flush",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("HV_FLUSH_CHILD", "1")
            .env("HV_GUEST_ROOT", &root)
            .env(
                "HV_GUEST_VMLINUZ",
                std::env::var_os("HV_GUEST_VMLINUZ").unwrap(),
            )
            .env(
                "HV_GUEST_INITRD",
                std::env::var_os("HV_GUEST_INITRD").unwrap(),
            )
            .env("HV_GUEST_DISK", std::env::var_os("HV_GUEST_DISK").unwrap())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for l in std::io::BufRead::lines(std::io::BufReader::new(out)).map_while(Result::ok) {
                println!("{l}");
                if l.contains("hv-flush-started") {
                    let _ = tx.send(());
                    return;
                }
            }
        });
        let told = rx.recv_timeout(Duration::from_secs(180)).is_ok();
        let _ = child.kill();
        let _ = child.wait();
        assert!(told, "the guest did not start a flush");
        let (mounted, have) = check_files(&root, 4);
        assert!(
            mounted,
            "guest file system did not mount after a kill during flush"
        );
        println!("repeat={repeat} kill_during_flush mounted=yes survived={have:?}");
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// Mount only: the guest flush that mount performs must succeed under the default filter.
#[test]
fn guest_flush_mounts() {
    if std::env::var_os("HV_KVM_SURVIVE").is_none() {
        return;
    }
    if std::env::var_os("HV_GUEST_CHILD").is_some() || std::env::var_os("HV_FLUSH_CHILD").is_some()
    {
        return;
    }
    assert!(KvmMachine::available(), "kvm.absent");
    let root = std::env::temp_dir().join(format!("hv-guest-mount-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let m = boot_guest(&root, &root.join("disk"), "console=ttyS0 hv=check hvn=1");
    let mounted = m.wait_console(b"HV-MOUNTED", Duration::from_secs(90));
    println!("guest_flush_mount={}", if mounted { "ok" } else { "fail" });
    if !mounted {
        eprintln!("{}", String::from_utf8_lossy(&m.console_tail()));
    }
    assert!(mounted, "guest flush during mount failed");
    drop(m);
    let _ = std::fs::remove_dir_all(&root);
}
