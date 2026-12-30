//! A real Linux guest: sync numbered files, kill the host, restart, compare bytes.
//!
//! Runs only when `HV_KVM_FLUSH` is set and `/dev/kvm` opens. Elsewhere it checks nothing.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::{Path, PathBuf};
use std::time::Duration;

use hologram_hv::kvm::{import_own, load_base, KvmMachine};
use hologram_hv::Config;

fn paths() -> Option<(PathBuf, PathBuf, PathBuf)> {
    Some((
        PathBuf::from(std::env::var_os("HV_GUEST_VMLINUZ")?),
        PathBuf::from(std::env::var_os("HV_GUEST_INITRD")?),
        PathBuf::from(std::env::var_os("HV_GUEST_DISK")?),
    ))
}

fn boot(root: &Path, line: &str) -> KvmMachine {
    let (vmlinuz, initrd, disk) = paths().expect("guest files");
    std::fs::create_dir_all(root.join("store")).unwrap();
    std::fs::create_dir_all(root.join("scratch")).unwrap();
    std::fs::create_dir_all(root.join("disk")).unwrap();
    let (k, _) = import_own(&root.join("store"), &vmlinuz, &initrd, line, &disk)
        .unwrap_or_else(|e| panic!("import: {e}"));
    let mut base = load_base(&root.join("store"), &k).unwrap_or_else(|e| panic!("load: {e}"));
    base.disk_path = disk;
    let cfg = Config {
        mem_mib: 512,
        vcpus: 1,
        store: root.join("store"),
        scratch: root.join("scratch"),
        disk_dir: Some(root.join("disk")),
        helper: false,
        echo_console: true,
        ..Config::default()
    };
    KvmMachine::boot(cfg, &base).unwrap_or_else(|e| panic!("boot: {e}"))
}

#[test]
fn child_writes_and_syncs() {
    if std::env::var_os("HV_FLUSH_CHILD").is_none() {
        return;
    }
    let root = PathBuf::from(std::env::var_os("HV_GUEST_ROOT").unwrap());
    let n: usize = std::env::var("HV_KILL_AFTER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let m = boot(&root, &format!("console=ttyS0 hv=write hvn={n} hvsync=1"));
    assert!(m.wait_console(b"HV-READY", Duration::from_secs(90)));
    println!("hv-child-ready");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    std::thread::sleep(Duration::from_secs(120));
    drop(m);
}

fn check(root: &Path, n: usize) -> Vec<usize> {
    let m = boot(root, "console=ttyS0 hv=check hvn=16");
    assert!(
        m.wait_console(b"HV-MOUNTED", Duration::from_secs(90)),
        "guest filesystem did not mount"
    );
    assert!(m.wait_console(b"HV-CHECK-DONE", Duration::from_secs(60)));
    let console = String::from_utf8_lossy(&m.console_tail()).replace('\r', "");
    (1..=n)
        .filter(|i| console.contains(&format!("HV-HAVE {i} record-{i}")))
        .collect()
}

#[test]
fn synced_guest_files_survive_sigkill() {
    if std::env::var_os("HV_KVM_FLUSH").is_none() {
        eprintln!("not run: set HV_KVM_FLUSH and the guest files");
        return;
    }
    assert!(KvmMachine::available(), "kvm.absent: /dev/kvm did not open");
    let repeats = 3usize;
    for repeat in 1..=repeats {
        let n = 3usize;
        let root = std::env::temp_dir().join(format!("hv-flush-{}-{repeat}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "child_writes_and_syncs",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("HV_FLUSH_CHILD", "1")
            .env("HV_GUEST_ROOT", &root)
            .env("HV_KILL_AFTER", n.to_string())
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
                if l.contains("hv-child-ready") {
                    let _ = tx.send(());
                    return;
                }
            }
        });
        let told = rx.recv_timeout(Duration::from_secs(180)).is_ok();
        let _ = child.kill();
        let _ = child.wait();
        assert!(told, "the guest did not finish its synced writes");
        let have = check(&root, n);
        println!("repeat={repeat} survived={have:?}");
        assert_eq!(
            have,
            (1..=n).collect::<Vec<_>>(),
            "synced bytes did not survive"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// Write without sync, wait, kill, restart, count files whose bytes match.
#[test]
fn unsynced_guest_files_after_a_wait() {
    if std::env::var_os("HV_KVM_WAIT").is_none() {
        return;
    }
    if std::env::var_os("HV_FLUSH_CHILD").is_some() || std::env::var_os("HV_WAIT_CHILD").is_some() {
        return;
    }
    assert!(KvmMachine::available(), "kvm.absent");
    let waits = [0u64, 2, 6, 15, 40];
    let repeats = 5usize;
    for wait_s in waits {
        for repeat in 1..=repeats {
            let n = 3usize;
            let root = std::env::temp_dir()
                .join(format!("hv-wait-{}-{wait_s}-{repeat}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "child_writes_without_sync",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("HV_WAIT_CHILD", "1")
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
                for l in std::io::BufRead::lines(std::io::BufReader::new(out)).map_while(Result::ok)
                {
                    if l.contains("hv-child-ready") {
                        let _ = tx.send(());
                        return;
                    }
                }
            });
            let told = rx.recv_timeout(Duration::from_secs(180)).is_ok();
            if told && wait_s > 0 {
                std::thread::sleep(Duration::from_secs(wait_s));
            }
            let _ = child.kill();
            let _ = child.wait();
            assert!(told, "the guest did not finish its unsynced writes");
            let have = check(&root, n);
            println!(
                "wait_s={wait_s} repeat={repeat} survived={} lost={}",
                have.len(),
                n - have.len()
            );
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}

#[test]
fn child_writes_without_sync() {
    if std::env::var_os("HV_WAIT_CHILD").is_none() {
        return;
    }
    let root = PathBuf::from(std::env::var_os("HV_GUEST_ROOT").unwrap());
    let m = boot(&root, "console=ttyS0 hv=write hvn=3 hvsync=0");
    assert!(m.wait_console(b"HV-READY", Duration::from_secs(90)));
    println!("hv-child-ready");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    std::thread::sleep(Duration::from_secs(180));
    drop(m);
}

/// Mount only, used to see whether an unfixed tree can save a guest flush.
#[test]
fn guest_flush_mounts() {
    if std::env::var_os("HV_KVM_FLUSH").is_none() {
        return;
    }
    if std::env::var_os("HV_FLUSH_CHILD").is_some() {
        return;
    }
    assert!(KvmMachine::available(), "kvm.absent");
    let root = std::env::temp_dir().join(format!("hv-flush-mount-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let m = boot(&root, "console=ttyS0 hv=check hvn=1");
    let mounted = m.wait_console(b"HV-MOUNTED", Duration::from_secs(90));
    let failed = String::from_utf8_lossy(&m.console_tail()).contains("HV-MOUNT-FAIL");
    println!(
        "guest_flush_mount={}",
        if mounted {
            "ok"
        } else if failed {
            "fail"
        } else {
            "no-answer"
        }
    );
    drop(m);
    let _ = std::fs::remove_dir_all(&root);
    assert!(
        mounted || failed,
        "the guest neither mounted nor reported a failed mount"
    );
}
