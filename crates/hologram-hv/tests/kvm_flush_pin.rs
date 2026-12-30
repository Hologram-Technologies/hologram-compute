//! Guest mount flush on the desktop pin, which imports an agent and modules rather than an initrd.
//! The pin boot waits for its agent, so the check watches the console from a child process.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::PathBuf;
use std::time::Duration;

use hologram_hv::kvm::{import, KvmMachine};
use hologram_hv::Config;

fn boot_pin() {
    let root = std::env::temp_dir().join(format!("hv-pin-mount-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("store")).unwrap();
    std::fs::create_dir_all(root.join("disk")).unwrap();
    let vmlinuz = PathBuf::from(std::env::var_os("HV_GUEST_VMLINUZ").unwrap());
    let agent = PathBuf::from(std::env::var_os("HV_GUEST_INIT").unwrap());
    let modules = PathBuf::from(std::env::var_os("HV_GUEST_MODULES").unwrap());
    let disk = PathBuf::from(std::env::var_os("HV_GUEST_DISK").unwrap());
    let (_k, base) = import(&root.join("store"), &vmlinuz, &agent, &modules, &disk)
        .unwrap_or_else(|e| panic!("import: {e}"));
    let cfg = Config {
        mem_mib: 512,
        vcpus: 1,
        store: root.join("store"),
        scratch: root.join("scratch"),
        disk_dir: Some(root.join("disk")),
        echo_console: true,
        ..Config::default()
    };
    let _ = KvmMachine::boot(cfg, &base);
}

#[test]
fn guest_flush_mounts() {
    if std::env::var_os("HV_KVM_FLUSH").is_none() {
        return;
    }
    if std::env::var_os("HV_PIN_CHILD").is_some() {
        boot_pin();
        return;
    }
    assert!(KvmMachine::available(), "kvm.absent");
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "guest_flush_mounts",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("HV_PIN_CHILD", "1")
        .env("HV_KVM_FLUSH", "1")
        .env(
            "HV_GUEST_VMLINUZ",
            std::env::var_os("HV_GUEST_VMLINUZ").unwrap(),
        )
        .env("HV_GUEST_INIT", std::env::var_os("HV_GUEST_INIT").unwrap())
        .env(
            "HV_GUEST_MODULES",
            std::env::var_os("HV_GUEST_MODULES").unwrap(),
        )
        .env("HV_GUEST_DISK", std::env::var_os("HV_GUEST_DISK").unwrap())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut seen = String::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(90);
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let tx2 = tx.clone();
        scope.spawn(move || {
            use std::io::Read;
            let mut buf = [0u8; 4096];
            while let Ok(n) = stdout.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let _ = tx.send(String::from_utf8_lossy(&buf[..n]).into_owned());
            }
        });
        scope.spawn(move || {
            use std::io::Read;
            let mut buf = [0u8; 4096];
            while let Ok(n) = stderr.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let _ = tx2.send(String::from_utf8_lossy(&buf[..n]).into_owned());
            }
        });
        while std::time::Instant::now() < deadline {
            if let Ok(chunk) = rx.recv_timeout(Duration::from_millis(200)) {
                print!("{chunk}");
                seen.push_str(&chunk);
                if seen.contains("HV-MOUNTED") || seen.contains("HV-MOUNT-FAIL") {
                    let _ = child.kill();
                    break;
                }
            }
        }
    });
    let _ = child.kill();
    let _ = child.wait();
    let result = if seen.contains("HV-MOUNTED") {
        "ok"
    } else if seen.contains("HV-MOUNT-FAIL") {
        "fail"
    } else {
        "no-answer"
    };
    println!("guest_flush_mount={result}");
    assert_ne!(
        result, "no-answer",
        "the guest did not report a mount result"
    );
}
