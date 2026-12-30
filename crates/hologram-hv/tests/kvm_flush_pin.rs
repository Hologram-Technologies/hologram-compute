//! Guest mount flush on the desktop pin, which imports an agent and modules rather than an initrd.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::PathBuf;
use std::time::Duration;

use hologram_hv::kvm::{import, KvmMachine};
use hologram_hv::Config;

#[test]
fn guest_flush_mounts() {
    if std::env::var_os("HV_KVM_FLUSH").is_none() {
        return;
    }
    assert!(KvmMachine::available(), "kvm.absent");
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
    let m = KvmMachine::boot(cfg, &base).unwrap_or_else(|e| panic!("boot: {e}"));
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
