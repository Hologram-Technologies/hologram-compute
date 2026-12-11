//! The whole machine on Windows: boot the pinned Linux, run a command, sleep, wake by name.
//!
//! It needs the pinned files in a store, which no CI runner has, so it runs where
//! `HV_STORE` (the store directory), `HV_BASE` (the base's name, from `hv import`) and
//! `HV_DISK` (the base disk image) are set; elsewhere it says so and checks nothing.
#![cfg(windows)]

use std::path::PathBuf;
use std::time::Duration;

use hologram_hv::whp::{load_base, WhpMachine};
use hologram_hv::Config;
use hologram_space::KappaLabel71;

#[test]
fn linux_boots_sleeps_and_wakes() {
    let (Ok(store), Ok(base), Ok(disk)) = (
        std::env::var("HV_STORE"),
        std::env::var("HV_BASE"),
        std::env::var("HV_DISK"),
    ) else {
        eprintln!("not run: set HV_STORE, HV_BASE and HV_DISK to a store with the pinned machine");
        return;
    };
    assert!(
        WhpMachine::available(),
        "whp.absent: the Windows Hypervisor Platform is not present"
    );
    let cfg = Config {
        mem_mib: 1024,
        vcpus: 4,
        store: PathBuf::from(store),
        ..Config::default()
    };
    let label = KappaLabel71::from_bytes(base.as_bytes()).expect("a blake3:<hex> label");
    let base = load_base(&cfg.store, &label).expect("base");
    let limit = Duration::from_secs(60);

    let mut m = WhpMachine::boot(cfg.clone(), &base).expect("boot");
    let o = m.run_cmd("uname -s; nproc", "", limit).expect("run");
    assert_eq!(o.stdout, b"Linux\n4\n");
    m.run_cmd("echo kept > /root/kept; sync", "", limit)
        .expect("write");
    let (snapshot, stats) = m.sleep_now().expect("sleep");
    assert!(stats.pages_named > 0);
    drop(m);

    let mut m = WhpMachine::wake(cfg, &snapshot, &PathBuf::from(disk)).expect("wake");
    let o = m.run_cmd("cat /root/kept; nproc", "", limit).expect("run");
    assert_eq!(o.stdout, b"kept\n4\n");
    m.power_off();
}
