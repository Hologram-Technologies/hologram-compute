//! `hv`: import the pinned machine into a κ store, boot it, and measure it.
//!
//! ```text
//! hv import --store DIR --vmlinuz F --agent F --modules DIR --disk F
//! hv bench  --store DIR --base K [--mem MiB] [--cpus N] [--echo]
//! hv wake   --store DIR --snapshot K --disk F [--echo]
//! ```
//!
//! `bench` boots cold, logs in on the console as the QEMU baseline does, runs the baseline's
//! workload through the agent, and sleeps; `wake` wakes the snapshot, runs the workload again
//! and sleeps again. Each prints `key value` lines.

use std::collections::HashMap;

fn args() -> (String, HashMap<String, String>) {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().unwrap_or_default();
    let mut m = HashMap::new();
    let mut key: Option<String> = None;
    for a in it {
        if let Some(k) = a.strip_prefix("--") {
            if let Some(prev) = key.take() {
                m.insert(prev, "1".into());
            }
            key = Some(k.to_string());
        } else if let Some(k) = key.take() {
            m.insert(k, a);
        }
    }
    if let Some(k) = key {
        m.insert(k, "1".into());
    }
    (cmd, m)
}

/// The QEMU baseline's workload (`kvmbench.py`), unchanged.
pub const WORKLOAD: &str = "TIMEFORMAT=%R; for i in 1 2; do time (perl -e 'my @p; N: for my $n (2..30000) { for my $q (@p) { last if $q*$q > $n; next N if $n % $q == 0 } push @p, $n }'; \
gzip -c /usr/bin/perl >/dev/null; find /usr/share -xdev | wc -l >/dev/null); done; echo BENCH-DONE; nproc; \
TIMEFORMAT=%R; time (head -c 16777216 /dev/zero | sha256sum >/dev/null); time (dd if=/dev/zero of=/root/w bs=1M count=256 conv=fsync status=none; rm -f /root/w); echo ALL-$((40+2))-DONE\n";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() {
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use hologram_hv::kvm::{import, load_base, KvmMachine};
    use hologram_hv::Config;
    use hologram_space::KappaLabel71;

    let (cmd, a) = args();
    let get = |k: &str| {
        a.get(k)
            .cloned()
            .unwrap_or_else(|| panic!("--{k} is required"))
    };
    let label = |s: String| KappaLabel71::from_bytes(s.as_bytes()).expect("a blake3:<hex> label");
    let cfg = || Config {
        mem_mib: a.get("mem").map_or(2048, |v| v.parse().expect("--mem")),
        vcpus: a.get("cpus").map_or(4, |v| v.parse().expect("--cpus")),
        store: PathBuf::from(get("store")),
        scratch: a
            .get("scratch")
            .map_or_else(std::env::temp_dir, PathBuf::from),
        allow: a
            .get("allow")
            .map(|v| v.split(',').map(str::to_string).collect())
            .unwrap_or_default(),
        echo_console: a.contains_key("echo"),
        listeners: hologram_hv::machine::Listeners::default(),
    };
    let fail = |e: hologram_hv::MachineError| -> ! {
        eprintln!("hv: {e}");
        std::process::exit(1)
    };
    let workload = |m: &mut KvmMachine| {
        if let Ok(mut w) = m.workspace().lock() {
            w.write_path("bench.sh", WORKLOAD.as_bytes());
        }
        let t = Instant::now();
        let o = m
            .run_cmd("bash /workspace/bench.sh", "", Duration::from_secs(600))
            .unwrap_or_else(|e| fail(e));
        println!("workload_wall_s {:.3}", t.elapsed().as_secs_f64());
        // `time` writes to standard error.
        let text = String::from_utf8_lossy(&[o.stdout.as_slice(), o.stderr.as_slice()].concat())
            .into_owned();
        let times: Vec<&str> = text
            .lines()
            .filter(|l| l.contains('.') && l.parse::<f64>().is_ok())
            .collect();
        if times.len() >= 4 {
            println!(
                "workload_first_s {}\nworkload_again_s {}\nsha256_16mb_s {}\ndd_256mb_fsync_s {}",
                times[0], times[1], times[2], times[3]
            );
        }
        println!("workload_ok {}", text.contains("ALL-42-DONE"));
    };
    let report_rss = |m: &KvmMachine| {
        if let Some((mon, guest)) = m.monitor_rss() {
            println!("monitor_rss_bytes {mon}\nguest_resident_bytes {guest}");
        }
    };
    match cmd.as_str() {
        "import" => {
            let (k, base) = import(
                &PathBuf::from(get("store")),
                &PathBuf::from(get("vmlinuz")),
                &PathBuf::from(get("agent")),
                &PathBuf::from(get("modules")),
                &PathBuf::from(get("disk")),
            )
            .unwrap_or_else(|e| fail(e));
            println!(
                "base {}\nkernel {}\ninitrd {}\ndisk {}",
                k.as_str(),
                base.kernel.as_str(),
                base.initrd.as_str(),
                base.disk.as_str()
            );
        }
        "bench" => {
            let cfg = cfg();
            let base = load_base(&cfg.store, &label(get("base"))).unwrap_or_else(|e| fail(e));
            let t0 = Instant::now();
            let mut m = KvmMachine::boot(cfg, &base).unwrap_or_else(|e| fail(e));
            println!("cold_agent_ready_s {:.3}", m.ready_after.as_secs_f64());
            let login = m.wait_console(b"login: ", Duration::from_secs(60));
            println!(
                "cold_login_prompt_s {:.3} {login}",
                t0.elapsed().as_secs_f64()
            );
            m.clear_console();
            m.type_bytes(b"root\n");
            let shell = m.wait_console(b"# ", Duration::from_secs(20));
            println!("cold_shell_s {:.3} {shell}", t0.elapsed().as_secs_f64());
            workload(&mut m);
            report_rss(&m);
            let read = m.read_stats();
            println!("base_disk_bytes_read {}", read.base_bytes_read);
            let t = Instant::now();
            let (snap, s) = m.sleep_now().unwrap_or_else(|e| fail(e));
            println!("sleep_s {:.3}", t.elapsed().as_secs_f64());
            println!("snapshot {}\npages_named {}\npages_hashed {}\nblocks_hashed {}\nsleep_bytes_written {}\nmanifest_bytes {}", snap.as_str(), s.pages_named, s.pages_hashed, s.blocks_hashed, s.bytes_written, s.manifest_bytes);
        }
        "wake" => {
            let cfg = cfg();
            let t0 = Instant::now();
            let mut m = KvmMachine::wake(cfg, &label(get("snapshot")), &PathBuf::from(get("disk")))
                .unwrap_or_else(|e| fail(e));
            println!("wake_agent_ready_s {:.3}", m.ready_after.as_secs_f64());
            let r = m.read_stats();
            println!(
                "wake_bytes_read_at_ready {}\nwake_pages_fetched_at_ready {}",
                r.bytes_read, r.pages_fetched
            );
            m.clear_console();
            m.type_bytes(b"\n");
            let shell = m.wait_console(b"# ", Duration::from_secs(20));
            println!("wake_shell_s {:.3} {shell}", t0.elapsed().as_secs_f64());
            if a.contains_key("workload") {
                workload(&mut m);
            }
            report_rss(&m);
            let r = m.read_stats();
            println!(
                "bytes_read_since_wake {}\npages_fetched_since_wake {}",
                r.bytes_read, r.pages_fetched
            );
            let t = Instant::now();
            let (snap, s) = m.sleep_now().unwrap_or_else(|e| fail(e));
            println!("sleep_s {:.3}", t.elapsed().as_secs_f64());
            println!("snapshot {}\npages_named {}\npages_hashed {}\nblocks_hashed {}\nsleep_bytes_written {}\nmanifest_bytes {}", snap.as_str(), s.pages_named, s.pages_hashed, s.blocks_hashed, s.bytes_written, s.manifest_bytes);
        }
        "api" => {
            // The plugin's commands through the handle, each answer checked.
            use hologram_hv::kvm::native::NativeMachine;
            use hologram_hv::{Machine, Window};
            let cfg = cfg();
            let base = load_base(&cfg.store, &label(get("base"))).unwrap_or_else(|e| fail(e));
            let heard = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let mut m = NativeMachine::new(cfg, base);
            let h = heard.clone();
            let id = m
                .listen(
                    Window::Own,
                    Box::new(move |b| {
                        h.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    }),
                )
                .unwrap_or_else(|e| fail(e));
            let check = |what: &str, ok: bool| {
                println!("{what} {}", if ok { "ok" } else { "FAILED" });
                if !ok {
                    std::process::exit(1);
                }
            };
            m.write_file(Window::Own, "note.txt", b"written while asleep")
                .unwrap_or_else(|e| fail(e));
            check(
                "asleep_write",
                m.state() == hologram_hv::policy::State::Asleep,
            );
            let t = Instant::now();
            let o = m
                .run(
                    Window::Own,
                    "cat /workspace/note.txt; pwd; echo err >&2",
                    "/tmp",
                    Duration::from_secs(60),
                )
                .unwrap_or_else(|e| fail(e));
            println!("run_woke_then_answered_s {:.3}", t.elapsed().as_secs_f64());
            check(
                "run_wakes_first",
                m.state() == hologram_hv::policy::State::Awake,
            );
            check(
                "file_written_asleep_seen_by_guest",
                String::from_utf8_lossy(&o.stdout).starts_with("written while asleep"),
            );
            check("cwd", String::from_utf8_lossy(&o.stdout).contains("/tmp"));
            check("stderr_apart", o.stderr == b"err\n" && o.exit_code == 0);
            let e = m.run(Window::Other, "true", "", Duration::from_secs(5));
            check(
                "other_window_refused",
                matches!(&e, Err(x) if x.code() == "machine.grant"),
            );
            m.run(
                Window::Own,
                "echo from-guest > /workspace/out.txt",
                "",
                Duration::from_secs(30),
            )
            .unwrap_or_else(|e| fail(e));
            let slept = m.sleep(Window::Own).unwrap_or_else(|e| fail(e));
            println!("label {}", slept.label.as_str());
            let f = m
                .read_file(Window::Own, "out.txt")
                .unwrap_or_else(|e| fail(e));
            check(
                "asleep_read_of_guest_file",
                f.as_deref() == Some(&b"from-guest\n"[..])
                    && m.state() == hologram_hv::policy::State::Asleep,
            );
            println!("sleep_ms {}", slept.ms);
            let names: Vec<String> = m
                .list_files(Window::Own, "")
                .unwrap_or_else(|e| fail(e))
                .unwrap_or_default()
                .into_iter()
                .map(|e| e.name)
                .collect();
            check(
                "asleep_list",
                names.iter().any(|n| n == "out.txt") && names.iter().any(|n| n == "note.txt"),
            );
            check(
                "asleep_remove",
                m.remove_file(Window::Own, "note.txt")
                    .unwrap_or_else(|e| fail(e)),
            );
            check(
                "asleep_read_missing_is_none",
                m.read_file(Window::Own, "note.txt")
                    .unwrap_or_else(|e| fail(e))
                    .is_none(),
            );
            let w = m.wake(Window::Own, None).unwrap_or_else(|e| fail(e));
            println!("wake_restored {} wake_ms {}", w.restored, w.ms);
            let o = m
                .run(
                    Window::Own,
                    "cat /workspace/out.txt",
                    "",
                    Duration::from_secs(30),
                )
                .unwrap_or_else(|e| fail(e));
            check("workspace_survives_sleep", o.stdout == b"from-guest\n");
            let o = m
                .run(
                    Window::Own,
                    "test -e /workspace/note.txt; echo $?",
                    "",
                    Duration::from_secs(30),
                )
                .unwrap_or_else(|e| fail(e));
            check("asleep_remove_seen_by_guest", o.stdout == b"1\n");
            check(
                "console_heard",
                heard.load(std::sync::atomic::Ordering::Relaxed) > 0,
            );
            m.unlisten(id);
            m.stop(Window::Own).unwrap_or_else(|e| fail(e));
            check(
                "stopped_asleep",
                m.state() == hologram_hv::policy::State::Asleep,
            );
        }
        "run" => {
            let cfg = cfg();
            let mut m = KvmMachine::wake(cfg, &label(get("snapshot")), &PathBuf::from(get("disk")))
                .unwrap_or_else(|e| fail(e));
            let o = m
                .run_cmd(&get("cmd"), "", Duration::from_secs(600))
                .unwrap_or_else(|e| fail(e));
            print!("{}", String::from_utf8_lossy(&o.stdout));
            eprint!("{}", String::from_utf8_lossy(&o.stderr));
            m.power_off();
            std::process::exit(o.exit_code);
        }
        _ => {
            eprintln!("usage: hv import|bench|wake|run (see the source's header)");
            std::process::exit(2);
        }
    }
}

/// `hv whp --vmlinuz F --initrd F [--mem MiB] [--exits N]`: boot the kernel on the Windows
/// Hypervisor Platform and print its console (see `whp.rs` for how far that goes today).
#[cfg(windows)]
fn main() {
    let (cmd, a) = args();
    let _ = WORKLOAD;
    if cmd != "whp" {
        eprintln!("usage: hv whp --vmlinuz F --initrd F [--mem MiB] [--exits N]");
        std::process::exit(2);
    }
    let get = |k: &str| {
        a.get(k)
            .cloned()
            .unwrap_or_else(|| panic!("--{k} is required"))
    };
    let bz = std::fs::read(get("vmlinuz")).expect("vmlinuz");
    let elf = hologram_hv::boot::vmlinux_from_bzimage(&bz).expect("a bzImage");
    let initrd = std::fs::read(get("initrd")).expect("initrd");
    let mem = a.get("mem").map_or(512, |v| v.parse().expect("--mem")) << 20;
    let exits = a
        .get("exits")
        .map_or(2_000_000, |v| v.parse().expect("--exits"));
    let t0 = std::time::Instant::now();
    let mut m = match hologram_hv::whp::WhpMachine::new(mem, &elf, &initrd) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("hv: {e}");
            std::process::exit(1);
        }
    };
    let out = m.run(exits).unwrap_or_else(|e| {
        eprintln!("hv: {e}");
        m.console()
    });
    print!("{}", String::from_utf8_lossy(&out));
    eprintln!(
        "
hv: {} console bytes in {:.3} s",
        out.len(),
        t0.elapsed().as_secs_f64()
    );
}

#[cfg(not(any(windows, all(target_os = "linux", target_arch = "x86_64"))))]
fn main() {
    let _ = (args(), WORKLOAD);
    eprintln!("hv: the KVM backend runs on Linux x86-64 and WHP on Windows; on macOS this crate is a library");
    std::process::exit(2);
}
