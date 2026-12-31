//! `hv`: import the pinned machine into a κ store, boot it, and measure it.
//!
//! ```text
//! hv import --store DIR --vmlinuz F --agent F --modules DIR --disk F
//! hv import --store DIR --vmlinuz F --initrd F --line TEXT --disk F
//! hv bench  --store DIR --base K [--mem MiB] [--cpus N] [--echo]
//! hv own    --store DIR --base K --disk F --disk-dir DIR [--mem MiB] [--cpus N] [--echo]
//!           [--lost K]
//! hv wake   --store DIR --snapshot K --disk F [--echo]
//! hv run    --store DIR --snapshot K --disk F --cmd CMD [--sleep]
//! hv screen --store DIR (--base K | --snapshot K --disk F) --screen WxH [--setup CMD]
//!           [--png PREFIX] [--measure SECONDS] [--app CMD] [--forward PORT [--ssh KEYFILE]]
//!           [--resize WxH] [--sleep]
//! ```
//!
//! `screen` gives the machine a screen, a keyboard and a pointer, waits for the guest's desktop,
//! saves it as a PNG, and measures what looking at it costs while it idles, while keys are
//! typed, while the pointer moves and while a window is dragged (see `mod screen`).
//! `--serve PORT` then shows the screen in a browser on this computer (`http://127.0.0.1:PORT/`),
//! with its keys and pointer: a tool for a person to try the machine, not the app.
//!
//! `bench` boots cold, logs in on the console as the QEMU baseline does, runs the baseline's
//! workload through the agent, and sleeps; `wake` wakes the snapshot, runs the workload again
//! and sleeps again. Each prints `key value` lines.
//!
//! `own` starts a system from its own files, with a new disk folder of its own: it answers Debian's first questions on
//! the console, logs in, writes a file, sleeps, wakes, and checks that the file and the shell's own words are there.
//! With `--lost K` it goes on in that folder, where the last sleep K was damaged before: it is refused as lost, the
//! system starts without it, writes, turns itself off, and opens from its disk again, also as after an app's restart.
//!
//! `run` wakes the snapshot, runs one command through the agent, prints what it wrote and exits
//! with its code. The machine is then powered off and nothing is kept; with `--sleep` it sleeps
//! instead and its new snapshot is printed, so what the command started is running at the next wake.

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

#[cfg(any(windows, all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    #[cfg(not(windows))]
    use hologram_hv::kvm::{import, import_own, load_base, KvmMachine as Vm};
    use hologram_hv::machine::Engine as _;
    #[cfg(windows)]
    use hologram_hv::whp::{import, import_own, load_base, WhpMachine as Vm};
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
        disk_dir: a.get("disk-dir").map(PathBuf::from),
        last_sleep: None,
        image: None,
        helper: !a.contains_key("no-helper"),
        passed_over: false,
        allow: a
            .get("allow")
            .map(|v| v.split(',').map(str::to_string).collect())
            .unwrap_or_default(),
        echo_console: a.contains_key("echo"),
        listeners: hologram_hv::machine::Listeners::default(),
        display: a.get("screen").map(|v| {
            let (w, h) = v.split_once('x').expect("--screen WxH");
            (w.parse().expect("--screen"), h.parse().expect("--screen"))
        }),
        #[cfg(feature = "gpu3d")]
        gpu: a.contains_key("gpu"),
    };
    let fail = |e: hologram_hv::MachineError| -> ! {
        eprintln!("hv: {e}");
        std::process::exit(1)
    };
    let workload = |m: &mut Vm| {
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
    let report_rss = |m: &Vm| {
        if let Some((mon, guest)) = m.monitor_rss() {
            println!("monitor_rss_bytes {mon}\nguest_resident_bytes {guest}");
        }
    };
    match cmd.as_str() {
        "import" => {
            let path = |k: &str| PathBuf::from(get(k));
            let (store, vmlinuz, disk) = (path("store"), path("vmlinuz"), path("disk"));
            // A system's own first files, or ours: parts of both ways together are refused.
            let own = a.contains_key("initrd") || a.contains_key("line");
            if own && (a.contains_key("agent") || a.contains_key("modules")) {
                eprintln!("hv: give --initrd and --line, or --agent and --modules, not both");
                std::process::exit(2)
            }
            let imported = if own {
                import_own(&store, &vmlinuz, &path("initrd"), &get("line"), &disk)
            } else {
                import(&store, &vmlinuz, &path("agent"), &path("modules"), &disk)
            };
            let (k, base) = imported.unwrap_or_else(|e| fail(e));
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
            let mut m = Vm::boot(cfg, &base).unwrap_or_else(|e| fail(e));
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
            let mut m = Vm::wake(cfg, &label(get("snapshot")), &PathBuf::from(get("disk")))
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
        "own" => {
            type NativeMachine = hologram_hv::native::NativeMachine<Vm>;
            use hologram_hv::policy::State;
            use hologram_hv::{Machine, Window};
            let mut cfg = cfg();
            let mut base = load_base(&cfg.store, &label(get("base"))).unwrap_or_else(|e| fail(e));
            // The record of such a system doesn't say where its disk is on this computer.
            base.disk_path = PathBuf::from(get("disk"));
            cfg.disk_dir = Some(PathBuf::from(get("disk-dir")));
            cfg.image = Some(base.disk);
            let mut m = NativeMachine::new(cfg.clone(), base.clone());
            let check = |what: &str, ok: bool| {
                println!("\n{what} {}", if ok { "ok" } else { "FAILED" });
                if !ok {
                    std::process::exit(1);
                }
            };
            // Wait for `text` on the console, then type.
            let say = |m: &NativeMachine, text: &str, limit: u64, typed: &str| {
                let vm = m.running().expect("a running machine");
                let seen = vm.wait_console(text.as_bytes(), Duration::from_secs(limit));
                check(&format!("console_says {text:?}"), seen);
                std::thread::sleep(Duration::from_millis(300));
                vm.clear_console();
                vm.type_bytes(typed.as_bytes());
            };
            // As a person: log in, ask for the files, do one thing more.
            let log_in = |m: &NativeMachine, files: &str, then: &str| {
                say(m, "login: ", 120, "root\n");
                say(m, "Password: ", 20, "trial\n");
                say(
                    m,
                    "# ",
                    30,
                    "cat /root/kept /root/after; echo end-$((40+2))\n",
                );
                let vm = m.running().expect("a running machine");
                check(
                    "files_listed",
                    vm.wait_console(b"end-42", Duration::from_secs(30)),
                );
                let seen = String::from_utf8_lossy(&vm.console_tail()).replace('\r', "");
                check(&format!("files {files:?}"), seen.contains(files));
                say(m, "# ", 30, then);
            };
            // Linux turns itself off; nothing sleeps.
            let wait_off = |m: &NativeMachine| {
                let t = Instant::now();
                let off = |m: &NativeMachine| m.running().and_then(|vm| vm.halted());
                while off(m).is_none() && t.elapsed() < Duration::from_secs(120) {
                    std::thread::sleep(Duration::from_millis(50));
                }
                check("turned_itself_off", off(m).as_deref() == Some("poweroff"));
                check("asleep_after_off", m.state() == State::Asleep);
            };
            if let Some(k) = a.get("lost") {
                let lost = label(k.clone());
                let mut m = NativeMachine::from_snapshot(cfg.clone(), base.clone(), lost);
                let refused = m.wake(Window::Own, None);
                check(
                    "refused_as_lost",
                    matches!(&refused, Err(e) if e.code() == "sleep.lost"),
                );
                let woke = m
                    .start_without_sleep(Window::Own)
                    .unwrap_or_else(|e| fail(e));
                check(
                    "started_without_it",
                    !woke.restored && m.state() == State::Running,
                );
                let after = "echo after-$((40+2)) > /root/after; sync; poweroff\n";
                log_in(&m, "file-42\n", after);
                wait_off(&m);
                check("disk_is_the_way_in", m.passed_over());
                // Twice: the first opening may not make the engine forget it.
                for n in 1..=2 {
                    let woke = m.wake(Window::Own, None).unwrap_or_else(|e| fail(e));
                    check(&format!("opened_from_disk_{n}"), !woke.restored);
                    log_in(&m, "file-42\nafter-42\n", "poweroff\n");
                    wait_off(&m);
                    check("still_the_way_in", m.passed_over());
                }
                drop(m);
                // As after an app's restart: only what the app kept beside the lost sleep's name.
                let kept = Config {
                    passed_over: true,
                    ..cfg
                };
                let mut m = NativeMachine::from_snapshot(kept, base, lost);
                let woke = m.wake(Window::Own, None).unwrap_or_else(|e| fail(e));
                check("opened_after_restart", !woke.restored);
                log_in(&m, "file-42\nafter-42\n", "\n");
                let slept = m.sleep(Window::Own).unwrap_or_else(|e| fail(e));
                println!("snapshot {}", slept.label.as_str());
                check("a_new_sleep_ends_it", !m.passed_over());
                let woke = m.wake(Window::Own, None).unwrap_or_else(|e| fail(e));
                check("woken_from_the_new_sleep", woke.restored);
                m.sleep(Window::Own).unwrap_or_else(|e| fail(e));
                return;
            }
            let t0 = Instant::now();
            let woke = m.wake(Window::Own, None).unwrap_or_else(|e| fail(e));
            check("started_cold", !woke.restored);
            check("runs_without_a_helper", m.state() == State::Running);
            say(&m, "Press any key", 120, "\n");
            say(&m, "timezone name", 30, "\n");
            say(&m, "new root password", 30, "trial\n");
            say(&m, "password again", 30, "trial\n");
            say(&m, "login: ", 60, "root\n");
            println!("login_prompt_s {:.3}", t0.elapsed().as_secs_f64());
            say(&m, "Password: ", 20, "trial\n");
            // The sum is made by the shell: the typed line alone never shows it.
            say(
                &m,
                "# ",
                30,
                "KEPT=$((40+2)); echo file-$KEPT > /root/kept; sync; echo wrote-$KEPT\n",
            );
            say(&m, "wrote-42", 30, "\n");
            let run = m.run(Window::Own, "true", "", Duration::from_secs(5));
            check(
                "a_command_is_refused_by_name",
                matches!(&run, Err(e) if e.code() == "machine.helper"),
            );
            let slept = m.sleep(Window::Own).unwrap_or_else(|e| fail(e));
            check("asleep", m.state() == State::Asleep);
            println!("sleep_ms {}\nsnapshot {}", slept.ms, slept.label.as_str());
            let woke = m.wake(Window::Own, None).unwrap_or_else(|e| fail(e));
            check("woken", woke.restored && m.state() == State::Running);
            println!("wake_ms {}", woke.ms);
            m.running()
                .expect("a running machine")
                .type_bytes(b"echo same-shell-$KEPT; cat /root/kept; uname -r\n");
            say(&m, "same-shell-42", 30, "sha256sum /root/kept\n");
            say(&m, "/root/kept", 30, "cat /root/kept\n");
            say(&m, "file-42", 30, "\n");
            let slept = m.sleep(Window::Own).unwrap_or_else(|e| fail(e));
            println!("snapshot {}", slept.label.as_str());
            check("slept_again", m.state() == State::Asleep);
        }
        "api" => {
            // The plugin's commands through the handle, each answer checked.
            type NativeMachine = hologram_hv::native::NativeMachine<Vm>;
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
            let mut m = Vm::wake(cfg, &label(get("snapshot")), &PathBuf::from(get("disk")))
                .unwrap_or_else(|e| fail(e));
            let o = m
                .run_cmd(&get("cmd"), "", Duration::from_secs(600))
                .unwrap_or_else(|e| {
                    // No answer: the engine's own reason, `None` where the machine still runs.
                    std::thread::sleep(Duration::from_secs(2));
                    eprintln!("hv: the machine's own stop: {:?}", m.halted());
                    fail(e)
                });
            print!("{}", String::from_utf8_lossy(&o.stdout));
            eprint!("{}", String::from_utf8_lossy(&o.stderr));
            if a.contains_key("sleep") {
                // Keep what the command left running: the machine sleeps and its snapshot is named.
                let t = Instant::now();
                let (snap, s) = m.sleep_now().unwrap_or_else(|e| fail(e));
                println!("sleep_s {:.3}", t.elapsed().as_secs_f64());
                println!(
                    "snapshot {}\npages_named {}\npages_hashed {}\nblocks_hashed {}\nsleep_bytes_written {}",
                    snap.as_str(),
                    s.pages_named,
                    s.pages_hashed,
                    s.blocks_hashed,
                    s.bytes_written
                );
            } else {
                m.power_off();
            }
            std::process::exit(o.exit_code);
        }
        "screen" => {
            let cfg = cfg();
            let t0 = Instant::now();
            let mut m = match a.get("snapshot") {
                Some(k) => Vm::wake(cfg, &label(k.clone()), &PathBuf::from(get("disk"))),
                None => load_base(&cfg.store, &label(get("base"))).and_then(|mut base| {
                    // A system's own files: the record doesn't say where its disk is on this computer.
                    if let Some(disk) = a.get("disk") {
                        base.disk_path = PathBuf::from(disk);
                    }
                    Vm::boot(cfg, &base)
                }),
            }
            .unwrap_or_else(|e| fail(e));
            println!("agent_ready_s {:.3}", m.ready_after.as_secs_f64());
            screen::run(&mut m, &a, t0);
            report_rss(&m);
            if a.contains_key("sleep") {
                let t = Instant::now();
                let (snap, s) = m.sleep_now().unwrap_or_else(|e| fail(e));
                println!("sleep_s {:.3}", t.elapsed().as_secs_f64());
                println!(
                    "snapshot {}\npages_named {}\npages_hashed {}\nblocks_hashed {}\nsleep_bytes_written {}",
                    snap.as_str(),
                    s.pages_named,
                    s.pages_hashed,
                    s.blocks_hashed,
                    s.bytes_written
                );
            } else {
                m.power_off();
            }
        }
        _ => {
            eprintln!("usage: hv import|bench|own|wake|run|screen (see the source's header)");
            std::process::exit(2);
        }
    }
}

/// `hv screen`: the screen, the keyboard, the pointer and a forwarded port, exercised and timed.
#[cfg(any(windows, all(target_os = "linux", target_arch = "x86_64")))]
mod screen {
    use std::collections::HashMap;
    use std::f64::consts::TAU;
    use std::io::{Read, Write};
    use std::time::{Duration, Instant};

    #[cfg(not(windows))]
    use hologram_hv::kvm::KvmMachine as Vm;
    #[cfg(windows)]
    use hologram_hv::whp::WhpMachine as Vm;
    use hologram_hv::{Frame, Input};

    fn crc32(data: &[u8]) -> u32 {
        let table: Vec<u32> = (0..256u32)
            .map(|n| {
                (0..8).fold(n, |c, _| {
                    if c & 1 == 1 {
                        0xedb8_8320 ^ (c >> 1)
                    } else {
                        c >> 1
                    }
                })
            })
            .collect();
        !data.iter().fold(!0u32, |c, b| {
            table[((c ^ u32::from(*b)) & 0xff) as usize] ^ (c >> 8)
        })
    }

    /// An uncompressed PNG of B8G8R8X8 pixels (no dependency; a screenshot is proof, not a codec).
    fn png(w: u32, h: u32, bgrx: &[u8]) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
        for row in bgrx.chunks(w as usize * 4).take(h as usize) {
            raw.push(0);
            for p in row.chunks(4) {
                raw.extend_from_slice(&[p[2], p[1], p[0]]);
            }
        }
        let mut z = vec![0x78, 0x01];
        let mut blocks = raw.chunks(65535).peekable();
        while let Some(b) = blocks.next() {
            z.push(u8::from(blocks.peek().is_none()));
            z.extend_from_slice(&(b.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(b.len() as u16)).to_le_bytes());
            z.extend_from_slice(b);
        }
        let (mut s1, mut s2) = (1u32, 0u32);
        for chunk in raw.chunks(5552) {
            for b in chunk {
                s1 += u32::from(*b);
                s2 += s1;
            }
            s1 %= 65521;
            s2 %= 65521;
        }
        z.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |ty: &[u8; 4], data: &[u8]| {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let mut body = ty.to_vec();
            body.extend_from_slice(data);
            out.extend_from_slice(&body);
            out.extend_from_slice(&crc32(&body).to_be_bytes());
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        chunk(b"IHDR", &ihdr);
        chunk(b"IDAT", &z);
        chunk(b"IEND", &[]);
        out
    }

    /// The screen as a viewer would hold it: built only from the rectangles the looks returned.
    #[derive(Default)]
    struct Canvas {
        w: u32,
        h: u32,
        px: Vec<u8>,
    }

    impl Canvas {
        fn apply(&mut self, f: &Frame) {
            if f.width == 0 {
                return;
            }
            if (self.w, self.h) != (f.width, f.height) {
                (self.w, self.h) = (f.width, f.height);
                self.px = vec![0; f.width as usize * f.height as usize * 4];
            }
            let mut at = 0;
            for r in &f.rects {
                let row = r.w as usize * 4;
                for y in 0..r.h as usize {
                    let to = ((r.y as usize + y) * self.w as usize + r.x as usize) * 4;
                    self.px[to..to + row].copy_from_slice(&f.pixels[at..at + row]);
                    at += row;
                }
            }
        }
    }

    fn pick(v: &mut [f64], q: f64) -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * q).round() as usize]
    }

    /// Of the tiles a stretch of looks changed, how many were a picture already seen (by name).
    #[derive(Default)]
    struct Repeats {
        /// Each name, and the count of tiles seen when it was last seen.
        last: HashMap<[u8; 32], u64>,
        seen: u64,
        counted: u64,
        /// Seen again within 256 tiles, within 4096, ever.
        again: [u64; 3],
    }

    impl Repeats {
        fn see(&mut self, names: &[[u8; 32]], count: bool) {
            for name in names {
                self.seen += 1;
                let before = self.last.insert(*name, self.seen);
                if !count {
                    continue;
                }
                self.counted += 1;
                if let Some(at) = before {
                    let ago = self.seen - at;
                    self.again[0] += u64::from(ago <= 256);
                    self.again[1] += u64::from(ago <= 4096);
                    self.again[2] += 1;
                }
            }
        }

        fn say(&self, what: &str) {
            println!(
                "tiles_{what}_changed {}\ntiles_{what}_seen_in_last_256 {}\ntiles_{what}_seen_in_last_4096 {}\ntiles_{what}_seen_ever {}\ntiles_{what}_distinct {}",
                self.counted,
                self.again[0],
                self.again[1],
                self.again[2],
                self.last.len(),
            );
        }
    }

    /// Look at the screen for `secs` while `act` drives it, and print what the looks cost.
    fn measure(m: &Vm, canvas: &mut Canvas, name: &str, secs: f64, mut act: impl FnMut(&Vm, f64)) {
        let d = m.display();
        let first = m.look(false);
        canvas.apply(&first);
        let (mut bytes, mut copy, mut done) = (Vec::new(), Vec::new(), Vec::new());
        let (mut frames, mut total) = (first.frames, 0u64);
        // What naming the changed pixels by BLAKE3 would add to a look, in pieces the size of
        // one tile. Measured beside the look and counted into none of the figures above.
        let (mut naming, mut named) = (Vec::new(), 0u64);
        let piece = (hologram_hv::virtio::gpu::TILE as usize).pow(2) * 4;
        let (flushed0, read0) = d.work();
        let gpu0 = d.gpu_work();
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < secs {
            act(m, t0.elapsed().as_secs_f64());
            if !d.wait(Duration::from_millis(2)) {
                continue;
            }
            let t = Instant::now();
            let f = m.look(false);
            let took = t.elapsed();
            // Every frame the guest finished costs a look, whether or not it changed a tile.
            copy.push(took.as_secs_f64() * 1e3);
            frames = f.frames;
            if f.rects.is_empty() {
                continue;
            }
            total += f.pixels.len() as u64;
            bytes.push(f.pixels.len() as f64);
            done.push((f.waited.unwrap_or_default() + took).as_secs_f64() * 1e3);
            frames = f.frames;
            canvas.apply(&f);
            let t = Instant::now();
            for p in f.pixels.chunks(piece) {
                std::hint::black_box(blake3::hash(p));
                named += 1;
            }
            naming.push(t.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "{name}_name_changed_ms_median {:.3}\n{name}_name_changed_ms_p95 {:.3}\n{name}_names_per_look {:.1}",
            pick(&mut naming, 0.5),
            pick(&mut naming, 0.95),
            named as f64 / naming.len().max(1) as f64,
        );
        println!(
            "{name}_guest_fps {:.1}\n{name}_looks {}\n{name}_looks_with_change {}\n{name}_bytes_per_s {:.0}\n{name}_bytes_per_look_median {:.0}\n{name}_bytes_per_look_least {:.0}\n{name}_copy_ms_median {:.3}\n{name}_copy_ms_p95 {:.3}\n{name}_frame_done_to_rects_ms_median {:.3}\n{name}_frame_done_to_rects_ms_p95 {:.3}",
            (frames - first.frames) as f64 / secs,
            copy.len(),
            bytes.len(),
            total as f64 / secs,
            pick(&mut bytes, 0.5),
            pick(&mut bytes, 0.0),
            pick(&mut copy, 0.5),
            pick(&mut copy, 0.95),
            pick(&mut done, 0.5),
            pick(&mut done, 0.95),
        );
        // Of the screen, how much the guest flushed for a frame and how much a look read.
        let (flushed, read) = d.work();
        let screen = (f64::from(first.width) * f64::from(first.height)).max(1.0);
        let per = |px: u64, n: u64| px as f64 / n.max(1) as f64 / screen * 100.0;
        println!(
            "{name}_flushed_percent_of_screen_per_frame {:.2}
{name}_read_percent_of_screen_per_look {:.2}",
            per(flushed - flushed0, frames - first.frames),
            per(read - read0, copy.len() as u64),
        );
        if d.gpu() {
            // With the renderer: what a frame cost the host, apart from what a look costs.
            let (wait, back, bytes, obey, span, count) = d.gpu_work();
            let n = (frames - first.frames).max(1) as f64;
            println!(
                "{name}_gpu_fence_wait_ms_per_frame {:.3}\n{name}_gpu_read_back_ms_per_frame {:.3}\n{name}_gpu_read_back_bytes_per_frame {:.0}\n{name}_gpu_commands_ms_per_frame {:.3}\n{name}_gpu_first_command_to_flush_ms_per_frame {:.3}\n{name}_gpu_commands_per_frame {:.1}",
                (wait - gpu0.0) as f64 / 1e6 / n,
                (back - gpu0.1) as f64 / 1e6 / n,
                (bytes - gpu0.2) as f64 / n,
                (obey - gpu0.3) as f64 / 1e6 / n,
                (span - gpu0.4) as f64 / 1e6 / n,
                (count - gpu0.5) as f64 / n,
            );
        }
    }

    /// Processor time this process has used, in seconds.
    #[cfg(windows)]
    fn cpu_seconds() -> Option<f64> {
        hologram_hv::whp::sys::cpu_seconds()
    }

    /// Processor time this process has used, in seconds (`/proc/self/stat`, 100 ticks a second).
    #[cfg(not(windows))]
    fn cpu_seconds() -> Option<f64> {
        let s = std::fs::read_to_string("/proc/self/stat").ok()?;
        let mut f = s.rsplit_once(')')?.1.split_whitespace().skip(11);
        let (u, k): (f64, f64) = (f.next()?.parse().ok()?, f.next()?.parse().ok()?);
        Some((u + k) / 100.0)
    }

    /// Look until nothing has changed for `quiet`, at most `limit`.
    fn settle(m: &Vm, canvas: &mut Canvas, quiet: Duration, limit: Duration) {
        let (t0, mut last) = (Instant::now(), Instant::now());
        // What changed in the second half of the wait: the looks, and the box around them.
        let (mut looks, mut edge) = (0u32, None::<(u32, u32, u32, u32)>);
        while last.elapsed() < quiet && t0.elapsed() < limit {
            if m.display().wait(Duration::from_millis(50)) {
                let f = m.look(false);
                if !f.rects.is_empty() {
                    if t0.elapsed() > limit / 2 {
                        looks += 1;
                        for r in &f.rects {
                            let e = edge.unwrap_or((r.x, r.y, r.x + r.w, r.y + r.h));
                            edge = Some((
                                e.0.min(r.x),
                                e.1.min(r.y),
                                e.2.max(r.x + r.w),
                                e.3.max(r.y + r.h),
                            ));
                        }
                    }
                    canvas.apply(&f);
                    last = Instant::now();
                }
            }
        }
        // Never quiet: say where the screen kept changing, so the cause can be found.
        if let (true, Some((x0, y0, x1, y1))) = (last.elapsed() < quiet, edge) {
            println!(
                "unsettled_looks {looks}
unsettled_box {x0},{y0} {}x{}",
                x1 - x0,
                y1 - y0
            );
        }
    }

    fn save(prefix: Option<&String>, what: &str, canvas: &Canvas) {
        let Some(prefix) = prefix else { return };
        let path = format!("{prefix}-{what}.png");
        match std::fs::write(&path, png(canvas.w, canvas.h, &canvas.px)) {
            Ok(()) => println!("png {path}"),
            Err(e) => println!("png_failed {path} {e}"),
        }
    }

    pub fn run(m: &mut Vm, a: &HashMap<String, String>, t0: Instant) {
        let agent = |m: &mut Vm, what: &str, cmd: &str| match m.run_cmd(
            cmd,
            "",
            Duration::from_secs(900),
        ) {
            Ok(o) => {
                println!("{what}_exit {}", o.exit_code);
                let text = [o.stdout.as_slice(), o.stderr.as_slice()].concat();
                let all = String::from_utf8_lossy(&text).lines().count();
                if all > 60 {
                    println!("{what}_lines_not_shown {} (the last 60 follow)", all - 60);
                }
                for l in String::from_utf8_lossy(&text)
                    .lines()
                    .rev()
                    .take(60)
                    .collect::<Vec<_>>()
                    .iter()
                    .rev()
                {
                    println!("{what}| {l}");
                }
            }
            Err(e) => println!("{what}_failed {e}"),
        };
        if let Some(cmd) = a.get("setup") {
            agent(m, "setup", cmd);
        }
        if let Some(path) = a.get("typed") {
            // With no helper of ours inside: each line of the file `wait<TAB>text` is typed at the
            // serial console once the console has said `wait`.
            for l in std::fs::read_to_string(path).expect("--typed").lines() {
                let (wait, text) = l.split_once('\t').expect("--typed: wait<TAB>text");
                let seen = m.wait_console(wait.as_bytes(), Duration::from_secs(180));
                if !seen {
                    println!("typed_not_seen {wait:?}");
                    break;
                }
                std::thread::sleep(Duration::from_millis(200));
                m.clear_console();
                m.type_bytes(text.as_bytes());
                m.type_bytes(b"\n");
            }
        }
        let mut canvas = Canvas::default();
        // The first frame: the guest's driver has found the screen and drawn on it.
        while canvas.w == 0 && t0.elapsed() < Duration::from_secs(180) {
            if m.display().wait(Duration::from_millis(100)) {
                canvas.apply(&m.look(false));
            }
        }
        println!("first_frame_s {:.3}", t0.elapsed().as_secs_f64());
        // A machine woken with another screen than it slept with: wait for the guest to adopt it.
        if let Some(want) = m.display().size() {
            let t = Instant::now();
            while (canvas.w, canvas.h) != want && t.elapsed() < Duration::from_secs(90) {
                if m.display().wait(Duration::from_millis(100)) {
                    canvas.apply(&m.look(false));
                }
            }
            if t.elapsed() > Duration::from_millis(200) {
                println!("size_adopted_s {:.3}", t.elapsed().as_secs_f64());
            }
        }
        println!("screen {}x{}", canvas.w, canvas.h);
        if canvas.w == 0 {
            return;
        }
        let png_prefix = a.get("png");
        settle(
            m,
            &mut canvas,
            Duration::from_secs(4),
            Duration::from_secs(120),
        );
        println!("desktop_settled_s {:.3}", t0.elapsed().as_secs_f64());
        save(png_prefix, "desktop", &canvas);
        let t = Instant::now();
        let whole = m.look(true);
        println!(
            "whole_look_ms {:.3}\nwhole_look_bytes {}",
            t.elapsed().as_secs_f64() * 1e3,
            whole.pixels.len()
        );

        if let Some((w, h)) = a.get("resize").and_then(|v| v.split_once('x')) {
            let (w, h) = (w.parse().expect("--resize"), h.parse().expect("--resize"));
            let t = Instant::now();
            m.resize(w, h);
            while (canvas.w, canvas.h) != (w, h) && t.elapsed() < Duration::from_secs(30) {
                if m.display().wait(Duration::from_millis(20)) {
                    canvas.apply(&m.look(false));
                }
            }
            println!(
                "resize_to {}x{}\nresize_s {:.3}",
                canvas.w,
                canvas.h,
                t.elapsed().as_secs_f64()
            );
            settle(
                m,
                &mut canvas,
                Duration::from_secs(3),
                Duration::from_secs(60),
            );
            save(png_prefix, "resized", &canvas);
        }

        if let Some(secs) = a
            .get("measure")
            .map(|v| v.parse::<f64>().expect("--measure"))
        {
            let (cpu, t) = (cpu_seconds(), Instant::now());
            measure(m, &mut canvas, "idle", secs, |_, _| {});
            if let (Some(a), Some(b)) = (cpu, cpu_seconds()) {
                // Of one processor: 100 is one host processor busy the whole time.
                println!(
                    "idle_host_cpu_percent {:.1}",
                    (b - a) / t.elapsed().as_secs_f64() * 100.0
                );
            }
            if let Some((mon, guest)) = m.monitor_rss() {
                println!(
                    "idle_monitor_bytes {mon}
idle_guest_resident_bytes {guest}"
                );
            }
            if let Some(cmd) = a.get("app") {
                // GNOME opens on its overview: Escape leaves it, so the app's window has the keys.
                for down in [true, false] {
                    m.send_input(Input::Key { code: 1, down });
                }
                settle(
                    m,
                    &mut canvas,
                    Duration::from_secs(1),
                    Duration::from_secs(10),
                );
                agent(m, "app", cmd);
                // Its window is on the screen once the screen changes.
                let _ = m.display().wait(Duration::from_secs(60));
                settle(
                    m,
                    &mut canvas,
                    Duration::from_secs(3),
                    Duration::from_secs(60),
                );
                save(png_prefix, "app", &canvas);
            }
            // Typing: "hologram ", a key down or up every 40 ms.
            let keys = [35u16, 24, 38, 24, 34, 19, 30, 50, 57];
            let mut sent = 0usize;
            measure(m, &mut canvas, "typing", secs, |m, t| {
                while (sent as f64) * 0.04 < t {
                    let code = keys[(sent / 2) % keys.len()];
                    m.send_input(Input::Key {
                        code,
                        down: sent.is_multiple_of(2),
                    });
                    sent += 1;
                }
            });
            if sent % 2 == 1 {
                m.send_input(Input::Key {
                    code: keys[(sent / 2) % keys.len()],
                    down: false,
                });
            }
            println!("typing_keys_sent {}", sent / 2);
            settle(
                m,
                &mut canvas,
                Duration::from_secs(1),
                Duration::from_secs(10),
            );
            save(png_prefix, "typed", &canvas);

            // How long a key takes to reach the screen: one key at a time, the screen quiet
            // before each. `key_to_frame` ends when the guest has finished the frame that shows
            // it (the guest's part: the key delivered, the program drawing, the flush);
            // `key_to_rects` ends when the look has returned its pixels (the monitor's part
            // added).
            let d = m.display();
            let (mut to_frame, mut to_rects) = (Vec::new(), Vec::new());
            let tries = 40usize;
            for i in 0..tries {
                settle(
                    m,
                    &mut canvas,
                    Duration::from_millis(150),
                    Duration::from_secs(2),
                );
                let code = keys[i % keys.len()];
                let t = Instant::now();
                m.send_input(Input::Key { code, down: true });
                while t.elapsed() < Duration::from_millis(500) {
                    if !d.wait(Duration::from_millis(1)) {
                        continue;
                    }
                    let before = t.elapsed();
                    let f = m.look(false);
                    let now = t.elapsed();
                    if f.rects.is_empty() {
                        continue;
                    }
                    canvas.apply(&f);
                    let flushed = before.saturating_sub(f.waited.unwrap_or_default());
                    to_frame.push(flushed.as_secs_f64() * 1e3);
                    to_rects.push(now.as_secs_f64() * 1e3);
                    break;
                }
                m.send_input(Input::Key { code, down: false });
            }
            println!(
                "key_seen {} of {tries}
key_to_frame_ms_median {:.3}
key_to_frame_ms_p95 {:.3}
key_to_rects_ms_median {:.3}
key_to_rects_ms_p95 {:.3}",
                to_rects.len(),
                pick(&mut to_frame, 0.5),
                pick(&mut to_frame, 0.95),
                pick(&mut to_rects, 0.5),
                pick(&mut to_rects, 0.95),
            );
            // The same looks as tiles in one buffer kept across looks: what a look costs then.
            let mut tiles = Vec::new();
            let (mut cost, mut held) = (Vec::new(), 0usize);
            // Each changed tile named, and how many were a picture already seen: among the 256
            // tiles changed before it, the 4096 before it, or ever. What is on the screen now
            // is seen first and not counted, so a tile that goes back to it counts.
            let mut names = Vec::new();
            let mut repeats = Repeats::default();
            let _ = m.look_tiles(true, &mut tiles);
            hologram_hv::virtio::gpu::name_tiles(&mut tiles, &mut names);
            repeats.see(&names, false);
            let mut naming = Vec::new();
            for i in 0..tries {
                let code = keys[i % keys.len()];
                m.send_input(Input::Key { code, down: true });
                m.send_input(Input::Key { code, down: false });
                let t = Instant::now();
                while t.elapsed() < Duration::from_millis(200) {
                    if !d.wait(Duration::from_millis(1)) {
                        continue;
                    }
                    let c = Instant::now();
                    let _ = m.look_tiles(false, &mut tiles);
                    if !tiles.is_empty() {
                        cost.push(c.elapsed().as_secs_f64() * 1e3);
                        held = held.max(tiles.capacity());
                        let c = Instant::now();
                        hologram_hv::virtio::gpu::name_tiles(&mut tiles, &mut names);
                        naming.push(c.elapsed().as_secs_f64() * 1e3);
                        repeats.see(&names, true);
                    }
                }
            }
            println!(
                "tiles_looks {}
tiles_look_ms_median {:.3}
tiles_look_ms_p95 {:.3}
tiles_buffer_bytes {held}",
                cost.len(),
                pick(&mut cost, 0.5),
                pick(&mut cost, 0.95),
            );
            if !naming.is_empty() {
                println!(
                    "tiles_name_ms_median {:.3}\ntiles_name_ms_p95 {:.3}",
                    pick(&mut naming, 0.5),
                    pick(&mut naming, 0.95),
                );
            }
            repeats.say("typing");
            // Keys that no window took went to the desktop, which may have opened a search box
            // for them (Plasma does, also when `--app` is a command that shows no window):
            // Escape closes it, so its blinking cursor is not left on a screen that is slept
            // next and keeps every later wake from settling. A window that did take the keys
            // is sent the same Escape, which the terminals and editors measured here ignore.
            for down in [true, false] {
                m.send_input(Input::Key { code: 1, down });
            }
            settle(
                m,
                &mut canvas,
                Duration::from_secs(1),
                Duration::from_secs(5),
            );
            // The canvas missed those looks: take the screen whole again.
            canvas.apply(&m.look(true));

            // The pointer on a circle, a position every 8 ms.
            let at = |t: f64, r: f64| {
                let (x, y) = (
                    0.5 + r * (t * TAU / 2.0).cos(),
                    0.5 + r * (t * TAU / 2.0).sin(),
                );
                Input::Move {
                    x: (x * 32767.0) as u16,
                    y: (y * 32767.0) as u16,
                }
            };
            let mut moved = 0usize;
            measure(m, &mut canvas, "pointer", secs, |m, t| {
                while (moved as f64) * 0.008 < t {
                    m.send_input(at(t, 0.3));
                    moved += 1;
                }
            });
            m.send_input(Input::Move { x: 16384, y: 16384 });
            std::thread::sleep(Duration::from_millis(300));
            let p = m.look(false);
            canvas.apply(&p);
            println!(
                "pointer_sent_to_centre_guest_has_it_at {} {} of {}x{} visible {}\npointer_image_bytes {}",
                p.pointer.x,
                p.pointer.y,
                p.width,
                p.height,
                p.pointer.visible,
                m.display().pointer_image().len()
            );

            // A window dragged on a circle: Super held, the left button down on the window.
            m.send_input(Input::Key {
                code: 125,
                down: true,
            });
            // The keyboard and the pointer are two devices: the guest must have the key first.
            std::thread::sleep(Duration::from_millis(200));
            m.send_input(Input::Button {
                code: 0x110,
                down: true,
            });
            let mut dragged = 0usize;
            measure(m, &mut canvas, "drag", secs, |m, t| {
                while (dragged as f64) * 0.008 < t {
                    m.send_input(at(t, 0.1));
                    dragged += 1;
                }
            });
            // Still held: the window is wherever the drag left it.
            save(png_prefix, "dragging", &canvas);
            // Three more seconds of the same drag looked at as tiles, each named: how many of
            // the tiles a moving window changes are a picture already seen.
            {
                let (mut tiles, mut names) = (Vec::new(), Vec::new());
                let mut repeats = Repeats::default();
                let _ = m.look_tiles(true, &mut tiles);
                hologram_hv::virtio::gpu::name_tiles(&mut tiles, &mut names);
                repeats.see(&names, false);
                let (t, mut sent) = (Instant::now(), 0usize);
                while t.elapsed() < Duration::from_secs(3) {
                    let now = t.elapsed().as_secs_f64();
                    while (sent as f64) * 0.008 < now {
                        m.send_input(at(now, 0.1));
                        sent += 1;
                    }
                    if !d.wait(Duration::from_millis(1)) {
                        continue;
                    }
                    let _ = m.look_tiles(false, &mut tiles);
                    hologram_hv::virtio::gpu::name_tiles(&mut tiles, &mut names);
                    repeats.see(&names, true);
                }
                repeats.say("drag");
                // The canvas missed those looks: take the screen whole again.
                canvas.apply(&m.look(true));
            }
            m.send_input(Input::Button {
                code: 0x110,
                down: false,
            });
            m.send_input(Input::Key {
                code: 125,
                down: false,
            });
            settle(
                m,
                &mut canvas,
                Duration::from_secs(2),
                Duration::from_secs(20),
            );
            save(png_prefix, "dragged", &canvas);

            // What a viewer built from rectangles alone, against the screen itself.
            let whole = m.look(true);
            let differing = whole
                .pixels
                .chunks(4)
                .zip(canvas.px.chunks(4))
                .filter(|(a, b)| a[..3] != b[..3])
                .count();
            println!(
                "rectangles_rebuild_the_screen {} ({} of {} pixels differ)",
                differing == 0 && whole.pixels.len() == canvas.px.len(),
                differing,
                whole.pixels.len() / 4
            );
        }

        if let Some(port) = a
            .get("forward")
            .map(|v| v.parse::<u16>().expect("--forward"))
        {
            let (kind, x, y) = (hologram_hv::policy::forward(port, 0), 0, 0);
            let _ = (x, y);
            println!("forward_model_says {kind:?}");
            match m.forwards().open(0, port) {
                Ok(host) => {
                    println!("forward 127.0.0.1:{host} -> guest {port}");
                    let t = Instant::now();
                    let mut banner = [0u8; 64];
                    let n = std::net::TcpStream::connect(("127.0.0.1", host))
                        .and_then(|mut s| {
                            s.set_read_timeout(Some(Duration::from_secs(10)))?;
                            s.read(&mut banner)
                        })
                        .unwrap_or(0);
                    println!(
                        "forward_first_bytes_ms {:.1}\nforward_first_bytes {:?}",
                        t.elapsed().as_secs_f64() * 1e3,
                        String::from_utf8_lossy(&banner[..n]).trim_end()
                    );
                    if let Some(key) = a.get("ssh") {
                        let t = Instant::now();
                        let o = std::process::Command::new("ssh")
                            .args(["-i", key, "-p", &host.to_string()])
                            .args([
                                "-o",
                                "StrictHostKeyChecking=no",
                                "-o",
                                "UserKnownHostsFile=/dev/null",
                            ])
                            .args([
                                "-o",
                                "BatchMode=yes",
                                "-o",
                                "ConnectTimeout=20",
                                "-o",
                                "LogLevel=ERROR",
                            ])
                            .args(["root@127.0.0.1", "echo over-ssh; uname -sr; hostname"])
                            .output();
                        match o {
                            Ok(o) => {
                                println!(
                                    "ssh_exit {:?}\nssh_s {:.3}",
                                    o.status.code(),
                                    t.elapsed().as_secs_f64()
                                );
                                let _ = std::io::stdout().write_all(&o.stdout);
                                let _ = std::io::stdout().write_all(&o.stderr);
                            }
                            Err(e) => println!("ssh_failed {e}"),
                        }
                    }
                    println!("forward_closed {}", m.forwards().close(host));
                    let refused = std::net::TcpStream::connect(("127.0.0.1", host)).is_err();
                    println!("forward_refused_after_close {refused}");
                }
                Err(e) => println!("forward_failed {e}"),
            }
        }

        if let Some(port) = a.get("serve").map(|v| v.parse::<u16>().expect("--serve")) {
            serve(m, port);
        }
    }

    /// One request: its first line and its body.
    fn request(s: &mut std::net::TcpStream) -> Option<(String, Vec<u8>)> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let end = loop {
            if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break i + 4;
            }
            let n = s.read(&mut chunk).ok()?;
            if n == 0 || buf.len() > 1 << 16 {
                return None;
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let head = String::from_utf8_lossy(&buf[..end]).to_ascii_lowercase();
        let len = head
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(1 << 20);
        let mut body = buf[end..].to_vec();
        while body.len() < len {
            let n = s.read(&mut chunk).ok()?;
            if n == 0 {
                return None;
            }
            body.extend_from_slice(&chunk[..n]);
        }
        let line = String::from_utf8_lossy(&buf[..end]);
        Some((line.lines().next()?.to_string(), body))
    }

    /// `--serve PORT`: the screen in a browser on this computer, for a person to try. A page on
    /// `127.0.0.1` posts its keys and pointer and gets back the tiles that changed. One request
    /// at a time, one connection each; nothing leaves the computer. A test tool, not the app.
    fn serve(m: &Vm, port: u16) {
        let l = match std::net::TcpListener::bind(("127.0.0.1", port)) {
            Ok(l) => l,
            Err(e) => return println!("serve_failed {e}"),
        };
        println!("serve http://127.0.0.1:{port}/");
        // One viewer at a time: the sums of what was shown are of one screen. The newest page
        // takes over, and the page before it is told so.
        let mut viewer = String::new();
        for mut s in l.incoming().flatten() {
            let _ = s.set_nodelay(true);
            let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
            let Some((line, body)) = request(&mut s) else {
                continue;
            };
            let (kind, out): (&str, Vec<u8>) = if line.starts_with("GET / ") {
                (
                    "text/html; charset=utf-8",
                    include_bytes!("view.html").to_vec(),
                )
            } else if line.starts_with("POST /off") {
                let _ = s.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                println!("serve_off");
                return;
            } else if line.starts_with("POST /io") {
                for e in body.as_chunks::<8>().0 {
                    let word = |i: usize| u16::from_le_bytes([e[i], e[i + 1]]);
                    let (down, code) = (e[1] != 0, word(2));
                    let _ = m.send_input(match e[0] {
                        0 => Input::Key { code, down },
                        1 => Input::Move {
                            x: word(4),
                            y: word(6),
                        },
                        2 => Input::Button { code, down },
                        _ => Input::Wheel {
                            dx: i32::from(word(4) as i16),
                            dy: i32::from(word(6) as i16),
                        },
                    });
                }
                let id = line
                    .split("id=")
                    .nth(1)
                    .map(|v| v.chars().take_while(char::is_ascii_alphanumeric).collect())
                    .unwrap_or_default();
                let first = line.contains("whole=1");
                if first {
                    viewer.clone_from(&id);
                } else if id != viewer {
                    let _ = s.write_all(
                        b"HTTP/1.1 409 Conflict\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    continue;
                }
                let whole = first;
                if !whole {
                    // The page asks again at once: wait here a little for the guest to draw.
                    let _ = m.display().wait(Duration::from_millis(8));
                }
                let t = Instant::now();
                let f = m.look(whole);
                let took = t.elapsed().as_micros() as u32;
                let mut out = Vec::with_capacity(16 + f.rects.len() * 16 + f.pixels.len());
                for v in [f.width, f.height, f.rects.len() as u32, took] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for r in &f.rects {
                    for v in [r.x, r.y, r.w, r.h] {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                out.extend_from_slice(&f.pixels);
                ("application/octet-stream", out)
            } else {
                ("text/plain", Vec::new())
            };
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
                out.len()
            );
            let _ = s
                .write_all(head.as_bytes())
                .and_then(|()| s.write_all(&out));
        }
    }
}

#[cfg(not(any(windows, all(target_os = "linux", target_arch = "x86_64"))))]
fn main() {
    let _ = (args(), WORKLOAD);
    eprintln!("hv: the KVM backend runs on Linux x86-64 and WHP on Windows; on macOS this crate is a library");
    std::process::exit(2);
}
