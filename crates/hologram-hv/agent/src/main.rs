//! The native machine's guest agent.
//!
//! As PID 1 of the initrd it is `/init`: it mounts the kernel's filesystems, loads the modules
//! the initrd carries (as the disk ships them, or unpacked by the monitor where the kernel cannot), mounts the
//! root disk, leaves a copy of itself running, and hands PID 1 to the root's own `/sbin/init`.
//! The copy moves into the root once the handover is done, mounts `/workspace` (9p), and serves
//! commands on vsock port 1024 (see `hologram_hv::agent_proto`).
//!
//! Static, no dependency but `libc`: it runs before anything of the root exists.

#[cfg(target_os = "linux")]
mod linux {
    #![allow(unsafe_code)]

    use std::ffi::CString;
    use std::fs::File;
    use std::io::{Read, Write};
    use std::os::fd::{FromRawFd, RawFd};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    const PORT: u32 = 1024;
    const MODULE_INIT_COMPRESSED_FILE: libc::c_int = 4;
    const AF_VSOCK: libc::c_int = 40;
    const VMADDR_CID_ANY: u32 = u32::MAX;

    fn c(s: &str) -> CString {
        CString::new(s).unwrap_or_default()
    }

    fn say(msg: &str) {
        let _ = writeln!(std::io::stderr(), "hv-agent: {msg}");
    }

    fn mount(src: &str, dst: &str, fs: &str, flags: libc::c_ulong, data: &str) -> bool {
        let (src, dst, fs, data) = (c(src), c(dst), c(fs), c(data));
        // SAFETY: every pointer is a valid NUL-terminated string for the duration of the call.
        let r = unsafe {
            libc::mount(
                src.as_ptr(),
                dst.as_ptr(),
                fs.as_ptr(),
                flags,
                data.as_ptr().cast(),
            )
        };
        r == 0
    }

    fn load_modules() {
        let order = std::fs::read_to_string("/m/order").unwrap_or_default();
        for name in order.lines().filter(|l| !l.is_empty()) {
            let Ok(f) = File::open(format!("/m/{name}")) else {
                continue;
            };
            let params = c("");
            // A `.ko` was unpacked by the monitor; any other is as the disk ships it, for the
            // kernel to unpack.
            let flags = if name.ends_with(".ko") {
                0
            } else {
                MODULE_INIT_COMPRESSED_FILE
            };
            let fd = std::os::fd::AsRawFd::as_raw_fd(&f);
            // SAFETY: `fd` is open for the call; `params` is a valid empty string.
            let r = unsafe { libc::syscall(libc::SYS_finit_module, fd, params.as_ptr(), flags) };
            if r != 0 {
                let e = std::io::Error::last_os_error();
                if e.raw_os_error() != Some(libc::EEXIST) {
                    say(&format!("{name}: {e}"));
                }
            }
        }
    }

    /// PID 1 of the initrd.
    pub fn init() -> ! {
        mount("proc", "/proc", "proc", 0, "");
        mount("sysfs", "/sys", "sysfs", 0, "");
        mount("devtmpfs", "/dev", "devtmpfs", 0, "");
        load_modules();
        let t0 = Instant::now();
        while !std::path::Path::new("/dev/vda").exists() && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(2));
        }
        if !mount("/dev/vda", "/newroot", "ext4", 0, "") {
            say(&format!(
                "cannot mount the root: {}",
                std::io::Error::last_os_error()
            ));
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        let root = c("/newroot");
        // SAFETY: a path we just mounted; the descriptor is kept by the child.
        let dir = unsafe { libc::open(root.as_ptr(), libc::O_DIRECTORY | libc::O_RDONLY) };
        let mut fds = [0 as RawFd; 2];
        // SAFETY: two descriptors written into `fds`.
        unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
        // SAFETY: the process is single-threaded here; the child only calls async-signal-safe
        // functions until it has its own root, then runs normally.
        match unsafe { libc::fork() } {
            0 => {
                // SAFETY: closing our copy of the write end; setsid has no preconditions.
                unsafe {
                    libc::close(fds[1]);
                    libc::setsid();
                }
                // Blocks until PID 1 has exec'd the root's init (the write end is close-on-exec).
                let mut b = [0u8; 1];
                // SAFETY: reads into `b` from our pipe.
                unsafe { libc::read(fds[0], b.as_mut_ptr().cast(), 1) };
                let dot = c(".");
                let slash = c("/");
                // SAFETY: `dir` is the root disk's top directory, opened above.
                unsafe {
                    libc::fchdir(dir);
                    libc::chroot(dot.as_ptr());
                    libc::chdir(slash.as_ptr());
                    libc::close(dir);
                    libc::close(fds[0]);
                }
                serve();
            }
            _ => {
                // SAFETY: our copy of the read end.
                unsafe { libc::close(fds[0]) };
                for d in ["dev", "proc", "sys"] {
                    mount(
                        &format!("/{d}"),
                        &format!("/newroot/{d}"),
                        "",
                        libc::MS_MOVE,
                        "",
                    );
                }
                let dot = c(".");
                let slash = c("/");
                // SAFETY: the switch_root sequence: enter the new root, move it over /, and make
                // it this process's root.
                unsafe {
                    libc::chdir(root.as_ptr());
                }
                mount(".", "/", "", libc::MS_MOVE, "");
                // SAFETY: as above.
                unsafe {
                    libc::chroot(dot.as_ptr());
                    libc::chdir(slash.as_ptr());
                }
                let init = c("/sbin/init");
                let argv = [init.as_ptr(), std::ptr::null()];
                // SAFETY: a NULL-terminated argv of valid strings.
                unsafe { libc::execv(init.as_ptr(), argv.as_ptr()) };
                say(&format!(
                    "exec /sbin/init: {}",
                    std::io::Error::last_os_error()
                ));
                loop {
                    std::thread::sleep(Duration::from_secs(3600));
                }
            }
        }
    }

    fn listen() -> std::io::Result<RawFd> {
        // SAFETY: a new socket descriptor or -1.
        let s = unsafe { libc::socket(AF_VSOCK, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
        if s < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let mut a = [0u8; 16];
        a[0..2].copy_from_slice(&(AF_VSOCK as u16).to_ne_bytes());
        a[4..8].copy_from_slice(&PORT.to_ne_bytes());
        a[8..12].copy_from_slice(&VMADDR_CID_ANY.to_ne_bytes());
        // SAFETY: `a` is a 16-byte sockaddr_vm.
        if unsafe { libc::bind(s, a.as_ptr().cast(), 16) } != 0
            || unsafe { libc::listen(s, 16) } != 0
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok(s)
    }

    fn serve() -> ! {
        let _ = std::fs::create_dir_all("/workspace");
        if !mount(
            "hsworkspace",
            "/workspace",
            "9p",
            0,
            "trans=virtio,version=9p2000.L,msize=262144",
        ) {
            say(&format!("workspace: {}", std::io::Error::last_os_error()));
        }
        let s = loop {
            match listen() {
                Ok(s) => break s,
                Err(e) => {
                    say(&format!("vsock: {e}"));
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        };
        loop {
            // SAFETY: accepts on our listening socket; the address is not wanted.
            let fd = unsafe {
                libc::accept4(
                    s,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    libc::SOCK_CLOEXEC,
                )
            };
            if fd < 0 {
                continue;
            }
            // SAFETY: `fd` is a fresh descriptor owned by the File from here on.
            let conn = unsafe { File::from_raw_fd(fd) };
            std::thread::spawn(move || handle(conn));
        }
    }

    fn read_field(conn: &mut File) -> Option<Vec<u8>> {
        let mut h = [0u8; 4];
        conn.read_exact(&mut h).ok()?;
        let mut v = vec![0u8; u32::from_le_bytes(h) as usize];
        conn.read_exact(&mut v).ok()?;
        Some(v)
    }

    /// Protocol 2: a request is the working directory then the command, each a `u32` length and
    /// its bytes (an empty command is a ping); the answer is the `i32` status, then standard
    /// output and standard error, each a `u32` length and its bytes.
    fn handle(mut conn: File) {
        loop {
            let (Some(cwd), Some(cmd)) = (read_field(&mut conn), read_field(&mut conn)) else {
                return;
            };
            let (status, out, err) = if cmd.is_empty() {
                (0, Vec::new(), Vec::new())
            } else {
                run(
                    &String::from_utf8_lossy(&cmd),
                    &String::from_utf8_lossy(&cwd),
                )
            };
            let mut reply = status.to_le_bytes().to_vec();
            for part in [&out, &err] {
                reply.extend_from_slice(&(part.len() as u32).to_le_bytes());
                reply.extend_from_slice(part);
            }
            if conn.write_all(&reply).is_err() {
                return;
            }
        }
    }

    fn run(cmd: &str, cwd: &str) -> (i32, Vec<u8>, Vec<u8>) {
        let cwd = if cwd.is_empty() { "/root" } else { cwd };
        let r = Command::new("/bin/sh")
            .arg("-c")
            .arg(cmd)
            .env_clear()
            .env(
                "PATH",
                "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            )
            .env("HOME", "/root")
            .env("LANG", "C.UTF-8")
            .env("TERM", "dumb")
            .current_dir(cwd)
            .stdin(Stdio::null())
            .output();
        match r {
            Ok(o) => {
                use std::os::unix::process::ExitStatusExt;
                let status = o
                    .status
                    .code()
                    .unwrap_or_else(|| 128 + o.status.signal().unwrap_or(0));
                (status, o.stdout, o.stderr)
            }
            Err(e) => (127, Vec::new(), e.to_string().into_bytes()),
        }
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    {
        if std::process::id() == 1 {
            linux::init();
        }
        eprintln!("hologram-hv-agent: run as the initrd's /init");
    }
    #[cfg(not(target_os = "linux"))]
    eprintln!("hologram-hv-agent runs inside the Linux guest only");
}
