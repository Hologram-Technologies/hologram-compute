//! Each monitor thread that touches guest-controlled data runs under a seccomp allowlist.
//!
//! The vCPU threads (every MMIO and port exit, virtio-blk and virtio-9p requests), the device
//! thread (network and vsock) and the pager may make only the system calls their work needs. None
//! may open a file, so a compromised device cannot reach the host's filesystem; only the device
//! thread may use sockets, and only on descriptors the proxy opened for it or accepted from a
//! forwarded port's listener (which it cannot open: it has neither `bind` nor `listen`). Name resolution runs on
//! a thread started before confinement (`virtio::net::PolicyEgress::new`), which resolves only
//! names the model listed.
//!
//! `HV_SECCOMP=kill` ends the process on a refused call, `off` disables the filters, and the
//! default fails the call with `EPERM`.

use std::collections::BTreeMap;

use seccompiler::{BpfProgram, SeccompAction, SeccompFilter, SeccompRule, TargetArch};

/// Which thread is being confined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A vCPU thread.
    Vcpu,
    /// The device thread (network, vsock).
    Device,
    /// The lazy-wake pager.
    Pager,
    /// The thread that saves the disk on a guest flush.
    Storage,
}

const COMMON: &[i64] = &[
    libc::SYS_read,
    libc::SYS_write,
    libc::SYS_readv,
    libc::SYS_writev,
    libc::SYS_pread64,
    libc::SYS_pwrite64,
    libc::SYS_ioctl,
    libc::SYS_futex,
    libc::SYS_mmap,
    libc::SYS_munmap,
    libc::SYS_mprotect,
    libc::SYS_madvise,
    libc::SYS_mremap,
    libc::SYS_brk,
    libc::SYS_close,
    libc::SYS_exit,
    libc::SYS_exit_group,
    libc::SYS_rt_sigreturn,
    libc::SYS_rt_sigprocmask,
    libc::SYS_sigaltstack,
    libc::SYS_sched_yield,
    libc::SYS_clock_gettime,
    libc::SYS_clock_nanosleep,
    libc::SYS_nanosleep,
    libc::SYS_gettid,
    libc::SYS_getpid,
    libc::SYS_tgkill,
    libc::SYS_poll,
    libc::SYS_ppoll,
    libc::SYS_getrandom,
    libc::SYS_fstat,
    libc::SYS_newfstatat,
    libc::SYS_statx,
    libc::SYS_lseek,
    libc::SYS_fsync,
    libc::SYS_fdatasync,
    libc::SYS_rseq,
    libc::SYS_set_robust_list,
    libc::SYS_sched_getaffinity,
];

const DEVICE: &[i64] = &[
    libc::SYS_socket,
    libc::SYS_connect,
    // A forwarded port: connections to a listener the owner's thread opened.
    libc::SYS_accept4,
    libc::SYS_sendto,
    libc::SYS_recvfrom,
    libc::SYS_sendmsg,
    libc::SYS_recvmsg,
    libc::SYS_setsockopt,
    libc::SYS_getsockopt,
    libc::SYS_getsockname,
    libc::SYS_getpeername,
    libc::SYS_shutdown,
    libc::SYS_fcntl,
    libc::SYS_epoll_wait,
    libc::SYS_epoll_pwait,
];

/// Calls a save needs beyond [`COMMON`]: open, rename, unlink, truncate, and the writer lock.
const STORAGE: &[i64] = &[
    libc::SYS_open,
    libc::SYS_openat,
    libc::SYS_rename,
    libc::SYS_renameat,
    libc::SYS_renameat2,
    libc::SYS_unlink,
    libc::SYS_unlinkat,
    libc::SYS_ftruncate,
    libc::SYS_flock,
    libc::SYS_fcntl,
];

fn program(role: Role, mismatch: SeccompAction) -> Result<BpfProgram, String> {
    let mut rules: BTreeMap<i64, Vec<SeccompRule>> = BTreeMap::new();
    for &s in COMMON {
        rules.insert(s, Vec::new());
    }
    if role == Role::Device {
        for &s in DEVICE {
            rules.insert(s, Vec::new());
        }
    }
    if role == Role::Storage {
        for &s in STORAGE {
            rules.insert(s, Vec::new());
        }
    }
    let f = SeccompFilter::new(rules, mismatch, SeccompAction::Allow, TargetArch::x86_64)
        .map_err(|e| e.to_string())?;
    BpfProgram::try_from(f).map_err(|e| e.to_string())
}

/// Confine the calling thread to its role's allowlist (see the module for `HV_SECCOMP`).
pub fn confine(role: Role) {
    let mode = std::env::var("HV_SECCOMP").unwrap_or_default();
    let mismatch = match mode.as_str() {
        "off" => return,
        "kill" => SeccompAction::KillProcess,
        _ => SeccompAction::Errno(libc::EPERM as u32),
    };
    match program(role, mismatch) {
        Ok(p) => {
            if let Err(e) = seccompiler::apply_filter(&p) {
                eprintln!("hologram-hv: seccomp for {role:?} not applied: {e}");
            }
        }
        Err(e) => eprintln!("hologram-hv: seccomp for {role:?} not built: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_build() {
        for r in [Role::Vcpu, Role::Device, Role::Pager, Role::Storage] {
            assert!(!program(r, SeccompAction::KillProcess).unwrap().is_empty());
        }
    }
}
