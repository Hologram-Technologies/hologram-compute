//! The guest agent's wire protocol (version 2), over vsock port [`PORT`].
//!
//! A request is the working directory then the shell command (`/bin/sh -c`), each a
//! little-endian `u32` length and its bytes; an empty command is a ping. The answer is an `i32`
//! exit status, then standard output and standard error, each a `u32` length and its bytes. One
//! request at a time per stream. The agent (`crates/hologram-hv/agent`) carries its own copy of
//! these few lines.

use std::time::Duration;

use crate::virtio::vsock::Stream;

/// The agent's vsock port.
pub const PORT: u32 = 1024;
/// The most output returned for one stream of one command.
pub const MAX_OUTPUT: u32 = 64 << 20;

/// A command's result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    /// Standard output.
    pub stdout: Vec<u8>,
    /// Standard error.
    pub stderr: Vec<u8>,
    /// Exit status (a signal is `128 + n`).
    pub exit_code: i32,
}

/// Encode a request.
#[must_use]
pub fn request(cmd: &str, cwd: &str) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + cwd.len() + cmd.len());
    for f in [cwd, cmd] {
        b.extend_from_slice(&(f.len() as u32).to_le_bytes());
        b.extend_from_slice(f.as_bytes());
    }
    b
}

fn field(s: &mut Stream, timeout: Duration) -> Option<Vec<u8>> {
    let mut h = [0u8; 4];
    if !s.recv_exact(&mut h, timeout) {
        return None;
    }
    let len = u32::from_le_bytes(h);
    if len > MAX_OUTPUT {
        return None;
    }
    let mut v = vec![0u8; len as usize];
    s.recv_exact(&mut v, timeout).then_some(v)
}

/// Send `cmd` (run in `cwd`, the agent's home when empty) on `s`, and wait at most `timeout` for
/// each piece of the answer.
#[must_use]
pub fn call(s: &mut Stream, cmd: &str, cwd: &str, timeout: Duration) -> Option<Output> {
    if !s.send(&request(cmd, cwd)) {
        return None;
    }
    let mut h = [0u8; 4];
    if !s.recv_exact(&mut h, timeout) {
        return None;
    }
    let exit_code = i32::from_le_bytes(h);
    let stdout = field(s, timeout)?;
    let stderr = field(s, timeout)?;
    Some(Output {
        stdout,
        stderr,
        exit_code,
    })
}
