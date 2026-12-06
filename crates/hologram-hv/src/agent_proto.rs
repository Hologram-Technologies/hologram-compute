//! The guest agent's wire protocol, over vsock port [`PORT`].
//!
//! A request is a little-endian `u32` length and that many bytes of shell command (`/bin/sh -c`,
//! standard error merged into standard output); length 0 is a ping. The answer is an `i32` exit
//! status, a `u32` length, and the output. One request at a time per stream. The agent
//! (`crates/hologram-hv/agent`) carries its own copy of these few lines.

use std::time::Duration;

use crate::virtio::vsock::Stream;

/// The agent's vsock port.
pub const PORT: u32 = 1024;
/// The most output returned for one command.
pub const MAX_OUTPUT: u32 = 64 << 20;

/// A command's result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    /// Exit status (a signal is `128 + n`).
    pub status: i32,
    /// Standard output and standard error, interleaved as written.
    pub output: Vec<u8>,
}

/// Encode a request.
#[must_use]
pub fn request(cmd: &str) -> Vec<u8> {
    let mut b = (cmd.len() as u32).to_le_bytes().to_vec();
    b.extend_from_slice(cmd.as_bytes());
    b
}

/// Send `cmd` on `s` and wait at most `timeout` for each piece of the answer.
#[must_use]
pub fn call(s: &mut Stream, cmd: &str, timeout: Duration) -> Option<Output> {
    if !s.send(&request(cmd)) {
        return None;
    }
    let mut h = [0u8; 8];
    if !s.recv_exact(&mut h, timeout) {
        return None;
    }
    let status = i32::from_le_bytes([h[0], h[1], h[2], h[3]]);
    let len = u32::from_le_bytes([h[4], h[5], h[6], h[7]]);
    if len > MAX_OUTPUT {
        return None;
    }
    let mut output = vec![0u8; len as usize];
    if !s.recv_exact(&mut output, timeout) {
        return None;
    }
    Some(Output { status, output })
}
