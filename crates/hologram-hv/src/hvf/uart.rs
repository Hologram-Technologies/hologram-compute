//! PL011 UART: the arm64 console. Output is kept in a bounded tail; input is queued by the host.

use std::collections::VecDeque;

/// Bytes kept of the console.
pub const TAIL: usize = 64 * 1024;

/// The UART.
pub struct Pl011 {
    input: VecDeque<u8>,
    /// Recent output.
    pub tail: VecDeque<u8>,
    cr: u32,
    imsc: u32,
}

impl Pl011 {
    /// A UART with TX and RX enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            input: VecDeque::new(),
            tail: VecDeque::new(),
            cr: 0x301,
            imsc: 0,
        }
    }

    /// Queue host input.
    pub fn push(&mut self, bytes: &[u8]) {
        self.input.extend(bytes);
    }

    /// Whether the receive interrupt should be high.
    #[must_use]
    pub fn irq(&self) -> bool {
        self.imsc & 0x10 != 0 && !self.input.is_empty()
    }

    /// Read a register at `off`.
    pub fn read(&mut self, off: u64) -> u32 {
        match off {
            0x000 => u32::from(self.input.pop_front().unwrap_or(0)),
            0x018 => {
                let mut fr = 0x90; // TX empty, RX empty unless input waits
                if !self.input.is_empty() {
                    fr &= !0x10;
                }
                fr
            }
            0x024 => 0,
            0x028 => 0,
            0x02c => 0,
            0x030 => self.cr,
            0x038 => self.imsc,
            0x03c => u32::from(self.irq()) << 4,
            0x040 => u32::from(self.irq()) << 4,
            0xfe0 => 0x11,
            0xfe4 => 0x10,
            0xfe8 => 0x14,
            0xfec => 0x00,
            0xff0 => 0x0d,
            0xff4 => 0xf0,
            0xff8 => 0x05,
            0xffc => 0xb1,
            _ => 0,
        }
    }

    /// Write a register at `off`.
    pub fn write(&mut self, off: u64, v: u32) {
        match off {
            0x000 => {
                let b = v as u8;
                if self.tail.len() == TAIL {
                    self.tail.pop_front();
                }
                self.tail.push_back(b);
            }
            0x030 => self.cr = v,
            0x038 => self.imsc = v,
            0x044 => {}
            _ => {}
        }
    }
}
