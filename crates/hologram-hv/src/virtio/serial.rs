//! COM1: the 16550A UART the guest's console runs on.
//!
//! Output is handed to a sink as it is written and kept in a bounded tail for whoever reads the
//! console later; input is queued by the host and raises the receive interrupt. The loopback
//! mode answers the kernel's autoconfiguration test, and the FIFO bits make it a 16550A.

use std::collections::VecDeque;

const IER_RDI: u8 = 0x01;
const IER_THRI: u8 = 0x02;
const LCR_DLAB: u8 = 0x80;
const MCR_LOOP: u8 = 0x10;
const LSR_DR: u8 = 0x01;
const LSR_THRE: u8 = 0x20;
const LSR_TEMT: u8 = 0x40;

/// Where console output goes as it is written.
pub type Sink = Box<dyn FnMut(&[u8]) + Send>;

/// The console's kept tail, in bytes.
pub const TAIL: usize = 64 * 1024;

/// The UART.
pub struct Serial {
    ier: u8,
    lcr: u8,
    mcr: u8,
    scr: u8,
    fcr: u8,
    dll: u8,
    dlm: u8,
    thre_pending: bool,
    input: VecDeque<u8>,
    /// The last [`TAIL`] bytes written.
    pub tail: VecDeque<u8>,
    sink: Option<Sink>,
}

impl Default for Serial {
    fn default() -> Self {
        Self::new()
    }
}

impl Serial {
    /// A UART with no sink.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ier: 0,
            lcr: 0x03,
            mcr: 0x08,
            scr: 0,
            fcr: 0,
            dll: 0x0c,
            dlm: 0,
            thre_pending: false,
            input: VecDeque::new(),
            tail: VecDeque::new(),
            sink: None,
        }
    }

    /// Send every byte the guest writes to `sink` as well.
    pub fn set_sink(&mut self, sink: Sink) {
        self.sink = Some(sink);
    }

    fn irq_line(&self) -> bool {
        (self.ier & IER_RDI != 0 && !self.input.is_empty())
            || (self.ier & IER_THRI != 0 && self.thre_pending)
    }

    /// Queue input for the guest; returns whether the interrupt line rose.
    pub fn push_input(&mut self, bytes: &[u8]) -> bool {
        let was = self.irq_line();
        self.input.extend(bytes);
        !was && self.irq_line()
    }

    /// A read of register `off` (0..8). Returns the byte and whether the interrupt line rose.
    pub fn read(&mut self, off: u16) -> (u8, bool) {
        let was = self.irq_line();
        let dlab = self.lcr & LCR_DLAB != 0;
        let v = match off {
            0 if dlab => self.dll,
            0 => self.input.pop_front().unwrap_or(0),
            1 if dlab => self.dlm,
            1 => self.ier,
            2 => {
                let fifo = if self.fcr & 1 != 0 { 0xc0 } else { 0 };
                if self.ier & IER_RDI != 0 && !self.input.is_empty() {
                    fifo | 0x04
                } else if self.ier & IER_THRI != 0 && self.thre_pending {
                    self.thre_pending = false;
                    fifo | 0x02
                } else {
                    fifo | 0x01
                }
            }
            3 => self.lcr,
            4 => self.mcr,
            5 => LSR_THRE | LSR_TEMT | if self.input.is_empty() { 0 } else { LSR_DR },
            6 => {
                if self.mcr & MCR_LOOP != 0 {
                    // DTR→DSR, RTS→CTS, OUT1→RI, OUT2→DCD.
                    ((self.mcr & 0x01) << 5)
                        | ((self.mcr & 0x02) << 3)
                        | ((self.mcr & 0x04) << 4)
                        | ((self.mcr & 0x08) << 4)
                } else {
                    0xb0
                }
            }
            7 => self.scr,
            _ => 0xff,
        };
        (v, !was && self.irq_line())
    }

    /// A write of register `off`. Returns whether the interrupt line rose.
    pub fn write(&mut self, off: u16, v: u8) -> bool {
        let was = self.irq_line();
        let dlab = self.lcr & LCR_DLAB != 0;
        match off {
            0 if dlab => self.dll = v,
            0 => {
                if self.mcr & MCR_LOOP != 0 {
                    self.input.push_back(v);
                } else {
                    if self.tail.len() == TAIL {
                        self.tail.pop_front();
                    }
                    self.tail.push_back(v);
                    if let Some(s) = self.sink.as_mut() {
                        s(&[v]);
                    }
                }
                self.thre_pending = true;
            }
            1 if dlab => self.dlm = v,
            1 => {
                // Enabling THRI with the holding register empty raises it at once.
                if v & IER_THRI != 0 && self.ier & IER_THRI == 0 {
                    self.thre_pending = true;
                }
                self.ier = v & 0x0f;
            }
            2 => self.fcr = v,
            3 => self.lcr = v,
            4 => self.mcr = v & 0x1f,
            7 => self.scr = v,
            _ => {}
        }
        // An edge-triggered line: report it each time it would rise.
        (!was || off == 0 || off == 1) && self.irq_line()
    }

    /// Registers and pending input, for a sleep.
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut o = vec![
            self.ier,
            self.lcr,
            self.mcr,
            self.scr,
            self.fcr,
            self.dll,
            self.dlm,
            u8::from(self.thre_pending),
        ];
        let input: Vec<u8> = self.input.iter().copied().collect();
        o.extend_from_slice(&(input.len() as u64).to_le_bytes());
        o.extend_from_slice(&input);
        o
    }

    /// The dual of [`Serial::save`].
    pub fn restore(&mut self, r: &mut crate::kappa::Reader<'_>) -> Option<()> {
        let b = r.take(8).ok()?;
        self.ier = b[0];
        self.lcr = b[1];
        self.mcr = b[2];
        self.scr = b[3];
        self.fcr = b[4];
        self.dll = b[5];
        self.dlm = b[6];
        self.thre_pending = b[7] != 0;
        self.input = r.bytes().ok()?.iter().copied().collect();
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_like_a_16550a() {
        let mut s = Serial::new();
        s.write(2, 0x01); // FIFO on
        assert_eq!(s.read(2).0 & 0xc0, 0xc0);
        s.write(4, MCR_LOOP | 0x0a);
        assert_eq!(s.read(6).0 & 0xf0, 0x90);
        s.write(4, 0x0b);
        s.write(0, b'x');
        assert_eq!(s.tail.back(), Some(&b'x'));
        s.write(1, IER_RDI);
        assert!(s.push_input(b"ab"));
        assert_eq!(s.read(5).0 & LSR_DR, LSR_DR);
        assert_eq!(s.read(0).0, b'a');
    }
}
