//! An I/O APIC, for hypervisors that do not carry one (the Windows Hypervisor Platform).
//!
//! KVM has its own in the kernel; WHP emulates the local APICs and leaves the I/O APIC to the
//! monitor. This is the 82093AA as Linux drives it: the index and data registers, 24 redirection
//! entries, and edge-triggered lines. Every line this machine has is edge-triggered and active
//! high (`layout::Slot::gsi`, COM1), so a line is only ever pulsed. A pulse on a masked line is
//! remembered and delivered when the guest unmasks it: a spurious interrupt costs a handler one
//! look at its device, a lost one can hang a driver.
//!
//! The device decides nothing about the machine; it turns a line into the vector and
//! destination the guest wrote for it.

use crate::kappa::Reader;

/// Redirection entries.
pub const PINS: usize = 24;

/// What to ask the hypervisor to deliver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Delivery {
    /// The interrupt vector.
    pub vector: u8,
    /// The delivery mode (0 fixed, 1 lowest priority, 4 NMI, 5 INIT, 7 ExtINT).
    pub mode: u8,
    /// Whether `dest` is a logical destination (else a physical APIC ID).
    pub logical: bool,
    /// Whether the entry is level-triggered.
    pub level: bool,
    /// The destination field.
    pub dest: u8,
}

/// The I/O APIC's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IoApic {
    id: u32,
    select: u32,
    redir: [u64; PINS],
    /// Lines pulsed while masked.
    pending: u32,
}

impl Default for IoApic {
    fn default() -> Self {
        Self::new()
    }
}

const MASKED: u64 = 1 << 16;
/// The bits of an entry the guest may write (delivery status and remote IRR are the device's).
const WRITABLE: u64 = !((1 << 12) | (1 << 14));

impl IoApic {
    /// A reset I/O APIC: every line masked.
    #[must_use]
    pub fn new() -> Self {
        Self {
            id: 0,
            select: 0,
            redir: [MASKED; PINS],
            pending: 0,
        }
    }

    fn delivery(&self, pin: usize) -> Delivery {
        let e = self.redir[pin];
        Delivery {
            vector: e as u8,
            mode: ((e >> 8) & 7) as u8,
            logical: e & (1 << 11) != 0,
            level: e & (1 << 15) != 0,
            dest: (e >> 56) as u8,
        }
    }

    /// Pulse line `gsi`. Returns what to deliver, or `None` while the line is masked (the pulse
    /// is then delivered when the guest unmasks it) or does not exist.
    pub fn pulse(&mut self, gsi: u32) -> Option<Delivery> {
        let pin = gsi as usize;
        if pin >= PINS {
            return None;
        }
        if self.redir[pin] & MASKED != 0 {
            self.pending |= 1 << pin;
            return None;
        }
        Some(self.delivery(pin))
    }

    fn register(&self) -> u32 {
        match self.select {
            0 => self.id,
            // Version 0x11, 24 entries.
            1 => 0x11 | ((PINS as u32 - 1) << 16),
            2 => self.id,
            s @ 0x10..=0x3f => {
                let e = self.redir[((s - 0x10) / 2) as usize];
                if s & 1 == 0 {
                    e as u32
                } else {
                    (e >> 32) as u32
                }
            }
            _ => 0,
        }
    }

    /// A read of the register window at `off` (0x00 index, 0x10 data).
    #[must_use]
    pub fn read(&self, off: u64) -> u32 {
        match off {
            0x00 => self.select,
            0x10 => self.register(),
            _ => 0,
        }
    }

    /// A write to the register window at `off`. Returns a delivery when the write unmasked a
    /// line that was pulsed while masked.
    pub fn write(&mut self, off: u64, v: u32) -> Option<Delivery> {
        match off {
            0x00 => self.select = v & 0xff,
            0x10 => match self.select {
                0 => self.id = v & 0x0f00_0000,
                s @ 0x10..=0x3f => {
                    let pin = ((s - 0x10) / 2) as usize;
                    let e = &mut self.redir[pin];
                    let new = if s & 1 == 0 {
                        (*e & !0xffff_ffff) | u64::from(v)
                    } else {
                        (*e & 0xffff_ffff) | (u64::from(v) << 32)
                    };
                    *e = (new & WRITABLE) | (*e & !WRITABLE);
                    if *e & MASKED == 0 && self.pending & (1 << pin) != 0 {
                        self.pending &= !(1 << pin);
                        return Some(self.delivery(pin));
                    }
                }
                _ => {}
            },
            _ => {}
        }
        None
    }

    /// The state as bytes.
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(12 + 8 * PINS);
        o.extend_from_slice(&self.id.to_le_bytes());
        o.extend_from_slice(&self.select.to_le_bytes());
        o.extend_from_slice(&self.pending.to_le_bytes());
        for e in &self.redir {
            o.extend_from_slice(&e.to_le_bytes());
        }
        o
    }

    /// The dual of [`IoApic::save`].
    pub fn restore(r: &mut Reader<'_>) -> Option<Self> {
        let mut s = Self::new();
        s.id = r.u32().ok()?;
        s.select = r.u32().ok()?;
        s.pending = r.u32().ok()?;
        for e in &mut s.redir {
            *e = r.u64().ok()?;
        }
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(a: &mut IoApic, pin: u32, entry: u64) -> Option<Delivery> {
        a.write(0x00, 0x10 + 2 * pin + 1);
        let hi = a.write(0x10, (entry >> 32) as u32);
        a.write(0x00, 0x10 + 2 * pin);
        hi.or(a.write(0x10, entry as u32))
    }

    #[test]
    fn reports_twenty_four_lines_all_masked() {
        let mut a = IoApic::new();
        a.write(0x00, 1);
        assert_eq!(a.read(0x10), 0x0017_0011);
        assert_eq!(a.pulse(4), None);
        assert_eq!(a.pulse(24), None);
    }

    #[test]
    fn a_pulse_follows_the_entry() {
        let mut a = IoApic::new();
        assert_eq!(program(&mut a, 11, (3 << 56) | (1 << 11) | 0x41), None);
        assert_eq!(
            a.pulse(11),
            Some(Delivery {
                vector: 0x41,
                mode: 0,
                logical: true,
                level: false,
                dest: 3
            })
        );
        a.write(0x00, 0x10 + 22);
        assert_eq!(a.read(0x10), (1 << 11) | 0x41);
    }

    #[test]
    fn a_pulse_while_masked_arrives_at_unmask_once() {
        let mut a = IoApic::new();
        assert_eq!(a.pulse(4), None);
        let d = program(&mut a, 4, 0x34).expect("delivered at unmask");
        assert_eq!(d.vector, 0x34);
        assert_eq!(program(&mut a, 4, 0x34), None);
    }

    #[test]
    fn state_round_trips() {
        let mut a = IoApic::new();
        program(&mut a, 2, 0x30);
        a.pulse(5);
        let b = a.save();
        assert_eq!(IoApic::restore(&mut Reader::new(&b)), Some(a));
    }
}
