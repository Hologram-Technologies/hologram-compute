//! virtio-input (device 18): the machine's keyboard and its pointer.
//!
//! Two devices of this kind sit behind two transports. The keyboard sends evdev key codes. The
//! pointer is absolute (0..=32767 on each axis, whatever the screen's size), with five buttons
//! and a wheel, which is how a pointer in a window maps onto a guest screen with no capture.
//! The guest's own driver (Linux `virtio_input`, unmodified) asks what each device is through
//! the configuration space, then waits for events on its first queue.
//!
//! An event is written into the guest's buffer in the host call that brought it, and the
//! interrupt follows in the same call: ordinary typing waits for no timer. Linux keeps 64 events
//! for each reader of a device, or 256 when the device can move along nine axes or more, and
//! throws them away when more arrive. So the keyboard names nine axes (`NEVER_MOVED`), and the
//! model (`policy::keys`) lets at most 32 events go ahead of the reader; the rest follow in order
//! as time passes. Time is not proof that Linux has read: a reader that stands still for more
//! than about 220 ms while events wait can still lose some. If the guest has offered no buffer
//! the event waits its turn too, up to [`MAX_PENDING`]; past that, new events are dropped.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::{Device, GuestMem, Queue, F_VERSION_1};
use crate::policy;

/// Events held while the guest offers no buffer.
pub const MAX_PENDING: usize = 4096;
/// The largest value of a pointer axis.
pub const ABS_MAX: u32 = 32767;

const EV_SYN: u16 = 0;
const EV_KEY: u16 = 1;
const EV_REL: u16 = 2;
const EV_ABS: u16 = 3;
const EV_REP: u16 = 0x14;
const REL_HWHEEL: u16 = 6;
const REL_WHEEL: u16 = 8;
const REL_WHEEL_HI_RES: u16 = 0x0b;
const REL_HWHEEL_HI_RES: u16 = 0x0c;
const BTN_LEFT: u16 = 0x110;
/// One past the last key the keyboard has (evdev codes 1..=247).
const KEY_END: u16 = 248;
/// Axes the keyboard names and never moves, so that Linux keeps 256 events for each reader. None
/// is an axis or a wheel that would make it a mouse: RX, RY, RZ, dial, misc and four without use.
const NEVER_MOVED: [u16; 9] = [3, 4, 5, 7, 9, 10, 13, 14, 15];
/// One past the last pointer button (left, right, middle, side, extra).
const BTN_END: u16 = BTN_LEFT + 5;

const CFG_ID_NAME: u8 = 0x01;
const CFG_ID_SERIAL: u8 = 0x02;
const CFG_ID_DEVIDS: u8 = 0x03;
const CFG_EV_BITS: u8 = 0x11;
const CFG_ABS_INFO: u8 = 0x12;

/// What the host delivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// A key, by its evdev code (1..=247), went down or up.
    Key {
        /// The evdev code (`KEY_A` is 30).
        code: u16,
        /// Down, or up.
        down: bool,
    },
    /// The pointer is at `(x, y)`, each 0..=32767 across the screen.
    Move {
        /// Across.
        x: u16,
        /// Down.
        y: u16,
    },
    /// A pointer button, by its evdev code (`BTN_LEFT` 0x110 to `BTN_EXTRA` 0x114).
    Button {
        /// The evdev code.
        code: u16,
        /// Down, or up.
        down: bool,
    },
    /// The wheel turned, in 120ths of a notch (positive `dy` is away from the person).
    Wheel {
        /// Sideways.
        dx: i32,
        /// Up and down.
        dy: i32,
    },
}

impl Input {
    /// The event as the model judges it: its kind and two numbers (see `policy::input`).
    #[must_use]
    pub fn words(self) -> (u8, u32, u32) {
        match self {
            Self::Key { code, down } => (0, u32::from(code), u32::from(down)),
            Self::Move { x, y } => (1, u32::from(x), u32::from(y)),
            Self::Button { code, down } => (2, u32::from(code), u32::from(down)),
            Self::Wheel { dx, dy } => (3, dx.unsigned_abs(), dy.unsigned_abs()),
        }
    }

    /// Whether the keyboard carries it (otherwise the pointer does).
    #[must_use]
    pub fn is_key(self) -> bool {
        matches!(self, Self::Key { .. })
    }
}

/// Which of the two devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The keyboard.
    Keyboard,
    /// The absolute pointer.
    Pointer,
}

#[derive(Default)]
struct Shared {
    pending: VecDeque<[u8; 8]>,
    /// Wheel 120ths not yet a whole notch, sideways and up-down.
    wheel: (i32, i32),
    /// Events given that the guest may not have read yet, and when the last report was allowed.
    ahead: (u64, Option<Instant>),
    /// The report at the front was allowed and is not given whole yet.
    begun: bool,
}

impl Shared {
    /// Whether the event at the front may go at `now`: a report is allowed as a whole.
    fn may_go(&mut self, pointer: bool, now: Instant) -> bool {
        if !self.begun {
            let Some(last) = self.pending.iter().position(ends) else {
                return false;
            };
            let since = self.ahead.1.unwrap_or(now);
            let ms = now.saturating_duration_since(since).as_millis() as u64;
            let Some(ahead) = policy::keys(pointer, self.ahead.0, ms, last as u64 + 1) else {
                return false;
            };
            (self.ahead, self.begun) = ((ahead, Some(now)), true);
        }
        true
    }

    /// The event at the front was given.
    fn gone(&mut self) {
        self.begun = !self.pending.pop_front().is_some_and(|e| ends(&e));
    }
}

/// Whether an event ends its report.
fn ends(e: &[u8; 8]) -> bool {
    e[0..2] == EV_SYN.to_le_bytes()
}

/// The host's side of one device.
#[derive(Clone, Default)]
pub struct InputHost(Arc<Mutex<Shared>>);

fn event(ty: u16, code: u16, value: i32) -> [u8; 8] {
    let mut e = [0u8; 8];
    e[0..2].copy_from_slice(&ty.to_le_bytes());
    e[2..4].copy_from_slice(&code.to_le_bytes());
    e[4..8].copy_from_slice(&value.to_le_bytes());
    e
}

impl InputHost {
    /// Queue `input` for the guest. Returns whether it was taken (not when the queue is full);
    /// the device must then be polled for the guest to see it.
    pub fn push(&self, input: Input) -> bool {
        let Ok(mut s) = self.0.lock() else {
            return false;
        };
        if s.pending.len() + 6 > MAX_PENDING {
            return false;
        }
        match input {
            Input::Key { code, down } | Input::Button { code, down } => {
                s.pending.push_back(event(EV_KEY, code, i32::from(down)));
            }
            Input::Move { x, y } => {
                s.pending.push_back(event(EV_ABS, 0, i32::from(x)));
                s.pending.push_back(event(EV_ABS, 1, i32::from(y)));
            }
            Input::Wheel { dx, dy } => {
                // The fine steps as they come, and a whole notch each time 120 of them add up.
                s.wheel = (s.wheel.0 + dx, s.wheel.1 + dy);
                let (nx, ny) = (s.wheel.0 / 120, s.wheel.1 / 120);
                s.wheel = (s.wheel.0 % 120, s.wheel.1 % 120);
                for (code, v) in [
                    (REL_WHEEL_HI_RES, dy),
                    (REL_WHEEL, ny),
                    (REL_HWHEEL_HI_RES, dx),
                    (REL_HWHEEL, nx),
                ] {
                    if v != 0 {
                        s.pending.push_back(event(EV_REL, code, v));
                    }
                }
            }
        }
        s.pending.push_back(event(EV_SYN, 0, 0));
        true
    }
}

/// The device.
pub struct InputDevice {
    kind: Kind,
    host: InputHost,
    select: u8,
    subsel: u8,
}

fn bits(codes: impl Iterator<Item = u16>) -> Vec<u8> {
    let mut b = Vec::new();
    for c in codes {
        let i = usize::from(c / 8);
        if b.len() <= i {
            b.resize(i + 1, 0);
        }
        b[i] |= 1 << (c % 8);
    }
    b
}

impl InputDevice {
    /// The `kind` device behind `host`.
    #[must_use]
    pub fn new(kind: Kind, host: InputHost) -> Self {
        Self {
            kind,
            host,
            select: 0,
            subsel: 0,
        }
    }

    /// What the driver's current selection reads (at most 128 bytes; empty: nothing there).
    fn selected(&self) -> Vec<u8> {
        let pointer = self.kind == Kind::Pointer;
        match (self.select, self.subsel) {
            (CFG_ID_NAME, 0) => {
                if pointer {
                    b"Hologram Pointer".to_vec()
                } else {
                    b"Hologram Keyboard".to_vec()
                }
            }
            (CFG_ID_SERIAL, 0) => b"hologram-hv".to_vec(),
            (CFG_ID_DEVIDS, 0) => {
                // BUS_VIRTUAL, virtio's vendor, the device, version 1.
                let product = if pointer { 2u16 } else { 1 };
                [6u16, 0x1af4, product, 1]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            }
            (CFG_EV_BITS, s) => match (pointer, u16::from(s)) {
                (false, EV_KEY) => bits(1..KEY_END),
                (false, EV_REP) => bits(0..2),
                (false, EV_REL) => bits(NEVER_MOVED.into_iter()),
                (true, EV_KEY) => bits(BTN_LEFT..BTN_END),
                (true, EV_REL) => {
                    bits([REL_HWHEEL, REL_WHEEL, REL_WHEEL_HI_RES, REL_HWHEEL_HI_RES].into_iter())
                }
                (true, EV_ABS) => bits(0..2),
                _ => Vec::new(),
            },
            (CFG_ABS_INFO, 0 | 1) if pointer => {
                // min, max, fuzz, flat, resolution
                [0u32, ABS_MAX, 0, 0, 0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    fn deliver(&self, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let Ok(mut s) = self.host.0.lock() else {
            return false;
        };
        let mut used = false;
        while s.may_go(self.kind == Kind::Pointer, Instant::now()) {
            let Some(e) = s.pending.front().copied() else {
                break;
            };
            let c = match queues[0].pop(mem) {
                Ok(Some(c)) => c,
                _ => break,
            };
            let n = c.write_at(mem, 0, &e).unwrap_or(0);
            let _ = queues[0].put(mem, c.head, n as u32);
            used = true;
            // A buffer too small for an event was the guest's mistake: the event is kept.
            if n == e.len() {
                s.gone();
            }
        }
        used
    }
}

impl Device for InputDevice {
    fn id(&self) -> u32 {
        18
    }
    fn features(&self) -> u64 {
        F_VERSION_1
    }
    fn queues(&self) -> usize {
        2
    }
    fn config(&self) -> Vec<u8> {
        let mut data = self.selected();
        data.truncate(128);
        let mut c = vec![self.select, self.subsel, data.len() as u8, 0, 0, 0, 0, 0];
        c.extend_from_slice(&data);
        c.resize(8 + 128, 0);
        c
    }
    fn config_write(&mut self, off: usize, data: &[u8]) {
        for (i, b) in data.iter().enumerate() {
            match off + i {
                0 => self.select = *b,
                1 => self.subsel = *b,
                _ => {}
            }
        }
    }
    fn notify(&mut self, q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let mut used = false;
        if q == 1 {
            // Status (the keyboard's lights): taken and dropped.
            while let Ok(Some(c)) = queues[1].pop(mem) {
                let _ = queues[1].put(mem, c.head, 0);
                used = true;
            }
        }
        self.deliver(queues, mem) || used
    }
    fn poll(&mut self, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        self.deliver(queues, mem)
    }
    fn reset(&mut self) {
        (self.select, self.subsel) = (0, 0);
        if let Ok(mut s) = self.host.0.lock() {
            *s = Shared::default();
        }
    }
    fn save(&self) -> Vec<u8> {
        vec![self.select, self.subsel]
    }
    fn restore(&mut self, state: &[u8]) {
        if let [select, subsel] = state {
            (self.select, self.subsel) = (*select, *subsel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(d: &mut InputDevice, select: u8, subsel: u8) -> Vec<u8> {
        d.config_write(0, &[select]);
        d.config_write(1, &[subsel]);
        let c = d.config();
        assert_eq!(c.len(), 136);
        c[8..8 + usize::from(c[2])].to_vec()
    }

    #[test]
    fn the_keyboard_says_what_it_is() {
        let mut d = InputDevice::new(Kind::Keyboard, InputHost::default());
        assert_eq!(read(&mut d, CFG_ID_NAME, 0), b"Hologram Keyboard");
        let keys = read(&mut d, CFG_EV_BITS, EV_KEY as u8);
        assert_eq!(keys.len(), 31);
        assert_eq!(keys[0], 0xfe, "KEY_RESERVED (0) is not a key");
        assert_eq!(keys[30], 0xff, "up to 247");
        assert!(read(&mut d, CFG_EV_BITS, EV_ABS as u8).is_empty());
        assert!(read(&mut d, CFG_ABS_INFO, 0).is_empty());
        let axes = read(&mut d, CFG_EV_BITS, EV_REL as u8);
        assert_eq!(axes, [0xb8, 0xe6], "nine axes, no X, no Y, no wheel");
    }

    #[test]
    fn the_pointer_is_absolute_with_buttons_and_a_wheel() {
        let mut d = InputDevice::new(Kind::Pointer, InputHost::default());
        let keys = read(&mut d, CFG_EV_BITS, EV_KEY as u8);
        assert_eq!(keys.len(), 35);
        assert_eq!(keys[34], 0x1f, "five buttons from 0x110");
        assert!(keys[..34].iter().all(|b| *b == 0));
        assert_eq!(read(&mut d, CFG_EV_BITS, EV_ABS as u8), [0x03]);
        assert_eq!(read(&mut d, CFG_EV_BITS, EV_REL as u8), [0x40, 0x19]);
        let x = read(&mut d, CFG_ABS_INFO, 1);
        assert_eq!(x.len(), 20);
        assert_eq!(u32::from_le_bytes(x[4..8].try_into().unwrap()), ABS_MAX);
        assert!(read(&mut d, CFG_ABS_INFO, 2).is_empty());
    }

    #[test]
    fn each_input_ends_with_a_report_and_the_wheel_adds_up() {
        let h = InputHost::default();
        assert!(h.push(Input::Key {
            code: 30,
            down: true
        }));
        assert!(h.push(Input::Move { x: 100, y: 200 }));
        assert!(h.push(Input::Wheel { dx: 0, dy: 60 }));
        assert!(h.push(Input::Wheel { dx: 0, dy: 60 }));
        let s = h.0.lock().unwrap();
        let got: Vec<(u16, u16, i32)> = s
            .pending
            .iter()
            .map(|e| {
                (
                    u16::from_le_bytes([e[0], e[1]]),
                    u16::from_le_bytes([e[2], e[3]]),
                    i32::from_le_bytes([e[4], e[5], e[6], e[7]]),
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![
                (EV_KEY, 30, 1),
                (EV_SYN, 0, 0),
                (EV_ABS, 0, 100),
                (EV_ABS, 1, 200),
                (EV_SYN, 0, 0),
                (EV_REL, REL_WHEEL_HI_RES, 60),
                (EV_SYN, 0, 0),
                (EV_REL, REL_WHEEL_HI_RES, 60),
                (EV_REL, REL_WHEEL, 1),
                (EV_SYN, 0, 0),
            ]
        );
    }

    /// A reader that keeps up with the pace the model takes from it, and no faster, never has
    /// more waiting than it can hold, and gets every key in its order.
    #[test]
    fn many_keys_at_once_reach_a_slow_reader_whole() {
        let h = InputHost::default();
        for code in 1..=72 {
            for down in [true, false] {
                assert!(h.push(Input::Key { code, down }));
            }
        }
        let mut s = h.0.lock().unwrap();
        let (sent, start) = (s.pending.clone(), Instant::now());
        let (mut got, mut unread, mut most, mut first) = (Vec::new(), 0u64, 0, 0);
        for ms in 0..400 {
            unread = u64::saturating_sub(unread, u64::from(ms > 0));
            while s.may_go(false, start + std::time::Duration::from_millis(ms)) {
                got.push(*s.pending.front().unwrap());
                s.gone();
                unread += 1;
            }
            most = most.max(unread);
            if ms == 0 {
                first = got.len();
            }
        }
        assert_eq!(first, 32, "eight keys go at once");
        assert!(most <= 32, "{most} unread");
        assert_eq!(got, Vec::from(sent), "every event, in its order");
        assert!(s.pending.is_empty() && !s.begun);
    }

    #[test]
    fn a_full_queue_drops_new_events() {
        let h = InputHost::default();
        let mut taken = 0;
        while h.push(Input::Key {
            code: 30,
            down: true,
        }) {
            taken += 1;
        }
        assert!(taken > 0 && h.0.lock().unwrap().pending.len() <= MAX_PENDING);
    }
}
