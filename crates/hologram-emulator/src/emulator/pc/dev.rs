//! The legacy PC's motherboard devices: the 8259A interrupt controller pair, the
//! 8254 interval timer, the 8042 keyboard controller, the MC146818 CMOS clock,
//! and the VGA register file. Each is driven by the machine's virtual clock, so
//! the whole platform stays deterministic.

use alloc::collections::VecDeque;

/// One 8259A programmable interrupt controller.
#[derive(Clone, Debug, Default)]
pub struct Pic8259 {
    pub irr: u8,
    pub isr: u8,
    pub imr: u8,
    pub base: u8,
    init: u8,
    icw4: bool,
    read_isr: bool,
    auto_eoi: bool,
}

impl Pic8259 {
    /// The initialisation state a snapshot carries.
    pub(super) fn hidden(&self) -> (u8, bool, bool, bool) {
        (self.init, self.icw4, self.read_isr, self.auto_eoi)
    }
    pub(super) fn set_hidden(&mut self, init: u8, icw4: bool, read_isr: bool, auto_eoi: bool) {
        self.init = init;
        self.icw4 = icw4;
        self.read_isr = read_isr;
        self.auto_eoi = auto_eoi;
    }

    fn new(base: u8) -> Self {
        Pic8259 {
            base,
            imr: 0,
            ..Default::default()
        }
    }

    fn write(&mut self, port_a0: bool, v: u8) {
        if !port_a0 {
            if v & 0x10 != 0 {
                // ICW1
                self.init = 1;
                self.icw4 = v & 1 != 0;
                self.imr = 0;
                self.isr = 0;
                self.irr = 0;
                self.read_isr = false;
            } else if v & 0x08 != 0 {
                // OCW3
                if v & 2 != 0 {
                    self.read_isr = v & 1 != 0;
                }
            } else {
                // OCW2: end of interrupt.
                match v >> 5 {
                    1 | 5 => {
                        // Non-specific: the highest-priority in-service level.
                        if self.isr != 0 {
                            self.isr &= self.isr - 1;
                        }
                    }
                    3 | 7 => self.isr &= !(1 << (v & 7)),
                    _ => {}
                }
            }
            return;
        }
        match self.init {
            1 => {
                self.base = v & 0xf8;
                self.init = 2;
            }
            2 => self.init = if self.icw4 { 3 } else { 0 },
            3 => {
                self.auto_eoi = v & 2 != 0;
                self.init = 0;
            }
            _ => self.imr = v,
        }
    }

    fn read(&self, port_a0: bool) -> u8 {
        if port_a0 {
            self.imr
        } else if self.read_isr {
            self.isr
        } else {
            self.irr
        }
    }

    /// The highest-priority level that is requested, unmasked, and not blocked
    /// by one in service.
    fn pending(&self) -> Option<u8> {
        let req = self.irr & !self.imr;
        if req == 0 {
            return None;
        }
        let lvl = req.trailing_zeros() as u8;
        if self.isr != 0 && self.isr.trailing_zeros() as u8 <= lvl {
            return None;
        }
        Some(lvl)
    }

    fn ack(&mut self, lvl: u8) {
        self.irr &= !(1 << lvl);
        if !self.auto_eoi {
            self.isr |= 1 << lvl;
        }
    }
}

/// The master/slave 8259A pair, cascaded on IRQ 2.
#[derive(Clone, Debug)]
pub struct Pics {
    pub m: Pic8259,
    pub s: Pic8259,
}

impl Pics {
    pub fn new() -> Self {
        Pics {
            m: Pic8259::new(0x08),
            s: Pic8259::new(0x70),
        }
    }
    /// Raise an IRQ line (edge-triggered).
    pub fn raise(&mut self, irq: u8) {
        if irq < 8 {
            self.m.irr |= 1 << irq;
        } else {
            self.s.irr |= 1 << (irq - 8);
        }
    }
    /// The vector of the interrupt the processor should take now, acknowledged.
    pub fn take(&mut self) -> Option<u8> {
        if let Some(l) = self.s.pending() {
            self.m.irr |= 1 << 2;
            if self.m.pending() == Some(2) {
                self.m.ack(2);
                self.s.ack(l);
                return Some(self.s.base + l);
            }
        }
        let l = self.m.pending()?;
        if l == 2 {
            // A cascade request with nothing behind it.
            self.m.irr &= !4;
            return None;
        }
        self.m.ack(l);
        Some(self.m.base + l)
    }
    pub fn io_out(&mut self, port: u16, v: u8) {
        match port {
            0x20 | 0x21 => self.m.write(port & 1 != 0, v),
            _ => self.s.write(port & 1 != 0, v),
        }
    }
    pub fn io_in(&self, port: u16) -> u8 {
        match port {
            0x20 | 0x21 => self.m.read(port & 1 != 0),
            _ => self.s.read(port & 1 != 0),
        }
    }
}

impl Default for Pics {
    fn default() -> Self {
        Self::new()
    }
}

/// The 8254's input clock, in Hz.
pub const PIT_HZ: u64 = 1_193_182;

/// One 8254 counter. Time is the machine's PIT tick count.
#[derive(Clone, Debug, Default)]
pub struct PitChan {
    pub reload: u32,
    pub mode: u8,
    access: u8,
    /// The tick at which the counter was last loaded.
    pub start: u64,
    latched: Option<u16>,
    lo_next: bool,
    write_lo: Option<u8>,
    pub gate: bool,
    bcd: bool,
}

impl PitChan {
    /// The access state a snapshot carries.
    pub(super) fn hidden(&self) -> (u8, Option<u16>, bool, Option<u8>, bool) {
        (
            self.access,
            self.latched,
            self.lo_next,
            self.write_lo,
            self.bcd,
        )
    }
    pub(super) fn set_hidden(
        &mut self,
        access: u8,
        latched: Option<u16>,
        lo_next: bool,
        write_lo: Option<u8>,
        bcd: bool,
    ) {
        self.access = access;
        self.latched = latched;
        self.lo_next = lo_next;
        self.write_lo = write_lo;
        self.bcd = bcd;
    }

    fn period(&self) -> u64 {
        if self.reload == 0 {
            0x10000
        } else {
            self.reload as u64
        }
    }
    /// The counter value at tick `now`.
    fn count(&self, now: u64) -> u16 {
        let p = self.period();
        let el = now.saturating_sub(self.start);
        match self.mode {
            0 | 1 | 4 | 5 => (p.wrapping_sub(el) & 0xffff) as u16,
            3 => {
                // Square wave counts down by two, twice per period.
                let half = p.div_ceil(2);
                let e = el % p;
                let e = if e >= half { e - half } else { e };
                (p.wrapping_sub(2 * e) & 0xffff) as u16
            }
            _ => (p - (el % p)) as u16,
        }
    }
    /// The counter's output at tick `now`.
    pub fn out(&self, now: u64) -> bool {
        let p = self.period();
        let el = now.saturating_sub(self.start);
        match self.mode {
            0 => el >= p,
            3 => (el % p) < p.div_ceil(2),
            2 => el % p != p - 1,
            _ => true,
        }
    }
}

/// The 8254 programmable interval timer.
#[derive(Clone, Debug)]
pub struct Pit {
    pub ch: [PitChan; 3],
    /// The tick at which channel 0 next fires IRQ 0.
    pub next_irq0: u64,
}

impl Pit {
    pub fn new() -> Self {
        let mut ch: [PitChan; 3] = Default::default();
        for c in ch.iter_mut() {
            c.mode = 3;
            c.access = 3;
            c.lo_next = true;
        }
        ch[0].gate = true;
        ch[1].gate = true;
        Pit {
            ch,
            next_irq0: 0x10000,
        }
    }

    pub fn io_out(&mut self, port: u16, v: u8, now: u64) {
        if port == 0x43 {
            let c = (v >> 6) as usize;
            if c == 3 {
                // Read-back: latch the counts of the selected counters.
                for (i, ch) in self.ch.iter_mut().enumerate().take(3) {
                    if v & (2 << i) != 0 && v & 0x20 == 0 {
                        ch.latched = Some(ch.count(now));
                    }
                }
                return;
            }
            let acc = (v >> 4) & 3;
            if acc == 0 {
                self.ch[c].latched = Some(self.ch[c].count(now));
            } else {
                let ch = &mut self.ch[c];
                ch.access = acc;
                ch.mode = match (v >> 1) & 7 {
                    6 => 2,
                    7 => 3,
                    m => m,
                };
                ch.bcd = v & 1 != 0;
                ch.lo_next = true;
                ch.write_lo = None;
            }
            return;
        }
        let i = (port - 0x40) as usize;
        let ch = &mut self.ch[i];
        let val = match ch.access {
            1 => Some(v as u32),
            2 => Some((v as u32) << 8),
            _ => match ch.write_lo.take() {
                None => {
                    ch.write_lo = Some(v);
                    None
                }
                Some(lo) => Some(lo as u32 | (v as u32) << 8),
            },
        };
        if let Some(r) = val {
            ch.reload = r;
            ch.start = now;
            if i == 0 {
                self.next_irq0 = now + self.ch[0].period();
            }
        }
    }

    pub fn io_in(&mut self, port: u16, now: u64) -> u8 {
        let ch = &mut self.ch[(port - 0x40) as usize];
        let v = match ch.latched {
            Some(l) => l,
            None => ch.count(now),
        };
        match ch.access {
            1 => {
                ch.latched = None;
                v as u8
            }
            2 => {
                ch.latched = None;
                (v >> 8) as u8
            }
            _ => {
                let lo = ch.lo_next;
                ch.lo_next = !lo;
                if !lo {
                    ch.latched = None;
                }
                if lo {
                    v as u8
                } else {
                    (v >> 8) as u8
                }
            }
        }
    }

    /// Channel 0's period in ticks.
    pub fn irq0_period(&self) -> u64 {
        self.ch[0].period()
    }
}

impl Default for Pit {
    fn default() -> Self {
        Self::new()
    }
}

/// The 8042 keyboard controller with a keyboard (scan code set 1) behind it.
#[derive(Clone, Debug, Default)]
pub struct Kbc {
    /// Bytes waiting for the guest, in order.
    pub queue: VecDeque<u8>,
    /// The byte in the output buffer, if full.
    pub out: Option<u8>,
    /// The controller command byte (interrupts on, translation on).
    pub cmd_byte: u8,
    pending_cmd: Option<u8>,
    pending_kbd: Option<u8>,
    /// The A20 line, as the output port sets it.
    pub a20: bool,
    /// The keyboard is enabled (scanning).
    pub enabled: bool,
    /// The guest asked for a system reset.
    pub reset: bool,
    /// Bytes from the PS/2 mouse on the auxiliary port, waiting for the guest.
    pub aux_queue: VecDeque<u8>,
    /// The byte in the output buffer came from the mouse (status bit 5, IRQ 12).
    pub out_aux: bool,
    /// The mouse is reporting movement (stream mode, enabled with F4h).
    pub mouse_on: bool,
    /// A mouse command waiting for its argument byte (F3h rate, E8h resolution).
    pub mouse_arg: Option<u8>,
}

impl Kbc {
    /// The pending commands a snapshot carries.
    pub(super) fn hidden(&self) -> (Option<u8>, Option<u8>) {
        (self.pending_cmd, self.pending_kbd)
    }
    pub(super) fn set_hidden(&mut self, cmd: Option<u8>, kbd: Option<u8>) {
        self.pending_cmd = cmd;
        self.pending_kbd = kbd;
    }

    pub fn new() -> Self {
        Kbc {
            cmd_byte: 0x45,
            enabled: true,
            ..Default::default()
        }
    }

    /// Fill the output buffer, the keyboard before the mouse. The IRQ to raise
    /// (1 for the keyboard, 12 for the mouse) when the command byte enables it.
    pub fn pump(&mut self) -> Option<u8> {
        if self.out.is_some() {
            return None;
        }
        if let Some(b) = self.queue.pop_front() {
            self.out = Some(b);
            self.out_aux = false;
            return (self.cmd_byte & 1 != 0).then_some(1);
        }
        if let Some(b) = self.aux_queue.pop_front() {
            self.out = Some(b);
            self.out_aux = true;
            return (self.cmd_byte & 2 != 0).then_some(12);
        }
        None
    }

    pub fn status(&self) -> u8 {
        let mut s = 0x14; // system flag, keyboard not inhibited
        if self.out.is_some() {
            s |= 1;
            if self.out_aux {
                s |= 0x20;
            }
        }
        s
    }

    pub fn read_data(&mut self) -> u8 {
        self.out_aux = false;
        self.out.take().unwrap_or(0)
    }

    /// A command byte the guest sent the mouse (through `D4h`).
    fn mouse_cmd(&mut self, v: u8) {
        if let Some(c) = self.mouse_arg.take() {
            let _ = c;
            self.aux_queue.push_back(0xfa);
            return;
        }
        let q = &mut self.aux_queue;
        match v {
            0xff => {
                self.mouse_on = false;
                q.extend([0xfa, 0xaa, 0x00]);
            }
            0xf2 => q.extend([0xfa, 0x00]),
            0xf3 | 0xe8 => {
                self.mouse_arg = Some(v);
                q.push_back(0xfa);
            }
            0xf4 => {
                self.mouse_on = true;
                q.push_back(0xfa);
            }
            0xf5 | 0xf6 => {
                self.mouse_on = false;
                q.push_back(0xfa);
            }
            0xe9 => q.extend([0xfa, u8::from(self.mouse_on) << 5, 0x02, 0x64]),
            0xeb => q.extend([0xfa, 0x08, 0x00, 0x00]),
            _ => q.push_back(0xfa),
        }
    }

    /// Movement and buttons from the host: PS/2 packets of at most 255 counts
    /// an axis, `dy` positive up. Nothing while the mouse is not reporting.
    pub fn mouse_move(&mut self, mut dx: i32, mut dy: i32, buttons: u8) {
        if !self.mouse_on {
            return;
        }
        loop {
            let (x, y) = (dx.clamp(-255, 255), dy.clamp(-255, 255));
            let head = 0x08 | (buttons & 7) | u8::from(x < 0) << 4 | u8::from(y < 0) << 5;
            self.aux_queue.extend([head, x as u8, y as u8]);
            dx -= x;
            dy -= y;
            if dx == 0 && dy == 0 {
                break;
            }
        }
    }

    pub fn write_cmd(&mut self, v: u8) {
        match v {
            0x20 => self.queue.push_front(self.cmd_byte),
            0x60 | 0xd1 | 0xd2 | 0xd3 | 0xd4 => self.pending_cmd = Some(v),
            0xa7 => self.cmd_byte |= 0x20,
            0xa8 => self.cmd_byte &= !0x20,
            0xa9 => self.queue.push_front(0x00),
            0xaa => self.queue.push_front(0x55),
            0xab => self.queue.push_front(0x00),
            0xad => self.enabled = false,
            0xae => self.enabled = true,
            0xd0 => self.queue.push_front(0x01 | (self.a20 as u8) << 1),
            0xdd => self.a20 = false,
            0xdf => self.a20 = true,
            0xf0..=0xfe if v & 1 == 0 => self.reset = true,
            _ => {}
        }
    }

    pub fn write_data(&mut self, v: u8) {
        if let Some(c) = self.pending_cmd.take() {
            match c {
                0x60 => self.cmd_byte = v,
                0xd1 => {
                    self.a20 = v & 2 != 0;
                    if v & 1 == 0 {
                        self.reset = true;
                    }
                }
                0xd3 => self.aux_queue.push_back(v),
                0xd4 => self.mouse_cmd(v),
                _ => self.queue.push_back(v),
            }
            return;
        }
        if let Some(c) = self.pending_kbd.take() {
            // The data byte of a two-byte keyboard command.
            let _ = c;
            self.queue.push_back(0xfa);
            return;
        }
        match v {
            0xed | 0xf3 | 0xf0 => {
                self.pending_kbd = Some(v);
                self.queue.push_back(0xfa);
            }
            0xf2 => {
                self.queue.push_back(0xfa);
                self.queue.push_back(0xab);
                self.queue.push_back(0x41);
            }
            0xf4 => {
                self.enabled = true;
                self.queue.push_back(0xfa);
            }
            0xf5 => {
                self.enabled = false;
                self.queue.push_back(0xfa);
            }
            0xff => {
                self.queue.push_back(0xfa);
                self.queue.push_back(0xaa);
            }
            0xee => self.queue.push_back(0xee),
            _ => self.queue.push_back(0xfa),
        }
    }
}

/// The MC146818 real-time clock and CMOS memory.
#[derive(Clone, Debug)]
pub struct Cmos {
    pub ram: [u8; 128],
    pub index: u8,
    /// Seconds since the Unix epoch at virtual time zero.
    pub epoch: u64,
}

impl Cmos {
    pub fn new(epoch: u64) -> Self {
        let mut ram = [0u8; 128];
        ram[0x0a] = 0x26;
        ram[0x0b] = 0x02; // 24-hour, BCD
        ram[0x0d] = 0x80; // valid RAM and time
        Cmos {
            ram,
            index: 0,
            epoch,
        }
    }

    pub fn read(&self, now_secs: u64) -> u8 {
        let i = self.index as usize & 0x7f;
        let t = self.epoch + now_secs;
        let bcd = self.ram[0x0b] & 4 == 0;
        let enc = |v: u64| -> u8 {
            let v = v as u8;
            if bcd {
                (v / 10) << 4 | (v % 10)
            } else {
                v
            }
        };
        let (y, mo, d) = civil(t / 86400);
        let sod = t % 86400;
        match i {
            0x00 => enc(sod % 60),
            0x02 => enc(sod / 60 % 60),
            0x04 => enc(sod / 3600),
            0x06 => enc((t / 86400 + 4) % 7 + 1),
            0x07 => enc(d),
            0x08 => enc(mo),
            0x09 => enc(y % 100),
            0x32 => enc(y / 100),
            0x0a => self.ram[0x0a] & 0x7f,
            0x0c => 0,
            _ => self.ram[i],
        }
    }
}

/// Days since 1970-01-01 to a civil (year, month, day).
fn civil(days: u64) -> (u64, u64, u64) {
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    ((if m <= 2 { y + 1 } else { y }) as u64, m as u64, d as u64)
}

/// The VGA register file: what the guest programs, and what the renderer reads.
#[derive(Clone, Debug)]
pub struct Vga {
    pub crtc: [u8; 32],
    pub crtc_idx: u8,
    pub seq: [u8; 8],
    pub seq_idx: u8,
    pub gc: [u8; 16],
    pub gc_idx: u8,
    pub attr: [u8; 32],
    pub attr_idx: u8,
    attr_flip: bool,
    pub misc: u8,
    /// The DAC palette, 6 bits per channel.
    pub dac: [[u8; 3]; 256],
    dac_w: u8,
    dac_r: u8,
    dac_c: u8,
    /// The BIOS video mode the platform is showing.
    pub mode: u8,
    /// The four 64 KiB bit planes of video memory.
    pub planes: [alloc::vec::Vec<u8>; 4],
    latch: [u8; 4],
}

impl Vga {
    pub fn new() -> Self {
        let mut v = Vga {
            crtc: [0; 32],
            crtc_idx: 0,
            seq: [0; 8],
            seq_idx: 0,
            gc: [0; 16],
            gc_idx: 0,
            attr: [0; 32],
            attr_idx: 0,
            attr_flip: false,
            misc: 0x67,
            dac: [[0; 3]; 256],
            dac_w: 0,
            dac_r: 0,
            dac_c: 0,
            mode: 3,
            planes: [
                alloc::vec![0; 0x10000],
                alloc::vec![0; 0x10000],
                alloc::vec![0; 0x10000],
                alloc::vec![0; 0x10000],
            ],
            latch: [0; 4],
        };
        v.reset_palette();
        for (i, a) in v.attr.iter_mut().take(16).enumerate() {
            *a = i as u8;
        }
        v.crtc[0x0a] = 0x0d;
        v.crtc[0x0b] = 0x0e;
        v
    }

    /// The default VGA palette: the 16 EGA colours, 16 greys, then the
    /// 216-entry hue table, as the VGA BIOS loads it for mode 13h.
    pub fn reset_palette(&mut self) {
        const EGA: [[u8; 3]; 16] = [
            [0, 0, 0],
            [0, 0, 42],
            [0, 42, 0],
            [0, 42, 42],
            [42, 0, 0],
            [42, 0, 42],
            [42, 21, 0],
            [42, 42, 42],
            [21, 21, 21],
            [21, 21, 63],
            [21, 63, 21],
            [21, 63, 63],
            [63, 21, 21],
            [63, 21, 63],
            [63, 63, 21],
            [63, 63, 63],
        ];
        const GREY: [u8; 16] = [0, 5, 8, 11, 14, 17, 20, 24, 28, 32, 36, 40, 45, 50, 56, 63];
        self.dac[..16].copy_from_slice(&EGA);
        for (i, g) in GREY.iter().enumerate() {
            self.dac[16 + i] = [*g; 3];
        }
        // Nine blocks of 24 hues: three intensities, three saturations each.
        let blocks: [(u8, u8); 9] = [
            (63, 0),
            (63, 31),
            (63, 45),
            (28, 0),
            (28, 14),
            (28, 20),
            (16, 0),
            (16, 8),
            (16, 11),
        ];
        let mut i = 32;
        for (hi, lo) in blocks {
            let mid = |k: u8| lo + (hi - lo) * k / 4;
            // Around the wheel: blue, magenta, red, yellow, green, cyan.
            let mut ring: [[u8; 3]; 24] = [[0; 3]; 24];
            for k in 0..4u8 {
                ring[k as usize] = [mid(k), lo, hi];
                ring[4 + k as usize] = [hi, lo, mid(4 - k)];
                ring[8 + k as usize] = [hi, mid(k), lo];
                ring[12 + k as usize] = [mid(4 - k), hi, lo];
                ring[16 + k as usize] = [lo, hi, mid(k)];
                ring[20 + k as usize] = [lo, mid(4 - k), hi];
            }
            for c in ring {
                if i < 248 {
                    self.dac[i] = c;
                    i += 1;
                }
            }
        }
    }

    /// The access state a snapshot carries.
    pub(super) fn hidden(&self) -> (bool, u8, u8, u8, [u8; 4]) {
        (
            self.attr_flip,
            self.dac_w,
            self.dac_r,
            self.dac_c,
            self.latch,
        )
    }
    pub(super) fn set_hidden(&mut self, flip: bool, dw: u8, dr: u8, dc: u8, latch: [u8; 4]) {
        self.attr_flip = flip;
        self.dac_w = dw;
        self.dac_r = dr;
        self.dac_c = dc;
        self.latch = latch;
    }

    /// Video memory at `A0000` is planar (graphics modes), rather than plain RAM.
    pub fn planar_window(&self) -> bool {
        self.gc[6] & 1 != 0 && self.gc[6] & 0x0c <= 0x04
    }

    fn chain4(&self) -> bool {
        self.seq[4] & 8 != 0
    }

    /// A processor read of video memory at `off` within the `A0000` window.
    pub fn mem_read(&mut self, off: u32) -> u8 {
        let off = off as usize & 0xffff;
        if self.chain4() {
            let o = off & !3;
            for p in 0..4 {
                self.latch[p] = self.planes[p][o];
            }
            return self.planes[off & 3][o];
        }
        for p in 0..4 {
            self.latch[p] = self.planes[p][off];
        }
        if self.gc[5] & 8 == 0 {
            return self.latch[(self.gc[4] & 3) as usize];
        }
        // Read mode 1: colour compare.
        let mut r = 0xffu8;
        for p in 0..4 {
            if self.gc[7] & (1 << p) != 0 {
                let want = if self.gc[2] & (1 << p) != 0 { 0xff } else { 0 };
                r &= !(self.latch[p] ^ want);
            }
        }
        r
    }

    /// A processor write of video memory at `off` within the `A0000` window,
    /// through the write mode, logical function, bit mask and map mask.
    pub fn mem_write(&mut self, off: u32, v: u8) {
        let off = off as usize & 0xffff;
        let map = self.seq[2];
        if self.chain4() {
            let p = off & 3;
            if map & (1 << p) != 0 {
                self.planes[p][off & !3] = v;
            }
            return;
        }
        let mode = self.gc[5] & 3;
        let rot = self.gc[3] & 7;
        let func = (self.gc[3] >> 3) & 3;
        let rv = v.rotate_right(rot as u32);
        let mut mask = self.gc[8];
        for p in 0..4 {
            if map & (1 << p) == 0 {
                continue;
            }
            let sr = if self.gc[0] & (1 << p) != 0 { 0xff } else { 0 };
            let d = match mode {
                0 => {
                    if self.gc[1] & (1 << p) != 0 {
                        sr
                    } else {
                        rv
                    }
                }
                1 => {
                    self.planes[p][off] = self.latch[p];
                    continue;
                }
                2 => {
                    if v & (1 << p) != 0 {
                        0xff
                    } else {
                        0
                    }
                }
                _ => {
                    mask = rv & self.gc[8];
                    sr
                }
            };
            let l = self.latch[p];
            let d = match func {
                0 => d,
                1 => d & l,
                2 => d | l,
                _ => d ^ l,
            };
            self.planes[p][off] = (d & mask) | (l & !mask);
        }
    }

    /// Program the registers for a BIOS video mode.
    pub fn program_mode(&mut self, mode: u8) {
        self.mode = mode;
        self.seq[1] = 0;
        self.seq[2] = 0x0f;
        self.gc[0] = 0;
        self.gc[1] = 0;
        self.gc[2] = 0;
        self.gc[3] = 0;
        self.gc[4] = 0;
        self.gc[7] = 0x0f;
        self.gc[8] = 0xff;
        self.crtc[0x0c] = 0;
        self.crtc[0x0d] = 0;
        self.attr[0x12] = 0x0f;
        let (w, h, dbl): (u32, u32, bool) = match mode {
            0x0d => (320, 200, true),
            0x0e => (640, 200, true),
            0x0f | 0x10 => (640, 350, false),
            0x11 | 0x12 => (640, 480, false),
            0x13 => (320, 200, true),
            0x6a => (800, 600, false),
            _ => (0, 0, false),
        };
        if w == 0 {
            // Text and CGA modes: memory at B8000 (B0000 for mono), odd/even.
            self.seq[4] = 0x02;
            self.gc[5] = 0x10;
            self.gc[6] = if mode == 7 { 0x0a } else { 0x0e };
            self.crtc[0x13] = if matches!(mode, 0 | 1 | 4 | 5) {
                20
            } else {
                40
            };
            self.crtc[0x14] = 0x1f;
            self.crtc[0x09] = 0x4f;
            return;
        }
        if mode == 0x13 {
            self.seq[4] = 0x0e;
            self.gc[5] = 0x40;
            self.crtc[0x13] = 40;
            self.crtc[0x14] = 0x40;
            self.crtc[0x17] = 0xa3;
            self.crtc[0x01] = 79;
        } else {
            self.seq[4] = 0x06;
            self.gc[5] = 0x00;
            self.crtc[0x13] = (w / 16) as u8;
            self.crtc[0x14] = 0x00;
            self.crtc[0x17] = 0xe3;
            if mode == 0x0d {
                self.seq[1] = 0x08;
                self.crtc[0x13] = 20;
            }
            self.crtc[0x01] = if mode == 0x0d { 39 } else { (w / 8 - 1) as u8 };
        }
        self.gc[6] = 0x05;
        let vde = if dbl { h * 2 - 1 } else { h - 1 };
        self.crtc[0x12] = vde as u8;
        self.crtc[0x07] = ((((vde >> 8) & 1) * 2) | (((vde >> 9) & 1) * 0x40)) as u8;
        self.crtc[0x09] = if dbl { 0x41 } else { 0x40 };
        for p in self.planes.iter_mut() {
            p.fill(0);
        }
    }

    /// The visible size of a graphics mode, from the CRTC.
    fn gfx_size(&self, pixels_per_char: u32) -> (u32, u32) {
        let w = (self.crtc[0x01] as u32 + 1) * pixels_per_char;
        let c7 = self.crtc[0x07] as u32;
        let vde = self.crtc[0x12] as u32 | ((c7 >> 1) & 1) << 8 | ((c7 >> 6) & 1) << 9;
        let scan = (self.crtc[0x09] as u32 & 0x1f) + 1;
        let scan = if self.crtc[0x09] & 0x80 != 0 {
            scan * 2
        } else {
            scan
        };
        (w, (vde + 1) / scan.max(1))
    }

    /// The RGB of a DAC entry.
    pub fn rgb(&self, i: u8) -> [u8; 3] {
        let c = self.dac[i as usize];
        [
            c[0] << 2 | c[0] >> 4,
            c[1] << 2 | c[1] >> 4,
            c[2] << 2 | c[2] >> 4,
        ]
    }

    /// Render a planar or 256-colour graphics screen, if the registers describe one.
    pub fn render_planar(&self) -> Option<(u32, u32, alloc::vec::Vec<u8>)> {
        if !self.planar_window() {
            return None;
        }
        let start = (self.crtc[0x0c] as usize) << 8 | self.crtc[0x0d] as usize;
        let pitch = self.crtc[0x13] as usize * 2;
        let mut px = alloc::vec::Vec::new();
        if self.gc[5] & 0x40 != 0 {
            // 256 colours: chained (mode 13h) or unchained (mode X).
            let (w, h) = self.gfx_size(4);
            let (w, h) = (w.min(400), h.min(300));
            px.reserve((w * h * 3) as usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let v = if self.chain4() {
                        let a = (start * 4 + y * pitch * 4 + x) & 0xffff;
                        self.planes[a & 3][a & !3]
                    } else {
                        self.planes[x & 3][(start + y * pitch + x / 4) & 0xffff]
                    };
                    px.extend_from_slice(&self.rgb(v));
                }
            }
            return Some((w, h, px));
        }
        // 16 colours, four planes.
        let half = self.seq[1] & 8 != 0;
        let (w, h) = self.gfx_size(if half { 16 } else { 8 });
        let (w, h) = (w.min(1024), h.min(768));
        px.reserve((w * h * 3) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let xs = if half { x / 2 } else { x };
                let o = (start + y * pitch + xs / 8) & 0xffff;
                let bit = 7 - (xs & 7);
                let mut c = 0u8;
                for (p, plane) in self.planes.iter().enumerate().take(4) {
                    c |= ((plane[o] >> bit) & 1) << p;
                }
                let pal = self.attr[(c & 0x0f) as usize] & 0x3f;
                px.extend_from_slice(&self.rgb(pal));
            }
        }
        Some((w, h, px))
    }

    /// The palette of the 16-colour and text modes: the 64 EGA colours in the
    /// DAC and the standard attribute map onto them.
    pub fn load_ega_palette(&mut self) {
        for (i, d) in self.dac.iter_mut().take(64).enumerate() {
            let c = |hi: usize, lo: usize| ((i >> hi) & 1) as u8 * 42 + ((i >> lo) & 1) as u8 * 21;
            *d = [c(2, 5), c(1, 4), c(0, 3)];
        }
        const ATTR: [u8; 16] = [
            0, 1, 2, 3, 4, 5, 0x14, 7, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f,
        ];
        self.attr[..16].copy_from_slice(&ATTR);
    }

    /// The text cursor position (cell index) the CRTC holds.
    pub fn cursor(&self) -> u16 {
        (self.crtc[0x0e] as u16) << 8 | self.crtc[0x0f] as u16
    }
    /// The display start address the CRTC holds.
    pub fn start(&self) -> u16 {
        (self.crtc[0x0c] as u16) << 8 | self.crtc[0x0d] as u16
    }

    pub fn io_out(&mut self, port: u16, v: u8) {
        match port {
            0x3c0 => {
                if !self.attr_flip {
                    self.attr_idx = v;
                } else {
                    self.attr[(self.attr_idx & 0x1f) as usize] = v;
                }
                self.attr_flip = !self.attr_flip;
            }
            0x3c2 => self.misc = v,
            0x3c4 => self.seq_idx = v & 7,
            0x3c5 => self.seq[self.seq_idx as usize] = v,
            0x3c7 => {
                self.dac_r = v;
                self.dac_c = 0;
            }
            0x3c8 => {
                self.dac_w = v;
                self.dac_c = 0;
            }
            0x3c9 => {
                self.dac[self.dac_w as usize][self.dac_c as usize] = v & 0x3f;
                self.dac_c += 1;
                if self.dac_c == 3 {
                    self.dac_c = 0;
                    self.dac_w = self.dac_w.wrapping_add(1);
                }
            }
            0x3ce => self.gc_idx = v & 0xf,
            0x3cf => self.gc[self.gc_idx as usize] = v,
            0x3b4 | 0x3d4 => self.crtc_idx = v & 0x1f,
            0x3b5 | 0x3d5 => self.crtc[self.crtc_idx as usize] = v,
            _ => {}
        }
    }

    /// `retrace` is the vertical retrace state, `display` the display-enable
    /// toggle, both from the virtual clock.
    pub fn io_in(&mut self, port: u16, retrace: bool, display: bool) -> u8 {
        match port {
            0x3c0 => self.attr_idx,
            0x3c1 => self.attr[(self.attr_idx & 0x1f) as usize],
            0x3c4 => self.seq_idx,
            0x3c5 => self.seq[self.seq_idx as usize],
            0x3c7 => 0,
            0x3c8 => self.dac_w,
            0x3c9 => {
                let v = self.dac[self.dac_r as usize][self.dac_c as usize];
                self.dac_c += 1;
                if self.dac_c == 3 {
                    self.dac_c = 0;
                    self.dac_r = self.dac_r.wrapping_add(1);
                }
                v
            }
            0x3cc => self.misc,
            0x3ce => self.gc_idx,
            0x3cf => self.gc[self.gc_idx as usize],
            0x3b4 | 0x3d4 => self.crtc_idx,
            0x3b5 | 0x3d5 => self.crtc[self.crtc_idx as usize],
            0x3ba | 0x3da => {
                self.attr_flip = false;
                (retrace as u8) << 3 | (display || retrace) as u8
            }
            _ => 0xff,
        }
    }
}

impl Default for Vga {
    fn default() -> Self {
        Self::new()
    }
}
