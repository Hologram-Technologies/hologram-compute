//! The legacy PC in the browser: a 16/32-bit IA-32 machine with a BIOS the host
//! answers, for the DOS, Windows and hobby-OS images of the Hologram app shelf.
//!
//! A page boots a disk image, or resumes a snapshot by name, and drives the
//! machine one frame at a time: `runFor` advances virtual time, `frame` returns
//! the screen as RGBA, `key` feeds scan codes. Every piece of a named disk or
//! snapshot is fetched through the page's own function and checked against its
//! BLAKE3 name before the machine sees it.

use holospaces::emulator::pc::named::{self, Fetch, Name, NamedDisk, Region};
use holospaces::emulator::pc::{BootDrive, Machine, Stop};
use wasm_bindgen::prelude::*;

/// Asks the page's `fetch(nameHex) -> Uint8Array | undefined` for a piece.
struct JsFetch(js_sys::Function);

impl Fetch for JsFetch {
    fn fetch(&mut self, n: &Name) -> Option<Vec<u8>> {
        let v = self.0.call1(&JsValue::NULL, &JsValue::from_str(&named::hex(n))).ok()?;
        if v.is_undefined() || v.is_null() {
            return None;
        }
        Some(js_sys::Uint8Array::new(&v).to_vec())
    }
}

fn drive_of(s: &str) -> Result<BootDrive, JsValue> {
    match s {
        "fda" | "floppy" => Ok(BootDrive::Floppy),
        "hda" | "hard" => Ok(BootDrive::Hard),
        "cdrom" | "cd" => Ok(BootDrive::Cdrom),
        _ => Err(JsValue::from_str("drive is fda, hda or cdrom")),
    }
}

/// A legacy PC.
#[wasm_bindgen]
pub struct LegacyPc {
    m: Machine,
    rgba: Vec<u8>,
}

#[wasm_bindgen]
impl LegacyPc {
    /// A machine with `ram_mib` MiB of memory and no disks.
    #[wasm_bindgen(constructor)]
    pub fn new(ram_mib: u32) -> LegacyPc {
        LegacyPc { m: Machine::new(ram_mib), rgba: Vec::new() }
    }

    /// Attach a whole image held by the page.
    #[wasm_bindgen(js_name = attachImage)]
    pub fn attach_image(&mut self, drive: &str, bytes: Vec<u8>) -> Result<(), JsValue> {
        let len = bytes.len() as u64;
        match drive_of(drive)? {
            BootDrive::Floppy => self.m.attach_floppy(len, Box::new(bytes)),
            BootDrive::Hard => self.m.attach_hard(len, Box::new(bytes)),
            BootDrive::Cdrom => self.m.attach_cdrom(len, Box::new(bytes)),
        }
        Ok(())
    }

    /// Attach a disk by the root of its named region: each block is fetched
    /// through `fetch` when the guest first reaches it, and checked.
    #[wasm_bindgen(js_name = attachNamed)]
    pub fn attach_named(&mut self, drive: &str, root: &[u8], fetch: js_sys::Function) -> Result<(), JsValue> {
        let region = Region::decode(root).ok_or_else(|| JsValue::from_str("not a region root"))?;
        let len = region.len;
        let disk = Box::new(NamedDisk::new(region, JsFetch(fetch)));
        match drive_of(drive)? {
            BootDrive::Floppy => self.m.attach_floppy(len, disk),
            BootDrive::Hard => self.m.attach_hard(len, disk),
            BootDrive::Cdrom => self.m.attach_cdrom(len, disk),
        }
        Ok(())
    }

    /// Load the 8x8 and 8x16 fonts from a VGA BIOS image the page supplies.
    #[wasm_bindgen(js_name = setFonts)]
    pub fn set_fonts(&mut self, font8: &[u8], font16: &[u8]) -> Result<(), JsValue> {
        let f8: &[u8; 2048] = font8.try_into().map_err(|_| JsValue::from_str("font8 is 2048 bytes"))?;
        let f16: &[u8; 4096] = font16.try_into().map_err(|_| JsValue::from_str("font16 is 4096 bytes"))?;
        self.m.set_fonts(f8, f16);
        Ok(())
    }

    /// The wall-clock time the machine's clock starts at, in Unix seconds.
    #[wasm_bindgen(js_name = setEpoch)]
    pub fn set_epoch(&mut self, unix_secs: f64) {
        self.m.set_epoch(unix_secs as u64);
    }

    /// The processor's speed in millions of instructions per virtual second.
    #[wasm_bindgen(js_name = setSpeed)]
    pub fn set_speed(&mut self, mips: u32) {
        self.m.set_speed(mips);
    }

    /// Boot from `drive`.
    #[wasm_bindgen(js_name = powerOn)]
    pub fn power_on(&mut self, drive: &str) -> Result<(), JsValue> {
        self.m.power_on(drive_of(drive)?);
        Ok(())
    }

    /// Advance up to `ms` of virtual time or `max_insns` instructions. Returns
    /// "budget", "halted" (waiting with interrupts off) or "triple-fault".
    #[wasm_bindgen(js_name = runFor)]
    pub fn run_for(&mut self, ms: f64, max_insns: f64) -> String {
        match self.m.run_for((ms * 1e6) as u64, max_insns as u64) {
            Stop::Budget => "budget",
            Stop::Halted => "halted",
            Stop::TripleFault => "triple-fault",
        }
        .into()
    }

    /// Press (`down`) or release a key by its set-1 scan code.
    pub fn key(&mut self, scancode: u8, down: bool) {
        self.m.key(scancode, down);
    }

    /// Type text as key presses (US layout).
    #[wasm_bindgen(js_name = typeText)]
    pub fn type_text(&mut self, s: &str) {
        self.m.type_text(s);
    }

    /// The text screen, or "" in a graphics mode.
    #[wasm_bindgen(js_name = screenText)]
    pub fn screen_text(&self) -> String {
        self.m.screen_text()
    }

    /// Draw the screen; returns `[width, height]`. The pixels are then in
    /// `frameRgba()`, ready for an `ImageData`.
    pub fn frame(&mut self) -> Vec<u32> {
        let (w, h, rgb) = self.m.framebuffer();
        self.rgba.clear();
        self.rgba.reserve(rgb.len() / 3 * 4);
        for p in rgb.chunks_exact(3) {
            self.rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        vec![w, h]
    }

    /// The RGBA pixels of the last `frame()`.
    #[wasm_bindgen(js_name = frameRgba)]
    pub fn frame_rgba(&self) -> Vec<u8> {
        self.rgba.clone()
    }

    /// Instructions retired so far.
    pub fn instructions(&self) -> f64 {
        self.m.cpu.insns as f64
    }

    /// Virtual time so far, in milliseconds.
    #[wasm_bindgen(js_name = virtualMs)]
    pub fn virtual_ms(&self) -> f64 {
        self.m.board.clock_ns as f64 / 1e6
    }

    /// Suspend: `{ root, name, pieces: Map<nameHex, Uint8Array> }`.
    pub fn snapshot(&self) -> Result<JsValue, JsValue> {
        let (root, pieces) = self.m.snapshot();
        let map = js_sys::Map::new();
        for (n, b) in pieces {
            map.set(&JsValue::from_str(&named::hex(&n)), &js_sys::Uint8Array::from(b.as_slice()));
        }
        let o = js_sys::Object::new();
        js_sys::Reflect::set(&o, &"name".into(), &JsValue::from_str(&named::hex(&named::name_of(&root))))?;
        js_sys::Reflect::set(&o, &"root".into(), &js_sys::Uint8Array::from(root.as_slice()))?;
        js_sys::Reflect::set(&o, &"pieces".into(), &map)?;
        Ok(o.into())
    }

    /// Resume a snapshot by its root, fetching every piece through `fetch` and
    /// checking it. The disks it was taken with must be attached first.
    pub fn resume(&mut self, root: &[u8], fetch: js_sys::Function) -> Result<(), JsValue> {
        self.m.resume(root, JsFetch(fetch)).map_err(|e| JsValue::from_str(&format!("{e:?}")))
    }
}
