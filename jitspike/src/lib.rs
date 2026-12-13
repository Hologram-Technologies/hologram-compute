//! Spike harness: boot the pinned devcontainer Linux on the emulator core, natively or as wasm32.
use hologram_emulator::emulator::{Emulator, Halt};
use hologram_emulator::machine::MachineSpec;

pub struct Boot {
    pub emu: Emulator,
    cursor: usize,
    pub tail: Vec<u8>,
}
const QUERY: &[u8] = b"\x1b[6n";
impl Boot {
    pub fn new(kernel: &[u8], rootfs: Vec<u8>) -> Boot {
        let emu = MachineSpec::devcontainer()
            .boot_workspace(kernel, rootfs, &[])
            .expect("boot");
        Boot {
            emu,
            cursor: 0,
            tail: Vec::new(),
        }
    }
    /// One chunk, as machine/build.mjs drives it: run, read the new console bytes, answer a cursor query.
    /// Returns 1 at a prompt, 2 if halted, 0 otherwise.
    pub fn chunk(&mut self, steps: u64) -> u32 {
        if !matches!(self.emu.run(steps), Halt::OutOfBudget) {
            return 2;
        }
        let con = self.emu.console();
        let delta = con[self.cursor..].to_vec();
        self.cursor = con.len();
        let asked = delta.windows(QUERY.len()).any(|w| w == QUERY);
        let mut kept = delta;
        if asked {
            let mut out = Vec::new();
            let mut i = 0;
            while i < kept.len() {
                if kept[i..].starts_with(QUERY) {
                    i += QUERY.len();
                } else {
                    out.push(kept[i]);
                    i += 1;
                }
            }
            kept = out;
            self.emu.feed_console(b"\x1b[1;1R");
        }
        self.tail.extend_from_slice(&kept);
        if self.tail.len() > 4096 {
            let cut = self.tail.len() - 2048;
            self.tail.drain(..cut);
        }
        let t = &self.tail;
        let n = t.len();
        if n >= 2 && t[n - 1] == b' ' && (t[n - 2] == b'#' || t[n - 2] == b'$') {
            1
        } else {
            0
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::Boot;
    static mut BOOT: Option<Boot> = None;
    static mut SNAP: Vec<u8> = Vec::new();
    #[no_mangle]
    pub extern "C" fn alloc(n: usize) -> *mut u8 {
        let mut v = Vec::<u8>::with_capacity(n);
        let p = v.as_mut_ptr();
        core::mem::forget(v);
        p
    }
    #[no_mangle]
    pub unsafe extern "C" fn boot(k: *mut u8, kn: usize, r: *mut u8, rn: usize) {
        let kernel = Vec::from_raw_parts(k, kn, kn);
        let rootfs = Vec::from_raw_parts(r, rn, rn);
        BOOT = Some(Boot::new(&kernel, rootfs));
    }
    #[no_mangle]
    pub unsafe extern "C" fn chunk(steps: f64) -> u32 {
        (*core::ptr::addr_of_mut!(BOOT))
            .as_mut()
            .unwrap()
            .chunk(steps as u64)
    }
    #[no_mangle]
    pub unsafe extern "C" fn snapshot() -> *const u8 {
        SNAP = (*core::ptr::addr_of!(BOOT))
            .as_ref()
            .unwrap()
            .emu
            .snapshot();
        (*core::ptr::addr_of!(SNAP)).as_ptr()
    }
    #[no_mangle]
    pub unsafe extern "C" fn enable_jit() {
        (*core::ptr::addr_of_mut!(BOOT))
            .as_mut()
            .unwrap()
            .emu
            .enable_jit()
    }
    #[no_mangle]
    pub unsafe extern "C" fn jit_stat(i: usize) -> f64 {
        (*core::ptr::addr_of!(BOOT))
            .as_ref()
            .unwrap()
            .emu
            .jit_stats()[i] as f64
    }
    #[no_mangle]
    pub unsafe extern "C" fn feed(p: *mut u8, n: usize) {
        let v = Vec::from_raw_parts(p, n, n);
        (*core::ptr::addr_of_mut!(BOOT))
            .as_mut()
            .unwrap()
            .emu
            .feed_console(&v)
    }
    #[no_mangle]
    pub unsafe extern "C" fn tail_ptr() -> *const u8 {
        (*core::ptr::addr_of!(BOOT)).as_ref().unwrap().tail.as_ptr()
    }
    #[no_mangle]
    pub unsafe extern "C" fn tail_len() -> usize {
        (*core::ptr::addr_of!(BOOT)).as_ref().unwrap().tail.len()
    }
    #[no_mangle]
    pub unsafe extern "C" fn snapshot_len() -> usize {
        (*core::ptr::addr_of!(SNAP)).len()
    }
}
