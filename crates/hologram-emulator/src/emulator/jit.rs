//! SPIKE: a block compiler for the RISC-V core. Not production code.
//!
//! A *region* is a small group of basic blocks of guest code inside one page, reached from one entry
//! address by branches and jumps that stay in the page. A hot region is translated to one
//! WebAssembly function: branches between its blocks, and its loops, stay inside the function. The
//! host compiles regions in batches into modules that share this module's memory, and puts each
//! function in this module's function table, so a region is entered by an indirect call with no trip
//! through JavaScript.
//!
//! The rule the spike holds to: **the machine's state after N instructions is the same bytes with or
//! without it.** So a region only runs when the interpreter would have done exactly the same thing:
//!
//! - the guest bytes it spans must be the bytes it was translated from. They are compared at an entry
//!   whenever something may have changed them since the last comparison: a store into that page of
//!   memory (every store into a page that holds translated code is counted), or a device having been
//!   given guest memory. While a region runs, a store into its own bytes is refused (below), and no
//!   device runs, so they cannot change under it;
//! - it runs only while the timer cannot fire and no interrupt is deliverable (it contains no
//!   instruction that could change either), and never past the end of a `run` budget: it is handed
//!   the number of instructions it may run, and checks it before each block;
//! - a load or store is done in the compiled code only on a software-TLB hit for plain memory, which
//!   is exactly the interpreter's fast path; anything else goes to a helper that does what the
//!   interpreter does, or *refuses* — the region stops before that instruction and the interpreter
//!   takes it — on a fault, a device address, a page-crossing access, or a store into the region.
use super::*;

/// Most instructions in one basic block, and in a region.
const MAX_BLOCK: usize = 48;
const MAX_REGION: usize = 192;
/// Most basic blocks in a region.
const MAX_LEADERS: usize = 24;
/// How far before and after its entry a region may reach, in bytes.
const BEFORE: usize = 256;
const AFTER: usize = 512;
const SET_BITS: u32 = 14;
/// Entries per set: two entries that hash alike must not push each other out.
const WAYS: usize = 4;
const CACHE: usize = WAYS << SET_BITS;
/// Entries of an address before its region is translated.
const HOT: u32 = 16;
/// Regions translated per module, and how many entries may pass before a smaller batch is sent.
const BATCH: usize = 32;
const PATIENCE: u32 = 20_000;
const TABLE_STEP: u32 = 8192;

const EMPTY: u8 = 0;
const COLD: u8 = 1;
const QUEUED: u8 = 2;
const COMPILED: u8 = 3;
/// Starts with an instruction that is not translated.
const DEAD: u8 = 4;

#[link(wasm_import_module = "env")]
extern "C" {
    /// Grow this module's function table by `n` slots; returns the first new slot.
    fn jit_grow(n: u32) -> u32;
    /// Compile and instantiate a module of `count` regions, exported as "00", "01", …, and put them
    /// in this module's function table from `slot` on.
    fn jit_install(ptr: *const u8, len: usize, slot: u32, count: u32);
}

struct Entry {
    pa: u64,
    pc: u64,
    state: u8,
    count: u32,
    func: u32,
    /// Instructions in the entry block: the least the budget must allow.
    first: u32,
    /// Where the region's bytes start in guest memory (an offset into RAM), and a copy of them.
    lo: usize,
    span: Vec<u8>,
    /// The page's store count and the device count when the bytes were last seen to match.
    gen: u32,
    dev: u32,
}

/// What compiled code reads directly. Field order is fixed.
#[repr(C)]
pub(super) struct Ctx {
    tlb_gen: u64,
    base: u64,
    /// RAM length less 8: an offset up to this may be read or written with any width.
    ram_room: u64,
    tlb_load: u32,
    tlb_store: u32,
    ram: u32,
    /// The per-page flags: translated code lives in this page.
    code: u32,
}
impl Ctx {
    pub(super) const fn zero() -> Ctx {
        Ctx {
            tlb_gen: 0,
            base: 0,
            ram_room: 0,
            tlb_load: 0,
            tlb_store: 0,
            ram: 0,
            code: 0,
        }
    }
}
const CTX_GEN: u64 = 0;
const CTX_BASE: u64 = 8;
const CTX_ROOM: u64 = 16;
const CTX_TLB_LOAD: u64 = 24;
const CTX_TLB_STORE: u64 = 28;
const CTX_RAM: u64 = 32;
const CTX_CODE: u64 = 36;
/// Slots in the small table that remembers which entry an address had last time.
const FRONT: usize = 4096;

pub(super) struct Jit {
    cache: Vec<Entry>,
    /// Translated, not yet sent to the host: (cache index, pa, pc, function body).
    pending: Vec<(usize, u64, u64, Vec<u8>)>,
    waited: u32,
    turn: usize,
    /// pc, pa and cache index of the entry last used for a pc with these low bits.
    front: Vec<(u64, u64, u32)>,
    slot_next: u32,
    slot_end: u32,
    compiled: u64,
    calls: u64,
    instrs: u64,
    stale: u64,
}

impl Jit {
    fn new() -> Box<Jit> {
        let mut cache = Vec::with_capacity(CACHE);
        for _ in 0..CACHE {
            cache.push(Entry {
                pa: 0,
                pc: 0,
                state: EMPTY,
                count: 0,
                func: 0,
                first: 0,
                lo: 0,
                span: Vec::new(),
                gen: 0,
                dev: 0,
            });
        }
        Box::new(Jit {
            cache,
            pending: Vec::new(),
            waited: 0,
            turn: 0,
            front: vec![(0, 0, 0); FRONT],
            slot_next: 0,
            slot_end: 0,
            compiled: 0,
            calls: 0,
            instrs: 0,
            stale: 0,
        })
    }
}

// ── a very small WebAssembly writer ──
struct W(Vec<u8>);
impl W {
    fn b(&mut self, x: u8) {
        self.0.push(x);
    }
    fn bs(&mut self, x: &[u8]) {
        self.0.extend_from_slice(x);
    }
    fn u(&mut self, mut v: u64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.0.push(byte);
                break;
            }
            self.0.push(byte | 0x80);
        }
    }
    fn s(&mut self, mut v: i64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            let done = (v == 0 && byte & 0x40 == 0) || (v == -1 && byte & 0x40 != 0);
            if done {
                self.0.push(byte);
                break;
            }
            self.0.push(byte | 0x80);
        }
    }
    fn i32c(&mut self, v: i32) {
        self.b(0x41);
        self.s(i64::from(v));
    }
    fn i64c(&mut self, v: u64) {
        self.b(0x42);
        self.s(v as i64);
    }
    fn get(&mut self, local: u8) {
        self.b(0x20);
        self.b(local);
    }
    fn set(&mut self, local: u8) {
        self.b(0x21);
        self.b(local);
    }
    /// A memory instruction with no alignment promise.
    fn mem(&mut self, op: u8, offset: u64) {
        self.b(op);
        self.u(0);
        self.u(offset);
    }
}

// Function locals. 0..=2 are the parameters.
const HART: u8 = 0;
const EMU: u8 = 1;
const BUDGET: u8 = 2;
/// Instructions done in blocks already finished.
const CNT: u8 = 3;
/// The block to run next.
const BLK: u8 = 4;
/// A guest address, and its offset into RAM.
const ADDR: u8 = 5;
const OFF: u8 = 6;
/// A software-TLB entry.
const TLB: u8 = 7;

/// Where compiled code finds things: registers and pc relative to the hart, the context relative to
/// the emulator.
#[derive(Clone, Copy)]
struct Layout {
    x: u64,
    pc: u64,
    ctx: u64,
}

struct Gen<'a> {
    w: &'a mut W,
    at: Layout,
}
impl Gen<'_> {
    /// Push register `r`.
    fn reg(&mut self, r: u32) {
        if r == 0 {
            self.w.i64c(0);
            return;
        }
        self.w.get(HART);
        self.w.b(0x29);
        self.w.u(3);
        self.w.u(self.at.x + 8 * u64::from(r));
    }
    /// Write register `rd` with the value `value` pushes (nothing is emitted for x0).
    fn set(&mut self, rd: u32, value: impl FnOnce(&mut Self)) {
        if rd == 0 {
            return;
        }
        self.w.get(HART);
        value(self);
        self.w.b(0x37);
        self.w.u(3);
        self.w.u(self.at.x + 8 * u64::from(rd));
    }
    fn set_pc(&mut self, pc: u64) {
        self.w.get(HART);
        self.w.i64c(pc);
        self.w.b(0x37);
        self.w.u(3);
        self.w.u(self.at.pc);
    }
    /// Return, with the instructions of finished blocks plus `done` of this one.
    fn ret(&mut self, done: usize) {
        self.w.get(CNT);
        if done != 0 {
            self.w.i32c(done as i32);
            self.w.b(0x6a);
        }
        self.w.b(0x0f);
    }
    /// A helper refused (its status is on the stack): leave before this instruction.
    fn leave_if(&mut self, pc: u64, done: usize) {
        self.w.b(0x04);
        self.w.b(0x40);
        self.set_pc(pc);
        self.ret(done);
        self.w.b(0x0b);
    }
    /// The address is in ADDR. Find its TLB entry and leave on the stack whether it is a hit for an
    /// access of `width` bytes that stays in its page.
    fn tlb_hit(&mut self, table: u64, width: u64) {
        let c = self.at.ctx;
        self.w.get(EMU);
        self.w.mem(0x28, c + table);
        self.w.get(ADDR);
        self.w.i64c(12);
        self.w.b(0x88);
        self.w.b(0xa7);
        self.w.i32c(TLB_MASK as i32);
        self.w.b(0x71);
        self.w.i32c(24);
        self.w.b(0x6c);
        self.w.b(0x6a);
        self.w.b(0x22);
        self.w.b(TLB);
        self.w.mem(0x29, 0);
        self.w.get(ADDR);
        self.w.i64c(12);
        self.w.b(0x88);
        self.w.b(0x51);
        self.w.get(TLB);
        self.w.mem(0x29, 16);
        self.w.get(EMU);
        self.w.mem(0x29, c + CTX_GEN);
        self.w.b(0x51);
        self.w.b(0x71);
        self.w.get(ADDR);
        self.w.i64c(0xfff);
        self.w.b(0x83);
        self.w.i64c(0x1000 - width);
        self.w.b(0x58);
        self.w.b(0x71);
    }
    /// After a hit: OFF = the physical address less RAM's base; leaves on the stack whether that is
    /// outside RAM.
    fn off_outside(&mut self) {
        let c = self.at.ctx;
        self.w.get(TLB);
        self.w.mem(0x29, 8);
        self.w.get(ADDR);
        self.w.i64c(0xfff);
        self.w.b(0x83);
        self.w.b(0x84);
        self.w.get(EMU);
        self.w.mem(0x29, c + CTX_BASE);
        self.w.b(0x7d);
        self.w.b(0x22);
        self.w.b(OFF);
        self.w.get(EMU);
        self.w.mem(0x29, c + CTX_ROOM);
        self.w.b(0x56);
    }
    /// Push the host address of RAM at OFF.
    fn host(&mut self) {
        let c = self.at.ctx;
        self.w.get(EMU);
        self.w.mem(0x28, c + CTX_RAM);
        self.w.get(OFF);
        self.w.b(0xa7);
        self.w.b(0x6a);
    }
}

/// Translate one instruction that is not a jump or branch, exactly as `Emulator::exec` executes it.
/// `done` is how many instructions of its block precede it. False: not translated, nothing emitted.
fn straight(g: &mut Gen, inst: u32, pc: u64, done: usize) -> bool {
    let opcode = inst & 0x7f;
    let rd = (inst >> 7) & 0x1f;
    let rs1 = (inst >> 15) & 0x1f;
    let rs2 = (inst >> 20) & 0x1f;
    let funct3 = (inst >> 12) & 0x7;
    let funct7 = (inst >> 25) & 0x7f;
    match opcode {
        0x37 => g.set(rd, |g| g.w.i64c(sext(u_imm(inst), 32))),
        0x17 => g.set(rd, |g| g.w.i64c(pc.wrapping_add(sext(u_imm(inst), 32)))),
        0x03 => {
            let (width, op) = match funct3 {
                0 => (1, 0x30),
                1 => (2, 0x32),
                2 => (4, 0x34),
                3 => (8, 0x29),
                4 => (1, 0x31),
                5 => (2, 0x33),
                6 => (4, 0x35),
                _ => return false,
            };
            g.reg(rs1);
            g.w.i64c(i_imm(inst));
            g.w.b(0x7c);
            g.w.set(ADDR);
            g.w.b(0x02);
            g.w.b(0x40); // done
            g.w.b(0x02);
            g.w.b(0x40); // slow
            if rd == 0 {
                // Nothing to write, but a fault must still be taken: the helper decides.
                g.w.b(0x0c);
                g.w.u(0);
            } else {
                g.tlb_hit(CTX_TLB_LOAD, width);
                g.w.b(0x45);
                g.w.b(0x0d);
                g.w.u(0);
                g.off_outside();
                g.w.b(0x0d);
                g.w.u(0);
                g.set(rd, |g| {
                    g.host();
                    g.w.mem(op, 0);
                });
                g.w.b(0x0c);
                g.w.u(1);
            }
            g.w.b(0x0b);
            g.w.get(EMU);
            g.w.get(ADDR);
            g.w.i32c(funct3 as i32);
            g.w.i32c(rd as i32);
            g.w.b(0x10);
            g.w.u(0);
            g.leave_if(pc, done);
            g.w.b(0x0b);
        }
        0x23 => {
            let (width, op) = match funct3 {
                0 => (1, 0x3c),
                1 => (2, 0x3d),
                2 => (4, 0x3e),
                3 => (8, 0x37),
                _ => return false,
            };
            g.reg(rs1);
            g.w.i64c(s_imm(inst));
            g.w.b(0x7c);
            g.w.set(ADDR);
            g.w.b(0x02);
            g.w.b(0x40); // done
            g.w.b(0x02);
            g.w.b(0x40); // slow
            g.tlb_hit(CTX_TLB_STORE, width);
            g.w.b(0x45);
            g.w.b(0x0d);
            g.w.u(0);
            g.off_outside();
            g.w.b(0x0d);
            g.w.u(0);
            // A store into a page that holds translated code (this region's, too): the helper counts
            // it, or refuses it.
            g.w.get(EMU);
            g.w.mem(0x28, g.at.ctx + CTX_CODE);
            g.w.get(OFF);
            g.w.i64c(12);
            g.w.b(0x88);
            g.w.b(0xa7);
            g.w.b(0x6a);
            g.w.mem(0x2d, 0);
            g.w.b(0x0d);
            g.w.u(0);
            g.host();
            g.reg(rs2);
            g.w.mem(op, 0);
            g.w.b(0x0c);
            g.w.u(1);
            g.w.b(0x0b);
            g.w.get(EMU);
            g.w.get(ADDR);
            g.w.i32c(funct3 as i32);
            g.reg(rs2);
            g.w.b(0x10);
            g.w.u(1);
            g.leave_if(pc, done);
            g.w.b(0x0b);
        }
        0x13 => {
            let imm = i_imm(inst);
            let shamt = u64::from((inst >> 20) & 0x3f);
            match funct3 {
                0 => g.set(rd, |g| {
                    g.reg(rs1);
                    g.w.i64c(imm);
                    g.w.b(0x7c);
                }),
                2 => g.set(rd, |g| {
                    g.reg(rs1);
                    g.w.i64c(imm);
                    g.w.b(0x53);
                    g.w.b(0xad);
                }),
                3 => g.set(rd, |g| {
                    g.reg(rs1);
                    g.w.i64c(imm);
                    g.w.b(0x54);
                    g.w.b(0xad);
                }),
                4 => g.set(rd, |g| {
                    g.reg(rs1);
                    g.w.i64c(imm);
                    g.w.b(0x85);
                }),
                6 => g.set(rd, |g| {
                    g.reg(rs1);
                    g.w.i64c(imm);
                    g.w.b(0x84);
                }),
                7 => g.set(rd, |g| {
                    g.reg(rs1);
                    g.w.i64c(imm);
                    g.w.b(0x83);
                }),
                1 => g.set(rd, |g| {
                    g.reg(rs1);
                    g.w.i64c(shamt);
                    g.w.b(0x86);
                }),
                _ => {
                    let op = if funct7 & 0x20 != 0 { 0x87 } else { 0x88 };
                    g.set(rd, |g| {
                        g.reg(rs1);
                        g.w.i64c(shamt);
                        g.w.b(op);
                    });
                }
            }
        }
        0x1b => {
            let shamt = ((inst >> 20) & 0x1f) as i32;
            let op = match funct3 {
                0 => None,
                1 => Some(0x74),
                5 => Some(if funct7 & 0x20 != 0 { 0x75 } else { 0x76 }),
                _ => return false,
            };
            g.set(rd, |g| {
                g.reg(rs1);
                g.w.b(0xa7);
                match op {
                    None => {
                        g.w.i32c(i_imm(inst) as u32 as i32);
                        g.w.b(0x6a);
                    }
                    Some(op) => {
                        g.w.i32c(shamt);
                        g.w.b(op);
                    }
                }
                g.w.b(0xac);
            });
        }
        0x33 => {
            let op = match (funct3, funct7) {
                (0, 0x01) => 0x7e, // MUL
                (0, 0x00) => 0x7c,
                (0, 0x20) => 0x7d,
                (1, 0x00) => 0x86,
                (4, 0x00) => 0x85,
                (5, 0x00) => 0x88,
                (5, 0x20) => 0x87,
                (6, 0x00) => 0x84,
                (7, 0x00) => 0x83,
                (2, 0x00) => 0x53,
                (3, 0x00) => 0x54,
                _ => return false,
            };
            let compare = matches!((funct3, funct7), (2, 0x00) | (3, 0x00));
            g.set(rd, |g| {
                g.reg(rs1);
                g.reg(rs2);
                g.w.b(op);
                if compare {
                    g.w.b(0xad);
                }
            });
        }
        0x3b => {
            let op = match (funct3, funct7) {
                (0, 0x01) => 0x6c, // MULW
                (0, 0x00) => 0x6a,
                (0, 0x20) => 0x6b,
                (1, 0x00) => 0x74,
                (5, 0x00) => 0x76,
                (5, 0x20) => 0x75,
                _ => return false,
            };
            g.set(rd, |g| {
                g.reg(rs1);
                g.w.b(0xa7);
                g.reg(rs2);
                g.w.b(0xa7);
                g.w.b(op);
                g.w.b(0xac);
            });
        }
        _ => return false,
    }
    true
}

/// How a basic block ends. Offsets are within the page.
#[derive(Clone, Copy)]
enum End {
    /// Leave the function for this address (an untranslated instruction, the page's end, a length
    /// limit).
    Exit(usize),
    /// Run on into the block that starts here.
    Into(usize),
    /// A conditional branch: where it goes when taken, and the next instruction.
    Branch {
        inst: u32,
        taken: u64,
        next: usize,
    },
    Jal {
        inst: u32,
        target: u64,
        next: usize,
    },
    Jalr {
        inst: u32,
        next: usize,
    },
}

/// `instrs` are the straight instructions; `count` also counts the branch or jump that ends it.
struct Basic {
    start: usize,
    instrs: Vec<(u32, usize)>,
    end: End,
    count: usize,
}

fn decode(page: &[u8], off: usize) -> Option<(u32, usize)> {
    if off + 2 > page.len() {
        return None;
    }
    let parcel = u16::from_le_bytes([page[off], page[off + 1]]);
    if parcel & 3 == 3 {
        if off + 4 > page.len() {
            return None;
        }
        Some((
            u32::from_le_bytes([page[off], page[off + 1], page[off + 2], page[off + 3]]),
            4,
        ))
    } else {
        expand_rvc(parcel).map(|i| (i, 2))
    }
}

fn branch_op(inst: u32) -> Option<u8> {
    match (inst >> 12) & 7 {
        0 => Some(0x51),
        1 => Some(0x52),
        4 => Some(0x53),
        5 => Some(0x59),
        6 => Some(0x54),
        7 => Some(0x5a),
        _ => None,
    }
}

/// Decode the basic block at page offset `start`. `stop_at` says whether an offset starts another
/// block. `page_pc` is the virtual address of the page.
fn basic(page: &[u8], page_pc: u64, start: usize, stop_at: &dyn Fn(usize) -> bool) -> Basic {
    let mut scratch = W(Vec::new());
    let mut g = Gen {
        w: &mut scratch,
        at: Layout {
            x: 0,
            pc: 0,
            ctx: 0,
        },
    };
    let mut instrs = Vec::new();
    let mut off = start;
    let end = loop {
        if instrs.len() >= MAX_BLOCK {
            break End::Exit(off);
        }
        if off != start && stop_at(off) {
            break End::Into(off);
        }
        let Some((inst, ilen)) = decode(page, off) else {
            break End::Exit(off);
        };
        let pc = page_pc + off as u64;
        let next = off + ilen;
        match inst & 0x7f {
            0x63 if branch_op(inst).is_some() => {
                break End::Branch {
                    inst,
                    taken: pc.wrapping_add(b_imm(inst)),
                    next,
                }
            }
            0x6f => {
                break End::Jal {
                    inst,
                    target: pc.wrapping_add(j_imm(inst)),
                    next,
                }
            }
            0x67 if (inst >> 12) & 7 == 0 => break End::Jalr { inst, next },
            _ => {}
        }
        g.w.0.clear();
        if !straight(&mut g, inst, pc, 0) {
            break End::Exit(off);
        }
        instrs.push((inst, off));
        off = next;
    };
    let count = instrs.len() + usize::from(!matches!(end, End::Exit(_) | End::Into(_)));
    Basic {
        start,
        instrs,
        end,
        count,
    }
}

/// The region entered at page offset `entry`: its blocks, entry first.
fn region(page: &[u8], page_pc: u64, entry: usize) -> Vec<Basic> {
    let lo = entry.saturating_sub(BEFORE);
    let hi = (entry + AFTER).min(page.len());
    let inside = |target: u64| -> Option<usize> {
        if target & !0xfff != page_pc {
            return None;
        }
        let off = (target & 0xfff) as usize;
        (off >= lo && off < hi).then_some(off)
    };
    // Find the leaders: the entry, and every place in reach a branch or jump of the region goes.
    let mut leaders = vec![entry];
    let mut next = 0;
    let mut total = 0;
    while next < leaders.len() {
        let b = basic(page, page_pc, leaders[next], &|_| false);
        next += 1;
        total += b.count;
        let room = total < MAX_REGION;
        let mut add = |off: Option<usize>| {
            if let Some(off) = off {
                if room && !leaders.contains(&off) && leaders.len() < MAX_LEADERS {
                    leaders.push(off);
                }
            }
        };
        match b.end {
            End::Branch { taken, next: n, .. } => {
                add(inside(page_pc + n as u64).filter(|_| n < page.len()));
                add(inside(taken));
            }
            End::Jal { target, .. } => add(inside(target)),
            _ => {}
        }
    }
    // Cut each block where the next one starts.
    let is_leader = |off: usize| leaders.contains(&off);
    leaders
        .iter()
        .map(|&start| basic(page, page_pc, start, &is_leader))
        .collect()
}

/// Write the function for a region.
fn function(blocks: &[Basic], page_pc: u64, at: Layout, out: &mut W) {
    let mut body = W(Vec::new());
    let mut g = Gen { w: &mut body, at };
    let n = blocks.len();
    let index_of = |target: u64| -> Option<usize> {
        if target & !0xfff != page_pc {
            return None;
        }
        blocks
            .iter()
            .position(|b| b.start == (target & 0xfff) as usize)
    };
    // Count this block's instructions, then go to the block at `target`, or leave for that address.
    // `depth` is how many constructs are open between here and the loop.
    let go = |g: &mut Gen, count: usize, target: u64, depth: usize| {
        g.w.get(CNT);
        g.w.i32c(count as i32);
        g.w.b(0x6a);
        g.w.set(CNT);
        match index_of(target) {
            Some(k) => {
                g.w.i32c(k as i32);
                g.w.set(BLK);
                g.w.b(0x0c);
                g.w.u(depth as u64);
            }
            None => {
                g.set_pc(target);
                g.ret(0);
            }
        }
    };
    g.w.b(0x03);
    g.w.b(0x40);
    for _ in 0..n {
        g.w.b(0x02);
        g.w.b(0x40);
    }
    g.w.get(BLK);
    g.w.b(0x0e);
    g.w.u(n as u64);
    for k in 0..n {
        g.w.u(k as u64);
    }
    g.w.u(0);
    for (k, b) in blocks.iter().enumerate() {
        g.w.b(0x0b);
        let depth = n - 1 - k;
        // The whole block must fit in what may still run.
        g.w.get(CNT);
        g.w.i32c(b.count as i32);
        g.w.b(0x6a);
        g.w.get(BUDGET);
        g.w.b(0x4b);
        g.w.b(0x04);
        g.w.b(0x40);
        g.set_pc(page_pc + b.start as u64);
        g.ret(0);
        g.w.b(0x0b);
        for (i, &(inst, off)) in b.instrs.iter().enumerate() {
            let ok = straight(&mut g, inst, page_pc + off as u64, i);
            debug_assert!(ok);
        }
        match b.end {
            End::Exit(off) => {
                g.set_pc(page_pc + off as u64);
                g.ret(b.count);
            }
            End::Into(off) => go(&mut g, b.count, page_pc + off as u64, depth),
            End::Branch { inst, taken, next } => {
                let (rs1, rs2) = ((inst >> 15) & 0x1f, (inst >> 20) & 0x1f);
                g.reg(rs1);
                g.reg(rs2);
                g.w.b(branch_op(inst).unwrap());
                g.w.b(0x04);
                g.w.b(0x40);
                go(&mut g, b.count, taken, depth + 1);
                g.w.b(0x0b);
                go(&mut g, b.count, page_pc + next as u64, depth);
            }
            End::Jal { inst, target, next } => {
                g.set((inst >> 7) & 0x1f, |g| g.w.i64c(page_pc + next as u64));
                go(&mut g, b.count, target, depth);
            }
            End::Jalr { inst, next } => {
                // The target is read before rd is written: rs1 may be rd.
                g.w.get(HART);
                g.reg((inst >> 15) & 0x1f);
                g.w.i64c(i_imm(inst));
                g.w.b(0x7c);
                g.w.i64c(!1u64);
                g.w.b(0x83);
                g.w.b(0x37);
                g.w.u(3);
                g.w.u(at.pc);
                g.set((inst >> 7) & 0x1f, |g| g.w.i64c(page_pc + next as u64));
                g.ret(b.count);
            }
        }
    }
    g.w.b(0x0b); // the loop
    g.w.b(0x00); // not reached
    g.w.b(0x0b);
    // locals: CNT, BLK (i32); ADDR, OFF (i64); TLB (i32)
    let locals = [3u8, 2, 0x7f, 2, 0x7e, 1, 0x7f];
    out.u((body.0.len() + locals.len()) as u64);
    out.bs(&locals);
    out.bs(&body.0);
}

/// Byte equality, eight at a time (the library routine is a byte loop on this target).
#[inline]
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    let (mut x, mut y) = (a.chunks_exact(8), b.chunks_exact(8));
    for (p, q) in (&mut x).zip(&mut y) {
        if u64::from_le_bytes(p.try_into().unwrap()) != u64::from_le_bytes(q.try_into().unwrap()) {
            return false;
        }
    }
    x.remainder() == y.remainder()
}

fn section(module: &mut W, id: u8, content: &W) {
    module.b(id);
    module.u(content.0.len() as u64);
    module.bs(&content.0);
}

impl Emulator {
    /// Turn the block compiler on (spike). It stays off where its assumptions do not hold.
    pub fn enable_jit(&mut self) {
        if self.base < DEVICE_MMIO_END || self.ram.len() < 0x2000 {
            return;
        }
        self.jit_ctx.base = self.base;
        self.jit_ctx.ram_room = self.ram.len() as u64 - 8;
        self.jit_ctx.ram = self.ram.as_ptr() as u32;
        self.jit_ctx.tlb_load = self.tlb[Access::Load as usize].as_ptr() as u32;
        self.jit_ctx.tlb_store = self.tlb[Access::Store as usize].as_ptr() as u32;
        let pages = self.ram.len().div_ceil(0x1000);
        self.jit_code = vec![0; pages];
        self.jit_page_gen = vec![0; pages];
        self.jit_ctx.code = self.jit_code.as_ptr() as u32;
        self.jit = Some(Jit::new());
    }
    /// compiled regions, region entries, instructions run in regions, entries found stale.
    pub fn jit_stats(&self) -> [u64; 4] {
        self.jit
            .as_ref()
            .map_or([0; 4], |j| [j.compiled, j.calls, j.instrs, j.stale])
    }

    /// Something stored into RAM at offset `o`. If translated code lives in that page, its regions
    /// must compare their bytes again before they run.
    #[inline]
    pub(super) fn jit_wrote(&mut self, o: usize) {
        let page = o >> 12;
        if self.jit_code.get(page).is_some_and(|&flag| flag != 0) {
            self.jit_page_gen[page] = self.jit_page_gen[page].wrapping_add(1);
        }
    }

    fn jit_layout(&self) -> Layout {
        let hart = core::ptr::addr_of!(self.hart) as usize;
        Layout {
            x: (core::ptr::addr_of!(self.hart.x) as usize - hart) as u64,
            pc: (core::ptr::addr_of!(self.hart.pc) as usize - hart) as u64,
            ctx: (core::ptr::addr_of!(self.jit_ctx) as usize - self as *const Self as usize) as u64,
        }
    }

    /// Send the translated regions to the host as one module.
    fn jit_flush(&mut self, jit: &mut Jit) {
        jit.waited = 0;
        let pending = core::mem::take(&mut jit.pending);
        if pending.is_empty() {
            return;
        }
        let count = pending.len();
        if jit.slot_next + count as u32 > jit.slot_end {
            // SAFETY: a host import with no memory arguments.
            let first = unsafe { jit_grow(TABLE_STEP) };
            jit.slot_next = first;
            jit.slot_end = first + TABLE_STEP;
        }
        let mut m = W(Vec::new());
        m.bs(&[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
        // types: 0 region (hart, emulator, budget)->done; 1 load (emu, addr, funct3, rd)->refused;
        // 2 store (emu, addr, funct3, value)->refused
        let mut t = W(Vec::new());
        t.u(3);
        t.bs(&[0x60, 3, 0x7f, 0x7f, 0x7f, 1, 0x7f]);
        t.bs(&[0x60, 4, 0x7f, 0x7e, 0x7f, 0x7f, 1, 0x7f]);
        t.bs(&[0x60, 4, 0x7f, 0x7e, 0x7f, 0x7e, 1, 0x7f]);
        section(&mut m, 1, &t);
        // imports from "e": l (load helper), s (store helper), m (memory)
        let mut i = W(Vec::new());
        i.u(3);
        i.bs(&[1, b'e', 1, b'l', 0x00, 1]);
        i.bs(&[1, b'e', 1, b's', 0x00, 2]);
        i.bs(&[1, b'e', 1, b'm', 0x02, 0x00, 0]);
        section(&mut m, 2, &i);
        let mut f = W(Vec::new());
        f.u(count as u64);
        for _ in 0..count {
            f.u(0);
        }
        section(&mut m, 3, &f);
        // Each region is exported under its number. (Sharing the table with every module instead
        // makes the engine keep a copy of the table per module.)
        let mut e = W(Vec::new());
        e.u(count as u64);
        for k in 0..count {
            e.u(2);
            e.bs(&[b'0' + (k / 10) as u8, b'0' + (k % 10) as u8]);
            e.b(0x00);
            e.u(2 + k as u64);
        }
        section(&mut m, 7, &e);
        let mut c = W(Vec::new());
        c.u(count as u64);
        for (_, _, _, body) in &pending {
            c.bs(body);
        }
        section(&mut m, 10, &c);
        // SAFETY: the host reads `len` bytes at `ptr` during the call only.
        unsafe { jit_install(m.0.as_ptr(), m.0.len(), jit.slot_next, count as u32) };
        for (k, (index, pa, pc, _)) in pending.iter().enumerate() {
            let entry = &mut jit.cache[*index];
            // The entry may have been given to another address since.
            if entry.state == QUEUED && entry.pa == *pa && entry.pc == *pc {
                entry.func = jit.slot_next + k as u32;
                entry.state = COMPILED;
            }
        }
        jit.slot_next += count as u32;
        jit.compiled += count as u64;
    }

    /// Translate the region entered at `pc` (physical `pa`) into the pending batch.
    fn jit_translate(&mut self, jit: &mut Jit, index: usize, pa: u64, pc: u64) {
        let page_off = ((pa & !0xfff) - self.base) as usize;
        let page = &self.ram[page_off..page_off + 0x1000];
        let page_pc = pc & !0xfff;
        let entry_off = (pc & 0xfff) as usize;
        let blocks = region(page, page_pc, entry_off);
        let entry = &mut jit.cache[index];
        if blocks[0].count == 0 {
            // Remember the bytes, so the entry is looked at again if they change.
            entry.state = DEAD;
            entry.lo = page_off + entry_off;
            entry.span = page[entry_off..(entry_off + 4).min(0x1000)].to_vec();
            entry.gen = self.jit_page_gen[page_off >> 12];
            entry.dev = self.jit_dev;
            self.jit_code[page_off >> 12] = 1;
            return;
        }
        let end_of = |b: &Basic| match b.end {
            End::Exit(off) | End::Into(off) => off,
            End::Branch { next, .. } | End::Jal { next, .. } | End::Jalr { next, .. } => next,
        };
        let lo = blocks.iter().map(|b| b.start).min().unwrap();
        let hi = blocks
            .iter()
            .map(end_of)
            .max()
            .unwrap()
            .max(lo + 2)
            .min(0x1000);
        entry.state = QUEUED;
        entry.first = blocks[0].count as u32;
        entry.lo = page_off + lo;
        entry.span = page[lo..hi].to_vec();
        entry.gen = self.jit_page_gen[page_off >> 12];
        entry.dev = self.jit_dev;
        self.jit_code[page_off >> 12] = 1;
        let at = self.jit_layout();
        let mut body = W(Vec::new());
        function(&blocks, page_pc, at, &mut body);
        jit.pending.push((index, pa, pc, body.0));
        if jit.pending.len() >= BATCH {
            self.jit_flush(jit);
        }
    }

    /// Run the region at the current pc if that is exactly what the interpreter would do for its
    /// instructions. Called after this instruction's own tick and interrupt check. Returns how many
    /// instructions ran (0: none, interpret this one).
    fn jit_try(&mut self, left: u64) -> u64 {
        if self.htif.is_some() || self.virtionet.is_some() {
            return 0;
        }
        let pc = self.hart.pc;
        let vpn = pc >> 12;
        let slot = self.tlb[Access::Fetch as usize][(vpn & TLB_MASK) as usize];
        if slot.gen != self.tlb_gen || slot.tag != vpn {
            return 0;
        }
        let pa = slot.frame | (pc & 0xfff);
        let page = pa & !0xfff;
        if page < self.base || (page - self.base) as usize + 0x1000 > self.ram.len() {
            return 0;
        }
        let Some(mut jit) = self.jit.take() else {
            return 0;
        };
        let front = ((pc >> 1) as usize) & (FRONT - 1);
        let (fpc, fpa, findex) = jit.front[front];
        let remembered = fpc == pc && fpa == pa && {
            let e = &jit.cache[findex as usize];
            e.state != EMPTY && e.pa == pa && e.pc == pc
        };
        let set = ((((pa >> 1) ^ pc.rotate_left(23)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            >> (64 - SET_BITS)) as usize)
            * WAYS;
        let found = if remembered {
            Some(findex as usize - set)
        } else {
            jit.cache[set..set + WAYS]
                .iter()
                .position(|e| e.state != EMPTY && e.pa == pa && e.pc == pc)
        };
        let index = match found {
            Some(way) => set + way,
            None => {
                // Take an empty way, else one not translated, else take turns.
                let ways = &jit.cache[set..set + WAYS];
                let way = match ways
                    .iter()
                    .position(|e| e.state == EMPTY)
                    .or_else(|| ways.iter().position(|e| e.state != COMPILED))
                {
                    Some(way) => way,
                    None => {
                        jit.turn = jit.turn.wrapping_add(1);
                        jit.turn % WAYS
                    }
                };
                let e = &mut jit.cache[set + way];
                e.pa = pa;
                e.pc = pc;
                e.state = COLD;
                e.count = 0;
                e.span = Vec::new();
                set + way
            }
        };
        jit.front[front] = (pc, pa, index as u32);
        if !jit.pending.is_empty() {
            jit.waited += 1;
            if jit.waited > PATIENCE {
                self.jit_flush(&mut jit);
            }
        }
        let ran = 'run: {
            if jit.cache[index].state == COLD {
                jit.cache[index].count += 1;
                if jit.cache[index].count >= HOT {
                    self.jit_translate(&mut jit, index, pa, pc);
                }
                break 'run 0;
            }
            let e = &mut jit.cache[index];
            // The bytes the region (or the refusal) was made from must still be there. They are
            // looked at again only if a store or a device may have touched them since.
            let page = e.lo >> 12;
            if e.gen != self.jit_page_gen[page] || e.dev != self.jit_dev {
                if !same_bytes(&self.ram[e.lo..e.lo + e.span.len()], &e.span) {
                    e.state = COLD;
                    e.count = 0;
                    e.span = Vec::new();
                    jit.stale += 1;
                    break 'run 0;
                }
                e.gen = self.jit_page_gen[page];
                e.dev = self.jit_dev;
            }
            if e.state != COMPILED {
                break 'run 0;
            }
            // The first instruction's tick is done. The timer must not change state in the others, and
            // the run's budget must not be passed: `budget` is how many instructions may run.
            let (now, cmp) = (self.mtime, self.mtimecmp);
            let headroom = if cmp == 0 || now >= cmp {
                u64::MAX
            } else {
                cmp - now
            };
            let budget = left.min(headroom).min(1 << 30);
            if u64::from(e.first) > budget {
                break 'run 0;
            }
            self.jit_lo = self.base + e.lo as u64;
            self.jit_hi = self.jit_lo + e.span.len() as u64;
            self.jit_ctx.tlb_gen = self.tlb_gen;
            // SAFETY: `func` is a slot of this module's function table holding a region function of
            // exactly this type, installed by `jit_flush`.
            let f: extern "C" fn(*mut Hart, *mut Emulator, u32) -> u32 =
                unsafe { core::mem::transmute(e.func as usize) };
            let me: *mut Emulator = self;
            // SAFETY: the region reads and writes only through these pointers and the helpers.
            let k = u64::from(f(
                unsafe { core::ptr::addr_of_mut!((*me).hart) },
                me,
                budget as u32,
            ));
            jit.calls += 1;
            jit.instrs += k;
            k
        };
        self.jit = Some(jit);
        ran
    }

    /// `run`, with regions.
    pub(super) fn run_jit(&mut self, max_steps: u64) -> Halt {
        let mut left = max_steps;
        // True when the last thing run was a region: nothing a tick or the interrupt check reads has
        // changed since they last ran, except the time. Unless the timer fires on this very tick,
        // they would do nothing but advance the time.
        let mut quiet = false;
        while left > 0 {
            if quiet && self.mtime.wrapping_add(1) != self.mtimecmp {
                self.mtime = self.mtime.wrapping_add(1);
            } else {
                self.tick();
                if self.virtionet.is_some() && self.mtime & 0x3ff == 0 {
                    self.virtio_net_pump();
                }
                if self.take_interrupt() {
                    left -= 1;
                    quiet = false;
                    continue;
                }
            }
            let k = self.jit_try(left);
            quiet = k > 0;
            if k > 0 {
                // One tick per instruction; this instruction's is done.
                self.mtime = self.mtime.wrapping_add(k - 1);
                left -= k;
                continue;
            }
            match self.step() {
                Ok(()) => {}
                Err(halt) => return halt,
            }
            left -= 1;
        }
        Halt::OutOfBudget
    }
}

/// A region's load when the compiled fast path does not apply: what `exec` does for a load, or a
/// refusal (non-zero) with nothing done that the interpreter will not do again itself.
///
/// # Safety
/// `emu` is the emulator whose region is running.
#[no_mangle]
pub unsafe extern "C" fn jit_ld(emu: *mut Emulator, addr: u64, funct3: u32, rd: u32) -> u32 {
    let e = &mut *emu;
    let width = match funct3 {
        0 | 4 => 1usize,
        1 | 5 => 2,
        2 | 6 => 4,
        _ => 8,
    };
    if (addr & 0xfff) as usize + width > 0x1000 {
        return 1;
    }
    let Ok(pa) = e.translate(addr, Access::Load) else {
        return 1;
    };
    if pa < DEVICE_MMIO_END {
        return 1;
    }
    let Ok(o) = e.offset(pa, width) else { return 1 };
    let v = load_le(&e.ram, o, width);
    let v = match funct3 {
        0 => sext(v, 8),
        1 => sext(v, 16),
        2 => sext(v, 32),
        _ => v,
    };
    e.wr(rd, v);
    0
}

/// A region's store; see [`jit_ld`].
///
/// # Safety
/// `emu` is the emulator whose region is running.
#[no_mangle]
pub unsafe extern "C" fn jit_st(emu: *mut Emulator, addr: u64, funct3: u32, value: u64) -> u32 {
    let e = &mut *emu;
    let width = 1usize << funct3;
    if (addr & 0xfff) as usize + width > 0x1000 {
        return 1;
    }
    let Ok(pa) = e.translate(addr, Access::Store) else {
        return 1;
    };
    if pa < DEVICE_MMIO_END {
        return 1;
    }
    // A store into the running region's own bytes: let the interpreter do it, and the region be redone.
    if pa < e.jit_hi && pa + width as u64 > e.jit_lo {
        return 1;
    }
    let Ok(o) = e.offset(pa, width) else { return 1 };
    store_le(&mut e.ram, o, width, value);
    e.jit_wrote(o);
    0
}
