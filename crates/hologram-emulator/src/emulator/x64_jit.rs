//! **The x86-64 compiler tier.**
//!
//! The interpreter, even with its decode-once fast path, does bookkeeping for
//! every guest instruction. This turns a run of guest instructions into one
//! WebAssembly function, so the host's own compiler makes machine code of it.
//!
//! It compiles from the fast path's decoded records ([`Fast`]), not from bytes,
//! so there is one decoder. A compiled block does what [`Cpu::step_fast`] does
//! for the same instructions, and is held to that: the tests run generated
//! programs with and without it and compare the whole machine.
//!
//! **What a block is.** A function `(state: i32) -> i32` over a memory it
//! imports as `env.memory`. `state` points at a [`Cpu`]; the block reads and
//! writes its sixteen general registers, `rip`, `rflags` and one scratch word,
//! wherever in the struct the Rust compiler put them. (Fixing the struct's
//! layout instead was tried, and halved the interpreter's speed.)
//! It returns how many guest instructions it ran.
//!
//! **Memory.** A block reads and writes guest memory through two imports,
//! `env.rd` and `env.wr`, which answer only the plain case: a translation the
//! TLB already holds and permits, landing in ordinary RAM inside one page. For
//! anything else — a TLB miss, a fault, a device — they refuse and change
//! nothing, and the block stops *before* that instruction, with the registers,
//! flags and `rip` as they stood. The interpreter then runs it. So a block never
//! faults, never fills the TLB and never touches a device: it only ever runs
//! what the run loop calls quiet instructions.
//!
//! **Flags.** Most flag results are overwritten before anything reads them. A
//! block keeps the operands and result of the last flag-setting instruction,
//! and the kind of it, in locals, from piece to piece, and works the flags out
//! into `rflags` only when something reads or partly writes them, or the
//! function is left (and before going on into another). A conditional jump,
//! `SETcc` or `CMOVcc` after a known computation takes its condition straight
//! from the operands (a comparison of them after a subtraction). A logic
//! instruction leaves AF alone, so an arithmetic computation still pending
//! before a logic one is worked out first.
//!
//! **What is covered.** `MOV`, `ADD`, `OR`, `AND`, `SUB`, `XOR`, `CMP`, `TEST`,
//! the zero and sign extensions, `LEA`, `PUSH`, `POP`, `NOP`, `INC`, `DEC`,
//! `XCHG`, `NOT`, `NEG`, the shifts of 32 and 64 bits, `SETcc`, `CMOVcc`,
//! `IMUL`, `MUL`, `DIV`/`IDIV` of 32 and 64 bits (a block stops before one
//! that could fault, or needs a 128-bit dividend), `CBW`..`CQO`,
//! `BSF`/`BSR`/`TZCNT`/`LZCNT`, the SSE moves (`MOVDQA`, `MOVDQU`, `MOVAPS`,
//! `MOVD`, `MOVQ`) and `PXOR`, the high-byte registers, `FS`/`GS` operands, and
//! as a block's last instruction `Jcc`, `JMP`, `CALL` and `RET`. Not covered:
//! `ADC`/`SBB`, and everything the fast path does not decode; a block ends
//! before the first instruction it does not cover.
//!
//! **Going on.** A block that leaves for an address the dispatch table holds
//! goes on into the compiled code there without the run loop: by a tail call
//! (`return_call_indirect` through the host's table) where the host's engine
//! takes them, else by returning [`CHAIN`] for the run loop to call it.
//!
//! **Who runs a block.** Something that can instantiate WebAssembly: a
//! [`BlockHost`]. In a browser that is the page. Here, for the tests, it is a
//! WebAssembly interpreter ([`wasmi_host`]), which is slower than the x86-64
//! interpreter it stands in for: it proves the blocks right, not fast.

use super::*;

/// Byte offsets into the state a block is handed: where [`Cpu`] keeps each.
const STATE_R: u32 = core::mem::offset_of!(Cpu, r) as u32;
const STATE_RIP: u32 = core::mem::offset_of!(Cpu, rip) as u32;
const STATE_RFLAGS: u32 = core::mem::offset_of!(Cpu, rflags) as u32;
/// Where `env.rd` leaves the value it read.
const STATE_VAL: u32 = core::mem::offset_of!(Cpu, jit_val) as u32;
/// Where the jtlb is, and its epoch (see [`Cpu::jtlb_fill`]).
const STATE_JTLB: u32 = core::mem::offset_of!(Cpu, jtlb_ptr) as u32;
const STATE_JEPOCH: u32 = core::mem::offset_of!(Cpu, jtlb_epoch) as u32;
/// Where the dispatch table is, its epoch, and the TLB sets' counts.
const STATE_DISPATCH: u32 = core::mem::offset_of!(Cpu, dispatch_ptr) as u32;
const STATE_DEPOCH: u32 = core::mem::offset_of!(Cpu, dispatch_epoch) as u32;
const STATE_TLB: u32 = core::mem::offset_of!(Cpu, tlb_ptr) as u32;
const STATE_TLBVER: u32 = core::mem::offset_of!(Cpu, tlb_ver_ptr) as u32;
const STATE_TLBGEN: u32 = core::mem::offset_of!(Cpu, tlb_gen) as u32;
/// A TLB entry's size, and where its fields are.
const TLB_ENTRY: u32 = core::mem::size_of::<TlbEntry>() as u32;
const TLB_TAG: u32 = core::mem::offset_of!(TlbEntry, tag) as u32;
const TLB_FRAME: u32 = core::mem::offset_of!(TlbEntry, frame) as u32;
const TLB_USER: u32 = core::mem::offset_of!(TlbEntry, user_ok) as u32;
const TLB_VALID: u32 = core::mem::offset_of!(TlbEntry, valid) as u32;
const TLB_NX: u32 = core::mem::offset_of!(TlbEntry, no_exec) as u32;
const TLB_PCID: u32 = core::mem::offset_of!(TlbEntry, pcid) as u32;
const TLB_GEN: u32 = core::mem::offset_of!(TlbEntry, gen) as u32;
const TLB_PGEN: u32 = core::mem::offset_of!(TlbEntry, pgen) as u32;
/// Where the context dispatch slots are taken in is ([`Cpu::jtlb_sync`]).
const STATE_DCTX: u32 = core::mem::offset_of!(Cpu, dispatch_ctx) as u32;
/// Where a block that goes on leaves the function and piece to go on to.
const STATE_CHAIN: u32 = core::mem::offset_of!(Cpu, jit_chain) as u32;
/// Set in what a block returns when it goes on into another page: the host
/// then runs `jit_chain` at once, carrying the rest of the answer.
pub const CHAIN: u32 = 0x8000_0000;
/// Slots in the dispatch table; a power of two. Each is 64 bytes: the
/// address (u64), the epoch and its TLB set's count (u32 each), the piece and
/// the function's table index (u32 each), and the context it was filled in:
/// the CPL, the address space (PCID) and that space's flush generation; then
/// (u32) the count of its page's TLB set when its page's TLB entry was last
/// found as it was filled under.
#[cfg(not(test))]
const DISPATCH_SLOTS: usize = 1 << 14;
/// Few, under test: the test host copies the table in for every run.
#[cfg(test)]
const DISPATCH_SLOTS: usize = 1 << 6;
/// Where the `FS` and `GS` bases are, for operands with those prefixes.
const STATE_FS: u32 = (core::mem::offset_of!(Cpu, seg)
    + SegId::Fs as usize * core::mem::size_of::<Seg>()
    + core::mem::offset_of!(Seg, base)) as u32;
const STATE_GS: u32 = (core::mem::offset_of!(Cpu, seg)
    + SegId::Gs as usize * core::mem::size_of::<Seg>()
    + core::mem::offset_of!(Seg, base)) as u32;
/// Where compiled code counts its tail calls.
const STATE_TAILS: u32 = core::mem::offset_of!(Cpu, jit_tails) as u32;
/// Where the XMM registers are: register n's low half at `16 n`, its high half after it.
const STATE_XMM: u32 = core::mem::offset_of!(Cpu, xmm) as u32;
/// How many bytes from `state` a block may reach into.
pub const BLOCK_STATE_BYTES: usize = core::mem::size_of::<Cpu>();
/// How many 64-bit words of them it reads or writes.
pub const BLOCK_STATE_WORDS: usize = 54;

/// The most instructions, and bytes of them, in one block.
const MAX_INSNS: usize = 32;
const MAX_SPAN: usize = 96;
/// Blocks remembered; a power of two.
const SLOTS: usize = 1 << 14;
/// How many times an address is reached before it is compiled, unless
/// [`Cpu::set_block_heat`] says otherwise.
pub(super) const HOT: u32 = 16;
const NO_BLOCK: u32 = u32::MAX;
/// A heat that says compiling was tried here and gave nothing.
const REFUSED: u32 = u32::MAX;
/// Why no block ran where one would cover the code, for the census
/// ([`Cpu::block_census`]).
const WHY_COLD: u8 = 2;
const WHY_ROOM: u8 = 3;
const WHY_FETCH: u8 = 4;
const WHY_EMPTY: u8 = 5;
const WHY_OTHER: u8 = 6;

/// What runs compiled blocks.
pub trait BlockHost {
    /// Make a block (a WebAssembly module exporting `block`) runnable. The
    /// number it returns names it to [`BlockHost::run`]. `None` says this host
    /// cannot run blocks, and it is not asked again.
    fn install(&mut self, module: &[u8]) -> Option<u32>;
    /// Make a module of `count` blocks runnable, exported as `b0`, `b1` …
    /// ([`Cpu::compiled_module`]): the name of `b0`, the others following it.
    /// By default a host cannot.
    fn install_many(&mut self, _module: &[u8], _count: u32) -> Option<u32> {
        None
    }
    /// Every block installed so far is no longer needed: the core holds none
    /// of their names, and the host may reuse them. A host whose blocks hold
    /// memory lets it go here.
    fn forget_all(&mut self) {}
    /// Whether this host's blocks may go on into one another by tail calls
    /// (`return_call_indirect`, through the host's function table, which each
    /// module imports as `env.table` and in which the name [`BlockHost::install`]
    /// gives a block is its index). By default a host cannot, and a block that
    /// goes on returns to the run loop, which calls the next.
    fn tail_calls(&self) -> bool {
        false
    }
    /// Run a block over `cpu` from its piece `entry`, allowing it `room` instructions, with
    /// `before` (what ran before it in this run, as the block returns it) as its fourth parameter: its
    /// registers, `rip` and `rflags` are the block's state, and its `env.rd` /
    /// `env.wr` are [`Cpu::block_read`] and [`Cpu::block_write`]. Returns what
    /// the block returns: the instructions it ran, shifted left by three, with
    /// the last one's REX prefix in bit 0 and its segment prefix in bits 1-2.
    fn run(&mut self, block: u32, cpu: &mut Cpu, room: u32, entry: u32, before: u32) -> u32;
}

/// What the compiler tier did, counted, so a host can see where its time goes.
/// Counters only: no part of the machine, and nothing reads them back.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct BlockStats {
    /// Blocks entered that ran at least one instruction.
    pub runs: u64,
    /// Blocks entered that stopped before their first instruction.
    pub empty_runs: u64,
    /// Blocks that stopped before their last instruction.
    pub stopped_early: u64,
    /// Blocks compiled and handed to the host.
    pub compiles: u64,
    /// Bytes of WebAssembly in them.
    pub module_bytes: u64,
    /// Addresses where compiling gave nothing (the first instruction is not covered).
    pub refused: u64,
    /// Blocks dropped because their guest code had changed.
    pub code_changed: u64,
    /// Compiled pages compared with memory because a code page was stored to.
    pub rechecks: u64,
    /// Blocks not run because they were longer than the room before the next check.
    pub room_short: u64,
    /// Blocks not run because their code page was not in the TLB.
    pub fetch_miss: u64,
    /// Memory reads and writes blocks asked for, and how many were refused.
    pub reads: u64,
    pub writes: u64,
    pub refused_accesses: u64,
    /// While the census is on: where runs that ran something left to. A piece
    /// of the same compiled page; an address another compiled page starts
    /// at; anywhere else (code not compiled, or not yet).
    pub exits_same_page: u64,
    pub exits_compiled: u64,
    pub exits_other: u64,
    /// While the census is on: of the exits to another compiled page's
    /// entry, why the block did not go on into it there: the dispatch slot
    /// held another address (or none), its epoch had moved, its page's TLB
    /// set had changed, or it was filled in another context (privilege level,
    /// or address space and its flushes).
    pub chain_misses: [u64; 4],
    /// Of `room_short`, the times there was no room at all.
    pub room_zero: u64,
    /// Times a block went on into another compiled page through the run loop.
    pub chains: u64,
    /// Times a block went on into another compiled page by a tail call.
    pub tails: u64,
    /// Distinct pages of guest code compiled (by address and frame).
    pub pages: u64,
    /// Times every compiled block was let go, its code budget spent.
    pub flushes: u64,
}

/// WebAssembly compiled since the last flush, in bytes, before every compiled
/// block is let go: a machine whose code keeps changing (a long `apk add`
/// installing new programs into pages freed by old ones) would otherwise keep
/// every module it ever made, and its host runs out of code space (V8 stops at
/// 4 GiB of machine code).
pub const CODE_BUDGET: u64 = 64 << 20;

/// A compiled run of guest instructions.
pub(super) struct Block {
    /// A WebAssembly module exporting `block`.
    pub bytes: Vec<u8>,
    /// The guest code it was compiled from: from `lo`, `span` bytes, all in
    /// one page.
    pub lo: u64,
    pub span: u32,
    /// Where each piece starts, by its number, and how many instructions it has.
    pub entries: Vec<(u64, u8)>,
    /// The function's body (its locals and code), as the module holds it: what
    /// [`Cpu::compiled_module`] puts in a module of all of them.
    pub body: Vec<u8>,
}

/// A remembered address: how often it was reached, and its block once it has one.
#[derive(Clone, Copy)]
pub(super) struct Slot {
    tag: u64,
    heat: u32,
    /// The compiled page this address enters, or `NO_BLOCK`; which compile of
    /// it, and which piece.
    page: u32,
    version: u32,
    entry: u16,
    /// Instructions in that piece.
    count: u8,
}

impl Slot {
    const EMPTY: Slot = Slot {
        tag: u64::MAX,
        heat: 0,
        page: NO_BLOCK,
        version: 0,
        entry: 0,
        count: 0,
    };
}

/// The compiled code of one page of guest code, entered at any of its pieces.
pub(super) struct PageCode {
    /// The page, in guest addresses, and where it is in RAM.
    va: u64,
    frame: usize,
    /// The block the host made of it, and the how-manyth compile that is.
    block: u32,
    version: u32,
    /// Its pieces' starts and sizes, by piece number.
    entries: Vec<(u64, u8)>,
    /// The guest code it was compiled from, from `lo` in the frame.
    lo: usize,
    bytes: Vec<u8>,
    /// The code generation ([`Cpu::code_gen`]) it was last checked at: while
    /// that has not moved, no store has touched a page any code came from.
    gen: u64,
    alive: bool,
    /// Its function's body, for [`Cpu::compiled_module`]; empty for a page
    /// installed from such a module.
    body: Vec<u8>,
}

// The locals of a block's function. 0 to 3 are its parameters: the state,
// how many instructions it may run, the piece to enter at, and what ran before
// it in this call (the count shifted left by three, with the last one's note).
const L_STATE: u32 = 0;
const L_ROOM: u32 = 1;
/// (i32, the third parameter) The piece to run next, for the dispatch at the
/// top of the loop: first the entry the caller asks for.
const L_PC: u32 = 2;
/// (i32, the fourth) What ran before: 0 from the run loop, more from a page
/// that went on into this one.
const L_ACC: u32 = 3;
const L_A: u32 = 4;
const L_B: u32 = 5;
const L_R: u32 = 6;
const L_FA: u32 = 7;
const L_FB: u32 = 8;
const L_FR: u32 = 9;
const L_ADDR: u32 = 10;
/// (i32) Instructions run before the piece now running.
const L_N: u32 = 11;
/// (i32) The note ([`note`]) of the last instruction of the last piece finished.
const L_REX: u32 = 12;
/// (i32) The jtlb set a memory operand's page falls in; the dispatch slot.
const L_E: u32 = 13;
/// (i32) A shift's last bit out (its CF).
const L_C: u32 = 14;
/// (i64) The sixteen general registers, while the function runs.
const L_G0: u32 = 15;
/// (i32) The function's answer, while its exit writes the registers back.
const L_RET: u32 = 31;
/// (i64) Scratch: a wide product's partial sums, a high half, a remainder.
const L_T0: u32 = 32;
const L_T1: u32 = 33;
/// (i32) The pending flag computation a piece leaves the next, as
/// [`pending_code`] codes it: flags are carried between pieces in it and in
/// `L_FA`, `L_FB`, `L_FR`, and written out only where something reads them,
/// or the function is left. 0 at the function's start: `rflags` is whole.
const L_PK: u32 = 34;

/// What a block reports of the last instruction it ran, as `step_fast` would
/// leave it: bit 0 its REX prefix, bits 1-2 its segment prefix.
fn note(e: &Fast) -> u32 {
    u32::from(e.rex) | u32::from(e.seg) << 1
}

/// The most pieces in one compiled page.
const MAX_PIECES: usize = 64;

// The functions a block imports, by index.
/// The module's stop helper ([`stop_helper`]): function 3, after the
/// imports and the block.
const F_STOP: u32 = 3;
/// The module's leave helper ([`leave_helper`]): function 4.
const F_LEAVE: u32 = 4;

/// The body of the leave helper, `(state, ret) -> ret`: when the dispatch
/// table holds the `rip` in the state ([`Code::dispatch_hit`]), its function
/// and piece in `jit_chain` and [`CHAIN`] set in `ret`. One per module, so
/// each way out of a block is a call, not the check over again.
fn leave_helper() -> Vec<u8> {
    let mut c = Code::new();
    // Locals at the indices the check uses: L_ADDR (i64), L_E and L_C (i32).
    c.uleb(3);
    c.uleb(u64::from(L_ADDR - 2));
    c.op(0x7f);
    c.uleb(1);
    c.op(0x7e);
    c.uleb(u64::from(L_C - L_ADDR));
    c.op(0x7f);
    // Local 2: the count of the page's TLB set.
    const VER: u32 = 2;
    c.dispatch_hit();
    c.op(0x04); // if (result i32)
    c.op(0x7f);
    c.get(L_STATE);
    c.load64(STATE_TLBVER);
    c.op(0xa7);
    c.get(L_ADDR);
    c.const64(12);
    c.shr_u();
    c.op(0xa7);
    c.const32((TLB_SETS - 1) as u32);
    c.op(0x71);
    c.const32(2);
    c.op(0x74);
    c.op(0x6a);
    c.load32(0);
    c.set32(VER);
    // The set unchanged since the entry was last found: no need to look.
    c.get(L_E);
    c.load32(32);
    c.get(VER);
    c.op(0x46); // i32.eq
    c.op(0x04); // if (result i32)
    c.op(0x7f);
    c.const32(1);
    c.op(0x05); // else: look, and remember the count it was found at
    c.tlb_check();
    c.op(0x04); // if (result i32)
    c.op(0x7f);
    c.get(L_E);
    c.get(VER);
    c.op(0x36); // i32.store
    c.uleb(2);
    c.uleb(32);
    c.const32(1);
    c.op(0x05);
    c.const32(0);
    c.op(0x0b);
    c.op(0x0b);
    c.op(0x05); // else: not in the table
    c.const32(0);
    c.op(0x0b);
    c.op(0x04); // if (result i32)
    c.op(0x7f);
    c.get(L_STATE);
    c.get(L_E);
    c.load64(16);
    c.store64(STATE_CHAIN);
    c.get(1);
    c.const32(CHAIN);
    c.op(0x72); // i32.or
    c.op(0x05); // else
    c.get(1);
    c.op(0x0b); // end
    c.op(0x0b); // end of the function
    c.b
}

/// A pending flag computation as the stop helper takes it: 0 none, 1 a logic
/// instruction, 2 an addition, 3 a subtraction, with the operand size (1, 2,
/// 4 or 8 bytes as 0 to 3) in bits 2 and 3.
fn pending_code(pending: Pending) -> u32 {
    let (kind, size) = match pending {
        Pending::None | Pending::Dynamic => return 0,
        Pending::Logic(s) => (1, s),
        Pending::Add(s) => (2, s),
        Pending::Sub(s) => (3, s),
    };
    kind | (size.trailing_zeros()) << 2
}

/// The body of the stop helper, `(state, rip, ret, pending, fa, fb, fr) ->
/// ret`: the pending flags worked out into `rflags` as [`Code::flags`] does
/// (the size read from `pending` instead of known), `rip` stored, and `ret`
/// returned. Every stop of a module's blocks calls it.
fn stop_helper() -> Vec<u8> {
    const S: u32 = 0;
    const RIP: u32 = 1;
    const RET: u32 = 2;
    const K: u32 = 3;
    const FA: u32 = 4;
    const FB: u32 = 5;
    const FR: u32 = 6;
    const TOP: u32 = 7;
    let mut c = Code::new();
    c.uleb(1); // one run of locals:
    c.uleb(1); //   one i64, the sign bit's place
    c.op(0x7e);
    // A pending computation at all?
    c.get(K);
    c.const32(3);
    c.op(0x71); // i32.and
    c.op(0x04); // if
    c.op(0x40);
    // top = (8 << size) - 1
    c.const64(8);
    c.get(K);
    c.const32(2);
    c.op(0x76); // i32.shr_u
    c.op(0xad); // i64.extend_i32_u
    c.shl();
    c.const64(1);
    c.sub();
    c.set(TOP);
    // ZF, SF, PF, CF, OF cleared, and AF when it is arithmetic.
    c.get(S);
    c.get(S);
    c.load64(STATE_RFLAGS);
    c.const64(!(flag::ZF | flag::SF | flag::PF | flag::CF | flag::OF));
    c.and();
    c.const64(!flag::AF);
    c.const64(u64::MAX);
    c.get(K);
    c.const32(3);
    c.op(0x71);
    c.const32(1);
    c.op(0x47); // i32.ne
    c.op(0x1b); // select
    c.and();
    // ZF
    c.get(FR);
    c.op(0x50); // i64.eqz
    c.op(0xad);
    c.const64(6);
    c.shl();
    c.or();
    // SF
    c.get(FR);
    c.get(TOP);
    c.shr_u();
    c.const64(7);
    c.shl();
    c.or();
    // PF
    c.get(FR);
    c.const64(0xff);
    c.and();
    c.op(0x7b); // i64.popcnt
    c.const64(1);
    c.and();
    c.const64(1);
    c.xor();
    c.const64(2);
    c.shl();
    c.or();
    c.store64(STATE_RFLAGS);
    // Arithmetic: AF, CF and OF.
    c.get(K);
    c.const32(3);
    c.op(0x71);
    c.const32(1);
    c.op(0x47);
    c.op(0x04);
    c.op(0x40);
    c.get(S);
    c.get(S);
    c.load64(STATE_RFLAGS);
    // AF
    c.get(FA);
    c.get(FB);
    c.xor();
    c.get(FR);
    c.xor();
    c.const64(0x10);
    c.and();
    c.or();
    // CF: a subtraction's a < b, an addition's result < a.
    c.get(FA);
    c.get(FB);
    c.op(0x54); // i64.lt_u
    c.get(FR);
    c.get(FA);
    c.op(0x54);
    c.get(K);
    c.const32(3);
    c.op(0x71);
    c.const32(3);
    c.op(0x46); // i32.eq
    c.op(0x1b); // select
    c.op(0xad);
    c.or();
    // OF
    c.get(FA);
    c.get(FB);
    c.xor();
    c.const64(0);
    c.const64(u64::MAX);
    c.get(K);
    c.const32(3);
    c.op(0x71);
    c.const32(3);
    c.op(0x46);
    c.op(0x1b);
    c.xor();
    c.get(FA);
    c.get(FR);
    c.xor();
    c.and();
    c.get(TOP);
    c.shr_u();
    c.const64(1);
    c.and();
    c.const64(11);
    c.shl();
    c.or();
    c.store64(STATE_RFLAGS);
    c.op(0x0b); // end (arithmetic)
    c.op(0x0b); // end (pending)
    c.get(S);
    c.get(RIP);
    c.store64(STATE_RIP);
    c.get(RET);
    c.op(0x0b); // end of the function
    c.b
}

const F_RD: u32 = 0;
const F_WR: u32 = 1;

/// The flag-setting instruction a block has yet to account for.
#[derive(Clone, Copy, PartialEq)]
enum Pending {
    None,
    Logic(u8),
    Add(u8),
    Sub(u8),
    /// Whatever the piece before left pending: its code ([`pending_code`]) is
    /// in `L_PK` at run time, and its operands in `L_FA`, `L_FB`, `L_FR`.
    Dynamic,
}

/// Where in a block the emitter is: what a stop here must put back.
#[derive(Clone, Copy)]
struct Here {
    pending: Pending,
    /// The address of the instruction being emitted.
    at: u64,
    /// How many instructions of this piece run before it.
    done: u32,
    /// The note of the instruction before it in this piece; `None` at a
    /// piece's first instruction, where `L_REX` says.
    rex_prev: Option<u32>,
}

/// A function body under construction.
struct Code {
    b: Vec<u8>,
    /// How many `block`, `loop` and `if` are open here: a way out of the
    /// function is a branch to its exit block, this many labels out.
    depth: u32,
    /// The general registers the function reads or writes, and writes (bit n
    /// for register n): it loads the first into locals at its start, and stores
    /// the second back on its way out.
    used: u16,
    written: u16,
}

impl Code {
    fn new() -> Code {
        Code {
            b: Vec::new(),
            depth: 0,
            used: 0,
            written: 0,
        }
    }
    fn with(b: Vec<u8>) -> Code {
        Code { b, ..Code::new() }
    }
    fn op(&mut self, o: u8) {
        match o {
            0x02..=0x04 => self.depth += 1,                    // block, loop, if
            0x0b => self.depth = self.depth.saturating_sub(1), // end
            _ => {}
        }
        self.b.push(o);
    }
    /// Leave the function with the i32 on the stack as its answer: through
    /// its exit block, which writes the registers back.
    fn exit(&mut self) {
        self.op(0x0c); // br
        self.uleb(u64::from(self.depth - 1));
    }
    fn uleb(&mut self, mut v: u64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.b.push(byte);
                return;
            }
            self.b.push(byte | 0x80);
        }
    }
    fn sleb(&mut self, mut v: i64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if (v == 0 && byte & 0x40 == 0) || (v == -1 && byte & 0x40 != 0) {
                self.b.push(byte);
                return;
            }
            self.b.push(byte | 0x80);
        }
    }
    /// `local.set` of an i32 local.
    fn set32(&mut self, local: u32) {
        self.op(0x21);
        self.uleb(u64::from(local));
    }
    fn get(&mut self, local: u32) {
        self.op(0x20);
        self.uleb(u64::from(local));
    }
    fn set(&mut self, local: u32) {
        self.op(0x21);
        self.uleb(u64::from(local));
    }
    fn const64(&mut self, v: u64) {
        self.op(0x42);
        self.sleb(v as i64);
    }
    fn const32(&mut self, v: u32) {
        self.op(0x41);
        self.sleb(i64::from(v as i32));
    }
    /// `i64.load` / `i64.store` at `state + offset`.
    fn load64(&mut self, offset: u32) {
        self.op(0x29);
        self.uleb(3);
        self.uleb(u64::from(offset));
    }
    fn store64(&mut self, offset: u32) {
        self.op(0x37);
        self.uleb(3);
        self.uleb(u64::from(offset));
    }
    fn and(&mut self) {
        self.op(0x83);
    }
    fn or(&mut self) {
        self.op(0x84);
    }
    fn xor(&mut self) {
        self.op(0x85);
    }
    fn add(&mut self) {
        self.op(0x7c);
    }
    fn sub(&mut self) {
        self.op(0x7d);
    }
    fn shl(&mut self) {
        self.op(0x86);
    }
    fn shr_u(&mut self) {
        self.op(0x88);
    }

    /// Keep the low `size` bytes of the value on the stack.
    fn mask(&mut self, size: u8) {
        if size < 8 {
            self.const64(Cpu::mask(size));
            self.and();
        }
    }
    /// Push general register `n`, its low `size` bytes.
    fn reg(&mut self, n: u8, size: u8) {
        self.used |= 1 << n;
        self.get(L_G0 + u32::from(n));
        self.mask(size);
    }
    /// Store local `from`, already cut to `size` bytes, in general register `n`
    /// as [`Cpu::store_rm`] does: a 32-bit write clears the upper half, an 8- or
    /// 16-bit write leaves the rest of the register.
    fn set_reg(&mut self, n: u8, size: u8, from: u32) {
        self.used |= 1 << n;
        self.written |= 1 << n;
        if size >= 4 {
            self.get(from);
        } else {
            self.get(L_G0 + u32::from(n));
            self.const64(!Cpu::mask(size));
            self.and();
            self.get(from);
            self.or();
        }
        self.set(L_G0 + u32::from(n));
    }
    /// Push register operand `n` of `e`, `size` bytes, as `step_fast` reads
    /// it: without REX, byte registers 4 to 7 are AH, CH, DH and BH, bits 8
    /// to 15 of registers 0 to 3.
    fn opreg(&mut self, e: &Fast, n: u8, size: u8) {
        if high(e, n, size) {
            self.reg(n - 4, 8);
            self.const64(8);
            self.shr_u();
            self.const64(0xff);
            self.and();
        } else {
            self.reg(n, size);
        }
    }
    /// Store local `from`, already cut to `size` bytes, in register operand
    /// `n` of `e`, as [`Cpu::store_rm`] does (AH to BH as [`Code::opreg`]).
    fn set_opreg(&mut self, e: &Fast, n: u8, size: u8, from: u32) {
        if high(e, n, size) {
            let r = n - 4;
            self.used |= 1 << r;
            self.written |= 1 << r;
            self.get(L_G0 + u32::from(r));
            self.const64(!0xff00);
            self.and();
            self.get(from);
            self.const64(8);
            self.shl();
            self.or();
            self.set(L_G0 + u32::from(r));
        } else {
            self.set_reg(n, size, from);
        }
    }
    /// The value on the stack, its low `size` bytes taken as signed, to 64 bits.
    fn sext(&mut self, size: u8) {
        match size {
            1 => self.op(0xc2), // i64.extend8_s
            2 => self.op(0xc3), // i64.extend16_s
            4 => self.op(0xc4), // i64.extend32_s
            _ => {}
        }
    }
    fn mul(&mut self) {
        self.op(0x7e);
    }
    /// Push the high 64 bits of the 128-bit product of `L_A` and `L_B`,
    /// unsigned or signed, from four 32-bit partial products (in `L_T0`, `L_T1`).
    fn mulhi(&mut self, signed: bool) {
        let lo = |c: &mut Code, l: u32| {
            c.get(l);
            c.const64(0xffff_ffff);
            c.and();
        };
        let hi = |c: &mut Code, l: u32| {
            c.get(l);
            c.const64(32);
            c.shr_u();
        };
        // t = alo * blo
        lo(self, L_A);
        lo(self, L_B);
        self.mul();
        self.set(L_T0);
        // u = ahi * blo + (t >> 32)
        hi(self, L_A);
        lo(self, L_B);
        self.mul();
        hi(self, L_T0);
        self.add();
        self.set(L_T1);
        // v = alo * bhi + (u & 0xffffffff)
        lo(self, L_A);
        hi(self, L_B);
        self.mul();
        lo(self, L_T1);
        self.add();
        self.set(L_T0);
        // ahi * bhi + (u >> 32) + (v >> 32)
        hi(self, L_A);
        hi(self, L_B);
        self.mul();
        hi(self, L_T1);
        self.add();
        hi(self, L_T0);
        self.add();
        if signed {
            // Less b where a is negative, and a where b is.
            for (x, y) in [(L_B, L_A), (L_A, L_B)] {
                self.get(x);
                self.get(y);
                self.const64(63);
                self.op(0x87); // i64.shr_s
                self.and();
                self.sub();
            }
        }
    }
    /// `rflags` with the bits of `clear` cleared, then the i64 `bits` pushes ORed in.
    fn put_flags(&mut self, clear: u64, bits: impl FnOnce(&mut Code)) {
        self.get(L_STATE);
        self.get(L_STATE);
        self.load64(STATE_RFLAGS);
        self.const64(!clear);
        self.and();
        bits(self);
        self.or();
        self.store64(STATE_RFLAGS);
    }

    /// Work out the flags of the pending instruction into `rflags`, as
    /// `flags_logic` and `flags_arith` do. `fa`, `fb` and `fr` are its
    /// operands and result, each already cut to its size.
    fn flags(&mut self, pending: Pending) {
        let (size, arith, sub) = match pending {
            Pending::None => return,
            Pending::Dynamic => {
                self.get(L_PK);
                self.settle_if();
                return;
            }
            Pending::Logic(s) => (s, false, false),
            Pending::Add(s) => (s, true, false),
            Pending::Sub(s) => (s, true, true),
        };
        let top = u64::from(size) * 8 - 1;
        let clear =
            flag::ZF | flag::SF | flag::PF | flag::CF | flag::OF | if arith { flag::AF } else { 0 };
        self.get(L_STATE);
        self.get(L_STATE);
        self.load64(STATE_RFLAGS);
        self.const64(!clear);
        self.and();
        // ZF
        self.get(L_FR);
        self.op(0x50); // i64.eqz
        self.op(0xad); // i64.extend_i32_u
        self.const64(6);
        self.shl();
        self.or();
        // SF
        self.get(L_FR);
        self.const64(top);
        self.shr_u();
        self.const64(7);
        self.shl();
        self.or();
        // PF: the low byte has an even number of ones.
        self.get(L_FR);
        self.const64(0xff);
        self.and();
        self.op(0x7b); // i64.popcnt
        self.const64(1);
        self.and();
        self.const64(1);
        self.xor();
        self.const64(2);
        self.shl();
        self.or();
        if arith {
            // AF: a carry or borrow across bit 4.
            self.get(L_FA);
            self.get(L_FB);
            self.xor();
            self.get(L_FR);
            self.xor();
            self.const64(0x10);
            self.and();
            self.or();
            // CF: the sum wrapped below `a`, or `a` was below `b`.
            if sub {
                self.get(L_FA);
                self.get(L_FB);
            } else {
                self.get(L_FR);
                self.get(L_FA);
            }
            self.op(0x54); // i64.lt_u
            self.op(0xad);
            self.or();
            // OF: the operands' signs made a result of the wrong sign.
            self.get(L_FA);
            self.get(L_FB);
            self.xor();
            if !sub {
                self.const64(u64::MAX);
                self.xor();
            }
            self.get(L_FA);
            self.get(L_FR);
            self.xor();
            self.and();
            self.const64(top);
            self.shr_u();
            self.const64(1);
            self.and();
            self.const64(11);
            self.shl();
            self.or();
        }
        self.store64(STATE_RFLAGS);
    }

    /// With an i32 on the stack: if it is not 0, work out the run-time pending
    /// flags (`L_PK` and its operands) into `rflags`, through the stop helper
    /// (which stores `rip` too: here the `rip` the state already holds).
    fn settle_if(&mut self) {
        self.op(0x04); // if
        self.op(0x40);
        self.get(L_STATE);
        self.get(L_STATE);
        self.load64(STATE_RIP);
        self.const32(0);
        self.get(L_PK);
        self.get(L_FA);
        self.get(L_FB);
        self.get(L_FR);
        self.op(0x10); // call
        self.uleb(u64::from(F_STOP));
        self.op(0x1a); // drop
        self.op(0x0b); // end
    }
    /// The code of `pending` for the stop helper: `L_PK` when only the run
    /// time knows it.
    fn pending_arg(&mut self, pending: Pending) {
        match pending {
            Pending::Dynamic => self.get(L_PK),
            p => self.const32(pending_code(p)),
        }
    }
    /// Push (an i32) whether condition `cc` holds, from the flags `pending`
    /// would leave, without writing them out: straight from its operands. For
    /// a subtraction the orderings are comparisons of them. Returns what is
    /// pending after: the same where it was known, else nothing (the flags
    /// were worked out and read from `rflags`).
    fn cond_now(&mut self, pending: Pending, cc: u8) -> Pending {
        let (size, kind) = match pending {
            Pending::None => {
                self.cond(cc);
                return Pending::None;
            }
            Pending::Dynamic => {
                self.flags(Pending::Dynamic);
                self.cond(cc);
                return Pending::None;
            }
            Pending::Logic(s) => (s, 1),
            Pending::Add(s) => (s, 2),
            Pending::Sub(s) => (s, 3),
        };
        let top = u64::from(size) * 8 - 1;
        let zf = |c: &mut Code| {
            c.get(L_FR);
            c.op(0x50); // i64.eqz
        };
        let sf = |c: &mut Code| {
            c.get(L_FR);
            c.const64(top);
            c.shr_u();
            c.op(0xa7); // i32.wrap_i64
        };
        let pf = |c: &mut Code| {
            c.get(L_FR);
            c.const64(0xff);
            c.and();
            c.op(0x7b); // i64.popcnt
            c.const64(1);
            c.and();
            c.op(0x50);
        };
        let cf = |c: &mut Code| match kind {
            3 => {
                c.get(L_FA);
                c.get(L_FB);
                c.op(0x54); // i64.lt_u
            }
            2 => {
                c.get(L_FR);
                c.get(L_FA);
                c.op(0x54);
            }
            _ => c.const32(0),
        };
        let of = |c: &mut Code| {
            if kind == 1 {
                c.const32(0);
                return;
            }
            c.get(L_FA);
            c.get(L_FB);
            c.xor();
            if kind == 2 {
                c.const64(u64::MAX);
                c.xor();
            }
            c.get(L_FA);
            c.get(L_FR);
            c.xor();
            c.and();
            c.const64(top);
            c.shr_u();
            c.const64(1);
            c.and();
            c.op(0xa7);
        };
        // A subtraction's orderings, as comparisons of its operands.
        let compare = |c: &mut Code, signed: bool, op: u8| {
            c.get(L_FA);
            if signed {
                c.sext(size);
            }
            c.get(L_FB);
            if signed {
                c.sext(size);
            }
            c.op(op);
        };
        match cc >> 1 {
            0 => of(self),
            1 => cf(self),
            2 => zf(self),
            3 if kind == 3 => compare(self, false, 0x58), // i64.le_u
            3 => {
                cf(self);
                zf(self);
                self.op(0x72); // i32.or
            }
            4 => sf(self),
            5 => pf(self),
            6 if kind == 3 => compare(self, true, 0x53), // i64.lt_s
            7 if kind == 3 => compare(self, true, 0x57), // i64.le_s
            n => {
                sf(self);
                of(self);
                self.op(0x73); // i32.xor
                if n == 7 {
                    zf(self);
                    self.op(0x72);
                }
            }
        }
        if cc & 1 == 1 {
            self.op(0x45); // i32.eqz
        }
        pending
    }
    /// With the answer of `env.rd` or `env.wr` on the stack: if it refused,
    /// leave the block before this instruction.
    ///
    /// The stop itself is the module's stop helper ([`stop_helper`]): this
    /// passes it the state, the address to stop at, what to return, which
    /// flags are pending, and their operands, so each stop site is a call.
    fn stop_unless(&mut self, here: Here) {
        self.op(0x45); // i32.eqz
        self.op(0x04); // if
        self.op(0x40);
        self.get(L_STATE);
        self.const64(here.at);
        self.get(L_N);
        self.const32(here.done);
        self.op(0x6a); // i32.add
        self.const32(3);
        self.op(0x74); // i32.shl
        match here.rex_prev {
            Some(b) => self.const32(b),
            None => self.get(L_REX),
        }
        self.op(0x72); // i32.or
        self.pending_arg(here.pending);
        self.get(L_FA);
        self.get(L_FB);
        self.get(L_FR);
        self.op(0x10); // call
        self.uleb(u64::from(F_STOP));
        self.exit();
        self.op(0x0b); // end
    }
    /// `i32.load` at the address on the stack plus `offset`.
    fn load32(&mut self, offset: u32) {
        self.op(0x28);
        self.uleb(2);
        self.uleb(u64::from(offset));
    }
    /// Leave the piece for `to`, or for the `rip` an instruction set: on
    /// into the compiled page entered there when the dispatch table holds it
    /// (its function and piece left in `jit_chain`, and [`CHAIN`] set in what
    /// this returns, so the host runs it at once, carrying what ran), else
    /// back to the run loop with `rip` at it. A slot is taken only while its
    /// epoch is the table's, the context (CPL, address space and its flushes,
    /// paging) is the one it was filled in, and with paging on the TLB entry
    /// its page was fetched through is still in the TLB (same page, frame,
    /// generations and PCID, and fetchable); a machine whose state has no
    /// table (an even epoch) never goes on.
    fn leave(&mut self, to: Option<u64>) {
        if let Some(a) = to {
            self.get(L_STATE);
            self.const64(a);
            self.store64(STATE_RIP);
        }
        // The module's leave helper ([`leave_helper`]) looks in the table.
        self.get(L_STATE);
        self.get(L_N);
        self.const32(3);
        self.op(0x74); // i32.shl
        self.get(L_REX);
        self.op(0x72); // i32.or
        self.op(0x10); // call
        self.uleb(u64::from(F_LEAVE));
        self.exit();
    }
    /// Push (an i32) whether, with paging on, the TLB entry the page of the
    /// slot at `L_E` (for the address in `L_ADDR`) was fetched through is
    /// still in the TLB; uses `L_C`.
    fn tlb_check(&mut self) {
        // with paging on, the TLB entry its page was fetched through still
        // there, as `quiet_fetch` finds it: the same page and frame, under the
        // same generations and PCID, and fetchable;
        let ctx = |c: &mut Code| {
            c.get(L_E);
            c.load64(24);
        };
        let byte = |c: &mut Code, off: u32| {
            c.get(L_C);
            c.op(0x2d); // i32.load8_u
            c.uleb(0);
            c.uleb(u64::from(off));
        };
        ctx(self);
        self.const64(0x80);
        self.and();
        self.op(0x50); // i64.eqz: paging off
        self.op(0x04); // if (result i32)
        self.op(0x7f);
        self.const32(1);
        self.op(0x05); // else
        self.get(L_STATE);
        self.load64(STATE_TLB);
        self.op(0xa7);
        self.get(L_ADDR);
        self.const64(12);
        self.shr_u();
        self.op(0xa7);
        self.const32((TLB_SETS - 1) as u32);
        self.op(0x71);
        self.const32(TLB_ENTRY);
        self.op(0x6c); // i32.mul
        self.op(0x6a);
        self.set32(L_C);
        self.get(L_C);
        self.load64(TLB_TAG);
        self.get(L_ADDR);
        self.const64(!0xfff);
        self.and();
        self.op(0x51);
        byte(self, TLB_VALID);
        self.op(0x71);
        byte(self, TLB_NX);
        self.op(0x45); // i32.eqz
        self.op(0x71);
        // user-accessible, or not at CPL 3
        byte(self, TLB_USER);
        ctx(self);
        self.op(0xa7);
        self.const32(3);
        self.op(0x71);
        self.const32(3);
        self.op(0x47); // i32.ne
        self.op(0x72);
        self.op(0x71);
        self.get(L_C);
        self.op(0x2f); // i32.load16_u
        self.uleb(1);
        self.uleb(u64::from(TLB_PCID));
        ctx(self);
        self.const64(8);
        self.shr_u();
        self.op(0xa7);
        self.const32(0xfff);
        self.op(0x71);
        self.op(0x46);
        self.op(0x71);
        self.get(L_C);
        self.load64(TLB_GEN);
        self.get(L_STATE);
        self.load64(STATE_TLBGEN);
        self.op(0x51);
        self.op(0x71);
        self.get(L_C);
        self.load64(TLB_PGEN);
        self.const64((1 << 44) - 1);
        self.and();
        ctx(self);
        self.const64(20);
        self.shr_u();
        self.op(0x51);
        self.op(0x71);
        self.get(L_C);
        self.load64(TLB_FRAME);
        self.const64(12);
        self.shr_u();
        self.get(L_E);
        self.load64(8);
        self.const64(32);
        self.shr_u();
        self.op(0x51);
        self.op(0x71);
        self.op(0x0b); // end
    }
    /// Push (an i32) whether the dispatch table's slot for the `rip` in the
    /// state holds it, in this epoch and context, with the slot's address
    /// left in `L_E`; whether its page's TLB entry is still there is
    /// [`Code::tlb_check`]'s, which the leave helper makes only when the
    /// page's TLB set has changed since the entry was last found.
    fn dispatch_hit(&mut self) {
        self.get(L_STATE);
        self.load64(STATE_RIP);
        self.set(L_ADDR);
        // The slot: dispatch + ((a ^ (a >> 12)) & (DISPATCH_SLOTS - 1)) * 64.
        self.get(L_STATE);
        self.load64(STATE_DISPATCH);
        self.op(0xa7); // i32.wrap_i64
        self.get(L_ADDR);
        self.get(L_ADDR);
        self.const64(12);
        self.shr_u();
        self.xor();
        self.op(0xa7);
        self.const32((DISPATCH_SLOTS - 1) as u32);
        self.op(0x71); // i32.and
        self.const32(6);
        self.op(0x74); // i32.shl
        self.op(0x6a); // i32.add
        self.op(0x22); // local.tee
        self.uleb(u64::from(L_E));
        // The address,
        self.load64(0);
        self.get(L_ADDR);
        self.op(0x51); // i64.eq
                       // the epoch,
        self.get(L_E);
        self.load32(8);
        self.get(L_STATE);
        self.load32(STATE_DEPOCH);
        self.op(0x46); // i32.eq
        self.op(0x71);
        // the context (CPL, address space and its flushes),
        self.get(L_E);
        self.load64(24);
        self.get(L_STATE);
        self.load64(STATE_DCTX);
        self.op(0x51); // i64.eq
        self.op(0x71);
        // and a table at all.
        self.get(L_STATE);
        self.load32(STATE_DEPOCH);
        self.const32(1);
        self.op(0x71);
        self.op(0x71);
    }
    /// Whether the jtlb holds the page of `L_ADDR` for an access of `size`
    /// bytes inside it (an i32), with the set's address left in `L_E`. `tag`
    /// is the entry's offset in its set: 0 for reads, 16 for writes. A machine
    /// whose state carries no jtlb (an even epoch) never holds anything.
    fn jtlb_hit(&mut self, size: u8, tag: u32) {
        // Inside one page.
        self.get(L_ADDR);
        self.const64(0xfff);
        self.and();
        self.const64(u64::from(size));
        self.add();
        self.const64(0x1000);
        self.op(0x58); // i64.le_u
                       // The set: jtlb + ((addr >> 12) & (TLB_SETS - 1)) * 32.
        self.get(L_STATE);
        self.load64(STATE_JTLB);
        self.op(0xa7); // i32.wrap_i64
        self.get(L_ADDR);
        self.const64(12);
        self.shr_u();
        self.op(0xa7);
        self.const32((TLB_SETS - 1) as u32);
        self.op(0x71); // i32.and
        self.const32(5);
        self.op(0x74); // i32.shl
        self.op(0x6a); // i32.add
        self.op(0x22); // local.tee
        self.uleb(u64::from(L_E));
        self.load64(tag);
        // ... tagged with this page and the current epoch.
        self.get(L_ADDR);
        self.const64(!0xfff);
        self.and();
        self.get(L_STATE);
        self.load64(STATE_JEPOCH);
        self.or();
        self.op(0x51); // i64.eq
        self.op(0x71);
        self.get(L_STATE);
        self.load64(STATE_JEPOCH);
        self.op(0xa7);
        self.const32(1);
        self.op(0x71);
        self.op(0x71);
    }
    /// The host address of `L_ADDR` through the jtlb entry at `L_E` + `tag` (an i32).
    fn jtlb_host(&mut self, tag: u32) {
        self.get(L_ADDR);
        self.get(L_E);
        self.load64(tag + 8);
        self.add();
        self.op(0xa7);
    }
    /// Push `size` bytes of guest memory at the address in `L_ADDR`: from RAM
    /// when the jtlb holds its page, else through `env.rd`.
    fn read(&mut self, size: u8, here: Here) {
        self.jtlb_hit(size, 0);
        self.op(0x04); // if (result i64)
        self.op(0x7e);
        self.jtlb_host(0);
        let (op, align) = match size {
            1 => (0x31, 0), // i64.load8_u
            2 => (0x33, 1), // i64.load16_u
            4 => (0x35, 2), // i64.load32_u
            _ => (0x29, 3), // i64.load
        };
        self.op(op);
        self.uleb(align);
        self.uleb(0);
        self.op(0x05); // else
        self.get(L_STATE);
        self.get(L_ADDR);
        self.const32(u32::from(size));
        self.op(0x10);
        self.uleb(u64::from(F_RD));
        self.stop_unless(here);
        self.get(L_STATE);
        self.load64(STATE_VAL);
        self.op(0x0b); // end
    }
    /// Write the low `size` bytes of local `from` at the address in `L_ADDR`:
    /// into RAM when the jtlb holds its page for writing, else through `env.wr`.
    fn write(&mut self, size: u8, from: u32, here: Here) {
        self.jtlb_hit(size, 16);
        self.op(0x04); // if
        self.op(0x40);
        self.jtlb_host(16);
        self.get(from);
        let (op, align) = match size {
            1 => (0x3c, 0), // i64.store8
            2 => (0x3d, 1), // i64.store16
            4 => (0x3e, 2), // i64.store32
            _ => (0x37, 3), // i64.store
        };
        self.op(op);
        self.uleb(align);
        self.uleb(0);
        self.op(0x05); // else
        self.get(L_STATE);
        self.get(L_ADDR);
        self.get(from);
        self.const32(u32::from(size));
        self.op(0x10);
        self.uleb(u64::from(F_WR));
        self.stop_unless(here);
        self.op(0x0b); // end
    }
    /// Put the address of a memory operand in `L_ADDR`, with the `FS` or
    /// `GS` base added for an operand with that prefix, as `step_fast` adds it.
    fn address(&mut self, e: &Fast) {
        if e.mode == M_ABS {
            self.const64(e.target);
        } else {
            self.const64(e.disp as i64 as u64);
            if e.rm != NONE {
                self.reg(e.rm, 8);
                self.add();
            }
            if e.index != NONE {
                self.reg(e.index, 8);
                self.const64(u64::from(e.scale));
                self.shl();
                self.add();
            }
        }
        if e.seg != 0 {
            self.get(L_STATE);
            self.load64(if e.seg == 1 { STATE_FS } else { STATE_GS });
            self.add();
        }
        self.set(L_ADDR);
    }
    /// Push the r/m operand, `size` bytes of it. A memory operand leaves its
    /// address in `L_ADDR`.
    fn load_rm(&mut self, e: &Fast, size: u8, here: Here) {
        if e.mode == M_REG {
            self.opreg(e, e.rm, size);
        } else {
            self.address(e);
            self.read(size, here);
        }
    }
    /// Store local `from` in the r/m operand. A memory operand's address is
    /// already in `L_ADDR`.
    fn store_rm(&mut self, e: &Fast, size: u8, from: u32, here: Here) {
        if e.mode == M_REG {
            self.set_opreg(e, e.rm, size, from);
        } else {
            self.write(size, from, here);
        }
    }
    /// From operands in `L_A` and `L_B`, leave an ALU result in `L_R`.
    fn alu(&mut self, sub: u8, size: u8, pending: Pending) {
        // A logic instruction leaves AF as the arithmetic one before it set it.
        // It overwrites every other flag, so only that AF is written out: a
        // carry across bit 4, the same for an addition and a subtraction of
        // any size.
        if !matches!(sub, 0 | 5 | 7) {
            let af = |c: &mut Code| {
                c.get(L_STATE);
                c.get(L_STATE);
                c.load64(STATE_RFLAGS);
                c.const64(!flag::AF);
                c.and();
                c.get(L_FA);
                c.get(L_FB);
                c.xor();
                c.get(L_FR);
                c.xor();
                c.const64(flag::AF);
                c.and();
                c.or();
                c.store64(STATE_RFLAGS);
            };
            match pending {
                Pending::Add(_) | Pending::Sub(_) => af(self),
                Pending::Dynamic => {
                    // Codes 2 and 3 are the arithmetic ones.
                    self.get(L_PK);
                    self.const32(2);
                    self.op(0x71); // i32.and
                    self.op(0x04); // if
                    self.op(0x40);
                    af(self);
                    self.op(0x0b); // end
                }
                _ => {}
            }
        }
        self.get(L_A);
        self.get(L_B);
        match sub {
            0 => self.add(),
            1 => self.or(),
            4 => self.and(),
            5 | 7 => self.sub(),
            _ => self.xor(),
        }
        self.mask(size);
        self.set(L_R);
    }
    /// The instruction whose result is in `L_R` is done: its flags are pending.
    fn alu_done(&mut self, sub: u8, size: u8) -> Pending {
        for (from, to) in [(L_A, L_FA), (L_B, L_FB), (L_R, L_FR)] {
            self.get(from);
            self.set(to);
        }
        match sub {
            0 => Pending::Add(size),
            5 | 7 => Pending::Sub(size),
            _ => Pending::Logic(size),
        }
    }
    /// Push whether condition `cc` holds, as [`Cpu::cond`] reads it from `rflags`.
    fn cond(&mut self, cc: u8) {
        let bit = |c: &mut Code, n: u64| {
            c.get(L_A);
            c.const64(n);
            c.shr_u();
        };
        self.get(L_STATE);
        self.load64(STATE_RFLAGS);
        self.set(L_A);
        match cc >> 1 {
            0 => bit(self, 11),
            1 => bit(self, 0),
            2 => bit(self, 6),
            3 => {
                bit(self, 0);
                bit(self, 6);
                self.or();
            }
            4 => bit(self, 7),
            5 => bit(self, 2),
            n => {
                bit(self, 7);
                bit(self, 11);
                self.xor();
                if n == 7 {
                    bit(self, 6);
                    self.or();
                }
            }
        }
        self.const64(u64::from(cc & 1));
        self.xor();
        self.const64(1);
        self.and();
        self.op(0xa7); // i32.wrap_i64
    }
}

/// Whether an instruction ends a piece: a branch, direct or not.
fn ends_piece(kind: u8) -> bool {
    matches!(kind, K_JCC | K_JMP | K_CALL | K_RET | K_CALL_RM | K_JMP_RM)
}

/// Whether register operand `n` of `e`, `size` bytes, is AH, CH, DH or BH: a
/// byte register 4..8 without REX.
fn high(e: &Fast, n: u8, size: u8) -> bool {
    size == 1 && !e.rex && (4..8).contains(&n)
}

/// Whether the instruction is one a block can hold.
fn covers(e: &Fast) -> bool {
    let alu = matches!(e.sub, 0 | 1 | 4 | 5 | 6 | 7);
    match e.kind {
        K_NOP | K_JCC | K_JMP | K_CALL | K_RET | K_PUSH | K_PUSH_IMM | K_POP => true,
        K_ALU_RM_R | K_ALU_R_RM | K_ALU_RM_IMM | K_ALU_ACC_IMM => alu,
        K_TEST_RM_R | K_MOV_RM_R | K_MOV_R_RM | K_MOV_R_IMM | K_MOV_RM_IMM => true,
        K_LEA => e.mode != M_REG,
        K_MOVZX | K_MOVSX | K_MOVSXD => true,
        K_INCDEC | K_PUSH_RM | K_CALL_RM | K_JMP_RM | K_XCHG => true,
        // DIV and IDIV of 32 or 64 bits only.
        K_GROUP3 => e.sub < 6 || matches!(e.size, 4 | 8),
        // ROL, ROR, SHL/SAL, SHR, SAR of 32 or 64 bits; of 8 or 16 bits by a
        // constant below the width (a count from CL, or past the width, which
        // 8- and 16-bit counts can be, is the interpreter's).
        K_SHIFT => {
            matches!(e.sub, 0 | 1 | 4..=7)
                && (matches!(e.size, 4 | 8)
                    || (e.imm != SHIFT_BY_CL && (e.imm & 31) < u64::from(e.size) * 8))
        }
        K_SETCC | K_CMOV | K_IMUL | K_CVT | K_BITSCAN | K_XMM => true,
        _ => false,
    }
}

/// Emit one covered instruction. `true` when it ends the block: it set `rip`.
fn emit(c: &mut Code, here: &mut Here, e: &Fast) -> bool {
    let size = e.size;
    let at = *here;
    let next = e.tag.wrapping_add(u64::from(e.len));
    match e.kind {
        K_ALU_RM_R | K_ALU_R_RM | K_ALU_RM_IMM | K_ALU_ACC_IMM => {
            match e.kind {
                K_ALU_RM_R => {
                    c.load_rm(e, size, at);
                    c.set(L_A);
                    c.opreg(e, e.reg, size);
                    c.set(L_B);
                }
                K_ALU_R_RM => {
                    c.load_rm(e, size, at);
                    c.set(L_B);
                    c.opreg(e, e.reg, size);
                    c.set(L_A);
                }
                K_ALU_RM_IMM => {
                    c.load_rm(e, size, at);
                    c.set(L_A);
                    c.const64(e.imm & Cpu::mask(size));
                    c.set(L_B);
                }
                _ => {
                    c.reg(RAX as u8, size);
                    c.set(L_A);
                    c.const64(e.imm & Cpu::mask(size));
                    c.set(L_B);
                }
            }
            c.alu(e.sub, size, at.pending);
            if e.sub != 7 {
                match e.kind {
                    K_ALU_RM_R | K_ALU_RM_IMM => c.store_rm(e, size, L_R, at),
                    K_ALU_R_RM => c.set_opreg(e, e.reg, size, L_R),
                    _ => c.set_reg(RAX as u8, size, L_R),
                }
            }
            here.pending = c.alu_done(e.sub, size);
        }
        K_TEST_RM_R => {
            c.load_rm(e, size, at);
            c.set(L_A);
            c.opreg(e, e.reg, size);
            c.set(L_B);
            // TEST is AND with the result thrown away.
            c.alu(4, size, at.pending);
            here.pending = c.alu_done(4, size);
        }
        K_MOV_RM_R => {
            c.opreg(e, e.reg, size);
            c.set(L_R);
            if e.mode != M_REG {
                c.address(e);
            }
            c.store_rm(e, size, L_R, at);
        }
        K_MOV_R_RM => {
            c.load_rm(e, size, at);
            c.set(L_R);
            c.set_opreg(e, e.reg, size, L_R);
        }
        K_MOV_R_IMM => {
            c.const64(e.imm & Cpu::mask(size));
            c.set(L_R);
            c.set_opreg(e, e.reg, size, L_R);
        }
        K_MOV_RM_IMM => {
            c.const64(e.imm & Cpu::mask(size));
            c.set(L_R);
            if e.mode != M_REG {
                c.address(e);
            }
            c.store_rm(e, size, L_R, at);
        }
        K_LEA => {
            c.address(e);
            c.get(L_ADDR);
            c.mask(size);
            c.set(L_R);
            c.set_reg(e.reg, size, L_R);
        }
        K_MOVZX | K_MOVSX | K_MOVSXD => {
            let from = if e.kind == K_MOVSXD { 4 } else { e.sub };
            c.load_rm(e, from, at);
            if e.kind != K_MOVZX {
                c.op(match from {
                    1 => 0xc2, // i64.extend8_s
                    2 => 0xc3, // i64.extend16_s
                    _ => 0xc4, // i64.extend32_s
                });
            }
            c.mask(size);
            c.set(L_R);
            c.set_reg(e.reg, size, L_R);
        }
        K_PUSH | K_PUSH_IMM => {
            if e.kind == K_PUSH {
                c.reg(e.reg, 8);
            } else {
                c.const64(e.imm);
            }
            c.set(L_R);
            c.reg(RSP as u8, 8);
            c.const64(8);
            c.sub();
            c.set(L_ADDR);
            c.write(8, L_R, at);
            c.set_reg(RSP as u8, 8, L_ADDR);
        }
        K_POP | K_RET => {
            c.reg(RSP as u8, 8);
            c.set(L_ADDR);
            c.read(8, at);
            c.set(L_R);
            c.get(L_ADDR);
            c.const64(8);
            c.add();
            c.set(L_ADDR);
            c.set_reg(RSP as u8, 8, L_ADDR);
            if e.kind == K_POP {
                c.set_reg(e.reg, 8, L_R);
            } else {
                c.get(L_STATE);
                c.get(L_R);
                c.store64(STATE_RIP);
                return true;
            }
        }
        K_INCDEC => {
            c.load_rm(e, size, at);
            c.set(L_A);
            c.get(L_A);
            c.const64(1);
            if e.sub == 1 {
                c.sub();
            } else {
                c.add();
            }
            c.mask(size);
            c.set(L_R);
            c.store_rm(e, size, L_R, at);
            // The flags of an ADD or SUB of 1, but CF as it was: work out the
            // pending flags first, keep CF, then these.
            c.flags(at.pending);
            c.get(L_A);
            c.set(L_FA);
            c.const64(1);
            c.set(L_FB);
            c.get(L_R);
            c.set(L_FR);
            c.get(L_STATE);
            c.load64(STATE_RFLAGS);
            c.const64(flag::CF);
            c.and();
            c.set(L_ADDR);
            c.flags(if e.sub == 1 {
                Pending::Sub(size)
            } else {
                Pending::Add(size)
            });
            c.get(L_STATE);
            c.get(L_STATE);
            c.load64(STATE_RFLAGS);
            c.const64(!flag::CF);
            c.and();
            c.get(L_ADDR);
            c.or();
            c.store64(STATE_RFLAGS);
            here.pending = Pending::None;
        }
        K_XCHG => {
            c.load_rm(e, size, at);
            c.set(L_A);
            c.opreg(e, e.reg, size);
            c.set(L_B);
            c.store_rm(e, size, L_B, at);
            c.set_opreg(e, e.reg, size, L_A);
        }
        K_GROUP3 => match e.sub {
            0 | 1 => {
                c.load_rm(e, size, at);
                c.set(L_A);
                c.const64(e.imm & Cpu::mask(size));
                c.set(L_B);
                c.alu(4, size, at.pending);
                here.pending = c.alu_done(4, size);
            }
            2 => {
                // NOT: no flags.
                c.load_rm(e, size, at);
                c.const64(Cpu::mask(size));
                c.xor();
                c.set(L_R);
                c.store_rm(e, size, L_R, at);
            }
            3 => {
                // NEG is 0 - a, flags and all: CF is 0 < a.
                c.load_rm(e, size, at);
                c.set(L_B);
                c.const64(0);
                c.set(L_A);
                c.alu(5, size, at.pending);
                c.store_rm(e, size, L_R, at);
                here.pending = c.alu_done(5, size);
            }
            4 | 5 => {
                // MUL and IMUL: rDX:rAX (AX for a byte) = rAX * r/m; CF and
                // OF say the high half is more than the low half's extension.
                let signed = e.sub == 5;
                let bits = u64::from(size) * 8;
                c.load_rm(e, size, at);
                if signed {
                    c.sext(size);
                }
                c.set(L_B);
                c.reg(RAX as u8, size);
                if signed {
                    c.sext(size);
                }
                c.set(L_A);
                c.get(L_A);
                c.get(L_B);
                c.mul();
                c.set(L_R);
                if size == 8 {
                    c.mulhi(signed);
                    c.set(L_T0);
                    c.get(L_T0);
                    if signed {
                        c.get(L_R);
                        c.const64(63);
                        c.op(0x87); // i64.shr_s
                    } else {
                        c.const64(0);
                    }
                    c.op(0x52); // i64.ne
                    c.set(L_C);
                    c.set_reg(RAX as u8, 8, L_R);
                    c.set_reg(RDX as u8, 8, L_T0);
                } else {
                    if signed {
                        c.get(L_R);
                        c.mask(size);
                        c.sext(size);
                        c.get(L_R);
                    } else {
                        c.get(L_R);
                        c.const64(bits);
                        c.shr_u();
                        c.const64(0);
                    }
                    c.op(0x52); // i64.ne
                    c.set(L_C);
                    if size == 1 {
                        c.get(L_R);
                        c.mask(2);
                        c.set(L_R);
                        c.set_reg(RAX as u8, 2, L_R);
                    } else {
                        c.get(L_R);
                        c.const64(bits);
                        c.shr_u();
                        c.mask(size);
                        c.set(L_T0);
                        c.get(L_R);
                        c.mask(size);
                        c.set(L_R);
                        c.set_reg(RAX as u8, size, L_R);
                        c.set_reg(RDX as u8, size, L_T0);
                    }
                }
                c.flags(at.pending);
                here.pending = Pending::None;
                c.put_flags(flag::CF | flag::OF, |c| {
                    c.get(L_C);
                    c.op(0xad); // i64.extend_i32_u
                    c.const64(flag::CF | flag::OF);
                    c.mul();
                });
            }
            _ => {
                // DIV and IDIV of 32 or 64 bits, when the quotient is sure to
                // fit (else the block stops before it, and the interpreter
                // raises #DE or divides 128 bits). No flag changes.
                let signed = e.sub == 7;
                c.load_rm(e, size, at);
                if signed {
                    c.sext(size);
                }
                c.set(L_B);
                let (div, rem) = if signed { (0x7f, 0x81) } else { (0x80, 0x82) };
                // The divisor is not 0.
                c.get(L_B);
                c.const64(0);
                c.op(0x52); // i64.ne
                if size == 8 {
                    c.reg(RAX as u8, 8);
                    c.set(L_A);
                    // rDX is rAX's extension, and not i64::MIN / -1.
                    c.reg(RDX as u8, 8);
                    if signed {
                        c.get(L_A);
                        c.const64(63);
                        c.op(0x87); // i64.shr_s
                    } else {
                        c.const64(0);
                    }
                    c.op(0x51); // i64.eq
                    c.op(0x71); // i32.and
                    if signed {
                        c.get(L_A);
                        c.const64(1 << 63);
                        c.op(0x52);
                        c.get(L_B);
                        c.const64(u64::MAX);
                        c.op(0x52);
                        c.op(0x72); // i32.or
                        c.op(0x71);
                    }
                    c.stop_unless(at);
                } else {
                    // The dividend: EDX:EAX.
                    c.reg(RDX as u8, 4);
                    c.const64(32);
                    c.shl();
                    c.reg(RAX as u8, 4);
                    c.or();
                    c.set(L_A);
                    if signed {
                        // Not i64::MIN / -1, which WebAssembly traps on.
                        c.get(L_A);
                        c.const64(1 << 63);
                        c.op(0x52);
                        c.get(L_B);
                        c.const64(u64::MAX);
                        c.op(0x52);
                        c.op(0x72);
                        c.op(0x71);
                    } else {
                        // EDX below the divisor: the quotient fits 32 bits.
                        c.reg(RDX as u8, 4);
                        c.get(L_B);
                        c.op(0x54); // i64.lt_u
                        c.op(0x71);
                    }
                    c.stop_unless(at);
                }
                c.get(L_A);
                c.get(L_B);
                c.op(div);
                c.set(L_R);
                if signed && size == 4 {
                    // The quotient fits 32 bits.
                    c.get(L_R);
                    c.sext(4);
                    c.get(L_R);
                    c.op(0x51);
                    c.stop_unless(at);
                }
                c.get(L_A);
                c.get(L_B);
                c.op(rem);
                c.mask(size);
                c.set(L_T0);
                c.get(L_R);
                c.mask(size);
                c.set(L_R);
                c.set_reg(RAX as u8, size, L_R);
                c.set_reg(RDX as u8, size, L_T0);
            }
        },
        K_XMM => {
            // XMM registers stay in the state; a 128-bit memory operand is
            // two 8-byte accesses, as `xmm_load_rm` and `xmm_store_rm` make.
            let half = |n: u8, hi: bool| STATE_XMM + u32::from(n) * 16 + if hi { 8 } else { 0 };
            let put = |c: &mut Code, n: u8, hi: bool, from: u32| {
                c.get(L_STATE);
                c.get(from);
                c.store64(half(n, hi));
            };
            let take = |c: &mut Code, n: u8, hi: bool, to: u32| {
                c.get(L_STATE);
                c.load64(half(n, hi));
                c.set(to);
            };
            // The r/m operand's 128 bits (or low 64) into L_A and L_B.
            let load = |c: &mut Code, both: bool| {
                if e.mode == M_REG {
                    take(c, e.rm, false, L_A);
                    if both {
                        take(c, e.rm, true, L_B);
                    }
                } else {
                    c.address(e);
                    c.read(8, at);
                    c.set(L_A);
                    if both {
                        c.get(L_ADDR);
                        c.const64(8);
                        c.add();
                        c.set(L_ADDR);
                        c.read(8, at);
                        c.set(L_B);
                    }
                }
            };
            match e.sub {
                0 | 6 => {
                    load(c, true);
                    if e.sub == 6 {
                        for (hi, l) in [(false, L_A), (true, L_B)] {
                            c.get(l);
                            c.get(L_STATE);
                            c.load64(half(e.reg, hi));
                            c.xor();
                            c.set(l);
                        }
                    }
                    put(c, e.reg, false, L_A);
                    put(c, e.reg, true, L_B);
                }
                1 => {
                    take(c, e.reg, false, L_A);
                    take(c, e.reg, true, L_B);
                    if e.mode == M_REG {
                        put(c, e.rm, false, L_A);
                        put(c, e.rm, true, L_B);
                    } else {
                        c.address(e);
                        c.write(8, L_A, at);
                        c.get(L_ADDR);
                        c.const64(8);
                        c.add();
                        c.set(L_ADDR);
                        c.write(8, L_B, at);
                    }
                }
                2 | 4 => {
                    if e.sub == 2 {
                        c.load_rm(e, size, at);
                        c.set(L_A);
                    } else {
                        load(c, false);
                    }
                    c.const64(0);
                    c.set(L_B);
                    put(c, e.reg, false, L_A);
                    put(c, e.reg, true, L_B);
                }
                3 => {
                    c.get(L_STATE);
                    c.load64(half(e.reg, false));
                    c.mask(size);
                    c.set(L_R);
                    if e.mode != M_REG {
                        c.address(e);
                    }
                    c.store_rm(e, size, L_R, at);
                }
                _ => {
                    take(c, e.reg, false, L_R);
                    if e.mode == M_REG {
                        put(c, e.rm, false, L_R);
                    } else {
                        c.address(e);
                        c.write(8, L_R, at);
                    }
                }
            }
        }
        K_SETCC => {
            here.pending = c.cond_now(at.pending, e.sub);
            c.op(0xad); // i64.extend_i32_u
            c.set(L_R);
            if e.mode != M_REG {
                c.address(e);
            }
            c.store_rm(e, 1, L_R, at);
        }
        K_CMOV => {
            // The source is read whatever the condition, and the destination
            // written: a false one still clears a 32-bit register's upper half.
            c.load_rm(e, size, at);
            c.set(L_B);
            c.get(L_B);
            c.reg(e.reg, size);
            here.pending = c.cond_now(at.pending, e.sub);
            c.op(0x1b); // select
            c.set(L_R);
            c.set_reg(e.reg, size, L_R);
        }
        K_IMUL => {
            // IMUL r, r/m (and r, r/m, imm): only CF and OF change, set when the
            // product does not fit the operand size.
            c.load_rm(e, size, at);
            c.sext(size);
            c.set(L_A);
            if e.sub == 0 {
                c.reg(e.reg, size);
                c.sext(size);
            } else {
                c.const64(e.imm);
            }
            c.set(L_B);
            c.get(L_A);
            c.get(L_B);
            c.mul();
            c.set(L_R);
            if size == 8 {
                c.mulhi(true);
                c.get(L_R);
                c.const64(63);
                c.op(0x87); // i64.shr_s
            } else {
                c.get(L_R);
                c.mask(size);
                c.sext(size);
                c.get(L_R);
            }
            c.op(0x52); // i64.ne
            c.set(L_C);
            c.get(L_R);
            c.mask(size);
            c.set(L_R);
            c.set_reg(e.reg, size, L_R);
            c.flags(at.pending);
            here.pending = Pending::None;
            c.put_flags(flag::CF | flag::OF, |c| {
                c.get(L_C);
                c.op(0xad);
                c.const64(flag::CF | flag::OF);
                c.mul();
            });
        }
        K_CVT => {
            c.reg(RAX as u8, 8);
            if e.sub == 0 {
                // CBW, CWDE, CDQE: rAX from its lower half, sign-extended.
                c.sext(size / 2);
                c.mask(size);
                c.set(L_R);
                c.set_reg(RAX as u8, size, L_R);
            } else {
                // CWD, CDQ, CQO: rDX all rAX's sign.
                c.const64(64 - u64::from(size) * 8);
                c.shl();
                c.const64(63);
                c.op(0x87); // i64.shr_s
                c.mask(size);
                c.set(L_R);
                c.set_reg(RDX as u8, size, L_R);
            }
        }
        K_BITSCAN => {
            let bits = u64::from(size) * 8;
            c.load_rm(e, size, at);
            c.set(L_B);
            c.flags(at.pending);
            here.pending = Pending::None;
            if e.sub < 2 {
                // BSF, BSR: ZF says the source is 0, and then the destination
                // is left as it was.
                c.put_flags(flag::ZF, |c| {
                    c.get(L_B);
                    c.op(0x50); // i64.eqz
                    c.op(0xad);
                    c.const64(6);
                    c.shl();
                });
                c.get(L_B);
                c.const64(0);
                c.op(0x52); // i64.ne
                c.op(0x04); // if
                c.op(0x40);
                if e.sub == 0 {
                    c.get(L_B);
                    c.op(0x7a); // i64.ctz
                } else {
                    c.const64(63);
                    c.get(L_B);
                    c.op(0x79); // i64.clz
                    c.sub();
                }
                c.set(L_R);
                c.set_reg(e.reg, size, L_R);
                c.op(0x0b); // end
            } else {
                // TZCNT, LZCNT: the width for a source of 0; CF says it was 0,
                // ZF that the count is.
                c.get(L_B);
                if e.sub == 2 {
                    if size < 8 {
                        c.const64(1 << bits);
                        c.or();
                    }
                    c.op(0x7a); // i64.ctz
                } else {
                    c.op(0x79); // i64.clz
                    c.const64(64 - bits);
                    c.sub();
                }
                c.set(L_R);
                c.set_reg(e.reg, size, L_R);
                c.put_flags(flag::CF | flag::ZF, |c| {
                    c.get(L_B);
                    c.op(0x50); // i64.eqz
                    c.op(0xad);
                    c.get(L_R);
                    c.op(0x50);
                    c.op(0xad);
                    c.const64(6);
                    c.shl();
                    c.or();
                });
            }
        }
        K_SHIFT if e.sub <= 1 => {
            // ROL and ROR, as `shift_rotate`: the count is cut to 5 or 6 bits
            // (so it is below the width); a count of 0 changes nothing but
            // zero-extends a 32-bit register; otherwise only CF changes (ROL the
            // result's low bit, ROR its sign), and OF for a count of 1 (the sign
            // XOR CF for ROL, the top two bits XORed for ROR).
            let bits = u64::from(size) * 8;
            let top = bits - 1;
            if e.imm == SHIFT_BY_CL {
                c.reg(RCX as u8, 8);
                c.const64(bits - 1);
                c.and();
            } else {
                c.const64(e.imm & (bits - 1));
            }
            c.set(L_B);
            c.flags(at.pending);
            c.get(L_B);
            c.op(0x50); // i64.eqz
            c.op(0x04); // if
            c.op(0x40);
            if e.mode == M_REG && size == 4 {
                c.reg(e.rm, 4);
                c.set(L_R);
                c.set_reg(e.rm, 4, L_R);
            }
            c.op(0x05); // else
            c.load_rm(e, size, at);
            c.set(L_A);
            c.get(L_A);
            if size < 4 {
                // 8 or 16 bits, by a constant below the width (`covers`): the
                // two halves shifted into place and joined.
                let n = e.imm & 31;
                let (first, second) = if e.sub == 0 {
                    (0x86, 0x88)
                } else {
                    (0x88, 0x86)
                }; // i64.shl, i64.shr_u
                c.const64(n);
                c.op(first);
                c.get(L_A);
                c.const64(bits - n);
                c.op(second);
                c.or();
                c.const64(Cpu::mask(size));
                c.and();
            } else if size == 8 {
                c.get(L_B);
                c.op(if e.sub == 0 { 0x89 } else { 0x8a }); // i64.rotl / i64.rotr
            } else {
                c.op(0xa7); // i32.wrap_i64
                c.get(L_B);
                c.op(0xa7);
                c.op(if e.sub == 0 { 0x77 } else { 0x78 }); // i32.rotl / i32.rotr
                c.op(0xad); // i64.extend_i32_u
            }
            c.set(L_R);
            c.store_rm(e, size, L_R, at);
            // CF.
            c.get(L_STATE);
            c.get(L_STATE);
            c.load64(STATE_RFLAGS);
            c.const64(!flag::CF);
            c.and();
            c.get(L_R);
            if e.sub == 0 {
                c.const64(1);
                c.and();
            } else {
                c.const64(top);
                c.shr_u();
            }
            c.or();
            c.store64(STATE_RFLAGS);
            // OF, for a count of 1 only.
            c.get(L_B);
            c.const64(1);
            c.op(0x51); // i64.eq
            c.op(0x04);
            c.op(0x40);
            c.get(L_STATE);
            c.get(L_STATE);
            c.load64(STATE_RFLAGS);
            c.const64(!flag::OF);
            c.and();
            c.get(L_R);
            c.const64(top);
            c.shr_u();
            c.get(L_R);
            if e.sub == 0 {
                c.const64(1);
            } else {
                c.const64(top - 1);
                c.shr_u();
                c.const64(1);
            }
            c.and();
            c.xor();
            c.const64(11);
            c.shl();
            c.or();
            c.store64(STATE_RFLAGS);
            c.op(0x0b); // end (count 1)
            c.op(0x0b); // end (count 0 or not)
            here.pending = Pending::None;
        }
        K_SHIFT => {
            // As `shift_rotate`: the count is cut to 5 or 6 bits; a count of 0
            // changes no flag and touches no memory, and only zero-extends a
            // 32-bit register; otherwise CF is the last bit out, ZF, SF and PF
            // follow the result, AF is left, and OF is set only for a count of 1.
            let bits = u64::from(size) * 8;
            let top = bits - 1;
            let m = Cpu::mask(size);
            if e.imm == SHIFT_BY_CL {
                c.reg(RCX as u8, 8);
                c.const64(bits - 1);
                c.and();
            } else {
                c.const64(e.imm & (bits - 1));
            }
            c.set(L_B);
            // The flags before it, settled: both ways out leave them in `rflags`.
            c.flags(at.pending);
            c.get(L_B);
            c.op(0x50); // i64.eqz
            c.op(0x04); // if
            c.op(0x40);
            if e.mode == M_REG && size == 4 {
                c.reg(e.rm, 4);
                c.set(L_R);
                c.set_reg(e.rm, 4, L_R);
            }
            c.op(0x05); // else
            c.load_rm(e, size, at);
            c.set(L_A);
            // The value as signed, for SAR: in L_R for now.
            if e.sub == 7 {
                c.get(L_A);
                if size < 8 {
                    c.const64(64 - bits);
                    c.shl();
                    c.const64(64 - bits);
                    c.op(0x87); // i64.shr_s
                }
                c.set(L_R);
            }
            // CF: the last bit shifted out.
            match e.sub {
                5 => {
                    c.get(L_A);
                    c.get(L_B);
                    c.const64(1);
                    c.sub();
                    c.shr_u();
                }
                7 => {
                    c.get(L_R);
                    c.get(L_B);
                    c.const64(1);
                    c.sub();
                    c.op(0x87);
                }
                _ => {
                    c.get(L_A);
                    c.const64(bits);
                    c.get(L_B);
                    c.sub();
                    c.shr_u();
                }
            }
            c.const64(1);
            c.and();
            c.op(0xa7); // i32.wrap_i64
            c.op(0x21); // local.set
            c.uleb(u64::from(L_C));
            // The result.
            match e.sub {
                5 => {
                    c.get(L_A);
                    c.get(L_B);
                    c.shr_u();
                }
                7 => {
                    c.get(L_R);
                    c.get(L_B);
                    c.op(0x87);
                    c.const64(m);
                    c.and();
                }
                _ => {
                    c.get(L_A);
                    c.get(L_B);
                    c.shl();
                    c.const64(m);
                    c.and();
                }
            }
            c.set(L_R);
            c.store_rm(e, size, L_R, at);
            // CF, ZF, SF and PF.
            c.get(L_STATE);
            c.get(L_STATE);
            c.load64(STATE_RFLAGS);
            c.const64(!(flag::CF | flag::ZF | flag::SF | flag::PF));
            c.and();
            c.op(0x20); // local.get
            c.uleb(u64::from(L_C));
            c.op(0xad); // i64.extend_i32_u
            c.or();
            c.get(L_R);
            c.op(0x50);
            c.op(0xad);
            c.const64(6);
            c.shl();
            c.or();
            c.get(L_R);
            c.const64(top);
            c.shr_u();
            c.const64(7);
            c.shl();
            c.or();
            c.get(L_R);
            c.const64(0xff);
            c.and();
            c.op(0x7b); // i64.popcnt
            c.const64(1);
            c.and();
            c.const64(1);
            c.xor();
            c.const64(2);
            c.shl();
            c.or();
            c.store64(STATE_RFLAGS);
            // OF, for a count of 1 only: SHL the sign out XOR CF, SHR the old sign, SAR 0.
            c.get(L_B);
            c.const64(1);
            c.op(0x51); // i64.eq
            c.op(0x04);
            c.op(0x40);
            c.get(L_STATE);
            c.get(L_STATE);
            c.load64(STATE_RFLAGS);
            c.const64(!flag::OF);
            c.and();
            match e.sub {
                5 => {
                    c.get(L_A);
                    c.const64(top);
                    c.shr_u();
                }
                7 => c.const64(0),
                _ => {
                    c.get(L_R);
                    c.const64(top);
                    c.shr_u();
                    c.op(0x20);
                    c.uleb(u64::from(L_C));
                    c.op(0xad);
                    c.xor();
                }
            }
            c.const64(11);
            c.shl();
            c.or();
            c.store64(STATE_RFLAGS);
            c.op(0x0b); // end (count 1)
            c.op(0x0b); // end (count 0 or not)
            here.pending = Pending::None;
        }
        K_PUSH_RM => {
            c.load_rm(e, 8, at);
            c.set(L_R);
            c.reg(RSP as u8, 8);
            c.const64(8);
            c.sub();
            c.set(L_ADDR);
            c.write(8, L_R, at);
            c.set_reg(RSP as u8, 8, L_ADDR);
        }
        K_JMP_RM => {
            c.load_rm(e, 8, at);
            c.set(L_R);
            c.get(L_STATE);
            c.get(L_R);
            c.store64(STATE_RIP);
            return true;
        }
        K_CALL_RM => {
            c.load_rm(e, 8, at);
            c.set(L_B);
            c.const64(next);
            c.set(L_R);
            c.reg(RSP as u8, 8);
            c.const64(8);
            c.sub();
            c.set(L_ADDR);
            c.write(8, L_R, at);
            c.set_reg(RSP as u8, 8, L_ADDR);
            c.get(L_STATE);
            c.get(L_B);
            c.store64(STATE_RIP);
            return true;
        }
        K_CALL => {
            c.const64(next);
            c.set(L_R);
            c.reg(RSP as u8, 8);
            c.const64(8);
            c.sub();
            c.set(L_ADDR);
            c.write(8, L_R, at);
            c.set_reg(RSP as u8, 8, L_ADDR);
            c.get(L_STATE);
            c.const64(e.target);
            c.store64(STATE_RIP);
            return true;
        }
        K_JMP => {
            c.get(L_STATE);
            c.const64(e.target);
            c.store64(STATE_RIP);
            return true;
        }
        K_JCC => {
            // As a block's last instruction: the flags are worked out first.
            c.flags(at.pending);
            here.pending = Pending::None;
            c.get(L_STATE);
            c.const64(e.target);
            c.const64(next);
            c.cond(e.sub);
            c.op(0x1b); // select
            c.store64(STATE_RIP);
            return true;
        }
        _ => {}
    }
    false
}

/// A straight run of covered instructions, and where it goes next.
pub(super) struct Piece {
    /// Its instructions, decoded, all of them covered.
    pub recs: Vec<Fast>,
    /// Where control goes after it: the taken and the fall-through address of
    /// a closing `Jcc`, the target of a `JMP`, the next address after a piece
    /// that just stops. Empty after a `CALL` or `RET`, which set `rip` themselves.
    pub next: Vec<u64>,
    /// After a `CALL`: where its `RET` will come back to, worth compiling too.
    pub back: Option<u64>,
}

impl Piece {
    /// The covered run at the start of `records`, ending at its first branch;
    /// `None` when the first instruction is not covered.
    pub(super) fn from(records: &[Fast]) -> Option<Piece> {
        let mut recs = Vec::new();
        let mut span = 0usize;
        for e in records.iter().take(MAX_INSNS) {
            if !covers(e) || span + e.len as usize > MAX_SPAN {
                break;
            }
            span += e.len as usize;
            recs.push(*e);
            if ends_piece(e.kind) {
                break;
            }
        }
        let last = *recs.last()?;
        let after = last.tag.wrapping_add(u64::from(last.len));
        let next = match last.kind {
            K_JCC => vec![last.target, after],
            K_JMP => vec![last.target],
            K_CALL | K_RET | K_CALL_RM | K_JMP_RM => Vec::new(),
            _ => vec![after],
        };
        let back = matches!(last.kind, K_CALL | K_CALL_RM).then_some(after);
        Some(Piece { recs, next, back })
    }
    fn start(&self) -> u64 {
        self.recs[0].tag
    }
    fn end(&self) -> u64 {
        let last = self.recs[self.recs.len() - 1];
        last.tag.wrapping_add(u64::from(last.len))
    }
}

/// Compile the longest run of instructions at the start of `records` that a
/// block can hold, as a region of one piece. `None` when it cannot hold the first.
#[cfg(test)]
pub(super) fn compile(records: &[Fast]) -> Option<Block> {
    compile_region(&[Piece::from(records)?], false)
}

/// A module's types: the block, `rd`, `wr`, and the stop helper.
const TYPES: &[u8] = &[
    5, // five
    0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f, // (i32, i32, i32, i32) -> i32
    0x60, 3, 0x7f, 0x7e, 0x7f, 1, 0x7f, // (i32, i64, i32) -> i32
    0x60, 4, 0x7f, 0x7e, 0x7e, 0x7f, 1, 0x7f, // (i32, i64, i64, i32) -> i32
    // The stop helper: (i32, i64, i32, i32, i64, i64, i64) -> i32
    0x60, 7, 0x7f, 0x7e, 0x7f, 0x7f, 0x7e, 0x7e, 0x7e, 1, 0x7f,
    // The leave helper: (i32, i32) -> i32
    0x60, 2, 0x7f, 0x7f, 1, 0x7f,
];

/// A module's imports: env.memory (at least no pages), env.rd, env.wr, and
/// with `tail` the host's function table, env.table (funcref, at least none),
/// which its blocks go on into one another through.
fn imports(tail: bool) -> Vec<u8> {
    let mut imports = Code::with(vec![3 + u8::from(tail)]);
    let all: [(&str, &[u8]); 4] = [
        ("memory", &[0x02u8, 0x00, 0x00][..]),
        ("rd", &[0x00, 1]),
        ("wr", &[0x00, 2]),
        ("table", &[0x01, 0x70, 0x00, 0x00]),
    ];
    for (name, kind) in &all[..3 + usize::from(tail)] {
        imports.uleb(3);
        imports.b.extend_from_slice(b"env");
        imports.uleb(name.len() as u64);
        imports.b.extend_from_slice(name.as_bytes());
        imports.b.extend_from_slice(kind);
    }
    imports.b
}

/// Compile a region: `pieces[0]` is where it is entered; a successor that is
/// another piece's start runs that piece in the same call, through a loop at
/// the top of the function, and any other successor ends the call with `rip`
/// set to it. Before each piece the function checks that the piece fits in
/// the room it was given, and stops before it if not, so a call runs at most
/// `room` instructions and stops only between instructions, as the
/// interpreter would.
///
/// With `tail`, a function that goes on into another page's
/// ([`CHAIN`] in its answer) does it itself, by a tail call through the
/// imported table, so a chain of pages costs no return to the run loop.
pub(super) fn compile_region(pieces: &[Piece], tail: bool) -> Option<Block> {
    pieces.first()?;
    let k = pieces.len();
    let index = |a: u64| pieces.iter().position(|p| p.start() == a);
    let mut c = Code::new();
    // Inside the exit block (opened below, around all of this).
    c.depth = 1;
    c.get(L_ACC);
    c.const32(3);
    c.op(0x76); // i32.shr_u
    c.set(L_N);
    c.get(L_ACC);
    c.const32(7);
    c.op(0x71);
    c.set(L_REX);
    c.op(0x03); // loop
    c.op(0x40);
    for _ in 0..k {
        c.op(0x02); // block
        c.op(0x40);
    }
    // The dispatch: label j, from here, is the block whose end piece j follows.
    c.get(L_PC);
    c.op(0x0e); // br_table
    c.uleb(k as u64);
    for j in 0..k {
        c.uleb(j as u64);
    }
    c.uleb(0);
    for (i, piece) in pieces.iter().enumerate() {
        c.op(0x0b); // end of the block piece `i` follows
                    // From here the loop is `k - 1 - i` labels out.
        let to_loop = (k - 1 - i) as u64;
        let m = piece.recs.len() as u32;
        // Room for the whole piece, or stop before it.
        c.get(L_N);
        c.const32(m);
        c.op(0x6a); // i32.add
        c.get(L_ROOM);
        c.op(0x4b); // i32.gt_u
        c.op(0x04); // if
        c.op(0x40);
        // Out before it, with the flags the piece before left worked out.
        c.get(L_STATE);
        c.const64(piece.start());
        c.get(L_N);
        c.const32(3);
        c.op(0x74); // i32.shl
        c.get(L_REX);
        c.op(0x72); // i32.or
        c.get(L_PK);
        c.get(L_FA);
        c.get(L_FB);
        c.get(L_FR);
        c.op(0x10); // call
        c.uleb(u64::from(F_STOP));
        c.exit();
        c.op(0x0b); // end
        let mut here = Here {
            pending: Pending::Dynamic,
            at: piece.start(),
            done: 0,
            rex_prev: None,
        };
        let last = piece.recs[piece.recs.len() - 1];
        for e in &piece.recs {
            here.at = e.tag;
            // A closing JMP or Jcc is done below, as a move within the region
            // or a way out of it.
            if !(core::ptr::eq(e, &piece.recs[piece.recs.len() - 1])
                && matches!(e.kind, K_JMP | K_JCC))
            {
                emit(&mut c, &mut here, e);
            }
            here.done += 1;
            here.rex_prev = Some(note(e));
        }
        // What the next piece gets pending: this one's, or for a piece that
        // ends in a Jcc with nothing known pending, nothing (the Jcc reads
        // `rflags`, so they are worked out here).
        let mut carry = here.pending;
        if last.kind == K_JCC && carry == Pending::Dynamic {
            c.flags(carry);
            carry = Pending::None;
        }
        if carry != Pending::Dynamic {
            c.const32(pending_code(carry));
            c.set32(L_PK);
        }
        c.get(L_N);
        c.const32(m);
        c.op(0x6a);
        c.set(L_N);
        c.const32(note(&last));
        c.set(L_REX);
        // Go to `a`: the piece there, or out with `rip` at it. `depth` labels
        // of `if` lie between here and the piece's own level.
        let go = |c: &mut Code, a: u64, depth: u64| match index(a) {
            Some(j) => {
                c.const32(j as u32);
                c.set(L_PC);
                c.op(0x0c); // br
                c.uleb(to_loop + depth);
            }
            None => {
                // Out of the function: `rflags` whole first.
                c.flags(carry);
                c.leave(Some(a));
            }
        };
        match (last.kind, piece.next.as_slice()) {
            (K_JCC, &[taken, fall]) => {
                c.cond_now(carry, last.sub);
                c.op(0x04); // if
                c.op(0x40);
                go(&mut c, taken, 1);
                c.op(0x05); // else
                go(&mut c, fall, 1);
                c.op(0x0b); // end
            }
            (_, &[to]) => go(&mut c, to, 0),
            // A CALL or RET set `rip`.
            _ => {
                c.flags(carry);
                c.leave(None);
            }
        }
    }
    c.op(0x0b); // end of the loop
    c.op(0x00); // unreachable
    c.op(0x0b); // end of the exit block: its answer is on the stack
                // The way out: the answer kept, the registers written back.
    c.set32(L_RET);
    for n in 0..16u32 {
        if c.written & 1 << n != 0 {
            c.get(L_STATE);
            c.get(L_G0 + n);
            c.store64(STATE_R + n * 8);
        }
    }
    if tail {
        // Going on: into the function and piece `jit_chain` names, with the
        // same room and what ran so far, in place of this function's frame.
        c.get(L_RET);
        c.const32(CHAIN);
        c.op(0x71); // i32.and
        c.op(0x04); // if
        c.op(0x40);
        c.get(L_STATE);
        c.get(L_STATE);
        c.load64(STATE_TAILS);
        c.const64(1);
        c.add();
        c.store64(STATE_TAILS);
        c.get(L_STATE);
        c.get(L_ROOM);
        c.get(L_STATE);
        c.load32(STATE_CHAIN);
        c.get(L_RET);
        c.const32(!CHAIN);
        c.op(0x71);
        c.get(L_STATE);
        c.load32(STATE_CHAIN + 4);
        c.op(0x13); // return_call_indirect
        c.uleb(0); //   type 0, the block's
        c.uleb(0); //   table 0
        c.op(0x0b); // end
    }
    c.op(0x20); // local.get
    c.uleb(u64::from(L_RET));
    c.op(0x0b); // end of the function

    // The module around the one function.
    let mut body = Code::new();
    body.uleb(6); // six runs of locals:
    body.uleb(7); //   seven i64
    body.op(0x7e);
    body.uleb(4); //   four i32
    body.op(0x7f);
    body.uleb(16); //   the sixteen registers, i64
    body.op(0x7e);
    body.uleb(1); //   the answer, i32
    body.op(0x7f);
    body.uleb(2); //   two scratch i64
    body.op(0x7e);
    body.uleb(1); //   the pending flags' code, i32
    body.op(0x7f);
    // The registers it uses, in.
    for n in 0..16u32 {
        if c.used & 1 << n != 0 {
            body.get(L_STATE);
            body.load64(STATE_R + n * 8);
            body.set(L_G0 + n);
        }
    }
    body.b.extend_from_slice(&[0x02, 0x7f]); // the exit block, answering an i32
    body.b.extend_from_slice(&c.b);

    let mut m = Code::new();
    m.b.extend_from_slice(b"\0asm\x01\0\0\0");
    let section = |m: &mut Code, id: u8, content: &[u8]| {
        m.op(id);
        m.uleb(content.len() as u64);
        m.b.extend_from_slice(content);
    };
    section(&mut m, 1, TYPES);
    section(&mut m, 2, &imports(tail));
    // Functions: the block (type 0, function 2, after the two imports) and
    // the stop helper (type 3, function 3).
    section(&mut m, 3, &[3, 0, 3, 4]);
    let mut exports = Code::with(vec![1]);
    exports.uleb(5);
    exports.b.extend_from_slice(b"block");
    exports.b.extend_from_slice(&[0x00, 0x02]);
    section(&mut m, 7, &exports.b);
    let mut code = Code::with(vec![3]);
    code.uleb(body.b.len() as u64);
    code.b.extend_from_slice(&body.b);
    for helper in [stop_helper(), leave_helper()] {
        code.uleb(helper.len() as u64);
        code.b.extend_from_slice(&helper);
    }
    section(&mut m, 10, &code.b);

    let lo = pieces.iter().map(Piece::start).min()?;
    let hi = pieces.iter().map(Piece::end).max()?;
    Some(Block {
        body: body.b,
        bytes: m.b,
        lo,
        span: (hi - lo) as u32,
        entries: pieces
            .iter()
            .map(|p| (p.start(), p.recs.len() as u8))
            .collect(),
    })
}

impl Cpu {
    /// Give the machine something that runs compiled blocks, or take it away.
    /// Like the fast path it is an optimisation only: a machine runs the same
    /// with or without it.
    pub fn set_block_host(&mut self, host: Option<Box<dyn BlockHost>>) {
        // Compiled code's own translation cache, while there is compiled code.
        self.jtlb = if host.is_some() {
            vec![0; TLB_SETS * 4]
        } else {
            Vec::new()
        };
        self.jtlb_ptr = if host.is_some() {
            self.jtlb.as_ptr() as u64
        } else {
            0
        };
        self.jtlb_key = (u64::MAX, 0, 0, 0, 0);
        self.dispatch = if host.is_some() {
            vec![0; DISPATCH_SLOTS * 8]
        } else {
            Vec::new()
        };
        self.dispatch_ptr = if host.is_some() {
            self.dispatch.as_ptr() as u64
        } else {
            0
        };
        self.tlb_ver = if host.is_some() {
            vec![0; TLB_SETS]
        } else {
            Vec::new()
        };
        self.tlb_ver_ptr = if host.is_some() {
            self.tlb_ver.as_ptr() as u64
        } else {
            0
        };
        self.dispatch_epoch = 1;
        self.jit_tail = host.as_ref().is_some_and(|h| h.tail_calls());
        self.blocks = host;
        self.jit_cache = Vec::new();
        self.jit_pages = Vec::new();
        self.jit_page_index = BTreeMap::new();
        self.jit_entries = BTreeMap::new();
        self.code_bits = Vec::new();
    }

    /// Let every compiled block go: the pages compiled, the dispatch slots and
    /// the addresses' heat are forgotten, and the host may reuse its blocks.
    /// The machine runs on as before, compiling again what it reaches again.
    pub fn flush_compiled(&mut self) {
        if let Some(host) = self.blocks.as_mut() {
            host.forget_all();
        }
        self.dispatch_bump();
        self.jit_cache.fill(Slot::EMPTY);
        self.jit_pages.clear();
        self.jit_page_index.clear();
        self.jit_entries.clear();
        self.code_bits.clear();
        self.jtlb_bump();
        self.jit_flushed_bytes = self.jit_stats.module_bytes;
        self.jit_stats.flushes += 1;
    }

    /// How many times an address must be reached before it is compiled. Making
    /// a block costs its host real time, so this is the host's to choose.
    pub fn set_block_heat(&mut self, times: u32) {
        self.jit_hot = times.clamp(2, u32::MAX - 1);
    }

    /// How many guest instructions compiled blocks have run.
    pub fn block_insns(&self) -> u64 {
        self.jit_insns
    }

    /// What the compiler tier did, counted.
    pub fn block_stats(&self) -> BlockStats {
        BlockStats {
            pages: self.jit_page_index.len() as u64,
            tails: self.jit_tails,
            ..self.jit_stats
        }
    }

    /// Start or stop counting the instructions quiet stretches run outside
    /// compiled blocks; stopping forgets the counts.
    pub fn set_block_census(&mut self, on: bool) {
        self.jit_census = on.then(Default::default);
    }

    /// The counts: `(why, opcode, times)`, most frequent first. `why` is 0
    /// when the fast path does not decode the instruction, 1 when it does but
    /// no block covers it, and when a block would cover it but none ran: 2 not
    /// hot yet, 3 too little room, 4 its code page not in the TLB, 5 the block
    /// stopped before its first instruction (a memory access refused), 6
    /// anything else (code changed, compiling gave nothing). `opcode` is the
    /// first byte after the prefixes, or `0x0f00 | byte` for a two-byte one;
    /// bit 15 marks an `FS`/`GS` prefix.
    pub fn block_census(&self) -> Vec<(u8, u16, u64)> {
        let mut out: Vec<(u8, u16, u64)> = self
            .jit_census
            .iter()
            .flat_map(|m| m.iter().map(|(&(why, op), &n)| (why, op, n)))
            .collect();
        out.sort_by_key(|r| core::cmp::Reverse(r.2));
        out
    }

    /// After [`Cpu::run_block`] ran nothing: whether a block may start at the
    /// next instruction, so the run loop should look there. Not after code
    /// that is only not hot yet, or a stretch short of room.
    pub(super) fn look_after_miss(&self) -> bool {
        !matches!(self.jit_why, WHY_COLD | WHY_ROOM)
    }

    /// Count the instruction at `rip`, which no block is about to run.
    pub(super) fn census(&mut self) {
        let Some(p) = self.quiet_fetch(self.rip) else {
            return;
        };
        if p + 16 > self.ram.len() {
            return;
        }
        let bytes: [u8; 16] = self.ram[p..p + 16].try_into().unwrap();
        let mut i = 0;
        let mut seg = false;
        while i < 15 {
            match bytes[i] {
                0x64 | 0x65 => seg = true,
                0x66 | 0x67 | 0xf2 | 0xf3 | 0xf0 | 0x2e | 0x3e | 0x26 | 0x36 | 0x40..=0x4f => {}
                _ => break,
            }
            i += 1;
        }
        let mut op = u16::from(bytes[i]);
        if op == 0x0f {
            op = 0x0f00 | u16::from(bytes[i + 1]);
        }
        if seg {
            op |= 0x8000;
        }
        let e = Fast::decode(self.rip, &bytes);
        let why = if e.kind == K_SLOW {
            0
        } else if !covers(&e) {
            1
        } else {
            self.jit_why
        };
        if let Some(m) = self.jit_census.as_mut() {
            *m.entry((why, op)).or_insert(0) += 1;
        }
    }

    /// The state a block reads and writes — the registers, `rip`, `rflags`
    /// and the scratch word — as words and where from `state` each is. A
    /// [`BlockHost`] that cannot share the machine's own memory with its blocks
    /// copies these in before a run and hands them back after it.
    pub fn block_state(&self) -> [(usize, u64); BLOCK_STATE_WORDS] {
        let mut out = [(0usize, 0u64); BLOCK_STATE_WORDS];
        for (n, r) in self.r.iter().enumerate() {
            out[n] = (STATE_R as usize + n * 8, *r);
        }
        out[16] = (STATE_RIP as usize, self.rip);
        out[17] = (STATE_RFLAGS as usize, self.rflags);
        out[18] = (STATE_VAL as usize, self.jit_val);
        out[19] = (STATE_FS as usize, self.seg[SegId::Fs as usize].base);
        out[20] = (STATE_GS as usize, self.seg[SegId::Gs as usize].base);
        for (n, x) in self.xmm.iter().enumerate() {
            out[21 + 2 * n] = (STATE_XMM as usize + n * 16, *x as u64);
            out[22 + 2 * n] = (STATE_XMM as usize + n * 16 + 8, (*x >> 64) as u64);
        }
        out[53] = (STATE_TAILS as usize, self.jit_tails);
        out
    }

    /// Put back the state a block left: the words of [`Cpu::block_state`], in
    /// its order.
    pub fn set_block_state(&mut self, words: &[u64; BLOCK_STATE_WORDS]) {
        self.r.copy_from_slice(&words[..16]);
        self.rip = words[16];
        self.rflags = words[17];
        for (n, x) in self.xmm.iter_mut().enumerate() {
            *x = u128::from(words[21 + 2 * n]) | u128::from(words[22 + 2 * n]) << 64;
        }
        self.jit_tails = words[53];
    }

    /// Where `size` bytes at `addr` are in RAM, when reaching them changes
    /// nothing: the TLB already holds a translation that permits the access,
    /// and they are ordinary RAM inside one page.
    fn quiet_ram(&self, addr: u64, size: u32, write: bool) -> Option<usize> {
        if self.fault.is_some() || !matches!(size, 1 | 2 | 4 | 8) {
            return None;
        }
        if (addr & 0xfff) + u64::from(size) > 0x1000 {
            return None;
        }
        let pa = if self.paging() {
            let pcid = self.active_pcid();
            let page = addr & !0xfff;
            let t = &self.tlb[(page >> 12) as usize & (TLB_SETS - 1)];
            let user = self.cpl == 3;
            let hit = t.valid
                && t.tag == page
                && t.gen == self.tlb_gen
                && t.pcid as usize == pcid
                && t.pgen == self.pcid_gen[pcid];
            if !hit
                || (user && !t.user_ok)
                || (write && !t.writable && (user || self.cr0 & CR0_WP != 0))
            {
                return None;
            }
            t.frame | (addr & 0xfff)
        } else {
            // With paging off nothing has made the page present yet: a page of
            // a machine resumed by name that has not arrived is the slow path's.
            if self.pager.as_ref().is_some_and(|p| p.is_absent(addr >> 12)) {
                return None;
            }
            addr
        };
        let end = pa.checked_add(u64::from(size))?;
        if end > VIRTIO_BLK_BASE || end > self.ram.len() as u64 {
            return None;
        }
        Some(pa as usize)
    }

    /// A block's `env.rd`: `size` bytes of guest memory at `addr`, or `None`
    /// when reading them is more than a plain load. `None` changes nothing.
    pub fn block_read(&mut self, addr: u64, size: u32) -> Option<u64> {
        self.jit_stats.reads += 1;
        let Some(at) = self.quiet_ram(addr, size, false) else {
            self.jit_stats.refused_accesses += 1;
            return None;
        };
        let mut word = [0u8; 8];
        word[..size as usize].copy_from_slice(&self.ram[at..at + size as usize]);
        let value = u64::from_le_bytes(word);
        self.jit_val = value;
        self.jtlb_fill(addr, at, false);
        Some(value)
    }

    /// A block's `env.wr`: store the low `size` bytes of `value` at `addr`.
    /// `false` when that is more than a plain store, and then nothing changed.
    pub fn block_write(&mut self, addr: u64, size: u32, value: u64) -> bool {
        self.jit_stats.writes += 1;
        let Some(at) = self.quiet_ram(addr, size, true) else {
            self.jit_stats.refused_accesses += 1;
            return false;
        };
        // A store into a page compiled code was made from: the interpreter
        // does that one, and the code is checked before it runs again.
        if self.code_bits.get(at >> 12).is_some_and(|b| *b != 0)
            || self
                .code_bits
                .get((at + size as usize - 1) >> 12)
                .is_some_and(|b| *b != 0)
        {
            self.jit_stats.refused_accesses += 1;
            return false;
        }
        self.ram[at..at + size as usize].copy_from_slice(&value.to_le_bytes()[..size as usize]);
        self.jtlb_fill(addr, at, true);
        true
    }

    /// Remember, for compiled code, that the page of `addr` is RAM at `at` for
    /// reads (or writes): the emulator has just said yes to this access there.
    ///
    /// The jtlb mirrors the TLB set for set, so an entry is never right where
    /// [`Cpu::quiet_ram`] would say no:
    /// - a fill or a single-page invalidation of a TLB set drops the jtlb's
    ///   ([`Cpu::jtlb_drop`]);
    /// - everything else `quiet_ram` looks at (the TLB and PCID generations,
    ///   the active PCID, CPL, `CR0.WP`, paging) is the jtlb's key, and the
    ///   epoch moves when it changes ([`Cpu::jtlb_sync`]);
    /// - a page that becomes code drops every entry, so no write entry maps
    ///   code (`block_write` refuses code pages, as before).
    fn jtlb_fill(&mut self, addr: u64, at: usize, write: bool) {
        if self.jtlb.is_empty() {
            return;
        }
        let page = addr & !0xfff;
        let set = (page >> 12) as usize & (TLB_SETS - 1);
        let host = self.ram.as_ptr() as u64 + (at as u64 & !0xfff);
        let o = set * 4 + if write { 2 } else { 0 };
        self.jtlb[o] = page | self.jtlb_epoch;
        self.jtlb[o + 1] = host.wrapping_sub(page);
    }

    /// Drop the jtlb's entries for TLB set `set`, and move the set's count,
    /// so a dispatch slot whose page is in it checks its TLB entry again.
    pub(super) fn jtlb_drop(&mut self, set: usize) {
        if !self.jtlb.is_empty() {
            self.jtlb[set * 4] = 0;
            self.jtlb[set * 4 + 2] = 0;
            self.tlb_ver[set] = self.tlb_ver[set].wrapping_add(1);
        }
    }

    /// Put `start` in the dispatch table: the run loop has just checked
    /// everything about entering compiled page function `name` at piece
    /// `entry` there (the fetch, the code, the room), with its page in RAM at
    /// `frame`. While the epoch and the context stay, and the TLB entry the
    /// page was fetched through is still there, entering it from another page
    /// is the same entry.
    fn dispatch_fill(&mut self, start: u64, name: u32, entry: u32, frame: usize) {
        if self.dispatch.is_empty() {
            return;
        }
        let at = ((start ^ (start >> 12)) as usize & (DISPATCH_SLOTS - 1)) * 8;
        self.dispatch[at] = start;
        self.dispatch[at + 1] = (self.dispatch_epoch & 0xffff_ffff) | (frame as u64 >> 12) << 32;
        self.dispatch[at + 2] = u64::from(entry) | u64::from(name) << 32;
        self.dispatch[at + 3] = self.dispatch_ctx;
        // Its page's TLB entry is the one just fetched through.
        self.dispatch[at + 4] = u64::from(self.tlb_ver[(start >> 12) as usize & (TLB_SETS - 1)]);
    }

    /// Drop every dispatch slot: the epoch moves (kept odd; the table is
    /// cleared when it wraps, so an old slot can never be current again).
    fn dispatch_bump(&mut self) {
        self.dispatch_epoch = self.dispatch_epoch.wrapping_add(2) & 0xffff_ffff;
        if self.dispatch_epoch == 1 {
            self.dispatch.fill(0);
        }
    }

    /// Drop every jtlb entry: the epoch moves (and the table is cleared when
    /// the epoch's 11 bits wrap, so an old tag can never be current again).
    fn jtlb_bump(&mut self) {
        let next = ((self.jtlb_epoch >> 1) + 1) & 0x7ff;
        if next == 0 {
            self.jtlb.fill(0);
        }
        self.jtlb_epoch = (next << 1) | 1;
    }

    /// Before compiled code runs: the epoch moves if what the jtlb's entries
    /// were made under has changed.
    fn jtlb_sync(&mut self) {
        if self.jtlb.is_empty() {
            return;
        }
        self.tlb_ptr = self.tlb.as_ptr() as u64;
        let pcid = self.active_pcid();
        let key = (
            self.tlb_gen,
            pcid as u16,
            self.pcid_gen[pcid],
            self.cpl,
            (self.cr0 & CR0_WP) | u64::from(self.paging()),
        );
        if key != self.jtlb_key {
            self.jtlb_key = key;
            self.jtlb_bump();
        }
        // The dispatch table's slots each carry their context: the CPL, so a
        // system call and its return (which change only that) leave them; and
        // the PCID and its flush generation, so a switch to another address
        // space and back, or a flush of one space, leaves the others'.
        self.dispatch_ctx = u64::from(self.cpl)
            | u64::from(self.paging()) << 7
            | (pcid as u64) << 8
            | (self.pcid_gen[pcid] & ((1 << 44) - 1)) << 20;
        let dkey = (self.tlb_gen, 0, 0, self.paging());
        if dkey != self.dispatch_key {
            self.dispatch_key = dkey;
            self.dispatch_bump();
        }
        // Code that changed: every page is checked anew through the run loop.
        if self.code_gen != self.dispatch_code_gen {
            self.dispatch_code_gen = self.code_gen;
            self.dispatch_bump();
        }
    }

    /// How many quiet instructions may run from step `i` before one of the
    /// per-step checks of [`Cpu::run`] would have something to do.
    ///
    /// [`Cpu::run_quiet`] stops at every sixteenth step, where the timers count
    /// down. A block may run across those steps as long as no timer can expire
    /// at one of them: counting a timer down without it expiring raises nothing,
    /// and nothing can read the count in between, because reading it is not a
    /// quiet instruction. [`Cpu::skip_quiet`] does the counting afterwards.
    pub(super) fn quiet_room(&self, i: u64, max_steps: u64) -> u64 {
        let mut room = max_steps - i;
        let Some(sys) = self.sys.as_ref() else {
            return room;
        };
        if (sys.uart.ier & 0x02 != 0 && !sys.uart.thre_pending)
            || (sys.uart.ier & 0x01 != 0 && sys.uart.in_cursor < sys.uart.input.len())
        {
            return 0;
        }
        if sys.virtionet.is_some() {
            if i & 0x3ff == 0 {
                return 0;
            }
            room = room.min(0x400 - (i & 0x3ff));
        }
        // Count-downs until the first timer that is armed expires.
        let pit = (sys.pit.enabled && sys.pit.reload != 0).then(|| {
            u64::from(if sys.pit.counter == 0 {
                sys.pit.reload
            } else {
                sys.pit.counter
            })
        });
        let apic = (sys.lapic.enabled() && sys.lapic.current_count != 0)
            .then(|| u64::from(sys.lapic.current_count));
        let safe = [pit, apic]
            .into_iter()
            .flatten()
            .min()
            .map_or(1 << 16, |n| n.saturating_sub(1).min(1 << 16));
        // The step that brings `tdiv` to a multiple of `TICK_DIV` counts down;
        // `safe` of those may pass.
        let to_next = TICK_DIV - sys.tdiv % TICK_DIV;
        room.min(to_next + TICK_DIV * safe - 1)
    }

    /// Account for `n` quiet instructions a block ran: the clocks, as `n` calls
    /// of [`Cpu::sys_tick`] would have left them.
    pub(super) fn skip_quiet(&mut self, n: u64) {
        self.insns = self.insns.wrapping_add(n);
        self.jit_insns = self.jit_insns.wrapping_add(n);
        let Some(sys) = self.sys.as_mut() else {
            return;
        };
        sys.tsc = sys.tsc.wrapping_add(TSC_PER_STEP.wrapping_mul(n));
        let crossed = (sys.tdiv % TICK_DIV + n) / TICK_DIV;
        sys.tdiv = sys.tdiv.wrapping_add(n);
        for _ in 0..crossed {
            self.tick_down_counters();
        }
    }

    /// Where the instruction at `start` is in RAM, when fetching it changes
    /// nothing: the check [`Cpu::step_fast`] makes, without its fallback.
    fn quiet_fetch(&self, start: u64) -> Option<usize> {
        if self.fault.is_some() {
            return None;
        }
        if !self.paging() {
            return usize::try_from(start).ok();
        }
        let page = start & !0xfff;
        let pcid = self.active_pcid();
        let t = &self.tlb[(page >> 12) as usize & (TLB_SETS - 1)];
        (t.valid
            && t.tag == page
            && t.gen == self.tlb_gen
            && t.pcid as usize == pcid
            && t.pgen == self.pcid_gen[pcid]
            && !(self.cpl == 3 && !t.user_ok)
            && !(t.no_exec && self.efer & EFER_NXE != 0))
            .then_some((t.frame | (start & 0xfff)) as usize)
    }

    /// Decode and compile the code of one page, from `roots` (entry
    /// addresses in it), with the page at `frame` in RAM: the pieces reachable
    /// from them by the branches they end in, and the return addresses of
    /// the calls they make.
    fn compile_page(
        &self,
        roots: &[u64],
        frame: usize,
        held: &alloc::collections::BTreeSet<u64>,
    ) -> Option<Block> {
        let page = roots.first()? & !0xfff;
        let piece_at = |a: u64| -> Option<Piece> {
            let mut records = Vec::with_capacity(MAX_INSNS);
            let mut off = 0usize;
            while records.len() < MAX_INSNS && off < MAX_SPAN {
                let at = a.wrapping_add(off as u64);
                // Where the fast path would not take an instruction, no block
                // does; nor does one leave the page.
                if at & !0xfff != page || at & 0xfff > 0xff0 {
                    break;
                }
                let q = frame + (at & 0xfff) as usize;
                if q + 16 > self.ram.len() {
                    break;
                }
                let bytes: &[u8; 16] = self.ram[q..q + 16].try_into().unwrap();
                let e = Fast::decode(at, bytes);
                if e.kind == K_SLOW {
                    break;
                }
                off += e.len as usize;
                records.push(e);
                if ends_piece(e.kind) {
                    break;
                }
            }
            Piece::from(&records)
        };
        // Breadth first from the roots, within the page.
        let mut pieces: Vec<Piece> = Vec::new();
        let mut todo: Vec<u64> = roots.to_vec();
        let mut i = 0;
        while i < todo.len() && pieces.len() < MAX_PIECES {
            let a = todo[i];
            i += 1;
            // A piece another module of this page already holds is left to it:
            // going there leaves this module, and goes on into that one.
            if a & !0xfff != page
                || pieces.iter().any(|q| q.start() == a)
                || (!roots.contains(&a) && held.contains(&a))
            {
                continue;
            }
            let Some(q) = piece_at(a) else { continue };
            todo.extend(q.next.iter().copied());
            todo.extend(q.back);
            pieces.push(q);
        }
        compile_region(&pieces, self.jit_tail)
    }

    /// The compiled page and piece for `start`, at `p` in RAM, if its page has
    /// been compiled with a piece there; links `slot` to it.
    fn link(&mut self, at: usize, start: u64, p: usize) -> bool {
        let Some(&(id, entry)) = self.jit_entries.get(&(start, p & !0xfff)) else {
            return false;
        };
        let entry = usize::from(entry);
        let page = &self.jit_pages[id as usize];
        let slot = &mut self.jit_cache[at];
        slot.page = id;
        slot.version = page.version;
        slot.entry = entry as u16;
        slot.count = page.entries[entry].1;
        true
    }

    /// Compile the code at `start` into its page's newest module, with the
    /// entries that one already has, or into a new module for the page when
    /// that one is full; `false` when there is nothing to compile at `start`.
    fn compile_entry(&mut self, start: u64, p: usize) -> bool {
        let frame = p & !0xfff;
        let key = (start & !0xfff, frame);
        // A module of its own, never a recompile of one the page has: it holds
        // the pieces from `start` that no module of this page holds yet, and
        // goes on into those that do. Each piece is then compiled once, where
        // compiling the whole page again for every new entry compiled the same
        // code over and over (on apk add, 24 compiles a page).
        let held: alloc::collections::BTreeSet<u64> = self
            .jit_page_index
            .get(&key)
            .map(|ids| {
                ids.iter()
                    .flat_map(|&id| self.jit_pages[id as usize].entries.iter().map(|e| e.0))
                    .collect()
            })
            .unwrap_or_default();
        // With it, the other addresses of the page that are warm (a quarter
        // as hot) and not compiled yet: one module for what would otherwise be
        // several, each compiled and installed on its own a little later.
        let mut roots = alloc::vec![start];
        let page = start & !0xfff;
        let warm = (self.jit_hot / 4).max(2);
        let base = (page ^ (page >> 12)) as usize & (SLOTS - 1);
        for off in 0..0x1000usize {
            // The slots of the page's addresses: its offset XOR the page's bits.
            let s = &self.jit_cache[(base ^ off) & (SLOTS - 1)];
            if s.tag & !0xfff == page
                && s.tag != start
                && s.page == NO_BLOCK
                && s.heat != REFUSED
                && s.heat >= warm
                && !held.contains(&s.tag)
            {
                roots.push(s.tag);
            }
        }
        let b = self.compile_page(&roots, frame, &held);
        let Some(b) = b else {
            return false;
        };
        if !b.entries.iter().any(|e| e.0 == start) {
            return false;
        }
        self.jit_stats.compiles += 1;
        self.jit_stats.module_bytes += b.bytes.len() as u64;
        let Some(name) = self.blocks.as_mut().and_then(|h| h.install(&b.bytes)) else {
            // A host that cannot take a block is no host: every further
            // attempt would cost a compile and give nothing.
            self.set_block_host(None);
            return false;
        };
        let lo = (b.lo & 0xfff) as usize;
        let bytes = self.ram[frame + lo..frame + lo + b.span as usize].to_vec();
        if self.code_bits.is_empty() {
            self.code_bits = vec![0; self.ram.len().div_ceil(0x1000)];
        }
        if self.code_bits[frame >> 12] == 0 {
            // No write entry may map a page compiled code came from.
            self.jtlb_bump();
        }
        self.code_bits[frame >> 12] = 1;
        let page = PageCode {
            va: key.0,
            frame,
            block: name,
            version: 0,
            entries: b.entries,
            lo,
            bytes,
            gen: self.code_gen,
            alive: true,
            body: b.body,
        };
        let id = self.jit_pages.len() as u32;
        self.jit_page_index.entry(key).or_default().push(id);
        self.jit_pages.push(page);
        self.index_entries(id);
        true
    }

    /// Every page of compiled code this machine has made, as one WebAssembly
    /// module and its index: the module exports `b0`, `b1` … (a function each,
    /// as the page's own module had it); the index says, for each, its page (in
    /// guest addresses and in RAM), its pieces, and the guest code it was
    /// compiled from. Another machine resumed from the same state runs the same
    /// code: [`Cpu::install_compiled`] gives it all of it at once, compiled.
    /// `None` when nothing is compiled.
    ///
    /// The index: a u32 count, then for each function the page's address
    /// (u64), its frame (u64), where its code starts in the frame and how long
    /// it is (u32 each), the code, the number of pieces (u32), and each piece's
    /// start (u64) and size (u8). Little-endian.
    #[must_use]
    pub fn compiled_module(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        let pages: Vec<&PageCode> = self
            .jit_pages
            .iter()
            .filter(|p| p.alive && !p.body.is_empty())
            .collect();
        if pages.is_empty() {
            return None;
        }
        let n = pages.len() as u32;
        let mut m = Code::new();
        m.b.extend_from_slice(b"\0asm\x01\0\0\0");
        let section = |m: &mut Code, id: u8, content: &[u8]| {
            m.b.push(id);
            m.uleb(content.len() as u64);
            m.b.extend_from_slice(content);
        };
        section(&mut m, 1, TYPES);
        section(&mut m, 2, &imports(self.jit_tail));
        // Functions: one that is never called (so the stop helper is function
        // 3 and the leave helper 4, where every body calls them), the
        // helpers, then the blocks.
        let mut funcs = Code::new();
        funcs.uleb(u64::from(n) + 3);
        funcs.b.extend_from_slice(&[0, 3, 4]);
        funcs.b.extend(core::iter::repeat_n(0u8, n as usize));
        section(&mut m, 3, &funcs.b);
        let mut exports = Code::new();
        exports.uleb(u64::from(n));
        for i in 0..n {
            let name = alloc::format!("b{i}");
            exports.uleb(name.len() as u64);
            exports.b.extend_from_slice(name.as_bytes());
            exports.b.push(0x00);
            exports.uleb(u64::from(i) + 5);
        }
        section(&mut m, 7, &exports.b);
        let mut code = Code::new();
        code.uleb(u64::from(n) + 3);
        code.b.extend_from_slice(&[3, 0x00, 0x00, 0x0b]); // no locals; unreachable; end
        for helper in [stop_helper(), leave_helper()] {
            code.uleb(helper.len() as u64);
            code.b.extend_from_slice(&helper);
        }
        for page in &pages {
            code.uleb(page.body.len() as u64);
            code.b.extend_from_slice(&page.body);
        }
        section(&mut m, 10, &code.b);

        let mut index = Vec::new();
        index.extend_from_slice(&n.to_le_bytes());
        for page in &pages {
            index.extend_from_slice(&page.va.to_le_bytes());
            index.extend_from_slice(&(page.frame as u64).to_le_bytes());
            index.extend_from_slice(&(page.lo as u32).to_le_bytes());
            index.extend_from_slice(&(page.bytes.len() as u32).to_le_bytes());
            index.extend_from_slice(&page.bytes);
            index.extend_from_slice(&(page.entries.len() as u32).to_le_bytes());
            for (start, count) in &page.entries {
                index.extend_from_slice(&start.to_le_bytes());
                index.push(*count);
            }
        }
        Some((m.b, index))
    }

    /// Take the compiled pages of [`Cpu::compiled_module`]'s `index`, whose
    /// functions the host already runs under names `first`, `first + 1` …
    /// None is used before the code it was compiled from is found in memory
    /// where the index says, byte for byte (the first time it would run, as for
    /// any compiled page whose code may have changed). `false` when the index
    /// is not one, and then nothing is taken.
    pub fn install_compiled(&mut self, index: &[u8], first: u32) -> bool {
        use crate::emulator::{SnapshotError, SnapshotReader};
        let mut r = SnapshotReader::new(index);
        let mut pages = Vec::new();
        let read = || -> Result<Vec<PageCode>, SnapshotError> {
            let n = r.u32()?;
            for i in 0..n {
                let va = r.u64()?;
                let frame = usize::try_from(r.u64()?).map_err(|_| SnapshotError::Malformed)?;
                let lo = r.u32()? as usize;
                let len = r.u32()? as usize;
                let bytes = r.bytes(len)?.to_vec();
                if va & 0xfff != 0
                    || frame & 0xfff != 0
                    || lo + len > 0x1000
                    || frame + 0x1000 > self.ram.len()
                {
                    return Err(SnapshotError::Malformed);
                }
                let k = r.u32()?;
                let mut entries = Vec::new();
                for _ in 0..k {
                    let start = r.u64()?;
                    let count = r.u8()?;
                    if start & !0xfff != va {
                        return Err(SnapshotError::Malformed);
                    }
                    entries.push((start, count));
                }
                pages.push(PageCode {
                    va,
                    frame,
                    block: first + i,
                    version: 0,
                    entries,
                    lo,
                    bytes,
                    // Never the current generation: checked against memory first.
                    gen: u64::MAX,
                    alive: true,
                    body: Vec::new(),
                });
            }
            if !r.rest().is_empty() {
                return Err(SnapshotError::Malformed);
            }
            Ok(pages)
        };
        let Ok(pages) = read() else { return false };
        for page in pages {
            let id = self.jit_pages.len() as u32;
            self.jit_page_index
                .entry((page.va, page.frame))
                .or_default()
                .push(id);
            self.jit_pages.push(page);
            self.index_entries(id);
        }
        true
    }

    /// Whether the compiled page `id` was made from the code now in memory:
    /// at once while no store has touched a code page since it was last
    /// checked, by comparing its code otherwise. A page whose code changed is
    /// forgotten.
    fn page_is_current(&mut self, id: u32) -> bool {
        let gen = self.code_gen;
        let page = &self.jit_pages[id as usize];
        if !page.alive {
            return false;
        }
        if page.gen == gen {
            return true;
        }
        self.jit_stats.rechecks += 1;
        let from = page.frame + page.lo;
        if self.ram[from..from + page.bytes.len()] == page.bytes[..] {
            let frame = page.frame;
            self.jit_pages[id as usize].gen = gen;
            // (A machine whose compiled code all came from elsewhere has not
            // had to mark a code page before.)
            if self.code_bits.is_empty() {
                self.code_bits = vec![0; self.ram.len().div_ceil(0x1000)];
            }
            if self.code_bits[frame >> 12] == 0 {
                // No write entry may map a page compiled code came from.
                self.jtlb_bump();
            }
            self.code_bits[frame >> 12] = 1;
            return true;
        }
        self.jit_stats.code_changed += 1;
        let page = &mut self.jit_pages[id as usize];
        page.alive = false;
        let key = (page.va, page.frame);
        if let Some(ids) = self.jit_page_index.get_mut(&key) {
            ids.retain(|&i| i != id);
        }
        let frame = page.frame;
        for (start, _) in &self.jit_pages[id as usize].entries {
            if self
                .jit_entries
                .get(&(*start, frame))
                .is_some_and(|e| e.0 == id)
            {
                self.jit_entries.remove(&(*start, frame));
            }
        }
        false
    }

    /// Put the pieces of compiled page `id` in the index [`Cpu::link`] looks
    /// in; a piece another page already holds stays with it.
    fn index_entries(&mut self, id: u32) {
        let page = &self.jit_pages[id as usize];
        for (n, (start, _)) in page.entries.iter().enumerate() {
            self.jit_entries
                .entry((*start, page.frame))
                .or_insert((id, n as u16));
        }
    }

    /// Run compiled code at `rip`, if there is some and its piece there fits
    /// in `room` instructions; returns how many instructions ran. An address
    /// reached often enough is compiled here first.
    pub(super) fn run_block(&mut self, room: u64) -> u64 {
        if self.blocks.is_none() || !self.fast {
            return 0;
        }
        let start = self.rip;
        if self.jit_cache.is_empty() {
            self.jit_cache = vec![Slot::EMPTY; SLOTS];
        }
        let at = ((start ^ (start >> 12)) as usize) & (SLOTS - 1);
        self.jit_why = WHY_FETCH;
        let Some(p) = self.quiet_fetch(start) else {
            self.jit_stats.fetch_miss += 1;
            return 0;
        };
        if p + 16 > self.ram.len() {
            return 0;
        }
        self.jit_why = WHY_COLD;
        if self.jit_cache[at].tag != start {
            self.jit_cache[at] = Slot {
                tag: start,
                heat: 1,
                ..Slot::EMPTY
            };
            // An address that is already a piece of a compiled page needs no
            // heat of its own.
            if !self.link(at, start, p) {
                return 0;
            }
        }
        // A link to a page compiled again since: find the piece anew.
        let slot = self.jit_cache[at];
        if slot.page != NO_BLOCK {
            let page = &self.jit_pages[slot.page as usize];
            if !page.alive || page.version != slot.version || page.frame != p & !0xfff {
                self.jit_cache[at].page = NO_BLOCK;
                if !self.link(at, start, p) {
                    self.jit_cache[at].heat = 1;
                    return 0;
                }
            }
        }
        if self.jit_cache[at].page == NO_BLOCK {
            let heat = self.jit_cache[at].heat;
            if heat == REFUSED {
                self.jit_why = WHY_OTHER;
                return 0;
            }
            if heat + 1 < self.jit_hot {
                self.jit_cache[at].heat = heat + 1;
                return 0;
            }
            if self.jit_stats.module_bytes - self.jit_flushed_bytes > CODE_BUDGET {
                let keep = self.jit_cache[at];
                self.flush_compiled();
                self.jit_cache[at] = Slot {
                    page: NO_BLOCK,
                    ..keep
                };
            }
            self.jit_why = WHY_OTHER;
            if !(self.compile_entry(start, p) && self.link(at, start, p)) {
                // A host that could not take the block was let go, and with it
                // every slot: there is no slot left to mark.
                if self.blocks.is_none() {
                    return 0;
                }
                self.jit_cache[at].heat = REFUSED;
                self.jit_stats.refused += 1;
                return 0;
            }
        }
        let slot = self.jit_cache[at];
        if u64::from(slot.count) > room {
            self.jit_stats.room_short += 1;
            self.jit_stats.room_zero += u64::from(room == 0);
            self.jit_why = WHY_ROOM;
            return 0;
        }
        self.jit_why = WHY_OTHER;
        if !self.page_is_current(slot.page) {
            self.jit_cache[at].page = NO_BLOCK;
            self.jit_cache[at].heat = 1;
            return 0;
        }
        let name = self.jit_pages[slot.page as usize].block;
        // The code-page cache, refreshed as `step_fast` refreshes it.
        if self.paging() {
            let page = start & !0xfff;
            let pcid = self.active_pcid();
            if !(self.ifetch_gen == self.tlb_gen
                && self.ifetch_tag == page
                && self.ifetch_pcid as usize == pcid
                && self.ifetch_pgen == self.pcid_gen[pcid])
            {
                self.ifetch_tag = page;
                self.ifetch_frame = p as u64 & !0xfff;
                self.ifetch_gen = self.tlb_gen;
                self.ifetch_pcid = pcid as u16;
                self.ifetch_pgen = self.pcid_gen[pcid];
            }
        }
        let Some(mut host) = self.blocks.take() else {
            return 0;
        };
        let room = room.min(u64::from(u32::MAX >> 2)) as u32;
        self.jtlb_sync();
        self.dispatch_fill(start, name, u32::from(slot.entry), p);
        let mut raw = host.run(name, self, room, u32::from(slot.entry), 0);
        // On into the pages it went on to, as long as it goes on.
        while raw & CHAIN != 0 {
            self.jit_stats.chains += 1;
            let (piece, function) = (self.jit_chain as u32, (self.jit_chain >> 32) as u32);
            raw = host.run(function, self, room, piece, raw & !CHAIN);
        }
        self.blocks = Some(host);
        let (ran, last_rex, last_seg) = ((raw >> 3).min(room), raw & 1 == 1, raw >> 1 & 3);
        if ran > 0 && self.jit_census.is_some() {
            let r = self.rip;
            let to = self.jit_cache[((r ^ (r >> 12)) as usize) & (SLOTS - 1)];
            if self.jit_pages[slot.page as usize]
                .entries
                .iter()
                .any(|e| e.0 == r)
            {
                self.jit_stats.exits_same_page += 1;
            } else if to.tag == r && to.page != NO_BLOCK {
                self.jit_stats.exits_compiled += 1;
                let d = ((r ^ (r >> 12)) as usize & (DISPATCH_SLOTS - 1)) * 8;
                let t = self.tlb[(r >> 12) as usize & (TLB_SETS - 1)];
                let pcid = self.active_pcid();
                let why = if self.dispatch.get(d) != Some(&r) {
                    0
                } else if self.dispatch[d + 1] & 0xffff_ffff != self.dispatch_epoch & 0xffff_ffff {
                    1
                } else if self.paging()
                    && !(t.valid
                        && t.tag == r & !0xfff
                        && t.gen == self.tlb_gen
                        && t.pcid as usize == pcid
                        && t.pgen == self.pcid_gen[pcid]
                        && t.frame >> 12 == self.dispatch[d + 1] >> 32
                        && !t.no_exec
                        && (self.cpl != 3 || t.user_ok))
                {
                    2
                } else {
                    3
                };
                self.jit_stats.chain_misses[why] += 1;
            } else {
                self.jit_stats.exits_other += 1;
            }
        }
        if ran == 0 {
            self.jit_stats.empty_runs += 1;
            self.jit_why = WHY_EMPTY;
        } else {
            self.jit_stats.runs += 1;
            if ran < u32::from(slot.count) {
                self.jit_stats.stopped_early += 1;
            }
        }
        if ran > 0 {
            // What `step_fast` leaves set after the last of them.
            self.cur_seg = match last_seg {
                1 => Some(SegId::Fs),
                2 => Some(SegId::Gs),
                _ => None,
            };
            self.rex_present = last_rex;
            self.noisy = false;
        }
        u64::from(ran)
    }

    /// A store at `pa` in RAM: when compiled code was made from that page,
    /// every compiled page is checked against memory before it runs again.
    #[inline]
    pub(super) fn note_write(&mut self, pa: usize) {
        if let Some(b) = self.code_bits.get_mut(pa >> 12) {
            if *b != 0 {
                *b = 0;
                self.code_gen = self.code_gen.wrapping_add(1);
            }
        }
    }

    /// RAM was written other than by the guest's stores (a device, a loader):
    /// every compiled page is checked against memory before it runs again.
    pub(super) fn note_ram_changed(&mut self) {
        self.code_gen = self.code_gen.wrapping_add(1);
    }
}

/// A [`BlockHost`] over a WebAssembly interpreter. It is slower than the
/// x86-64 interpreter whose work it takes over: it is here to check compiled
/// blocks against that interpreter, on any host, not to speed anything up.
#[cfg(any(test, feature = "jit-wasmi"))]
pub mod wasmi_host {
    use super::*;
    use alloc::collections::BTreeMap;
    use wasmi::{
        Caller, Engine, Func, Linker, Memory, MemoryType, Module, Nullable, Ref, RefType, Store,
        Table, TableType, TypedFunc,
    };

    /// Where in the interpreter's memory a block's state is kept.
    const STATE_AT: usize = 64;
    /// The most instructions one call of a block may run here.
    const WASMI_ROOM: u32 = 64;
    /// Where this host keeps its copy of the dispatch table, so its blocks go
    /// on into one another as a browser's do. (Its machines run with paging
    /// off, so their blocks never look at the TLB.)
    const DISPATCH_AT: usize = (STATE_AT + BLOCK_STATE_BYTES + 63) & !63;
    /// And of the TLB sets' counts, and (with paging on) of the TLB.
    const TLBVER_AT: usize = DISPATCH_AT + DISPATCH_SLOTS * 64;
    const TLB_AT: usize = (TLBVER_AT + TLB_SETS * 4 + 63) & !63;

    /// Compiled blocks, run by `wasmi`.
    pub struct WasmiBlocks {
        engine: Engine,
        /// The machine a block is running for, while one runs.
        store: Store<*mut Cpu>,
        linker: Linker<*mut Cpu>,
        memory: Memory,
        blocks: Vec<TypedFunc<(i32, i32, i32, i32), i32>>,
        /// The same blocks, at their names: the table modules import as
        /// `env.table` when this host takes tail calls.
        table: Table,
        /// Whether its blocks go on into one another by tail calls.
        tail: bool,
        /// Modules already installed, by their bytes.
        known: BTreeMap<Vec<u8>, u32>,
    }

    impl WasmiBlocks {
        /// An empty host, whose blocks go on into one another through the
        /// run loop.
        pub fn new() -> Self {
            Self::with_tail_calls(false)
        }

        /// An empty host; with `tail`, its blocks go on into one another by
        /// tail calls through its table.
        pub fn with_tail_calls(tail: bool) -> Self {
            let engine = Engine::default();
            let mut store: Store<*mut Cpu> = Store::new(&engine, core::ptr::null_mut());
            // The state, and room past it for what blocks read through the
            // pointers this host leaves at 0 (the jtlb and the dispatch table),
            // which it never fills, so such reads stay in bounds and miss.
            let pages = (TLB_AT + TLB_SETS * TLB_ENTRY as usize)
                .max(STATE_AT + BLOCK_STATE_BYTES)
                .max(DISPATCH_SLOTS * 64 + 64)
                .max(TLB_SETS * 32 + 64)
                .div_ceil(0x10000) as u32;
            let memory = Memory::new(&mut store, MemoryType::new(pages, None))
                .expect("memory for one machine's state");
            let mut linker: Linker<*mut Cpu> = Linker::new(&engine);
            linker
                .define("env", "memory", memory)
                .expect("defines the memory");
            linker
                .func_wrap(
                    "env",
                    "rd",
                    move |mut caller: Caller<'_, *mut Cpu>, state: i32, addr: i64, size: i32| {
                        // SAFETY: `run` stores a pointer to the `Cpu` it holds
                        // exclusively for exactly as long as the block runs.
                        let cpu = unsafe { &mut **caller.data() };
                        match cpu.block_read(addr as u64, size as u32) {
                            Some(value) => {
                                let at = state as usize + STATE_VAL as usize;
                                memory
                                    .write(&mut caller, at, &value.to_le_bytes())
                                    .expect("the state is in memory");
                                1i32
                            }
                            None => 0,
                        }
                    },
                )
                .expect("defines rd");
            linker
                .func_wrap(
                    "env",
                    "wr",
                    |caller: Caller<'_, *mut Cpu>,
                     _state: i32,
                     addr: i64,
                     value: i64,
                     size: i32| {
                        // SAFETY: as for `rd`.
                        let cpu = unsafe { &mut **caller.data() };
                        i32::from(cpu.block_write(addr as u64, size as u32, value as u64))
                    },
                )
                .expect("defines wr");
            let table = Table::new(
                &mut store,
                TableType::new(RefType::Func, 0, None),
                Ref::from(<Nullable<Func>>::Null),
            )
            .expect("a table of blocks");
            linker
                .define("env", "table", table)
                .expect("defines the table");
            Self {
                engine,
                store,
                linker,
                memory,
                blocks: Vec::new(),
                table,
                tail,
                known: BTreeMap::new(),
            }
        }
    }

    /// The TLB as compiled code reads it, field by field at their places.
    fn tlb_bytes(cpu: &Cpu) -> Vec<u8> {
        let mut out = alloc::vec![0u8; TLB_SETS * TLB_ENTRY as usize];
        for (n, t) in cpu.tlb.iter().enumerate() {
            let e = &mut out[n * TLB_ENTRY as usize..];
            let mut put = |off: u32, bytes: &[u8]| {
                e[off as usize..off as usize + bytes.len()].copy_from_slice(bytes);
            };
            put(TLB_TAG, &t.tag.to_le_bytes());
            put(TLB_FRAME, &t.frame.to_le_bytes());
            put(TLB_USER, &[u8::from(t.user_ok)]);
            put(TLB_VALID, &[u8::from(t.valid)]);
            put(TLB_NX, &[u8::from(t.no_exec)]);
            put(TLB_PCID, &t.pcid.to_le_bytes());
            put(TLB_GEN, &t.gen.to_le_bytes());
            put(TLB_PGEN, &t.pgen.to_le_bytes());
        }
        out
    }

    impl WasmiBlocks {
        /// Name a block: the next place, in `blocks` and in the table alike.
        fn add(&mut self, func: Func) -> Option<u32> {
            let block = func.typed::<(i32, i32, i32, i32), i32>(&self.store).ok()?;
            let name = self.blocks.len() as u32;
            self.table
                .grow(&mut self.store, 1, Ref::from(Nullable::Val(func)))
                .ok()?;
            self.blocks.push(block);
            Some(name)
        }
    }

    impl Default for WasmiBlocks {
        fn default() -> Self {
            Self::new()
        }
    }

    impl BlockHost for WasmiBlocks {
        fn install(&mut self, module: &[u8]) -> Option<u32> {
            if let Some(&name) = self.known.get(module) {
                return Some(name);
            }
            let parsed = Module::new(&self.engine, module).ok()?;
            let instance = self
                .linker
                .instantiate_and_start(&mut self.store, &parsed)
                .ok()?;
            let func = instance.get_func(&self.store, "block")?;
            let name = self.add(func)?;
            self.known.insert(module.to_vec(), name);
            Some(name)
        }

        fn tail_calls(&self) -> bool {
            self.tail
        }

        fn install_many(&mut self, module: &[u8], count: u32) -> Option<u32> {
            let parsed = Module::new(&self.engine, module).ok()?;
            let instance = self
                .linker
                .instantiate_and_start(&mut self.store, &parsed)
                .ok()?;
            let first = self.blocks.len() as u32;
            for i in 0..count {
                let func = instance.get_func(&self.store, &alloc::format!("b{i}"))?;
                self.add(func)?;
            }
            Some(first)
        }

        fn run(&mut self, block: u32, cpu: &mut Cpu, room: u32, entry: u32, before: u32) -> u32 {
            let Some(&f) = self.blocks.get(block as usize) else {
                return 0;
            };
            let mut state = cpu.block_state();
            for (at, word) in state {
                if self
                    .memory
                    .write(&mut self.store, STATE_AT + at, &word.to_le_bytes())
                    .is_err()
                {
                    return 0;
                }
            }
            // The dispatch table and what its slots are checked against, as
            // copies at this host's own addresses.
            if !cpu.dispatch.is_empty() {
                let table: Vec<u8> = cpu.dispatch.iter().flat_map(|w| w.to_le_bytes()).collect();
                for (at, bytes) in [
                    (DISPATCH_AT, table),
                    (
                        TLBVER_AT,
                        cpu.tlb_ver.iter().flat_map(|w| w.to_le_bytes()).collect(),
                    ),
                    (
                        STATE_AT + STATE_TLBVER as usize,
                        (TLBVER_AT as u64).to_le_bytes().to_vec(),
                    ),
                    (
                        STATE_AT + STATE_TLB as usize,
                        (TLB_AT as u64).to_le_bytes().to_vec(),
                    ),
                    (
                        STATE_AT + STATE_TLBGEN as usize,
                        cpu.tlb_gen.to_le_bytes().to_vec(),
                    ),
                    (
                        TLB_AT,
                        if cpu.paging() {
                            tlb_bytes(cpu)
                        } else {
                            Vec::new()
                        },
                    ),
                    (
                        STATE_AT + STATE_DISPATCH as usize,
                        (DISPATCH_AT as u64).to_le_bytes().to_vec(),
                    ),
                    (
                        STATE_AT + STATE_DEPOCH as usize,
                        cpu.dispatch_epoch.to_le_bytes().to_vec(),
                    ),
                    (
                        STATE_AT + STATE_DCTX as usize,
                        cpu.dispatch_ctx.to_le_bytes().to_vec(),
                    ),
                ] {
                    if self.memory.write(&mut self.store, at, &bytes).is_err() {
                        return 0;
                    }
                }
            }
            *self.store.data_mut() = cpu as *mut Cpu;
            // `wasmi` dispatches by tail calls, which a debug build does not
            // make jumps of, so its stack grows with every instruction a call
            // runs. A region that loops would run until `room` is spent; this
            // host allows each call a few laps, which the machine cannot tell.
            let room = room.min(WASMI_ROOM);
            let ran = f.call(
                &mut self.store,
                (STATE_AT as i32, room as i32, entry as i32, before as i32),
            );
            *self.store.data_mut() = core::ptr::null_mut();
            // A trap leaves the state as it was handed over: nothing ran.
            let Ok(ran) = ran else { return 0 };
            let mut words = [0u64; BLOCK_STATE_WORDS];
            for ((at, _), word) in state.iter_mut().zip(words.iter_mut()) {
                let mut bytes = [0u8; 8];
                if self
                    .memory
                    .read(&self.store, STATE_AT + *at, &mut bytes)
                    .is_err()
                {
                    return 0;
                }
                *word = u64::from_le_bytes(bytes);
            }
            cpu.set_block_state(&words);
            // Where a block that goes on said to go.
            let mut chain = [0u8; 8];
            if self
                .memory
                .read(&self.store, STATE_AT + STATE_CHAIN as usize, &mut chain)
                .is_ok()
            {
                cpu.jit_chain = u64::from_le_bytes(chain);
            }
            ran as u32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::wasmi_host::WasmiBlocks;
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn pick(&mut self, from: &[u8]) -> u8 {
            from[self.below(from.len() as u64) as usize]
        }
        fn value(&mut self) -> u64 {
            const EDGES: [u64; 8] = [
                0,
                1,
                0x7f,
                0x80,
                0x7fff_ffff,
                0x8000_0000,
                0x7fff_ffff_ffff_ffff,
                0x8000_0000_0000_0000,
            ];
            match self.below(4) {
                0 => EDGES[self.below(8) as usize],
                1 => EDGES[self.below(8) as usize].wrapping_neg(),
                2 => self.next() & 0xff,
                _ => self.next(),
            }
        }
    }

    // Where a generated program keeps things.
    const CODE: u64 = 0x1000;
    const DATA: u64 = 0x8000;
    const STACK: u64 = 0xf000;
    const RAM: usize = 0x10000;
    /// Registers a generated instruction may write: not rsp, not the data
    /// pointers rsi and rdi, not the loop counter r15.
    const FREE: [u8; 11] = [0, 1, 2, 3, 5, 8, 9, 10, 11, 12, 13];
    const ALU: [u8; 6] = [0, 1, 4, 5, 6, 7];

    /// One instruction a block can hold, as bytes, writing only [`FREE`]
    /// registers and memory near [`DATA`].
    fn instruction(rng: &mut Rng, out: &mut Vec<u8>) {
        // The operand size: 8, 16, 32 or 64 bits.
        let width = rng.below(4);
        let reg = rng.pick(&FREE);
        let other = rng.pick(&FREE);
        let alu = rng.pick(&ALU);
        let imm = (rng.value() as u32).to_le_bytes();
        // A register r/m, or memory: [rsi|rdi + disp32], sometimes far outside
        // RAM or across a page's end, so that a block has to stop and hand over.
        let memory = rng.below(2) == 0;
        let (md_rm, tail): (u8, Vec<u8>) = if memory {
            let disp: u32 = match rng.below(12) {
                0 => 0x7000_0000,
                1 => 0xffc - rng.below(8) as u32,
                _ => rng.below(0x400) as u32,
            };
            (0x80 | (6 + rng.below(2) as u8), disp.to_le_bytes().to_vec())
        } else {
            (0xc0 | (other & 7), Vec::new())
        };
        let rm_ext = if memory { 0 } else { other >> 3 };
        // Prefixes, then the opcode with its low bit clear for a byte operand.
        let lead = |out: &mut Vec<u8>, r: u8, b: u8, width: u64| {
            if width == 1 {
                out.push(0x66);
            }
            // Always REX: a byte register is then never AH, CH, DH or BH.
            out.push(0x40 | u8::from(width == 3) << 3 | (r >> 3) << 2 | b);
        };
        let sized = |op: u8, width: u64| if width == 0 { op & !1 } else { op };
        let imm_len = |width: u64| [1usize, 2, 4, 4][width as usize];
        // PUSHFQ, then POP into a free register: every flag read, AF and PF too.
        let read_flags = |rng: &mut Rng, out: &mut Vec<u8>| {
            let to = rng.pick(&FREE);
            out.extend([0x9c, 0x40 | to >> 3, 0x58 | (to & 7)]);
        };
        match rng.below(41) {
            38 => read_flags(rng, out),
            39 => {
                // LAHF (AH from SF, ZF, AF, PF, CF) or SAHF (those from AH).
                out.push(rng.pick(&[0x9f, 0x9e]));
            }
            40 => {
                // A long run of arithmetic and logic, register to register at
                // mixed sizes, then every flag read.
                for _ in 0..8 + rng.below(16) {
                    let (a, b) = (rng.pick(&FREE), rng.pick(&FREE));
                    let width = rng.below(4);
                    lead(out, b, a >> 3, width);
                    let op = match rng.below(4) {
                        0 => 0x85, // TEST
                        _ => rng.pick(&ALU) << 3 | 1,
                    };
                    out.extend([sized(op, width), 0xc0 | (b & 7) << 3 | (a & 7)]);
                }
                read_flags(rng, out);
            }
            36 | 37 => {
                // The SSE moves and PXOR, on any XMM register: (prefix, opcode).
                let (prefix, op) = [
                    (0x66u8, 0x6fu8),
                    (0xf3, 0x6f),
                    (0x66, 0x7f),
                    (0xf3, 0x7f),
                    (0x66, 0x6e),
                    (0x66, 0x7e),
                    (0xf3, 0x7e),
                    (0x66, 0xd6),
                    (0x66, 0xef),
                    (0, 0x28),
                    (0, 0x29),
                ][rng.below(11) as usize];
                let x = rng.below(16) as u8;
                // The r/m: memory, an XMM register, or for MOVD/MOVQ a general
                // one (written only by 0F 7E, so a free one).
                let rm = if op == 0x7e && prefix == 0x66 || op == 0x6e {
                    other
                } else {
                    rng.below(16) as u8
                };
                let wide = op == 0x6e || op == 0x7e && prefix == 0x66;
                if prefix != 0 {
                    out.push(prefix);
                }
                let b = if memory { 0 } else { rm >> 3 };
                out.push(0x40 | u8::from(wide && rng.below(2) == 0) << 3 | (x >> 3) << 2 | b);
                let md_rm = if memory { md_rm } else { 0xc0 | (rm & 7) };
                out.extend([0x0f, op, md_rm | (x & 7) << 3]);
                out.extend(&tail);
            }
            25 => {
                // SETcc r/m8: without REX any of AL..BL and AH..BH.
                let cc = rng.below(16) as u8;
                if !memory && rng.below(2) == 0 {
                    out.extend([0x0f, 0x90 | cc, 0xc0 | rng.below(8) as u8]);
                } else {
                    lead(out, 0, rm_ext, 0);
                    out.extend([0x0f, 0x90 | cc, md_rm]);
                    out.extend(&tail);
                }
            }
            26 => {
                // CMOVcc r, r/m.
                let width = width.max(1);
                lead(out, reg, rm_ext, width);
                out.extend([0x0f, 0x40 | rng.below(16) as u8, md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            27 => {
                // IMUL r, r/m; IMUL r, r/m, imm16/32; IMUL r, r/m, imm8.
                let width = width.max(1);
                lead(out, reg, rm_ext, width);
                let modrm = md_rm | (reg & 7) << 3;
                match rng.below(3) {
                    0 => {
                        out.extend([0x0f, 0xaf, modrm]);
                        out.extend(&tail);
                    }
                    1 => {
                        out.extend([0x69, modrm]);
                        out.extend(&tail);
                        out.extend(&imm[..imm_len(width)]);
                    }
                    _ => {
                        out.extend([0x6b, modrm]);
                        out.extend(&tail);
                        out.push(imm[0]);
                    }
                }
            }
            28 => {
                // CBW, CWDE, CDQE; CWD, CDQ, CQO.
                lead(out, 0, 0, width.max(1));
                out.push(0x98 + rng.below(2) as u8);
            }
            29 => {
                // BSF, BSR, and with F3 TZCNT, LZCNT.
                let width = width.max(1);
                if rng.below(2) == 0 {
                    out.push(0xf3);
                }
                lead(out, reg, rm_ext, width);
                out.extend([0x0f, 0xbc + rng.below(2) as u8, md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            30 => {
                // TEST AL/AX/EAX/RAX, imm.
                lead(out, 0, 0, width);
                out.push(if width == 0 { 0xa8 } else { 0xa9 });
                out.extend(&imm[..imm_len(width)]);
            }
            31 | 32 => {
                // MUL, IMUL, DIV, IDIV: after zeroing rDX, or extending rAX
                // into it, or neither (when a division may fault).
                match rng.below(3) {
                    0 => out.extend([0x31, 0xd2]), // xor edx, edx
                    1 => out.extend([0x48, 0x99]), // cqo
                    _ => {}
                }
                lead(out, 0, rm_ext, width);
                out.extend([sized(0xf7, width), md_rm | (4 + rng.below(4) as u8) << 3]);
                out.extend(&tail);
            }
            33 | 34 => {
                // Byte operations without REX: registers AL..BL and AH..BH.
                let r = rng.below(8) as u8;
                let modrm = if memory {
                    md_rm | r << 3
                } else {
                    0xc0 | r << 3 | rng.below(8) as u8
                };
                let tail: &[u8] = if memory { &tail } else { &[] };
                let with = |modrm: u8, digit: u8| (modrm & !0x38) | digit << 3;
                match rng.below(9) {
                    0 => out.extend([alu << 3, modrm]),
                    1 => out.extend([alu << 3 | 2, modrm]),
                    2 => out.extend([0x84, modrm]),
                    3 => out.extend([0x88, modrm]),
                    4 => out.extend([0x8a, modrm]),
                    5 => out.extend([0x86, modrm]),
                    6 => {
                        out.extend([0xb0 | r, imm[0]]);
                        return;
                    }
                    7 => {
                        // TEST imm8, NOT, NEG, MUL, IMUL.
                        let digit = rng.pick(&[0u8, 2, 3, 4, 5]);
                        out.extend([0xf6, with(modrm, digit)]);
                        out.extend(tail);
                        if digit == 0 {
                            out.push(imm[0]);
                        }
                        return;
                    }
                    _ => {
                        // MOVZX/MOVSX into EAX..EBX or EBP.
                        let d = rng.pick(&[0u8, 1, 2, 3, 5]);
                        out.extend([0x0f, rng.pick(&[0xb6, 0xbe]), with(modrm, d)]);
                    }
                }
                out.extend(tail);
            }
            21..=23 => {
                // SHL, SHR, SAR, SAL, ROL and ROR: by 1, by an immediate of any
                // count, or by CL.
                let digit = rng.pick(&[4u8, 5, 6, 7, 4, 5, 7, 0, 1]);
                lead(out, 0, rm_ext, width);
                match rng.below(3) {
                    0 => {
                        out.extend([sized(0xd1, width), md_rm | digit << 3]);
                        out.extend(&tail);
                    }
                    1 => {
                        out.extend([sized(0xc1, width), md_rm | digit << 3]);
                        out.extend(&tail);
                        out.push(rng.pick(&[0u8, 1, 2, 7, 31, 32, 33, 63, 64, 200]));
                    }
                    _ => {
                        out.extend([sized(0xd3, width), md_rm | digit << 3]);
                        out.extend(&tail);
                    }
                }
            }
            0 | 1 => {
                lead(out, reg, rm_ext, width);
                out.extend([sized(alu << 3 | 1, width), md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            2 | 3 => {
                lead(out, reg, rm_ext, width);
                out.extend([sized(alu << 3 | 3, width), md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            4 => {
                lead(out, 0, rm_ext, width);
                out.extend([sized(0x81, width), md_rm | alu << 3]);
                out.extend(&tail);
                out.extend(&imm[..imm_len(width)]);
            }
            5 if width != 0 => {
                lead(out, 0, rm_ext, width);
                out.extend([0x83, md_rm | alu << 3]);
                out.extend(&tail);
                out.push(imm[0]);
            }
            6 => {
                // An ALU operation on the accumulator.
                lead(out, 0, 0, width);
                out.push(sized(alu << 3 | 5, width));
                out.extend(&imm[..imm_len(width)]);
            }
            7 => {
                lead(out, reg, rm_ext, width);
                out.extend([sized(0x85, width), md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            8 => {
                lead(out, reg, rm_ext, width);
                out.extend([sized(0x89, width), md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            9 => {
                lead(out, reg, rm_ext, width);
                out.extend([sized(0x8b, width), md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            10 => {
                // MOV r, imm: with REX.W all 64 bits follow.
                lead(out, 0, reg >> 3, width);
                out.push(if width == 0 { 0xb0 } else { 0xb8 } | (reg & 7));
                let v = rng.value().to_le_bytes();
                out.extend(&v[..[1usize, 2, 4, 8][width as usize]]);
            }
            11 => {
                lead(out, 0, rm_ext, width);
                out.extend([sized(0xc7, width), md_rm]);
                out.extend(&tail);
                out.extend(&imm[..imm_len(width)]);
            }
            12 => {
                // LEA with a base, an index and a scale.
                let width = width.max(1);
                let index = rng.pick(&[0u8, 1, 2, 3, 5, 6, 7]);
                lead(out, reg, rng.below(2) as u8, width);
                out.extend([
                    0x8d,
                    0x84 | (reg & 7) << 3,
                    (rng.below(4) as u8) << 6 | index << 3 | rng.below(4) as u8,
                ]);
                out.extend(&imm);
            }
            13 => {
                // The byte and word extensions.
                let width = width.max(1);
                lead(out, reg, rm_ext, width);
                out.extend([
                    0x0f,
                    rng.pick(&[0xb6, 0xb7, 0xbe, 0xbf]),
                    md_rm | (reg & 7) << 3,
                ]);
                out.extend(&tail);
            }
            14 => {
                // MOVSXD.
                lead(out, reg, rm_ext, 2 + rng.below(2));
                out.extend([0x63, md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            15 => {
                // INC or DEC r/m (FF /0, /1), 16 to 64 bits.
                let width = width.max(1);
                lead(out, 0, rm_ext, width);
                out.extend([0xff, md_rm | (rng.below(2) as u8) << 3]);
                out.extend(&tail);
            }
            17 => {
                // XCHG r/m, r.
                lead(out, reg, rm_ext, width);
                out.extend([sized(0x87, width), md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            18 => {
                // XCHG rAX, r: a free register, never RAX itself.
                let width = width.max(1);
                lead(out, 0, reg >> 3, width);
                out.push(0x90 | (reg & 7));
                if reg & 7 == 0 && reg < 8 {
                    out.pop();
                    out.push(0x91);
                }
            }
            19 => {
                // TEST r/m, imm; NOT; NEG.
                let digit = rng.pick(&[0u8, 2, 3]);
                lead(out, 0, rm_ext, width);
                out.extend([sized(0xf7, width), md_rm | digit << 3]);
                out.extend(&tail);
                if digit == 0 {
                    out.extend(&imm[..imm_len(width)]);
                }
            }
            20 if memory => {
                // MOV r, FS:[...] or GS:[...].
                out.push(rng.pick(&[0x64, 0x65]));
                lead(out, reg, 0, width);
                out.extend([sized(0x8b, width), md_rm | (reg & 7) << 3]);
                out.extend(&tail);
            }
            16 => {
                // PUSH r/m (FF /6), then POP into a free register.
                lead(out, 0, rm_ext, 3);
                out.extend([0xff, md_rm | 6 << 3]);
                out.extend(&tail);
                out.extend([0x40 | reg >> 3, 0x58 | (reg & 7)]);
            }
            _ => {
                // PUSH one register, or an immediate (a byte or four,
                // sign-extended, sometimes after a 66 prefix `step` ignores),
                // then POP into a free one.
                match rng.below(4) {
                    0 => out.extend([0x6a, rng.pick(&[0u8, 1, 0x7f, 0x80, 0xff])]),
                    1 => {
                        if rng.below(2) == 0 {
                            out.push(0x66);
                        }
                        out.push(0x68);
                        let imm =
                            [0u32, 0x7fff_ffff, 0x8000_0000, 0xdead_beef][rng.below(4) as usize];
                        out.extend(imm.to_le_bytes());
                    }
                    _ => {
                        let from = rng.below(16) as u8;
                        out.extend([0x40 | from >> 3, 0x50 | (from & 7)]);
                    }
                }
                out.extend([0x40 | reg >> 3, 0x58 | (reg & 7)]);
            }
        }
    }

    /// A program: a loop of generated instructions with forward conditional
    /// jumps and calls among them, then `HLT`.
    fn program(rng: &mut Rng) -> Vec<u8> {
        let mut code = Vec::new();
        // A function at the start, jumped over: a few instructions and RET.
        let mut function = Vec::new();
        for _ in 0..rng.below(4) {
            instruction(rng, &mut function);
        }
        function.push(0xc3);
        code.push(0xe9);
        code.extend((function.len() as u32).to_le_bytes());
        let function_at = code.len();
        code.extend(&function);
        let top = code.len();
        for _ in 0..4 + rng.below(40) {
            match rng.below(10) {
                0 => {
                    // Jcc over the next instruction.
                    let mut skipped = Vec::new();
                    instruction(rng, &mut skipped);
                    code.extend([0x0f, 0x80 | rng.below(16) as u8]);
                    code.extend((skipped.len() as u32).to_le_bytes());
                    code.extend(&skipped);
                }
                1 => {
                    let rel = function_at as i64 - (code.len() as i64 + 5);
                    code.push(0xe8);
                    code.extend((rel as i32).to_le_bytes());
                }
                2 => {
                    // JMP short over a byte that is never run.
                    code.extend([0xeb, 0x01, 0xf4]);
                }
                3 | 4 => {
                    // LEA a free register with an address, then CALL the
                    // function through it (FF /2) or JMP (FF /4) past a HLT.
                    let reg = rng.pick(&FREE);
                    let call = rng.below(2) == 0;
                    let jmp_len = 2 + usize::from(reg >= 8);
                    code.extend([0x48 | (reg >> 3) << 2, 0x8d, 0x05 | (reg & 7) << 3]);
                    // RIP-relative from the end of the LEA.
                    let lea_end = code.len() + 4;
                    let to = if call {
                        function_at
                    } else {
                        lea_end + jmp_len + 1
                    };
                    code.extend(((to as i64 - lea_end as i64) as i32).to_le_bytes());
                    if reg >= 8 {
                        code.push(0x41);
                    }
                    code.extend([0xff, if call { 0xd0 } else { 0xe0 } | (reg & 7)]);
                    if !call {
                        code.push(0xf4);
                    }
                }
                _ => instruction(rng, &mut code),
            }
        }
        // sub r15, 1 ; jnz top ; hlt
        code.extend([0x49, 0x83, 0xef, 0x01, 0x0f, 0x85]);
        let rel = top as i64 - (code.len() as i64 + 4);
        code.extend((rel as i32).to_le_bytes());
        code.push(0xf4);
        code
    }

    fn machine(code: &[u8], seed: u64, laps: u64) -> Cpu {
        let mut rng = Rng(seed);
        let mut cpu = Cpu::new(RAM);
        cpu.load_at(CODE, code);
        for r in cpu.r.iter_mut() {
            *r = rng.value();
        }
        for x in cpu.xmm.iter_mut() {
            *x = u128::from(rng.value()) | u128::from(rng.value()) << 64;
        }
        cpu.r[RSP] = STACK;
        cpu.r[6] = DATA;
        cpu.r[7] = DATA + 0x800;
        cpu.r[15] = laps;
        cpu.seg[SegId::Fs as usize].base = 0x40;
        cpu.seg[SegId::Gs as usize].base = 0x88;
        for at in (DATA as usize..DATA as usize + 0x2000).step_by(8) {
            cpu.ram[at..at + 8].copy_from_slice(&rng.value().to_le_bytes());
        }
        cpu.rflags = 2;
        cpu
    }

    /// Generated programs, each run three times from the same start: by
    /// `step` alone, by the interpreter with its fast path, and with compiled
    /// blocks. After every stretch of steps the machines must be the same in
    /// every register, every flag and every byte of memory, having run the
    /// same number of instructions.
    #[test]
    fn a_machine_with_compiled_blocks_is_the_machine_without_them() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let (mut compiled, mut total, mut chains, mut tails) = (0u64, 0u64, 0u64, 0u64);
        for case in 0..600 {
            let code = program(&mut rng);
            let seed = rng.next() | 1;
            let mut slow = machine(&code, seed, 60);
            slow.set_fast_path(false);
            let mut plain = machine(&code, seed, 60);
            let mut blocks = machine(&code, seed, 60);
            blocks.set_block_host(Some(Box::new(WasmiBlocks::new())));
            let mut tailed = machine(&code, seed, 60);
            tailed.set_block_host(Some(Box::new(WasmiBlocks::with_tail_calls(true))));
            for stretch in 0.. {
                // Odd-sized stretches, so blocks meet the budget's end.
                let steps = 1 + rng.below(700);
                let (s, a, b, t) = (
                    slow.run(steps),
                    plain.run(steps),
                    blocks.run(steps),
                    tailed.run(steps),
                );
                for (other, halt, by) in [
                    (&slow, s, "step"),
                    (&blocks, b, "blocks"),
                    (&tailed, t, "blocks with tail calls"),
                ] {
                    let what = format!(
                        "{by} against the fast path: case {case}, stretch {stretch}, code {code:02x?}"
                    );
                    assert_eq!(a, halt, "{what}");
                    assert_eq!(plain.insns, other.insns, "instructions run: {what}");
                    assert_eq!(plain.r, other.r, "registers: {what}");
                    assert_eq!(plain.rip, other.rip, "rip: {what}");
                    assert_eq!(plain.rflags, other.rflags, "flags: {what}");
                    assert_eq!(plain.xmm, other.xmm, "XMM registers: {what}");
                    assert!(plain.ram == other.ram, "memory: {what}");
                    assert_eq!(plain.rex_present, other.rex_present, "the REX note: {what}");
                }
                if a != Halt::OutOfBudget || stretch > 400 {
                    break;
                }
            }
            compiled += blocks.block_insns();
            total += blocks.insns;
            chains += blocks.block_stats().chains;
            tails += tailed.block_stats().tails;
            assert_eq!(
                tailed.block_stats().chains,
                0,
                "tail calls go on without the run loop"
            );
        }
        assert!(
            compiled * 2 > total,
            "blocks ran {compiled} of {total} instructions"
        );
        assert!(
            chains > 1000,
            "blocks went on into one another {chains} times"
        );
        assert!(tails > 1000, "and by tail calls {tails} times");
    }

    /// With paging on, a block goes on into another page's compiled code only
    /// while that page's TLB entry is the one it was compiled and found under:
    /// a page mapped to other code, and flushed from the TLB with INVLPG,
    /// runs the other code, as the interpreter does. Through the run loop and
    /// by tail calls alike.
    #[test]
    fn a_block_goes_on_only_into_the_page_the_tlb_still_maps() {
        // Page tables at 0xb000..0xf000, mapping the first 64 KiB to itself.
        let (pml4, pdpt, pd, pt) = (0xb000usize, 0xc000usize, 0xd000usize, 0xe000usize);
        // Page A at 0x1000: call B; add rbx, rax; every 8th lap invlpg [rsi]
        // (rsi = B); sub r15, 1; jnz; hlt. B at 0x2000: mov eax, 1; ret. At
        // 0x3000, other code for B: mov eax, 100; ret.
        let a: Vec<u8> = [
            &[0xe8u8][..],
            &(0x1000i32 - 5).to_le_bytes(), // 00 call 0x2000
            &[0x48, 0x01, 0xc3],            // 05 add rbx, rax
            &[0x41, 0xf6, 0xc7, 0x07],      // 08 test r15b, 7
            &[0x75, 0x03],                  // 0c jnz +3
            &[0x0f, 0x01, 0x3e],            // 0e invlpg [rsi]
            &[0x49, 0x83, 0xef, 0x01],      // 11 sub r15, 1
            &[0x0f, 0x85],                  // 15 jnz top
            &(-0x1bi32).to_le_bytes(),
            &[0xf4], // 1b hlt
        ]
        .concat();
        let build = |host: Option<WasmiBlocks>| {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(0x1000, &a);
            cpu.load_at(0x2000, &[0xb8, 1, 0, 0, 0, 0xc3]);
            cpu.load_at(0x3000, &[0xb8, 100, 0, 0, 0, 0xc3]);
            for (at, v) in [(pml4, pdpt), (pdpt, pd), (pd, pt)] {
                cpu.ram[at..at + 8].copy_from_slice(&(v as u64 | 3).to_le_bytes());
            }
            for page in 0..16usize {
                cpu.ram[pt + page * 8..pt + page * 8 + 8]
                    .copy_from_slice(&((page as u64) << 12 | 3).to_le_bytes());
            }
            // Long-mode paging: CR0.PG, CR4.PAE, EFER.LME.
            cpu.cr3 = pml4 as u64;
            cpu.cr4 |= 1 << 5;
            cpu.efer |= 1 << 8;
            cpu.cr0 |= 1 << 31;
            cpu.rip = 0x1000;
            cpu.r[RSP] = STACK;
            cpu.r[6] = 0x2000;
            cpu.r[15] = 4000;
            cpu.rflags = 2;
            if let Some(h) = host {
                cpu.set_block_host(Some(Box::new(h)));
                cpu.set_block_heat(2);
            }
            cpu
        };
        let mut plain = build(None);
        let mut machines = [
            build(Some(WasmiBlocks::new())),
            build(Some(WasmiBlocks::with_tail_calls(true))),
        ];
        let mut rng = Rng(11);
        let mut lap = 0;
        loop {
            let steps = 1 + rng.below(400);
            // Midway, B's page is mapped to the other code (the guest's next
            // INVLPG takes the old translation out of the TLB).
            lap += 1;
            if lap == 40 {
                for cpu in core::iter::once(&mut plain).chain(machines.iter_mut()) {
                    cpu.ram[pt + 2 * 8..pt + 2 * 8 + 8].copy_from_slice(&(0x3003u64).to_le_bytes());
                }
            }
            let halt = plain.run(steps);
            for m in machines.iter_mut() {
                assert_eq!(m.run(steps), halt);
                assert_eq!(
                    (m.r, m.rip, m.rflags, m.insns),
                    (plain.r, plain.rip, plain.rflags, plain.insns)
                );
            }
            if halt != Halt::OutOfBudget {
                break;
            }
        }
        assert!(
            plain.r[3] > 100 * 1000,
            "the other code ran: {}",
            plain.r[3]
        );
        let [through_loop, tailed] = &machines;
        assert!(
            through_loop.block_stats().chains > 1000,
            "went on through the run loop"
        );
        assert!(tailed.block_stats().tails > 1000, "went on by tail calls");
    }

    /// Code changed by something other than the guest's own stores (a loader,
    /// a device writing RAM) between two runs: compiled code made from the
    /// old bytes must not run the new ones.
    #[test]
    fn compiled_code_sees_code_a_device_rewrote() {
        // top: mov eax, 1 ; add ebx, eax ; sub r15, 1 ; jnz top ; hlt
        let code = [
            0xb8, 0x01, 0x00, 0x00, 0x00, // 00 top: mov eax, 1
            0x01, 0xc3, // 05 add ebx, eax
            0x49, 0x83, 0xef, 0x01, // 07 sub r15, 1
            0x0f, 0x85, 0xef, 0xff, 0xff, 0xff, // 0b jnz top
            0xf4, // 11 hlt
        ];
        let build = || {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(CODE, &code);
            cpu.r[RSP] = STACK;
            cpu.r[15] = 3000;
            cpu.rflags = 2;
            cpu
        };
        let (mut plain, mut blocks) = (build(), build());
        blocks.set_block_host(Some(Box::new(WasmiBlocks::new())));
        // A thousand whole laps of four: both stop at `top`.
        assert_eq!(plain.run(4000), blocks.run(4000));
        assert_eq!((plain.rip, blocks.rip), (CODE, CODE));
        assert!(blocks.block_insns() > 1000, "the loop ran compiled");
        // The immediate becomes 7, written straight into RAM.
        for cpu in [&mut plain, &mut blocks] {
            cpu.vv_ram_write(CODE + 1, &[7]);
        }
        let before = blocks.block_insns();
        assert_eq!(plain.run(10_000), Halt::Halted);
        assert_eq!(blocks.run(10_000), Halt::Halted);
        assert!(blocks.block_insns() > before, "compiled code ran after it");
        assert!(
            blocks.block_stats().code_changed > 0,
            "the compiled page was found changed"
        );
        assert_eq!(blocks.r, plain.r);
        assert_eq!(blocks.insns, plain.insns);
        assert!(plain.r[3] > 1000 + 7 * 500, "the new code ran");
    }

    /// A host that cannot take a block (a browser out of executable memory)
    /// is let go mid-run: the machine goes on as the interpreter does, and
    /// does not touch the dispatch slots that went with it.
    #[test]
    fn a_machine_runs_on_when_its_host_refuses_a_block() {
        struct Refuses;
        impl BlockHost for Refuses {
            fn install(&mut self, _module: &[u8]) -> Option<u32> {
                None
            }
            fn run(&mut self, _b: u32, _c: &mut Cpu, _r: u32, _e: u32, _f: u32) -> u32 {
                unreachable!("nothing was installed")
            }
        }
        let code = [
            0xb8, 0x01, 0x00, 0x00, 0x00, // 00 top: mov eax, 1
            0x01, 0xc3, // 05 add ebx, eax
            0x49, 0x83, 0xef, 0x01, // 07 sub r15, 1
            0x0f, 0x85, 0xef, 0xff, 0xff, 0xff, // 0b jnz top
            0xf4, // 11 hlt
        ];
        let build = || {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(CODE, &code);
            cpu.r[RSP] = STACK;
            cpu.r[15] = 3000;
            cpu.rflags = 2;
            cpu
        };
        let (mut plain, mut refused) = (build(), build());
        refused.set_block_host(Some(Box::new(Refuses)));
        assert_eq!(plain.run(100_000), Halt::Halted);
        assert_eq!(refused.run(100_000), Halt::Halted);
        assert_eq!(refused.block_insns(), 0, "nothing ran compiled");
        assert_eq!((refused.r, refused.insns), (plain.r, plain.insns));
    }

    /// Letting every compiled block go mid-run changes nothing the machine
    /// does: it compiles again what it reaches again, and ends as the
    /// interpreter does.
    #[test]
    fn a_machine_runs_on_the_same_after_its_compiled_code_is_let_go() {
        let code = [
            0xb8, 0x01, 0x00, 0x00, 0x00, // 00 top: mov eax, 1
            0x01, 0xc3, // 05 add ebx, eax
            0x49, 0x83, 0xef, 0x01, // 07 sub r15, 1
            0x0f, 0x85, 0xef, 0xff, 0xff, 0xff, // 0b jnz top
            0xf4, // 11 hlt
        ];
        let build = || {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(CODE, &code);
            cpu.r[RSP] = STACK;
            cpu.r[15] = 20_000;
            cpu.rflags = 2;
            cpu
        };
        let (mut plain, mut blocks) = (build(), build());
        blocks.set_block_host(Some(Box::new(WasmiBlocks::new())));
        for _ in 0..10 {
            plain.run(4321);
            blocks.run(4321);
            assert_eq!((blocks.rip, blocks.r), (plain.rip, plain.r));
            blocks.flush_compiled();
        }
        assert_eq!(plain.run(1_000_000), Halt::Halted);
        assert_eq!(blocks.run(1_000_000), Halt::Halted);
        assert_eq!(blocks.r, plain.r);
        assert_eq!(blocks.insns, plain.insns);
        let stats = blocks.block_stats();
        assert_eq!(stats.flushes, 10);
        assert!(stats.compiles > 10, "compiled again after each flush");
        assert!(blocks.block_insns() > 40_000, "and ran compiled");
    }

    /// A loop whose body and branches are in one region goes round inside one
    /// call, as many laps as the room allows, and stops between instructions
    /// exactly where the interpreter would be after as many.
    #[test]
    fn a_loop_runs_round_inside_one_region() {
        // top: add ebx, eax ; test ebx, 1 ; jz even ; add ecx, 1
        // even: sub r15, 1 ; jnz top ; hlt
        let code = [
            0x01, 0xc3, // 00 top: add ebx, eax
            0x85, 0xdb, // 02 test ebx, ebx
            0x0f, 0x84, 0x03, 0x00, 0x00, 0x00, // 04 jz even (0x0d)
            0x83, 0xc1, 0x01, // 0a add ecx, 1
            0x49, 0x83, 0xef, 0x01, // 0d even: sub r15, 1
            0x0f, 0x85, 0xe9, 0xff, 0xff, 0xff, // 11 jnz top
            0xf4, // 17 hlt
        ];
        let build = || {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(CODE, &code);
            cpu.r[RSP] = STACK;
            cpu.r[0] = 3;
            cpu.r[15] = 5000;
            cpu.rflags = 2;
            cpu
        };
        let (mut plain, mut blocks) = (build(), build());
        blocks.set_block_host(Some(Box::new(WasmiBlocks::new())));
        let mut rng = Rng(7);
        loop {
            let steps = 1 + rng.below(900);
            let (a, b) = (plain.run(steps), blocks.run(steps));
            assert_eq!(a, b);
            assert_eq!(plain.insns, blocks.insns);
            assert_eq!(plain.r, blocks.r);
            assert_eq!(plain.rip, blocks.rip);
            assert_eq!(plain.rflags, blocks.rflags);
            assert_eq!(plain.rex_present, blocks.rex_present);
            if a != Halt::OutOfBudget {
                break;
            }
        }
        let s = blocks.block_stats();
        assert!(
            blocks.block_insns() > 15_000,
            "the loop ran in blocks: {}",
            blocks.block_insns()
        );
        assert!(
            s.runs * 20 < blocks.block_insns(),
            "many laps a call: {} calls for {} instructions",
            s.runs,
            blocks.block_insns()
        );
    }

    #[test]
    fn a_block_ends_before_what_it_does_not_cover() {
        // add eax, ebx ; adc eax, ebx ; add eax, ebx
        let mut code = vec![0x01, 0xd8, 0x11, 0xd8, 0x01, 0xd8];
        code.extend([0xf4; 16]);
        let records: Vec<Fast> = [0usize, 2, 4]
            .iter()
            .map(|&at| Fast::decode(at as u64, code[at..at + 16].try_into().unwrap()))
            .collect();
        let block = compile(&records).expect("the first instruction compiles");
        assert_eq!(
            (block.entries[0].1, block.span),
            (1, 2),
            "it stops at the ADC"
        );
        assert!(
            compile(&records[1..]).is_none(),
            "and compiles nothing that starts there"
        );
    }

    /// What one machine compiled, published as one module, runs in another
    /// resumed from the same state without compiling anything; and where the
    /// code it was compiled from has changed, it is not used.
    #[test]
    fn a_machines_compiled_code_runs_in_another_with_the_same_code() {
        // top: mov eax, 0x11 ; add ecx, eax ; add ebx, 1 ; sub r15, 1 ; jnz top ; hlt
        let code = [
            0xb8, 0x11, 0x00, 0x00, 0x00, 0x01, 0xc1, 0x83, 0xc3, 0x01, 0x49, 0x83, 0xef, 0x01,
            0x0f, 0x85, 0xed, 0xff, 0xff, 0xff, 0xf4,
        ];
        let build = |code: &[u8]| {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(CODE, code);
            cpu.r[RSP] = STACK;
            cpu.r[15] = 500;
            cpu.rflags = 2;
            cpu
        };
        // The machine that compiles it.
        let mut first = build(&code);
        first.set_block_host(Some(Box::new(WasmiBlocks::new())));
        assert_eq!(first.run(100_000), Halt::Halted);
        let (module, index) = first.compiled_module().expect("something was compiled");

        // Another, given the module, compiling nothing of its own.
        let mut plain = build(&code);
        assert_eq!(plain.run(100_000), Halt::Halted);
        let mut other = build(&code);
        let mut host = WasmiBlocks::new();
        let n = u32::from_le_bytes(index[..4].try_into().unwrap());
        let name = host.install_many(&module, n).expect("the module installs");
        other.set_block_host(Some(Box::new(host)));
        other.set_block_heat(u32::MAX - 1);
        assert!(other.install_compiled(&index, name));
        assert_eq!(other.run(100_000), Halt::Halted);
        assert_eq!(
            (other.r, other.rflags, other.insns),
            (plain.r, plain.rflags, plain.insns)
        );
        assert!(other.block_insns() > 100, "the published code ran");
        assert_eq!(
            other.block_stats().compiles,
            0,
            "and nothing was compiled here"
        );

        // Different code at the same place: published code compiled from it is not used.
        let mut changed_code = code;
        changed_code[13] = 0x02; // sub r15, 2: in every piece compiled from the loop
        let mut plain = build(&changed_code);
        assert_eq!(plain.run(100_000), Halt::Halted);
        let mut changed = build(&changed_code);
        let mut host = WasmiBlocks::new();
        let name = host.install_many(&module, n).expect("the module installs");
        changed.set_block_host(Some(Box::new(host)));
        changed.set_block_heat(u32::MAX - 1);
        assert!(changed.install_compiled(&index, name));
        assert_eq!(changed.run(100_000), Halt::Halted);
        assert_eq!((changed.r, changed.insns), (plain.r, plain.insns));
        assert_eq!(
            changed.block_insns(),
            0,
            "code compiled from other bytes never ran"
        );
        assert!(
            !changed.install_compiled(&index[..index.len() - 1], name),
            "a cut index is refused"
        );
    }

    /// A block that stops at a refused access leaves the flags as the
    /// interpreter would have them before that instruction: every kind of
    /// pending computation (logic, addition, subtraction) and size, read
    /// straight after the stop with PUSHFQ, lap after lap.
    #[test]
    fn a_block_that_stops_leaves_the_pending_flags_worked_out() {
        let mut code = Vec::new();
        // r8 and r9 move every lap, so carries, overflows, zeros and signs all come up.
        for op in [
            [0x4cu8, 0x01, 0xc8], // add rax, r9
            [0x4c, 0x29, 0xc8],   // sub rax, r9
            [0x4c, 0x21, 0xc8],   // and rax, r9
            [0x44, 0x01, 0xc8],   // add eax, r9d
            [0x44, 0x29, 0xc8],   // sub eax, r9d
            [0x44, 0x00, 0xc8],   // add al, r9b
            [0x44, 0x28, 0xc8],   // sub al, r9b
            [0x44, 0x08, 0xc8],   // or al, r9b
        ] {
            code.extend([0x4c, 0x89, 0xc0]); // mov rax, r8
            code.extend(op);
            code.extend([0x48, 0x8b, 0x0e]); // mov rcx, [rsi]: outside RAM, refused
            code.extend([0x9c, 0x5a]); // pushfq ; pop rdx
            code.extend([0x48, 0xc1, 0xc7, 0x07]); // rol rdi, 7
            code.extend([0x48, 0x31, 0xd7]); // xor rdi, rdx
        }
        code.extend([0x49, 0x81, 0xc0, 0x13, 0x57, 0x9b, 0x7f]); // add r8, 0x7f9b5713
        code.extend([0x49, 0xc1, 0xc9, 0x05]); // ror r9, 5
        code.extend([0x49, 0x83, 0xef, 0x01]); // sub r15, 1
        let back = -(code.len() as i32 + 6);
        code.extend([0x0f, 0x85]); // jnz top
        code.extend(back.to_le_bytes());
        code.push(0xf4); // hlt
        let build = || {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(CODE, &code);
            cpu.r[RSP] = STACK;
            cpu.r[6] = 0x7000_0000;
            cpu.r[8] = 0x7fff_ffff_ffff_ff00;
            cpu.r[9] = 0x8000_0000_0000_00ff;
            cpu.r[15] = 300;
            cpu.rflags = 2;
            cpu
        };
        let (mut plain, mut blocks) = (build(), build());
        blocks.set_block_host(Some(Box::new(WasmiBlocks::new())));
        assert_eq!(plain.run(200_000), Halt::Halted);
        assert_eq!(blocks.run(200_000), Halt::Halted);
        assert_eq!(blocks.r, plain.r, "every stop left the same flags");
        assert_eq!(blocks.rflags, plain.rflags);
        assert_eq!(blocks.insns, plain.insns);
        assert!(blocks.block_insns() > 1000, "and blocks did run, and stop");
    }

    /// A program that rewrites an instruction it has already run many times.
    /// The block compiled from the old bytes must not run the new ones.
    #[test]
    fn a_block_does_not_run_code_that_has_changed() {
        // top: mov eax, 1 ; add ebx, eax ; sub r15, 1 ; jnz top
        // then, once: store `mov eax, 5` over the first instruction, reload
        // r15 and go round again.
        let code = [
            0xb8, 0x01, 0x00, 0x00, 0x00, // 00 top: mov eax, 1
            0x01, 0xc3, // 05 add ebx, eax
            0x49, 0x83, 0xef, 0x01, // 07 sub r15, 1
            0x0f, 0x85, 0xef, 0xff, 0xff, 0xff, // 0b jnz top
            0x48, 0x83, 0xfa, 0x00, // 11 cmp rdx, 0
            0x0f, 0x85, 0x14, 0x00, 0x00, 0x00, // 15 jnz done
            0xc7, 0x06, 0xb8, 0x05, 0x00, 0x00, // 1b mov dword [rsi], 0x000005b8
            0x49, 0xc7, 0xc7, 0x40, 0x00, 0x00, 0x00, // 21 mov r15, 64
            0xba, 0x01, 0x00, 0x00, 0x00, // 28 mov edx, 1
            0xeb, 0xd1, // 2d jmp top
            0xf4, // 2f done: hlt
        ];
        let build = || {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(CODE, &code);
            cpu.r[RSP] = STACK;
            cpu.r[6] = CODE;
            cpu.r[15] = 64;
            cpu.rflags = 2;
            cpu
        };
        let (mut plain, mut blocks) = (build(), build());
        blocks.set_block_host(Some(Box::new(WasmiBlocks::new())));
        assert_eq!(plain.run(10_000), Halt::Halted);
        assert_eq!(blocks.run(10_000), Halt::Halted);
        assert_eq!(plain.r[3], 64 + 64 * 5, "the interpreter saw the new code");
        assert_eq!(blocks.r, plain.r);
        assert_eq!(blocks.insns, plain.insns);
        assert!(blocks.block_insns() > 100, "and blocks did run");
    }

    /// A block that stores into its own next instruction, a new value every
    /// time round. The instruction after the store must be the one just
    /// written, as it is for the interpreter.
    #[test]
    fn a_block_that_rewrites_itself_runs_what_it_wrote() {
        let code = [
            0x88, 0x1e, // 00 top: mov [rsi], bl   (rsi: the immediate below)
            0xb8, 0x11, 0x00, 0x00, 0x00, // 02 mov eax, 0x11
            0x01, 0xc1, // 07 add ecx, eax
            0x83, 0xc3, 0x01, // 09 add ebx, 1
            0x49, 0x83, 0xef, 0x01, // 0c sub r15, 1
            0x0f, 0x85, 0xea, 0xff, 0xff, 0xff, // 10 jnz top
            0xf4, // 16 hlt
        ];
        let build = || {
            let mut cpu = Cpu::new(RAM);
            cpu.load_at(CODE, &code);
            cpu.r[RSP] = STACK;
            cpu.r[6] = CODE + 3;
            cpu.r[15] = 200;
            cpu.rflags = 2;
            cpu
        };
        let (mut plain, mut blocks) = (build(), build());
        blocks.set_block_host(Some(Box::new(WasmiBlocks::new())));
        assert_eq!(plain.run(10_000), Halt::Halted);
        assert_eq!(blocks.run(10_000), Halt::Halted);
        assert_eq!(
            plain.r[1],
            (0..200).sum::<u64>(),
            "each lap added its own number"
        );
        assert_eq!(blocks.r, plain.r);
        assert_eq!(blocks.insns, plain.insns);
        assert!(blocks.block_insns() > 100, "and blocks did run");
    }
}
