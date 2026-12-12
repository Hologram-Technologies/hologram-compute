//! Lockstep observation of one kernel unit.
//!
//! Two machines started from the same bytes are compared by what they did to
//! the world outside them: the console, every block request, the disk they
//! leave. To compare a machine that runs one unit of the kernel (a module)
//! from other code than the reference does, the unit must not be able to
//! change anything else by how long it takes. So while the instruction pointer
//! is inside the unit's code, the guest's clocks stand still: the unit runs in
//! no guest time, whatever its instruction count, and everything outside it
//! sees the same time on both machines. The kernel's work of loading the unit
//! depends on the unit's shape too (its sections, symbols and relocations), so
//! the run holds the clocks from before the load until the guest is at rest
//! after it ([`Cpu::hold_clock`]). That is the whole normalisation, and it
//! hides exactly three things: how many instructions the unit ran, how many
//! the kernel ran to load it, and at which of them an interrupt that was
//! already pending was taken.
//!
//! The same probe records every call into the unit's entry points (its
//! arguments, the bytes its second argument points at, its result) and which
//! of its instructions ran. A call is a test vector; an instruction that never
//! ran is code no run has said anything about.

use super::{BlkRecord, Cpu, RAX, RCX, RDI, RDX, RSI, RSP};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::ops::Range;

/// One call into a probed unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitCall {
    /// The entry point called.
    pub entry: u64,
    /// The first three integer arguments (`rdi`, `rsi`, `rdx`).
    pub args: [u64; 3],
    /// The bytes at the second argument, as many as the third says, up to the
    /// probe's limit; empty where that memory was not mapped.
    pub data: Vec<u8>,
    /// The value returned in `rax`; `None` while the call has not returned.
    pub ret: Option<u64>,
    /// Where a recorded structure is (the argument asked for), or 0.
    pub record_at: u64,
    /// The structure at that argument when the call was entered; empty where
    /// none is asked for or that memory was not mapped.
    pub record: Vec<u8>,
    /// The bytes a pointer inside that structure points at, when asked for.
    pub pointed: Vec<u8>,
    /// The same structure when the call returned.
    pub record_after: Vec<u8>,
    /// Which of the probe's entry points this is, counted from 0 in the order given.
    pub index: usize,
    /// The six integer argument registers at entry (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`).
    pub registers: [u64; 6],
    /// The memory watched for this entry: where it is, what it held when the call was
    /// entered, and what it held when the call returned (empty where it was not mapped).
    pub watched: Vec<(u64, Vec<u8>, Vec<u8>)>,
    /// How many calls of the probe's entry points were open when this one was entered: 0
    /// for a call from outside them, more for a call one of them made.
    pub depth: usize,
    /// Where touching is asked for: each byte the call read before it wrote it, with what it
    /// held then, outside the call's own stack frame, in address order.
    pub touched_read: Vec<(u64, u8)>,
    /// Each byte the call wrote, outside its own stack frame, with what it held at return.
    pub touched_written: Vec<(u64, u8)>,
    /// More bytes were touched than the probe keeps: the two lists are not the whole.
    pub touched_over: bool,
}

/// The bytes one open call has touched: what each held when first touched, whether it was
/// read before being written, and whether it was written.
#[derive(Default)]
struct Touch {
    bytes: BTreeMap<u64, (u8, bool, bool)>,
    over: bool,
}

/// Memory to record with each call of one entry point: which entry (counted from 0), which
/// integer argument points at it (0 to 5), and how many bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitWatch {
    pub entry: usize,
    pub argument: usize,
    pub size: usize,
}

/// A structure to record with each call: which integer argument points at it
/// (0 to 3: `rdi`, `rsi`, `rdx`, `rcx`), how many bytes it is, and, where one
/// of its fields is a pointer to follow, that field's offset and how many
/// bytes to read there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitRecord {
    pub argument: usize,
    pub size: usize,
    pub pointer: Option<(usize, usize)>,
    /// Whether the length (the third argument) is a 32-bit number, whose
    /// upper half of the register says nothing.
    pub short_length: bool,
}

/// What a machine is asked to watch: see the module's own words.
pub(super) struct UnitProbe {
    text: Range<u64>,
    /// Where given, the clocks stand still only inside these (each watched function's own
    /// code), not across the whole of `text`, which may hold other functions too.
    own: Vec<Range<u64>>,
    entries: Vec<u64>,
    data_limit: usize,
    /// Calls not yet returned: the call's index, its return address, and the
    /// stack pointer it was entered with.
    open: Vec<(usize, u64, u64)>,
    calls: Vec<UnitCall>,
    covered: BTreeSet<u64>,
    steps: u64,
    /// Instructions of the unit run while a recorded call was open.
    call_steps: u64,
    record: Option<UnitRecord>,
    watches: Vec<UnitWatch>,
    /// Bytes each call may keep of what it touched; 0 asks for none.
    touch_limit: usize,
    /// For each open call (as `open`): what it has touched so far.
    touching: Vec<Touch>,
}

impl Cpu {
    /// Watch the unit whose code is `text` (guest-virtual addresses) and whose
    /// entry points are `entries`. From here on the guest's clocks stand still
    /// while the unit runs, each call into an entry point is recorded with up
    /// to `data_limit` bytes of what its second argument points at, and every
    /// instruction of the unit that runs is noted.
    pub fn probe_unit(&mut self, text: Range<u64>, entries: &[u64], data_limit: usize) {
        self.probe = Some(Box::new(UnitProbe {
            text,
            own: Vec::new(),
            entries: entries.to_vec(),
            data_limit,
            open: Vec::new(),
            calls: Vec::new(),
            call_steps: 0,
            record: None,
            watches: Vec::new(),
            covered: BTreeSet::new(),
            steps: 0,
            touch_limit: 0,
            touching: Vec::new(),
        }));
    }

    /// Ask the probe to keep, with each call, the bytes it read and wrote outside its own stack
    /// frame, up to `limit` bytes a call. Call after [`Cpu::probe_unit`].
    pub fn probe_touch(&mut self, limit: usize) {
        if let Some(p) = self.probe.as_mut() {
            p.touch_limit = limit;
        }
    }

    /// Whether a load or store now is one an open call keeps.
    pub(super) fn probe_touching(&self) -> bool {
        self.probe.as_ref().is_some_and(|p| p.touch_limit > 0 && !p.open.is_empty())
    }

    /// A load the running code made: `size` bytes at `at` that read `value`.
    pub(super) fn probe_note_read(&mut self, at: u64, size: u8, value: u64) {
        let Some(mut p) = self.probe.take() else {
            return;
        };
        let limit = p.touch_limit;
        for (open, touch) in p.open.iter().zip(p.touching.iter_mut()) {
            let rsp = open.2;
            for i in 0..u64::from(size) {
                let a = at.wrapping_add(i);
                if a < rsp.wrapping_add(8) && a >= rsp.wrapping_sub(0x4000) {
                    continue;
                }
                if touch.bytes.contains_key(&a) {
                    continue;
                }
                if touch.bytes.len() >= limit {
                    touch.over = true;
                    continue;
                }
                touch.bytes.insert(a, ((value >> (8 * i)) as u8, true, false));
            }
        }
        self.probe = Some(p);
    }

    /// A store the running code is about to make: `size` bytes at `at`.
    pub(super) fn probe_note_write(&mut self, at: u64, size: u8) {
        let Some(mut p) = self.probe.take() else {
            return;
        };
        let before = self.probe_read(at, size as usize).unwrap_or_else(|| alloc::vec![0u8; size as usize]);
        let limit = p.touch_limit;
        for (open, touch) in p.open.iter().zip(p.touching.iter_mut()) {
            let rsp = open.2;
            for i in 0..u64::from(size) {
                let a = at.wrapping_add(i);
                if a < rsp.wrapping_add(8) && a >= rsp.wrapping_sub(0x4000) {
                    continue;
                }
                if let Some(seen) = touch.bytes.get_mut(&a) {
                    seen.2 = true;
                    continue;
                }
                if touch.bytes.len() >= limit {
                    touch.over = true;
                    continue;
                }
                touch.bytes.insert(a, (before[i as usize], false, true));
            }
        }
        self.probe = Some(p);
    }

    /// Ask the probe to record a structure with each call (see [`UnitRecord`]).
    /// Call after [`Cpu::probe_unit`].
    pub fn probe_record(&mut self, record: UnitRecord) {
        if let Some(p) = self.probe.as_mut() {
            p.record = Some(record);
        }
    }

    /// Stand the clocks still only inside these ranges (each watched function's own code), not
    /// across the whole unit. Call after [`Cpu::probe_unit`].
    pub fn probe_own(&mut self, own: Vec<Range<u64>>) {
        if let Some(p) = self.probe.as_mut() {
            p.own = own;
        }
    }

    /// Ask the probe to record some memory with each call of one entry (see [`UnitWatch`]).
    /// Call after [`Cpu::probe_unit`].
    pub fn probe_watch(&mut self, watch: UnitWatch) {
        if let Some(p) = self.probe.as_mut() {
            p.watches.push(watch);
        }
    }

    /// How many instructions the probed unit ran inside its recorded calls.
    #[must_use]
    pub fn unit_call_steps(&self) -> u64 {
        self.probe.as_ref().map_or(0, |p| p.call_steps)
    }

    /// The calls into the probed unit, in order.
    #[must_use]
    pub fn unit_calls(&self) -> &[UnitCall] {
        self.probe.as_ref().map_or(&[], |p| &p.calls)
    }

    /// The offsets into the probed unit's code of every instruction that ran.
    #[must_use]
    pub fn unit_coverage(&self) -> Vec<u64> {
        self.probe
            .as_ref()
            .map_or_else(Vec::new, |p| p.covered.iter().copied().collect())
    }

    /// How many instructions the probed unit ran. This is the one count the
    /// normalisation hides from the guest.
    #[must_use]
    pub fn unit_steps(&self) -> u64 {
        self.probe.as_ref().map_or(0, |p| p.steps)
    }

    /// Hold the guest's clocks still, or let them run again. While they are
    /// held every instruction takes no guest time and no timer fires; a halt
    /// returns at once. A lockstep run holds them across the load of the unit
    /// it watches.
    pub fn hold_clock(&mut self, held: bool) {
        self.clock_held = held;
    }

    /// Whether the guest's clocks are held.
    #[must_use]
    pub fn clock_is_held(&self) -> bool {
        self.clock_held
    }

    /// Keep a record of every `virtio-blk` request from here on.
    pub fn trace_block_requests(&mut self) {
        if self.blk_trace.is_none() {
            self.blk_trace = Some(Vec::new());
        }
    }

    /// The block requests recorded since [`Cpu::trace_block_requests`].
    #[must_use]
    pub fn block_trace(&self) -> &[BlkRecord] {
        self.blk_trace.as_deref().unwrap_or(&[])
    }

    /// The BLAKE3 name of the whole disk as it stands, or `None` without one.
    #[must_use]
    pub fn disk_digest(&self) -> Option<[u8; 32]> {
        let dev = self.sys.as_ref()?.virtio.as_ref()?;
        let mut hasher = blake3::Hasher::new();
        let mut buf = alloc::vec![0u8; 1 << 20];
        let len = dev.disk.len();
        let mut at = 0u64;
        while at < len {
            let n = (len - at).min(buf.len() as u64) as usize;
            dev.disk.read_into(at, &mut buf[..n]);
            hasher.update(&buf[..n]);
            at += n as u64;
        }
        Some(*hasher.finalize().as_bytes())
    }

    /// The guest's clock: its time-stamp counter. With a unit probed, it is the
    /// count of instructions run outside the unit, times the counter's rate.
    #[must_use]
    pub fn clock(&self) -> u64 {
        self.sys.as_ref().map_or(0, |s| s.tsc)
    }

    /// Note the instruction about to run; returns whether it is the probed
    /// unit's, which is when the clocks stand still.
    pub(super) fn probe_step(&mut self) -> bool {
        let Some(mut p) = self.probe.take() else {
            return false;
        };
        let rip = self.rip;
        // A tail call (`jmp` from one entry into another) opens a second call with the same
        // return address and stack: the one `ret` returns from both, so every open call it
        // matches is closed here, not only the last.
        while let Some(&(call, ret, rsp)) = p.open.last() {
            if rip != ret || self.r[RSP] != rsp.wrapping_add(8) {
                break;
            }
            {
                p.calls[call].ret = Some(self.r[RAX]);
                if let Some(record) = p.record {
                    let at = p.calls[call].record_at;
                    p.calls[call].record_after = self.probe_read(at, record.size).unwrap_or_default();
                }
                for at in 0..p.calls[call].watched.len() {
                    let (address, size) = (p.calls[call].watched[at].0, p.calls[call].watched[at].1.len());
                    p.calls[call].watched[at].2 = self.probe_read(address, size).unwrap_or_default();
                }
                if let Some(touch) = p.touching.pop() {
                    let mut read = Vec::new();
                    let mut written = Vec::new();
                    for (&a, &(before, first_read, wrote)) in &touch.bytes {
                        if first_read {
                            read.push((a, before));
                        }
                        if wrote {
                            let now = self.probe_read(a, 1).map_or(0, |b| b[0]);
                            written.push((a, now));
                        }
                    }
                    p.calls[call].touched_read = read;
                    p.calls[call].touched_written = written;
                    p.calls[call].touched_over = touch.over;
                }
                p.open.pop();
            }
        }
        let inside = p.text.contains(&rip) && (p.own.is_empty() || p.own.iter().any(|r| r.contains(&rip)));
        if inside {
            p.steps += 1;
            if !p.open.is_empty() || p.entries.contains(&rip) {
                p.call_steps += 1;
            }
            p.covered.insert(rip - p.text.start);
            if p.entries.contains(&rip) {
                let rsp = self.r[RSP];
                let ret = self.probe_read(rsp, 8).map_or(0, |b| {
                    let mut a = [0u8; 8];
                    a.copy_from_slice(&b);
                    u64::from_le_bytes(a)
                });
                let length = if p.record.is_some_and(|r| r.short_length) {
                    self.r[RDX] & 0xffff_ffff
                } else {
                    self.r[RDX]
                };
                let want = (length as usize).min(p.data_limit);
                let data = self.probe_read(self.r[RSI], want).unwrap_or_default();
                let (mut record_at, mut recorded, mut pointed) = (0u64, Vec::new(), Vec::new());
                if let Some(record) = p.record {
                    record_at = [self.r[RDI], self.r[RSI], self.r[RDX], self.r[RCX]][record.argument];
                    recorded = self.probe_read(record_at, record.size).unwrap_or_default();
                    if let Some((offset, len)) = record.pointer {
                        if recorded.len() >= offset + 8 {
                            let mut a = [0u8; 8];
                            a.copy_from_slice(&recorded[offset..offset + 8]);
                            let to = u64::from_le_bytes(a);
                            if to != 0 {
                                pointed = self.probe_read(to, len).unwrap_or_default();
                            }
                        }
                    }
                }
                let index = p.entries.iter().position(|&e| e == rip).unwrap_or(0);
                let registers = [self.r[RDI], self.r[RSI], self.r[RDX], self.r[RCX], self.r[8], self.r[9]];
                let mut watched = Vec::new();
                for watch in p.watches.clone() {
                    if watch.entry == index && watch.argument < 6 {
                        let address = registers[watch.argument];
                        watched.push((address, self.probe_read(address, watch.size).unwrap_or_default(), Vec::new()));
                    }
                }
                let depth = p.open.len();
                p.open.push((p.calls.len(), ret, rsp));
                p.touching.push(Touch::default());
                p.calls.push(UnitCall {
                    entry: rip,
                    args: [self.r[RDI], self.r[RSI], self.r[RDX]],
                    data,
                    ret: None,
                    record_at,
                    record: recorded,
                    pointed,
                    record_after: Vec::new(),
                    index,
                    registers,
                    watched,
                    depth,
                    touched_read: Vec::new(),
                    touched_written: Vec::new(),
                    touched_over: false,
                });
            }
        }
        self.probe = Some(p);
        inside
    }

    /// `len` bytes of guest-virtual memory at `at`, or `None` where any of it
    /// is not mapped. Reads only: no Accessed bit is set and nothing faults.
    fn probe_read(&mut self, at: u64, len: usize) -> Option<Vec<u8>> {
        let mut out = alloc::vec![0u8; len];
        let mut done = 0usize;
        while done < len {
            let va = at.wrapping_add(done as u64);
            let (pa, ..) = self.walk(va).ok()?;
            let n = (0x1000 - (va & 0xfff) as usize).min(len - done);
            self.guest_ram().read_bytes(pa, &mut out[done..done + n]);
            done += n;
        }
        Some(out)
    }
}
