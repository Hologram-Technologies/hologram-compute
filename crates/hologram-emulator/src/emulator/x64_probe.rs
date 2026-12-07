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

use super::{BlkRecord, Cpu, RAX, RDI, RDX, RSI, RSP};
use alloc::boxed::Box;
use alloc::collections::BTreeSet;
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
}

/// What a machine is asked to watch: see the module's own words.
pub(super) struct UnitProbe {
    text: Range<u64>,
    entries: Vec<u64>,
    data_limit: usize,
    /// Calls not yet returned: the call's index, its return address, and the
    /// stack pointer it was entered with.
    open: Vec<(usize, u64, u64)>,
    calls: Vec<UnitCall>,
    covered: BTreeSet<u64>,
    steps: u64,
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
            entries: entries.to_vec(),
            data_limit,
            open: Vec::new(),
            calls: Vec::new(),
            covered: BTreeSet::new(),
            steps: 0,
        }));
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
        if let Some(&(call, ret, rsp)) = p.open.last() {
            if rip == ret && self.r[RSP] == rsp.wrapping_add(8) {
                p.calls[call].ret = Some(self.r[RAX]);
                p.open.pop();
            }
        }
        let inside = p.text.contains(&rip);
        if inside {
            p.steps += 1;
            p.covered.insert(rip - p.text.start);
            if p.entries.contains(&rip) {
                let rsp = self.r[RSP];
                let ret = self.probe_read(rsp, 8).map_or(0, |b| {
                    let mut a = [0u8; 8];
                    a.copy_from_slice(&b);
                    u64::from_le_bytes(a)
                });
                let want = (self.r[RDX] as usize).min(p.data_limit);
                let data = self.probe_read(self.r[RSI], want).unwrap_or_default();
                p.open.push((p.calls.len(), ret, rsp));
                p.calls.push(UnitCall {
                    entry: rip,
                    args: [self.r[RDI], self.r[RSI], self.r[RDX]],
                    data,
                    ret: None,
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
