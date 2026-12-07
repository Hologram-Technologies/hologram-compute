//! A virtual processor's state as bytes, and back.
//!
//! The state is what the platform exposes: its registers by name, the XSAVE area, and the local
//! APIC. Registers are saved in three groups, restored in this order:
//!
//! 1. the core (general, segment, table, control and debug registers, `xcr0`, `EFER`), set in
//!    one call so the platform checks them together (long mode needs `EFER`, `cr0` and `cr4` to
//!    agree);
//! 2. the model-specific registers, of which a processor has only some: a sleep keeps those the
//!    platform reads, a wake fails by the register's number if one cannot be put back;
//! 3. what is in flight (a pending interruption or event, the interrupt shadow, a halt).
//!
//! The time-stamp counter is not among them: a wake sets it on every processor from one value
//! (see `WhpMachine::wake`), so the processors' counters stay equal.

use super::sys::{Name, Partition, Val};
use crate::kappa::Reader;

/// The core registers: `rax..r15`, `rip`, `rflags`; the segments and tables; `cr0`, `cr2`,
/// `cr3`, `cr4`, `cr8`; `dr0..dr3`, `dr6`, `dr7`; `xcr0`; `EFER`.
fn core() -> Vec<Name> {
    (0..=39).chain([0x2001]).collect()
}

/// Model-specific registers, by the platform's numbers: kernel GS base, APIC base, PAT, the
/// SYSENTER and SYSCALL registers, the MTRRs, `TSC_AUX`, speculation control, XSS, the CET
/// registers, and Hyper-V's guest registers (guest OS id first: the hypercall page needs it).
fn msrs() -> Vec<Name> {
    (0x2002..=0x200b)
        .chain([0x200e])
        .chain(0x2010..=0x201f)
        .chain(0x2040..=0x204f)
        .chain(0x2070..=0x207a)
        .chain([0x207b, 0x2084, 0x208b, 0x208c, 0x208d, 0x208e, 0x208f, 0x2090])
        .chain(0x2091..=0x2093)
        .chain([0x5002, 0x5001, 0x5017, 0x5013])
        .collect()
}

/// In flight: pending interruption, interrupt state, pending event, internal activity state.
const EVENTS: [Name; 4] = [Name::MIN, Name::MIN + 1, Name::MIN + 2, Name::MIN + 5];

/// The time-stamp counter.
pub const TSC: Name = 0x2000;

fn put(o: &mut Vec<u8>, b: &[u8]) {
    o.extend_from_slice(&(b.len() as u64).to_le_bytes());
    o.extend_from_slice(b);
}

fn put_regs(o: &mut Vec<u8>, regs: &[(Name, Val)]) {
    o.extend_from_slice(&(regs.len() as u32).to_le_bytes());
    for (n, v) in regs {
        o.extend_from_slice(&n.to_le_bytes());
        o.extend_from_slice(&v.lo.to_le_bytes());
        o.extend_from_slice(&v.hi.to_le_bytes());
    }
}

fn get_regs(r: &mut Reader<'_>) -> Option<Vec<(Name, Val)>> {
    let n = r.u32().ok()?;
    let mut v = Vec::new();
    for _ in 0..n {
        let name = r.u32().ok()? as Name;
        let lo = r.u64().ok()?;
        let hi = r.u64().ok()?;
        v.push((name, Val { lo, hi }));
    }
    Some(v)
}

/// A paused processor's state.
///
/// # Errors
///
/// The platform's.
pub fn save(part: &Partition, vp: u32) -> Result<Vec<u8>, String> {
    let mut o = Vec::with_capacity(8192);
    let names = core();
    let values = part.get(vp, &names)?;
    put_regs(
        &mut o,
        &names.into_iter().zip(values).collect::<Vec<_>>(),
    );
    // Only the registers this processor has.
    let kept: Vec<(Name, Val)> = msrs()
        .into_iter()
        .filter_map(|n| part.get(vp, &[n]).ok().map(|v| (n, v[0])))
        .collect();
    put_regs(&mut o, &kept);
    put(&mut o, &part.xsave(vp)?);
    put(&mut o, &part.apic(vp)?);
    let values = part.get(vp, &EVENTS)?;
    put_regs(
        &mut o,
        &EVENTS.into_iter().zip(values).collect::<Vec<_>>(),
    );
    Ok(o)
}

/// Restore what [`save`] gave into processor `vp` of a new partition of the same shape.
///
/// # Errors
///
/// The platform's, with the register's number when one is refused; or bytes that are not a
/// saved state.
pub fn restore(part: &Partition, vp: u32, bytes: &[u8]) -> Result<(), String> {
    let cut = || "processor state cut short".to_string();
    let mut r = Reader::new(bytes);
    let core = get_regs(&mut r).ok_or_else(cut)?;
    let msrs = get_regs(&mut r).ok_or_else(cut)?;
    let xsave = r.bytes().map_err(|_| cut())?;
    let apic = r.bytes().map_err(|_| cut())?;
    let events = get_regs(&mut r).ok_or_else(cut)?;

    let (names, values): (Vec<Name>, Vec<Val>) = core.into_iter().unzip();
    part.set(vp, &names, &values)?;
    for (n, v) in msrs {
        part.set(vp, &[n], &[v])
            .map_err(|e| format!("register {n:#x}: {e}"))?;
    }
    part.set_xsave(vp, xsave)?;
    part.set_apic(vp, apic)?;
    let (names, values): (Vec<Name>, Vec<Val>) = events.into_iter().unzip();
    part.set(vp, &names, &values)
}
