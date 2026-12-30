//! A vCPU's setup and its state as bytes.
//!
//! The state is every register set KVM exposes for x86-64, saved in a fixed order and restored
//! in the order KVM needs (CPUID first; MSRs after the special registers; events last), each as
//! the raw bytes of its KVM struct through the `zerocopy` derives `kvm-bindings` provides.

use kvm_bindings::{
    kvm_debugregs, kvm_fpu, kvm_lapic_state, kvm_mp_state, kvm_msr_entry, kvm_regs, kvm_segment,
    kvm_sregs, kvm_vcpu_events, kvm_xcrs, kvm_xsave, CpuId, Msrs,
};
use kvm_ioctls::{Kvm, VcpuFd};
use zerocopy::{AsBytes, FromBytes};

use crate::kappa::Reader;
use crate::layout;

/// The most CPUID entries asked of KVM.
const MAX_CPUID: usize = 80;

const MSR_IA32_TSC: u32 = 0x10;
const MSR_IA32_MISC_ENABLE: u32 = 0x1a0;
const MSR_MTRR_DEF_TYPE: u32 = 0x2ff;

type Res<T> = Result<T, String>;

fn e(what: &str) -> impl Fn(kvm_ioctls::Error) -> String + '_ {
    move |err| format!("{what}: {err}")
}

/// The CPUID vCPU `id` of `n` sees: the host's, as KVM supports it, with this vCPU's APIC ID
/// and the package's size, and the hypervisor bit set. AMD's topology extension is hidden so the
/// guest counts processors the plain way.
///
/// # Errors
///
/// KVM's.
pub fn cpuid(kvm: &Kvm, id: u32, n: u32) -> Res<CpuId> {
    let mut c = kvm
        .get_supported_cpuid(MAX_CPUID)
        .map_err(e("supported cpuid"))?;
    for ent in c.as_mut_slice() {
        match ent.function {
            1 => {
                ent.ebx = (ent.ebx & 0xffff) | (n.min(255) << 16) | (id << 24);
                // Hypervisor present; and the TSC-deadline timer, which KVM's local APIC emulates
                // but its supported CPUID does not list. Without it the guest calibrates its APIC
                // timer against the PIT, which fails under nested virtualisation and leaves the
                // guest with almost no timer interrupts.
                ent.ecx |= (1 << 31) | (1 << 24);
                if n > 1 {
                    ent.edx |= 1 << 28;
                }
            }
            0xb | 0x1f => {
                ent.edx = id;
                match ent.index {
                    0 => {
                        ent.eax = 0;
                        ent.ebx = 1;
                        ent.ecx = 1 << 8;
                    }
                    1 => {
                        ent.eax = 32 - n.saturating_sub(1).leading_zeros();
                        ent.ebx = n;
                        ent.ecx = (2 << 8) | 1;
                    }
                    _ => {
                        ent.eax = 0;
                        ent.ebx = 0;
                        ent.ecx = ent.index;
                    }
                }
            }
            0x8000_0001 => ent.ecx &= !(1 << 22),
            0x8000_0008 => ent.ecx = (ent.ecx & !0xf0ff) | (n.saturating_sub(1) & 0xff),
            _ => {}
        }
    }
    Ok(c)
}

/// The MSRs a sleep saves: every index KVM lists that it will also read back.
///
/// # Errors
///
/// KVM's.
pub fn msr_list(kvm: &Kvm, probe: &VcpuFd) -> Res<Vec<u32>> {
    let all = kvm.get_msr_index_list().map_err(e("msr index list"))?;
    let mut keep = Vec::new();
    for &index in all.as_slice() {
        let mut one = Msrs::from_entries(&[kvm_msr_entry {
            index,
            ..Default::default()
        }])
        .map_err(|x| format!("{x:?}"))?;
        if matches!(probe.get_msrs(&mut one), Ok(1)) {
            keep.push(index);
        }
    }
    Ok(keep)
}

fn set_msrs(v: &VcpuFd, entries: &[kvm_msr_entry]) -> Res<()> {
    for chunk in entries.chunks(64) {
        let m = Msrs::from_entries(chunk).map_err(|x| format!("{x:?}"))?;
        let n = v.set_msrs(&m).map_err(e("set msrs"))?;
        if n != chunk.len() {
            return Err(format!(
                "set msrs: {n} of {} (index {:#x} refused)",
                chunk.len(),
                chunk[n].index
            ));
        }
    }
    Ok(())
}

fn set_lint(v: &VcpuFd) -> Res<()> {
    let mut l = v.get_lapic().map_err(e("get lapic"))?;
    let put = |l: &mut kvm_lapic_state, off: usize, mode: u32| {
        let mut b = [0u8; 4];
        for (i, x) in b.iter_mut().enumerate() {
            *x = l.regs[off + i] as u8;
        }
        let w = (u32::from_le_bytes(b) & !0x700) | (mode << 8);
        for (i, x) in w.to_le_bytes().iter().enumerate() {
            l.regs[off + i] = *x as _;
        }
    };
    put(&mut l, 0x350, 7); // LVT0: ExtINT (the 8259)
    put(&mut l, 0x360, 4); // LVT1: NMI
    v.set_lapic(&l).map_err(e("set lapic"))
}

fn boot_msrs() -> Vec<kvm_msr_entry> {
    [
        (0x174, 0),
        (0x175, 0),
        (0x176, 0),
        (0xc000_0081, 0),
        (0xc000_0082, 0),
        (0xc000_0083, 0),
        (0xc000_0084, 0),
        (0xc000_0102, 0),
        (MSR_IA32_TSC, 0),
        (MSR_IA32_MISC_ENABLE, 1),
        (MSR_MTRR_DEF_TYPE, (1 << 11) | 6),
    ]
    .into_iter()
    .map(|(index, data)| kvm_msr_entry {
        index,
        data,
        ..Default::default()
    })
    .collect()
}

/// Set up a cold vCPU: CPUID, MSRs, FPU, local APIC lines; and, for the boot processor, the
/// PVH entry state (32-bit protected mode, paging off, `ebx` = `hvm_start_info`).
///
/// # Errors
///
/// KVM's.
pub fn setup(v: &VcpuFd, cpuid: &CpuId, bsp: Option<u32>) -> Res<()> {
    v.set_cpuid2(cpuid).map_err(e("set cpuid"))?;
    set_msrs(v, &boot_msrs())?;
    v.set_fpu(&kvm_fpu {
        fcw: 0x37f,
        mxcsr: 0x1f80,
        ..Default::default()
    })
    .map_err(e("set fpu"))?;
    set_lint(v)?;
    let Some(entry) = bsp else { return Ok(()) };
    let mut s = v.get_sregs().map_err(e("get sregs"))?;
    let seg = |selector: u16, type_: u8| kvm_segment {
        base: 0,
        limit: 0xffff_ffff,
        selector,
        type_,
        present: 1,
        dpl: 0,
        db: 1,
        s: 1,
        l: 0,
        g: 1,
        ..Default::default()
    };
    s.cs = seg(0x08, 0xb);
    s.ds = seg(0x10, 0x3);
    s.es = s.ds;
    s.fs = s.ds;
    s.gs = s.ds;
    s.ss = s.ds;
    s.tr = kvm_segment {
        base: 0,
        limit: 0x67,
        selector: 0x18,
        type_: 0xb,
        present: 1,
        s: 0,
        ..Default::default()
    };
    s.gdt.base = layout::GDT_ADDR;
    s.gdt.limit = 31;
    s.idt.base = 0;
    s.idt.limit = 0;
    s.cr0 = 0x11; // PE | ET
    s.cr3 = 0;
    s.cr4 = 0;
    s.efer = 0;
    v.set_sregs(&s).map_err(e("set sregs"))?;
    let r = kvm_regs {
        rflags: 0x2,
        rip: u64::from(entry),
        rbx: layout::START_INFO_ADDR,
        ..Default::default()
    };
    v.set_regs(&r).map_err(e("set regs"))
}

fn put(o: &mut Vec<u8>, b: &[u8]) {
    o.extend_from_slice(&(b.len() as u64).to_le_bytes());
    o.extend_from_slice(b);
}

fn get<T: FromBytes>(r: &mut Reader<'_>) -> Res<T> {
    let b = r.bytes().map_err(|_| "vcpu state cut short".to_string())?;
    T::read_from(b).ok_or_else(|| "vcpu state field has the wrong size".to_string())
}

/// A paused vCPU's state, as bytes.
///
/// # Errors
///
/// KVM's.
pub fn save(v: &VcpuFd, msrs: &[u32]) -> Res<Vec<u8>> {
    let mut o = Vec::with_capacity(8192);
    put(&mut o, v.get_regs().map_err(e("get regs"))?.as_bytes());
    put(&mut o, v.get_sregs().map_err(e("get sregs"))?.as_bytes());
    put(&mut o, v.get_xsave().map_err(e("get xsave"))?.as_bytes());
    put(&mut o, v.get_xcrs().map_err(e("get xcrs"))?.as_bytes());
    put(
        &mut o,
        v.get_debug_regs().map_err(e("get debugregs"))?.as_bytes(),
    );
    put(&mut o, v.get_lapic().map_err(e("get lapic"))?.as_bytes());
    let mut entries: Vec<kvm_msr_entry> = msrs
        .iter()
        .map(|&index| kvm_msr_entry {
            index,
            ..Default::default()
        })
        .collect();
    for chunk in entries.chunks_mut(64) {
        let mut m = Msrs::from_entries(chunk).map_err(|x| format!("{x:?}"))?;
        let n = v.get_msrs(&mut m).map_err(e("get msrs"))?;
        if n != chunk.len() {
            return Err(format!("get msrs: {n} of {}", chunk.len()));
        }
        chunk.copy_from_slice(m.as_slice());
    }
    o.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for m in &entries {
        o.extend_from_slice(&m.index.to_le_bytes());
        o.extend_from_slice(&m.data.to_le_bytes());
    }
    put(
        &mut o,
        v.get_vcpu_events().map_err(e("get events"))?.as_bytes(),
    );
    put(
        &mut o,
        v.get_mp_state().map_err(e("get mp state"))?.as_bytes(),
    );
    Ok(o)
}

/// Restore what [`save`] gave, into a vCPU of the same machine shape.
///
/// # Errors
///
/// KVM's, or bytes that are not a saved state.
pub fn restore(v: &VcpuFd, cpuid: &CpuId, bytes: &[u8]) -> Res<()> {
    let mut r = Reader::new(bytes);
    let regs: kvm_regs = get(&mut r)?;
    let sregs: kvm_sregs = get(&mut r)?;
    let xsave: kvm_xsave = get(&mut r)?;
    let xcrs: kvm_xcrs = get(&mut r)?;
    let dbg: kvm_debugregs = get(&mut r)?;
    let lapic: kvm_lapic_state = get(&mut r)?;
    let n = r.u32().map_err(|_| "msrs cut short")?;
    let mut msrs = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let index = r.u32().map_err(|_| "msrs cut short")?;
        let data = r.u64().map_err(|_| "msrs cut short")?;
        msrs.push(kvm_msr_entry {
            index,
            data,
            ..Default::default()
        });
    }
    let events: kvm_vcpu_events = get(&mut r)?;
    let mp: kvm_mp_state = get(&mut r)?;

    v.set_cpuid2(cpuid).map_err(e("set cpuid"))?;
    v.set_mp_state(mp).map_err(e("set mp state"))?;
    v.set_regs(&regs).map_err(e("set regs"))?;
    v.set_sregs(&sregs).map_err(e("set sregs"))?;
    v.set_xsave(&xsave).map_err(e("set xsave"))?;
    v.set_xcrs(&xcrs).map_err(e("set xcrs"))?;
    v.set_debug_regs(&dbg).map_err(e("set debugregs"))?;
    v.set_lapic(&lapic).map_err(e("set lapic"))?;
    set_msrs(v, &msrs)?;
    v.set_vcpu_events(&events).map_err(e("set events"))
}
