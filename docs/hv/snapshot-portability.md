# One snapshot, two engines: can a machine move between the tab and the hypervisor by label?

Research note for `hologram-hv`, 2026-12-06. Sources: `crates/hologram-emulator/src/emulator/x64.rs` (`state_into`, `suspend_into`, `build_acpi_tables`, `describe_devices_in_acpi`, `cpuid`), `x64_pager.rs`, and the KVM state this crate saves (`crates/hologram-hv/src/kvm/`).

## Answer

Yes, for the two halves that are most of the bytes, and with work for the rest. RAM and disk already share their names: both engines name a 4 KiB page or block by the BLAKE3 of its bytes, and both manifests write the same (gap, digest) lists. A machine that moves therefore re-fetches nothing it already holds, whichever way it goes. The processor and the platform do not share an encoding, and two of their differences cannot be translated after the fact. They must be fixed when the machine is first booted:

1. **The CPU features the guest saw at boot.** Linux patches itself for the CPUID it finds at boot (`alternatives`), and user programs choose code paths by it (glibc's `ifunc`). A guest booted on the host CPU (AVX2, AVX-512 on this Ryzen) and then moved to the emulator would execute instructions the emulator does not have. The reverse direction works: a guest booted on the emulator's small CPUID runs on any superset.
2. **The clock the guest chose.** Under KVM, Linux takes `kvm-clock`, which the emulator does not provide. The emulator gives an invariant TSC at a fixed 2.44 GHz of guest time; a hypervisor gives the host's TSC rate unless TSC scaling (`KVM_SET_TSC_KHZ`, present on this AMD CPU) is used.

So a portable machine is one booted under a **portable profile**: the emulator's CPUID on both engines, no `kvm-clock` leaf exposed, TSC scaled to the emulator's rate, the same number of processors, and the same platform layout. Within that profile a translation in both directions is feasible. Outside it, the move is one-way, tab to native, and that direction is the useful one: a machine that starts in the tab and moves to the desktop app when it opens.

## What must translate

| State | Emulator (`HX6M` manifest) | Hypervisor (`HVK1` manifest, KVM) | Translation |
|---|---|---|---|
| RAM | non-zero 4 KiB pages, (gap, BLAKE3) | same | none: the same names |
| Disk | 4 KiB blocks named over the image | published base κ (1 MiB piece tree) plus written 4 KiB blocks, (gap, BLAKE3) | none for written blocks; the base must be the same published κ |
| Workspace | `Fs9p` image (9P2000.L inode tree) | the same `Fs9p`, reused from the emulator crate | none |
| General registers, RIP, RFLAGS | `r[16]`, `rip`, `rflags` | `kvm_regs` | field by field |
| Control registers, EFER | `cr0..cr4`, `efer` | `kvm_sregs` | field by field |
| Segments | selector, base, long bit | full descriptor cache (limit, type, DPL, D/B, G, present) | to KVM: read each descriptor back from the guest's GDT/LDT (the emulator keeps `gdtr`); from KVM: drop the extra fields |
| GDTR, IDTR, TR base | kept | `kvm_sregs` | field by field |
| x87, SSE | 80-bit stack, control/status/tag, `xmm[16]`, MXCSR | `kvm_xsave` (legacy region) | re-encode the FXSAVE area; AVX and later components must be absent (portable profile) |
| Debug registers | `dr[8]` | `kvm_debugregs` | field by field |
| MSRs | a map (`STAR`, `LSTAR`, FS/GS base, `KERNEL_GS_BASE`, PAT, …) | `KVM_GET_MSRS` over the host's list | by index, over the intersection; KVM-only MSRs (`kvm-clock`, steal time) must be unused (portable profile) |
| Pending events | `sti_shadow`, a pending fault | `kvm_vcpu_events` (exception, interrupt, NMI, shadow) | field by field |
| Local APIC | own model: ID, TPR, ISR/IRR/TMR, LVT, timer | `kvm_lapic_state` (the 1 KiB register page) | by register offset; the timer's current count is rescaled by the TSC ratio |
| I/O APIC | 24 redirection entries, `ioregsel`, ID | `kvm_ioapic_state` | field by field |
| 8259 pair | mask, request, in-service, … | `kvm_pic_state` ×2 | field by field (KVM keeps more of the ICW sequence; default it) |
| PIT | reload, counter, mode bits for channels 0 and 2 | `kvm_pit_state2` | by channel; counts rescaled to the 1.193182 MHz base |
| TSC | `sys.tsc` (steps × 128) | `IA32_TSC` MSR and the TSC rate | set `IA32_TSC`, scale the rate |
| UART | registers, buffered input/output | the same registers (this crate's 16550) | field by field |
| virtio-mmio transports | status, features, queue addresses and indices | the same registers (this crate's transport) | field by field, once the windows match |
| Software TLB, fetch cache, PCID generations | kept (a guest may observe a stale translation) | none | to the emulator: start empty. A flush is a legal TLB state at any instant, so this changes no guest-visible result except the timing of A/D bit updates, which the architecture leaves unspecified |
| Network connections | host-side, dropped at suspend | host-side, dropped at sleep | none: both drop them |
| vsock (guest agent) | no such device; tasks go through `/workspace/.hs-tasks` | virtio-vsock | the emulator needs the device, or the native machine falls back to the task directory |

## The platform layout

The emulator already gives Debian's kernel (which has no `virtio_mmio.device=`) its devices through ACPI: an RSDP at `0xF0000`, a full (not hardware-reduced) FADT with the PIT and the 8259, and a DSDT with one `LNRO0005` device per virtio-mmio window. The windows are blk at `0xD000_0000` on IRQ 11, 9p at `0xD000_0200` on IRQ 10, and net at `0xD000_0400` on IRQ 12. `hologram-hv` uses the same windows, IRQs and table layout, and adds vsock at `0xD000_0600` on IRQ 13. KVM's in-kernel irqchip models the same PIC, I/O APIC and PIT. Matching the layout costs nothing at boot and removes a whole class of translation, because the guest's drivers have already bound to those addresses.

## Feasibility and cost

- **Tab to native, one way:** feasible now in principle. A translator reads an `HX6M` manifest and writes `HVK1`. It reuses the RAM and disk names unchanged, rebuilds segment caches from the GDT, re-encodes the FPU area, and maps APIC, IOAPIC, PIC and PIT registers. Estimate: 800 to 1,200 lines, plus a differential test that the moved machine's next N instructions match.
- **Both ways:** needs the portable profile at cold boot (emulator CPUID, no `kvm-clock`, TSC scaling, one processor or SMP in the emulator). This costs the native machine AVX and kvm-clock while it stays portable. The owner should choose: always portable, or portable only when asked.
- **Not translatable:** a machine cold-booted on the host CPUID and moved to the emulator. Refuse it by policy: the manifest records the profile, and the move is refused when the profile is not portable. This rule belongs in the LexLean model beside engine choice.

Nothing above is built yet; this is the step the brief asked to report before building. `hologram-hv` already records its backend and CPU profile in each manifest and uses the shared layout, so the translator can be added without changing the format.

## Between KVM and Windows (added 2026-12-07)

The Windows backend (`src/whp/`) writes the same `HVK1` manifest with the backend tag `whp-x86_64`. RAM and disk names are the same as KVM's for the same bytes; devices and the I/O APIC are saved by the same code. Three things differ, so each backend refuses the other's machine by name today:

1. **The clock.** Under WHP the guest takes Hyper-V's reference clock (`hyperv_clocksource_tsc_page`); under KVM it takes `kvm-clock`. Neither platform offers the other's. A guest booted with neither (plain TSC, as the portable profile above asks) would move; that profile is not built on either backend.
2. **Processor state.** KVM saves its own register structures; WHP saves registers by the platform's names, the XSAVE area and the local APIC page. A translator maps them field by field, as for the emulator.
3. **The interrupt controllers.** KVM keeps the I/O APIC, PIC and PIT in the kernel; on Windows the I/O APIC is this crate's and there is no PIC or PIT. The guest uses only the I/O APIC on both, so its 24 entries are what must carry.

Nothing here is built. The order that removes the most: the portable clock profile first (it also serves the tab), then the processor-state translator.
