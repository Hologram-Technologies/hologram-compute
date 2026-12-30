# x86-64 in the browser: several processors, and Chromium in the guest

Status: plan, no code. Written 2026-12-04 for Holo Linux Phase 3.

## Where things stand

The x86-64 core (`crates/hologram-emulator/src/emulator/x64.rs`) runs one processor on one thread.

The machine has these parts:

- The processor's state lives in `Cpu`.
- RAM is one `Vec<u8>` in the module's memory.
- The devices hang off `Sys`: the UART, the PIT, one local APIC, the I/O APIC, the virtio devices and the bochs display.
- The ACPI tables name one processor.
- CPUID advertises the x86-64 baseline only (FPU to SSE2 in leaf 1 EDX), plus RDRAND, PCID, RDSEED and ARCH_CAPABILITIES. It advertises no SSE3, SSSE3, SSE4 or AVX.

Three properties of how machines are built and shipped shape what follows:

- **Machines are deterministic.** A build boots a machine once in CI and pins its snapshot or named manifest by hash. A different hash fails the build.
- **Visitors never boot.** They resume a published machine by name.
- **The page is single-threaded by decision.** holospace's D22 (docs/CURSOR-PARITY.md) keeps cross-origin isolation opt-in per holospace through `coi-serviceworker`. The default stays single-threaded so GitHub Pages and Safari keep working.

## Part 1: several processors (SMP)

### Why the work comes in two stages

Parallel processors need guest RAM in a `SharedArrayBuffer`. That needs a cross-origin-isolated page, and D22 makes isolation opt-in.

Parallel execution is also not deterministic, so a build could not pin what it made.

Both problems go away if the machine's state can hold several processors before anything runs in parallel. The build then runs them one after another (stage A), and a visitor's page that is isolated runs the same machine in parallel (stage B).

### Stage A: several processors on one thread

Everything here works in every browser and keeps builds reproducible. It makes no machine faster. It makes the guest see N processors, which some software checks for, and it is the base stage B needs.

1. **Per-processor state.** Split `Cpu` into what is per processor and what is shared.
   - Per processor: registers, RIP, RFLAGS, the control registers, the segment state, the FPU and SSE state, the software TLB, the STI shadow, the halt flag, the local APIC and its timer, and the processor's MSRs (the GS bases above all).
   - Shared: RAM, `Sys` without the local APIC, and the compiled-block cache. Blocks are keyed by guest physical page, so they can stay shared.
2. **Topology the guest is told.** The MADT gets one Processor Local APIC entry per processor. CPUID leaf 1 gets the logical processor count and its own APIC ID in EBX, and leaf 0xB is added if Linux asks for it.
3. **Starting the other processors.** Linux starts an application processor with INIT then SIPI (start-up IPI) through the local APIC's ICR (interrupt command register). The processor starts in real mode at `vector << 12`.
   - `x64_legacy.rs` already runs real and protected mode for the legacy PC, so an AP can reuse it until the kernel's trampoline reaches long mode.
   - Needed: ICR delivery modes INIT, SIPI, fixed, NMI, and the destination shorthands.
4. **IPIs and interrupt routing.** Fixed IPIs go into the target's IRR (interrupt request register). I/O APIC redirection entries name a destination APIC ID. TLB shootdowns are the guest's own IPIs and need nothing more.
5. **The scheduler.** Processors run in turn, each for a quantum: a fixed count of instructions, say 10,000, or until it halts. The order is fixed, so a machine is still the same bytes every time. A halted processor is skipped until an interrupt is pending for it. `run(budget)` counts instructions across all processors.
6. **Snapshot and manifest format.** Bump both versions and write the processor count, then each processor's state. A snapshot of an older version restores as one processor, so every published machine keeps resuming. A machine's processor count is chosen at boot, like its RAM.
7. **Tests.**
   - Every existing machine still snapshots to the same bytes when it has one processor.
   - A two-processor machine boots Debian, and `nproc` answers 2.
   - The differential tests run with two processors.
   - Two runs give one snapshot hash.

Stage A costs about one PR for the state split and one for APIC startup with the scheduler. Risk is low: x86 SMP startup is well documented and QEMU's traces serve as an oracle.

### Stage B: processors in parallel

#### The page

A worker per processor, all on one shared `WebAssembly.Memory`, needs `crossOriginIsolated`. That means two headers on the holospace page:

- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: require-corp` or `credentialless`

GitHub Pages cannot send headers, so per D22 they come from a service worker (`coi-serviceworker`) on the holospace's opt-in. What isolation breaks or changes:

- **The Prism IDE iframe.** It is cross-origin, so under either COEP value its document must send a COEP header of its own and allow embedding (CORP `cross-origin`), and so must every frame inside it.
  - Its own cross-origin subresources then need CORS or CORP.
  - Chromium has `<iframe credentialless>` (Chrome 110) to embed a frame that sends nothing. Firefox and Safari do not, so the IDE has to opt in itself.
  - This is the largest piece of work, and it sits in the IDE's repository, not here.
- **The preview relays.** The per-port relay frames (`/__holospace/relay.html` on their own origins) need the same headers. They are holospace's own, so this is a header in their service worker.
- **The piece gateways.** Machine pieces are fetched from IPFS gateways with `fetch()`. A CORS fetch is unaffected as long as the gateway answers `Access-Control-Allow-Origin`, which is to be checked per gateway. A no-cors load (an `<img>` or a `<script>` from another origin) fails under `require-corp` unless the server sends CORP. `credentialless` lets it through without credentials.
- **Choosing a COEP value.** `credentialless` is in Chrome 96 and later and in Firefox 119 and later, but not in Safari. `require-corp` works in all three, Safari 15.2 and later included. `require-corp` is the portable choice once every embedded frame and no-cors load has opted in.
- **Popups and sign-in.** COOP `same-origin` cuts `window.opener` between the page and cross-origin popups. A sign-in that runs in a popup and posts back to its opener stops working and must move to a redirect, or to `same-origin-allow-popups` if the popup is opened by the page.
- **Where the service worker can't help.** `coi-serviceworker` reloads the page once on the first visit. It cannot isolate a page where service workers are off, as in Firefox's private windows. There the page stays single-threaded and runs stage A's machine: the same machine, one thread.

#### The emulator build

A second build of the core, alongside today's:

- Built with `-C target-feature=+atomics,+bulk-memory,+mutable-globals` and `-Z build-std=std,panic_abort`, on nightly. wasm-bindgen's threads support makes the memory shared with a declared maximum.
- The page loads the threaded build only when `crossOriginIsolated` is true.
- The two builds must make byte-identical snapshots and manifests. CI checks this on stage A's machines.

#### The machine across workers

1. **One worker per processor**, each instantiating the threaded module on the shared memory.
2. **Devices behind one lock.** Port and MMIO accesses take one lock in shared memory (`Atomics.wait`/`notify`). Device work is rare next to instructions, so one lock is enough at first.
3. **Interrupts.** Each local APIC's IRR is an atomic word. A sender sets the bit and calls `Atomics.notify`. A processor that halts waits on its IRR with `Atomics.wait`, with the timeout of its own APIC timer.
4. **Time.** One TSC from a shared clock: `performance.now()` scaled, read atomically. The guest sees one consistent TSC across processors, which Linux checks at startup.
5. **Memory ordering.** This is the main risk.
   - x86 is TSO (total store order: stores are seen in program order). WebAssembly's plain loads and stores on shared memory promise less.
   - On an x86 host, V8 and SpiderMonkey emit plain `mov`s, so the guest gets TSO from the host.
   - On an ARM host (Apple Silicon, Android) plain accesses can be reordered. A guest's lock-free code, which Linux has plenty of, could then misbehave rarely and badly.
   - The plan:
     - LOCK-prefixed instructions, XCHG with memory, MFENCE and the string-atomic forms become WebAssembly atomic read-modify-writes and fences.
     - A LOCK on a split cache line, and CMPXCHG16B, take a global lock.
     - Stage B is first offered on x86 hosts only.
     - On ARM, a mode that makes every guest store an atomic release is measured, and parallel mode ships there only if it is still faster than one processor.
6. **Compiled blocks.**
   - Each worker installs blocks into its own table: the modules are shared, the instances are not.
   - A write to a guest code page bumps that page's generation in shared memory. Each worker checks the generation on a block's entry, replacing today's invalidation, which is local.
   - Self-modifying code across processors is rare, but the guest's own JITs (V8, SpiderMonkey) make it common on their pages.
7. **Suspend and resume.** Suspending stops every worker at an instruction boundary (a flag each checks between quanta), then writes stage A's format. A machine suspended while running in parallel is not reproducible, and need not be: builds run stage A.

#### What it buys

Guest work that runs in parallel speeds up by up to N times, minus the device lock and atomics: `make -j`, Chromium's processes, Firefox's content processes. A single shell command gains nothing. Measure with `make -j` of a small C project and with a browser's start-up time, one processor against two and four, in Chromium and Firefox. Also measure the atomics' cost on one processor in the threaded build against today's build.

#### Order of PRs

1. Stage A: state split, ACPI and CPUID topology.
2. Stage A: INIT/SIPI, IPIs, scheduler, format bump, tests.
3. The threaded build in CI, with the check that both builds make the same snapshots.
4. Workers, the device lock, interrupts, time.
5. Atomics for LOCK and fences, the block generations, and measurements on x86 and ARM hosts.
6. holospace: opt-in isolation, the IDE's and relays' headers, and the page choosing the build.

## Part 2: Chromium in the guest

### What stops it today

- **The instruction set.** Chromium checks for SSE3 at start-up and refuses a processor without it (Debian's chromium 139 source, `remoting/base/cpu_utils.cc`, crbug.com/1251642), and the core does not advertise SSE3.
  - Its libraries (Skia, libyuv, BoringSSL, V8) choose faster paths with run-time detection, so more features are optional, but each one advertised must be exact.
  - Debian's Firefox ESR, which runs today, needs only SSE2.
- **Speed.**
  - Today's core runs about 25 million guest instructions a second interpreted and 54 with compiled blocks in Chromium as host, and 21 and 42 in a stock Firefox (the bench in `spaces/holospaces-browser/bench`, #182). Playwright's Firefox compiles WebAssembly with its baseline compiler only and shows 3 to 4, which is not what a visitor runs.
  - Chromium's own start-up takes on the order of tens of billions of guest instructions: minutes at these speeds.
  - Visitors never boot, though. The build starts Chromium in CI and the machine is published with it open, as the desktop is with Firefox ESR. What a visitor pays is each page load, which is billions of instructions for a typical site.
- **Memory.** Chromium with Xfce wants 1.5 to 2 GiB of guest RAM. With #181 a 2 GiB machine and its disk fit under the 4 GiB ceiling at build and in the page.
- **Graphics.** There is no GPU in the guest, so Chromium runs with `--disable-gpu`. Skia rasterizes in software into the bochs framebuffer through X.
  - SwiftShader (software GL) is not used: its JIT and its AVX paths cost more than they give at this speed.
  - The framebuffer can be 32 MiB (#178), so 1920x1080 is possible, though every extra pixel is drawn by the guest's processor.
- **V8 inside the guest.** V8 writes new machine code constantly, and each write to a code page invalidates the core's compiled blocks for that page. If the churn dominates, `--js-flags=--jitless` makes the guest's V8 an interpreter, which is slower per JS instruction but cheaper here. Measure both.
- **The sandbox.** Chromium's Linux sandbox needs unprivileged user namespaces and seccomp-bpf (Debian's kernel has both). The core needs nothing for them. If the namespace sandbox fails inside the machine, `--no-sandbox` is acceptable there: the machine itself is the boundary, and the page's tab is the sandbox around it.

### Steps

1. **SSE3 in the core.** ADDSUBPS/PD, HADDPS/PD, HSUBPS/PD, MOVSHDUP, MOVSLDUP, MOVDDUP, LDDQU and FISTTP, advertised in CPUID leaf 1 ECX bit 0.
   - MONITOR/MWAIT stays unadvertised: bit 3 is separate.
   - The differential tests (interpreter, fast path, blocks) cover each instruction, with QEMU as the oracle for the results.
   - One PR. Every existing machine's snapshot hash stays the same only if no guest code changes path when it sees SSE3. glibc and the kernel do, so the published machines must be rebuilt after this. Plan the re-pin with it.
2. **The rest of x86-64-v2** (SSSE3, SSE4.1, SSE4.2, CX16, LAHF/SAHF, with POPCNT advertised): measure whether it is worth it, since guest libraries then take faster paths. Same tests, one PR each, behind a CPUID profile chosen at boot so older machines keep theirs.
3. **A Debian root with Chromium.** A `root.sh` variant (holospace) adds `chromium` from trixie. holospace's probe boots it in CI and asks `chromium --headless --disable-gpu --dump-dom` for a local page, then for a page fetched through the machine's network.
4. **The desktop with Chromium open**, built and published by name as the Firefox desktop is. The browser tests measure the time to a page's first paint from resume, per host browser.
5. **Gates.** Chromium is offered when a visitor's first page draws within an agreed time on the reference host. Until the core is faster, expect light pages only.

### Risks

- **Speed.** Chromium in the guest is several times heavier than Firefox ESR, and the core is the limit. The speed work in `x64_jit.rs` and the interpreter comes first.
- **Rebuilds.** Each CPUID change makes the published machines differ when rebuilt. CPUID profiles chosen at boot keep old machines exact.
- **Disk.** The disk grows by about 400 MB with Chromium. Named pieces and lazy resume (#181) keep that off the visitor's first load.
