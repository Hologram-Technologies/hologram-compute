# x86-64 core: idle-aware running, and where the compiled blocks spend their time

Measured 2026-11-25 on one Windows 11 desktop (AMD Ryzen AI Max 390, 12 cores), headless Playwright (Chromium, Firefox, WebKit), branch `perf/x64-idle` from `bfc9ecb`. Phases 0 and 1 of the prompt in `local-machine-speed.md`. Every number below is a measurement from this machine; ranges are over five runs unless stated.

## Native baseline

Alpine 3.24.4, the same pinned minirootfs the shell uses (SHA-256 `cdaa38cb…3012`), chrooted in a user namespace under WSL2 on this desktop. Packages fetched first, so installs are local work only. Script: `scratchpad/baseline/native.sh` and `inside.sh` in the session (not committed).

| Work | Native time |
|---|---|
| `apk add` git and its 16 dependencies, from local files (3 runs) | 0.47 to 0.81 s |
| `apk add` build-base (24 files, 92 MiB), from local files | 2.42 s |
| `cc -O2 hello.c` (3 runs) | 0.03 to 0.05 s |
| BusyBox ash loop of 30,000 (`i=$((i+1))`), three runs | 0.049 to 0.054 s |

The same 30,000-iteration loop took 26.9 s on the interpreter in Chromium (before any change; 520 M guest instructions, 19.3 M a second), about 500 times native.

## Phase 1: the core says when the guest is idle

`Cpu::run_until_idle(max_steps) -> (Halt, bool)` is `run`, but it also stops after an idle `HLT`: interrupts enabled and no console input waiting. The browser binding is `X64Workspace.runUntilIdle(budget)`, returning 0 (budget spent, guest busy), 1 (guest went idle) or 2 (halted). `run` itself is unchanged.

Byte identity:

- Unit test `stopping_at_an_idle_halt_changes_nothing`: a program run in pieces that end at each idle `HLT` equals the program run whole (registers, `rip`, flags, RAM, instruction count).
- Real Linux, `stopping_at_idle_halts_boots_an_amd64_devcontainer_exactly_as_one_run_does` (release, ignored by default): the cc45 amd64 devcontainer booted to power-off in one `run` and in 8 M-instruction pieces that also stop at idle halts (57 pieces, 5 ending idle) ends with the same console, instruction count (418,320,411), `rip`, flags, registers, MMU counters, per-vector interrupt counts and all 512 MiB of RAM. Passed in 32 s.
- Browser, `cc45-x64-idle-test.mjs`: two machines, one per policy, print the same console byte for byte in every run.

One caveat, stated in the doc comment: a machine with a network device pumps it every 1,024 steps of the current `run` call, so any chunking (not only this one) moves that pump; the cc45 machine has no network device.

The policies compared (`cc45-x64-idle-test.mjs`), each driving one machine in a dedicated Worker as `holospace-shell/machine-worker.mjs` does: **today**, slices aimed at 8 ms, back to back for 400 ms after output or typing, then 8 ms apart; **idle**, slices back to back while the guest is busy and 8 ms apart only after it went idle. Both aim slices at 8 ms and adjust the budget only on full slices. Workload: type a silent 3,000-iteration loop at the prompt, time to its answer; then 3 s at rest, share of that time spent running the guest.

| Engine | Loop, today | Loop, idle-aware | Median speed-up | At rest, today | At rest, idle-aware |
|---|---|---|---|---|---|
| Chromium | 4.60 to 11.78 s (median 5.72) | 2.15 to 4.12 s (median 2.27) | 2.5x | 42 to 55% | 19 to 21% |
| WebKit | 6.51 to 14.58 s (median 12.41) | 3.08 to 5.47 s (median 3.82) | 3.2x | 44 to 45% | 17 to 25% |
| Firefox | 31.39 to 33.55 s (median 32.17) | 14.41 to 17.52 s (median 14.88) | 2.2x | 57 to 64% | 43 to 52% |

Why more than 2x: "today" gives at most half the time to the guest by design, and an 8 ms `setTimeout` in a worker often fires later than 8 ms. Why the variance: other work on the desktop (another session was active); the medians are the honest summary. The idle-aware machine still uses about a fifth of a core at rest: each wake runs one timer tick of guest work (the guest's clock only moves while it runs) before it goes idle again. A longer gap when idle would lower that and slow the guest's clock against the wall; not changed here.

## Phase 0: where the compiled blocks spend their time

New counters, not machine state: `Cpu::block_stats()` (`BlockStats`) and `X64Workspace.blockStats()`, which adds the time the page spends installing blocks. Profile: `cc45-x64-profile.mjs`, Chromium main thread, DevTools CPU profile at 200 µs sampling, of a 3,000-iteration loop after booting to the prompt; built with function names kept (release Rust, `wasm-bindgen --keep-debug`, no `wasm-opt`). One run; the share figures are indicative, not precise.

Speeds in that run: interpreter 16.5 M instructions a second, blocks (heat 64) 10.2 M. Release builds, same loop, from the worker test: 19.3 M against 13.4 M.

Counters over the loop (54 M guest instructions):

| Counter | Value | Meaning |
|---|---|---|
| Instructions in blocks | 34.8 M (65%) | |
| Block runs | 12.76 M | **2.7 instructions per block run** |
| Memory calls | 10.0 M reads, 5.8 M writes | 0.45 per block instruction, each a call into `hx64_rd`/`hx64_wr` |
| Refused accesses | 39 K | 0.25%: the inline fast path will almost always hit |
| Compiles | 19,083 | in a loop that runs the same code over and over |
| Installs (new modules) | 3,163 | 83% of compiles matched a module already made, by its BLAKE3 label |
| Time installing | 827 ms | 18% of the run's wall time (`Module` 11%, `Instance` 1% of samples) |
| Refused compiles, room too short, fetch misses, code changed | 5,104; 65,607; 5,347; 0 | |

Self time by function, blocks on (top entries): `Cpu::run` with the inlined run loop, `run_block`, `quiet_room` and compile 19.9%; the compiled blocks themselves 12.0%; `Cpu::step_fast` 11.7%; WebAssembly `Module` compile 11.2%; `PageBlocks::run` 5.7%; `Cpu::step` 5.4%; `HashMap` hashing of the BLAKE3 label 3.5%; `hx64_rd` 2.9% and `hx64_wr` 1.9%; `memcmp` (the per-run code compare) 2.3%; `quiet_ram` 2.1%. Interpreter alone: `step_fast` 43.7%, `run` 11.8%, `step` (slow path) 9.1%, `translate_kind` 6.5%, `Fast::decode` 6.1%.

What this says, in order of size:

1. **Blocks are far too short.** 2.7 instructions per run means every block pays the dispatch (`run_block`, slot lookup, TLB check, code compare, `quiet_room`, the call, `skip_quiet`) for under three instructions of work. The compiled code is only 12% of the time. Whole-page compilation with in-function loops (phase 3) addresses the biggest cost, not inline memory.
2. **Compiling is on the critical path and repeats.** 19 K compiles in a steady loop, 18% of wall time installing modules synchronously. The 16 K direct-mapped slot table drops a compiled block whenever another address hashes to its slot, and the address then recompiles (its module is found by label, so only the Rust-side compile and hash are repeated, but 3,163 modules were still new). Compile off the run loop, and key compiled code by page, not by a direct-mapped address slot.
3. **Memory calls are real but secondary**: about 7% (`hx64_rd`, `hx64_wr`, `quiet_ram` and their share of `run`). Inline them (phase 2) after the dispatch cost is gone, or the gain will not show.
4. The interpreter spends 6% re-decoding (`Fast::decode`) and 6.5% in `translate_kind`, so its decode cache and TLB also miss in this loop; worth a look independently.

The counters themselves cost something: the install timer reads `performance.now()` through `Reflect` twice per install (about 1.4% of samples, as `__wbg_get`); the other counters are integer increments.

## What is not done

- The holospace-shell worker is not changed (that repository is another session's). The proposed change is `machine-worker-idle.diff` in the shared notes folder: use `runUntilIdle` when the emulator has it, run back to back while busy, wait only when idle, and adjust the slice budget only on full slices. It needs an emulator build with this branch pinned in `machine/base.json`.
- `apk add` and `cc` were not measured in the browser: the cc45 devcontainer has no apk repository or compiler, and the Alpine snapshot path (`X64Workspace.resume`) is on `feat/x64-named-snapshot`, not this branch. The loop is the stand-in for silent computation.
- Phase 0 profiled Chromium only.
