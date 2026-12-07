// Boot the pinned Linux on the harness build and report speed and the snapshot's SHA-256.
// The pinned snapshot (holospace-shell machine/base.json) is the oracle: same bytes or the change is wrong.
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
const PIN = "4fe0a9da3fdb853587aa5bf066729590e016cdbe51248121ae90266a9397d166";
const wasmPath = (process.argv[2]?.endsWith(".wasm") ? process.argv[2] : null) ?? "target/wasm32-unknown-unknown/release/jitspike.wasm";
let x;
let modules = 0, moduleBytes = 0, compileMs = 0;
const imports = { env: {
  jit_grow: (n) => x.__indirect_function_table.grow(n),
  jit_install: (ptr, len, slot, count) => { const t = performance.now(); const bytes = new Uint8Array(x.memory.buffer, ptr, len).slice(); const made = new WebAssembly.Instance(new WebAssembly.Module(bytes), { e: { l: x.jit_ld, s: x.jit_st, m: x.memory } }).exports; const table = x.__indirect_function_table; for (let k = 0; k < count; k++) table.set(slot + k, made[String(k).padStart(2, "0")]); modules++; moduleBytes += len; compileMs += performance.now() - t; },
} };
const useJit = process.argv.includes("--jit");
const { instance } = await WebAssembly.instantiate(await readFile(wasmPath), imports);
x = instance.exports;
const put = (bytes) => { const p = x.alloc(bytes.length); new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes); return p; };
const kernel = await readFile("data/kernel.bin");
const rootfs = await readFile("data/rootfs.img");
const kp = put(kernel), rp = put(rootfs);
x.boot(kp, kernel.length, rp, rootfs.length);
if (useJit) x.enable_jit();
const CH = 2_000_000;
const t0 = performance.now(); const c0 = process.cpuUsage().user;
let chunks = 0, r = 0;
while ((r = x.chunk(CH)) === 0 && chunks < 400) chunks++;
chunks++;
const s = (performance.now() - t0) / 1000; const cpuBoot = (process.cpuUsage().user - c0) / 1e6;
const p = x.snapshot(), n = x.snapshot_len();
const sha = createHash("sha256").update(new Uint8Array(x.memory.buffer, p, n)).digest("hex");
const bootJit = useJit ? [0, 1, 2, 3].map((i) => x.jit_stat(i)) : null;
// A hot workload after boot: a shell loop. Chunks of 500,000 instructions until its last word is printed.
const line = new TextEncoder().encode("i=0; while [ $i -lt 20000 ]; do i=$((i+1)); done; echo fin$((40+2))" + String.fromCharCode(10));
x.feed(put(line), line.length);
const t1 = performance.now(); const c1 = process.cpuUsage().user;
let loopChunks = 0;
const tail = () => Buffer.from(new Uint8Array(x.memory.buffer, x.tail_ptr() >>> 0, x.tail_len())).toString("latin1");
while (!tail().includes("fin42") && loopChunks < 20000) { x.chunk(500_000); loopChunks++; }
const ls = (performance.now() - t1) / 1000; const cpuLoop = (process.cpuUsage().user - c1) / 1e6;
const p2 = x.snapshot() >>> 0, n2 = x.snapshot_len() >>> 0;
const sha2 = createHash("sha256").update(new Uint8Array(x.memory.buffer, p2, n2)).digest("hex");
const loop = { cpuMips: +(loopChunks * 0.5 / cpuLoop).toFixed(1), instructions: loopChunks * 500_000, seconds: +ls.toFixed(2), mips: +(loopChunks * 0.5 / ls).toFixed(1), shaAfter: sha2.slice(0, 16) };
if (useJit) loop.inBlocks = +((x.jit_stat(2) - bootJit[2]) / loop.instructions).toFixed(3), loop.entries = x.jit_stat(1) - bootJit[1], loop.blocks = x.jit_stat(0) - bootJit[0];
console.log(JSON.stringify({ boot: { cpuMips: +(chunks * CH / cpuBoot / 1e6).toFixed(1), instructions: chunks * CH, seconds: +s.toFixed(2), mips: +(chunks * CH / s / 1e6).toFixed(1), pinned: sha === PIN, blocks: bootJit?.[0], entries: bootJit?.[1], inBlocks: bootJit ? +(bootJit[2] / (chunks * CH)).toFixed(3) : null, modules, compileMs: Math.round(compileMs) }, loop }));
