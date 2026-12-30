// The same run as run.mjs, in a browser worker: boot the pinned Linux, then a shell loop.
const q = new URLSearchParams(self.location.search);
const useJit = q.get("jit") === "1";
const PIN = "4fe0a9da3fdb853587aa5bf066729590e016cdbe51248121ae90266a9397d166";
const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
try {
  let x;
  let modules = 0, compileMs = 0;
  const imports = { env: {
    jit_grow: (n) => x.__indirect_function_table.grow(n),
    jit_install: (ptr, len, slot, count) => {
      const t = performance.now();
      const bytes = new Uint8Array(x.memory.buffer, ptr, len).slice();
      const made = new WebAssembly.Instance(new WebAssembly.Module(bytes), { e: { l: x.jit_ld, s: x.jit_st, m: x.memory } }).exports;
      const table = x.__indirect_function_table;
      for (let k = 0; k < count; k++) table.set(slot + k, made[String(k).padStart(2, "0")]);
      modules++; compileMs += performance.now() - t;
    },
  } };
  const get = async (p) => new Uint8Array(await (await fetch(p)).arrayBuffer());
  const { instance } = await WebAssembly.instantiate(await get("../" + q.get("wasm")), imports);
  x = instance.exports;
  const put = (bytes) => { const p = x.alloc(bytes.length) >>> 0; new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes); return p; };
  let kernel = await get("../data/kernel.bin"), rootfs = await get("../data/rootfs.img");
  const kp = put(kernel), rp = put(rootfs);
  const [kn, rn] = [kernel.length, rootfs.length];
  kernel = rootfs = null;
  x.boot(kp, kn, rp, rn);
  if (useJit) x.enable_jit();
  const sha = async () => { const p = x.snapshot() >>> 0, n = x.snapshot_len() >>> 0; return hex(await crypto.subtle.digest("SHA-256", new Uint8Array(x.memory.buffer, p, n))); };
  const CH = 2_000_000;
  const t0 = performance.now();
  let chunks = 0, r = 0;
  while ((r = x.chunk(CH)) === 0 && chunks < 400) chunks++;
  chunks++;
  const s = (performance.now() - t0) / 1000;
  const bootSha = await sha();
  const regionsAtBoot = useJit ? x.jit_stat(0) : 0;
  const line = new TextEncoder().encode("i=0; while [ $i -lt 20000 ]; do i=$((i+1)); done; echo fin$((40+2))" + String.fromCharCode(10));
  x.feed(put(line), line.length);
  const tail = () => new TextDecoder("latin1").decode(new Uint8Array(x.memory.buffer, x.tail_ptr() >>> 0, x.tail_len()).slice());
  const t1 = performance.now();
  let loopChunks = 0;
  while (!tail().includes("fin42") && loopChunks < 20000) { x.chunk(500_000); loopChunks++; }
  const ls = (performance.now() - t1) / 1000;
  const loopSha = await sha();
  self.postMessage({
    jit: useJit,
    boot: { instructions: chunks * CH, seconds: +s.toFixed(2), mips: +(chunks * CH / s / 1e6).toFixed(1), pinned: bootSha === PIN, regions: regionsAtBoot },
    loop: { instructions: loopChunks * 500_000, seconds: +ls.toFixed(2), mips: +(loopChunks * 0.5 / ls).toFixed(1), sha: loopSha.slice(0, 16) },
    modules, compileMs: Math.round(compileMs),
  });
} catch (e) { self.postMessage({ error: String(e && e.stack || e) }); }
