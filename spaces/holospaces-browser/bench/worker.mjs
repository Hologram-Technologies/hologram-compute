// Resume Alpine at root's shell and time fixed commands; post the figures.
const q = new URLSearchParams(location.search);
const pkg = q.get("pkg") ?? "pkg";
const mode = q.get("mode") ?? "interp";
const { default: init, X64Workspace } = await import(`./${pkg}/holospaces_web.js`);
const t0 = performance.now();
await init({ module_or_path: `./${pkg}/holospaces_web_bg.wasm` });
const loadMs = performance.now() - t0;
const gz = await (await fetch("./alpine.snap.gz")).arrayBuffer();
const snap = new Uint8Array(await new Response(new Blob([gz]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
const m = X64Workspace.resume(snap);
if (mode === "jit") m.enableCompiledBlocks(Number(q.get("heat") ?? 64));
const enc = new TextEncoder(), dec = new TextDecoder();
m.terminal_delta();
const commands = [
  ["loop", "i=0; while [ $i -lt 20000 ]; do i=$((i+1)); done; echo DONE$((1))"],
  ["gzip", "gzip -c /bin/busybox | wc -c; echo DONE$((2))"],
  ["sha256", "sha256sum /bin/busybox /lib/ld-musl-x86_64.so.1 >/dev/null; echo DONE$((3))"],
  ["find", "find / -xdev 2>/dev/null | wc -l; echo DONE$((4))"],
  ["loop again", "i=0; while [ $i -lt 20000 ]; do i=$((i+1)); done; echo DONE$((5))"],
];
const rows = [];
commands.splice(Number(q.get("n") ?? commands.length));
let all = 0, allMs = 0;
for (const [name, line] of commands) {
  const want = line.match(/DONE\$\(\((\d)\)\)/)[1];
  m.feed_input(enc.encode(line + "\n"));
  let out = "";
  const i0 = m.insns(), b0 = m.blockInsns(), s = performance.now();
  for (;;) {
    if (m.run(5_000_000)) throw new Error("halted");
    out += dec.decode(m.terminal_delta());
    if (out.includes("DONE" + want)) break;
    if (performance.now() - s > 600_000) throw new Error("too long: " + name);
  }
  const ms = performance.now() - s, insns = m.insns() - i0, compiled = m.blockInsns() - b0;
  all += insns; allMs += ms;
  rows.push({ name, insns, ms: Math.round(ms), mips: +(insns / ms / 1e3).toFixed(2), compiled: +(100 * compiled / Math.max(1, insns)).toFixed(1) });
}
postMessage({ loadMs: Math.round(loadMs), rows, mips: +(all / allMs / 1e3).toFixed(2) });
