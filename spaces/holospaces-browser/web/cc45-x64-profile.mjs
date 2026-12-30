// Where the x86-64 core's time goes in Chromium, with and without compiled
// blocks: a CPU profile of the shell loop, summed by function, plus the
// compiler tier's own counters (X64Workspace.blockStats). Measures only.
//
// Runs on the page's main thread so the DevTools protocol can profile it. Use a
// build that keeps function names (wasm-pack build --profiling) in PKG for
// readable frames; a release build profiles too, with numbered frames.
//
//   PKG=pkg-prof     the folder of the wasm-pack build (default pkg)
//   HEAT=n           how often code is reached before it is compiled (default 64)
//   LOOPS=n          iterations of the shell loop (default 10000)
//   TOP=n            functions to print (default 25)
import http from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import * as playwright from "playwright";

const DIR = path.dirname(fileURLToPath(import.meta.url));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".mjs": "text/javascript" };
const PKG = process.env.PKG || "pkg";
const HEAT = Number(process.env.HEAT || 64);
const LOOPS = Number(process.env.LOOPS || 10000);
const TOP = Number(process.env.TOP || 25);

const cc45 = path.join(path.resolve(DIR, "../../.."), "vv/artifacts/cc45");
const server = http.createServer(async (req, res) => {
  const rel = req.url.split("?")[0];
  try {
    if (rel === "/harness.html") return res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><title>profile</title>ready");
    if (rel === "/devcontainer-x64-kernel.gz") return res.writeHead(200).end(await readFile(path.join(cc45, "linux/vmlinux.gz")));
    if (rel === "/cc45-x64-layer.tar.gz") return res.writeHead(200).end(await readFile(path.join(cc45, "rootfs/layer.tar.gz")));
    const file = rel.startsWith("/pkg/") ? path.join(DIR, PKG, rel.slice(5)) : path.join(DIR, rel);
    const body = await readFile(file);
    res.writeHead(200, { "content-type": TYPES[path.extname(rel)] || "application/octet-stream" }).end(body);
  } catch {
    res.writeHead(404).end("not found");
  }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const browser = await playwright.chromium.launch();
const page = await (await browser.newContext()).newPage();
const cdp = await page.context().newCDPSession(page);
await page.goto(`http://127.0.0.1:${server.address().port}/harness.html`);
await page.evaluate(async () => {
  const bytes = async (p) => new Uint8Array(await (await fetch(p)).arrayBuffer());
  const gunzip = async (b) =>
    new Uint8Array(await new Response(new Response(b).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  const m = await import("/pkg/holospaces_web.js");
  await m.default();
  window.m = m;
  window.layer = await bytes("/cc45-x64-layer.tar.gz");
  window.kernel = await gunzip(await bytes("/devcontainer-x64-kernel.gz"));
});

// Boot to the prompt unprofiled; then profile only the loop.
const prepare = (heat) =>
  page.evaluate((heat) => {
    const image = new m.DevcontainerImage();
    image.add_layer("application/vnd.oci.image.layer.v1.tar+gzip", layer);
    window.ws = m.X64Workspace.boot_devcontainer(kernel, image.assemble_bootable(128 * 1024 * 1024));
    if (heat > 0) ws.enableCompiledBlocks(heat);
    for (let i = 0; i < 600 && !ws.terminal().includes("holospace devcontainer ready"); i++) ws.run(8_000_000);
  }, heat);
const loop = (loops) =>
  page.evaluate((loops) => {
    const stats = () => (ws.blockStats ? JSON.parse(ws.blockStats()) : null);
    if (ws.setBlockCensus) ws.setBlockCensus(true);
    const s0 = stats();
    const t0 = performance.now(), n0 = ws.insns();
    ws.feed_input(new TextEncoder().encode(`i=0; while [ $i -lt ${loops} ]; do i=$((i+1)); done; echo LOOP-DONE-$i\n`));
    for (let i = 0; i < 2000 && !ws.terminal().includes("LOOP-DONE-" + loops); i++) ws.run(2_000_000);
    const ms = performance.now() - t0, s1 = stats();
    const diff = s1 && Object.fromEntries(Object.keys(s1).map((k) => [k, +(s1[k] - s0[k]).toFixed(3)]));
    const census = ws.blockCensus ? JSON.parse(ws.blockCensus()) : [];
    if (ws.setBlockCensus) ws.setBlockCensus(false);
    return { ms, insns: ws.insns() - n0, stats: diff, census };
  }, loops);

const summarise = (profile) => {
  const self = new Map();
  const byId = new Map(profile.nodes.map((n) => [n.id, n]));
  const dt = profile.timeDeltas;
  const counts = new Map();
  profile.samples.forEach((id, i) => counts.set(id, (counts.get(id) || 0) + (dt[i] || 0)));
  let total = 0;
  for (const [id, us] of counts) {
    const n = byId.get(id);
    const name = n.callFrame.functionName || `(${n.callFrame.url.split("/").pop() || "?"})`;
    self.set(name, (self.get(name) || 0) + us);
    total += us;
  }
  return [...self.entries()].sort((a, b) => b[1] - a[1]).slice(0, TOP).map(([name, us]) => `    ${((100 * us) / total).toFixed(1).padStart(5)}%  ${name}`);
};

for (const heat of [0, HEAT]) {
  await prepare(heat);
  await cdp.send("Profiler.enable");
  await cdp.send("Profiler.setSamplingInterval", { interval: 200 });
  await cdp.send("Profiler.start");
  const r = await loop(LOOPS);
  const { profile } = await cdp.send("Profiler.stop");
  console.log(`${heat ? `blocks, heat ${heat}` : "interpreter"}: ${(r.ms / 1000).toFixed(2)} s, ${r.insns} instructions, ${(r.insns / r.ms / 1000).toFixed(1)} million a second`);
  if (heat && r.stats) console.log("  counters:", JSON.stringify(r.stats));
  if (heat && r.census.length) {
    const total = r.census.reduce((t, [, , n]) => t + n, 0);
    const why = ["not decoded by the fast path", "decoded, not covered by blocks", "covered, no block ran"];
    const hex = (op) => (op & 0x8000 ? "fs/gs " : "") + ((op & 0x7fff) > 0xff ? "0f " + ((op & 0xff).toString(16).padStart(2, "0")) : (op & 0xff).toString(16).padStart(2, "0"));
    const byWhy = [0, 1, 2].map((w) => r.census.filter(([x]) => x === w).reduce((t, [, , n]) => t + n, 0));
    console.log(`  outside blocks in quiet stretches: ${total} instructions; ` + byWhy.map((n, w) => `${why[w]} ${((100 * n) / total).toFixed(1)}%`).join(", "));
    for (const [w, op, n] of r.census.slice(0, 25)) console.log(`    ${((100 * n) / total).toFixed(1).padStart(5)}%  ${hex(op).padEnd(10)} ${why[w]}`);
  }
  console.log("  self time by function:");
  console.log(summarise(profile).join("\n"));
}
await browser.close();
server.close();
