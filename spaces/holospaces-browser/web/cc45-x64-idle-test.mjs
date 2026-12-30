// How the page drives the x86-64 core, measured: the slice loop the shell runs
// today against one that asks the core when the guest is idle.
//
// The same amd64 devcontainer is booted twice in one dedicated Worker. Each is
// driven by one policy, the way holospace-shell's machine-worker.mjs drives a
// machine:
//
//   today  slices of about 8 ms; after 400 ms with no output and no typing
//          they are spaced 8 ms apart, busy guest or not.
//   idle   slices follow one another while the guest is busy
//          (X64Workspace.runUntilIdle); only when the guest went idle does the
//          page wait 8 ms before the next.
//
// Each machine is typed a silent loop (it prints only when done) and the time
// from typing to its answer is measured; then the machine sits at its prompt
// for 3 s and the share of that time spent running the guest is measured. Both
// must print the same console. The times are measurements, not assertions.
//
//   BROWSER=chromium|firefox|webkit   which engine (default chromium)
//   LOOPS=n                           iterations of the shell loop (default 10000)
import http from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import * as playwright from "playwright";

const DIR = path.dirname(fileURLToPath(import.meta.url));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".mjs": "text/javascript" };
const LOOPS = Number(process.env.LOOPS || 10000);

const WORKER_PATH = "/cc45-x64-idle-worker.mjs";
const WORKER_SRC = `
const bytes = async (p) => new Uint8Array(await (await fetch(p)).arrayBuffer());
const gunzip = async (b) =>
  new Uint8Array(await new Response(new Response(b).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
const SLICE_MS = 8, QUIET_MS = 400, IDLE_GAP_MS = 8;
self.postMessage({ heartbeat: true });
self.onmessage = async (e) => {
  try {
    const { default: init, DevcontainerImage, X64Workspace } = await import("./pkg/holospaces_web.js");
    await init();
    const layer = await bytes("./cc45-x64-layer.tar.gz");
    const kernel = await gunzip(await bytes("./devcontainer-x64-kernel.gz"));
    const enc = new TextEncoder();
    const LOOP = "i=0; while [ $i -lt " + e.data.loops + " ]; do i=$((i+1)); done; echo LOOP-DONE-$i\\n";

    // One machine driven by one policy, as machine-worker.mjs drives it.
    const drive = (policy) => new Promise((resolve) => {
      const image = new DevcontainerImage();
      image.add_layer("application/vnd.oci.image.layer.v1.tar+gzip", layer);
      const ws = X64Workspace.boot_devcontainer(kernel, image.assemble_bootable(128 * 1024 * 1024));
      let budget = 250_000, busyUntil = performance.now() + QUIET_MS, console = "";
      let phase = "boot", typedAt = 0, loopMs = 0, restFrom = 0, runMs = 0, slices = 0, idleSlices = 0;
      const beat = new MessageChannel();
      beat.port1.onmessage = () => pump();
      const soon = () => beat.port2.postMessage(0);
      const pump = () => {
        const t0 = performance.now();
        let state;
        if (policy === "idle") state = ws.runUntilIdle(budget);
        else state = ws.run(budget) ? 2 : 0;
        const t1 = performance.now(), took = t1 - t0;
        if (phase === "rest") { runMs += took; slices++; if (state === 1) idleSlices++; }
        // Both policies aim slices at SLICE_MS; a slice an idle guest cut short
        // says nothing about speed, so only full ones adjust the budget.
        if (took > 0.1 && state === 0) budget =Math.max(50_000, Math.min(20_000_000, Math.round((budget * SLICE_MS) / took)));
        const text = new TextDecoder().decode(ws.terminal_delta());
        if (text) { console += text; busyUntil = t1 + QUIET_MS; }
        if (phase === "boot" && console.includes("devcontainer ready") && console.endsWith("holospace:/workspace# ")) {
          phase = "loop"; typedAt = performance.now();
          ws.feed_input(enc.encode(LOOP)); busyUntil = typedAt + QUIET_MS;
        } else if (phase === "loop" && console.includes("LOOP-DONE-" + e.data.loops)) {
          loopMs = performance.now() - typedAt;
          phase = "rest"; restFrom = performance.now();
        } else if (phase === "rest" && performance.now() - restFrom > 3000) {
          const restMs = performance.now() - restFrom;
          return resolve({ policy, loopMs, restMs, runMs, slices, idleSlices, console, insns: ws.insns() });
        }
        if (state === 2) return resolve({ policy, error: "halted", console });
        if (policy === "idle") { if (state === 1) setTimeout(pump, IDLE_GAP_MS); else soon(); }
        else if (performance.now() < busyUntil) soon();
        else setTimeout(pump, IDLE_GAP_MS);
      };
      soon();
    });
    const today = await drive("today");
    const idle = await drive("idle");
    self.postMessage({ ok: true, today, idle });
  } catch (err) {
    self.postMessage({ ok: false, error: String(err && err.stack ? err.stack : err) });
  }
};
`;

const cc45 = path.join(path.resolve(DIR, "../../.."), "vv/artifacts/cc45");
const server = http.createServer(async (req, res) => {
  const rel = req.url.split("?")[0];
  try {
    if (rel === WORKER_PATH) return res.writeHead(200, { "content-type": "text/javascript" }).end(WORKER_SRC);
    if (rel === "/harness.html") return res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><title>idle</title>ready");
    if (rel === "/devcontainer-x64-kernel.gz") return res.writeHead(200).end(await readFile(path.join(cc45, "linux/vmlinux.gz")));
    if (rel === "/cc45-x64-layer.tar.gz") return res.writeHead(200).end(await readFile(path.join(cc45, "rootfs/layer.tar.gz")));
    const body = await readFile(path.join(DIR, rel));
    res.writeHead(200, { "content-type": TYPES[path.extname(rel)] || "application/octet-stream" }).end(body);
  } catch {
    res.writeHead(404).end("not found");
  }
});

let failed = false;
const check = (c, m) => (c ? console.log("  ✓", m) : ((failed = true), console.error("CC45-X64-IDLE-TEST: FAIL —", m)));

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const engine = process.env.BROWSER || "chromium";
const browser = await playwright[engine].launch(process.env.BROWSER_PATH ? { executablePath: process.env.BROWSER_PATH } : {});
const page = await (await browser.newContext()).newPage();
page.on("pageerror", (e) => ((failed = true), console.error("CC45-X64-IDLE-TEST: pageerror —", e.message)));

try {
  await page.goto(`http://127.0.0.1:${server.address().port}/harness.html`);
  const r = await page.evaluate(
    async ([workerPath, loops]) => {
      const w = new Worker(workerPath, { type: "module" });
      const result = await new Promise((resolve) => {
        let alive = false;
        w.onmessage = (e) => (e.data && e.data.heartbeat ? (alive = true) : resolve(e.data));
        w.onerror = (e) => { if (!alive) resolve({ ok: false, error: "worker load error: " + (e.message || "?") }); };
        w.postMessage({ loops });
      });
      w.terminate();
      return result;
    },
    [WORKER_PATH, LOOPS],
  );
  if (!r.ok) {
    failed = true;
    console.error("CC45-X64-IDLE-TEST: worker failed —", r.error);
  } else {
    console.log(`${engine}, loop of ${LOOPS}`);
    for (const p of [r.today, r.idle]) {
      if (p.error) { failed = true; console.error(`  ${p.policy}: ${p.error}`); continue; }
      console.log(
        `  ${p.policy.padEnd(5)}: loop answered in ${(p.loopMs / 1000).toFixed(2)} s; at rest, ran the guest ` +
          `${((100 * p.runMs) / p.restMs).toFixed(1)}% of ${(p.restMs / 1000).toFixed(1)} s in ${p.slices} slices` +
          (p.policy === "idle" ? ` (${p.idleSlices} ended idle)` : ""),
      );
    }
    check(!r.today.error && !r.idle.error, "both machines answered the loop and rested");
    const strip = (c) => c.replace(/\r/g, "");
    const [a, b] = [strip(r.today.console), strip(r.idle.console)];
    let at = 0;
    while (at < a.length && a[at] === b[at]) at++;
    if (a !== b) console.log("  first difference at", at, "of", a.length, b.length, "\n  today:", JSON.stringify(a.slice(Math.max(0, at - 200), at + 200)), "\n  idle :", JSON.stringify(b.slice(Math.max(0, at - 200), at + 200)));
    check(a === b, "with the same console, byte for byte");
  }
} finally {
  await browser.close();
  server.close();
}
if (failed) process.exit(1);
console.log("CC45-X64-IDLE-TEST: PASS");
