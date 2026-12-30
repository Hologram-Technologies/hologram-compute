// An amd64 (x86-64) devcontainer is SUSPENDED and RESUMED in the browser.
//
// The x86-64 analogue of the CC-31 resume witness, on the shipped X64Workspace.
// One dedicated Worker boots the bundled amd64 layer to its shell, leaves state
// in the guest (a file in its RAM-backed /tmp and one in the 9p workspace), and
// suspends: `X64Workspace.suspend()` gives the machine as bytes. A SECOND,
// brand-new Worker — a fresh wasm instance that never booted anything — takes
// only those bytes, `X64Workspace.resume()`s them, and types a command. The
// guest must answer with the state the first worker left.
//
// It also prints what it measured: the cold boot, the suspend, the snapshot's
// size raw and gzipped, the resume, and the time from resume to the guest's
// first answer. Those are measurements on the machine that ran this, not
// assertions. `BROWSER=firefox|webkit` runs it in another engine, and
// `BROWSER_PATH` names a browser executable to use.
import http from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import * as playwright from "playwright";

const DIR = path.dirname(fileURLToPath(import.meta.url));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".mjs": "text/javascript", ".gz": "application/gzip" };
const ENGINE = process.env.BROWSER || "chromium";

const WORKER_PATH = "/cc45-x64-resume-worker.mjs";
const WORKER_SRC = `
const bytes = async (p) => new Uint8Array(await (await fetch(p)).arrayBuffer());
const pipe = async (b, s) => new Uint8Array(await new Response(new Response(b).body.pipeThrough(s)).arrayBuffer());
const enc = (s) => new TextEncoder().encode(s);

// Run until the terminal shows \`marker\`; the number of 8M-instruction slices it
// took, or -1 if the guest stopped or the budget ran out first.
const until = (ws, marker, slices) => {
  for (let i = 0; i < slices; i++) {
    const halted = ws.run(8_000_000);
    if (ws.terminal().includes(marker)) return i + 1;
    if (halted) return -1;
  }
  return -1;
};

self.postMessage({ heartbeat: true });
self.onmessage = async (e) => {
  try {
    const t0 = performance.now();
    const { default: init, DevcontainerImage, X64Workspace } = await import("./pkg/holospaces_web.js");
    await init();
    const loaded = performance.now() - t0;

    if (e.data.phase === "boot") {
      const layer = await bytes("./cc45-x64-layer.tar.gz");
      const kernel = await pipe(await bytes("./devcontainer-x64-kernel.gz"), new DecompressionStream("gzip"));
      const img = new DevcontainerImage();
      img.add_layer("application/vnd.oci.image.layer.v1.tar+gzip", layer);
      const rootfs = img.assemble_bootable(128 * 1024 * 1024);

      const t1 = performance.now();
      const ws = X64Workspace.boot_devcontainer(kernel, rootfs);
      const bootSlices = until(ws, "holospace devcontainer ready", 400);
      const coldBoot = performance.now() - t1;

      ws.ws_write("note.txt", enc("WORKSPACE-NOTE-SURVIVED\\n"));
      ws.feed_input(enc("echo RAM-STATE-$((6*7)) > /tmp/state; cat /tmp/state\\n"));
      const stateSlices = until(ws, "RAM-STATE-42", 200);

      const t2 = performance.now();
      const snapshot = ws.suspend();
      const suspend = performance.now() - t2;
      const gz = await pipe(snapshot, new CompressionStream("gzip"));
      self.postMessage(
        { ok: true, loaded, bootSlices, stateSlices, coldBoot, suspend, bytes: snapshot.length, gzBytes: gz.length, snapshot: snapshot.buffer },
        [snapshot.buffer],
      );
    } else {
      const snapshot = new Uint8Array(e.data.snapshot);
      const t1 = performance.now();
      const ws = X64Workspace.resume(snapshot);
      const resume = performance.now() - t1;
      const before = ws.terminal();
      ws.feed_input(enc("cat /tmp/state /workspace/note.txt; echo ANSWER-$((6*7))\\n"));
      const t2 = performance.now();
      const answerSlices = until(ws, "ANSWER-42", 200);
      const answer = performance.now() - t2;
      const term = ws.terminal();
      const after = term.slice(before.length);

      // A snapshot that is not one is refused, not run.
      let refused = false;
      try { X64Workspace.resume(snapshot.slice(0, snapshot.length - 1)); } catch { refused = true; }

      self.postMessage({
        ok: true, loaded, resume, answer, answerSlices, refused,
        keptConsole: before.includes("holospace devcontainer ready") && before.includes("RAM-STATE-42"),
        ramState: after.includes("RAM-STATE-42"),
        workspace: after.includes("WORKSPACE-NOTE-SURVIVED"),
        tail: term.slice(-600),
      });
    }
  } catch (err) {
    self.postMessage({ ok: false, error: String(err && err.stack ? err.stack : err) });
  }
};
`;

const ROOT = path.resolve(DIR, "../../..");
const cc45 = path.join(ROOT, "vv/artifacts/cc45");
const server = http.createServer(async (req, res) => {
  const rel = req.url.split("?")[0];
  try {
    if (rel === WORKER_PATH) { res.writeHead(200, { "content-type": "text/javascript" }); res.end(WORKER_SRC); return; }
    if (rel === "/harness.html") { res.writeHead(200, { "content-type": "text/html" }); res.end("<!doctype html><title>x64 resume harness</title>ready"); return; }
    if (rel === "/devcontainer-x64-kernel.gz") { res.writeHead(200, { "content-type": "application/gzip" }); res.end(await readFile(path.join(cc45, "linux/vmlinux.gz"))); return; }
    if (rel === "/cc45-x64-layer.tar.gz") { res.writeHead(200, { "content-type": "application/gzip" }); res.end(await readFile(path.join(cc45, "rootfs/layer.tar.gz"))); return; }
    const body = await readFile(path.join(DIR, rel));
    res.writeHead(200, { "content-type": TYPES[path.extname(rel)] || "application/octet-stream" });
    res.end(body);
  } catch { res.writeHead(404).end("not found"); }
});

let failed = false;
const check = (c, m) => (c ? console.log("  ✓", m) : ((failed = true), console.error("CC45-X64-RESUME-TEST: FAIL —", m)));
const ms = (n) => `${Math.round(n)} ms`;
const mb = (n) => `${(n / 1024 / 1024).toFixed(1)} MB`;

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;
// BROWSER_PATH runs a browser already on the machine instead of Playwright's own.
const browser = await playwright[ENGINE].launch(
  process.env.BROWSER_PATH ? { executablePath: process.env.BROWSER_PATH } : {},
);
const page = await (await browser.newContext()).newPage();
page.setDefaultTimeout(0);
page.on("pageerror", (e) => ((failed = true), console.error("CC45-X64-RESUME-TEST: pageerror —", e.message)));

// One phase in one brand-new Worker; the snapshot crosses between them as bytes.
const phase = (data) =>
  page.evaluate(async ([workerPath, data]) => {
    const w = new Worker(workerPath, { type: "module" });
    const result = await new Promise((resolve) => {
      let alive = false;
      w.onmessage = (e) => { if (e.data && e.data.heartbeat) { alive = true; return; } resolve(e.data); };
      w.onerror = (e) => { if (!alive) resolve({ ok: false, error: "worker load error: " + (e.message || "?") }); };
      w.postMessage(data, data.snapshot ? [data.snapshot] : []);
    });
    w.terminate();
    if (result.snapshot) { window.__snapshot = result.snapshot; delete result.snapshot; }
    return result;
  }, [WORKER_PATH, data]);

try {
  await page.goto(`http://127.0.0.1:${port}/harness.html`);
  const a = await phase({ phase: "boot" });
  if (!a.ok) throw new Error("boot worker failed: " + a.error);
  check(a.bootSlices > 0, "the amd64 devcontainer booted to its shell");
  check(a.stateSlices > 0, "the guest wrote state into its RAM-backed /tmp");
  check(a.bytes > 0, `suspended to ${mb(a.bytes)} (${mb(a.gzBytes)} gzipped)`);

  const b = await page.evaluate(async (workerPath) => {
    const w = new Worker(workerPath, { type: "module" });
    const snapshot = window.__snapshot;
    const result = await new Promise((resolve) => {
      let alive = false;
      w.onmessage = (e) => { if (e.data && e.data.heartbeat) { alive = true; return; } resolve(e.data); };
      w.onerror = (e) => { if (!alive) resolve({ ok: false, error: "worker load error: " + (e.message || "?") }); };
      w.postMessage({ phase: "resume", snapshot }, [snapshot]);
    });
    w.terminate();
    return result;
  }, WORKER_PATH);
  if (!b.ok) throw new Error("resume worker failed: " + b.error);
  check(b.keptConsole, "a fresh worker resumed the machine with its console as it was");
  check(b.answerSlices > 0, "the resumed guest answered a command");
  check(b.ramState, "the file the first worker left in the guest's RAM is still there");
  check(b.workspace, "the workspace file is still there, read by the guest over 9p");
  check(b.refused, "a snapshot cut short is refused, not run");
  if (!b.ramState || !b.workspace) console.error("  console tail:\n" + b.tail);

  console.log(`  measured in ${ENGINE}, one machine:`);
  console.log(`    cold boot to shell     ${ms(a.coldBoot)}  (${a.bootSlices} slices of 8M instructions)`);
  console.log(`    suspend                ${ms(a.suspend)}  -> ${mb(a.bytes)} raw, ${mb(a.gzBytes)} gzipped`);
  console.log(`    resume                 ${ms(b.resume)}`);
  console.log(`    resume to first answer ${ms(b.resume + b.answer)}  (${b.answerSlices} slices)`);
  console.log(`    wasm module load       ${ms(a.loaded)} cold, ${ms(b.loaded)} second worker`);
  console.log(failed ? "CC45-X64-RESUME-TEST: FAILED" : "CC45-X64-RESUME-TEST: PASS (an amd64 devcontainer suspended and resumed in the browser)");
} catch (e) {
  failed = true;
  console.error("CC45-X64-RESUME-TEST: FAILED —", e.message);
} finally {
  await browser.close();
  server.close();
}
process.exit(failed ? 1 : 0);
