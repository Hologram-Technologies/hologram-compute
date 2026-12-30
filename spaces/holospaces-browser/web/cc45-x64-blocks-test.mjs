// The x86-64 compiler tier in a real browser.
//
// The same amd64 devcontainer is booted twice in one dedicated Worker: once on
// the interpreter alone, once with compiled blocks (`X64Workspace.
// enableCompiledBlocks`). Both then run the same shell loop. The compiler tier
// is an optimisation and nothing more, so the two machines must print the same
// console after the same number of instructions; that is what this asserts.
// The times it prints are measurements, not assertions.
//
//   BROWSER=chromium|firefox|webkit   which engine (default chromium)
//   BROWSER_PATH=…                    an executable to launch instead of the bundled one
//   HEAT=n                            how often code is reached before it is compiled
import http from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import * as playwright from "playwright";

const DIR = path.dirname(fileURLToPath(import.meta.url));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".mjs": "text/javascript" };
const HEAT = Number(process.env.HEAT || 64);

const WORKER_PATH = "/cc45-x64-blocks-worker.mjs";
const WORKER_SRC = `
const bytes = async (p) => new Uint8Array(await (await fetch(p)).arrayBuffer());
const gunzip = async (b) =>
  new Uint8Array(await new Response(new Response(b).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
self.postMessage({ heartbeat: true });
self.onmessage = async (e) => {
  try {
    const { default: init, DevcontainerImage, X64Workspace } = await import("./pkg/holospaces_web.js");
    await init();
    const layer = await bytes("./cc45-x64-layer.tar.gz");
    const kernel = await gunzip(await bytes("./devcontainer-x64-kernel.gz"));
    const STEP = 8_000_000;
    const LOOP = "i=0; while [ $i -lt 30000 ]; do i=$((i+1)); done; echo LOOP-DONE-$i\\n";

    const once = (heat) => {
      const image = new DevcontainerImage();
      image.add_layer("application/vnd.oci.image.layer.v1.tar+gzip", layer);
      const ws = X64Workspace.boot_devcontainer(kernel, image.assemble_bootable(128 * 1024 * 1024));
      if (heat > 0) ws.enableCompiledBlocks(heat);
      const until = (marker) => {
        const from = performance.now(), insns = ws.insns(), inBlocks = ws.blockInsns();
        let seen = false;
        for (let i = 0; i < 600 && !seen; i++) {
          if (ws.run(STEP)) break;
          seen = ws.terminal().includes(marker);
        }
        return { seen, ms: performance.now() - from, insns: ws.insns() - insns, inBlocks: ws.blockInsns() - inBlocks };
      };
      const boot = until("holospace devcontainer ready");
      ws.feed_input(new TextEncoder().encode(LOOP));
      const loop = until("LOOP-DONE-30000");
      return { boot, loop, console: ws.terminal(), insns: ws.insns() };
    };
    const plain = once(0);
    const blocks = once(e.data.heat);
    self.postMessage({ ok: true, plain, blocks });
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
    if (rel === "/harness.html") return res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><title>blocks</title>ready");
    if (rel === "/devcontainer-x64-kernel.gz") return res.writeHead(200).end(await readFile(path.join(cc45, "linux/vmlinux.gz")));
    if (rel === "/cc45-x64-layer.tar.gz") return res.writeHead(200).end(await readFile(path.join(cc45, "rootfs/layer.tar.gz")));
    res.writeHead(200, { "content-type": TYPES[path.extname(rel)] || "application/octet-stream" }).end(await readFile(path.join(DIR, rel)));
  } catch {
    res.writeHead(404).end("not found");
  }
});

let failed = false;
const check = (c, m) => (c ? console.log("  ✓", m) : ((failed = true), console.error("CC45-X64-BLOCKS-TEST: FAIL —", m)));

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const engine = process.env.BROWSER || "chromium";
const browser = await playwright[engine].launch(process.env.BROWSER_PATH ? { executablePath: process.env.BROWSER_PATH } : {});
const page = await (await browser.newContext()).newPage();
page.on("pageerror", (e) => ((failed = true), console.error("CC45-X64-BLOCKS-TEST: pageerror —", e.message)));

try {
  await page.goto(`http://127.0.0.1:${server.address().port}/harness.html`);
  const r = await page.evaluate(
    async ([workerPath, heat]) => {
      const w = new Worker(workerPath, { type: "module" });
      const result = await new Promise((resolve) => {
        let alive = false;
        w.onmessage = (e) => (e.data && e.data.heartbeat ? (alive = true) : resolve(e.data));
        w.onerror = (e) => { if (!alive) resolve({ ok: false, error: "worker load error: " + (e.message || "?") }); };
        w.postMessage({ heat });
      });
      w.terminate();
      return result;
    },
    [WORKER_PATH, HEAT],
  );
  if (!r.ok) {
    failed = true;
    console.error("CC45-X64-BLOCKS-TEST: worker failed —", r.error);
  } else {
    const rate = (p) => `${(p.insns / p.ms / 1000).toFixed(1)} million a second`;
    const line = (name, p) =>
      console.log(`  ${name}: ${(p.ms / 1000).toFixed(2)} s, ${p.insns} instructions, ${rate(p)}, ${((100 * p.inBlocks) / p.insns).toFixed(0)}% in blocks`);
    console.log(`${engine}, heat ${HEAT}`);
    line("boot, interpreter", r.plain.boot);
    line("boot, blocks     ", r.blocks.boot);
    line("loop, interpreter", r.plain.loop);
    line("loop, blocks     ", r.blocks.loop);
    check(r.plain.boot.seen && r.plain.loop.seen, "the interpreter booted the devcontainer and ran the loop");
    check(r.blocks.boot.seen && r.blocks.loop.seen, "so did the machine with compiled blocks");
    check(r.blocks.loop.inBlocks > 0, "and compiled blocks did run in it");
    check(r.blocks.insns === r.plain.insns, `after the same number of instructions (${r.plain.insns})`);
    check(r.blocks.console === r.plain.console, "with the same console, byte for byte");
  }
} finally {
  await browser.close();
  server.close();
}
if (failed) process.exit(1);
console.log("CC45-X64-BLOCKS-TEST: PASS");
