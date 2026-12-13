// Run web/ in Chromium, Firefox and WebKit, interpreter then compiler, one browser at a time.
import http from "node:http";
import { createReadStream, statSync } from "node:fs";
import { execSync } from "node:child_process";
import { join, extname, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
const pw = await import(pathToFileURL(join(execSync("npm root -g", { encoding: "utf8" }).trim(), "playwright", "index.mjs")).href);
const root = resolve(".");
const types = { ".html": "text/html", ".mjs": "text/javascript", ".wasm": "application/wasm" };
const server = http.createServer((req, res) => {
  const path = resolve(root, "." + decodeURIComponent(req.url.split("?")[0]));
  try {
    if (!path.startsWith(root + sep)) throw new Error("outside");
    const size = statSync(path).size;
    res.writeHead(200, { "content-type": types[extname(path)] ?? "application/octet-stream", "content-length": size });
    createReadStream(path).pipe(res);
  } catch { res.writeHead(404).end(); }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const base = `http://127.0.0.1:${server.address().port}/web/index.html`;
const wasm = process.argv[2] ?? "spike.wasm";
for (const name of (process.env.BROWSERS ?? "chromium,firefox,webkit").split(",")) {
  for (const jit of [0, 1]) {
    const browser = await pw[name].launch();
    try {
      const page = await browser.newPage();
      page.on("pageerror", (e) => console.log(name, "pageerror", e.message));
      await page.goto(`${base}?wasm=${wasm}&jit=${jit}`);
      await page.waitForFunction(() => window.result !== undefined, null, { timeout: 420_000, polling: 1000 });
      console.log(name, jit ? "compiler   " : "interpreter", JSON.stringify(await page.evaluate(() => window.result)));
    } catch (e) { console.log(name, jit, "FAILED", String(e).slice(0, 300)); }
    await browser.close();
  }
}
server.close();
