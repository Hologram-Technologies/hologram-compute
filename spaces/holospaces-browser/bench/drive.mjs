// One bench run in a browser Playwright drives: node drive.mjs <port> <chromium|firefox|webkit> <interp|jit>.
// N commands (default all). Prints one JSON line.
import { execSync } from "node:child_process";
import { pathToFileURL } from "node:url";
import { join } from "node:path";
const pw = await import(pathToFileURL(join(execSync("npm root -g", { encoding: "utf8" }).trim(), "playwright", "index.mjs")).href);
const [, , port, name, mode] = process.argv;
const browser = await pw[name].launch();
try {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${port}/bench.html?mode=${mode}&n=${process.env.N ?? 5}`);
  await page.waitForFunction(() => window.__result, null, { timeout: 3_600_000, polling: 1000 });
  const r = await page.evaluate(() => window.__result);
  console.log(JSON.stringify({ browser: `${name} (Playwright ${browser.version()})`, mode, ...r }));
} finally { await browser.close(); }
