// A static server for the bench: this folder, plus pkg folders named on the command line (name=dir).
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { join, extname } from "node:path";
const here = new URL(".", import.meta.url).pathname.replace(/^\/(\w:)/, "$1");
const mounts = Object.fromEntries(process.argv.slice(3).map((a) => a.split("=")));
const types = { ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".html": "text/html", ".gz": "application/octet-stream" };
createServer(async (req, res) => {
  if (req.method === "POST") {
    let body = ""; for await (const c of req) body += c;
    console.log("RESULT " + body); res.writeHead(204); res.end(); return;
  }
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname).slice(1);
  const [head, ...rest] = path.split("/");
  const file = mounts[head] ? join(mounts[head], ...rest) : join(here, path);
  try { const body = await readFile(file); res.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream", "cache-control": "no-store" }); res.end(body); }
  catch { res.writeHead(404); res.end(); }
}).listen(Number(process.argv[2]), "127.0.0.1");
