// The router's content role (background.js serveContent), driven hermetically: `fetch` is stubbed and records what it
// was asked, and a fake "holospaces-content" port carries the page's messages. Witnessed: the second protocol (a whole
// request in, head + streamed base64 body out), abort, the first protocol unchanged for older pages, no fetch for a host
// of the visitor's own network or a redirect into one, and credentials "omit" on every fetch the extension makes.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const dir = path.dirname(fileURLToPath(import.meta.url));
let failed = false;
const check = (ok, msg) => { console.log((ok ? "  ✓ " : "  ✗ ") + msg); if (!ok) failed = true; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const connectHandlers = [];
const sessionRules = []; // what the live view asks declarativeNetRequest for
const lifecycle = { addListener: () => {} };
globalThis.chrome = {
  runtime: { onConnectExternal: { addListener: (h) => connectHandlers.push(h) }, onMessageExternal: { addListener: () => {} }, onInstalled: lifecycle, onStartup: lifecycle },
  declarativeNetRequest: { updateSessionRules: async (u) => { sessionRules.push(u); } },
};
const calls = [];
let answer = null; // (url, init) -> Response-like
globalThis.fetch = async (url, init) => { calls.push({ url, init }); return answer(url, init); };
eval(readFileSync(path.join(dir, "background.js"), "utf8"));

const msgs = [];
const listeners = [];
let disconnect = null;
connectHandlers[0]({
  name: "holospaces-content",
  postMessage: (m) => msgs.push(JSON.parse(JSON.stringify(m))), // a port's messages are JSON
  onMessage: { addListener: (cb) => listeners.push(cb) },
  onDisconnect: { addListener: (cb) => { disconnect = cb; } },
});
const send = (m) => listeners[0](m);
const of = (id) => msgs.filter((m) => m.id === id);
const b64 = (bytes) => Buffer.from(bytes).toString("base64");
const unb64 = (chunks) => Buffer.concat(chunks.map((c) => Buffer.from(c.b64, "base64")));

// v2: a POST with a body; the answer streamed in two pieces.
answer = () => {
  const body = new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode("hello, ")); c.enqueue(new TextEncoder().encode("guest")); c.close(); } });
  const r = new Response(body, { status: 201, statusText: "Created", headers: { "content-type": "text/plain", "x-site": "yes" } });
  Object.defineProperty(r, "url", { value: "https://example.com/final" });
  Object.defineProperty(r, "redirected", { value: true });
  return r;
};
await send({ type: "fetch", v: 2, id: 1, url: "https://example.com/form", method: "post", headers: [["x-guest", "1"], ["content-type", "text/plain"]], body: b64(new TextEncoder().encode("a=1")) });
const [h1] = of(1).filter((m) => m.type === "head");
const sent = calls.at(-1);
check(sent.url === "https://example.com/form" && sent.init.method === "POST" && new TextDecoder().decode(sent.init.body) === "a=1" &&
  JSON.stringify(sent.init.headers) === JSON.stringify([["x-guest", "1"], ["content-type", "text/plain"]]),
  "v2: the request goes out whole: method, header pairs, the body decoded from base64");
check(sent.init.credentials === "omit" && sent.init.cache === "no-store" && sent.init.redirect === "follow" && sent.init.signal instanceof AbortSignal,
  "v2: credentials omit, cache no-store, redirects followed, and abortable");
check(h1 && h1.status === 201 && h1.statusText === "Created" && h1.url === "https://example.com/final" && h1.redirected === true &&
  h1.headers.some(([k, v]) => k === "x-site" && v === "yes") && of(1).findIndex((m) => m.type === "head") === 0,
  "v2: the head comes first, with status text, header pairs and the URL a followed redirect ended at");
const chunks1 = of(1).filter((m) => m.type === "chunk");
check(chunks1.length === 2 && unb64(chunks1).toString() === "hello, guest" && of(1).at(-1).type === "end",
  "v2: the body is streamed as base64 chunks as it arrives, then end");

// v1: an older page's GET still gets { status, contentType, total } and byte arrays.
answer = () => new Response("layer", { status: 200, headers: { "content-type": "application/octet-stream" } });
await send({ type: "fetch", id: 2, url: "https://registry-1.docker.io/v2/x/blobs/sha256:1", headers: { accept: "*/*" } });
const h2 = of(2).find((m) => m.type === "head");
check(h2 && h2.total === 5 && h2.contentType === "application/octet-stream" && !("headers" in h2) &&
  Buffer.from(of(2).filter((m) => m.type === "chunk").flatMap((m) => m.bytes)).toString() === "layer" && of(2).at(-1).type === "end",
  "v1: an older page's fetch is answered as before (head with total, chunks of bytes, end)");
check(calls.at(-1).init.credentials === "omit", "v1: credentials omit too");

// The visitor's own network: refused before any fetch.
const before = calls.length;
const privates = ["http://localhost/", "https://127.0.0.1/", "http://0x7f000001/", "http://2130706433/", "http://10.1.2.3/", "http://192.168.1.1/admin",
  "http://172.16.0.1/", "http://169.254.169.254/latest/meta-data/", "http://100.64.0.1/", "http://[::1]/", "https://printer.local/", "https://db.internal/", "http://app.localhost./"];
let id = 100;
for (const u of privates) await send({ type: "fetch", v: 2, id: ++id, url: u });
check(calls.length === before && privates.every((_, i) => of(101 + i).length === 1 && of(101 + i)[0].type === "error"),
  "a host of the visitor's own network is refused by name and by literal address, with no fetch made");
await send({ type: "fetch", v: 2, id: 200, url: "file:///etc/passwd" });
check(of(200)[0]?.type === "error", "a URL that is not http(s) is refused");

// A redirect that led into the visitor's network: the answer is not handed on.
answer = () => {
  const r = new Response("router admin", { status: 200 });
  Object.defineProperty(r, "url", { value: "http://192.168.1.1/" });
  Object.defineProperty(r, "redirected", { value: true });
  return r;
};
await send({ type: "fetch", v: 2, id: 201, url: "https://example.com/go" });
check(of(201).length === 1 && of(201)[0].type === "error" && !of(201).some((m) => m.type === "chunk"), "a redirect into the visitor's network is not handed on");

// abort { id }: the fetch's signal fires and the page is told.
answer = (_, init) => new Promise((_, reject) => init.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError"))));
const pending = send({ type: "fetch", v: 2, id: 300, url: "https://example.com/slow" });
await sleep(10);
send({ type: "abort", id: 300 });
await pending;
check(of(300).length === 1 && of(300)[0].type === "error" && of(300)[0].error === "aborted", "abort { id } stops the fetch");

// A port that goes away takes its fetches with it.
let signal = null;
answer = (_, init) => { signal = init.signal; return new Promise(() => {}); };
send({ type: "fetch", v: 2, id: 301, url: "https://example.com/hang" });
await sleep(10);
disconnect();
check(signal?.aborted === true, "a page that goes away aborts its fetches");

check(calls.length > 0 && calls.every((c) => c.init.credentials === "omit"), `every fetch the extension made for a page (${calls.length}) had credentials "omit"`);
// The live view: one session rule that takes the framing headers off frames Hologram's public origins open, and
// nothing else (no top-level page, no other site's frames, no local origin).
const rule = sessionRules.at(-1)?.addRules?.[0];
check(sessionRules.length > 0 && sessionRules.at(-1).removeRuleIds?.[0] === 4201 && rule?.id === 4201, "the live view installs session rule 4201, replacing any earlier copy");
check(JSON.stringify(rule?.condition?.resourceTypes) === '["sub_frame"]', "the live-view rule touches sub-frames only");
check(JSON.stringify(rule?.condition?.initiatorDomains) === '["gethologram.ai","hologram-technologies.github.io"]',
  "the live-view rule applies only to frames Hologram's public origins open (no localhost, no 127.0.0.1)");
check(rule?.action?.type === "modifyHeaders" && !rule.action.requestHeaders &&
  JSON.stringify(rule.action.responseHeaders.map((h) => [h.header, h.operation]).sort()) === '[["content-security-policy","remove"],["x-frame-options","remove"]]',
  "the live-view rule removes exactly x-frame-options and content-security-policy from responses");

console.log(failed ? "EXTENSION-CONTENT-TEST: FAILED" : "EXTENSION-CONTENT-TEST: PASS");
process.exit(failed ? 1 : 0);
