// holospaces egress — the service worker that gives a browser-tab guest raw
// internet access locally, via the **Direct Sockets API** (`TCPSocket`).
//
// A browser tab cannot open raw sockets; this extension can. It is a *local
// egress node in the browser*: it speaks the exact same egress protocol the
// browser peer already uses for a holospaces-node over a WebSocket
// (`crates/holospaces-web/src/wsnet.rs`, CC-16) and that the node implements with
// `std::net::TcpStream` (`crates/holospaces-node/src/egress.rs`, CC-39) — only
// here each guest connection is a `TCPSocket` opened by the extension. So the
// guest's `apt`/`pip`/`npm`, a `git` clone, ssh, an outbound socket all work on a
// Chromebook with no node, no relay, no proxy.
//
// The egress framing (multiplexes every guest connection over one channel by id):
//   tab → ext  0x01 OPEN  id(4) ip(4) port(2)
//   tab → ext  0x02 DATA  id(4) bytes…
//   tab → ext  0x03 CLOSE id(4)
//   ext → tab  0x11 OPENED id(4)
//   ext → tab  0x12 DATA   id(4) bytes…
//   ext → tab  0x13 CLOSED id(4)
//   ext → tab  0x14 FAILED id(4)
//
// The holospaces tab connects over `chrome.runtime.connect` (only the operator's
// own origins are allowed, per `externally_connectable`); the guest's egress
// frames flow over that port, exactly as they would to a node's WebSocket.

const OP_OPEN = 0x01;
const OP_DATA = 0x02;
const OP_CLOSE = 0x03;
const OP_OPENED = 0x11;
const OP_RDATA = 0x12;
const OP_CLOSED = 0x13;
const OP_FAILED = 0x14;

const u32be = (n) => new Uint8Array([(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]);
const header = (op, id) => { const b = new Uint8Array(5); b[0] = op; b.set(u32be(id), 1); return b; };
function frame(op, id, body) {
  if (!body || !body.length) return header(op, id);
  const f = new Uint8Array(5 + body.length);
  f.set(header(op, id), 0);
  f.set(body, 5);
  return f;
}

// ── Which hosts are the visitor's own, not the web ───────────────────────────
// A guest's traffic, and anything a listed page asks for, reaches the web and never the visitor's own network: no
// loopback, private (RFC 1918), shared (CGNAT, 100.64/10), link-local (169.254/16, cloud metadata), "this network"
// (0/8), multicast or reserved address, no IPv6 literal, and no name under localhost, .local or .internal. The same
// set as the Holospace page's machine-net.mjs reachable(). A URL's hostname is the WHATWG parser's, so 0x7f.1, 2130706433
// and the like are already 127.0.0.1 by the time they are checked.
function privateIPv4(a, b) {
  return a === 0 || a === 10 || a === 127 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127) || a >= 224;
}
function privateHost(hostname) {
  const h = String(hostname).toLowerCase().replace(/\.$/, "");
  if (h.startsWith("[") || h.includes(":")) return true;
  if (h === "localhost" || /\.(localhost|local|internal)$/.test(h)) return true;
  const ip = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(h);
  return ip ? privateIPv4(Number(ip[1]), Number(ip[2])) : false;
}

// ── Content role: CORS-free fetch, STREAMED over a port ──────────────────────
// A service worker's fetch() is CORS-exempt (host_permissions), so it pulls what the page cannot: the CORS-blocked
// registries/CDNs (Docker Hub, ghcr) whose image layers the browser peer assembles into a rootfs, and the requests a
// holospace's guest makes (Holospace's machine-net.mjs, router-extension.mjs). The page opens a port named
// "holospaces-content" and drives one fetch per message:
//
//   v1  { type:"fetch", id, url, method?, headers? }  →  head { status, contentType, total }, chunk { bytes }…, end
//   v2  { type:"fetch", v:2, id, url, method, headers: [[name, value]…], body: base64|null }
//       →  head { status, statusText, headers: [[name, value]…], url, redirected, contentType },
//          chunk { b64 }… as the body arrives, end
//   { type:"abort", id }  stops a fetch; either kind ends with { type:"error", id, error } when it fails.
//
// Every fetch carries nothing of the visitor's: credentials "omit", so no cookie or HTTP authentication of theirs
// reaches a site for a page. A v2 fetch is also cache "no-store" (what a guest fetches stays out of the browser's
// cache) and follows redirects, saying where it ended (a service worker's redirect "manual" sees only an opaque
// answer). A host of the visitor's own network is refused, as is a redirect that led into one; the request that
// redirect made has been sent by then, so that refusal keeps the answer from the page, not the request from the host.
const CHUNK = 256 * 1024;
const toBase64 = (bytes) => {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
};
const fromBase64 = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

function serveContent(port) {
  const inflight = new Map(); // id -> AbortController
  const post = (m) => { try { port.postMessage(m); } catch {} };
  port.onDisconnect.addListener(() => { for (const c of inflight.values()) c.abort(); inflight.clear(); });
  port.onMessage.addListener(async (msg) => {
    if (!msg) return;
    if (msg.type === "abort") { inflight.get(msg.id)?.abort(); return; }
    if (msg.type !== "fetch" || typeof msg.url !== "string") return;
    const id = msg.id;
    const v2 = msg.v === 2;
    let url;
    try { url = new URL(msg.url); } catch { return post({ type: "error", id, error: "not a URL" }); }
    if (url.protocol !== "https:" && url.protocol !== "http:") return post({ type: "error", id, error: `${url.protocol} is not fetched` });
    if (privateHost(url.hostname)) return post({ type: "error", id, error: `${url.hostname} is not on the web` });
    const method = String(msg.method || "GET").toUpperCase();
    const controller = new AbortController();
    inflight.set(id, controller);
    try {
      const init = { method, headers: msg.headers || {}, credentials: "omit", redirect: "follow", signal: controller.signal };
      if (v2) {
        init.cache = "no-store";
        if (typeof msg.body === "string" && msg.body && method !== "GET" && method !== "HEAD") init.body = fromBase64(msg.body);
      }
      const resp = await fetch(url.href, init);
      if (resp.redirected && resp.url && privateHost(new URL(resp.url).hostname)) {
        controller.abort();
        return post({ type: "error", id, error: `${url.hostname} redirected to ${new URL(resp.url).hostname}, which is not on the web` });
      }
      const contentType = resp.headers.get("content-type") || "";
      if (v2) {
        const headers = [];
        resp.headers.forEach((value, name) => headers.push([name, value]));
        post({ type: "head", id, status: resp.status, statusText: resp.statusText || "", headers, url: resp.url || url.href, redirected: Boolean(resp.redirected), contentType });
        if (resp.body) {
          const reader = resp.body.getReader();
          for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            for (let o = 0; o < value.length; o += CHUNK) post({ type: "chunk", id, b64: toBase64(value.subarray(o, o + CHUNK)) });
          }
        }
      } else {
        const buf = new Uint8Array(await resp.arrayBuffer());
        post({ type: "head", id, status: resp.status, contentType, total: buf.length });
        for (let o = 0; o < buf.length; o += CHUNK) post({ type: "chunk", id, bytes: Array.from(buf.subarray(o, o + CHUNK)) });
      }
      post({ type: "end", id });
    } catch (e) {
      post({ type: "error", id, error: controller.signal.aborted ? "aborted" : String(e) });
    } finally {
      inflight.delete(id);
    }
  });
}

chrome.runtime.onConnectExternal.addListener((port) => {
  // The content channel (chunked registry fetches) vs the egress channel (raw
  // sockets) — distinguished by the port name.
  if (port.name === "holospaces-content") {
    serveContent(port);
    return;
  }
  // ── Egress role: a raw socket per guest connection (keyed by conn id) ──
  const conns = new Map(); // id -> { writer, socket }
  const send = (bytes) => { try { port.postMessage(Array.from(bytes)); } catch {} };

  // OPEN: open a raw TCPSocket to the destination; pump its reads back as RDATA.
  async function open(id, ip, port_) {
    // Never the visitor's own network (privateIPv4, as the content role): a raw socket to a loopback, private,
    // link-local or reserved address, or to port 0, fails as an unreachable host does.
    if (privateIPv4(ip[0], ip[1]) || port_ === 0) {
      send(frame(OP_FAILED, id));
      return;
    }
    try {
      const host = `${ip[0]}.${ip[1]}.${ip[2]}.${ip[3]}`;
      // Direct Sockets — the raw socket a tab cannot have, but the extension can.
      const socket = new TCPSocket(host, port_);
      const { readable, writable } = await socket.opened;
      const writer = writable.getWriter();
      conns.set(id, { writer, socket });
      send(frame(OP_OPENED, id));

      // Pump host → guest until the remote closes.
      const reader = readable.getReader();
      (async () => {
        try {
          for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            if (value && value.length) send(frame(OP_RDATA, id, value));
          }
        } catch {
          /* read error — fall through to CLOSED */
        }
        close(id);
        send(frame(OP_CLOSED, id));
      })();
    } catch {
      conns.delete(id);
      send(frame(OP_FAILED, id)); // unreachable host — reported, not a silent drop.
    }
  }

  async function data(id, bytes) {
    const c = conns.get(id);
    if (!c) return;
    try {
      await c.writer.write(bytes);
    } catch {
      close(id);
      send(frame(OP_CLOSED, id));
    }
  }

  function close(id) {
    const c = conns.get(id);
    if (!c) return;
    conns.delete(id);
    try { c.writer.close(); } catch {}
    try { c.socket.close(); } catch {}
  }

  // Guest egress frames arrive as plain arrays over the port (structured-clone).
  port.onMessage.addListener((msg) => {
    const f = msg instanceof Uint8Array ? msg : Uint8Array.from(msg);
    if (f.length < 5) return;
    const op = f[0];
    const id = (f[1] << 24) | (f[2] << 16) | (f[3] << 8) | f[4];
    if (op === OP_OPEN) {
      if (f.length < 11) { send(frame(OP_FAILED, id)); return; }
      open(id, [f[5], f[6], f[7], f[8]], (f[9] << 8) | f[10]);
    } else if (op === OP_DATA) {
      data(id, f.subarray(5));
    } else if (op === OP_CLOSE) {
      close(id);
    }
  });

  // The tab went away — drop every socket it owned.
  port.onDisconnect.addListener(() => {
    for (const id of [...conns.keys()]) close(id);
  });
});

// ── The live view: a page shown in a Hologram tab ────────────────────────────
// Sites forbid being framed (X-Frame-Options, CSP frame-ancestors). For a frame that a Hologram page itself opens,
// and only for one, those headers are taken off, so the page is shown as Chrome draws it, inside Hologram's Browser
// tab. The rule is keyed to the frame's initiator: no other site's frames change, and no top-level page does. The cost,
// accepted for this view alone: inside Hologram's panel such a frame has lost the site's clickjacking protection.
// Hologram's public hosts only; a dev copy adds "localhost" and "127.0.0.1" (see the README). The build refuses them.
const LIVE_RULE = 4201;
const HOLOGRAM_HOSTS = ["gethologram.ai", "hologram-technologies.github.io"];
async function liveView() {
  await chrome.declarativeNetRequest.updateSessionRules({
    removeRuleIds: [LIVE_RULE],
    addRules: [{
      id: LIVE_RULE, priority: 1,
      action: { type: "modifyHeaders", responseHeaders: [{ header: "x-frame-options", operation: "remove" }, { header: "content-security-policy", operation: "remove" }] },
      condition: { resourceTypes: ["sub_frame"], initiatorDomains: HOLOGRAM_HOSTS },
    }],
  });
}
chrome.runtime.onInstalled.addListener(liveView);
chrome.runtime.onStartup.addListener(liveView);
liveView();
