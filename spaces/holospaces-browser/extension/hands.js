// holospaces router: Q's hands in a page Hologram shows (the Browser tab's live view).
//
// Runs in every frame, and does nothing unless this frame is a direct child of a Hologram page (an origin the
// manifest names). There it answers its parent alone, over postMessage, with three verbs in Playwright's words:
//   snapshot  the page as an ARIA snapshot: `- role "name" [ref=eN]`, one element a line, for what is on screen
//   click     an element by its ref from the last snapshot
//   type      text into a field by its ref (never a password field); a value ending in a line break sends its form
// and it tells the parent when the page is shown (its address and title), so the address bar follows the page.
// Nothing is sent anywhere else; the parent decides what Q may do (its drive word) and names each snapshot by its
// κ-label, refusing an action on a snapshot the page has moved on from.
(() => {
  if (window === top) return;
  // Hologram's public origins only: a dev copy adds "http://localhost" and "http://127.0.0.1" (see the README).
  const HOLOGRAM = ["https://gethologram.ai", "https://hologram-technologies.github.io"];
  const ancestors = location.ancestorOrigins ? [...location.ancestorOrigins] : [];
  const parentOrigin = ancestors[0] ?? "";
  if (ancestors.length !== 1 || !HOLOGRAM.some((o) => parentOrigin === o || parentOrigin.startsWith(`${o}:`))) return;
  const say = (body) => parent.postMessage({ holo: "hands", ...body }, parentOrigin);

  // Implicit roles of the elements a person reads and acts on.
  const ROLE = { A: "link", BUTTON: "button", H1: "heading", H2: "heading", H3: "heading", H4: "heading", H5: "heading", H6: "heading", IMG: "img", LI: "listitem", NAV: "navigation", MAIN: "main", SELECT: "combobox", TEXTAREA: "textbox", P: "paragraph", FORM: "form", DIALOG: "dialog" };
  const INPUT = { checkbox: "checkbox", radio: "radio", search: "searchbox", button: "button", submit: "button", reset: "button", range: "slider" };
  const roleOf = (el) => {
    const given = el.getAttribute("role");
    if (given) return given.split(/\s+/)[0];
    if (el.tagName === "A") return el.hasAttribute("href") ? "link" : null;
    if (el.tagName === "INPUT") { const t = (el.type || "text").toLowerCase(); return t === "hidden" ? null : INPUT[t] ?? "textbox"; }
    return ROLE[el.tagName] ?? null;
  };
  const clean = (s) => String(s ?? "").replace(/\s+/g, " ").trim().slice(0, 200);
  const nameOf = (el) => {
    const by = el.getAttribute("aria-labelledby");
    if (by) { const t = by.split(/\s+/).map((id) => document.getElementById(id)?.textContent ?? "").join(" "); if (clean(t)) return clean(t); }
    for (const a of ["aria-label", "alt", "title", "placeholder"]) if (clean(el.getAttribute(a))) return clean(el.getAttribute(a));
    if (el.tagName === "INPUT" && (el.type === "submit" || el.type === "button")) return clean(el.value);
    if (el.labels?.[0]) return clean(el.labels[0].textContent);
    return clean(el.innerText ?? el.textContent);
  };
  const shown = (el) => {
    if (el.closest("[aria-hidden=true],[hidden]")) return false;
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return false;
    const s = getComputedStyle(el);
    return s.visibility !== "hidden" && s.display !== "none";
  };
  const LEVEL = { H1: 1, H2: 2, H3: 3, H4: 4, H5: 5, H6: 6 };
  let refs = new Map();
  function snapshot() {
    refs = new Map();
    const lines = [];
    let n = 0;
    const walker = document.createTreeWalker(document.body ?? document.documentElement, NodeFilter.SHOW_ELEMENT);
    for (let el = walker.currentNode; el && lines.length < 800; el = walker.nextNode()) {
      const role = roleOf(el);
      if (!role || role === "presentation" || role === "none" || !shown(el)) continue;
      const name = nameOf(el);
      if ((role === "paragraph" || role === "listitem") && (!name || el.querySelector("a,button,input"))) continue;
      if (role === "navigation" || role === "main" || role === "form") { lines.push(`- ${role}${name && role !== "main" ? ` ${JSON.stringify(name.slice(0, 60))}` : ""}`); continue; }
      const ref = `e${(n += 1)}`;
      refs.set(ref, el);
      const attrs = [];
      if (LEVEL[el.tagName]) attrs.push(`[level=${LEVEL[el.tagName]}]`);
      if (role === "link" && el.href) attrs.push(`[url=${el.href}]`);
      if (role === "checkbox" || role === "radio") attrs.push(`[checked=${el.checked}]`);
      const value = (role === "textbox" || role === "searchbox" || role === "combobox") && el.type !== "password" && el.value ? `: ${JSON.stringify(clean(el.value))}` : "";
      lines.push(`- ${role}${name ? ` ${JSON.stringify(name)}` : ""}${attrs.length ? ` ${attrs.join(" ")}` : ""} [ref=${ref}]${value}`);
    }
    return lines.join("\n");
  }
  const setValue = (el, value) => {
    const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value").set.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };

  window.addEventListener("message", (event) => {
    if (event.source !== parent || event.origin !== parentOrigin) return;
    const m = event.data;
    if (!m || m.holo !== "hands" || typeof m.id !== "number") return;
    const answer = (body) => say({ id: m.id, ...body });
    try {
      if (m.op === "snapshot") return answer({ ok: true, url: location.href, title: document.title, yaml: snapshot() });
      const el = refs.get(String(m.ref));
      if (!el || !el.isConnected) return answer({ ok: false, code: "snapshot.ref", message: `no element ${m.ref} on this page now` });
      el.scrollIntoView({ block: "center", inline: "nearest" });
      if (m.op === "click") { el.focus?.(); el.click(); return answer({ ok: true }); }
      if (m.op === "type") {
        if (el.type === "password") return answer({ ok: false, code: "snapshot.secret", message: "a password field is never typed into" });
        const text = String(m.value ?? "");
        const send = text.endsWith("\n");
        el.focus();
        setValue(el, send ? text.slice(0, -1) : text);
        if (send) {
          el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
          if (el.form) el.form.requestSubmit ? el.form.requestSubmit() : el.form.submit();
        }
        return answer({ ok: true });
      }
      return answer({ ok: false, code: "snapshot.act", message: `no verb ${m.op}` });
    } catch (error) {
      return answer({ ok: false, code: "hands.error", message: String(error?.message ?? error).slice(0, 200) });
    }
  });
  // The page is shown: its address and title, for the parent's address bar and tab.
  const shownNow = () => say({ op: "page", url: location.href, title: document.title });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", shownNow, { once: true }); else shownNow();
  new MutationObserver(() => { if (document.title !== shownNow.last) { shownNow.last = document.title; shownNow(); } }).observe(document.querySelector("title") ?? document.documentElement, { childList: true, subtree: true, characterData: true });
})();
