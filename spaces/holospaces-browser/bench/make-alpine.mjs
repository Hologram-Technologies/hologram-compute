// Alpine's virt ISO booted on this emulator to root's shell, its snapshot written gzipped: the machine the
// speed bench resumes. node make-alpine.mjs <pkg folder> <alpine.iso> <out.gz>
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { gzipSync, gunzipSync } from "node:zlib";
import { pathToFileURL } from "node:url";

const [, , pkg, isoPath, outPath] = process.argv;

/** A file of an ISO 9660 image, by its path (Rock Ridge names). */
function isoFile(iso, wanted) {
  const S = 2048;
  const view = Buffer.from(iso.buffer, iso.byteOffset, iso.byteLength);
  const nameOf = (rec) => {
    const len = rec[32];
    let name = rec.toString("ascii", 33, 33 + len).replace(/;1$/, "").replace(/\.$/, "");
    for (let at = 33 + len + ((len & 1) === 0 ? 1 : 0); at + 4 <= rec[0]; ) {
      const l = rec[at + 2];
      if (l < 4) break;
      if (rec.toString("ascii", at, at + 2) === "NM") name = rec.toString("utf8", at + 5, at + l);
      at += l;
    }
    return name;
  };
  const find = (lba, size, path) => {
    const [head, ...rest] = path;
    for (let off = lba * S, end = off + size; off < end; ) {
      const len = view[off];
      if (len === 0) { off = (Math.floor(off / S) + 1) * S; continue; }
      const rec = view.subarray(off, off + len);
      if (!(rec[32] === 1 && rec[33] <= 1) && nameOf(rec) === head) {
        const extent = rec.readUInt32LE(2), length = rec.readUInt32LE(10);
        return rest.length ? find(extent, length, rest) : iso.subarray(extent * S, extent * S + length);
      }
      off += len;
    }
    throw new Error(`${wanted} is not in the ISO`);
  };
  const root = view.subarray(16 * S + 156, 16 * S + 190);
  return find(root.readUInt32LE(2), root.readUInt32LE(10), wanted.split("/"));
}

/** The uncompressed kernel inside a bzImage (Alpine's payload is gzip). */
function vmlinuxOf(bz) {
  const b = Buffer.from(bz.buffer, bz.byteOffset, bz.byteLength);
  const setup = (Math.max(b[0x1f1], 4) + 1) * 512;
  const off = b.readUInt32LE(0x248), len = b.readUInt32LE(0x24c);
  return new Uint8Array(gunzipSync(b.subarray(setup + off, setup + off + len)));
}

const emulator = await import(pathToFileURL(join(pkg, "holospaces_web.js")).href);
await emulator.default({ module_or_path: readFileSync(join(pkg, "holospaces_web_bg.wasm")) });
const iso = new Uint8Array(readFileSync(isoPath));
const cmdline = "modules=loop,squashfs,sd-mod,usb-storage,virtio_blk,isofs quiet console=ttyS0 virtio_mmio.device=0x200@0xd0000000:11 virtio_mmio.device=0x200@0xd0000200:10 virtio_mmio.device=0x200@0xd0000400:12 random.trust_cpu=on init_on_free=1";
const m = emulator.X64Workspace.bootWithInitrd(vmlinuxOf(isoFile(iso, "boot/vmlinuz-virt")), isoFile(iso, "boot/initramfs-virt"), iso, cmdline);
const dec = new TextDecoder(), enc = new TextEncoder();
let out = "";
const t0 = performance.now();
const until = (from, ok) => {
  for (let i = 0; ; i++) {
    if (m.run(20_000_000)) throw new Error("the machine halted: " + out.slice(-300));
    let d = dec.decode(m.terminal_delta());
    if (d.includes("\u001b[6n")) { m.feed_input(enc.encode("\u001b[1;1R")); d = d.replaceAll("\u001b[6n", ""); }
    out += d;
    if (i % 100 === 0) console.log(`${(m.insns() / 1e9).toFixed(1)} B instructions, ${Math.round((performance.now() - t0) / 1000)} s`);
    if (ok(out.slice(from))) return;
    if (m.insns() > 20e9) throw new Error("no shell after 20 B instructions: " + out.slice(-300));
  }
};
until(0, (o) => /login: $/.test(o));
let mark = out.length;
m.feed_input(enc.encode("root\n"));
until(mark, (o) => /\n[^\n]*# $/.test(o));
mark = out.length;
m.feed_input(enc.encode("dmesg -n 1; echo quiet-$((6*7))\n"));
until(mark, (o) => /quiet-42[^]*\n[^\n]*# $/.test(o));
for (let i = 0; i < 4; i++) m.run(20_000_000);
writeFileSync(outPath, gzipSync(m.suspend()));
console.log(`root's shell at ${(m.insns() / 1e9).toFixed(2)} B instructions, ${Math.round((performance.now() - t0) / 1000)} s`);
