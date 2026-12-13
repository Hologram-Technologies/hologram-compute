"""kappa against Hologram's own encoder, byte for byte: every CID, canonical DAG-CBOR encoding and
block chain in kappa-vectors.json (values taken from Hologram's pull request 301, its commit named
there) is made again by `kappa` and compared; non-canonical bytes must be refused.

    python3 kappa_vectors.py KAPPA_BIN
"""
import json
import os
import subprocess
import sys
import tempfile


def main(kappa):
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "kappa-vectors.json"), encoding="utf-8") as handle:
        vectors = json.load(handle)
    run = lambda *words: subprocess.run([kappa, *words], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    bad = 0
    work = tempfile.mkdtemp()
    for v in vectors["cid"]:
        got = run("cid", v["label"], v["codec"]).stdout.strip()
        back = run("label", got).stdout.strip()
        if got != v["cid"] or back != v["label"]:
            bad += 1
            print("cid %s: %s, back %s; Hologram's: %s" % (v["codec"], got, back, v["cid"]))
    for v in vectors["kappa"]:
        path = os.path.join(work, "k")
        open(path, "wb").write(v["text"].encode())
        got = run("label", run("of", path).stdout.strip()).stdout.strip()
        if got != v["label"]:
            bad += 1
            print("BLAKE3 of %r: %s; expected %s" % (v["text"], got, v["label"]))
    for v in vectors["cbor"]:
        source, block = os.path.join(work, "v.json"), os.path.join(work, "v.cbor")
        open(source, "w", encoding="utf-8").write(json.dumps(v["dag_json"], separators=(",", ":")))
        said = run("from-json", source, block)
        got = open(block, "rb").read().hex() if said.returncode == 0 else said.stderr.strip()
        if got != v["hex"]:
            bad += 1
            print("dag-cbor %s: %s; Hologram's: %s" % (v["name"], got, v["hex"]))
    for v in vectors["chains"]:
        path = os.path.join(work, "c.bin")
        open(path, "wb").write(bytes((i * 31) & 0xFF for i in range(v["length"])))
        blocks = os.path.join(work, "blocks-%d" % v["length"])
        got = run("blocks", path, blocks).stdout.split()
        if got != [v["root"], str(v["blocks"])]:
            bad += 1
            print("chain of %d bytes: %s; Hologram's: %s %d" % (v["length"], got, v["root"], v["blocks"]))
            continue
        back = os.path.join(work, "back.bin")
        if run("unblocks", v["root"], blocks, back).returncode != 0 or open(back, "rb").read() != open(path, "rb").read():
            bad += 1
            print("chain of %d bytes did not read back" % v["length"])
        if v["blocks"] > 1:
            # One byte of a later block changed: the chain is refused, not read.
            name = sorted(n for n in os.listdir(blocks) if n != v["root"])[0]
            data = bytearray(open(os.path.join(blocks, name), "rb").read())
            data[20] ^= 1
            open(os.path.join(blocks, name), "wb").write(bytes(data))
            if run("unblocks", v["root"], blocks, back).returncode != 3:
                bad += 1
                print("a changed block in a chain of %d bytes was not refused" % v["length"])
    for v in vectors["refused"]:
        path = os.path.join(work, "r.cbor")
        open(path, "wb").write(bytes.fromhex(v["hex"]))
        if run("to-json", path).returncode != 3:
            bad += 1
            print("not refused: %s" % v["name"])
    big = os.path.join(work, "big.json")
    open(big, "w").write(json.dumps({"data": {"/": {"bytes": "A" * 360000}}}))
    if run("from-json", big, os.path.join(work, "big.cbor")).returncode == 0:
        bad += 1
        print("a block over 262,144 bytes was not refused")
    total = len(vectors["cid"]) + len(vectors["kappa"]) + len(vectors["cbor"]) + len(vectors["chains"]) + len(vectors["refused"]) + 1
    print("kappa against Hologram's encoder (%s): %d of %d agree" % (vectors["source"].split(":")[0], total - bad, total))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
