#!/bin/sh
# The Alpine root's κ: a CIDv1 (raw, BLAKE3) over a small JSON naming each part by its own κ:
# the root's files (tree.tar, sorted and at one time), the package list, and each of Alpine's
# signed indexes the packages came from,
# with the release and the mini root file system's checksum. Needs b3sum and python3.
#
#   sh vv/kernel/alpine/root-kappa.sh <root-folder>      prints the tree's κ; writes <root-folder>/root.json
#                                                        and the disk's own κ to <root-folder>/disk.kappa
set -eu
dir=${1:?usage: root-kappa.sh <root-folder>}
python3 - "$dir" <<'PY'
import base64, json, os, subprocess, sys
d = sys.argv[1]
def kappa(path):
    digest = subprocess.run(["b3sum", "--no-names", path], check=True, capture_output=True, text=True).stdout.split()[0]
    raw = bytes([0x01, 0x55, 0x1e, 0x20]) + bytes.fromhex(digest)
    return "b" + base64.b32encode(raw).decode().lower().rstrip("=")
tree = os.path.join(d, "tree.tar")
subprocess.run(["zstd", "-q", "-f", "-d", os.path.join(d, "tree.tar.zst"), "-o", tree], check=True)
index = os.path.join(d, "index")
whole = {"spec": "hologram/alpine-root/1", "alpine": os.environ["ALPINE_VERSION"],
         "minirootfs_sha256": os.environ["ALPINE_MINIROOTFS_SHA256"],
         "tree": kappa(tree), "packages": kappa(os.path.join(d, "packages.txt")),
         "index": {name: kappa(os.path.join(index, name)) for name in sorted(os.listdir(index))}}
with open(os.path.join(d, "root.json"), "w", encoding="utf-8") as handle:
    json.dump(whole, handle, sort_keys=True, separators=(",", ":"))
# Each member of the tree by its own BLAKE3, to the error stream: what to compare when two
# builds give two κs.
import hashlib, tarfile
with tarfile.open(tree) as archive:
    for member in archive:
        data = archive.extractfile(member).read() if member.isfile() else (member.linkname or "").encode()
        print("%s %o %d:%d %s %s" % (hashlib.sha256(data).hexdigest()[:16], member.mode, member.uid, member.gid,
                                     member.type.decode(errors="replace"), member.name), file=sys.stderr)
# The disk is a second kind, named apart (never in root.json): the tree is what Alpine gave,
# the disk is one writing of it.
disk = os.path.join(d, "disk.img")
if not os.path.isfile(disk):
    subprocess.run(["zstd", "-q", "-f", "-d", os.path.join(d, "disk.img.zst"), "-o", disk], check=True)
with open(os.path.join(d, "disk.kappa"), "w", encoding="utf-8") as handle:
    handle.write(kappa(disk) + "\n")
print(kappa(os.path.join(d, "root.json")))
PY
