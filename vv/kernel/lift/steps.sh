#!/bin/sh
# The lane's own steps on a stand-in, in seconds, before any long build: the tree's trim and
# rejoin (tree.sh) and the results store's write and read (keep.py). A stand-in "kernel" is a
# git repository of three files made here; nothing is fetched and nothing is pushed.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

# A source repository with one commit, and a tree built from it.
git init -q source
( cd source && mkdir -p lib include/sub && echo 'int f(void) { return 1; }' > lib/f.c \
  && echo '#define X 1' > include/sub/x.h && echo 'top' > Makefile \
  && git add . && git -c user.name=t -c user.email=t@t commit -q -m one )
commit=$(git -C source rev-parse HEAD)
git clone -q source linux
( cd linux && echo object > lib/f.o && mkdir -p include/generated && echo made > include/generated/autoconf.h \
  && mkdir -p empty/inner && touch -d '2000-01-01' lib/f.o include/generated/autoconf.h )

# Trim: only what the build made stays, with the commit's name; no .git, no empty folders.
sh "$here/tree.sh" keep linux
test ! -e linux/lib/f.c && test ! -e linux/Makefile && test ! -e linux/.git && test ! -e linux/empty
test -f linux/lib/f.o && test -f linux/include/generated/autoconf.h
test "$(cat linux/.hologram-commit)" = "$commit"
echo "steps: trim keeps only the build's files"

# Rejoin: the source by commit, the build's files newer than every source.
TREE_SOURCE="file://$work/source" sh "$here/tree.sh" join linux
test -f linux/lib/f.c && test -f linux/Makefile && test ! -e linux/.git
test linux/lib/f.o -nt linux/lib/f.c || test ! linux/lib/f.c -nt linux/lib/f.o
test ! linux/lib/f.c -nt linux/include/generated/autoconf.h
echo "steps: rejoin brings the source back and leaves the build up to date"
if command -v b3sum >/dev/null; then
  mkdir -p kt && printf a > kt/one && mkdir kt/d && printf b > kt/d/two && ln -s one kt/link
  first=$(sh "$here/tree.sh" kappa kt)
  test "$(sh "$here/tree.sh" kappa kt)" = "$first"
  printf c >> kt/d/two
  test "$(sh "$here/tree.sh" kappa kt)" != "$first" || { echo "a changed file left the tree's κ the same"; exit 1; }
  echo "steps: the kept tree's κ is stable, and one changed byte changes it"
else
  echo "steps: no b3sum here; the tree's κ is not proved in this job"
fi

# The results store needs kappa, its one encoder (rows and keys are CIDs and DAG-CBOR blocks).
if [ -n "${KAPPA_BIN:-}" ]; then
# kappa against Hologram's own encoder, byte for byte (vectors from Hologram's pull request 301).
python3 "$here/kappa_vectors.py" "$KAPPA_BIN"
python3 "$here/bucket_vectors.py" "$KAPPA_BIN"
python3 "$here/direct_faults.py"
# The store: a settled row is written once, read back, and a row of other tools is not read.
mkdir rows store
a=$("$KAPPA_BIN" cid "blake3:$(printf 'aa%.0s' $(seq 32))" dag-cbor)
b=$("$KAPPA_BIN" cid "blake3:$(printf 'bb%.0s' $(seq 32))" dag-cbor)
printf '{"checked": "kernel-checked", "differential": "200000 compared, 0 differ", "defect": "caught: 1 of 200000 differ", "seconds": 3.5, "symbol": "f", "source": "lib/f.c"}' > "rows/$a.json"
printf '{"checked": "LLV7013: no", "differential": "not run"}' > "rows/$b.json"
code=$(python3 "$here/keep.py" code "$here")
python3 "$here/keep.py" reuse "$here" > rows/reuse.json
python3 "$here/keep.py" save store "$code" v0 rows 1 | grep -q "rows written: 1"
python3 "$here/keep.py" save store "$code" v0 rows 2 | grep -q "rows written: 0"
python3 "$here/keep.py" load store "$code" v0 back | grep -q "rows from the store: 1"
python3 "$here/keep.py" load store other v0 none | grep -q "rows from the store: 0"
python3 -c 'import json, sys; row = json.load(open(sys.argv[1])); assert row["symbol"] == "f" and row["seconds"] == 3.5, row' "back/$a.json"
row=$(find store/lane -name '*.cbor')
case "$(basename "$row")" in bafyr4i*) ;; *) echo "a row not named by its dag-cbor CID: $row"; exit 1 ;; esac
test "$("$KAPPA_BIN" block-of "$row")" = "$(basename "$row" .cbor)"
# A row whose bytes changed on the branch is refused, not read.
python3 - "$row" <<'PY'
import sys
data = bytearray(open(sys.argv[1], "rb").read()); data[-3] ^= 1
open(sys.argv[1], "wb").write(bytes(data))
PY
python3 "$here/keep.py" load store "$code" v0 refused 2>/dev/null | grep -q "rows from the store: 0"
echo "steps: the store writes a settled row once as a DAG-CBOR block named by its CID, reads it back, and refuses a changed one"
# One input changed, and an earlier row is a miss: each tool's version, the configuration, the
# lifter's text; and each of the three files a verdict rests on.
for change in RUST_VERSION=0 LEAN_TOOLCHAIN=x LEXLEAN_BIN_SHA256=x DEBIAN_SNAPSHOT=x LANE_CONFIG_SHA256=x LEXLEAN_TAG=x; do
  other=$(env "$change" python3 "$here/keep.py" code "$here")
  test "$other" != "$code" || { echo "changing $change left the code key the same"; exit 1; }
  python3 "$here/keep.py" load store "$other" v0 miss | grep -q "rows from the store: 0"
done
mkdir lifter && cp "$here/lift.py" "$here/lane.py" lifter/ && echo "# one byte more" >> lifter/lift.py
othercode=$(python3 "$here/keep.py" code lifter)
test "$othercode" != "$code"
mkdir -p folder && printf m > folder/parts.json && printf d > folder/differ.rs && printf o > folder/original.ll
first=$(python3 "$here/keep.py" address folder "$code")
for part in parts.json differ.rs original.ll; do
  cp -r folder changed && printf x >> "changed/$part"
  test "$(python3 "$here/keep.py" address changed "$code")" != "$first" || { echo "changing $part left the address the same"; exit 1; }
  rm -rf changed
done
test "$(python3 "$here/keep.py" address folder "$othercode")" != "$first"
echo "steps: any changed tool, configuration, lifter or verdict file makes an earlier row a miss"
else
  echo "steps: no kappa built here; the results store is not proved in this job"
fi
# A recorded call is read by position: hex values shaped like an entry's name (e7, e9, e15) in the
# arguments, the bytes or the result must not be taken for the entry.
printf 'ffff e7 e9 e15  e7 e0 e7,e1,2,3,4,5 m>n\nffff e1 0 0 e15 e1 e1 1,2,3,4,5,6\nshort e0\n' > calls
python3 - "$here" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import kernel
shapes = {"f0": {"scalars": [(0, 64)], "result": 64}, "f1": {"scalars": [(0, 64)], "result": 64}}
found, recorded, unread = kernel.calls_of("calls", shapes, ["f0", "f1"])
assert recorded == 3 and unread == 1, (recorded, unread)
assert found["f0"] == [((0xe7,), ("m>n",), "e7")], found["f0"]
assert found["f1"] == [((1,), (), "e1")], found["f1"]
PY
echo "steps: a recorded call's entry is read by position, not by its look"
# An unbuilt tree (source only, as a fetch leaves it) must fail the survey, with its cause, not
# pass as an empty count; so must a built-looking tree missing the listed files' functions.
mkdir -p unbuilt/lib && echo 'int f(void) { return 1; }' > unbuilt/lib/f.c && echo 'lib/f.c 1' > listed.txt
if LIFT_FILES="$PWD/listed.txt" python3 "$here/kernel.py" survey-keep unbuilt surveyed > /dev/null 2> said.txt; then
  echo "the survey passed an unbuilt tree"; exit 1
fi
grep -q "no compiled source" said.txt || { cat said.txt; exit 1; }
python3 - "$here" <<'PY'
import os, sys
sys.path.insert(0, sys.argv[1])
import kernel
os.environ["LIFT_FILES"] = os.path.abspath("listed.txt")
open("listed.txt", "w").write("lib/f.c 4\nlib/g.c 4\n")
try:
    kernel.survey_guard([{"source": "lib/f.c"}], 1)
except SystemExit as stop:
    assert "census counted 8" in str(stop), stop
else:
    raise AssertionError("a survey of 1 function where 8 were counted passed")
kernel.survey_guard([{"source": "lib/f.c"}] * 4 + [{"source": "lib/g.c"}] * 3, 2)
PY
echo "steps: a survey of an unbuilt tree, or of too few functions, fails with its cause"
# Planted defects go into the Rust LexLean projected, never the model: each of the three kinds
# changes the text, every one still builds, and each answers differently from the original.
python3 - "$here" <<'PY'
import os, subprocess, sys, tempfile
sys.path.insert(0, sys.argv[1])
import lane
rust = "fn helper(x: u64) -> u64 {\n    (x & 0xffu64) ^ 3\n}\npub fn run(selector: u64, mut a: u64, b: u64) -> u64 {\n    helper(a) | b\n}\n"
kinds = lane.planted(rust, 12345)
assert [k for k, _ in kinds] == ["a constant's low bit", "a bit operation", "the answer's low bit"], kinds
assert all(text != rust for _, text in kinds) and lane.planted(rust, 12345) == kinds
work = tempfile.mkdtemp()
def answer(text, name):
    source = os.path.join(work, name + ".rs")
    open(source, "w").write(text + "\nfn main() { println!(\"{}\", run(0, 0x1230, 0)); }\n")
    subprocess.run(["rustc", "-A", "warnings", "--edition", "2021", source, "-o", os.path.join(work, name)], check=True)
    return subprocess.run([os.path.join(work, name)], stdout=subprocess.PIPE, text=True).stdout
try:
    subprocess.run(["rustc", "--version"], stdout=subprocess.PIPE, check=True)
except (OSError, subprocess.CalledProcessError):
    print("steps: no rustc here; the planted defects are not built in this job")
    sys.exit(0)
first = answer(rust, "original")
for at, (kind, text) in enumerate(kinds):
    assert answer(text, "d%d" % at) != first, kind
PY
echo "steps: defects are planted in the translated Rust, build, and change the answer"
# A project's build with LexLean stood in for: a root it refuses is taken out and the rest built
# again in the same checked project; a root rejected inside a batch (LLV7015) is built alone.
python3 - "$here" <<'PY'
import json, os, sys, tempfile
sys.path.insert(0, sys.argv[1])
import lane
builds = []
def stand_in(argv, cwd=None, limit=3600):
    if argv[:3] == ["lexlean", "production", "targets"]:
        return 0, '{"id": "rust-core", "digest": "d1"}'
    if argv[:3] != ["lexlean", "production", "build"]:
        return 0, ""
    roots = [r["root"].split(".")[-1] for r in json.load(open(os.path.join(cwd, "request.json")))["roots"]]
    builds.append(roots)
    if "f2x_root" in roots:
        return 1, "error[LLB6005]: refused `KernelUnit.Lifted.f2x_root`"
    if "f1x_root" in roots and len(roots) > 1:
        return 1, "error[LLV7015]: rejected `KernelUnit.Lifted.f1x_root`"
    bundle, result = os.path.join(cwd, ".lexlean", "production", "b"), {"roots": []}
    for root in roots:
        package = "lifted_f" + root[1:root.index("x")]
        os.makedirs(os.path.join(bundle, "packages", "rust-core", package, "src"))
        open(os.path.join(bundle, "packages", "rust-core", package, "src", "lib.rs"), "w").write("pub fn run() {}")
        result["roots"].append({"package": package, "certification": {"status": "kernel-checked"}})
    json.dump(result, open(os.path.join(bundle, "result.json"), "w"))
    return 0, ""
lane.run = stand_in
got = lane.project_bundle(os.path.join(tempfile.mkdtemp(), "bundle-0"), [("lifted_f%d" % i, "f%dx_root" % i, [], "definition{x}") for i in range(4)], [])
assert {k: v[0] for k, v in got.items()} == {"lifted_f0": "kernel-checked", "lifted_f1": "kernel-checked", "lifted_f2": "LLB6005: refused `KernelUnit.Lifted.f2x_root`", "lifted_f3": "kernel-checked"}, got
assert builds == [["f0x_root", "f1x_root", "f2x_root", "f3x_root"], ["f0x_root", "f1x_root", "f3x_root"], ["f0x_root", "f3x_root"], ["f1x_root"]], builds
PY
echo "steps: a refused root leaves its project's build, and a batch's kernel rejection is built alone"
# The κ store, when this job built `kappa`: a result bound to a key comes back, an unbound key
# misses, and a built tree goes in without its source and comes back joined to it.
if [ -n "${KAPPA_BIN:-}" ]; then
  export KAPPA_ROOT="$work/kappa"
  mkdir -p "$KAPPA_ROOT"
  python3 - "$here" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import kstore
assert kstore.ON
import hashlib, json
one = kstore.step("stand-in", "t@1", {"a": kstore.of_bytes(b"a"), "b": kstore.of_bytes(b"b")})
two = kstore.step("stand-in", "t@1", {"a": kstore.of_bytes(b"b"), "b": kstore.of_bytes(b"a")})
assert one and two and one != two, (one, two)
# The shared layout's key: the CID of a DAG-CBOR block; the same inputs give the same key.
assert one.startswith("bafyr4i") and one == kstore.step("stand-in", "t@1", {"b": kstore.of_bytes(b"b"), "a": kstore.of_bytes(b"a")}), one
assert kstore.look(one) is None
assert kstore.keep(one, b"the verdict")
assert kstore.look(one) == b"the verdict"
assert kstore.look(two) is None
import os
import subprocess
label = lambda k: subprocess.run([kstore.BIN, "label", k], stdout=subprocess.PIPE, text=True).stdout.strip()
assert os.path.isfile(os.path.join(kstore.ROOT, "memo", label(one).replace(":", "-", 1)))
stored = json.loads(subprocess.run([kstore.BIN, "recall", kstore.ROOT, one], stdout=subprocess.PIPE, text=True).stdout)["outputs"]["result"]
assert stored.startswith("bafkr4i"), stored
# A changed object under a real κ: the read computes the κ again and refuses it.
blob = os.path.join(kstore.ROOT, "blobs", label(stored).replace(":", "-", 1))
os.chmod(blob, 0o644)
with open(blob, "wb") as handle:
    handle.write(b"not what the name says")
assert kstore.look(one) is None
import subprocess
assert subprocess.run([kstore.BIN, "get", kstore.ROOT, stored, os.devnull]).returncode == 3
# Several files as they are, under one step: each read back by its own κ.
for name, text in (("p.rs", b"fn f() {}"), ("b.rs", b"// entry")):
    open(name, "wb").write(text)
three = kstore.step("certify", "t@1", {"model": kstore.of_bytes(b"m")})
assert kstore.keep_files(three, {"projected": "p.rs", "boundary": "b.rs"})
outputs = json.loads(subprocess.run([kstore.BIN, "recall", kstore.ROOT, three], stdout=subprocess.PIPE, text=True).stdout)["outputs"]
assert sorted(outputs) == ["boundary", "projected"] and outputs["projected"] == kstore.of_file("p.rs"), outputs
PY
  rm -rf linux && git clone -q source linux
  ( cd linux && echo object > lib/f.o && touch -d '2000-01-01' lib/f.o && echo 'CONFIG_X=y' > .config )
  key=$("$KAPPA_BIN" of linux/.config)
  sh "$here/kappa.sh" tree-get "$key" back 2>/dev/null && { echo "a tree came back before it was put"; exit 1; }
  sh "$here/kappa.sh" tree-put "$key" linux
  TREE_SOURCE="file://$work/source" sh "$here/kappa.sh" tree-get "$key" back
  test -f back/lib/f.o && test -f back/lib/f.c && test -f back/.config && test ! -e back/.git
  test ! back/lib/f.c -nt back/lib/f.o
  # A κ is BLAKE3 of the bytes, as b3sum says: the same in Rust, Python and shell.
  printf 'abc' > b3
  if command -v b3sum >/dev/null; then
    test "$("$KAPPA_BIN" label "$("$KAPPA_BIN" of b3)")" = "blake3:$(b3sum --no-names b3)"
  else
    # BLAKE3("abc"), from the algorithm's published test values.
    test "$("$KAPPA_BIN" label "$("$KAPPA_BIN" of b3)")" = "blake3:6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
  fi
  # The oracle's way: a key from the build's inputs alone, then the tree and out/ together.
  printf 'recipe-commit-snapshot-config' > inputs
  okey=$(sh "$here/kappa.sh" step-key oracle kit-recipe-2 "inputs=$("$KAPPA_BIN" of inputs)")
  test -n "$okey"
  sh "$here/kappa.sh" dirs-get "$okey" tree=t1 out=o1 2>/dev/null && { echo "an oracle came back before it was put"; exit 1; }
  mkdir -p out1 && echo oracle > out1/kappa.txt
  cp -a linux kept && sh "$here/tree.sh" keep kept
  sh "$here/kappa.sh" dirs-put "$okey" tree=kept out=out1
  sh "$here/kappa.sh" dirs-get "$okey" tree=t1 out=o1
  test "$(cat o1/kappa.txt)" = oracle && test -f t1/lib/f.o
  # Only part of what is asked: nothing is unpacked.
  sh "$here/kappa.sh" dirs-get "$okey" tree=t2 other=o2 2>/dev/null && { echo "a part was taken for the whole"; exit 1; }
  test ! -e t2
  # The tree's memo also serves a tree-get, which joins the source back.
  TREE_SOURCE="file://$work/source" sh "$here/kappa.sh" tree-get "$okey" t3
  test -f t3/lib/f.c
  echo "steps: the κ store binds a result to its key, and a built tree goes in and comes back"
else
  echo "steps: no kappa built here; the κ store is not proved in this job"
fi
echo "steps: all passed"
