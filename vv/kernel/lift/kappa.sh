#!/bin/sh
# The κ store for a job: hologram-compute's file-per-κ store (crates/hologram-store) through its
# `kappa` example, built from this checkout. Used only where the runner keeps a store across jobs
# (the owner's machine: _kappa beside the job folders); elsewhere the lane runs as before.
#
#   sh kappa.sh setup REPO          build `kappa` if a store is present; say so in GITHUB_ENV
#   sh kappa.sh tree-key TREE       the step key of a built tree: commit, configuration, compiler
#   sh kappa.sh tree-get KEY TREE   a built tree, stored under KEY, into the empty folder TREE
#   sh kappa.sh tree-put KEY TREE   the built tree TREE, without its source, stored under KEY
#   sh kappa.sh step-key NAME TOOL [ROLE=κ ...]   a step's key in the shared layout
#   sh kappa.sh dirs-get KEY ROLE=DIR ...         the step's outputs, all or none, checked
#   sh kappa.sh dirs-put KEY ROLE=DIR ...         folders as they are, then the step's memo
set -eu
here=$(cd "$(dirname "$0")" && pwd)
what=$1
shift
case "$what" in
  setup)
    repo=$1
    root=${KAPPA_ROOT:-$(dirname "$(dirname "$GITHUB_WORKSPACE")")/_kappa}
    if [ ! -d "$root" ]; then
      echo "κ store: none on this runner; nothing is skipped by κ"
      exit 0
    fi
    # clang where it is (the only compiler and linker in the lane's images), cc otherwise.
    cc=$(command -v clang || command -v cc)
    ( cd "$repo" && CC=$cc CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$cc \
        cargo build -q --release --locked -p hologram-store --example kappa --features file )
    bin=$(cd "$repo" && pwd)/target/release/examples/kappa
    echo "KAPPA_BIN=$bin" >> "$GITHUB_ENV"
    echo "KAPPA_ROOT=$root" >> "$GITHUB_ENV"
    echo "κ store at $root: $(du -sh "$root" | cut -f1), $(ls "$root/names" 2>/dev/null | wc -l) names bound"
    ;;
  tree-key)
    # The step "build": the tree (kernel commit and the κ of its .config) and the compiler.
    tree=$1
    commit=$(cat "$tree/.hologram-commit" 2>/dev/null || git -C "$tree" rev-parse HEAD)
    python3 - "$here" "$commit" "$tree/.config" <<'PY'
import json, subprocess, sys
sys.path.insert(0, sys.argv[1])
import kstore
tree = kstore.of_bytes(json.dumps({"commit": sys.argv[2].strip(), "config": kstore.of_file(sys.argv[3])}, sort_keys=True, separators=(",", ":")).encode())
compiler = subprocess.run(["clang", "--version"], stdout=subprocess.PIPE, text=True).stdout.splitlines()[0]
print(kstore.step("build", compiler, {"tree": tree}))
PY
    ;;
  tree-get)
    key=$1 tree=$2
    said=$("$KAPPA_BIN" recall "$KAPPA_ROOT" "$key") || exit 1
    found=$(printf '%s' "$said" | python3 -c 'import json, sys; print(json.load(sys.stdin)["outputs"]["tree"])') || exit 1
    packed=$(mktemp)
    "$KAPPA_BIN" get "$KAPPA_ROOT" "$found" "$packed" || { rm -f "$packed"; exit 1; }
    mkdir -p "$tree"
    tar -I zstd -xf "$packed" -C "$tree"
    rm -f "$packed"
    sh "$here/tree.sh" join "$tree"
    echo "the built tree, from the κ store: $found"
    ;;
  tree-put)
    key=$1 tree=$2
    copy=$(mktemp -d) && packed=$(mktemp)
    cp -a "$tree/." "$copy/"
    sh "$here/tree.sh" keep "$copy"
    tar -I 'zstd -T0 -3' -cf "$packed" -C "$copy" .
    rm -rf "$copy"
    stored=$("$KAPPA_BIN" put "$KAPPA_ROOT" "$packed")
    "$KAPPA_BIN" memo "$KAPPA_ROOT" "$key" "tree=$stored"
    echo "the built tree, into the κ store: $stored, $(du -h "$packed" | cut -f1) compressed"
    rm -f "$packed"
    ;;
  step-key)
    # A step's key in the shared layout: kappa.sh step-key NAME TOOL [ROLE=κ ...]
    name=$1 tool=$2
    shift 2
    python3 - "$here" "$name" "$tool" "$@" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import kstore
print(kstore.step(sys.argv[2], sys.argv[3], dict(pair.split("=", 1) for pair in sys.argv[4:])) or "")
PY
    ;;
  dirs-get)
    # Every ROLE=DIR of the step KEY, each read through `kappa get` (its κ checked) and unpacked
    # into DIR; exit 1, with nothing unpacked, unless all of them are there.
    key=$1
    shift
    said=$("$KAPPA_BIN" recall "$KAPPA_ROOT" "$key") || exit 1
    staged=$(mktemp -d)
    for pair in "$@"; do
      role=${pair%%=*}
      found=$(printf '%s' "$said" | python3 -c 'import json, sys; print(json.load(sys.stdin)["outputs"].get(sys.argv[1], ""))' "$role")
      [ -n "$found" ] || { rm -rf "$staged"; exit 1; }
      "$KAPPA_BIN" get "$KAPPA_ROOT" "$found" "$staged/$role" || { rm -rf "$staged"; exit 1; }
    done
    for pair in "$@"; do
      role=${pair%%=*} dir=${pair#*=}
      mkdir -p "$dir"
      tar -I zstd -xf "$staged/$role" -C "$dir"
      echo "$role from the κ store into $dir"
    done
    rm -rf "$staged"
    ;;
  dirs-put)
    # Each ROLE=DIR as it is, packed and stored, then the step KEY's memo naming them all.
    key=$1
    shift
    outputs=
    for pair in "$@"; do
      role=${pair%%=*} dir=${pair#*=}
      packed=$(mktemp)
      tar -I 'zstd -T0 -3' -cf "$packed" -C "$dir" .
      stored=$("$KAPPA_BIN" put "$KAPPA_ROOT" "$packed")
      echo "$role into the κ store: $stored, $(du -h "$packed" | cut -f1) compressed"
      rm -f "$packed"
      outputs="$outputs $role=$stored"
    done
    "$KAPPA_BIN" memo "$KAPPA_ROOT" "$key" $outputs
    ;;
  *)
    echo "usage: kappa.sh setup REPO | tree-key TREE | tree-get KEY TREE | tree-put KEY TREE" >&2
    exit 2
    ;;
esac
