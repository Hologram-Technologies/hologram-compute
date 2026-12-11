#!/bin/sh
# The kernel's tree in the cache without its source: only what the build made. The source is
# fetched again by commit (a shallow fetch, about a minute), so the cache holds a few hundred MB
# less, and nothing in it is the kernel's own text.
#
#   tree.sh keep linux     before the cache is saved: the source the commit holds is taken out
#   tree.sh join linux     after the cache is restored: the source by commit, the build made newer
#   tree.sh kappa linux    the kept tree's κ, to check it after a restore
#
# keep needs the tree's .git; join leaves none, as the build left none (a .git would change the
# kernel's release string, and with it every unit's version magic).
set -eu
what=$1
tree=$2
cd "$tree"
case "$what" in
  keep)
    commit=$(git rev-parse HEAD)
    before=$(du -sm . | cut -f1)
    git ls-files -z | xargs -0 rm -f
    rm -rf .git
    find . -type d -empty -delete
    echo "$commit" > .hologram-commit
    echo "the tree kept: ${before} MB before, $(du -sm . | cut -f1) MB without the source"
    ;;
  join)
    commit=$(cat .hologram-commit)
    git init -q
    git fetch -q --depth 1 "${TREE_SOURCE:-https://github.com/torvalds/linux.git}" "$commit"
    git checkout -q -f FETCH_HEAD
    test "$(git rev-parse HEAD)" = "$commit"
    # What the build made is newer than every source, as it was when it was made.
    git ls-files -o -z | xargs -0 -r touch -h
    rm -rf .git
    echo "the tree joined: $(du -sm . | cut -f1) MB, source at $commit"
    ;;
  kappa)
    # The kept tree's κ: BLAKE3 over every file's BLAKE3 and path, and every link's target, in
    # one fixed order. A reader computes it again after restoring and refuses another.
    { find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r b3sum
      find . -type l -printf '%p -> %l\n' | LC_ALL=C sort; } | b3sum | cut -c1-64
    ;;
  *)
    echo "tree.sh keep|join|kappa DIR"; exit 2 ;;
esac
