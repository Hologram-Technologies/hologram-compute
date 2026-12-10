#!/bin/sh
# The kernel's tree in the cache without its source: only what the build made. The source is
# fetched again by commit (a shallow fetch, about a minute), so the cache holds a few hundred MB
# less, and nothing in it is the kernel's own text.
#
#   tree.sh keep linux     before the cache is saved: the source the commit holds is taken out
#   tree.sh join linux     after the cache is restored: the source by commit, the build made newer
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
    find . -path ./.git -prune -o -type d -empty -delete
    rm -rf .git
    echo "$commit" > .hologram-commit
    echo "the tree kept: ${before} MB before, $(du -sm . | cut -f1) MB without the source"
    ;;
  join)
    commit=$(cat .hologram-commit)
    git init -q
    git fetch -q --depth 1 https://github.com/torvalds/linux.git "$commit"
    git checkout -q -f FETCH_HEAD
    test "$(git rev-parse HEAD)" = "$commit"
    # What the build made is newer than every source, as it was when it was made.
    git ls-files -o -z | xargs -0 -r touch -h
    rm -rf .git
    echo "the tree joined: $(du -sm . | cut -f1) MB, source at $commit"
    ;;
  *)
    echo "tree.sh keep|join DIR"; exit 2 ;;
esac
