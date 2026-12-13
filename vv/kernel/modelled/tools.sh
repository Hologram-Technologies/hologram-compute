#!/bin/sh
# LexLean by name and hash, Lean by version: what the evaluator of the modelled trial needs.
# Expects LEXLEAN_TAG, LEXLEAN_REPOSITORY, LEXLEAN_BINARIES, LEXLEAN_BINARIES_SHA256,
# LEXLEAN_BIN_SHA256, LEAN_TOOLCHAIN and GH_TOKEN in the environment.
set -eu
mkdir -p "$HOME/lexlean-release" "$HOME/.local/bin" && cd "$HOME/lexlean-release"
gh release download "$LEXLEAN_TAG" -R "$LEXLEAN_REPOSITORY" -p "$LEXLEAN_BINARIES"
echo "$LEXLEAN_BINARIES_SHA256  $LEXLEAN_BINARIES" | sha256sum -c -
tar -xzf "$LEXLEAN_BINARIES"
bin=$(find . -path '*x86_64-unknown-linux-gnu/lexlean' -type f | head -1)
echo "$LEXLEAN_BIN_SHA256  $bin" | sha256sum -c -
install -m 755 "$bin" "$HOME/.local/bin/lexlean"
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -o elan-init.sh
sh elan-init.sh -y --default-toolchain none
"$HOME/.elan/bin/elan" toolchain install "$LEAN_TOOLCHAIN"
echo "$HOME/.local/bin" >> "$GITHUB_PATH"
echo "$HOME/.elan/bin" >> "$GITHUB_PATH"
