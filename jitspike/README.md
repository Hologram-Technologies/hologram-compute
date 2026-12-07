# jitspike

A harness for the RISC-V block compiler spike in `crates/hologram-emulator/src/emulator/jit.rs`
(feature `jit`, wasm32 only). It is not part of the workspace and is not shipped.

It boots a devcontainer kernel and root disk on the emulator core to a shell prompt, then runs a
shell loop, with the interpreter or with the compiler, and reports guest instructions per second and
the SHA-256 of the machine snapshot after each phase. The snapshots are the check: the compiler must
give the same bytes as the interpreter.

## Run

```sh
# The kernel and the assembled root disk (not in the repository, about 290 MB). The directory holds
# the published holospaces files: emulator.mjs, emulator.wasm, kernel.gz, layer.tar.gz.
node dump.mjs <directory>

RUSTFLAGS="-C link-arg=--export-table -C link-arg=--growable-table" \
  cargo build --release --lib --target wasm32-unknown-unknown

node run.mjs          # interpreter
node run.mjs --jit    # compiler

# In Chromium, Firefox and WebKit (needs Playwright installed globally):
cp target/wasm32-unknown-unknown/release/jitspike.wasm spike.wasm
node browsers.mjs spike.wasm
```

`run.mjs` compares the boot snapshot with a SHA-256 pinned for the kernel and root layer published at
the time of writing; with other inputs, compare the interpreter's and the compiler's output instead.

## What the host provides

The emulator module imports two functions from `env`:

- `jit_grow(n)`: grow the module's exported function table by `n` slots and return the first.
- `jit_install(ptr, len, slot, count)`: compile the WebAssembly module at `ptr`, instantiate it with
  the emulator's memory and its two exported helpers (`jit_ld`, `jit_st`), and put its exports `"00"`,
  `"01"`, … in the table from `slot`.

The build needs the table exported and growable, hence the two linker arguments.
