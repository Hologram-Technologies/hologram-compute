#!/bin/sh
# Boot the pinned Alpine arm64 guest on this Mac and print pass or fail plus boot time.
# Ad-hoc codesign only: no certificate. Nested CI runners may refuse the hypervisor.
set -eu
cd "$(dirname "$0")/.."

PIN_DIR="${HV_MAC_PIN:-/tmp/hologram-hv-mac}"
STORE="${HV_MAC_STORE:-/tmp/hologram-hv-mac-store}"
DISK_DIR="${HV_MAC_DISK_DIR:-/tmp/hologram-hv-mac-disk}"
WORKDIR="${HV_MAC_WORK:-/tmp/hologram-hv-mac-work}"

# Alpine 3.25.1 aarch64, pinned.
KERNEL_URL="https://dl-cdn.alpinelinux.org/alpine/v3.25/releases/aarch64/netboot/vmlinuz-virt"
INITRD_URL="https://dl-cdn.alpinelinux.org/alpine/v3.25/releases/aarch64/netboot/initramfs-virt"
KERNEL_SHA="76c75d9e2f489ff3616ab70108891d4a5966e5dd96065a4bd17f0738c213e85a"
INITRD_SHA="bcb5d2b6662334fe1aaa75b1d04e0a7f66215bc8594b6f25e2c112c1b28dc2be"
LINE="console=ttyAMA0 rdinit=/usr/bin/sh panic=-1"

fail() { echo "fail $*"; exit 1; }

[ "$(uname -s)" = Darwin ] || fail "this script runs on a Mac"
[ "$(uname -m)" = arm64 ] || fail "this slice boots arm64 Linux on Apple silicon, not on $(uname -m)"

mkdir -p "$PIN_DIR" "$STORE" "$DISK_DIR" "$WORKDIR"
fetch() {
  url=$1 dest=$2 sha=$3
  if [ ! -f "$dest" ]; then
    curl -fsSL "$url" -o "$dest"
  fi
  echo "$sha  $dest" | shasum -a 256 -c - >/dev/null || fail "checksum $dest"
}
fetch "$KERNEL_URL" "$PIN_DIR/vmlinuz-virt" "$KERNEL_SHA"
fetch "$INITRD_URL" "$PIN_DIR/initramfs-virt" "$INITRD_SHA"

# A 16 MiB FAT16 disk the guest mounts; no extra tools.
python3 - "$PIN_DIR/disk.img" <<'PY'
import struct, sys
path = sys.argv[1]
size = 16 * 1024 * 1024
bps, spc, reserved, fats, root_ents, media = 512, 4, 1, 2, 512, 0xF8
total = size // bps
root_secs = (root_ents * 32 + bps - 1) // bps
fat_secs = 32
img = bytearray(size)
img[0:3] = b"\xeb\x3c\x90"
img[3:11] = b"HOLOGRAM"
struct.pack_into("<H", img, 11, bps)
img[13] = spc
struct.pack_into("<H", img, 14, reserved)
img[16] = fats
struct.pack_into("<H", img, 17, root_ents)
struct.pack_into("<H", img, 19, total)
img[21] = media
struct.pack_into("<H", img, 22, fat_secs)
struct.pack_into("<H", img, 24, 32)
struct.pack_into("<H", img, 26, 1)
img[510:512] = b"\x55\xaa"
fat = reserved * bps
for i in range(fats):
    base = fat + i * fat_secs * bps
    img[base] = media
    img[base + 1] = 0xFF
    img[base + 2] = 0xFF
open(path, "wb").write(img)
PY

echo "building hv"
cargo build -p hologram-hv --release --bin hv
BIN=target/release/hv
codesign --sign - --entitlements crates/hologram-hv/hvf.entitlements --force "$BIN"

echo "import"
"$BIN" mac-import --store "$STORE" --kernel "$PIN_DIR/vmlinuz-virt" --initrd "$PIN_DIR/initramfs-virt" \
  --disk "$PIN_DIR/disk.img" --line "$LINE" --base-out "$WORKDIR/base"

BASE=$(cat "$WORKDIR/base")
echo "boot"
START=$(python3 -c 'import time; print(time.time())')
"$BIN" mac-boot --store "$STORE" --base "$BASE" --disk "$PIN_DIR/disk.img" --disk-dir "$DISK_DIR" \
  --cmd 'modprobe virtio_mmio; modprobe virtio_blk; modprobe fat; modprobe vfat; mkdir -p /mnt; mount -t vfat /dev/vda /mnt; echo hologram-mac > /mnt/persist.txt; sync; cat /mnt/persist.txt' \
  | tee "$WORKDIR/first"
END=$(python3 -c 'import time; print(time.time())')
BOOT_MS=$(python3 -c "print(int(($END-$START)*1000))")

grep -q hologram-mac "$WORKDIR/first" || fail "first boot did not write the file; boot_ms $BOOT_MS"

echo "boot again"
"$BIN" mac-boot --store "$STORE" --base "$BASE" --disk "$PIN_DIR/disk.img" --disk-dir "$DISK_DIR" \
  --cmd 'modprobe virtio_mmio; modprobe virtio_blk; modprobe fat; modprobe vfat; mkdir -p /mnt; mount -t vfat /dev/vda /mnt; cat /mnt/persist.txt' \
  | tee "$WORKDIR/second"
grep -q hologram-mac "$WORKDIR/second" || fail "second boot did not find the file; boot_ms $BOOT_MS"

echo "pass boot_ms $BOOT_MS"
