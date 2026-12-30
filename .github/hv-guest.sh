#!/bin/bash
# Build a small Linux guest from this runner's kernel and run one flush check.
set -eu
mode=${1:?synced, mount, pin or wait}
sudo apt-get update
sudo apt-get install -y --no-install-recommends busybox-static cpio e2fsprogs gcc libc6-dev
guest="${RUNNER_TEMP}/hv-guest"
rm -rf "$guest"
mkdir -p "$guest/initrd/bin" "$guest/initrd/lib/modules" "$guest/initrd/proc" \
  "$guest/initrd/sys" "$guest/initrd/dev" "$guest/initrd/mnt" "$guest/mods/kernel"
kver=$(uname -r)
sudo cp "/boot/vmlinuz-$kver" "$guest/vmlinuz"
sudo chmod 644 "$guest/vmlinuz"
cp /bin/busybox "$guest/initrd/bin/busybox" 2>/dev/null || cp /usr/bin/busybox "$guest/initrd/bin/busybox"
ln -sf busybox "$guest/initrd/bin/sh"
python3 - "/lib/modules/$kver" "$guest" <<'PY'
import os, subprocess, sys, pathlib
moddir, guest = sys.argv[1], pathlib.Path(sys.argv[2])
want = ["virtio_mmio", "virtio_blk", "ext4", "crc32c_generic", "vmw_vsock_virtio_transport", "9p", "9pnet_virtio", "virtio_net"]
dep = pathlib.Path(moddir, "modules.dep").read_text().splitlines()
table = {}
for line in dep:
    if ":" not in line:
        continue
    left, right = line.split(":", 1)
    table[os.path.basename(left).split(".")[0]] = (left, right.split())
seen = []
def add(name):
    if name in seen or name not in table:
        return
    path, deps = table[name]
    for d in deps:
        add(os.path.basename(d).split(".")[0])
    seen.append(name)
for w in want:
    add(w)
order = []
dep_lines = []
for name in seen:
    path, deps = table[name]
    src = pathlib.Path(moddir, path)
    if str(src).endswith(".zst"):
        data = subprocess.check_output(["zstd", "-d", "-c", str(src)])
    elif str(src).endswith(".xz"):
        data = subprocess.check_output(["xz", "-d", "-c", str(src)])
    else:
        data = src.read_bytes()
    (guest / "initrd" / "lib" / "modules" / (name + ".ko")).write_bytes(data)
    dest = guest / "mods" / "kernel" / (name + ".ko")
    dest.write_bytes(data)
    order.append(name)
    dep_lines.append(f"kernel/{name}.ko: " + " ".join("kernel/" + os.path.basename(d).split(".")[0] + ".ko" for d in deps))
(guest / "initrd" / "modules.order").write_text("\n".join(order) + "\n")
(guest / "mods" / "modules.dep").write_text("\n".join(dep_lines) + "\n")
PY
cat > "$guest/init" <<'EOF'
#!/bin/sh
export PATH=/bin
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs dev /dev || true
if [ -f /modules.order ]; then
  while read -r m; do
    [ -n "$m" ] || continue
    insmod "/lib/modules/$m.ko" || true
  done < /modules.order
fi
i=0
while [ ! -b /dev/vda ] && [ $i -lt 50 ]; do
  i=$((i+1))
  sleep 0.1
done
if ! mount -t ext4 /dev/vda /mnt; then
  echo HV-MOUNT-FAIL
  sleep 3600
fi
echo HV-MOUNTED
mode=check
n=16
sync=0
for x in $(cat /proc/cmdline); do
  case "$x" in
    hv=*) mode=${x#hv=} ;;
    hvn=*) n=${x#hvn=} ;;
    hvsync=*) sync=${x#hvsync=} ;;
  esac
done
if [ "$mode" = write ]; then
  i=1
  while [ "$i" -le "$n" ]; do
    echo "record-$i" > "/mnt/f$i"
    if [ "$sync" = 1 ]; then
      sync
    fi
    echo "HV-WROTE $i"
    i=$((i+1))
  done
  echo HV-READY
  while true; do sleep 1; done
fi
i=1
while [ "$i" -le "$n" ]; do
  if [ -f "/mnt/f$i" ]; then
    echo "HV-HAVE $i $(cat /mnt/f$i)"
  fi
  i=$((i+1))
done
echo HV-CHECK-DONE
while true; do sleep 1; done
EOF
chmod +x "$guest/init"
cp "$guest/init" "$guest/initrd/init"
( cd "$guest/initrd" && find . | cpio -o -H newc > "$guest/initrd.img" )
dd if=/dev/zero of="$guest/disk.img" bs=1M count=64 status=none
mkfs.ext4 -F "$guest/disk.img" >/dev/null
echo "guest_fs=ext4"
tune2fs -l "$guest/disk.img" | grep -E 'Filesystem features|commit' || true
echo "ext4_default_commit_interval_s=5"
export HV_GUEST_VMLINUZ="$guest/vmlinuz"
export HV_GUEST_INITRD="$guest/initrd.img"
export HV_GUEST_DISK="$guest/disk.img"
if [ "$mode" = pin ]; then
  gcc -static -O2 -o "$guest/pin-init" "$RUNNER_TEMP/hv-pin-init.c"
  export HV_GUEST_INIT="$guest/pin-init"
else
  export HV_GUEST_INIT="$guest/init"
fi
export HV_GUEST_MODULES="$guest/mods/kernel"
case "$mode" in
  synced) cargo test -p hologram-hv --test kvm_flush --release -- --exact synced_guest_files_survive_sigkill --nocapture --test-threads=1 ;;
  mount) cargo test -p hologram-hv --test kvm_flush --release -- --exact guest_flush_mounts --nocapture --test-threads=1 ;;
  pin) cargo test -p hologram-hv --test kvm_flush_pin --release -- --exact guest_flush_mounts --nocapture --test-threads=1 ;;
  wait) cargo test -p hologram-hv --test kvm_flush --release -- --exact unsynced_guest_files_after_a_wait --nocapture --test-threads=1 ;;
esac
