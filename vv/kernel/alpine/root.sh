#!/bin/sh
# Alpine for x86-64 as Alpine ships it: its mini root file system, by version and by its bytes,
# and on top of it alpine-base (OpenRC, busybox, musl) and e2fsprogs, installed by Alpine's own
# apk, which verifies each package with the keys the mini root file system carries. Written as
# one ext4 disk the machine sees as /dev/vda. No kernel and no modules are in it: the kernel
# under test brings its own.
#
#   sh vv/kernel/alpine/root.sh <out-folder>
#
# writes <out-folder>/disk.img, <out-folder>/packages.txt (every package and its version) and
# <out-folder>/index/ (Alpine's signed package indexes the packages were taken from), and
# <out-folder>/tree.tar.zst: the root's files as one tar, sorted by name, every file at one fixed
# time and owner by number, so the same packages give the same bytes (the disk image itself is
# not byte for byte repeatable: mke2fs lays files out in the order the host lists them).
# root-kappa.sh names the whole by one κ, and the workflows check that κ, not the live repository.
# Needs docker, curl, sudo and mke2fs. ALPINE_VERSION and ALPINE_MINIROOTFS_SHA256 name the input.
set -eu
out=${1:?usage: root.sh <out-folder>}
version=${ALPINE_VERSION:?ALPINE_VERSION names the release}
sum=${ALPINE_MINIROOTFS_SHA256:?ALPINE_MINIROOTFS_SHA256 names its bytes}
branch=v${version%.*}
uuid=0f0e0d0c-0b0a-4908-8706-0504030201a1
mkdir -p "$out"
work=$(mktemp -d)

curl -fsSL --retry 5 -o "$work/mini.tar.gz" \
  "https://dl-cdn.alpinelinux.org/alpine/$branch/releases/x86_64/alpine-minirootfs-$version-x86_64.tar.gz"
echo "$sum  $work/mini.tar.gz" | sha256sum -c -

docker import "$work/mini.tar.gz" "alpine-root:$version" > /dev/null
docker rm -f alpine-root > /dev/null 2>&1 || true
docker run --name alpine-root "alpine-root:$version" /bin/sh -euc '
  apk update
  apk add alpine-base e2fsprogs
  # The indexes the packages came from, kept beside the root and out of it.
  mkdir -p /index && mv /var/cache/apk/APKINDEX.*.tar.gz /index/ && rm -rf /var/cache/apk/*
  # What a machine with a serial console needs of OpenRC, and no more.
  rc-update add devfs sysinit
  rc-update add dmesg sysinit
  rc-update add mdev sysinit
  rc-update add hostname boot
  rc-update add bootmisc boot
  rc-update add mount-ro shutdown
  rc-update add killprocs shutdown
  # A login on the serial console only; root has no password, as on Alpine before setup.
  sed -i -e "/^tty[0-9]*::/d" -e "/ttyS0::/d" /etc/inittab
  echo "ttyS0::respawn:/sbin/getty -L 0 ttyS0 vt100" >> /etc/inittab
  passwd -d root
  mkdir -p /boot
  apk info -v | sort > /packages.txt
'
docker export alpine-root > "$work/root.tar"
docker rm -f alpine-root > /dev/null

mkdir "$work/root"
sudo tar -xf "$work/root.tar" -C "$work/root"
sudo rm -f "$work/root/.dockerenv"
sudo mv "$work/root/packages.txt" "$out/packages.txt"
rm -rf "$out/index" && sudo mv "$work/root/index" "$out/index"
sudo chown -R "$(id -u)" "$out/packages.txt" "$out/index"
# The container's own name files are not Alpine's.
printf 'localhost\n' | sudo tee "$work/root/etc/hostname" > /dev/null
printf '127.0.0.1\tlocalhost\n' | sudo tee "$work/root/etc/hosts" > /dev/null
sudo sh -c ": > '$work/root/etc/resolv.conf'"

# apk's log holds the hour of the install: kept, empty, so two builds of one package set agree.
sudo sh -c ": > '$work/root/var/log/apk.log'"
# The top folder is the root's, not the runner's user.
sudo chown 0:0 "$work/root"
# One time on every file (the build's own edits would otherwise carry the hour they were made).
sudo find "$work/root" -exec touch -h -d @1764806400 {} +
sudo tar --sort=name --mtime=@1764806400 --numeric-owner --format=gnu -C "$work/root" -cf "$work/tree.tar" .
zstd -q -f -T0 "$work/tree.tar" -o "$out/tree.tar.zst"
rm -f "$out/disk.img"
truncate -s 512M "$out/disk.img"
sudo env E2FSPROGS_FAKE_TIME=1764806400 mke2fs -q -F -t ext4 -L root -U "$uuid" -E "hash_seed=$uuid" \
  -d "$work/root" "$out/disk.img"
sudo chown "$(id -u)" "$out/disk.img"
sudo rm -rf "$work"
ls -l "$out"
wc -l "$out/packages.txt"
