#!/bin/sh
# Debian 13 "trixie" for arm64, made the way Hologram's x86-64 root is made: an arm64 copy of the base
# variant of shell/machine/debian/root.sh in the Hologram repository (which is not changed). The same
# snapshot archive, the same packages (with Debian's arm64 kernel in place of its amd64 one), the same
# hooks, the same fixed times, UUID and hash seed, one ext4 disk the machine sees as /dev/vda. The two
# differences: --architectures=arm64 and linux-image-arm64. Run on an arm64 host, so nothing is emulated.
# The desktop and splash variants are not copied.
#
#   sudo HERE=<Hologram>/shell/machine/debian sh vv/kernel/arm64/root.sh <out-folder>
#
# HERE is the folder of the original script: its net/ files are read from there, as the original does.
# Writes <out-folder>/vmlinuz, initrd.img, disk.img, root.tar, packages.txt and SHA256SUMS.
set -eu
out=${1:?out folder}
here=${HERE:?HERE must name shell/machine/debian in the Hologram repository}
snapshot=${SNAPSHOT:-20261201T000000Z}
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1796083200}
export E2FSPROGS_FAKE_TIME=$SOURCE_DATE_EPOCH
size=${DISK_SIZE:-1536M}
test "$(dpkg --print-architecture)" = arm64
uuid=0f0e0d0c-0b0a-4908-8706-050403020100
root=$(mktemp -d)
mkdir -p "$out"

mmdebstrap --variant=minbase --architectures=arm64 \
  --aptopt='Acquire::Check-Valid-Until "false"' \
  --include=systemd-sysv,udev,lz4,e2fsprogs,libarchive13t64,dbus,linux-image-arm64,initramfs-tools,kmod,login,passwd,iproute2,iputils-ping,procps,less,nano,ca-certificates,netbase,sudo,bash-completion \
  --customize-hook='echo holo-debian > "$1/etc/hostname"' \
  --customize-hook='printf "127.0.0.1 localhost\n127.0.1.1 holo-debian\n" > "$1/etc/hosts"' \
  --customize-hook='printf "UUID='"$uuid"' / ext4 rw,relatime,errors=remount-ro 0 1\n" > "$1/etc/fstab"' \
  --customize-hook='printf "virtio_mmio\nvirtio_blk\nvirtio_net\next4\n9p\n9pnet_virtio\n" >> "$1/etc/initramfs-tools/modules"' \
  --customize-hook='sed -i -e "s/^MODULES=.*/MODULES=list/" -e "s/^COMPRESS=.*/COMPRESS=lz4/" "$1/etc/initramfs-tools/initramfs.conf"' \
  --customize-hook='chroot "$1" systemctl mask apt-daily.timer apt-daily-upgrade.timer fstrim.timer e2scrub_all.timer dpkg-db-backup.timer' \
  --customize-hook='install -m 644 "'"$here"'/net/resolv.conf" "$1/etc/resolv.conf" && install -D -m 644 "'"$here"'/net/10-holospace.network" "$1/etc/systemd/network/10-holospace.network" && chroot "$1" systemctl enable systemd-networkd.service' \
  --customize-hook='install -D -m 755 "'"$here"'/net/holospace-trust" "$1/usr/local/sbin/holospace-trust"' \
  --customize-hook='chroot "$1" passwd -d root' \
  --customize-hook='rm -f "$1/etc/machine-id" "$1/var/lib/dbus/machine-id" && touch "$1/etc/machine-id"' \
  --customize-hook='chroot "$1" update-initramfs -u -k all' \
  --customize-hook='cp "$1"/boot/vmlinuz-* "'"$out"'/vmlinuz" && cp "$1"/boot/initrd.img-* "'"$out"'/initrd.img"' \
  --customize-hook='chroot "$1" dpkg-query -W -f "\${Package} \${Version}\n" > "'"$out"'/packages.txt"' \
  trixie "$root" \
  "deb [check-valid-until=no signed-by=/usr/share/keyrings/debian-archive-keyring.gpg] http://snapshot.debian.org/archive/debian/$snapshot trixie main" \
  "deb [check-valid-until=no signed-by=/usr/share/keyrings/debian-archive-keyring.gpg] http://snapshot.debian.org/archive/debian/$snapshot trixie-updates main" \
  "deb [check-valid-until=no signed-by=/usr/share/keyrings/debian-archive-keyring.gpg] http://snapshot.debian.org/archive/debian-security/$snapshot trixie-security main"

# As the original: the disk from a sorted tarball with every time at SOURCE_DATE_EPOCH, made by trixie's own
# mke2fs from the root itself.
tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --numeric-owner --format=pax \
  --pax-option=exthdr.name=%d/PaxHeaders/%f,delete=atime,delete=ctime \
  --exclude='./dev/*' -C "$root" -cf "$out/root.tar" .
mkdir -p "$root/run/disk"
mv "$out/root.tar" "$root/run/disk/root.tar"
truncate -s "$size" "$root/run/disk/disk.img"
chroot "$root" env E2FSPROGS_FAKE_TIME="$SOURCE_DATE_EPOCH" mke2fs -q -F -t ext4 -L root -U "$uuid" -E "hash_seed=$uuid" \
  -d /run/disk/root.tar /run/disk/disk.img
mv "$root/run/disk/disk.img" "$out/disk.img"
mv "$root/run/disk/root.tar" "$out/root.tar"
rm -rf "$root"
ls -l "$out"
( cd "$out" && sha256sum vmlinuz initrd.img disk.img root.tar > SHA256SUMS && cat SHA256SUMS && grep -E "^linux-image|^systemd |^e2fsprogs " packages.txt )
