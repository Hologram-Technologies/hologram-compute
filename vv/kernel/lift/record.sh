#!/bin/sh
# Record the calls the lockstep workload makes of named kernel functions, in the kernel as built:
# nothing is replaced. One run a function. A function in a module is found by the guest's own
# symbol list once the module is loaded; a function built into the kernel is found in vmlinux.
#
#   record.sh WORKLOAD "NAME WHERE WATCHES" ...
#
# WHERE is a module's file name without .ko, or the word vmlinux. WATCHES is a comma-separated
# list of ARGUMENT:SIZE (bytes at the pointer in that argument, before and after), or a dash.
# Expects, in the current folder: oracle/ (vmlinux, .config, m/, all/), root/disk.img.zst,
# busybox/busybox, target/release/examples/lockstep. Writes recorded/.
set -eu
workload=$1; shift
here=$(dirname "$0")
script="$here/../units/$workload/exercise.script"
mkdir -p recorded
zstd -q -d -f root/disk.img.zst -o pristine.img
: > recorded/symbols.tsv
for target in "$@"; do
  set -- $target
  name=$1; where=$2; watched=$3
  watches=""
  if [ "$watched" != "-" ]; then
    for watch in $(echo "$watched" | tr ',' ' '); do watches="$watches --watch 0:$watch"; done
  fi
  echo "::group::$name"
  sudo rm -rf initrd && mkdir -p initrd/bin initrd/m
  cp busybox/busybox initrd/bin/busybox
  install -m 755 "$here/../kit/init" initrd/init
  cp oracle/m/*.ko initrd/m/
  cp oracle/.config initrd/m/config
  sed -n '/pub const MODULES/,/^];/p' crates/hologram-hv/src/boot.rs | grep -oE '[a-z0-9_]+[.]ko' | sed -e 's/[.]ko$//' -e 's/^crc32c_generic$/crc32c-cryptoapi/' > initrd/m/order
  echo "$name" > initrd/m/entries
  unit=""
  if [ "$where" = vmlinux ]; then
    # No module is watched, so the first program never stops to say where one is: the script's
    # six lines for that are left out, and the function's place is given from vmlinux.
    echo none > initrd/m/watched
    line=$(nm -S oracle/vmlinux | awk -v n="$name" '$4 == n && ($3 == "T" || $3 == "t")' | head -1)
    count=$(nm -S oracle/vmlinux | awk -v n="$name" '$4 == n && ($3 == "T" || $3 == "t")' | wc -l)
    if [ "$(nm oracle/vmlinux 2> /dev/null | wc -l)" = 0 ]; then echo "vmlinux carries no symbol list: cannot place $name"; exit 1; fi
    if [ -z "$line" ]; then
      echo "$name	$where	no symbol: the compiler left no function of this name	-" >> recorded/symbols.tsv
      echo "::endgroup::"; continue
    fi
    low=$(echo "$line" | cut -d' ' -f1); size=$(echo "$line" | cut -d' ' -f2)
    # Not the shell's arithmetic: a kernel address is above what it can hold, and the sum went wrong.
    high=$(python3 -c "import sys; print('%x' % (int(sys.argv[1], 16) + int(sys.argv[2], 16)))" "$low" "$size")
    echo "watching $low to $high"
    unit="--unit $low:$high --entry $low"
    echo "$name	$where	$low	$count symbol(s) of this name in vmlinux" >> recorded/symbols.tsv
    grep -v -x -e 'expect UNIT-LOADING' -e 'hold' -e 'send go' -e 'expect UNIT-DESCRIBED' -e 'probe' "$script" > run.script
  else
    file=$(find oracle/all -name "$where.ko" | head -1)
    count=0
    if [ -n "$file" ]; then count=$(nm "$file" | awk -v n="$name" '$3 == n && ($2 == "T" || $2 == "t")' | wc -l); fi
    if [ "$count" = 0 ]; then
      echo "$name	$where	no symbol: the compiler left no function of this name in ${file:-a module not found}	-" >> recorded/symbols.tsv
      echo "::endgroup::"; continue
    fi
    echo "$where" > initrd/m/watched
    cp "$script" run.script
  fi
  # For the recording only (the lockstep units keep the exercise as it is): one read of a kobject
  # attribute under /sys/kernel, just before the exercise's last step.
  python3 - run.script <<'PY'
import sys
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
at = next(i for i, line in enumerate(lines) if "EXERCISED-" in line and line.startswith("send"))
lines[at:at] = ['send cat /sys/kernel/uevent_seqnum; echo ATTRIBUTE-""$?', "expect ATTRIBUTE-0"]
open(sys.argv[1], "w", encoding="utf-8").write(chr(10).join(lines) + chr(10))
PY
  find initrd -exec touch -h -d @0 {} +
  sudo chown -R 0:0 initrd
  (cd initrd && find . | LC_ALL=C sort | sudo cpio --quiet -o -H newc --reproducible) > initrd.cpio
  cp pristine.img disk.img
  status=0
  # shellcheck disable=SC2086
  target/release/examples/lockstep --kernel oracle/vmlinux --initrd initrd.cpio --disk disk.img --ram-mib 1024 \
    --cmdline "console=ttyS0 root=/dev/vda rw rdinit=/init nokaslr random.trust_cpu=on pci=noacpi nmi_watchdog=0 init_on_free=1 systemd.default_device_timeout_sec=600 systemd.default_timeout_start_sec=600" \
    --budget 60000000000 $unit $watches --script run.script --out "recorded/$name" || status=$?
  echo "$status" > "recorded/$name.status"
  if [ "$where" != vmlinux ]; then
    address=$(grep -a 'UNIT-ENTRY' "recorded/$name.console" | head -1 | cut -d' ' -f2 | tr -d '\r')
    echo "$name	$where	${address:-not found in the guest's symbol list}	$count symbol(s) of this name in the module" >> recorded/symbols.tsv
  fi
  grep -a -c 'EXERCISED-done' "recorded/$name.console" > "recorded/$name.ended" || true
  grep -a 'UNIT-' "recorded/$name.console" | head -6 || true
  wc -l "recorded/$name.calls" || true
  # The console and the block list are not needed for the count and are not kept.
  rm -f "recorded/$name.console" "recorded/$name.blocks" "recorded/$name.coverage"
  echo "::endgroup::"
  echo "$name: ended with $status"
done
