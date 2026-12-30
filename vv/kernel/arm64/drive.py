"""Boots an arm64 machine under qemu-system-aarch64 and runs the crc16 unit's boundary test in it.

The machine: `-machine virt`, TCG, one Cortex-A57 (no BTI or pointer authentication, as the
in-repository arm64 core models), the kernel built from torvalds/linux, an initrd that loads the 17
units, Debian 13's arm64 root on virtio-mmio, a virtio-net and a 9p share. The script speaks to the
console only, as a person would: it logs in, waits for multi-user, mounts the share, loads the check
module and runs the ext4 exercise of the lockstep script (vv/kernel/exercise.script). Each step's
status is written to <out>/results.txt; what the guest printed is in <out>/console.txt. The script
decides nothing: the workflow compares two machines' results.

    python3 drive.py --kernel Image --initrd initrd.cpio --disk disk.img --share DIR --out DIR
"""
import argparse, os, re, select, subprocess, sys, time

p = argparse.ArgumentParser()
for name in ("kernel", "initrd", "disk", "share", "out"):
    p.add_argument("--" + name, required=True)
p.add_argument("--timeout", type=int, default=5400)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

qemu = ["qemu-system-aarch64", "-machine", "virt", "-accel", "tcg", "-cpu", "cortex-a57", "-smp", "1",
        "-m", "1024", "-nographic", "-no-reboot", "-monitor", "none", "-serial", "stdio",
        "-kernel", a.kernel, "-initrd", a.initrd,
        "-append", "console=ttyAMA0 root=/dev/vda rw rdinit=/init nokaslr systemd.default_device_timeout_sec=600 systemd.default_timeout_start_sec=600",
        "-drive", "if=none,id=root,format=raw,file=" + a.disk, "-device", "virtio-blk-device,drive=root",
        "-netdev", "user,id=net", "-device", "virtio-net-device,netdev=net",
        "-fsdev", "local,id=share,path=" + a.share + ",security_model=none",
        "-device", "virtio-9p-device,fsdev=share,mount_tag=share"]
print(" ".join(qemu), flush=True)
proc = subprocess.Popen(qemu, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
console = open(os.path.join(a.out, "console.txt"), "wb")
results = open(os.path.join(a.out, "results.txt"), "w")
seen = b""
start = time.time()


def wait(pattern, limit):
    """Read the console until `pattern` appears after what has been read; return its match."""
    global seen
    rx = re.compile(pattern.encode())
    mark = len(seen)
    deadline = time.time() + limit
    while True:
        m = rx.search(seen, mark)
        if m:
            seen = seen[m.end():]
            return m
        if time.time() > deadline or time.time() - start > a.timeout:
            raise SystemExit("timed out waiting for %r; the last of the console:\n%s" % (pattern, seen[-3000:].decode(errors="replace")))
        ready, _, _ = select.select([proc.stdout], [], [], 1.0)
        if ready:
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                raise SystemExit("the machine stopped before %r; the last of the console:\n%s" % (pattern, seen[-3000:].decode(errors="replace")))
            console.write(chunk)
            console.flush()
            sys.stdout.write(chunk.decode(errors="replace"))
            sys.stdout.flush()
            seen += chunk
            mark = max(0, mark)


def send(line):
    proc.stdin.write(line.encode() + b"\n")
    proc.stdin.flush()


def step(name, command, limit=900):
    # The marker is typed as NAME-""$? so that the echo of the line is not the marker.
    send(command + '; echo %s-""$?' % name)
    # Up to the line's end: a chunk that ends inside the number would otherwise cut it short.
    status = wait(r"\n%s-(\d+)\r?\n" % name, limit).group(1).decode()
    results.write("%s %s\n" % (name, status))
    results.flush()
    return status


units = wait(r"UNITS-LOADED (\d+)\r?\n", 1800).group(1).decode()
results.write("units-loaded %s\n" % units)
wait(r"login: ", 3600)
results.write("boot-seconds %d\n" % (time.time() - start))
send("root")
wait(r":~# ", 300)
send("stty -echo")
wait(r":~# ", 60)
step("MULTIUSER", "systemctl is-system-running --wait; systemctl is-active multi-user.target >/dev/null", 1800)
step("KERNEL", "uname -r; grep -E '^(crc16|ext4|virtio_mmio|virtio_blk|9pnet_virtio) ' /proc/modules")
step("SHARE", "mkdir -p /mnt/s && mount -t 9p -o trans=virtio,version=9p2000.L share /mnt/s")
step("LOADED", "insmod /mnt/s/crc16_check.ko")
step("SAVED", "dmesg | grep 'CRC16-CHECK' | sed 's/^\\[[^]]*\\] //' > /mnt/s/check.txt && grep -q 'CRC16-CHECK done' /mnt/s/check.txt")
step("MADE", "mke2fs -q -t ext4 -O ^metadata_csum,uninit_bg -U 0f0e0d0c-0b0a-4908-8706-050403020101 -E hash_seed=0f0e0d0c-0b0a-4908-8706-050403020101 /root/unit.img 32M")
step("MOUNTED", "mkdir -p /mnt/u; mount -o loop /root/unit.img /mnt/u")
step("WROTE", "cp -a /usr/share/common-licenses /etc /mnt/u/ ; sync; ls /mnt/u | wc -l; umount /mnt/u")
step("CHECKED", "e2fsck -fn /root/unit.img")
step("RECOUNTED", "mount -o loop,ro /root/unit.img /mnt/u && ls -R /mnt/u | wc -l && umount /mnt/u")
send("systemctl poweroff")
try:
    proc.wait(timeout=600)
except subprocess.TimeoutExpired:
    proc.kill()
results.write("seconds %d\n" % (time.time() - start))
results.close()
print("\n--- results"); print(open(os.path.join(a.out, "results.txt")).read())
