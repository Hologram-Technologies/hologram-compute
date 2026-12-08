"""The real-time loop: a changed crc16 unit answering in a running guest, with each stage timed.

Run from the job's workspace. It expects there:
  linux/        the kernel's kept build tree, with the kernel's own lib/crc/crc16.c
  oracle/       vmlinux
  live.cpio     the live machine's initrd (init, busybox)
  repo/         this repository
  model/        the model's repository, at the commit the unit is projected from
  unit-out/     crc16-model.ko as the lockstep legs of this run test it
  ask/          the asking module's sources

Part one has no model in it: the kernel's own source is edited on the host, compiled, and put into
the running guest by unloading and loading the unit, and by resuming a snapshot taken before any
unit was loaded. Part two starts from an edit to the model. It writes live.md and exits 1 if an
answer is not the one the build it came from must give.
"""
import base64
import hashlib
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.getcwd()
LINUX = os.path.join(ROOT, "linux")
CHECK = "bb3d"  # crc16 of the nine digits, as the model's theorem check_value states it
KBUILD = dict(os.environ, KBUILD_BUILD_TIMESTAMP="Thu Jan  1 00:00:00 UTC 1970", KBUILD_BUILD_USER="hologram",
              KBUILD_BUILD_HOST="oracle", KBUILD_BUILD_VERSION="1")
HOME = os.environ["HOME"]
RUSTC = os.path.join(HOME, ".cargo/bin/rustc")
rows = []      # (part, way, what changed, stage times, answer)
notes = []
failed = []


def sh(command, cwd=ROOT, env=None, check=True):
    began = time.monotonic()
    done = subprocess.run(["sh", "-euc", command], cwd=cwd, env=env or os.environ, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    took = time.monotonic() - began
    if check and done.returncode != 0:
        print(done.stdout[-6000:])
        raise SystemExit(f"failed: {command}")
    return took, done.stdout, done.returncode


def digest(path):
    data = open(path, "rb").read()
    blake = subprocess.run(["b3sum", "--no-names", path], stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
    return hashlib.sha256(data).hexdigest(), blake, len(data)


class Guest:
    """A machine under KVM. The host and the guest share one directory over 9p: a command is a file
    the host puts there, and its output and exit status are files the guest writes back. The guest
    looks for the next command every 5 ms and the host for its answer every 2 ms; both are inside
    every time measured here."""
    count = 0

    def __init__(self, incoming=None, hold=False):
        Guest.count += 1
        self.name = f"guest{Guest.count}"
        self.share = f"/tmp/{self.name}.share"
        os.makedirs(self.share)
        shutil.copy(os.path.join(ROOT, "ask/ask.ko"), os.path.join(self.share, "ask.ko"))
        self.monitor_path = f"/tmp/{self.name}.monitor"
        append = "console=ttyS0 rdinit=/init nokaslr nmi_watchdog=0" + (" live.hold" if hold else "")
        arguments = ["qemu-system-x86_64", "-M", "microvm", "-enable-kvm", "-cpu", "host", "-m", "512",
                     "-display", "none", "-no-reboot", "-nodefaults",
                     "-kernel", "oracle/vmlinux", "-initrd", "live.cpio", "-append", append,
                     "-serial", "stdio",
                     "-fsdev", f"local,id=share,path={self.share},security_model=none",
                     "-device", "virtio-9p-device,fsdev=share,mount_tag=host",
                     "-monitor", f"unix:{self.monitor_path},server=on,wait=off"]
        if incoming:
            arguments += ["-incoming", f"exec:cat {incoming}"]
        self.began = time.monotonic()
        self.process = subprocess.Popen(arguments, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.monitor = self.connect(self.monitor_path)
        self.text = b""
        self.asked = 0
        self.read_monitor()

    @staticmethod
    def connect(path):
        for _ in range(400):
            try:
                link = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                link.connect(path)
                return link
            except OSError:
                time.sleep(0.005)
        raise SystemExit(f"no socket at {path}")

    def read_monitor(self):
        seen = b""
        self.monitor.settimeout(30)
        while not seen.endswith(b"(qemu) "):
            piece = self.monitor.recv(65536)
            if not piece:
                break
            seen += piece
        return seen.decode("utf-8", "replace")

    def tell_monitor(self, line):
        self.monitor.sendall(line.encode() + b"\n")
        return self.read_monitor()

    def drain(self, seconds=0):
        ready, _, _ = select.select([self.process.stdout], [], [], seconds)
        if ready:
            piece = os.read(self.process.stdout.fileno(), 65536)
            if not piece:
                self.stop(f"{self.name}: the console closed")
            self.text += piece

    def stop(self, why):
        sys.stdout.write(self.text[-3000:].decode("utf-8", "replace"))
        open(os.path.join(ROOT, f"live-{self.name}.console"), "wb").write(self.text)
        raise SystemExit(why)

    def wait(self, pattern, seconds, since=0):
        """Wait for the guest's console to say something."""
        deadline = time.monotonic() + seconds
        expression = re.compile(pattern)
        while True:
            found = expression.search(self.text, since)
            if found:
                return found
            left = deadline - time.monotonic()
            if left <= 0:
                self.stop(f"{self.name}: no {pattern!r} on the console in {seconds} s")
            self.drain(min(left, 0.5))

    def say(self, command, seconds=120):
        """Give the guest a command; return what it printed and its exit status."""
        self.asked += 1
        tag = self.asked
        fresh = os.path.join(self.share, f"cmd-{tag}.new")
        open(fresh, "w", newline="\n").write(command + "\n")
        os.rename(fresh, os.path.join(self.share, f"cmd-{tag}"))
        status = os.path.join(self.share, f"status-{tag}")
        deadline = time.monotonic() + seconds
        while not os.path.exists(status):
            if time.monotonic() > deadline:
                self.stop(f"{self.name}: no answer to command {tag} in {seconds} s: {command[:120]}")
            self.drain(0)
            time.sleep(0.002)
        said = open(os.path.join(self.share, f"out-{tag}"), encoding="utf-8", errors="replace").read()
        return said, int(open(status).read().split()[0])

    def put(self, host_path, guest_path):
        """Give the guest a file through the share and have it say the SHA-256 of its own copy."""
        shutil.copy(host_path, os.path.join(self.share, "incoming"))
        said, status = self.say(f"cp /host/incoming {guest_path} && sha256sum {guest_path}")
        found = re.search(r"\b([0-9a-f]{64})\b", said)
        if status != 0 or not found:
            self.stop(f"{self.name}: no digest for {guest_path}: {said!r}")
        return found.group(1)

    def load_and_ask(self, unload_first):
        """Load /live.ko as the crc16 unit and ask it. Returns the answer, or None with what was said."""
        before = "rmmod crc16; " if unload_first else ""
        said, _ = self.say(before + "insmod /live.ko && insmod /host/ask.ko && rmmod ask; "
                           "dmesg | grep LIVE-ANSWER | tail -n 1 | sed 's/.*LIVE-ANSWER/GOT/'; "
                           "grep -c '^crc16 ' /proc/modules")
        found = re.search(r"GOT ([0-9a-f]{4})", said)
        return (found.group(1) if found else None), said

    def close(self):
        self.drain(0)
        try:
            self.tell_monitor("quit")
        except OSError:
            pass
        self.process.wait(timeout=30)
        open(os.path.join(ROOT, f"live-{self.name}.console"), "wb").write(self.text)


def expect(label, got, want_check):
    """An answer must be the check value exactly when its build is meant to compute crc16."""
    ok = (got == CHECK) if want_check else (got is not None and got != CHECK)
    if not ok:
        failed.append(f"{label}: answered {got}, which is {'not ' if want_check else ''}the check value {CHECK}")
    return ok


# The workload in flight across a swap: a checksum of 1,500 MiB of zeros, on the guest's one processor.
WORK = "dd if=/dev/zero bs=1M count=1500 2>/dev/null | sha256sum"
work_expected = None
in_flight = []
work_same = []


def reload(guest, unit, label, changed, want_check, stages, part, loaded_before=True):
    guest.say(f"rm -f /work.out; ({WORK} > /work.out; echo finished >> /work.out) &")
    began = time.monotonic()
    sha = guest.put(unit, "/live.ko")
    answer, said = guest.load_and_ask(loaded_before)
    took = time.monotonic() - began
    said, _ = guest.say("cat /work.out 2>/dev/null; echo")
    in_flight.append("finished" not in said)
    for _ in range(300):
        if "finished" in said:
            break
        time.sleep(0.5)
        said, _ = guest.say("cat /work.out 2>/dev/null; echo")
    work_same.append((said.split() or ["none"])[0] == work_expected)
    host_sha, blake, size = digest(unit)
    if sha != host_sha:
        failed.append(f"{label}: the guest read {sha}, the host built {host_sha}")
    expect(label, answer, want_check)
    stages = dict(stages, **{"into the guest, loaded and answering": took})
    rows.append((part, "unload and load", changed, stages, answer, blake, sha, size))
    return answer


# ---------------------------------------------------------------- the host's builds

def build_kernels_own(changed):
    """Compile lib/crc/crc16.c as it stands in the tree. Returns (seconds, path of the stripped unit)."""
    took, _, _ = sh("make LLVM=1 LOCALVERSION= lib/crc/crc16.ko", cwd=LINUX, env=KBUILD)
    out = os.path.join(ROOT, f"live-{changed}.ko")
    sh(f"cp lib/crc/crc16.ko {out} && llvm-strip --strip-debug {out}", cwd=LINUX)
    return took, out


MODEL = os.path.join(ROOT, "model/units/crc16")
MODEL_TEXT = os.path.join(MODEL, "src/Crc16.lex.tex")


def project_model():
    """Model text to projected Rust. Returns (stage times, path of the projected text) or (times, None, said)."""
    times = {}
    took, said, status = sh("rm -f lexlean.lock && lexlean lock", cwd=MODEL, check=False)
    times["lock"] = took
    if status != 0:
        return times, None, said
    took, said, status = sh("lexlean check", cwd=MODEL, check=False)
    times["check (Lean reads the model and its theorems)"] = took
    if status != 0:
        return times, None, said
    sh("lexlean production targets > targets.json", cwd=MODEL)
    found = set()

    def walk(node):
        if isinstance(node, dict):
            if node.get("id") == "rust-core" and "digest" in node:
                found.add(node["digest"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.load(open(os.path.join(MODEL, "targets.json"))))
    assert len(found) == 1, found
    request = {"spec": "lexlean/production-request/2",
               "roots": [{"root": "KernelUnit.Crc16.byteStep", "package": {"name": "crc16_model", "version": "0.1.0"},
                          "targets": [{"id": "rust-core", "digest": found.pop()}]}]}
    json.dump(request, open(os.path.join(MODEL, "request.json"), "w"), separators=(",", ":"))
    took, said, status = sh("rm -rf .lexlean/production && lexlean production build --request request.json", cwd=MODEL, check=False)
    times["project (with its certificates)"] = took
    if status != 0:
        return times, None, said
    _, where, _ = sh("find .lexlean/production -mindepth 1 -maxdepth 1 -type d", cwd=MODEL)
    bundle = where.strip().splitlines()
    assert len(bundle) == 1, bundle
    return times, os.path.join(MODEL, bundle[0], "packages/rust-core/crc16_model/src/lib.rs"), ""


def build_from_model(projected, changed):
    """Projected text to a unit. Returns (stage times, path of the stripped unit)."""
    times = {}
    sh(f"rm -rf unit && mkdir unit && cp repo/vv/kernel/units/crc16/boundary.rs repo/vv/kernel/units/crc16/table.rs unit/ "
       f"&& cp {projected} unit/crc16_model.rs")
    took, _, _ = sh(f"{RUSTC} --edition 2021 --crate-type lib --crate-name crc16_model --emit obj --target x86_64-unknown-none "
                    "-C opt-level=3 -C codegen-units=1 -C panic=abort -C relocation-model=static -C code-model=kernel "
                    "-C debuginfo=0 boundary.rs -o crc16_model.o && test -z \"$(llvm-nm -u crc16_model.o)\" "
                    f"&& {RUSTC} --edition 2021 -C opt-level=1 -C linker=clang table.rs -o table && ./table > crc16_table.h",
                    cwd=os.path.join(ROOT, "unit"))
    times["rustc (the unit's object and its table)"] = took
    took, _, _ = sh("cp ../unit/crc16_table.h lib/crc/crc16_table.h && cp ../unit/crc16_model.o lib/crc/crc16_model.o_shipped "
                    "&& cp ../unit/boundary.rs lib/crc/crc16_unit_boundary.rs.txt && cp ../unit/crc16_model.rs lib/crc/crc16_unit_model.rs.txt "
                    "&& make LLVM=1 LOCALVERSION= lib/crc/crc16.ko", cwd=LINUX, env=KBUILD)
    times["the kernel's build of the unit"] = took
    out = os.path.join(ROOT, f"live-{changed}.ko")
    sh(f"cp lib/crc/crc16.ko {out} && llvm-strip --strip-debug {out}", cwd=LINUX)
    return times, out


def edit(path, old, new):
    text = open(path, encoding="utf-8", newline="").read()
    assert text.count(old) == 1, (old, text.count(old))
    open(path, "w", encoding="utf-8", newline="").write(text.replace(old, new))


def drop_theorem(path, name):
    text = open(path, encoding="utf-8", newline="").read()
    found = re.search(r"theorem\{\r?\n  name: " + re.escape(name) + r",.*?\r?\n\}\r?\n\r?\n?", text, re.S)
    assert found, name
    open(path, "w", encoding="utf-8", newline="").write(text[:found.start()] + text[found.end():])


# ---------------------------------------------------------------- part one: no model in it

began = time.monotonic()
guest = Guest()
guest.wait(rb"LIVE-READY", 120)
cold = time.monotonic() - guest.began
notes.append(f"A machine from nothing to its shell: {cold:.2f} s (QEMU started, kernel booted, first program ready).")

_, said, _ = sh(WORK)
work_expected = said.split()[0]

took, unit = build_kernels_own("kernels-own")
first = reload(guest, unit, "the kernel's own unit", "nothing (the kernel's own source)", True,
               {"the kernel's build of the unit": took}, "No model", loaded_before=False)

sh("cp lib/crc/crc16.c /tmp/crc16.c && test \"$(grep -c 0xC0C1 lib/crc/crc16.c)\" = 1 && sed -i 's/0xC0C1/0xC0C0/' lib/crc/crc16.c", cwd=LINUX)
took, changed_unit = build_kernels_own("kernels-own-changed")
reload(guest, changed_unit, "the kernel's source with one table entry changed", "one table entry, by one bit", False,
       {"the kernel's build of the unit": took}, "No model")
sh("cp /tmp/crc16.c lib/crc/crc16.c", cwd=LINUX)
took, unit = build_kernels_own("kernels-own-again")
reload(guest, unit, "the kernel's source put back", "the entry put back", True,
       {"the kernel's build of the unit": took}, "No model")

# A snapshot of a machine with no unit loaded, and a unit loaded into each of two machines resumed from it.
# The machine is stopped before it mounts the share: QEMU refuses to snapshot a mounted 9p share.
def snapshot_and_resume():
    early = Guest(hold=True)
    early.wait(rb"LIVE-HOLDING", 120)
    early.tell_monitor("stop")
    snap_began = time.monotonic()
    said = early.tell_monitor('migrate "exec:cat > /tmp/before-unit.snapshot"')
    for _ in range(600):
        state = early.tell_monitor("info migrate")
        if "completed" in state:
            break
        if "failed" in state:
            raise SystemExit("the snapshot was refused: " + " ".join((said + state).split())[:400])
        time.sleep(0.05)
    else:
        raise SystemExit("the snapshot was not written")
    snap_took = time.monotonic() - snap_began
    early.close()
    notes.append(f"The snapshot before any unit is loaded: {os.path.getsize('/tmp/before-unit.snapshot')} bytes, written in {snap_took:.2f} s.")
    for label, path, want in (("resumed, the changed unit", changed_unit, False), ("resumed, the kernel's own unit", unit, True)):
        resumed = Guest(incoming="/tmp/before-unit.snapshot", hold=True)
        for _ in range(2000):
            resumed.tell_monitor("cont")
            if "running" in resumed.tell_monitor("info status"):
                break
            time.sleep(0.005)
        else:
            raise SystemExit("the resumed machine did not run")
        running = time.monotonic() - resumed.began
        resumed.wait(rb"LIVE-READY", 120)
        sha = resumed.put(path, "/live.ko")
        answer, said = resumed.load_and_ask(False)
        took = time.monotonic() - resumed.began
        host_sha, blake, size = digest(path)
        if sha != host_sha:
            failed.append(f"{label}: the guest read {sha}, the host built {host_sha}")
        expect(label, answer, want)
        rows.append(("No model", "resume a snapshot, then load", "the changed unit" if not want else "the kernel's own unit",
                     {"the machine resumed and running": running,
                      "its share mounted, the unit into the guest, loaded and answering": took - running},
                     answer, blake, sha, size))
        resumed.close()


try:
    snapshot_and_resume()
except SystemExit as stopped:
    failed.append(f"resume from a snapshot: {stopped}")
    notes.append(f"Resume from a snapshot: not measured. {stopped}")

_, said, _ = sh("grep -c 'CONFIG_LIVEPATCH=y' .config || true; grep -c 'CONFIG_DYNAMIC_FTRACE=y' .config || true; "
                "grep -c 'CONFIG_MODULE_UNLOAD=y' .config || true", cwd=LINUX)
livepatch, ftrace, unload = said.split()
notes.append(f"Live patching: not run. This configuration has CONFIG_LIVEPATCH=y on {livepatch} lines and "
             f"CONFIG_DYNAMIC_FTRACE=y on {ftrace} (CONFIG_MODULE_UNLOAD=y on {unload}); the kernel's live patching needs both.")

# ---------------------------------------------------------------- part two: from the model

# In this copy of the tree only: the kernel's own crc16 gives way to the unit's boundary, as the unit job does it.
sh("rm lib/crc/crc16.c && cp ../repo/vv/kernel/units/crc16/crc16_glue.c lib/crc/crc16_glue.c "
   "&& { echo 'source_lib/crc/crc16_model.o := lib/crc/crc16_unit_boundary.rs.txt'; echo 'deps_lib/crc/crc16_model.o := \\'; "
   "echo '  lib/crc/crc16_unit_model.rs.txt \\'; } > lib/crc/.crc16_model.o.cmd "
   "&& printf '%s\\n' 'crc16-y := crc16_glue.o crc16_model.o' >> lib/crc/Makefile", cwd=LINUX)


def from_model(label, changed, want_check):
    times, projected, said = project_model()
    if projected is None:
        return times, said
    more, unit = build_from_model(projected, re.sub(r"[^a-z]+", "-", label))
    times.update(more)
    reload(guest, unit, label, changed, want_check, times, "From the model")
    return times, unit


_, model_unit = from_model("the model as it is", "nothing (the model as it is)", True)
tested_sha, tested_blake, tested_size = digest("unit-out/crc16-model.ko")
live_sha, live_blake, live_size = digest(model_unit)
notes.append(f"The unit this run's lockstep legs test: BLAKE3 {tested_blake}, {tested_size} bytes. The unit built here from the "
             f"same model: BLAKE3 {live_blake}, {live_size} bytes. They are {'the same bytes' if tested_sha == live_sha else 'not the same bytes'}.")

edit(MODEL_TEXT, "(parityStep (prim bit_xor crc byte : UInt16))", "(parityStep (prim bit_xor byte crc : UInt16))")
from_model("the model with one expression's operands exchanged", "an edit that changes no answer", True)

edit(MODEL_TEXT, "(49153 : UInt16)", "(49152 : UInt16)")
times, said = from_model("the model with one constant changed", "one constant, by one bit", False)
if isinstance(said, str) and not said.endswith(".ko"):
    first_error = next((line for line in said.splitlines() if line.startswith("error")), said.strip().splitlines()[-1] if said.strip() else "")
    spent = sum(times.values())
    notes.append(f"The model with one constant changed by one bit was refused in {spent:.1f} s, before any code was written: `{first_error[:300]}`. "
                 "Its own theorems state the check value and the two forms' agreement, and the changed model contradicts them.")
    drop_theorem(MODEL_TEXT, "parity_form_is_bitwise_on_a_byte")
    drop_theorem(MODEL_TEXT, "check_value")
    from_model("the changed model without its two theorems", "one constant, by one bit, and the two theorems taken out", False)
else:
    failed.append("the model with one constant changed was accepted with its theorems in place")

notes.append(f"A workload (SHA-256 of 1,500 MiB of zeros, which does not call the unit) was started before each of the {len(in_flight)} "
             f"swaps by unloading and loading: still running when the new unit answered in {sum(in_flight)} of them, and its answer "
             f"the host's own for the same bytes in {sum(work_same)} of them. The swap's time is measured with it running.")
if not all(work_same):
    failed.append("a workload's answer changed across a swap")
if not all(in_flight):
    failed.append("a workload had finished before its swap did, so that swap was not made with work in flight")
said, _ = guest.say("sha256sum /live.ko; cat /proc/modules")
notes.append("What the machine says it is running at the end: `" + " | ".join(line.strip() for line in said.strip().splitlines()[:3]) + "`.")
guest.close()

# ---------------------------------------------------------------- the report

with open("live.md", "w", encoding="utf-8") as out:
    out.write("| Part | Way | What changed | Stage | Seconds | Answer | Unit (BLAKE3, first 16) | Bytes |\n|---|---|---|---|---|---|---|---|\n")
    for part, way, changed, stages, answer, blake, sha, size in rows:
        total = sum(stages.values())
        for stage, took in stages.items():
            out.write(f"| {part} | {way} | {changed} | {stage} | {took:.3f} | | | |\n")
        out.write(f"| {part} | {way} | {changed} | **all stages** | **{total:.3f}** | {answer} | {blake[:16]} | {size} |\n")
    out.write("\n")
    for note in notes:
        out.write(f"- {note}\n")
    out.write(f"\nThe whole of this took {time.monotonic() - began:.0f} s.\n")
    if failed:
        out.write("\nNot as it must be:\n")
        for line in failed:
            out.write(f"- {line}\n")
print(open("live.md", encoding="utf-8").read())
sys.exit(1 if failed else 0)
