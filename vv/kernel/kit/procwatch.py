"""Each Lean process's peak memory and lifetime, sampled from /proc (the image has no procps).

    python3 procwatch.py watch OUT [SECONDS]   sample every SECONDS (default 2) until killed
    python3 procwatch.py report OUT            one line a measure, for the run log

A process counts as Lean's when its command line names lean or lake. The memory is the
resident set (VmRSS); the peak of all Lean processes together is the largest sum seen in one
sample. Times are as sampled, so a process shorter than one sample may be missed.
"""
import json
import os
import sys
import time


def lean_processes():
    found = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as handle:
                words = handle.read().split(b"\0")
            name = os.path.basename(words[0].decode(errors="replace")) if words and words[0] else ""
            if name not in ("lean", "lake"):
                continue
            with open(f"/proc/{pid}/status", encoding="utf-8") as handle:
                rss = next((int(line.split()[1]) for line in handle if line.startswith("VmRSS:")), 0)
            found[pid] = (name, rss // 1024)
        except OSError:
            continue
    return found


def watch(out, every):
    seen, together = {}, 0
    while True:
        now = time.time()
        current = lean_processes()
        together = max(together, sum(rss for name, rss in current.values() if name == "lean"))
        for pid, (name, rss) in current.items():
            first, last, peak, _ = seen.get(pid, (now, now, 0, name))
            seen[pid] = (first, now, max(peak, rss), name)
        with open(out + ".tmp", "w", encoding="utf-8") as handle:
            json.dump({"together_mib": together, "processes": seen}, handle)
        os.replace(out + ".tmp", out)
        time.sleep(every)


def report(out):
    if not os.path.isfile(out):
        print("Lean processes: none sampled")
        return
    with open(out, encoding="utf-8") as handle:
        data = json.load(handle)
    lean = [(last - first, peak) for first, last, peak, name in data["processes"].values() if name == "lean"]
    if not lean:
        print("Lean processes: none sampled")
        return
    times = sorted(t for t, _ in lean)
    print(f"Lean processes: {len(lean)} sampled; one process's peak memory {max(p for _, p in lean)} MiB; "
          f"all at once at most {data['together_mib']} MiB; lifetimes (as sampled) shortest {times[0]:.0f} s, "
          f"median {times[len(times) // 2]:.0f} s, longest {times[-1]:.0f} s")


if __name__ == "__main__":
    if sys.argv[1] == "watch":
        watch(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 2.0)
    else:
        report(sys.argv[2])
