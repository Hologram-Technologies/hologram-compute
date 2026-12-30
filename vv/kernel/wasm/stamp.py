#!/usr/bin/env python3
"""Runs a command and copies its output, each line prefixed with the seconds since the command
started; at the end prints the command's exit status and the largest resident memory any of its
processes reached (the operating system's own count, getrusage of the children).

    stamp.py LOG -- COMMAND [ARGUMENTS...]
"""
import resource
import subprocess
import sys
import time

log_path = sys.argv[1]
assert sys.argv[2] == "--", "usage: stamp.py LOG -- COMMAND..."
command = sys.argv[3:]

began = time.monotonic()
with open(log_path, "w") as log:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for raw in process.stdout:
        line = "%9.3f %s" % (time.monotonic() - began, raw.decode("utf-8", "replace").rstrip("\r\n"))
        log.write(line + "\n")
        print(line, flush=True)
    status = process.wait()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    tail = "%9.3f [stamp] exit %d, largest resident memory %d KiB" % (
        time.monotonic() - began, status, usage.ru_maxrss)
    log.write(tail + "\n")
    print(tail, flush=True)
sys.exit(status)
