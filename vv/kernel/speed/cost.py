"""Judge the speed runs' answers and lay their times beside each other.

usage: cost.py EXPECTED.txt DIRECTORY

EXPECTED.txt holds `crc16 xxxx` and `crc32c xxxxxxxx`: what the units' models
answer for the 256 MiB (expected.rs). DIRECTORY holds four consoles: the
emulator's and KVM's, each with the kernel's units and with the models'. Every
answer on every console must be the model's; otherwise this exits 1. The table
it prints is the nanoseconds each machine's own clock counted.
"""
import re
import sys

expected = dict(line.split() for line in open(sys.argv[1]) if line.strip())
assert set(expected) == {"crc16", "crc32c"}, expected
line = re.compile(r"SPEED (crc16|crc32c) (\d+) bytes (\d+) ns answer ([0-9a-f]+)")
machine = re.compile(r"SPEED-MACHINE sse4_2 (\d) pclmulqdq (\d)")

took = {}
features = {}
wrong = 0
for where in ("emulator", "kvm"):
    for units in ("kernel", "model"):
        text = open(f"{sys.argv[2]}/{where}-{units}.console", "rb").read().decode("utf-8", "replace")
        found = line.findall(text)
        assert len(found) == 2, f"{where}-{units}: {len(found)} SPEED lines, not 2"
        assert "UNIT-FAILED" not in text and "AFTER-FAILED" not in text, f"{where}-{units}: a unit was refused"
        features[where] = machine.search(text).groups()
        for unit, count, ns, answer in found:
            assert int(count) == 268435456, count
            took[(where, units, unit)] = int(ns)
            if answer != expected[unit]:
                print(f"differs: {where}-{units} {unit} answered {answer}, the model {expected[unit]}")
                wrong += 1
if wrong:
    sys.exit(1)

print("All eight answers are the models' (crc16 %s, crc32c %s).\n" % (expected["crc16"], expected["crc32c"]))
print("| Machine | Unit | Kernel's own, ms | From the model, ms | Model / kernel |")
print("|---|---|---|---|---|")
names = {"emulator": "Emulator (its clock counts instructions)", "kvm": "KVM on the runner's processor"}
for where in ("emulator", "kvm"):
    for unit in ("crc16", "crc32c"):
        kernel, model = took[(where, "kernel", unit)], took[(where, "model", unit)]
        print(f"| {names[where]} | {unit} | {kernel / 1e6:.1f} | {model / 1e6:.1f} | {model / kernel:.1f} |")
print()
for where in ("emulator", "kvm"):
    print(f"{where}: the guest's processor reports sse4_2 {features[where][0]}, pclmulqdq {features[where][1]}.")
