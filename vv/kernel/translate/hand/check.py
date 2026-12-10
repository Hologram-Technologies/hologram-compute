"""The three hand models, before any kernel: model, translated Rust and a reference agree.

  check.py SNAPSHOT WORK [COUNT]

The reference is written here in Python from each function's published behaviour (a
hexadecimal digit's value; pairs of digits to bytes; SipHash-2-4 of two 64-bit words). The
model is run by evaluate.py; the Rust is translated from the model and run on this machine.
This is a test on generated inputs. The test against the kernel's own code is the lockstep.
"""
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import evaluate  # noqa: E402
import translate  # noqa: E402

MASK = (1 << 64) - 1
RUSTC = ["rustc", "--edition", "2021", "-C", "opt-level=2", "-C", "panic=abort", "-A", "warnings"]
DRIVER = r'''
use std::io::BufRead;
use hand as t;
fn main() {
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let w: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| w[i].parse::<u64>().unwrap();
        match w[0] {
            "h" => println!("{}", unsafe { t::hex_to_bin(n(1) as u8) }),
            "s" => { let key = [n(3), n(4)]; println!("{}", unsafe { t::siphash_2u64(n(1), n(2), key.as_ptr() as u64) }) }
            _ => {
                let source: Vec<u8> = (0..w[2].len() / 2).map(|i| u8::from_str_radix(&w[2][2 * i..2 * i + 2], 16).unwrap()).collect();
                let mut target = [0xaau8; 40];
                let result = unsafe { t::hex2bin(target.as_mut_ptr() as u64, source.as_ptr() as u64, n(1)) };
                println!("{} {}", result, target.iter().map(|b| format!("{b:02x}")).collect::<String>());
            }
        }
    }
}
'''


def digit(c):
    if 48 <= c <= 57:
        return c - 48
    if 97 <= (c | 32) <= 102:
        return (c | 32) - 87
    return None


def rotl(v, n):
    return ((v << n) | (v >> (64 - n))) & MASK


def siphash(first, second, k0, k1):
    v = [k0 ^ 0x736f6d6570736575, k1 ^ 0x646f72616e646f6d, k0 ^ 0x6c7967656e657261, k1 ^ 0x7465646279746573]

    def rounds(count):
        for _ in range(count):
            v[0] = (v[0] + v[1]) & MASK; v[1] = rotl(v[1], 13) ^ v[0]; v[0] = rotl(v[0], 32)
            v[2] = (v[2] + v[3]) & MASK; v[3] = rotl(v[3], 16) ^ v[2]
            v[0] = (v[0] + v[3]) & MASK; v[3] = rotl(v[3], 21) ^ v[0]
            v[2] = (v[2] + v[1]) & MASK; v[1] = rotl(v[1], 17) ^ v[2]; v[2] = rotl(v[2], 32)
    for word in (first, second, 16 << 56):
        v[3] ^= word
        rounds(2)
        v[0] ^= word
    v[2] ^= 0xff
    rounds(4)
    return v[0] ^ v[1] ^ v[2] ^ v[3]


def main(argv):
    with open(argv[1], encoding="utf-8") as handle:
        snapshot = json.load(handle)
    work, count = argv[2], int(argv[3]) if len(argv) > 3 else 1000
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(os.path.dirname(HERE), "memory.json"), encoding="utf-8") as handle:
        memory_table = json.load(handle)
    with open(os.path.join(HERE, "entries.json"), encoding="utf-8") as handle:
        entries = json.load(handle)["entries"]
    text, report = translate.rust(snapshot, memory_table, entries, [])
    if not all(row["translated"] for row in report):
        print("FAIL: refused: " + json.dumps([row for row in report if not row["translated"]]))
        return 1
    with open(os.path.join(work, "hand.rs"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    with open(os.path.join(work, "hand_driver.rs"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(DRIVER)
    for step in (RUSTC + ["--crate-type", "rlib", "--crate-name", "hand", "hand.rs"],
                 RUSTC + ["hand_driver.rs", "--extern", "hand=libhand.rlib", "-o", "hand_driver.exe"]):
        done = subprocess.run(step, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            print("FAIL: did not compile\n" + done.stdout.decode(errors="replace")[-1500:])
            return 1
    model = evaluate.Evaluator(snapshot)
    rng = random.Random(6665)
    lines, wanted = [], []
    tally = {name: dict(calls=0, model_reference=0, model_rust=0) for name in ("hex_to_bin", "hex2bin", "siphash_2u64")}
    for c in range(256):
        value = digit(c)
        reference = str(0xffffffff if value is None else value)
        lines.append("h %d" % c)
        wanted.append(("hex_to_bin", reference, str(model.call("hexToBin", [c]))))
    edges = [0, 1, MASK, MASK - 1, 1 << 63, 0x0123456789abcdef]
    for _ in range(count):
        a, b, k0, k1 = [rng.choice(edges) if rng.randrange(4) == 0 else rng.getrandbits(64) for _ in range(4)]
        memory = {4096 + i: byte for i, byte in enumerate(k0.to_bytes(8, "little") + k1.to_bytes(8, "little"))}
        answer = model.call("siphashTwo", [memory, a, b, 4096])
        lines.append("s %d %d %d %d" % (a, b, k0, k1))
        wanted.append(("siphash_2u64", str(siphash(a, b, k0, k1)), str(answer[1]) if answer[0] == "some" else "none"))
    for _ in range(count):
        pairs = rng.randrange(0, 17)
        source = bytearray(rng.choice(b"0123456789abcdefABCDEF") for _ in range(2 * pairs + 2))
        if source and rng.randrange(3) == 0:
            source[rng.randrange(len(source))] = rng.choice(b"gG/:@`{ \x00\xff")
        target = bytearray([0xaa] * 40)
        result = 0
        for i in range(pairs):
            high, low = digit(source[2 * i]), digit(source[2 * i + 1])
            if high is None or low is None:
                result = 0xffffffea
                break
            target[i] = high << 4 | low
        memory = {8192 + i: 0xaa for i in range(40)}
        memory.update({4096 + i: byte for i, byte in enumerate(source)})
        answer = model.call("hexTwo", [memory, 8192, 4096, pairs])
        said = "none" if answer[0] != "some" else "%d %s" % (answer[1][2], bytes(answer[1][1][8192 + i] for i in range(40)).hex())
        lines.append("x %d %s" % (pairs, source.hex()))
        wanted.append(("hex2bin", "%d %s" % (result, target.hex()), said))
    done = subprocess.run([os.path.join(work, "hand_driver.exe")], input="\n".join(lines).encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    got = done.stdout.decode().splitlines()
    if done.returncode != 0 or len(got) != len(lines):
        print("FAIL: the Rust stopped with %d after %d of %d calls" % (done.returncode, len(got), len(lines)))
        return 1
    for (name, reference, modelled), rust in zip(wanted, got):
        tally[name]["calls"] += 1
        tally[name]["model_reference"] += modelled != reference
        tally[name]["model_rust"] += modelled != rust.strip()
    wrong = 0
    for name, row in tally.items():
        print("  %-13s %s" % (name, json.dumps(row)))
        wrong += row["model_reference"] + row["model_rust"] + (0 if row["calls"] else 1)
    print("PASS" if wrong == 0 else "FAIL: %d" % wrong)
    return 0 if wrong == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
