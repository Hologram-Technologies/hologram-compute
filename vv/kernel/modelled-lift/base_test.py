#!/usr/bin/env python3
"""The hand-written base (base.lex) held to the behaviour it was written from, case by case.

    base_test.py

Each case gives memory, a machine record and an argument, and the outcome the description of
the kernel routine says: kfree of nothing returns; kfree of a live allocation returns and its
bytes stop being live; kfree of something already freed, or not the start of an allocation, is
a fault; mutex_lock of a free lock takes it for the current task; of a held lock, would block;
of a lock outside live memory, a fault. Then the same cases against a planted defect (a lock
that is always taken) must not all hold. Hand-written cases from the described behaviour: no
kernel run, nothing recorded in a kernel.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import module  # noqa: E402

NL = chr(10)
TASK = 0xffff888000123400


def record(starts, live, current=TASK):
    return ("Machine.record", starts, live, current)


def live_bytes(*ranges):
    marks = {}
    for start, length in ranges:
        for at in range(length):
            marks[start + at] = 1
    return marks


def word(value):
    return {at: (value >> (8 * at)) & 255 for at in range(8)}


def placed(address, value):
    return {address + at: byte for at, byte in word(value).items()}


def outcome(answer):
    return answer[0] if isinstance(answer, tuple) else answer


def cases():
    block = 0x1000
    lock = 0x2000
    starts = {block: 64}
    live = live_bytes((block, 64), (lock, 8))
    memory = {**placed(lock, 0)}
    held = {**placed(lock, 0xffff888000999900)}
    return [
        ("kfree of nothing returns", "base_kfree", memory, record(starts, live), 0, "Step.returned", None),
        ("kfree of a small error value returns", "base_kfree", memory, record(starts, live), 16, "Step.returned", None),
        ("kfree of a live allocation returns, and its bytes stop being live", "base_kfree", memory, record(starts, live), block, "Step.returned",
         lambda answer: answer[2][2].get(block) == 0 and answer[2][2].get(block + 63) == 0 and answer[2][1].get(block) == 0),
        ("kfree of a freed allocation is a fault", "base_kfree", memory, record({block: 0}, live), block, "Step.fault", None),
        ("kfree of what is not an allocation's start is a fault", "base_kfree", memory, record(starts, live), block + 8, "Step.fault", None),
        ("mutex_lock of a free lock takes it for the current task", "base_mutex_lock", memory, record(starts, live), lock, "Step.returned",
         lambda answer: all(answer[1].get(lock + at) == byte for at, byte in word(TASK).items())),
        ("mutex_lock of a held lock would block", "base_mutex_lock", held, record(starts, live), lock, "Step.blocked", None),
        ("mutex_lock of a lock outside live memory is a fault", "base_mutex_lock", memory, record(starts, live_bytes((block, 64))), lock, "Step.fault", None),
    ]


def run_all(text):
    machine = evaluate.Machine(evaluate.read_definitions(text))
    results = []
    for said, name, memory, state, argument, wanted, check in cases():
        answer = machine.call(name, [memory, state, argument])
        holds = outcome(answer) == wanted and (check is None or check(answer))
        results.append((said, holds, outcome(answer)))
    return results


def main():
    text = module.prelude() + NL + open(os.path.join(HERE, "base.lex"), encoding="utf-8").read()
    results = run_all(text)
    print("| Case | Outcome | Holds |" + NL + "|---|---|---|")
    for said, holds, got in results:
        print(f"| {said} | {got} | {'yes' if holds else 'NO'} |")
    # planted defect: a lock that is always taken, never "would block"
    wrong = text.replace("else (ctor Step.blocked memory machine)))", "else (match (store64 memory lock (bCurrent machine)) | Option.none => (ctor Step.fault) | Option.some taken => (ctor Step.returned taken machine (0 : UInt64)))))")
    assert wrong != text
    caught = [said for said, holds, _ in run_all(wrong) if not holds]
    print(NL + "Planted defect (a held lock taken anyway): " + (f"caught by: {caught[0]}." if caught else "NOT CAUGHT."))
    if not all(holds for _, holds, _ in results) or not caught:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
