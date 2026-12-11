#!/usr/bin/env python3
"""The hand-written base (base.lex) held to the behaviour it was written from, case by case.

    base_test.py

Each case gives memory, a machine record and an argument, and the outcome the description of
the kernel routine says: kfree of nothing returns; kfree of a live allocation returns and it
stops being live; kfree of something freed is a double free, of what is not an allocation's
start a fault; kmalloc makes a range live, kzalloc zeroes it; mutex_lock of a free lock takes it for the current task; of a held lock, would block;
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


def ranges(*pairs):
    built = ("Ranges.empty",)
    for start, length in reversed(pairs):
        built = ("Ranges.more", start, length, built)
    return built


STACK_LOW, STACK_HIGH, NEXT = 0x7000, 0x8000, 0x10000


def record(live, freed=(), globals_=(), current=TASK):
    return ("Machine.record", ranges(*live), ranges(*freed), ranges(*globals_), STACK_LOW, STACK_HIGH, current)


def word(value):
    return {at: (value >> (8 * at)) & 255 for at in range(8)}


def placed(address, value):
    return {address + at: byte for at, byte in word(value).items()}


def outcome(answer):
    if isinstance(answer, bool):
        return answer
    if isinstance(answer, tuple) and answer[0] == "Step.fault":
        return "Step.fault " + answer[1][0].split(".")[-1]
    return answer[0] if isinstance(answer, tuple) else answer


def holds_range(rng, start):
    while rng[0] == "Ranges.more":
        if rng[1] == start:
            return rng[2]
        rng = rng[3]
    return None


def cases():
    block, heap_lock, static_lock, stack_lock = 0x1000, 0x2000, 0x3000, 0x7f00
    live = [(block, 64), (heap_lock, 8)]
    statics = [(static_lock, 32)]
    free = {**placed(heap_lock, 0), **placed(static_lock, 0), **placed(stack_lock, 0)}
    held = {**placed(heap_lock, 0xffff888000999900)}
    mine = {**placed(heap_lock, TASK)}
    kept = lambda answer: answer[1] == {} and answer[2] == record([])
    return [
        ("kfree of nothing returns", "base_kfree", [{}, record(live), 0], "Step.returned", None),
        ("kfree of the small error value 16 returns", "base_kfree", [{}, record(live), 16], "Step.returned", None),
        ("kfree of a live allocation returns; it is no longer live, and is recorded freed", "base_kfree", [{}, record(live), block], "Step.returned",
         lambda answer: holds_range(answer[2][1], block) is None and holds_range(answer[2][2], block) == 64),
        ("kfree of a freed allocation is a fault: double free", "base_kfree", [{}, record([(heap_lock, 8)], [(block, 64)]), block], "Step.fault double_free", None),
        ("kfree of what is not an allocation's start is a fault: not a start", "base_kfree", [{}, record(live), block + 8], "Step.fault not_a_start", None),
        ("kmalloc of 24 bytes at a given free address returns it and makes it live; memory unchanged", "base_kmalloc", [{}, record(live), 24, 0, NEXT], "Step.returned",
         lambda answer: answer[3] == NEXT and holds_range(answer[2][1], NEXT) == 24 and answer[1] == {}),
        ("kmalloc at an address overlapping a live allocation is a fault: overlaps", "base_kmalloc", [{}, record(live), 24, 0, block + 60], "Step.fault overlaps", None),
        ("kmalloc at an address overlapping a named global is a fault: overlaps", "base_kmalloc", [{}, record([], (), statics), 64, 0, static_lock - 8], "Step.fault overlaps", None),
        ("kmalloc at an address overlapping the stack is a fault: overlaps", "base_kmalloc", [{}, record([]), 64, 0, STACK_HIGH - 8], "Step.fault overlaps", None),
        ("kmalloc that failed (given 0) returns 0 and changes nothing", "base_kmalloc", [{}, record([]), 24, 0, 0], "Step.returned", lambda answer: answer[3] == 0 and kept(answer)),
        ("kmalloc of 0 bytes returns 16 and changes nothing", "base_kmalloc", [{}, record([]), 0, 0, NEXT], "Step.returned", lambda answer: answer[3] == 16 and kept(answer)),
        ("kmalloc beyond the largest size returns 0 and changes nothing", "base_kmalloc", [{}, record([]), 1 << 23, 0, NEXT], "Step.returned", lambda answer: answer[3] == 0 and kept(answer)),
        ("kzalloc of 8 bytes zeroes them", "base_kzalloc", [{**placed(NEXT, 0x1111111111111111)}, record([]), 8, 0, NEXT], "Step.returned",
         lambda answer: all(answer[1].get(NEXT + at) == 0 for at in range(8))),
        ("mutex_lock of a free lock in a live allocation takes it", "base_mutex_lock", [free, record(live), heap_lock], "Step.returned",
         lambda answer: all(answer[1].get(heap_lock + at) == byte for at, byte in word(TASK).items())),
        ("mutex_lock of a free static lock (a named global) takes it", "base_mutex_lock", [free, record(live, (), statics), static_lock], "Step.returned", None),
        ("mutex_lock of a free lock on the stack takes it", "base_mutex_lock", [free, record(live), stack_lock], "Step.returned", None),
        ("mutex_lock of a held lock would block, and carries nothing", "base_mutex_lock", [held, record(live), heap_lock], "Step.blocked", None),
        ("mutex_lock of a lock outside every region is a fault: outside", "base_mutex_lock", [free, record([(block, 64)]), heap_lock], "Step.fault outside", None),
        ("mutex_unlock by the owner releases the lock", "base_mutex_unlock", [mine, record(live), heap_lock], "Step.returned",
         lambda answer: all(answer[1].get(heap_lock + at) == 0 for at in range(8))),
        ("mutex_unlock by the owner of a lock someone waited on (a flag bit set) is not modelled: the kernel hands off or wakes", "base_mutex_unlock", [{**placed(heap_lock, TASK | 1)}, record(live), heap_lock], "Step.unmodelled", None),
        ("mutex_lock of a lock with no owner but a flag bit takes it and keeps the flag", "base_mutex_lock", [{**placed(heap_lock, 1)}, record(live), heap_lock], "Step.returned",
         lambda answer: all(answer[1].get(heap_lock + at) == byte for at, byte in word(TASK | 1).items())),
        ("mutex_lock by the task that holds it is a fault: relock", "base_mutex_lock", [mine, record(live), heap_lock], "Step.fault relock", None),
        ("mutex_lock with no current task is a fault: no task", "base_mutex_lock", [free, record(live, current=0), heap_lock], "Step.fault no_task", None),
        ("mutex_unlock with no current task is a fault: no task", "base_mutex_unlock", [{}, record(live, current=0), heap_lock], "Step.fault no_task", None),
        ("a machine with disjoint ranges, a task and a stack is sound", "base_sound", [record(live, (), statics)], True, None),
        ("a machine whose live ranges overlap is not sound", "base_sound", [record([(block, 64), (block + 32, 8)])], False, None),
        ("a machine with a live range on the stack is not sound", "base_sound", [record([(STACK_LOW + 8, 8)])], False, None),
        ("a machine whose task has low bits set is not sound", "base_sound", [record(live, current=TASK | 4)], False, None),
        ("a machine with no task is not sound", "base_sound", [record(live, current=0)], False, None),
        ("a machine with an empty live range is not sound", "base_sound", [record([(block, 0)])], False, None),
        ("kmalloc next to an empty range does not overlap it", "base_kmalloc", [{}, ("Machine.record", ranges((NEXT + 8, 0)), ranges(), ranges(), STACK_LOW, STACK_HIGH, TASK), 24, 0, NEXT], "Step.returned", None),
        ("mutex_unlock by another task is a fault: not the owner", "base_mutex_unlock", [held, record(live), heap_lock], "Step.fault not_owner", None),
    ]


def run_all(text):
    machine = evaluate.Machine(evaluate.read_definitions(text))
    results = []
    for said, name, arguments, wanted, check in cases():
        answer = machine.call(name, arguments)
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
    wrong = text.replace("else (ctor Step.blocked))))", "else (ctor Step.returned memory machine (0 : UInt64)))))")
    assert wrong != text
    caught = [said for said, holds, _ in run_all(wrong) if not holds]
    print(NL + "Planted defect (a held lock taken anyway): " + (f"caught by: {caught[0]}." if caught else "NOT CAUGHT."))
    if not all(holds for _, holds, _ in results) or not caught:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
