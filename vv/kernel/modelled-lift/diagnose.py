#!/usr/bin/env python3
"""What differs on a function's first differing call: the call replayed in the evaluator.

The driver (Driver.lean) names the first call on which the lifted definition and the kernel's
compiled function differ. This replays that one call with evaluate.py, the way the driver judges
it, and says which part differs, in one cell of the function's row:

    return value                 the value differs; memory agrees
    return value, upper bits     equal in the low 32 bits, not above (a widening the lifter does
                                 differently)
    return value: an address of constant data
                                 the model returns its own made-up address for constant data
                                 (a string, a table); the kernel's is its own: a harness limit
    argument memory: ...         a byte of a pointer argument's window differs after the call:
                                 "kernel wrote, model did not", "model wrote, kernel did not" or
                                 "both wrote, differently", with how many bytes
    return value and argument memory
    trap                         one side stopped at a trap, the other returned
    call out                     the model reached a function through a pointer; the driver's
                                 stand-in answers only the one recorded call, so this may be the
                                 harness, not the model
    the recording                the call line does not have the windows the function needs
    evaluator agrees             the evaluator finds no difference where the driver did: a
                                 difference between the two runners, to be looked at by hand

Counts and words only: no kernel bytes leave the job.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import lift  # noqa: E402
import module  # noqa: E402

NL = chr(10)
FUEL = 1000000


MASK = (1 << 64) - 1


def splitmix(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def page_bytes(page, case):
    """Kernel units' generator (direct.py, lane/lift 47b5feac), as Driver.lean has it."""
    salt = splitmix(case)
    return b"".join(((splitmix((page + 8 * i) & MASK) ^ salt)).to_bytes(8, "little") for i in range(512))


def classify(texts, record, line, case=0):
    words = [word for word in line.split(" ") if word]
    if len(words) < 7:
        return "the recording"
    ret = words[4]
    registers = [int(part, 16) for part in words[6].split(",")]
    rest = words[7:]
    windows = [word for word in rest if not word.startswith(("call:", "imp:", "ret-bytes:", "fault:", "read:"))]
    called = any(word.startswith("call:") for word in rest)
    if len(windows) != len(record["pointers"]):
        return "the recording"
    memory, after = {}, []
    for word in rest:
        if word.startswith("read:"):
            page = int(word[5:], 16)
            for at, byte in enumerate(page_bytes(page, case)):
                memory[page + at] = byte
    for spot, word in zip(record["pointers"], windows):
        parts = word.split(">")
        if len(parts) != 2:
            return "the recording"
        before, later = bytes.fromhex(parts[0]), bytes.fromhex(parts[1])
        base = registers[spot]
        for at, byte in enumerate(before):
            memory[base + at] = byte
        after.append((base, before, later))
    machine = evaluate.Machine(evaluate.read_definitions(module.prelude() + NL + NL.join(texts)))
    args = (registers + [0] * 6)[:6][:record["arguments"]]
    answer = machine.call(record["name"], [memory, {}, FUEL] + args)
    if answer == evaluate.NONE:
        # with no callbacks given, a model that calls through a pointer has no claim here
        return "call out" + (" (the recording has a call through a pointer)" if called else "")
    ran = answer[1]  # ("Option.some", (constructor, fields...))
    kind = ran[0].split(".")[-1]
    payload = ran[1:]
    if ret.startswith("trap:"):
        if kind == "trapped":
            # the judge took trap:ill alone as agreement; any other trap of the original with the
            # model trapped is named, not called agreement (run 48696340924's four)
            return "evaluator agrees" if ret == "trap:ill" else f"trap: both stopped, the kernel by {ret[5:]}, the model at a trap"
        return f"trap: the kernel trapped ({ret[5:]}), the model returned"
    if kind == "trapped":
        return "trap: the model trapped, the kernel returned"
    got_memory, value = payload
    width = record["returns"]
    value_differs = False
    upper_only = False
    if width:
        want = int(ret, 16) % (1 << width)
        have = value % (1 << width)
        value_differs = want != have
        upper_only = value_differs and width > 32 and want % (1 << 32) == have % (1 << 32)
    kernel_only = model_only = both = 0
    for base, before, later in after:
        for at in range(len(later)):
            have = got_memory.get(base + at, before[at] if at < len(before) else None)
            if have == later[at]:
                continue
            kernel_wrote = at < len(before) and later[at] != before[at]
            model_wrote = at < len(before) and have != before[at]
            if kernel_wrote and model_wrote:
                both += 1
            elif kernel_wrote:
                kernel_only += 1
            else:
                model_only += 1
    memory_differs = kernel_only + model_only + both > 0
    if not value_differs and not memory_differs:
        return "evaluator agrees"
    said = []
    if value_differs:
        span = 1 << 40
        if lift.DATA_BASE <= value < lift.DATA_BASE + span:
            said.append("return value: an address of constant data (the model's own address, not the kernel's)")
        elif lift.STACK_BASE <= value < lift.STACK_BASE + span:
            said.append("return value: an address on the model's stack")
        else:
            said.append("return value, upper bits" if upper_only else "return value")
    if memory_differs:
        parts = []
        if kernel_only:
            parts.append(f"kernel wrote, model did not ({kernel_only} bytes)")
        if model_only:
            parts.append(f"model wrote, kernel did not ({model_only} bytes)")
        if both:
            parts.append(f"both wrote, differently ({both} bytes)")
        said.append("argument memory: " + "; ".join(parts))
    return " and ".join(said) + (" (the recording has a call through a pointer)" if called else "")


def diagnose(texts, record, calls_path, number):
    """The cell for the call on line `number` (from 1) of the calls file."""
    lines = [line for line in open(calls_path, encoding="utf-8").read().split(NL) if line.strip()]
    if not 1 <= number <= len(lines):
        return "not diagnosed: no such call"
    try:
        return classify(texts, record, lines[number - 1], number - 1)
    except RecursionError:
        return "not diagnosed: too deep for the evaluator"
    except Exception as problem:  # said, never hidden
        return "not diagnosed: " + type(problem).__name__


def kind_of(cell):
    """The class of a cell, for counting: the words before any count or detail."""
    if not cell:
        return ""
    head = cell.split(" (")[0]
    if head.startswith("argument memory"):
        return "argument memory: " + ", ".join(sorted(part.split(" (")[0] for part in cell.split(": ", 1)[1].split("; ")))
    return head
