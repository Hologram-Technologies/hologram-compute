#!/usr/bin/env python3
"""Where a lifted function's loads and stores land, on its own recorded calls.

The lifted definition is run by evaluate.py on the first calls of its calls file (the direct
step's, made on the host on generated inputs), and every byte address it reads or writes is
noted. Each address is put in an area: the window of one pointer argument (the bytes the call
gives it), the function's own stack, constant data, or elsewhere. A call fits one region when
its accesses fall in one area; the region's width is from its lowest to its highest byte.

On these inputs the model can read only the windows the recording gives, its own stack and its
constant data: a read anywhere else is the model's `none` (no claim), and that call is not
counted. So "elsewhere" is a store outside every window, and a loaded pointer that leads outside
the windows shows as a call with no claim, never as a footprint.

The answer for a function, one cell of its row:
    calls=N regions=R kinds=A+B width=W stackless=R2 width2=W2
N calls measured; R the most areas one call touched; A+B every kind of area seen; W the widest
single area of any call that fit one; R2 and W2 the same with the function's own stack left
out (a root keeps its own locals apart from the memory it is given).
"""
import os
import signal
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import lift  # noqa: E402
import module  # noqa: E402

NL = chr(10)
FUEL = 1000000
CALLS = 8
SECONDS = 5
UNIT_SPAN = 1 << 40  # each kind of made-up address has its own stretch above its base


class Late(Exception):
    pass


def area_of(address, windows):
    for at, (base, length) in enumerate(windows):
        if base <= address < base + length:
            return f"argument{at}"
    if lift.STACK_BASE <= address < lift.STACK_BASE + UNIT_SPAN:
        return "stack"
    if lift.DATA_BASE <= address < lift.DATA_BASE + UNIT_SPAN:
        return "constant"
    return "elsewhere"


def parse(line, pointers):
    """(registers, [(base, before bytes)]) or None for a call this does not measure."""
    words = [word for word in line.split(" ") if word]
    if len(words) < 7 or words[4].startswith("trap") or any(word.startswith("call:") for word in words):
        return None
    registers = [int(part, 16) for part in words[6].split(",")]
    windows = []
    for spot, word in zip(pointers, words[7:]):
        before = word.split(">")[0]
        windows.append((registers[spot], bytes.fromhex(before)))
    if len(windows) != len(pointers):
        return None
    return registers, windows


def measure(texts, record, calls_path, calls=CALLS, seconds=SECONDS):
    """The cell for one function, or a reason it was not measured."""
    machine = evaluate.Machine(evaluate.read_definitions(module.prelude() + NL + NL.join(texts)))
    seen = []
    plain = evaluate.Machine.primitive
    callbacks = {}

    def noting(operation, values, kind):
        if operation in ("map_lookup", "map_insert") and values[0] is not callbacks and isinstance(values[1], int):
            seen.append((operation == "map_insert", values[1]))
        return plain(operation, values, kind)

    def late(*_):
        raise Late()

    lines = [line for line in open(calls_path, encoding="utf-8").read().split(NL) if line.strip()]
    measured, most, most_plain, widest, widest_plain, kinds = 0, 0, 0, 0, 0, set()
    evaluate.Machine.primitive = staticmethod(noting)
    previous = signal.signal(signal.SIGALRM, late)
    signal.alarm(seconds)
    try:
        for line in lines:
            if measured >= calls:
                break
            parsed = parse(line, record["pointers"])
            if parsed is None:
                continue
            registers, windows = parsed
            memory = {}
            for base, content in windows:
                for at, byte in enumerate(content):
                    memory[base + at] = byte
            seen.clear()
            answer = machine.call(record["name"], [memory, callbacks, FUEL] + registers[:record["arguments"]])
            if answer == evaluate.NONE:
                continue
            measured += 1
            spans = {}
            for wrote, address in seen:
                area = area_of(address, [(base, len(content)) for base, content in windows])
                if area == "constant" and wrote:
                    continue  # the lifter placing its constant data, not the function's own store
                low, high = spans.get(area, (address, address))
                spans[area] = (min(low, address), max(high, address))
            kinds |= set(spans)
            most = max(most, len(spans))
            if len(spans) == 1:
                low, high = next(iter(spans.values()))
                widest = max(widest, high - low + 1)
            rest = {area: span for area, span in spans.items() if area != "stack"}
            most_plain = max(most_plain, len(rest))
            if len(rest) == 1:
                low, high = next(iter(rest.values()))
                widest_plain = max(widest_plain, high - low + 1)
    except Late:
        if not measured:
            return "not measured: out of time"
    except RecursionError:
        return "not measured: too deep for the evaluator"
    except Exception as problem:  # the evaluator is a test tool; its failure is said, never hidden
        return "not measured: " + type(problem).__name__
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        evaluate.Machine.primitive = staticmethod(plain)
    if not measured:
        return "not measured: no call with a claim"
    return (f"calls={measured} regions={most} kinds={'+'.join(sorted(kinds)) or 'none'} width={widest} "
            f"stackless={most_plain} width2={widest_plain}")


def read(cell):
    """A cell back into a dict, or None when not measured."""
    if not cell or cell.startswith("not measured"):
        return None
    return dict(part.split("=", 1) for part in cell.split(" "))
