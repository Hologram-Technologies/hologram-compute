"""Writes the stand-in LexLean module: the eight load and store definitions over one threaded
memory (a map from address to byte), and six small functions of this track's own, each
written beside the C in standin.c. No line here comes from kernel source."""
import sys

M = "(Map UInt64 UInt8)"
AX = "  axioms: [Quot.sound, propext]"


def none(t):
    return f"(ctor Option.none [{t}])"


def some(t, v):
    return f"(ctor Option.some [{t}] {v})"


def bind(value, name, result, body):
    """Stop with none of the result type when the value is none."""
    return f"(match {value}\n    | Option.none => {none(result)}\n    | Option.some {name} => {body})"


def definition(name, parameters, result, body, fuel=None):
    text = "definition{\n  name: " + name + ",\n  parameters: [" + ", ".join(parameters) + "],\n  result: " + result + ",\n  body: " + body + ",\n" + AX
    if fuel:
        text += ",\n  recursive_argument: " + fuel
    return text + "\n}\n"


out = []
# Bytes of a word, least significant first.
out.append(definition("byteOf", ["value : UInt64", "step : UInt64"], "UInt8",
    """(match (prim checked_multiply step (8 : UInt64) : (Option UInt64))
    | Option.none => (0 : UInt8)
    | Option.some bits => (match (prim checked_convert bits : (Option UInt32))
      | Option.none => (0 : UInt8)
      | Option.some shift => (match (prim shift_right value shift : (Option UInt64))
        | Option.none => (0 : UInt8)
        | Option.some moved => (match (prim checked_convert (prim bit_and moved (255 : UInt64) : UInt64) : (Option UInt8))
          | Option.none => (0 : UInt8)
          | Option.some byte => byte))))"""))
out.append(definition("placed", ["byte : UInt8", "step : UInt64"], "UInt64",
    """(match (prim checked_convert byte : (Option UInt64))
    | Option.none => (0 : UInt64)
    | Option.some wide => (match (prim checked_multiply step (8 : UInt64) : (Option UInt64))
      | Option.none => (0 : UInt64)
      | Option.some bits => (match (prim checked_convert bits : (Option UInt32))
        | Option.none => (0 : UInt64)
        | Option.some shift => (match (prim shift_left wide shift : (Option UInt64))
          | Option.none => (0 : UInt64)
          | Option.some moved => moved))))"""))
out.append(definition("loadBytes", [f"memory : {M}", "address : UInt64", "step : UInt64", "fuel : Nat", "total : UInt64"], "(Option UInt64)",
    "(match fuel\n    | Nat.zero => " + some("UInt64", "total") + "\n    | Nat.succ rest => "
    + bind("(prim checked_add address step : (Option UInt64))", "place", "UInt64",
           bind(f"(prim map_lookup memory place : (Option UInt8))", "byte", "UInt64",
                bind("(prim checked_add step (1 : UInt64) : (Option UInt64))", "next", "UInt64",
                     "(loadBytes memory address next rest (prim bit_or total (placed byte step) : UInt64))"))) + ")", fuel="fuel"))
out.append(definition("storeBytes", [f"memory : {M}", "address : UInt64", "value : UInt64", "step : UInt64", "fuel : Nat"], f"(Option {M})",
    "(match fuel\n    | Nat.zero => " + some(M, "memory") + "\n    | Nat.succ rest => "
    + bind("(prim checked_add address step : (Option UInt64))", "place", M,
           bind("(prim checked_add step (1 : UInt64) : (Option UInt64))", "next", M,
                f"(storeBytes (prim map_insert memory place (byteOf value step) : {M}) address value next rest)")) + ")", fuel="fuel"))

# The eight. A load answers none where the memory holds no byte; a store answers none only
# where an address would pass the end of the address space.
for bits, count in ((8, 1), (16, 2), (32, 4), (64, 8)):
    t = f"UInt{bits}"
    if bits == 64:
        body = f"(loadBytes memory address (0 : UInt64) {count} (0 : UInt64))"
    else:
        body = bind(f"(loadBytes memory address (0 : UInt64) {count} (0 : UInt64))", "word", t, f"(prim checked_convert word : (Option {t}))")
    out.append(definition(f"load{bits}", [f"memory : {M}", "address : UInt64"], f"(Option {t})", body))
for bits, count in ((8, 1), (16, 2), (32, 4), (64, 8)):
    t = f"UInt{bits}"
    if bits == 64:
        body = f"(storeBytes memory address value (0 : UInt64) {count})"
    else:
        body = bind(f"(prim checked_convert value : (Option UInt64))", "wide", M, f"(storeBytes memory address wide (0 : UInt64) {count})")
    out.append(definition(f"store{bits}", [f"memory : {M}", "address : UInt64", f"value : {t}"], f"(Option {M})", body))

# Arithmetic that wraps, built from the checked operations.
out.append(definition("wide32", ["value : UInt32"], "UInt64",
    "(match (prim checked_convert value : (Option UInt64))\n    | Option.none => (0 : UInt64)\n    | Option.some wide => wide)"))
out.append(definition("low32", ["value : UInt64"], "UInt32",
    "(match (prim checked_convert (prim bit_and value (4294967295 : UInt64) : UInt64) : (Option UInt32))\n    | Option.none => (0 : UInt32)\n    | Option.some low => low)"))
out.append(definition("wrapAdd32", ["left : UInt32", "right : UInt32"], "UInt32",
    "(match (prim checked_add (wide32 left) (wide32 right) : (Option UInt64))\n    | Option.none => (0 : UInt32)\n    | Option.some sum => (low32 sum))"))
out.append(definition("wrapMultiply32", ["left : UInt32", "right : UInt32"], "UInt32",
    "(match (prim checked_multiply (wide32 left) (wide32 right) : (Option UInt64))\n    | Option.none => (0 : UInt32)\n    | Option.some product => (low32 product))"))

# 1. A number from a character: no memory.
out.append(definition("digitValue", ["character : UInt8"], "UInt32",
    """(if (prim less_than character (48 : UInt8) : Bool) then (4294967295 : UInt32)
    else (if (prim less_than character (58 : UInt8) : Bool)
      then (match (prim checked_subtract character (48 : UInt8) : (Option UInt8))
        | Option.none => (4294967295 : UInt32)
        | Option.some digit => (match (prim checked_convert digit : (Option UInt32))
          | Option.none => (4294967295 : UInt32)
          | Option.some wide => wide))
      else (if (prim less_than character (97 : UInt8) : Bool) then (4294967295 : UInt32)
        else (if (prim less_than character (123 : UInt8) : Bool)
          then (match (prim checked_subtract character (87 : UInt8) : (Option UInt8))
            | Option.none => (4294967295 : UInt32)
            | Option.some letter => (match (prim checked_convert letter : (Option UInt32))
              | Option.none => (4294967295 : UInt32)
              | Option.some wide => wide))
          else (4294967295 : UInt32)))))"""))

# 2. A hash over a buffer: a loop that reads.
out.append(definition("foldLoop", [f"memory : {M}", "buffer : UInt64", "index : UInt64", "fuel : Nat", "hash : UInt32"], "(Option UInt32)",
    "(match fuel\n    | Nat.zero => " + some("UInt32", "hash") + "\n    | Nat.succ rest => "
    + bind("(prim checked_add buffer index : (Option UInt64))", "place", "UInt32",
           bind("(load8 memory place)", "byte", "UInt32",
                bind("(prim checked_convert byte : (Option UInt32))", "wide", "UInt32",
                     bind("(prim checked_add index (1 : UInt64) : (Option UInt64))", "next", "UInt32",
                          "(foldLoop memory buffer next rest (wrapMultiply32 (prim bit_xor hash wide : UInt32) (16777619 : UInt32)))")))) + ")", fuel="fuel"))
out.append(definition("fold", [f"memory : {M}", "buffer : UInt64", "count : UInt64"], "(Option UInt32)",
    "(foldLoop memory buffer (0 : UInt64) (prim to_nat count : Nat) (2166136261 : UInt32))"))

# 3. A counter with a limit in a record: reads and writes.
R = f"({M} * UInt32)"
out.append(definition("bump", [f"memory : {M}", "holder : UInt64"], f"(Option {R})",
    bind("(prim checked_add holder (4 : UInt64) : (Option UInt64))", "valueAt", R,
         bind("(prim checked_add holder (8 : UInt64) : (Option UInt64))", "limitAt", R,
              bind("(load32 memory valueAt)", "value", R,
                   bind("(load32 memory limitAt)", "limit", R,
                        "(if (prim less_than value limit : Bool)\n      then " + bind("(store32 memory valueAt (wrapAdd32 value (1 : UInt32)))", "written", R, some(R, "(written, (0 : UInt32))"))
                        + "\n      else " + bind("(store8 memory holder (1 : UInt8))", "flagged", R, some(R, "(flagged, (1 : UInt32))")) + ")"))))))

# 4. Two words exchanged: the two addresses may be the same.
out.append(definition("swap", [f"memory : {M}", "left : UInt64", "right : UInt64"], f"(Option {M})",
    bind("(load64 memory left)", "one", M,
         bind("(load64 memory right)", "other", M,
              bind("(store64 memory left other)", "once", M, "(store64 once right one)")))))

# 5. A 16-bit word turned and mixed in place; the old word is returned.
R16 = f"({M} * UInt16)"
out.append(definition("turn16", ["word : UInt16"], "UInt16",
    """(match (prim shift_left word (3 : UInt32) : (Option UInt16))
    | Option.none => (0 : UInt16)
    | Option.some high => (match (prim shift_right word (13 : UInt32) : (Option UInt16))
      | Option.none => (0 : UInt16)
      | Option.some low => (prim bit_or high low : UInt16)))"""))
out.append(definition("mix16", [f"memory : {M}", "place : UInt64", "salt : UInt16"], f"(Option {R16})",
    bind("(load16 memory place)", "old", R16,
         bind("(store16 memory place (prim bit_xor (turn16 old) salt : UInt16))", "written", R16, some(R16, "(written, old)")))))

# 6. An addition between a lock and an unlock. The two are trusted-base primitives: each has
# a body here, its specification on one processor, and is replaced by the real routine when
# the model is translated.
out.append(definition("lockSpec", [f"memory : {M}", "lock : UInt64"], f"(Option {M})", "(store32 memory lock (1 : UInt32))"))
out.append(definition("unlockSpec", [f"memory : {M}", "lock : UInt64"], f"(Option {M})", "(store32 memory lock (0 : UInt32))"))
out.append(definition("guardedAdd", [f"memory : {M}", "lock : UInt64", "place : UInt64", "amount : UInt32"], f"(Option {R})",
    bind("(lockSpec memory lock)", "held", R,
         bind("(load32 held place)", "value", R,
              "(let sum : UInt32 := (wrapAdd32 value amount); "
              + bind("(store32 held place sum)", "written", R,
                     bind("(unlockSpec written lock)", "released", R, some(R, "(released, sum)"))) + ")"))))

text = ("\\begin{lexlean}{Standin}\n\\useglossary{lexlean.std.nat@1.2.0}\n\\useglossary{standin.titles@1.0.0}\n\\title{Stand-in functions}\n"
        "\\begin{semanticmodule}\n" + "\n".join(out) + "\\end{semanticmodule}\n\\end{lexlean}\n")
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as handle:
    handle.write(text)
