"""Writes the per-construct test module: one small definition for each primitive at each
width, each conversion, and each form of term the translator accepts. Every definition takes
numbers and answers one 64-bit number, so that none and negative answers can be compared too:
none is 2^40, a negative answer -n is 2^41 + n, the least value of a signed type is 2^42.

usage: gen_constructs.py OUT.lex.tex OUT.json"""
import json
import sys

AX = "  axioms: [Quot.sound, propext]"
U = [8, 16, 32, 64]
NONE, NEGATIVE, LEAST = 1 << 40, 1 << 41, 1 << 42
out, entries = [], []


def t(signed, bits):
    return ("Int" if signed else "UInt") + str(bits)


def definition(name, parameters, result, body, fuel=None, entry=True):
    text = "definition{\n  name: " + name + ",\n  parameters: [" + ", ".join(f"{n} : {ty}" for n, ty in parameters) + "],\n  result: " + result + ",\n  body: " + body + ",\n" + AX
    if fuel:
        text += ",\n  recursive_argument: " + fuel
    out.append(text + "\n}\n")
    if entry:
        entries.append({"definition": name, "symbol": "k_" + name, "arguments": [ty for _, ty in parameters]})


def wide(value, ty):
    """A value of an unsigned type as a 64-bit number."""
    if ty == "UInt64":
        return value
    return f"(match (prim checked_convert {value} : (Option UInt64))\n      | Option.none => (0 : UInt64)\n      | Option.some w => w)"


# How each kind of answer becomes one 64-bit number.
for bits in U:
    ty = t(False, bits)
    definition(f"encU{bits}", [("value", f"(Option {ty})")], "UInt64",
               f"(match value\n    | Option.none => ({NONE} : UInt64)\n    | Option.some x => {wide('x', ty)})", entry=False)
    sy = t(True, bits)
    definition(f"encS{bits}", [("value", f"(Option {sy})")], "UInt64",
               f"(match value\n    | Option.none => ({NONE} : UInt64)\n    | Option.some x => (if (prim less_than x (0 : {sy}) : Bool)\n"
               f"      then (match (prim checked_negate x : (Option {sy}))\n        | Option.none => ({LEAST} : UInt64)\n"
               f"        | Option.some n => (match (prim checked_convert n : (Option UInt64))\n          | Option.none => (0 : UInt64)\n"
               f"          | Option.some w => (prim bit_or w ({NEGATIVE} : UInt64) : UInt64)))\n"
               f"      else (match (prim checked_convert x : (Option UInt64))\n        | Option.none => (0 : UInt64)\n        | Option.some w => w)))", entry=False)
definition("encB", [("value", "Bool")], "UInt64", "(if value then (1 : UInt64) else (0 : UInt64))", entry=False)


def enc(signed, bits, value, optional):
    ty = t(signed, bits)
    if not optional:
        value = f"(ctor Option.some [{ty}] {value})"
    return f"(enc{'S' if signed else 'U'}{bits} {value})"


for signed in (False, True):
    for bits in U:
        ty, tag = t(signed, bits), ("s" if signed else "u") + str(bits)
        two = [("left", ty), ("right", ty)]
        for op in ("checked_add", "checked_subtract", "checked_multiply") + (() if signed else ("checked_quotient",)):
            definition(f"{op.replace('checked_', 'c')}_{tag}", two, "UInt64", enc(signed, bits, f"(prim {op} left right : (Option {ty}))", True))
        if signed:
            definition(f"cnegate_{tag}", [("value", ty)], "UInt64", enc(signed, bits, f"(prim checked_negate value : (Option {ty}))", True))
        if not signed:
            for op in ("bit_and", "bit_or", "bit_xor"):
                definition(f"{op}_{tag}", two, "UInt64", enc(signed, bits, f"(prim {op} left right : {ty})", False))
            definition(f"bit_not_{tag}", [("value", ty)], "UInt64", enc(signed, bits, f"(prim bit_not value : {ty})", False))
            for op in ("shift_left", "shift_right"):
                definition(f"{op}_{tag}", [("value", ty), ("amount", "UInt32")], "UInt64", enc(signed, bits, f"(prim {op} value amount : (Option {ty}))", True))
        definition(f"equal_{tag}", two, "UInt64", f"(encB (prim equal left right : Bool))")
        definition(f"less_than_{tag}", two, "UInt64", f"(encB (prim less_than left right : Bool))")
# Every conversion between two widths.
for from_signed in (False, True):
    for from_bits in U:
        for to_signed in (False, True):
            for to_bits in U:
                source, target = t(from_signed, from_bits), t(to_signed, to_bits)
                definition(f"convert_{source.lower()}_{target.lower()}", [("value", source)], "UInt64",
                           enc(to_signed, to_bits, f"(prim checked_convert value : (Option {target}))", True))

# Terms.
definition("choose", [("left", "UInt32"), ("right", "UInt32")], "UInt64",
           "(if (prim less_than left right : Bool) then " + enc(False, 32, "left", False) + " else (if (prim equal left right : Bool) then (7 : UInt64) else " + enc(False, 32, "right", False) + "))")
definition("named_twice", [("left", "UInt16"), ("right", "UInt16")], "UInt64",
           "(let both : UInt16 := (prim bit_xor left right : UInt16); (let again : UInt16 := (prim bit_and both left : UInt16); " + enc(False, 16, "(prim bit_or again both : UInt16)", False) + "))")
out.append("inductive{\n  name: Shape,\n  type_parameters: [],\n  parameters: [],\n  constructors: [\n    {name: point, fields: []},\n    {name: line, fields: [UInt32]},\n    {name: box, fields: [UInt32, UInt32]}\n  ]\n}\n")
definition("shapeOf", [("left", "UInt32"), ("right", "UInt32")], "Shape",
           "(if (prim equal left (0 : UInt32) : Bool) then (ctor Shape.point) else (if (prim less_than left right : Bool) then (ctor Shape.line right) else (ctor Shape.box left right)))", entry=False)
definition("measure", [("left", "UInt32"), ("right", "UInt32")], "UInt64",
           "(match (shapeOf left right)\n    | Shape.point => (5 : UInt64)\n    | Shape.line length => " + enc(False, 32, "length", False)
           + "\n    | Shape.box width height => " + enc(False, 32, "(prim checked_multiply width height : (Option UInt32))", True) + ")")
definition("narrow_sum", [("left", "UInt8"), ("right", "UInt8")], "UInt64",
           enc(False, 8, "(prim checked_add left right : (Option UInt8))", True))
# Counting: a natural number as fuel, taken from a number; addition, multiplication and
# subtraction of natural numbers, each seen through how many steps a count runs.
definition("countDown", [("fuel", "Nat"), ("total", "UInt64")], "UInt64",
           "(match fuel\n    | Nat.zero => total\n    | Nat.succ rest => (match (prim checked_add total (3 : UInt64) : (Option UInt64))\n      | Option.none => (0 : UInt64)\n      | Option.some more => (countDown rest more)))", fuel="fuel", entry=False)
definition("steps", [("count", "UInt8")], "UInt64", "(countDown (prim to_nat count : Nat) (1 : UInt64))")
definition("steps_sum", [("left", "UInt8"), ("right", "UInt8")], "UInt64", "(countDown ((prim to_nat left : Nat) + (prim to_nat right : Nat)) (0 : UInt64))")
definition("steps_product", [("left", "UInt8"), ("right", "UInt8")], "UInt64", "(countDown (prim multiply (prim to_nat left : Nat) (prim to_nat right : Nat) : Nat) (0 : UInt64))")
definition("steps_difference", [("left", "UInt8"), ("right", "UInt8")], "UInt64", "(countDown (prim subtract (prim to_nat left : Nat) (prim to_nat right : Nat) : Nat) (0 : UInt64))")
definition("steps_fixed", [("start", "UInt64")], "UInt64", "(countDown 9 start)")
definition("truth", [("left", "UInt8"), ("right", "UInt8")], "UInt64",
           "(encB (prim equal (prim less_than left right : Bool) true : Bool))")
definition("literals", [("value", "Int64")], "UInt64",
           enc(True, 64, "(prim checked_add value (-9223372036854775807 : Int64) : (Option Int64))", True))

text = ("\\begin{lexlean}{Constructs}\n\\useglossary{lexlean.std.nat@1.2.0}\n\\useglossary{standin.titles@1.0.0}\n\\title{Stand-in functions}\n"
        "\\begin{semanticmodule}\n" + "\n".join(out) + "\\end{semanticmodule}\n\\end{lexlean}\n")
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as handle:
    handle.write(text)
with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as handle:
    json.dump({"entries": entries}, handle, indent=1)
print(len(entries), "entries")
