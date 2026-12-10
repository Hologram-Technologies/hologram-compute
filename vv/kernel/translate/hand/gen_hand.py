"""Writes src/Hand.lex.tex: three hand models over the eight load and store definitions.

  gen_hand.py STANDIN_MODULE TRIAL_MODULE OUT

The eight and their four helpers are taken word for word from the stand-in module, so their
content addresses are the pinned ones. The parts that touch no memory (`hexValue`, the
SipHash rounds) are taken word for word from the ten hand models of the pointer-form trial
(holo-linux pull request 26, `Trial.lex.tex`), which were written from the functions'
described behaviour. The parts that read and write memory are written again here over the
eight, and each function gets an entry with the C function's own arguments and result.

No line here comes from kernel source.
"""
import re
import sys

M = "(Map UInt64 UInt8)"
AX = "  axioms: [Quot.sound, propext]"
BS = chr(92)


def blocks(path):
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    body = text.split(BS + "begin{semanticmodule}\n", 1)[1].split(BS + "end{semanticmodule}", 1)[0]
    found = {}
    for block in re.split(r"\n(?=(?:definition|inductive|theorem)\{)", body):
        named = re.search(r"name: (\w+),", block)
        if named:
            found[named.group(1)] = block.strip() + "\n"
    return found


def none(t):
    return f"(ctor Option.none [{t}])"


def some(t, v):
    return f"(ctor Option.some [{t}] {v})"


def bind(value, name, result, body):
    return f"(match {value}\n    | Option.none => {none(result)}\n    | Option.some {name} => {body})"


def definition(name, parameters, result, body, fuel=None):
    text = "definition{\n  name: " + name + ",\n  parameters: [" + ", ".join(parameters) + "],\n  result: " + result + ",\n  body: " + body + ",\n" + AX
    return text + (",\n  recursive_argument: " + fuel if fuel else "") + "\n}\n"


mine, trial = blocks(sys.argv[1]), blocks(sys.argv[2])
out = [mine[n] for n in ["byteOf", "placed", "loadBytes", "storeBytes"] + ["load%d" % b for b in (8, 16, 32, 64)] + ["store%d" % b for b in (8, 16, 32, 64)]]
out += [trial[n] for n in ["hexValue", "wrapAdd64", "rotateLeft64", "SipState", "sipRound", "sipAbsorb", "sipFinish"]]

# int hex_to_bin(unsigned char): the digit's value, or -1.
out.append(definition("hexToBin", ["character : UInt8"], "UInt32",
    "(match (hexValue character)\n    | Option.none => (4294967295 : UInt32)\n    | Option.some digit => (match (prim checked_convert digit : (Option UInt32))\n"
    "      | Option.none => (4294967295 : UInt32)\n      | Option.some wide => wide))"))

# int hex2bin(u8 *dst, const char *src, size_t count): count bytes from pairs of digits; 0, or
# -22 at the first character that is not a digit. The low character is read only after the
# high one was a digit, and a byte is written only after both were.
R = f"({M} * UInt32)"
bad = some(R, "(memory, (4294967274 : UInt32))")
out.append(definition("hexTwoLoop", [f"memory : {M}", "target : UInt64", "source : UInt64", "fuel : Nat"], f"(Option {R})",
    "(match fuel\n    | Nat.zero => " + some(R, "(memory, (0 : UInt32))") + "\n    | Nat.succ rest => "
    + bind("(load8 memory source)", "highCharacter", R,
           "(match (hexValue highCharacter)\n      | Option.none => " + bad + "\n      | Option.some high => "
           + bind("(prim checked_add source (1 : UInt64) : (Option UInt64))", "lowPlace", R,
                  bind("(load8 memory lowPlace)", "lowCharacter", R,
                       "(match (hexValue lowCharacter)\n        | Option.none => " + bad + "\n        | Option.some low => "
                       + bind("(prim shift_left high (4 : UInt32) : (Option UInt8))", "moved", R,
                              bind("(store8 memory target (prim bit_or moved low : UInt8))", "written", R,
                                   bind("(prim checked_add target (1 : UInt64) : (Option UInt64))", "nextTarget", R,
                                        bind("(prim checked_add lowPlace (1 : UInt64) : (Option UInt64))", "nextSource", R,
                                             "(hexTwoLoop written nextTarget nextSource rest)")))) + ")")) + ")") + ")", fuel="fuel"))
out.append(definition("hexTwo", [f"memory : {M}", "target : UInt64", "source : UInt64", "count : UInt64"], f"(Option {R})",
    "(hexTwoLoop memory target source (prim to_nat count : Nat))"))

# u64 siphash_2u64(u64, u64, const siphash_key_t *): the key is two 64-bit words at the pointer.
tail = re.search(r"\(ctor Option\.some \[UInt64\] (\(sipFinish .*)\)\)\)\),\n", trial["siphashTwoWords"], re.S).group(1)
out.append(definition("siphashTwo", [f"memory : {M}", "wordA : UInt64", "wordB : UInt64", "key : UInt64"], "(Option UInt64)",
    bind("(load64 memory key)", "keyLow", "UInt64",
         bind("(prim checked_add key (8 : UInt64) : (Option UInt64))", "keyHighPlace", "UInt64",
              bind("(load64 memory keyHighPlace)", "keyHigh", "UInt64", some("UInt64", tail))))))

text = (BS + "begin{lexlean}{Hand}\n" + BS + "useglossary{lexlean.std.nat@1.2.0}\n" + BS + "useglossary{standin.titles@1.0.0}\n" + BS + "title{Stand-in functions}\n"
        + BS + "begin{semanticmodule}\n" + "\n".join(out) + BS + "end{semanticmodule}\n" + BS + "end{lexlean}\n")
with open(sys.argv[3], "w", encoding="utf-8", newline="\n") as handle:
    handle.write(text)
