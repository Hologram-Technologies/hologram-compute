inductive{
  name: Ran,
  type_parameters: [],
  parameters: [],
  constructors: [
    {name: returned, fields: [(Map UInt64 UInt8), UInt64]},
    {name: trapped, fields: []}
  ]
}

definition{
  name: kAdd,
  parameters: [left : UInt64, right : UInt64],
  result: UInt64,
  body: (match (prim checked_add left right : (Option UInt64))
    | Option.some total => total
    | Option.none => (match (prim checked_add (prim bit_not right : UInt64) (1 : UInt64) : (Option UInt64))
      | Option.none => (0 : UInt64)
      | Option.some complement => (match (prim checked_subtract left complement : (Option UInt64))
        | Option.none => (0 : UInt64)
        | Option.some wrapped => wrapped))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kNeg,
  parameters: [value : UInt64],
  result: UInt64,
  body: (kAdd (prim bit_not value : UInt64) (1 : UInt64)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kSub,
  parameters: [left : UInt64, right : UInt64],
  result: UInt64,
  body: (kAdd left (kNeg right)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kShr,
  parameters: [value : UInt64, amount : UInt64],
  result: UInt64,
  body: (if (prim less_than amount (64 : UInt64) : Bool)
    then (match (prim checked_convert amount : (Option UInt32))
      | Option.none => (0 : UInt64)
      | Option.some count => (match (prim shift_right value count : (Option UInt64))
        | Option.none => (0 : UInt64)
        | Option.some moved => moved))
    else (0 : UInt64)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kShl,
  parameters: [value : UInt64, amount : UInt64],
  result: UInt64,
  body: (if (prim equal amount (0 : UInt64) : Bool)
    then value
    else (if (prim less_than amount (64 : UInt64) : Bool)
      then (match (prim checked_convert amount : (Option UInt32))
        | Option.none => (0 : UInt64)
        | Option.some count => (match (prim shift_left (prim bit_and value (kShr (18446744073709551615 : UInt64) amount) : UInt64) count : (Option UInt64))
          | Option.none => (0 : UInt64)
          | Option.some moved => moved))
      else (0 : UInt64))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kTimes,
  parameters: [left : UInt64, right : UInt64],
  result: UInt64,
  body: (match (prim checked_multiply left right : (Option UInt64))
    | Option.none => (0 : UInt64)
    | Option.some product => product),
  axioms: [Quot.sound, propext]
}

definition{
  name: kMul,
  parameters: [left : UInt64, right : UInt64],
  result: UInt64,
  body: (let leftLow : UInt64 := (prim bit_and left (4294967295 : UInt64) : UInt64); (let leftHigh : UInt64 := (kShr left (32 : UInt64)); (let rightLow : UInt64 := (prim bit_and right (4294967295 : UInt64) : UInt64); (let rightHigh : UInt64 := (kShr right (32 : UInt64)); (kAdd (kTimes leftLow rightLow) (kShl (kAdd (kTimes leftHigh rightLow) (kTimes leftLow rightHigh)) (32 : UInt64))))))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kBool,
  parameters: [holds : Bool],
  result: UInt64,
  body: (if holds then (1 : UInt64) else (0 : UInt64)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kSet,
  parameters: [value : UInt64, bit : UInt64],
  result: Bool,
  body: (if (prim equal (prim bit_and value bit : UInt64) (0 : UInt64) : Bool) then false else true),
  axioms: [Quot.sound, propext]
}

definition{
  name: kSlt,
  parameters: [left : UInt64, right : UInt64, sign : UInt64],
  result: Bool,
  body: (prim less_than (prim bit_xor left sign : UInt64) (prim bit_xor right sign : UInt64) : Bool),
  axioms: [Quot.sound, propext]
}

definition{
  name: kSext,
  parameters: [value : UInt64, sign : UInt64, fill : UInt64],
  result: UInt64,
  body: (if (kSet value sign) then (prim bit_or value fill : UInt64) else value),
  axioms: [Quot.sound, propext]
}

definition{
  name: kAshr,
  parameters: [value : UInt64, amount : UInt64, sign : UInt64, mask : UInt64],
  result: UInt64,
  body: (if (kSet value sign)
    then (prim bit_or (kShr value amount) (prim bit_xor mask (kShr mask amount) : UInt64) : UInt64)
    else (kShr value amount)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kUdiv,
  parameters: [left : UInt64, right : UInt64],
  result: (Option UInt64),
  body: (prim checked_quotient left right : (Option UInt64)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kUrem,
  parameters: [left : UInt64, right : UInt64],
  result: (Option UInt64),
  body: (match (prim checked_quotient left right : (Option UInt64))
    | Option.none => (ctor Option.none [UInt64])
    | Option.some quotient => (ctor Option.some [UInt64] (kSub left (kTimes quotient right)))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kSize,
  parameters: [value : UInt64, sign : UInt64, mask : UInt64],
  result: UInt64,
  body: (if (kSet value sign) then (prim bit_and (kNeg value) mask : UInt64) else value),
  axioms: [Quot.sound, propext]
}

definition{
  name: kLeast,
  parameters: [left : UInt64, right : UInt64, sign : UInt64, mask : UInt64],
  result: Bool,
  body: (if (prim equal left sign : Bool) then (prim equal right mask : Bool) else false),
  axioms: [Quot.sound, propext]
}

definition{
  name: kSdiv,
  parameters: [left : UInt64, right : UInt64, sign : UInt64, mask : UInt64],
  result: (Option UInt64),
  body: (if (kLeast left right sign mask)
    then (ctor Option.none [UInt64])
    else (match (prim checked_quotient (kSize left sign mask) (kSize right sign mask) : (Option UInt64))
      | Option.none => (ctor Option.none [UInt64])
      | Option.some quotient => (if (prim equal (kSet left sign) (kSet right sign) : Bool)
        then (ctor Option.some [UInt64] (prim bit_and quotient mask : UInt64))
        else (ctor Option.some [UInt64] (prim bit_and (kNeg quotient) mask : UInt64))))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kSrem,
  parameters: [left : UInt64, right : UInt64, sign : UInt64, mask : UInt64],
  result: (Option UInt64),
  body: (if (kLeast left right sign mask)
    then (ctor Option.none [UInt64])
    else (match (kUrem (kSize left sign mask) (kSize right sign mask))
      | Option.none => (ctor Option.none [UInt64])
      | Option.some rest => (if (kSet left sign)
        then (ctor Option.some [UInt64] (prim bit_and (kNeg rest) mask : UInt64))
        else (ctor Option.some [UInt64] rest)))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kFshl,
  parameters: [high : UInt64, low : UInt64, amount : UInt64, width : UInt64, mask : UInt64],
  result: UInt64,
  body: (match (kUrem amount width)
    | Option.none => high
    | Option.some turn => (if (prim equal turn (0 : UInt64) : Bool)
      then high
      else (prim bit_or (prim bit_and (kShl high turn) mask : UInt64) (kShr low (kSub width turn)) : UInt64))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kFshr,
  parameters: [high : UInt64, low : UInt64, amount : UInt64, width : UInt64, mask : UInt64],
  result: UInt64,
  body: (match (kUrem amount width)
    | Option.none => low
    | Option.some turn => (if (prim equal turn (0 : UInt64) : Bool)
      then low
      else (prim bit_or (kShr low turn) (prim bit_and (kShl high (kSub width turn)) mask : UInt64) : UInt64))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kWide,
  parameters: [byte : UInt8],
  result: UInt64,
  body: (match (prim checked_convert byte : (Option UInt64))
    | Option.none => (0 : UInt64)
    | Option.some wide => wide),
  axioms: [Quot.sound, propext]
}

definition{
  name: kByte,
  parameters: [value : UInt64],
  result: UInt8,
  body: (match (prim checked_convert (prim bit_and value (255 : UInt64) : UInt64) : (Option UInt8))
    | Option.none => (0 : UInt8)
    | Option.some byte => byte),
  axioms: [Quot.sound, propext]
}

definition{
  name: byteOf,
  parameters: [value : UInt64, step : UInt64],
  result: UInt8,
  body: (match (prim checked_multiply step (8 : UInt64) : (Option UInt64))
    | Option.none => (0 : UInt8)
    | Option.some bits => (match (prim checked_convert bits : (Option UInt32))
      | Option.none => (0 : UInt8)
      | Option.some shift => (match (prim shift_right value shift : (Option UInt64))
        | Option.none => (0 : UInt8)
        | Option.some moved => (match (prim checked_convert (prim bit_and moved (255 : UInt64) : UInt64) : (Option UInt8))
          | Option.none => (0 : UInt8)
          | Option.some byte => byte)))),
  axioms: [Quot.sound, propext]
}

definition{
  name: placed,
  parameters: [byte : UInt8, step : UInt64],
  result: UInt64,
  body: (match (prim checked_convert byte : (Option UInt64))
    | Option.none => (0 : UInt64)
    | Option.some wide => (match (prim checked_multiply step (8 : UInt64) : (Option UInt64))
      | Option.none => (0 : UInt64)
      | Option.some bits => (match (prim checked_convert bits : (Option UInt32))
        | Option.none => (0 : UInt64)
        | Option.some shift => (match (prim shift_left wide shift : (Option UInt64))
          | Option.none => (0 : UInt64)
          | Option.some moved => moved)))),
  axioms: [Quot.sound, propext]
}

definition{
  name: loadBytes,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, step : UInt64, fuel : Nat, total : UInt64],
  result: (Option UInt64),
  body: (match fuel
    | Nat.zero => (ctor Option.some [UInt64] total)
    | Nat.succ rest => (match (prim checked_add address step : (Option UInt64))
    | Option.none => (ctor Option.none [UInt64])
    | Option.some place => (match (prim map_lookup memory place : (Option UInt8))
    | Option.none => (ctor Option.none [UInt64])
    | Option.some byte => (match (prim checked_add step (1 : UInt64) : (Option UInt64))
    | Option.none => (ctor Option.none [UInt64])
    | Option.some next => (loadBytes memory address next rest (prim bit_or total (placed byte step) : UInt64)))))),
  axioms: [Quot.sound, propext],
  recursive_argument: fuel
}

definition{
  name: storeBytes,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt64, step : UInt64, fuel : Nat],
  result: (Option (Map UInt64 UInt8)),
  body: (match fuel
    | Nat.zero => (ctor Option.some [(Map UInt64 UInt8)] memory)
    | Nat.succ rest => (match (prim checked_add address step : (Option UInt64))
    | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
    | Option.some place => (match (prim checked_add step (1 : UInt64) : (Option UInt64))
    | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
    | Option.some next => (storeBytes (prim map_insert memory place (byteOf value step) : (Map UInt64 UInt8)) address value next rest)))),
  axioms: [Quot.sound, propext],
  recursive_argument: fuel
}

definition{
  name: load8,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64],
  result: (Option UInt8),
  body: (match (loadBytes memory address (0 : UInt64) 1 (0 : UInt64))
    | Option.none => (ctor Option.none [UInt8])
    | Option.some word => (prim checked_convert word : (Option UInt8))),
  axioms: [Quot.sound, propext]
}

definition{
  name: load16,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64],
  result: (Option UInt16),
  body: (match (loadBytes memory address (0 : UInt64) 2 (0 : UInt64))
    | Option.none => (ctor Option.none [UInt16])
    | Option.some word => (prim checked_convert word : (Option UInt16))),
  axioms: [Quot.sound, propext]
}

definition{
  name: load32,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64],
  result: (Option UInt32),
  body: (match (loadBytes memory address (0 : UInt64) 4 (0 : UInt64))
    | Option.none => (ctor Option.none [UInt32])
    | Option.some word => (prim checked_convert word : (Option UInt32))),
  axioms: [Quot.sound, propext]
}

definition{
  name: load64,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64],
  result: (Option UInt64),
  body: (loadBytes memory address (0 : UInt64) 8 (0 : UInt64)),
  axioms: [Quot.sound, propext]
}

definition{
  name: store8,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt8],
  result: (Option (Map UInt64 UInt8)),
  body: (match (prim checked_convert value : (Option UInt64))
    | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
    | Option.some wide => (storeBytes memory address wide (0 : UInt64) 1)),
  axioms: [Quot.sound, propext]
}

definition{
  name: store16,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt16],
  result: (Option (Map UInt64 UInt8)),
  body: (match (prim checked_convert value : (Option UInt64))
    | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
    | Option.some wide => (storeBytes memory address wide (0 : UInt64) 2)),
  axioms: [Quot.sound, propext]
}

definition{
  name: store32,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt32],
  result: (Option (Map UInt64 UInt8)),
  body: (match (prim checked_convert value : (Option UInt64))
    | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
    | Option.some wide => (storeBytes memory address wide (0 : UInt64) 4)),
  axioms: [Quot.sound, propext]
}

definition{
  name: store64,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt64],
  result: (Option (Map UInt64 UInt8)),
  body: (storeBytes memory address value (0 : UInt64) 8),
  axioms: [Quot.sound, propext]
}

definition{
  name: kLoad1,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64],
  result: (Option UInt64),
  body: (match (load8 memory address)
    | Option.none => (ctor Option.none [UInt64])
    | Option.some word => (prim checked_convert word : (Option UInt64))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kStore1,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt64],
  result: (Option (Map UInt64 UInt8)),
  body: (match (prim checked_convert (prim bit_and value (255 : UInt64) : UInt64) : (Option UInt8))
    | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
    | Option.some narrow => (store8 memory address narrow)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kLoad2,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64],
  result: (Option UInt64),
  body: (match (load16 memory address)
    | Option.none => (ctor Option.none [UInt64])
    | Option.some word => (prim checked_convert word : (Option UInt64))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kStore2,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt64],
  result: (Option (Map UInt64 UInt8)),
  body: (match (prim checked_convert (prim bit_and value (65535 : UInt64) : UInt64) : (Option UInt16))
    | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
    | Option.some narrow => (store16 memory address narrow)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kLoad4,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64],
  result: (Option UInt64),
  body: (match (load32 memory address)
    | Option.none => (ctor Option.none [UInt64])
    | Option.some word => (prim checked_convert word : (Option UInt64))),
  axioms: [Quot.sound, propext]
}

definition{
  name: kStore4,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt64],
  result: (Option (Map UInt64 UInt8)),
  body: (match (prim checked_convert (prim bit_and value (4294967295 : UInt64) : UInt64) : (Option UInt32))
    | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
    | Option.some narrow => (store32 memory address narrow)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kLoad8,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64],
  result: (Option UInt64),
  body: (load64 memory address),
  axioms: [Quot.sound, propext]
}

definition{
  name: kStore8,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt64],
  result: (Option (Map UInt64 UInt8)),
  body: (store64 memory address value),
  axioms: [Quot.sound, propext]
}

definition{
  name: kLoadLoop,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, place : UInt64, count : Nat, total : UInt64],
  result: (Option UInt64),
  body: (match count
    | Nat.zero => (ctor Option.some [UInt64] total)
    | Nat.succ rest => (match (load8 memory (kAdd address place))
      | Option.none => (ctor Option.none [UInt64])
      | Option.some byte => (kLoadLoop memory address (kAdd place (1 : UInt64)) rest (prim bit_or total (kShl (kWide byte) (kTimes place (8 : UInt64))) : UInt64)))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: kLoad,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, count : Nat],
  result: (Option UInt64),
  body: (kLoadLoop memory address (0 : UInt64) count (0 : UInt64)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kStore,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, value : UInt64, count : Nat],
  result: (Option (Map UInt64 UInt8)),
  body: (match count
    | Nat.zero => (ctor Option.some [(Map UInt64 UInt8)] memory)
    | Nat.succ rest => (match (store8 memory address (kByte value))
      | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
      | Option.some next => (kStore next (kAdd address (1 : UInt64)) (kShr value (8 : UInt64)) rest))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: kCopyUp,
  parameters: [memory : (Map UInt64 UInt8), target : UInt64, origin : UInt64, count : Nat],
  result: (Option (Map UInt64 UInt8)),
  body: (match count
    | Nat.zero => (ctor Option.some [(Map UInt64 UInt8)] memory)
    | Nat.succ rest => (match (load8 memory origin)
      | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
      | Option.some byte => (match (store8 memory target byte)
        | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
        | Option.some next => (kCopyUp next (kAdd target (1 : UInt64)) (kAdd origin (1 : UInt64)) rest)))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: kCopyDown,
  parameters: [memory : (Map UInt64 UInt8), target : UInt64, origin : UInt64, count : Nat],
  result: (Option (Map UInt64 UInt8)),
  body: (match count
    | Nat.zero => (ctor Option.some [(Map UInt64 UInt8)] memory)
    | Nat.succ rest => (match (load8 memory (kSub origin (1 : UInt64)))
      | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
      | Option.some byte => (match (store8 memory (kSub target (1 : UInt64)) byte)
        | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
        | Option.some next => (kCopyDown next (kSub target (1 : UInt64)) (kSub origin (1 : UInt64)) rest)))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: kCopy,
  parameters: [memory : (Map UInt64 UInt8), target : UInt64, origin : UInt64, length : UInt64, count : Nat],
  result: (Option (Map UInt64 UInt8)),
  body: (if (prim less_than origin target : Bool) then (kCopyDown memory (kAdd target length) (kAdd origin length) count) else (kCopyUp memory target origin count)),
  axioms: [Quot.sound, propext]
}

definition{
  name: kFill,
  parameters: [memory : (Map UInt64 UInt8), target : UInt64, byte : UInt8, count : Nat],
  result: (Option (Map UInt64 UInt8)),
  body: (match count
    | Nat.zero => (ctor Option.some [(Map UInt64 UInt8)] memory)
    | Nat.succ rest => (match (store8 memory target byte)
      | Option.none => (ctor Option.none [(Map UInt64 UInt8)])
      | Option.some next => (kFill next (kAdd target (1 : UInt64)) byte rest))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: kOnes,
  parameters: [value : UInt64, count : Nat, total : UInt64],
  result: UInt64,
  body: (match count
    | Nat.zero => total
    | Nat.succ rest => (kOnes (kShr value (1 : UInt64)) rest (kAdd total (prim bit_and value (1 : UInt64) : UInt64)))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: kTrailing,
  parameters: [value : UInt64, count : Nat, total : UInt64],
  result: UInt64,
  body: (match count
    | Nat.zero => total
    | Nat.succ rest => (if (kSet value (1 : UInt64)) then total else (kTrailing (kShr value (1 : UInt64)) rest (kAdd total (1 : UInt64))))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: kLeading,
  parameters: [value : UInt64, sign : UInt64, count : Nat, total : UInt64],
  result: UInt64,
  body: (match count
    | Nat.zero => total
    | Nat.succ rest => (if (kSet value sign) then total else (kLeading (kShl value (1 : UInt64)) sign rest (kAdd total (1 : UInt64))))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: kCall,
  parameters: [callbacks : (Map UInt64 (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) UInt64))))))), target : UInt64, argA : UInt64, argB : UInt64, argC : UInt64, argD : UInt64, argE : UInt64, argF : UInt64],
  result: (Option UInt64),
  body: (match (prim map_lookup callbacks target : (Option (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) UInt64))))))))
    | Option.none => (ctor Option.none [UInt64])
    | Option.some callee => (ctor Option.some [UInt64] (apply (apply (apply (apply (apply (apply callee argA) argB) argC) argD) argE) argF))),
  axioms: [Quot.sound, propext]
}
