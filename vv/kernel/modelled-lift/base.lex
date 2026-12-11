inductive{
  name: Ranges,
  type_parameters: [],
  parameters: [],
  constructors: [
    {name: empty, fields: []},
    {name: more, fields: [UInt64, UInt64, Ranges]}
  ]
}

inductive{
  name: Machine,
  type_parameters: [],
  parameters: [],
  constructors: [
    {name: record, fields: [Ranges, Ranges, Ranges, UInt64, UInt64, UInt64]}
  ]
}

inductive{
  name: Why,
  type_parameters: [],
  parameters: [],
  constructors: [
    {name: outside, fields: []},
    {name: double_free, fields: []},
    {name: not_a_start, fields: []},
    {name: not_owner, fields: []},
    {name: overlaps, fields: []},
    {name: relock, fields: []},
    {name: no_task, fields: []}
  ]
}

inductive{
  name: Step,
  type_parameters: [],
  parameters: [],
  constructors: [
    {name: returned, fields: [(Map UInt64 UInt8), Machine, UInt64]},
    {name: blocked, fields: []},
    {name: unmodelled, fields: []},
    {name: fault, fields: [Why]},
    {name: trapped, fields: []}
  ]
}

definition{
  name: bLive,
  parameters: [machine : Machine],
  result: Ranges,
  body: (match machine
    | Machine.record live freed globals low high current => live),
  axioms: [Quot.sound, propext]
}

definition{
  name: bFreed,
  parameters: [machine : Machine],
  result: Ranges,
  body: (match machine
    | Machine.record live freed globals low high current => freed),
  axioms: [Quot.sound, propext]
}

definition{
  name: bCurrent,
  parameters: [machine : Machine],
  result: UInt64,
  body: (match machine
    | Machine.record live freed globals low high current => current),
  axioms: [Quot.sound, propext]
}

definition{
  name: bWithin,
  parameters: [start : UInt64, length : UInt64, address : UInt64, count : UInt64],
  result: Bool,
  body: (if (prim less_than address start : Bool) then false
    else (if (prim less_than length (kSub address start) : Bool) then false
      else (if (prim less_than (kSub length (kSub address start)) count : Bool) then false else true))),
  axioms: [Quot.sound, propext]
}

definition{
  name: bHolds,
  parameters: [ranges : Ranges, address : UInt64, count : UInt64],
  result: Bool,
  body: (match ranges
    | Ranges.empty => false
    | Ranges.more start length rest => (if (bWithin start length address count) then true else (bHolds rest address count))),
  axioms: [Quot.sound, propext],
  recursive_argument: ranges
}

definition{
  name: bStarts,
  parameters: [ranges : Ranges, address : UInt64],
  result: Bool,
  body: (match ranges
    | Ranges.empty => false
    | Ranges.more start length rest => (if (prim equal start address : Bool) then true else (bStarts rest address))),
  axioms: [Quot.sound, propext],
  recursive_argument: ranges
}

definition{
  name: bLengthAt,
  parameters: [ranges : Ranges, address : UInt64],
  result: UInt64,
  body: (match ranges
    | Ranges.empty => (0 : UInt64)
    | Ranges.more start length rest => (if (prim equal start address : Bool) then length else (bLengthAt rest address))),
  axioms: [Quot.sound, propext],
  recursive_argument: ranges
}

definition{
  name: bWithout,
  parameters: [ranges : Ranges, address : UInt64],
  result: Ranges,
  body: (match ranges
    | Ranges.empty => (ctor Ranges.empty)
    | Ranges.more start length rest => (if (prim equal start address : Bool) then (bWithout rest address)
      else (ctor Ranges.more start length (bWithout rest address)))),
  axioms: [Quot.sound, propext],
  recursive_argument: ranges
}

definition{
  name: bMeets,
  parameters: [start : UInt64, length : UInt64, address : UInt64, count : UInt64],
  result: Bool,
  body: (if (prim equal length (0 : UInt64) : Bool) then false
    else (if (prim equal count (0 : UInt64) : Bool) then false
      else (if (prim less_than address start : Bool) then (prim less_than (kSub start address) count : Bool)
        else (prim less_than (kSub address start) length : Bool)))),
  axioms: [Quot.sound, propext]
}

definition{
  name: bMeetsAny,
  parameters: [ranges : Ranges, address : UInt64, count : UInt64],
  result: Bool,
  body: (match ranges
    | Ranges.empty => false
    | Ranges.more start length rest => (if (bMeets start length address count) then true else (bMeetsAny rest address count))),
  axioms: [Quot.sound, propext],
  recursive_argument: ranges
}

definition{
  name: bStack,
  parameters: [low : UInt64, high : UInt64],
  result: UInt64,
  body: (if (prim less_than high low : Bool) then (0 : UInt64) else (kSub high low)),
  axioms: [Quot.sound, propext]
}

definition{
  name: bValid,
  parameters: [machine : Machine, address : UInt64, count : UInt64],
  result: Bool,
  body: (match machine
    | Machine.record live freed globals low high current =>
      (if (bHolds live address count) then true
        else (if (bHolds globals address count) then true
          else (if (prim equal (bStack low high) (0 : UInt64) : Bool) then false else (bWithin low (bStack low high) address count))))),
  axioms: [Quot.sound, propext]
}

definition{
  name: base_kfree,
  parameters: [memory : (Map UInt64 UInt8), machine : Machine, object : UInt64],
  result: Step,
  body: (if (prim less_than object (17 : UInt64) : Bool) then (ctor Step.returned memory machine (0 : UInt64))
    else (if (bStarts (bLive machine) object)
      then (match machine
        | Machine.record live freed globals low high current =>
          (ctor Step.returned memory
            (ctor Machine.record (bWithout live object) (ctor Ranges.more object (bLengthAt live object) (bWithout freed object)) globals low high current)
            (0 : UInt64)))
      else (if (bStarts (bFreed machine) object) then (ctor Step.fault (ctor Why.double_free)) else (ctor Step.fault (ctor Why.not_a_start))))),
  axioms: [Quot.sound, propext]
}

definition{
  name: base_kmalloc,
  parameters: [memory : (Map UInt64 UInt8), machine : Machine, size : UInt64, flags : UInt64, given : UInt64],
  result: Step,
  body: (if (prim equal size (0 : UInt64) : Bool) then (ctor Step.returned memory machine (16 : UInt64))
    else (if (prim less_than (4194304 : UInt64) size : Bool) then (ctor Step.returned memory machine (0 : UInt64))
      else (if (prim equal given (0 : UInt64) : Bool) then (ctor Step.returned memory machine (0 : UInt64))
        else (match machine
          | Machine.record live freed globals low high current =>
            (if (prim less_than (kAdd given size) given : Bool) then (ctor Step.fault (ctor Why.overlaps))
              else (if (bMeetsAny live given size) then (ctor Step.fault (ctor Why.overlaps))
                else (if (bMeetsAny globals given size) then (ctor Step.fault (ctor Why.overlaps))
                  else (if (bMeets low (bStack low high) given size) then (ctor Step.fault (ctor Why.overlaps))
                    else (ctor Step.returned memory
                      (ctor Machine.record (ctor Ranges.more given size live) (bWithout freed given) globals low high current)
                      given))))))))),
  axioms: [Quot.sound, propext]
}

definition{
  name: bZero,
  parameters: [memory : (Map UInt64 UInt8), address : UInt64, count : Nat],
  result: (Map UInt64 UInt8),
  body: (match count
    | Nat.zero => memory
    | Nat.succ rest => (bZero (prim map_insert memory address (0 : UInt8) : (Map UInt64 UInt8)) (kAdd address (1 : UInt64)) rest)),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: base_kzalloc,
  parameters: [memory : (Map UInt64 UInt8), machine : Machine, size : UInt64, flags : UInt64, given : UInt64],
  result: Step,
  body: (match (base_kmalloc memory machine size flags given)
    | Step.returned taken after object => (if (prim less_than object (17 : UInt64) : Bool) then (ctor Step.returned taken after object)
      else (ctor Step.returned (bZero taken object (prim to_nat size : Nat)) after object))
    | Step.blocked => (ctor Step.blocked)
    | Step.unmodelled => (ctor Step.unmodelled)
    | Step.fault why => (ctor Step.fault why)
    | Step.trapped => (ctor Step.trapped)),
  axioms: [Quot.sound, propext]
}

definition{
  name: bOwner,
  parameters: [word : UInt64],
  result: UInt64,
  body: (prim bit_and word (18446744073709551608 : UInt64) : UInt64),
  axioms: [Quot.sound, propext]
}

definition{
  name: base_mutex_lock,
  parameters: [memory : (Map UInt64 UInt8), machine : Machine, lock : UInt64],
  result: Step,
  body: (if (prim less_than (bCurrent machine) (17 : UInt64) : Bool) then (ctor Step.fault (ctor Why.no_task))
    else (if (bValid machine lock (8 : UInt64)) then
      (match (load64 memory lock)
        | Option.none => (ctor Step.fault (ctor Why.outside))
        | Option.some word => (if (prim equal (bOwner word) (0 : UInt64) : Bool) then
            (match (store64 memory lock (prim bit_or (bCurrent machine) (prim bit_and word (7 : UInt64) : UInt64) : UInt64))
              | Option.none => (ctor Step.fault (ctor Why.outside))
              | Option.some taken => (ctor Step.returned taken machine (0 : UInt64)))
          else (if (prim equal (bOwner word) (bCurrent machine) : Bool) then (ctor Step.fault (ctor Why.relock)) else (ctor Step.blocked))))
    else (ctor Step.fault (ctor Why.outside)))),
  axioms: [Quot.sound, propext]
}

definition{
  name: base_mutex_unlock,
  parameters: [memory : (Map UInt64 UInt8), machine : Machine, lock : UInt64],
  result: Step,
  body: (if (prim less_than (bCurrent machine) (17 : UInt64) : Bool) then (ctor Step.fault (ctor Why.no_task))
    else (if (bValid machine lock (8 : UInt64)) then
      (match (load64 memory lock)
        | Option.none => (ctor Step.fault (ctor Why.outside))
        | Option.some word => (if (prim equal (bOwner word) (bCurrent machine) : Bool) then
            (if (prim equal (prim bit_and word (7 : UInt64) : UInt64) (0 : UInt64) : Bool) then
              (match (store64 memory lock (0 : UInt64))
                | Option.none => (ctor Step.fault (ctor Why.outside))
                | Option.some released => (ctor Step.returned released machine (0 : UInt64)))
              else (ctor Step.unmodelled))
          else (ctor Step.fault (ctor Why.not_owner))))
    else (ctor Step.fault (ctor Why.outside)))),
  axioms: [Quot.sound, propext]
}

definition{
  name: bApart,
  parameters: [ranges : Ranges, globals : Ranges, low : UInt64, high : UInt64],
  result: Bool,
  body: (match ranges
    | Ranges.empty => true
    | Ranges.more start length rest =>
      (if (prim equal length (0 : UInt64) : Bool) then false
        else (if (prim less_than (kAdd start length) start : Bool) then false
          else (if (bMeetsAny rest start length) then false
            else (if (bMeetsAny globals start length) then false
              else (if (bMeets low (bStack low high) start length) then false
                else (bApart rest globals low high))))))),
  axioms: [Quot.sound, propext],
  recursive_argument: ranges
}

definition{
  name: base_sound,
  parameters: [machine : Machine],
  result: Bool,
  body: (match machine
    | Machine.record live freed globals low high current =>
      (if (prim less_than current (17 : UInt64) : Bool) then false
        else (if (prim equal (prim bit_and current (7 : UInt64) : UInt64) (0 : UInt64) : Bool) then
          (if (prim less_than high low : Bool) then false
            else (if (bApart live globals low high) then (bApart globals (ctor Ranges.empty) low high) else false))
        else false))),
  axioms: [Quot.sound, propext]
}

