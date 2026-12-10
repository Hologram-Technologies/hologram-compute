inductive{
  name: Machine,
  type_parameters: [],
  parameters: [],
  constructors: [
    {name: record, fields: [(Map UInt64 UInt64), (Map UInt64 UInt8), UInt64]}
  ]
}

inductive{
  name: Step,
  type_parameters: [],
  parameters: [],
  constructors: [
    {name: returned, fields: [(Map UInt64 UInt8), Machine, UInt64]},
    {name: blocked, fields: [(Map UInt64 UInt8), Machine]},
    {name: fault, fields: []},
    {name: trapped, fields: []}
  ]
}

definition{
  name: bStarts,
  parameters: [machine : Machine],
  result: (Map UInt64 UInt64),
  body: (match machine
    | Machine.record starts live current => starts),
  axioms: [Quot.sound, propext]
}

definition{
  name: bLive,
  parameters: [machine : Machine],
  result: (Map UInt64 UInt8),
  body: (match machine
    | Machine.record starts live current => live),
  axioms: [Quot.sound, propext]
}

definition{
  name: bCurrent,
  parameters: [machine : Machine],
  result: UInt64,
  body: (match machine
    | Machine.record starts live current => current),
  axioms: [Quot.sound, propext]
}

definition{
  name: bInside,
  parameters: [machine : Machine, address : UInt64, count : Nat],
  result: Bool,
  body: (match count
    | Nat.zero => true
    | Nat.succ rest => (match (prim map_lookup (bLive machine) address : (Option UInt8))
      | Option.none => false
      | Option.some mark => (if (prim equal mark (1 : UInt8) : Bool) then (bInside machine (kAdd address (1 : UInt64)) rest) else false))),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: bForget,
  parameters: [live : (Map UInt64 UInt8), address : UInt64, count : Nat],
  result: (Map UInt64 UInt8),
  body: (match count
    | Nat.zero => live
    | Nat.succ rest => (bForget (prim map_insert live address (0 : UInt8) : (Map UInt64 UInt8)) (kAdd address (1 : UInt64)) rest)),
  axioms: [Quot.sound, propext],
  recursive_argument: count
}

definition{
  name: base_kfree,
  parameters: [memory : (Map UInt64 UInt8), machine : Machine, object : UInt64],
  result: Step,
  body: (if (prim less_than object (17 : UInt64) : Bool) then (ctor Step.returned memory machine (0 : UInt64))
    else (match (prim map_lookup (bStarts machine) object : (Option UInt64))
      | Option.none => (ctor Step.fault)
      | Option.some length => (if (prim equal length (0 : UInt64) : Bool) then (ctor Step.fault)
        else (ctor Step.returned memory
          (ctor Machine.record (prim map_insert (bStarts machine) object (0 : UInt64) : (Map UInt64 UInt64))
            (bForget (bLive machine) object (prim to_nat length : Nat)) (bCurrent machine))
          (0 : UInt64))))),
  axioms: [Quot.sound, propext]
}

definition{
  name: base_mutex_lock,
  parameters: [memory : (Map UInt64 UInt8), machine : Machine, lock : UInt64],
  result: Step,
  body: (if (bInside machine lock 8) then
      (match (load64 memory lock)
        | Option.none => (ctor Step.fault)
        | Option.some owner => (if (prim equal owner (0 : UInt64) : Bool) then
            (match (store64 memory lock (bCurrent machine))
              | Option.none => (ctor Step.fault)
              | Option.some taken => (ctor Step.returned taken machine (0 : UInt64)))
          else (ctor Step.blocked memory machine)))
    else (ctor Step.fault)),
  axioms: [Quot.sound, propext]
}
