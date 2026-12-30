definition{
  name: kImport,
  parameters: [imports : (Map UInt64 (Fn ((Map UInt64 UInt8)) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Option Ran))))))))), key : UInt64, memory : (Map UInt64 UInt8), argA : UInt64, argB : UInt64, argC : UInt64, argD : UInt64, argE : UInt64, argF : UInt64],
  result: (Option Ran),
  body: (match (prim map_lookup imports key : (Option (Fn ((Map UInt64 UInt8)) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Fn (UInt64) (Option Ran))))))))))
    | Option.none => (ctor Option.none [Ran])
    | Option.some callee => (apply (apply (apply (apply (apply (apply (apply callee memory) argA) argB) argC) argD) argE) argF)),
  axioms: [Quot.sound, propext]
}
