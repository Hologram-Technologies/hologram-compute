definition{name: verdictAgree, parameters: [], result: Nat, body: 0}

definition{name: verdictDiffer, parameters: [], result: Nat, body: 1}

definition{name: verdictNoClaim, parameters: [], result: Nat, body: 2}

definition{name: verdictTrapped, parameters: [], result: Nat, body: 3}

definition{name: verdictHarness, parameters: [], result: Nat, body: 4}

definition{
  name: judgeReturned,
  parameters: [intoData : Bool, valueSame : Bool, windowsSame : Bool, globalsSame : Bool],
  result: Nat,
  body: (if intoData then (verdictNoClaim) else (if (valueSame && (windowsSame && globalsSame)) then (verdictAgree) else (verdictDiffer)))
}

definition{
  name: judgeCall,
  parameters: [original : Nat, model : Nat, outside : Bool, globalsWithImports : Bool, intoData : Bool, valueSame : Bool, windowsSame : Bool, globalsSame : Bool],
  result: Nat,
  body: (if (original =? 5) then (verdictDiffer) else (if outside then (verdictNoClaim) else (if globalsWithImports then (verdictNoClaim) else (if (original =? 2) then (verdictNoClaim) else (if (original =? 1) then (if (model =? 0) then (verdictNoClaim) else (if (model =? 1) then (verdictAgree) else (verdictDiffer))) else (if (original =? 3) then (if (model =? 0) then (verdictTrapped) else (verdictHarness)) else (if (original =? 4) then (if (model =? 0) then (verdictTrapped) else (verdictDiffer)) else (if (model =? 0) then (verdictNoClaim) else (if (model =? 1) then (verdictDiffer) else (judgeReturned intoData valueSame windowsSame globalsSame))))))))))
}

definition{
  name: breaksValueDefectSeen,
  parameters: [model : Nat, windowsSame : Bool, globalsSame : Bool],
  result: Bool,
  body: ((model =? 2) && (not ((judgeCall 0 model false false false false windowsSame globalsSame) =? (verdictDiffer))))
}

theorem{
  name: aDifferentReturnedValueIsSeen,
  parameters: [model : Nat, windowsSame : Bool, globalsSame : Bool],
  statement: ((breaksValueDefectSeen model windowsSame globalsSame) = false),
  proof: linear_arithmetic{definitions: [breaksValueDefectSeen, judgeCall, judgeReturned, verdictAgree, verdictDiffer, verdictHarness, verdictNoClaim, verdictTrapped]},
  axioms: [Quot.sound, propext]
}

definition{
  name: breaksMemoryDefectSeen,
  parameters: [valueSame : Bool, globalsSame : Bool],
  result: Bool,
  body: (not ((judgeCall 0 2 false false false valueSame false globalsSame) =? (verdictDiffer)))
}

theorem{
  name: aDifferentWrittenByteIsSeen,
  parameters: [valueSame : Bool, globalsSame : Bool],
  statement: ((breaksMemoryDefectSeen valueSame globalsSame) = false),
  proof: linear_arithmetic{definitions: [breaksMemoryDefectSeen, judgeCall, judgeReturned, verdictAgree, verdictDiffer, verdictHarness, verdictNoClaim, verdictTrapped]},
  axioms: [Quot.sound, propext]
}

definition{
  name: breaksGlobalDefectSeen,
  parameters: [valueSame : Bool, windowsSame : Bool],
  result: Bool,
  body: (not ((judgeCall 0 2 false false false valueSame windowsSame false) =? (verdictDiffer)))
}

theorem{
  name: aDifferentGlobalIsSeen,
  parameters: [valueSame : Bool, windowsSame : Bool],
  statement: ((breaksGlobalDefectSeen valueSame windowsSame) = false),
  proof: linear_arithmetic{definitions: [breaksGlobalDefectSeen, judgeCall, judgeReturned, verdictAgree, verdictDiffer, verdictHarness, verdictNoClaim, verdictTrapped]},
  axioms: [Quot.sound, propext]
}

definition{
  name: breaksSilentNeverAgrees,
  parameters: [original : Nat, outside : Bool, globalsWithImports : Bool, intoData : Bool, valueSame : Bool, windowsSame : Bool, globalsSame : Bool],
  result: Bool,
  body: ((judgeCall original 0 outside globalsWithImports intoData valueSame windowsSame globalsSame) =? (verdictAgree))
}

theorem{
  name: aModelThatAnswersNothingNeverAgrees,
  parameters: [original : Nat, outside : Bool, globalsWithImports : Bool, intoData : Bool, valueSame : Bool, windowsSame : Bool, globalsSame : Bool],
  statement: ((breaksSilentNeverAgrees original outside globalsWithImports intoData valueSame windowsSame globalsSame) = false),
  proof: linear_arithmetic{definitions: [breaksSilentNeverAgrees, judgeCall, judgeReturned, verdictAgree, verdictDiffer, verdictHarness, verdictNoClaim, verdictTrapped]},
  axioms: [Quot.sound, propext]
}

definition{
  name: breaksSegvNeverDiffers,
  parameters: [model : Nat, outside : Bool, globalsWithImports : Bool, intoData : Bool, valueSame : Bool, windowsSame : Bool, globalsSame : Bool],
  result: Bool,
  body: ((judgeCall 3 model outside globalsWithImports intoData valueSame windowsSame globalsSame) =? (verdictDiffer))
}

theorem{
  name: aCrashedOriginalIsNeverADifference,
  parameters: [model : Nat, outside : Bool, globalsWithImports : Bool, intoData : Bool, valueSame : Bool, windowsSame : Bool, globalsSame : Bool],
  statement: ((breaksSegvNeverDiffers model outside globalsWithImports intoData valueSame windowsSame globalsSame) = false),
  proof: linear_arithmetic{definitions: [breaksSegvNeverDiffers, judgeCall, judgeReturned, verdictAgree, verdictDiffer, verdictHarness, verdictNoClaim, verdictTrapped]},
  axioms: [Quot.sound, propext]
}

definition{
  name: breaksDataAddressNoClaim,
  parameters: [valueSame : Bool, windowsSame : Bool, globalsSame : Bool],
  result: Bool,
  body: (not ((judgeCall 0 2 false false true valueSame windowsSame globalsSame) =? (verdictNoClaim)))
}

theorem{
  name: aPointerIntoTheModelsOwnDataClaimsNothing,
  parameters: [valueSame : Bool, windowsSame : Bool, globalsSame : Bool],
  statement: ((breaksDataAddressNoClaim valueSame windowsSame globalsSame) = false),
  proof: linear_arithmetic{definitions: [breaksDataAddressNoClaim, judgeCall, judgeReturned, verdictAgree, verdictDiffer, verdictHarness, verdictNoClaim, verdictTrapped]},
  axioms: [Quot.sound, propext]
}
