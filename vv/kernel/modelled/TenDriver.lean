import KernelTrial.Trial
open KernelTrial.Trial

/-! Evaluator for the ten trial models (holo-linux, `modelled/ten`) on recorded calls. Written by the
pointer-form session; carries no kernel content.
Line: `address rdi rsi rdx <empty> ret e0 regs window...` where each window is `before>after` hex for one
pointer argument in order, and kobj_attr_show may end with `call:rdi,rsi,rdx>returned`.
Hand-written test code: Lean's compiler and this driver are trusted; nothing here is proved. -/

def hexDigit (c : Char) : Nat := if c.isDigit then c.toNat - 48 else c.toNat - 87
def hexNat (s : String) : Nat := s.foldl (fun acc c => acc * 16 + hexDigit c) 0

def bytesFrom (h : String) : Array Nat := Id.run do
  let cs := h.toList.toArray
  let mut out : Array Nat := #[]
  for i in [0:cs.size / 2] do
    out := out.push (hexDigit cs[2*i]! * 16 + hexDigit cs[2*i+1]!)
  return out

abbrev Memory := List (Prod UInt64 UInt8)

def insertAll (m : Memory) (base : Nat) (bytes : Array Nat) : Memory := Id.run do
  let mut out := m
  for i in [0:bytes.size] do
    out := LexLeanCollections.mapInsert out (base + i).toUInt64 bytes[i]!.toUInt8
  return out

/-- Does the model's memory hold exactly the recorded after-bytes in each window? -/
def windowsMatch (m : Memory) (windows : List (Nat × Array Nat)) : Bool :=
  windows.all fun (base, after) =>
    (List.range after.size).all fun i =>
      LexLeanCollections.mapLookup m (base + i).toUInt64 == some after[i]!.toUInt8

inductive Verdict | agree | differ | noClaim | trapped
  deriving BEq, Inhabited

def pointerArgs (name : String) : List Nat :=
  match name with
  | "ext4_getfsmap_dev_compare" => [0, 1]
  | "chksum_final" => [0, 1]
  | "dim_turn" => [0]
  | "hex2bin" => [0, 1]
  | "fscache_hash" => [1]
  | "siphash_2u64" => [2]
  | "kobj_attr_show" => [0, 1, 2]
  | _ => []

def sameBool (b : Bool) : Verdict := if b then .agree else .differ

def judge (name : String) (line : String) : Verdict := Id.run do
  let w := ((line.splitOn " ").filter (· ≠ "")).toArray
  if w.size < 7 then return .differ
  let ret := w[4]!
  let regs := ((w[6]!.splitOn ",").map hexNat).toArray
  let ptrs := pointerArgs name
  let windowWords := (w.toList.drop 7).filter (fun s => !s.startsWith "call:")
  let callWord := (w.toList.drop 7).find? (·.startsWith "call:")
  if windowWords.length != ptrs.length then return .differ
  let mut before : Memory := []
  let mut afterWindows : List (Nat × Array Nat) := []
  let mut unchanged := true
  for (p, word) in ptrs.zip windowWords do
    match word.splitOn ">" with
    | [b, a] =>
      before := insertAll before regs[p]! (bytesFrom b)
      afterWindows := afterWindows ++ [(regs[p]!, bytesFrom a)]
      if b != a then unchanged := false
    | _ => return .differ
  let r0 := regs[0]!
  let r1 := regs[1]!
  let r2 := regs[2]!
  if ret.startsWith "trap:" && name != "zlib_deflate_workspacesize" then return .trapped
  let retNat := hexNat ret
  match name with
  | "ext4_getfsmap_dev_compare" =>
    match devCompare before r0.toUInt64 r1.toUInt64 with
    | none => return .noClaim
    | some v => return sameBool (v.toUInt32.toNat == retNat && unchanged)
  | "chksum_final" =>
    match checksumFinal before r0.toUInt64 r1.toUInt64 with
    | none => return .noClaim
    | some (m, v) => return sameBool (v.toUInt32.toNat == retNat && windowsMatch m afterWindows)
  | "HUF_selectDecoder" =>
    match selectDecoder r0.toUInt64 r1.toUInt64 with
    | none => return .noClaim
    | some v => return sameBool (v.toNat == retNat)
  | "dim_turn" =>
    match dimTurn before r0.toUInt64 with
    | none => return .noClaim
    | some m => return sameBool (windowsMatch m afterWindows)
  | "hex2bin" =>
    match hexToBytes before r0.toUInt64 r1.toUInt64 r2.toUInt64 with
    | none => return .noClaim
    | some (m, v) => return sameBool (v.toUInt32.toNat == retNat && windowsMatch m afterWindows)
  | "fscache_hash" =>
    match fscacheHash before r0.toUInt32 r1.toUInt64 r2.toUInt64 with
    | none => return .noClaim
    | some v => return sameBool (v.toNat == retNat && unchanged)
  | "siphash_2u64" =>
    match siphashTwoWords before r0.toUInt64 r1.toUInt64 r2.toUInt64 with
    | none => return .noClaim
    | some v => return sameBool (v.toNat == retNat && unchanged)
  | "zstd_is_error" =>
    return sameBool ((zstdIsError r0.toUInt64).toNat == retNat)
  | "kobj_attr_show" =>
    -- The stand-in callee returns the recorded value only when called with the recorded arguments.
    let callbacks : List (Prod UInt64 (UInt64 → UInt64 → UInt64 → Int64)) :=
      match callWord with
      | none => []
      | some c =>
        match (String.mk (c.toList.drop 5)).splitOn ">" with
        | [args, returned] =>
          let a := ((args.splitOn ",").map hexNat).toArray
          let back := (hexNat returned).toUInt64.toInt64
          let slot := (List.range 8).foldl (fun acc i =>
            acc + ((LexLeanCollections.mapLookup before (r1 + 16 + i).toUInt64).getD 0).toNat * 256 ^ i) 0
          [(slot.toUInt64, fun x y z =>
            if x.toNat == a[0]! && y.toNat == a[1]! && z.toNat == a[2]! then back else back + 1)]
        | _ => []
    match attributeShow before callbacks r0.toUInt64 r1.toUInt64 r2.toUInt64 with
    | none => return .noClaim
    | some v => return sameBool (v.toUInt64.toNat == retNat && unchanged)
  | "zlib_deflate_workspacesize" =>
    match zlibDeflateWorkspaceSize r0.toUInt32.toInt32 r1.toUInt32.toInt32 with
    | none => return .noClaim
    | some Sizing.bug => return sameBool (ret == "trap:ill")
    | some (Sizing.size v) => return sameBool (!ret.startsWith "trap:" && v.toUInt32.toNat == retNat)
  | _ => return .differ

def main (args : List String) : IO UInt32 := do
  let name := args.headD ""
  let lines := (← IO.FS.lines (args.getD 1 "")).filter (· ≠ "")
  let t0 ← IO.monoNanosNow
  let verdicts := lines.map (judge name)
  let count (v : Verdict) := (verdicts.filter (· == v)).size
  let agree := count .agree
  let differ := count .differ
  let noClaim := count .noClaim
  let trapped := count .trapped
  let t1 ← IO.monoNanosNow
  IO.println s!"{name}: calls {lines.size} agree {agree} differ {differ} no-claim {noClaim} trapped {trapped} ns {t1 - t0}"
  match (List.range lines.size).find? (fun i => verdicts[i]! == .differ) with
  | some i => IO.println s!"  first differing call, line {i + 1}: {String.mk ((lines[i]!).toList.take 400)}"
  | none => pure ()
  match (List.range lines.size).find? (fun i => verdicts[i]! == .noClaim) with
  | some i => IO.println s!"  first no-claim call, line {i + 1}: {String.mk ((lines[i]!).toList.take 200)}"
  | none => pure ()
  return (if differ == 0 then 0 else 1)
