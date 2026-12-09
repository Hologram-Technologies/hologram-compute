import KernelModelled.Lifted
import Table
open KernelModelled.Lifted

/-! Runs lifted definitions on recorded calls and counts where they differ.

One driver for every lifted function: `Table.lean`, written beside the lifted module, says for
each function which arguments are pointers, how wide the value it returns is, and how to call
its definition on six registers.

A line of a calls file: `address rdi rsi rdx <empty> ret e0 regs window...`, where `ret` is the
value returned or `trap:ill`, `trap:fpe`, `trap:segv`; `regs` is the six argument registers;
each window is `before>after` in hex for one pointer argument, in order; and a call made through
a pointer to the recorder's stand-in adds `call:rdi,rsi,rdx>returned`.

What is compared: the value returned, cut to its width, and every byte of every window after the
call. `trap:ill` must be the model's `trapped`. Where the model answers `none` it makes no claim
(a byte it was not given, a division by zero, out of fuel). For a call through a pointer, every
8-byte value in the windows is given the stand-in, which returns the recorded value only when
called with the recorded arguments.

Hand-written test code: Lean's compiler and this driver are trusted; nothing here is proved. -/

def hexDigit (c : Char) : Nat := if c.isDigit then c.toNat - 48 else c.toNat - 87
def hexNat (s : String) : Nat := s.foldl (fun acc c => acc * 16 + hexDigit c) 0

def bytesFrom (h : String) : Array Nat := Id.run do
  let cs := h.toList.toArray
  let mut out : Array Nat := #[]
  for i in [0:cs.size / 2] do
    out := out.push (hexDigit cs[2*i]! * 16 + hexDigit cs[2*i+1]!)
  return out

def insertAll (m : Memory) (base : Nat) (bytes : Array Nat) : Memory := Id.run do
  let mut out := m
  for i in [0:bytes.size] do
    out := LexLeanCollections.mapInsert out (base + i).toUInt64 bytes[i]!.toUInt8
  return out

def windowsMatch (m : Memory) (windows : List (Nat × Array Nat)) : Bool :=
  windows.all fun (base, after) =>
    (List.range after.size).all fun i =>
      LexLeanCollections.mapLookup m (base + i).toUInt64 == some after[i]!.toUInt8

inductive Verdict | agree | differ | noClaim | trapped
  deriving BEq, Inhabited

def sameBool (b : Bool) : Verdict := if b then .agree else .differ

def fuel : Nat := 1000000

def judge (entry : Entry) (line : String) : Verdict := Id.run do
  let w := ((line.splitOn " ").filter (· ≠ "")).toArray
  if w.size < 7 then return .differ
  let ret := w[4]!
  let regs := ((w[6]!.splitOn ",").map hexNat).toArray
  let rest := w.toList.drop 7
  let windowWords := rest.filter (fun s => !s.startsWith "call:")
  let callWord := rest.find? (·.startsWith "call:")
  if windowWords.length != entry.pointers.length then return .differ
  let mut before : Memory := []
  let mut afterWindows : List (Nat × Array Nat) := []
  let mut targets : Array Nat := #[]
  for (p, word) in entry.pointers.zip windowWords do
    match word.splitOn ">" with
    | [b, a] =>
      let bb := bytesFrom b
      before := insertAll before regs[p]! bb
      afterWindows := afterWindows ++ [(regs[p]!, bytesFrom a)]
      for i in [0:bb.size - 7] do
        let v := (List.range 8).foldl (fun acc k => acc + bb[i + k]! * 256 ^ k) 0
        if v != 0 then targets := targets.push v
    | _ => return .differ
  let unexpected : Callee := fun _ _ _ _ _ _ => 0x5A5A5A5A5A5A5A5A
  let standIn : Callee :=
    match callWord with
    | none => unexpected
    | some c =>
      match (String.mk (c.toList.drop 5)).splitOn ">" with
      | [args, returned] =>
        let a := ((args.splitOn ",").map hexNat).toArray
        let back := (hexNat returned).toUInt64
        fun x y z _ _ _ => if x.toNat == a[0]! && y.toNat == a[1]! && z.toNat == a[2]! then back else back + 1
      | _ => unexpected
  let keys := (targets.qsort (· < ·)).toList.eraseDups
  let callbacks : Callbacks := keys.map (fun v => (v.toUInt64, standIn))
  let args : Array UInt64 := (Array.range 6).map (fun i => (regs.getD i 0).toUInt64)
  let answer := entry.run before callbacks fuel args
  if ret == "trap:ill" then
    match answer with
    | none => return .noClaim
    | some Ran.trapped => return .agree
    | some (Ran.returned _ _) => return .differ
  if ret.startsWith "trap:" then
    match answer with
    | none => return .trapped
    | some _ => return .differ
  match answer with
  | none => return .noClaim
  | some Ran.trapped => return .differ
  | some (Ran.returned m v) =>
    let value := if entry.returns == 0 then true else v.toNat % 2 ^ entry.returns == hexNat ret % 2 ^ entry.returns
    return sameBool (value && windowsMatch m afterWindows)

def main (args : List String) : IO UInt32 := do
  let name := args.headD ""
  match entries.find? (·.name == name) with
  | none =>
    IO.println s!"{name}: no lifted definition in the table"
    return 2
  | some entry =>
    let lines := (← IO.FS.lines (args.getD 1 "")).filter (· ≠ "")
    let verdicts := lines.map (judge entry)
    let count (v : Verdict) := (verdicts.filter (· == v)).size
    IO.println s!"{name}: calls {lines.size} agree {count .agree} differ {count .differ} no-claim {count .noClaim} trapped {count .trapped}"
    match (List.range lines.size).find? (fun i => verdicts[i]! == .differ) with
    | some i => IO.println s!"  first differing call: line {i + 1}"
    | none => pure ()
    return 0
