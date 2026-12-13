import KernelModelled.Lifted
import Table
open KernelModelled.Lifted

/-! Runs lifted definitions on recorded calls and counts where they differ.

One driver for every lifted function: `Table.lean`, written beside the lifted module, says for
each function which arguments are pointers, how wide the value it returns is, and how to call
its definition on six registers.

A `read:PAGE` word is a page the original read outside every window, made by `pageBytes` from
the page and the line's number (from 0) and laid at the page's own address before the call.
`trap:unread` and `trap:unwritten` (with a `fault:r:ADDRESS` or `fault:w:ADDRESS` word) mean the
original faulted outside every window: no claim.

A line of a calls file: `address rdi rsi rdx <empty> ret e0 regs window...`, where `ret` is the
value returned or `trap:ill`, `trap:fpe`, `trap:segv`; `regs` is the six argument registers;
each window is `before>after` in hex for one pointer argument, in order; and a call made through
a pointer to the recorder's stand-in adds `call:rdi,rsi,rdx>returned`.

What is compared: the value returned, cut to its width, and every byte of every window after the
call. `trap:ill` must be the model's `trapped`. Where the model answers `none` it makes no claim
(a byte it was not given, a division by zero, out of fuel). For a call through a pointer, every
8-byte value in the windows is given the stand-in, which returns the recorded value only when
called with the recorded arguments.

The verdict is judgeCall, from the LexLean model judge.lex, whose theorems Lean's kernel proves.
The rest is hand-written and trusted: it reads the line, lays memory and measures what judgeCall is given. -/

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

/-- One call the function made across a call boundary, as the direct step recorded it:
`imp:S:kind:a0,..,a5:writes:ret`. kind is `real` (the original in the unit answered) or `stub`
(a generated answer). An argument is its value in hex, or `*HEX` for a pointer into memory no
window holds (the caller's own frame, an arena): the bytes it pointed at before the call, so
that it is matched by what it points at, never by where. writes are comma-separated, empty, or
`outside` (a write the record cannot place: the line makes no claim); each is `w+offset=hex`
(w the tested function's argument register whose window the bytes land in) or `aK+offset=hex`
(at the callee's own argument K, the bytes it left there). Offsets are hex. -/
structure ImpRec where
  sym : String
  args : Array Nat
  pointed : List (Nat × Array Nat)
  writes : List (Nat × Nat × Array Nat)
  argWrites : List (Nat × Nat × Array Nat)
  ret : Nat
  outside : Bool
  stub : Bool

def parseWrite (part : String) : Option (Nat × Nat × Array Nat) :=
  match part.splitOn "=" with
  | [place, hex] =>
    match place.splitOn "+" with
    | [w, o] => some ((if w.startsWith "a" then String.mk (w.toList.drop 1) else w).toNat!, hexNat o, bytesFrom hex)
    | _ => none
  | _ => none

def parseImp (word : String) : Option ImpRec :=
  match (String.mk (word.toList.drop 4)).splitOn ":" with
  | [sym, kind, args, writes, ret] =>
    let outside := writes == "outside"
    let parts := if outside || writes == "" then [] else writes.splitOn ","
    let ws := (parts.filter (fun p => !p.startsWith "a")).filterMap parseWrite
    let aws := (parts.filter (·.startsWith "a")).filterMap parseWrite
    let words := args.splitOn ","
    let pointed := ((List.range words.length).zip words).filterMap fun (k, a) =>
      if a.startsWith "*" then some (k, bytesFrom (String.mk (a.toList.drop 1))) else none
    let values := (words.map fun a => if a.startsWith "*" then 0 else hexNat a).toArray
    some { sym := sym, args := values, pointed := pointed, writes := ws, argWrites := aws,
           ret := hexNat ret, outside := outside, stub := kind == "stub" }
  | _ => none

def bytesAt (m : Memory) (base : Nat) (want : Array Nat) : Bool :=
  (List.range want.size).all fun k => LexLeanCollections.mapLookup m (base + k).toUInt64 == some want[k]!.toUInt8

/-- The answer to an import: the recorded call of the same function asked the same (each of the
first `count` arguments by value, or for a `*HEX` argument by the bytes the model's argument
points at), its writes laid on the memory (a window's at the tested function's argument, an
`aK` write at the model's own argument K), its value returned. A call the recording does not
have is answered `trapped`, so the line is judged differ: the model made a call the kernel did
not. Where a recorded call could be the same but a `*HEX` span covers bytes the model's memory
does not hold (an out-parameter the caller never wrote), the answer is `none`: no claim, never
a match on bytes the model did not give. Pure: two identical calls get one answer. -/
def answerOf (recs : List ImpRec) (regs : Array Nat) (sym : String) (count : Nat) : Import :=
  fun m a b c d e f =>
    let args := #[a.toNat, b.toNat, c.toNat, d.toNat, e.toNat, f.toNat]
    -- some true: asked the same; some false: asked something else; none: not known, because
    -- a span holds bytes the model's memory does not
    let span (base : Nat) (want : Array Nat) : Option Bool :=
      let held := (List.range want.size).map fun k => LexLeanCollections.mapLookup m (base + k).toUInt64
      if (List.range want.size).any (fun k => match held[k]! with | some v => v != want[k]!.toUInt8 | none => false) then some false
      else if held.any (·.isNone) then none else some true
    let same (r : ImpRec) : Option Bool :=
      (List.range count).foldl (fun acc k =>
        let here := match r.pointed.lookup k with
          | some want => span args[k]! want
          | none => some (r.args.getD k 0 == args[k]!)
        match acc, here with
        | some false, _ => some false
        | _, some false => some false
        | some true, x => x
        | none, _ => none) (some true)
    let ours := recs.filter (·.sym == sym)
    match ours.find? (fun r => same r == some true) with
    | none => if ours.any (fun r => (same r).isNone) then none else some Ran.trapped
    | some r =>
      let laid := r.writes.foldl (fun acc (w, o, bs) => insertAll acc (regs.getD w 0 + o) bs) m
      let after := r.argWrites.foldl (fun acc (k, o, bs) => insertAll acc (args.getD k 0 + o) bs) laid
      some (Ran.returned after r.ret.toUInt64)


-- harness: the original took a segmentation fault where the model returned. Until the
-- recording names every byte the original read, that is a limit of the harness (most likely a
-- read the recording did not capture), not a judgement of the model: never agree, never differ.
inductive Verdict | agree | differ | noClaim | trapped | harness
  deriving BEq, Inhabited

def sameBool (b : Bool) : Verdict := if b then .agree else .differ

def fuel : Nat := 1000000

/-- Kernel units' page generator (direct.py, lane/lift 47b5feac): a page the original read
outside every window, mapped read-only at its address P for call number C of the file. -/
def splitmix (x : UInt64) : UInt64 :=
  let z := x + 0x9E3779B97F4A7C15
  let z := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  z ^^^ (z >>> 31)

def pageBytes (page case : UInt64) : Array Nat := Id.run do
  let salt := splitmix case
  let mut out : Array Nat := #[]
  for i in [0:512] do
    let word := splitmix (page + 8 * i.toUInt64) ^^^ salt
    for k in [0:8] do
      out := out.push ((word >>> (8 * k).toUInt64) &&& 0xFF).toNat
  return out

def judge (entry : Entry) (case : Nat) (line : String) : Verdict := Id.run do
  -- what is decided, the verdict, is judgeCall of the LexLean model (judge.lex), with its theorems;
  -- this code only reads the line, lays memory, runs the model and measures what judgeCall is given
  let verdictOf (n : Nat) : Verdict :=
    if n == 0 then .agree else if n == 1 then .differ else if n == 2 then .noClaim else if n == 3 then .trapped else .harness
  let malformed := verdictOf (judgeCall 5 0 false false false false false false)
  let w := ((line.splitOn " ").filter (· ≠ "")).toArray
  if w.size < 7 then return malformed
  let ret := w[4]!
  let regs := ((w[6]!.splitOn ",").map hexNat).toArray
  let rest := w.toList.drop 7
  let windowWords := rest.filter (fun s => !s.startsWith "call:" && !s.startsWith "imp:" && !s.startsWith "ret-bytes:" && !s.startsWith "fault:" && !s.startsWith "read:" && !s.startsWith "g:")
  let recs := (rest.filter (·.startsWith "imp:")).filterMap parseImp
  let outside := recs.any (·.outside)
  -- each global the model names: g:ADDRESS:BEFORE:AFTER, in the order of its g_ parameters
  let globalWords := (rest.filter (·.startsWith "g:")).map (·.splitOn ":")
  if globalWords.length != entry.globals || globalWords.any (·.length != 4) then return malformed
  let globalsAt := globalWords.map (fun g => (hexNat g[1]!, bytesFrom g[2]!, bytesFrom g[3]!))
  let retBytes := (rest.find? (·.startsWith "ret-bytes:")).map (fun s => bytesFrom (String.mk (s.toList.drop 10)))
  let callWord := rest.find? (·.startsWith "call:")
  if windowWords.length != entry.pointers.length then return malformed
  let mut before : Memory := []
  -- pages the original read outside its windows (read:PAGE), laid first; windows go on top
  for word in rest.filter (·.startsWith "read:") do
    let page := hexNat (String.mk (word.toList.drop 5))
    before := insertAll before page (pageBytes page.toUInt64 case.toUInt64)
  for (addr, was, _) in globalsAt do
    before := insertAll before addr was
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
    | _ => return malformed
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
  let gs : Array UInt64 := (globalsAt.map (fun (addr, _, _) => addr.toUInt64)).toArray
  -- LexLean's map lookup walks keys in ascending order and stops at the first greater one:
  -- the imports are put in that order, as the callbacks are (records list them by symbol).
  let byKey := (entry.imports.toArray.qsort (fun a b => a.2.1 < b.2.1)).toList
  let imports : Imports := byKey.map (fun (sym, key, count) => (key, answerOf recs regs sym count))
  let answer := entry.run gs before callbacks imports fuel args
  -- the original: 0 returned, 1 trap:ill, 2 faulted outside every window, 3 trap:segv, 4 another trap
  let original : Nat :=
    if ret == "trap:unread" || ret == "trap:unwritten" then 2
    else if ret == "trap:ill" then 1
    else if ret == "trap:segv" then 3
    else if ret.startsWith "trap:" then 4 else 0
  let globalsWithImports := entry.globals > 0 && !entry.imports.isEmpty
  match answer with
  | none => return verdictOf (judgeCall original 0 outside globalsWithImports false false false false)
  | some Ran.trapped => return verdictOf (judgeCall original 1 outside globalsWithImports false false false false)
  | some (Ran.returned m v) =>
    -- a returned pointer into the unit's constant data is compared by the bytes it points to;
    -- without them, an address the model placed in its own data says nothing of the original's
    let intoData := retBytes.isNone && 0x100000000000 <= v.toNat && v.toNat < 0x200000000000
    let value := match retBytes with
      | some want => bytesAt m v.toNat want
      | none => if entry.returns == 0 then true else v.toNat % 2 ^ entry.returns == hexNat ret % 2 ^ entry.returns
    let globalsSame := windowsMatch m (globalsAt.map (fun (addr, _, now) => (addr, now)))
    return verdictOf (judgeCall original 2 outside globalsWithImports intoData value (windowsMatch m afterWindows) globalsSame)

def main (args : List String) : IO UInt32 := do
  let name := args.headD ""
  match entries.find? (·.name == name) with
  | none =>
    IO.println s!"{name}: no lifted definition in the table"
    return 2
  | some entry =>
    let lines := (← IO.FS.lines (args.getD 1 "")).filter (· ≠ "")
    let verdicts := (Array.range lines.size).map (fun i => judge entry i lines[i]!)
    let count (v : Verdict) := (verdicts.filter (· == v)).size
    IO.println s!"{name}: calls {lines.size} agree {count .agree} differ {count .differ} no-claim {count .noClaim} trapped {count .trapped} harness-segv {count .harness}"
    let stubbed := (lines.filter (fun l => (l.splitOn ":stub:").length > 1)).size
    if stubbed > 0 then IO.println s!"  calls with a stub answer: {stubbed}"
    match (List.range lines.size).find? (fun i => verdicts[i]! == .differ) with
    | some i => IO.println s!"  first differing call: line {i + 1}"
    | none => pure ()
    return 0
