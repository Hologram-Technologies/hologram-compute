// Runs each stand-in on generated inputs twice, on the same memory: once as the C it was
// written from, once as the Rust translated from its model. Writes what each was given and
// what each left, one call a line, for the comparison with the model.
//
// A line: name | arguments (hex) | base address | memory before | memory after C | C's result
//         | memory after Rust | Rust's result.   A function that returns nothing prints "-".
use std::fmt::Write as _;

const SIZE: usize = 64;

extern "C" {
    fn c_standin_digit(c: u8) -> u32;
    fn c_standin_fold(buffer: u64, count: u64) -> u32;
    fn c_standin_bump(holder: u64) -> u32;
    fn c_standin_swap(left: u64, right: u64);
    fn c_standin_mix16(place: u64, salt: u16) -> u16;
    fn c_standin_guarded_add(lock: u64, place: u64, amount: u32) -> u32;
    fn c_standin_scan(bytes: u64, count: u32) -> u32;
    fn c_standin_spread(bytes: u64, count: u32, seed: u8) -> u16;
    fn c_standin_both(bytes: u64, count: u32) -> u32;
}
use standin_translated as t;

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
    // Numbers near the edges of their width come up often.
    fn word32(&mut self) -> u32 {
        match self.below(6) {
            0 => 0,
            1 => u32::MAX,
            2 => u32::MAX - self.below(3) as u32,
            3 => self.below(4) as u32,
            _ => self.next() as u32,
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes { let _ = write!(s, "{b:02x}"); }
    s
}

fn main() {
    // `trap c` and `trap rust`: one call the model says traps. The process must not come back.
    if std::env::args().nth(1).as_deref() == Some("trap") {
        let mut bytes = [0u8; SIZE];
        let at = bytes.as_mut_ptr() as u64;
        let result = unsafe {
            if std::env::args().nth(2).as_deref() == Some("c") { c_standin_spread(at, 49, 3) } else { t::standin_spread(at, 49, 3) }
        };
        println!("came back with {result}");
        return;
    }
    let count: usize = std::env::args().nth(1).map(|n| n.parse().unwrap()).unwrap_or(2000);
    let mut arena = vec![0u8; SIZE].into_boxed_slice();
    let base = arena.as_mut_ptr() as u64;
    let mut random = Random(0x9e3779b97f4a7c15);
    let mut out = String::new();
    let names = ["digit", "fold", "bump", "swap", "mix16", "guarded_add", "scan", "spread", "both"];
    for call in 0..count * names.len() {
        let which = call % names.len();
        let mut before = [0u8; SIZE];
        for b in before.iter_mut() { *b = random.next() as u8; }
        // The arguments, chosen once and given to both.
        let mut a = [0u64; 3];
        match which {
            0 => a[0] = (call / names.len()) as u64 % 256,
            1 => { let at = random.below(SIZE as u64); a[0] = base + at; a[1] = random.below(SIZE as u64 - at + 1); }
            2 => {
                let at = random.below(SIZE as u64 - 12 + 1) as usize;
                a[0] = base + at as u64;
                let value = random.word32();
                let limit = match random.below(4) { 0 => value, 1 => value.wrapping_add(1), 2 => value.wrapping_sub(1), _ => random.word32() };
                before[at + 4..at + 8].copy_from_slice(&value.to_le_bytes());
                before[at + 8..at + 12].copy_from_slice(&limit.to_le_bytes());
            }
            3 => {
                let left = random.below(SIZE as u64 - 8 + 1);
                // The same word, an overlapping word, or another.
                let right = match random.below(4) { 0 => left, 1 => (left + random.below(8)).min(SIZE as u64 - 8), _ => random.below(SIZE as u64 - 8 + 1) };
                a[0] = base + left; a[1] = base + right;
            }
            4 => { a[0] = base + random.below(SIZE as u64 - 2 + 1); a[1] = (random.word32() & 0xffff) as u64; }
            6 | 8 => {
                // Mostly bytes that are not zero, so that the loop runs to its count as well.
                if random.below(3) != 0 { for b in before.iter_mut() { *b |= 1; } }
                let at = random.below(SIZE as u64);
                a[0] = base + at; a[1] = random.below(SIZE as u64 - at + 1);
            }
            7 => {
                let at = random.below(SIZE as u64);
                a[0] = base + at; a[1] = random.below((SIZE as u64 - at).min(48) + 1); a[2] = random.below(256);
            }
            _ => {
                let lock = random.below(SIZE as u64 - 4 + 1);
                let place = match random.below(4) { 0 => lock, 1 => (lock + random.below(4)).min(SIZE as u64 - 4), _ => random.below(SIZE as u64 - 4 + 1) };
                a[0] = base + lock; a[1] = base + place; a[2] = random.word32() as u64;
            }
        }
        let mut results = Vec::new();
        for side in 0..2 {
            arena.copy_from_slice(&before);
            let result: Option<u64> = unsafe {
                match (which, side) {
                    (0, 0) => Some(c_standin_digit(a[0] as u8) as u64),
                    (0, _) => Some(t::standin_digit(a[0] as u8) as u64),
                    (1, 0) => Some(c_standin_fold(a[0], a[1]) as u64),
                    (1, _) => Some(t::standin_fold(a[0], a[1]) as u64),
                    (2, 0) => Some(c_standin_bump(a[0]) as u64),
                    (2, _) => Some(t::standin_bump(a[0]) as u64),
                    (3, 0) => { c_standin_swap(a[0], a[1]); None }
                    (3, _) => { t::standin_swap(a[0], a[1]); None }
                    (4, 0) => Some(c_standin_mix16(a[0], a[1] as u16) as u64),
                    (4, _) => Some(t::standin_mix16(a[0], a[1] as u16) as u64),
                    (5, 0) => Some(c_standin_guarded_add(a[0], a[1], a[2] as u32) as u64),
                    (5, _) => Some(t::standin_guarded_add(a[0], a[1], a[2] as u32) as u64),
                    (6, 0) => Some(c_standin_scan(a[0], a[1] as u32) as u64),
                    (6, _) => Some(t::standin_scan(a[0], a[1] as u32) as u64),
                    (7, 0) => Some(c_standin_spread(a[0], a[1] as u32, a[2] as u8) as u64),
                    (7, _) => Some(t::standin_spread(a[0], a[1] as u32, a[2] as u8) as u64),
                    (_, 0) => Some(c_standin_both(a[0], a[1] as u32) as u64),
                    (_, _) => Some(t::standin_both(a[0], a[1] as u32) as u64),
                }
            };
            results.push((hex(&arena), result.map_or("-".to_string(), |r| format!("{r:x}"))));
        }
        let _ = writeln!(out, "{} | {:x} {:x} {:x} | {:x} | {} | {} | {} | {} | {}", names[which], a[0], a[1], a[2], base, hex(&before),
                         results[0].0, results[0].1, results[1].0, results[1].1);
    }
    print!("{out}");
}
