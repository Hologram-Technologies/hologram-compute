//! Writes the unit's table, `crc16_table`, as C: each of its 256 entries is
//! what the model's step answers for that byte from a value of 0. The table is
//! computed here from the projected model when the unit is built; no entry is
//! written by hand. `<linux/crc16.h>` reads the table in `crc16_byte`.
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "crc16_model.rs"]
mod model;

trait Answer {
    fn answer(self) -> u16;
}

impl Answer for u16 {
    fn answer(self) -> u16 {
        self
    }
}

impl<E: std::fmt::Debug> Answer for Result<u16, E> {
    fn answer(self) -> u16 {
        self.expect("the model's step declares no way to fail")
    }
}

fn main() {
    println!("/* Computed from the unit's model when the unit was built. Not written by hand. */");
    println!("u16 const crc16_table[256] = {{");
    for row in 0..32u16 {
        let entries: Vec<String> = (0..8u16)
            .map(|column| format!("0x{:04X}", model::run(0, row * 8 + column).answer()))
            .collect();
        println!("\t{},", entries.join(", "));
    }
    println!("}};");
}
