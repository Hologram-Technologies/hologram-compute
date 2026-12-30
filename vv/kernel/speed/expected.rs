//! What the two units' models answer for the speed module's 256 MiB: the same
//! bytes (`unit_speed.c`'s sequence, one mebibyte given 256 times), through the
//! projected models, the same code the units are built from. Prints one line a
//! unit in the form the speed module's answers are compared with.
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "crc16_model.rs"]
mod crc16;
#[allow(dead_code, unused_attributes, unused_imports, clippy::all)]
#[path = "crc32c_model.rs"]
mod crc32c;

trait Answer<T> {
    fn answer(self) -> T;
}

impl Answer<u16> for u16 {
    fn answer(self) -> u16 {
        self
    }
}

impl Answer<u32> for u32 {
    fn answer(self) -> u32 {
        self
    }
}

impl<T, E: core::fmt::Debug> Answer<T> for Result<T, E> {
    fn answer(self) -> T {
        self.expect("the model's word declares no way to fail")
    }
}

fn main() {
    let mut x: u32 = 0x9e37_79b9;
    let bytes: Vec<u8> = (0..1usize << 20)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect();
    let mut sixteen: u16 = 0;
    let mut thirty_two: u32 = Answer::<u32>::answer(crc32c::run(2, 0, 0));
    for _ in 0..256 {
        for &byte in &bytes {
            sixteen = Answer::<u16>::answer(crc16::run(sixteen, u16::from(byte)));
            thirty_two = Answer::<u32>::answer(crc32c::run(0, thirty_two, u32::from(byte)));
        }
    }
    let digest: u32 = Answer::<u32>::answer(crc32c::run(1, thirty_two, 0));
    println!("crc16 {sixteen:04x}");
    println!("crc32c {digest:08x}");
}
