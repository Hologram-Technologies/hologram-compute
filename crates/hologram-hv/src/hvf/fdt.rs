//! A flattened device tree for the Mac arm64 machine: memory, CPU, GICv3, PSCI, PL011, virtio-mmio.

use crate::layout_arm::{
    GICD_BASE, GICR_BASE, INITRD_OFFSET, MMIO_BASE, MMIO_SIZE, RAM_BASE, UART_BASE, UART_INTID,
    UART_SIZE, VIRTIO_INTID,
};

/// Build the DTB. `initrd` is `(start, end)` guest physical, or `None`.
#[must_use]
pub fn dtb(ram: u64, cmdline: &str, initrd: Option<(u64, u64)>, virtio: u32) -> Vec<u8> {
    let mut f = Fdt::new();
    f.begin("");
    f.u32("#address-cells", 2);
    f.u32("#size-cells", 2);
    f.str("compatible", "linux,dummy-virt");
    f.u32("interrupt-parent", 1);

    f.begin("chosen");
    f.str("bootargs", cmdline);
    f.str("stdout-path", "/pl011@9000000");
    if let Some((a, b)) = initrd {
        f.u64("linux,initrd-start", a);
        f.u64("linux,initrd-end", b);
    }
    f.end();

    f.begin("psci");
    f.strs("compatible", &["arm,psci-1.0", "arm,psci-0.2"]);
    f.str("method", "hvc");
    f.end();

    f.begin("cpus");
    f.u32("#address-cells", 1);
    f.u32("#size-cells", 0);
    f.begin("cpu@0");
    f.str("device_type", "cpu");
    f.str("compatible", "arm,armv8");
    f.u32("reg", 0);
    f.str("enable-method", "psci");
    f.end();
    f.end();

    f.begin("timer");
    f.str("compatible", "arm,armv8-timer");
    f.cells(
        "interrupts",
        &[1, 13, 0x104, 1, 14, 0x104, 1, 11, 0x104, 1, 10, 0x104],
    );
    f.prop("always-on", &[]);
    f.end();

    f.begin(&format!("memory@{RAM_BASE:x}"));
    f.str("device_type", "memory");
    f.reg(RAM_BASE, ram);
    f.end();

    f.begin(&format!("intc@{GICD_BASE:x}"));
    f.str("compatible", "arm,gic-v3");
    f.u32("#interrupt-cells", 3);
    f.prop("interrupt-controller", &[]);
    f.u32("#address-cells", 2);
    f.u32("#size-cells", 2);
    f.u32("phandle", 1);
    f.regs(&[(GICD_BASE, 0x1_0000), (GICR_BASE, 0x2_0000)]);
    f.end();

    f.begin("apb-pclk");
    f.str("compatible", "fixed-clock");
    f.u32("#clock-cells", 0);
    f.u32("clock-frequency", 24_000_000);
    f.u32("phandle", 2);
    f.end();

    f.begin(&format!("pl011@{UART_BASE:x}"));
    f.strs("compatible", &["arm,pl011", "arm,primecell"]);
    f.reg(UART_BASE, UART_SIZE);
    f.cells("interrupts", &[0, UART_INTID - 32, 4]);
    f.cells("clocks", &[2, 2]);
    f.strs("clock-names", &["uartclk", "apb_pclk"]);
    f.end();

    for i in 0..virtio {
        let base = MMIO_BASE + u64::from(i) * MMIO_SIZE;
        f.begin(&format!("virtio_mmio@{base:x}"));
        f.str("compatible", "virtio,mmio");
        f.reg(base, MMIO_SIZE);
        f.cells("interrupts", &[0, (VIRTIO_INTID + i) - 32, 1]);
        f.end();
    }

    f.end();
    f.finish()
}

struct Fdt {
    structs: Vec<u8>,
    strings: Vec<u8>,
}

impl Fdt {
    fn new() -> Self {
        Self {
            structs: Vec::new(),
            strings: Vec::new(),
        }
    }
    fn begin(&mut self, name: &str) {
        self.structs.extend_from_slice(&1u32.to_be_bytes());
        self.structs.extend_from_slice(name.as_bytes());
        self.structs.push(0);
        pad4(&mut self.structs);
    }
    fn end(&mut self) {
        self.structs.extend_from_slice(&2u32.to_be_bytes());
    }
    fn prop(&mut self, name: &str, data: &[u8]) {
        let off = self.str_off(name);
        self.structs.extend_from_slice(&3u32.to_be_bytes());
        self.structs
            .extend_from_slice(&(data.len() as u32).to_be_bytes());
        self.structs.extend_from_slice(&off.to_be_bytes());
        self.structs.extend_from_slice(data);
        pad4(&mut self.structs);
    }
    fn str_off(&mut self, name: &str) -> u32 {
        if let Some(i) = find_str(&self.strings, name) {
            return i as u32;
        }
        let off = self.strings.len() as u32;
        self.strings.extend_from_slice(name.as_bytes());
        self.strings.push(0);
        off
    }
    fn u32(&mut self, name: &str, v: u32) {
        self.prop(name, &v.to_be_bytes());
    }
    fn u64(&mut self, name: &str, v: u64) {
        self.prop(name, &v.to_be_bytes());
    }
    fn str(&mut self, name: &str, v: &str) {
        let mut b = v.as_bytes().to_vec();
        b.push(0);
        self.prop(name, &b);
    }
    fn strs(&mut self, name: &str, vs: &[&str]) {
        let mut b = Vec::new();
        for v in vs {
            b.extend_from_slice(v.as_bytes());
            b.push(0);
        }
        self.prop(name, &b);
    }
    fn cells(&mut self, name: &str, vs: &[u32]) {
        let mut b = Vec::new();
        for v in vs {
            b.extend_from_slice(&v.to_be_bytes());
        }
        self.prop(name, &b);
    }
    fn reg(&mut self, addr: u64, size: u64) {
        self.regs(&[(addr, size)]);
    }
    fn regs(&mut self, rs: &[(u64, u64)]) {
        let mut b = Vec::new();
        for &(a, s) in rs {
            b.extend_from_slice(&a.to_be_bytes());
            b.extend_from_slice(&s.to_be_bytes());
        }
        self.prop("reg", &b);
    }
    fn finish(mut self) -> Vec<u8> {
        self.structs.extend_from_slice(&9u32.to_be_bytes());
        let off_rsv = 40u32;
        let off_struct = 48u32;
        let off_strings = off_struct + self.structs.len() as u32;
        let total = off_strings + self.strings.len() as u32;
        let mut o = Vec::with_capacity(total as usize);
        o.extend_from_slice(&0xd00d_feedu32.to_be_bytes());
        o.extend_from_slice(&total.to_be_bytes());
        o.extend_from_slice(&off_struct.to_be_bytes());
        o.extend_from_slice(&off_strings.to_be_bytes());
        o.extend_from_slice(&off_rsv.to_be_bytes());
        o.extend_from_slice(&17u32.to_be_bytes());
        o.extend_from_slice(&16u32.to_be_bytes());
        o.extend_from_slice(&0u32.to_be_bytes());
        o.extend_from_slice(&(self.strings.len() as u32).to_be_bytes());
        o.extend_from_slice(&(self.structs.len() as u32).to_be_bytes());
        o.extend_from_slice(&0u64.to_be_bytes());
        o.extend_from_slice(&self.structs);
        o.extend_from_slice(&self.strings);
        o
    }
}

fn pad4(b: &mut Vec<u8>) {
    while b.len() % 4 != 0 {
        b.push(0);
    }
}

fn find_str(strings: &[u8], name: &str) -> Option<usize> {
    let mut i = 0;
    while i < strings.len() {
        let end = strings[i..].iter().position(|&c| c == 0)? + i;
        if &strings[i..end] == name.as_bytes() {
            return Some(i);
        }
        i = end + 1;
    }
    None
}

const _: u64 = INITRD_OFFSET;
