//! Boot a legacy PC image and print its screen.
//!
//! ```text
//! cargo run --release -p hologram-emulator --example pcboot -- <image> <fda|hda> <virtual-ms> [--keys TEXT] [--at MS] [--vgabios FILE] [--ppm OUT]
//! ```
//!
//! `--vgabios` names a VGA BIOS image to take the 8x8 and 8x16 fonts from.

use std::time::Instant;

use hologram_emulator::emulator::pc::{BootDrive, Machine};

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let image = std::fs::read(&args[1]).expect("image");
    let drive = match args[2].as_str() {
        "hda" => BootDrive::Hard,
        "cdrom" => BootDrive::Cdrom,
        _ => BootDrive::Floppy,
    };
    let ms: u64 = args[3].parse().expect("ms");
    let mut keys = None;
    let mut at = ms / 2;
    let mut vgabios = None;
    let mut ppm = None;
    let mut snap: Option<String> = None;
    let mut ram: u32 = 32;
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--keys" => keys = Some(args[i + 1].replace("\\n", "\n")),
            "--at" => at = args[i + 1].parse().unwrap(),
            "--vgabios" => vgabios = Some(args[i + 1].clone()),
            "--ppm" => ppm = Some(args[i + 1].clone()),
            "--snap" => snap = Some(args[i + 1].clone()),
            "--ram" => ram = args[i + 1].parse().unwrap(),
            _ => panic!("unknown {}", args[i]),
        }
        i += 2;
    }
    let mut m = Machine::new(ram);
    if let Some(v) = vgabios {
        let rom = std::fs::read(v).expect("vgabios");
        // Glyph 1 (the smiley) locates each font.
        let s16 = find(
            &rom,
            &[
                0x00, 0x00, 0x7e, 0x81, 0xa5, 0x81, 0x81, 0xbd, 0x99, 0x81, 0x81, 0x7e,
            ],
        )
        .expect("8x16")
            - 16;
        let s8 = find(&rom, &[0x7e, 0x81, 0xa5, 0x81, 0xbd, 0x99, 0x81, 0x7e]).expect("8x8") - 8;
        let f8: [u8; 2048] = rom[s8..s8 + 2048].try_into().unwrap();
        let f16: [u8; 4096] = rom[s16..s16 + 4096].try_into().unwrap();
        m.set_fonts(&f8, &f16);
    }
    let len = image.len() as u64;
    match drive {
        BootDrive::Floppy => m.attach_floppy(len, Box::new(image)),
        BootDrive::Hard => m.attach_hard(len, Box::new(image)),
        BootDrive::Cdrom => m.attach_cdrom(len, Box::new(image)),
    }
    m.board.trace_bios = std::env::var("PCBIOS").is_ok();
    if std::env::var("PCCANON").is_ok() {
        // The canonical engine: the x86-64 core, in its legacy modes.
        let mut c = hologram_emulator::emulator::x64::Cpu::from_pc(m, drive);
        let t = Instant::now();
        let until = |c: &mut hologram_emulator::emulator::x64::Cpu, ms: u64| {
            while c.guest_nanos() < ms * 1_000_000 {
                // Idle-aware: a halted guest ends the call, and the next one
                // advances its clock to the next timer tick.
                let (h, _idle) = c.run_until_idle(200_000);
                if h == hologram_emulator::emulator::x64::Halt::Halted {
                    return "halted";
                }
            }
            "budget"
        };
        if std::env::var("PCCTRACE").is_ok() {
            // Step one instruction at a time until the first fault; print the last 60.
            let mut ring: std::collections::VecDeque<String> = Default::default();
            // PCWATCH=<hex linear address>: report every change of the dword there.
            let watch = std::env::var("PCWATCH")
                .ok()
                .map(|w| u64::from_str_radix(&w, 16).unwrap());
            let mut watched = watch.map(|w| c.peek(w, 4)).unwrap_or_default();
            for _ in 0..400_000_000u64 {
                let ip = c.rip();
                let b = c.peek(ip, 8);
                ring.push_back(format!(
                    "{ip:08x} {b:02x?} eax={:08x} ecx={:08x} edx={:08x} ebx={:08x} esp={:08x} ebp={:08x}",
                    c.reg(0),
                    c.reg(1),
                    c.reg(2),
                    c.reg(3),
                    c.reg(4),
                    c.reg(5)
                ));
                if ring.len() > 20000 {
                    ring.pop_front();
                }
                c.run(1);
                if let Some(w) = watch {
                    let now = c.peek(w, 4);
                    if now != watched {
                        eprintln!("watch {w:08x}: {watched:02x?} -> {now:02x?} by the instruction at {ip:08x} {b:02x?}");
                        for l in ring
                            .iter()
                            .rev()
                            .take(40)
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                        {
                            eprintln!("  {l}");
                        }
                        watched = now;
                    }
                }
                if c.pc_last_fault().is_some() {
                    break;
                }
            }
            for l in ring {
                eprintln!("{l}");
            }
            eprintln!("fault {:?}", c.pc_last_fault());
            return;
        }
        let mut stop = until(&mut c, at);
        if let Some(k) = &keys {
            c.pc_type_text(k);
        }
        if ms > at {
            stop = until(&mut c, ms);
        }
        let wall = t.elapsed().as_secs_f64();
        println!("{}", c.pc_screen_text());
        eprintln!(
            "--- canonical stop {stop}  insns {}  wall {wall:.2}s  {:.1} MIPS  virtual {} ms  last fault {:?}",
            c.insns(),
            c.insns() as f64 / wall / 1e6,
            c.guest_nanos() / 1_000_000,
            c.pc_last_fault()
        );
        if let Some((v, cs, ip)) = c.pc_last_fault() {
            let _ = (v, cs);
            eprintln!("bytes at last fault ip: {:02x?}", c.peek(u64::from(ip), 12));
        }
        if let Some(p) = ppm {
            // The shell's path: refresh, then the mode and the 32-bit frame.
            c.refresh_display();
            let (w, h, _, line, y0) = c.display_mode().expect("a display");
            let fb = c.framebuffer().expect("a frame");
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            for y in 0..h {
                for x in 0..w {
                    let o = (((y + y0) * line + x) * 4) as usize;
                    out.extend_from_slice(&[fb[o + 2], fb[o + 1], fb[o]]);
                }
            }
            eprintln!("display {w}x{h} (line {line})");
            std::fs::write(p, out).unwrap();
        }
        return;
    }
    m.power_on(drive);
    let t = Instant::now();
    let ms_ns = 1_000_000u64;
    let mut stop = m.run_for(at * ms_ns, u64::MAX);
    if let Some(k) = &keys {
        m.type_text(k);
    }
    if ms > at {
        stop = m.run_for((ms - at) * ms_ns, u64::MAX);
    }
    if let Ok(spec) = std::env::var("PCTRACE") {
        // PCTRACE=<reg index>:<value hex>: step until that register leaves the value, then print the last 200 steps.
        let (ri, val) = spec.split_once(':').unwrap();
        let ri: usize = ri.parse().unwrap();
        let val = u32::from_str_radix(val, 16).unwrap();
        let mut ring: std::collections::VecDeque<String> = Default::default();
        for _ in 0..50_000_000u64 {
            let c = &m.cpu;
            let pc = c.pc();
            let bytes: Vec<u8> = (0..6).map(|i| m.board.peek(pc + i)).collect();
            ring.push_back(format!(
                "{:04x}:{:04x} {:02x?} ax={:04x} cx={:04x} dx={:04x} bx={:04x} sp={:04x} if={}",
                c.seg[1].sel,
                c.ip,
                bytes,
                c.r[0] & 0xffff,
                c.r[1] & 0xffff,
                c.r[2] & 0xffff,
                c.r[3] & 0xffff,
                c.r[4] & 0xffff,
                (c.flags >> 9) & 1
            ));
            if ring.len() > 200 {
                ring.pop_front();
            }
            m.run_for(1_000_000_000, 1);
            if (ri < 8 && m.cpu.r[ri] & 0xffff == val) || (ri == 99 && m.cpu.ip == val) {
                break;
            }
        }
        for l in ring {
            eprintln!("{l}");
        }
        return;
    }
    let wall = t.elapsed().as_secs_f64();
    println!("{}", m.screen_text());
    let disk = m
        .board
        .cd
        .as_ref()
        .or(m.board.hda.as_ref())
        .or(m.board.fda.as_ref())
        .unwrap();
    eprintln!(
        "--- stop {:?}  mode {:#x}  insns {}  wall {:.2}s  {:.1} MIPS  virtual {} ms  blocks fetched {} of {}  pc {:04x}:{:04x}",
        stop,
        m.board.peek(0x449),
        m.cpu.insns,
        wall,
        m.cpu.insns as f64 / wall / 1e6,
        m.board.clock_ns / 1_000_000,
        disk.fetched(),
        disk.len.div_ceil(4096),
        m.cpu.seg[1].sel,
        m.cpu.ip
    );
    if let Some((v, cs, ip)) = m.cpu.last_fault {
        let pc = m.cpu.seg[1]
            .base
            .wrapping_sub(m.cpu.seg[1].sel as u32 * 16)
            .wrapping_add((cs as u32) << 4)
            .wrapping_add(ip);
        let bytes: Vec<u8> = (0..8)
            .map(|i| {
                m.board.peek(
                    if m.cpu.pmode() {
                        pc
                    } else {
                        ((cs as u32) << 4) + ip
                    } + i,
                )
            })
            .collect();
        eprintln!(
            "faults {}  last #{v} at {cs:04x}:{ip:08x}  bytes {bytes:02x?}  cr0 {:08x}",
            m.cpu.faults, m.cpu.cr0
        );
    }
    if std::env::var("PCDUMP").is_ok() {
        let c = &m.cpu;
        eprintln!(
            "regs {:08x?} flags {:08x} cr0 {:08x} halted {} segs {:?}",
            c.r,
            c.flags,
            c.cr0,
            c.halted,
            c.seg.iter().map(|s| s.sel).collect::<Vec<_>>()
        );
        let pc = c.pc();
        let bytes: Vec<u8> = (0..32).map(|i| m.board.peek(pc + i)).collect();
        eprintln!("code at {pc:05x}: {bytes:02x?}");
        eprintln!(
            "irq0 raised {} taken {}  pic imr {:02x} isr {:02x} irr {:02x}",
            m.board.irq0_counts.0,
            m.board.irq0_counts.1,
            m.board.pics.m.imr,
            m.board.pics.m.isr,
            m.board.pics.m.irr
        );
        eprintln!(
            "pit0 reload {} mode {}  bda ticks {:04x}{:04x}  int08 {:04x}:{:04x}  int1c {:04x}:{:04x}  pit next {}  now {}",
            m.board.pit.ch[0].reload,
            m.board.pit.ch[0].mode,
            m.board.peek16(0x46e),
            m.board.peek16(0x46c),
            m.board.peek16(0x22),
            m.board.peek16(0x20),
            m.board.peek16(0x72),
            m.board.peek16(0x70),
            m.board.pit.next_irq0,
            m.board.pit_now()
        );
        eprintln!(
            "pic m irr {:02x} isr {:02x} imr {:02x} | s irr {:02x} isr {:02x} imr {:02x}",
            m.board.pics.m.irr,
            m.board.pics.m.isr,
            m.board.pics.m.imr,
            m.board.pics.s.irr,
            m.board.pics.s.isr,
            m.board.pics.s.imr
        );
    }
    if !m.board.debug_out.is_empty() {
        eprintln!(
            "debug port: {}",
            String::from_utf8_lossy(&m.board.debug_out)
        );
    }
    if let Some(dir) = snap {
        // Store the snapshot's pieces content-addressed, and report its size.
        let (root, pieces) = m.snapshot();
        let name = hologram_emulator::emulator::pc::named::name_of(&root);
        std::fs::create_dir_all(format!("{dir}/pieces")).unwrap();
        let mut new = 0usize;
        for (n, b) in &pieces {
            let path = format!(
                "{dir}/pieces/{}",
                hologram_emulator::emulator::pc::named::hex(n)
            );
            if !std::path::Path::new(&path).exists() {
                std::fs::write(&path, b).unwrap();
                new += 1;
            }
        }
        std::fs::write(
            format!(
                "{dir}/{}.root",
                hologram_emulator::emulator::pc::named::hex(&name)
            ),
            &root,
        )
        .unwrap();
        eprintln!(
            "snapshot blake3:{}  root {} B  pieces {} ({} KiB)  new to store {}",
            hologram_emulator::emulator::pc::named::hex(&name),
            root.len(),
            pieces.len(),
            pieces.len() * 4,
            new
        );
    }
    if let Some(p) = ppm {
        let (w, h, px) = m.framebuffer();
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend_from_slice(&px);
        std::fs::write(p, out).unwrap();
    }
}
