//! `kappa`: the file-per-κ store ([`FileKappaStore`]) from a shell, for build pipelines that skip
//! work already done. Content goes in by its own κ (BLAKE3); a step of work is named by a key κ
//! over the κs of its inputs, and the key is bound to the κs of its outputs.
//!
//! ```text
//! kappa of FILE                    the κ of a file's bytes, nothing stored
//! kappa put ROOT FILE              store a file; prints its κ
//! kappa get ROOT κ OUT             write a stored κ's bytes to OUT, their κ computed again;
//!                                  exit 1 if absent, 3 if the bytes are not that κ
//! kappa memo ROOT STEP ROLE=κ ...  the step whose key is STEP gave these stored outputs
//! kappa recall ROOT STEP          the step's outputs, `{"outputs":{...}}`; exit 1 if none, or if
//!                                 any output is not stored
//! ```
//!
//! The shared layout of the kernel track (one store for every lane): a step's key is the κ of
//! compact JSON with sorted keys, `{"inputs":{ROLE:κ,...},"spec":"hologram/kernel-step/1",
//! "step":NAME,"tool":NAME@VERSION}`, made by the caller with `of`. `memo/<step key>` holds
//! `{"outputs":{ROLE:κ,...}}`; every output is an ordinary blob, so the store's verification and
//! garbage collection still apply. Written to `tmp/` and renamed in, never changed once written.

use std::path::Path;
use std::process::exit;

use hologram_space::kappa::address_bytes;
use hologram_space::{KappaLabel71, KappaStore};
use hologram_store::file::{kappa_file_name, parse_kappa_file_name, FileKappaStore};

fn label(text: &str) -> KappaLabel71 {
    parse_kappa_file_name(&text.trim().replacen(':', "-", 1)).unwrap_or_else(|| {
        eprintln!("kappa: not a κ: {text}");
        exit(2)
    })
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| {
        eprintln!("kappa: {path}: {e}");
        exit(2)
    })
}

fn store(root: &str) -> FileKappaStore {
    FileKappaStore::open(root).unwrap_or_else(|e| {
        eprintln!("kappa: {root}: {e}");
        exit(2)
    })
}

fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["of", file] => println!("{}", address_bytes(&read(file)).as_str()),
        ["put", root, file] => match store(root).put("blake3", &read(file)) {
            Ok(k) => println!("{}", k.as_str()),
            Err(e) => {
                eprintln!("kappa: put: {e:?}");
                exit(2)
            }
        },
        ["get", root, k, out] => {
            let k = label(k);
            match store(root).get(&k) {
                // The store outlives the job: a name alone is not trusted. The bytes' own κ is
                // computed again, and a blob that is not what its name says is refused.
                Ok(Some(bytes)) if address_bytes(&bytes).as_str() == k.as_str() => std::fs::write(out, &bytes[..]).unwrap_or_else(|e| {
                    eprintln!("kappa: {out}: {e}");
                    exit(2)
                }),
                Ok(Some(_)) => {
                    eprintln!("kappa: get: the blob named {} is not those bytes; refused", k.as_str());
                    exit(3)
                }
                _ => exit(1),
            }
        }
        ["memo", root, step, outputs @ ..] => {
            let step = label(step);
            let st = store(root);
            let mut pairs: Vec<(String, String)> = Vec::new();
            for pair in outputs {
                let (role, k) = pair.split_once('=').unwrap_or_else(|| {
                    eprintln!("kappa: memo: not ROLE=κ: {pair}");
                    exit(2)
                });
                let k = label(k);
                if !st.contains(&k) {
                    eprintln!("kappa: memo: {} is not stored", k.as_str());
                    exit(2)
                }
                pairs.push((role.to_string(), k.as_str().to_string()));
            }
            pairs.sort();
            let body = pairs.iter().map(|(r, k)| format!("{}:\"{k}\"", json_string(r))).collect::<Vec<_>>().join(",");
            let memo = Path::new(root).join("memo");
            let tmp = Path::new(root).join("tmp");
            let path = memo.join(kappa_file_name(&step));
            let temporary = tmp.join(format!("memo-{}.{}", kappa_file_name(&step), std::process::id()));
            let done = std::fs::create_dir_all(&memo)
                .and_then(|()| std::fs::create_dir_all(&tmp))
                .and_then(|()| std::fs::write(&temporary, format!("{{\"outputs\":{{{body}}}}}")))
                .and_then(|()| std::fs::rename(&temporary, &path));
            if let Err(e) = done {
                eprintln!("kappa: memo: {e}");
                exit(2)
            }
        }
        ["recall", root, step] => {
            let path = Path::new(root).join("memo").join(kappa_file_name(&label(step)));
            let text = std::fs::read_to_string(path).unwrap_or_else(|_| exit(1));
            let st = store(root);
            // Every output named must be present, or the memo is not trusted.
            for piece in text.split('"').filter(|p| p.starts_with("blake3:")) {
                match parse_kappa_file_name(&piece.replacen(':', "-", 1)) {
                    Some(k) if st.contains(&k) => {}
                    _ => exit(1),
                }
            }
            println!("{}", text.trim());
        }
        _ => {
            eprintln!("usage: kappa of FILE | put ROOT FILE | get ROOT κ OUT | memo ROOT STEP ROLE=κ ... | recall ROOT STEP");
            exit(2)
        }
    }
}
