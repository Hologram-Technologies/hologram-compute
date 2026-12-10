//! `kappa`: the file-per-κ store ([`FileKappaStore`]) from a shell, for build pipelines that skip
//! work already done. Content goes in by its own κ (BLAKE3); a piece of work is named by a key κ
//! derived from the κs of its inputs, and the key is bound to the κ of its result.
//!
//! ```text
//! kappa of FILE                    the κ of a file's bytes, nothing stored
//! kappa key DOMAIN [κ ...]         a key κ: the domain tag and the input κs, in order
//! kappa put ROOT FILE              store a file; prints its κ
//! kappa get ROOT κ OUT             write a stored κ's bytes to OUT; exit 1 if absent
//! kappa bind ROOT KEY κ            the work named KEY has the stored result κ
//! kappa look ROOT KEY              the result κ bound to KEY; exit 1 if none or not stored
//! ```
//!
//! A binding is a file `names/<key>` under ROOT holding the result's κ; the result itself is an
//! ordinary blob, so the store's own verification and garbage collection still apply to it.

use std::path::Path;
use std::process::exit;

use hologram_space::kappa::{address_bytes, derive_label};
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["of", file] => println!("{}", address_bytes(&read(file)).as_str()),
        ["key", domain, inputs @ ..] => {
            let inputs: Vec<KappaLabel71> = inputs.iter().map(|t| label(t)).collect();
            println!("{}", derive_label(domain.as_bytes(), &inputs).as_str());
        }
        ["put", root, file] => match store(root).put("blake3", &read(file)) {
            Ok(k) => println!("{}", k.as_str()),
            Err(e) => {
                eprintln!("kappa: put: {e:?}");
                exit(2)
            }
        },
        ["get", root, k, out] => match store(root).get(&label(k)) {
            Ok(Some(bytes)) => std::fs::write(out, &bytes[..]).unwrap_or_else(|e| {
                eprintln!("kappa: {out}: {e}");
                exit(2)
            }),
            _ => exit(1),
        },
        ["bind", root, key, k] => {
            let (key, k) = (label(key), label(k));
            if !store(root).contains(&k) {
                eprintln!("kappa: bind: {} is not stored", k.as_str());
                exit(2)
            }
            let names = Path::new(root).join("names");
            let path = names.join(kappa_file_name(&key));
            let temporary = names.join(format!("{}.{}", kappa_file_name(&key), std::process::id()));
            let done = std::fs::create_dir_all(&names)
                .and_then(|()| std::fs::write(&temporary, k.as_str()))
                .and_then(|()| std::fs::rename(&temporary, &path));
            if let Err(e) = done {
                eprintln!("kappa: bind: {e}");
                exit(2)
            }
        }
        ["look", root, key] => {
            let path = Path::new(root).join("names").join(kappa_file_name(&label(key)));
            match std::fs::read_to_string(path) {
                Ok(text) if store(root).contains(&label(&text)) => println!("{}", text.trim()),
                _ => exit(1),
            }
        }
        _ => {
            eprintln!("usage: kappa of FILE | key DOMAIN [κ ...] | put ROOT FILE | get ROOT κ OUT | bind ROOT KEY κ | look ROOT KEY");
            exit(2)
        }
    }
}
