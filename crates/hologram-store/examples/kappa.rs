//! `kappa`: the file-per-κ store ([`FileKappaStore`]) from a shell, for build pipelines that skip
//! work already done, in the UOR Containers forms: every κ is written as a CIDv1 (base32, "b")
//! whose multihash is BLAKE3-256 (0x1e, 32 bytes); file bytes take the raw codec (0x55), records
//! and blocks canonical DAG-CBOR (0x71). A store label `blake3:<hex>` and the raw CID name the
//! same digest, so either is accepted where a κ is read.
//!
//! ```text
//! kappa of FILE                     the raw CID of a file's bytes, nothing stored
//! kappa put ROOT FILE               store a file; prints its raw CID
//! kappa get ROOT κ OUT              write a stored κ's bytes to OUT, their κ computed again;
//!                                   exit 1 if absent, 3 if the bytes are not that κ
//! kappa cid κ [raw|dag-cbor]        a κ in either spelling, as a CID of that codec
//! kappa label κ                     a CID or label as the store label blake3:<hex>
//! kappa from-json IN OUT            a DAG-JSON record as one canonical DAG-CBOR block (at most
//!                                   262,144 bytes) in OUT; prints the block's CID
//! kappa to-json IN [CID]            a block, checked canonical (and against CID if given), as DAG-JSON
//! kappa block-of FILE               the dag-cbor CID of a block's bytes, checked canonical
//! kappa step-key STEP TOOL ROLE=κ…  a step's key: the CID of the block {inputs, spec, step, tool}
//! kappa memo ROOT KEY ROLE=κ …      the step with that key gave these stored outputs
//! kappa recall ROOT KEY             the step's outputs as JSON {"outputs":{ROLE:CID}}; exit 1 if
//!                                   none, or if any output is not stored
//! kappa blocks FILE [DIR]           FILE as a chain of { data, next? } blocks of at most 262,144
//!                                   payload bytes cut from the end; prints the first block's CID
//!                                   and the count; writes each block to DIR/<CID> if given
//! kappa unblocks CID DIR OUT        the chain read back from DIR, every block checked
//! ```
//!
//! A step's key block is `{"inputs":{ROLE:link},"spec":"hologram/kernel-step/1","step":NAME,
//! "tool":TOOL}`; its memo, `memo/blake3-<hex of the key>`, is the block `{"outputs":{ROLE:link}}`.
//! Written to `tmp/` and renamed in, never changed once written. Blobs keep the store's own file
//! names (`blobs/blake3-<hex>`): the same digest as the CID, so nothing is hashed again.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::exit;

use cid::multihash::Multihash;
use cid::Cid;
use hologram_space::kappa::address_bytes;
use hologram_space::{KappaLabel71, KappaStore};
use hologram_store::file::{kappa_file_name, parse_kappa_file_name, FileKappaStore};
use ipld_core::ipld::Ipld;

const RAW: u64 = 0x55;
const DAG_CBOR: u64 = 0x71;
const BLAKE3: u64 = 0x1e;
const PAYLOAD: usize = 262_144;
const SPEC: &str = "hologram/kernel-step/1";

fn fail(text: String) -> ! {
    eprintln!("kappa: {text}");
    exit(2)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| fail(format!("{path}: {e}")))
}

fn store(root: &str) -> FileKappaStore {
    FileKappaStore::open(root).unwrap_or_else(|e| fail(format!("{root}: {e}")))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn digest_of(bytes: &[u8]) -> [u8; 32] {
    let label = address_bytes(bytes);
    digest_of_label(label.as_str()).unwrap_or_else(|| fail(format!("not a BLAKE3 label: {}", label.as_str())))
}

fn digest_of_label(text: &str) -> Option<[u8; 32]> {
    let h = text.strip_prefix("blake3:")?;
    if h.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(h.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

fn cid_of(codec: u64, digest: &[u8; 32]) -> Cid {
    Cid::new_v1(codec, Multihash::<64>::wrap(BLAKE3, digest).unwrap_or_else(|e| fail(format!("multihash: {e}"))))
}

fn text_of(cid: &Cid) -> String {
    cid.to_string_of_base(cid::multibase::Base::Base32Lower).unwrap_or_else(|e| fail(format!("cid: {e}")))
}

/// A κ in either spelling: its codec (raw for a label) and its BLAKE3 digest. Anything but a
/// CIDv1 of raw or dag-cbor with a 32-byte BLAKE3 multihash is refused.
fn parse(text: &str) -> (u64, [u8; 32]) {
    let text = text.trim();
    if let Some(d) = digest_of_label(text) {
        return (RAW, d);
    }
    if !text.starts_with('b') {
        fail(format!("not a κ (blake3:<hex>, or a base32 CIDv1): {text}"));
    }
    let cid = Cid::try_from(text).unwrap_or_else(|e| fail(format!("not a CID: {text}: {e}")));
    let mh = cid.hash();
    if cid.version() != cid::Version::V1 || (cid.codec() != RAW && cid.codec() != DAG_CBOR) || mh.code() != BLAKE3 || mh.digest().len() != 32 {
        fail(format!("not a CIDv1 of raw or dag-cbor over BLAKE3-256: {text}"));
    }
    let mut d = [0u8; 32];
    d.copy_from_slice(mh.digest());
    (cid.codec(), d)
}

fn store_label(digest: &[u8; 32]) -> KappaLabel71 {
    parse_kappa_file_name(&format!("blake3-{}", hex(digest))).unwrap_or_else(|| fail("a store label".into()))
}

fn encode(value: &Ipld) -> Vec<u8> {
    serde_ipld_dagcbor::to_vec(value).unwrap_or_else(|e| fail(format!("dag-cbor: {e}")))
}

/// A block's value, refused unless its bytes are exactly the canonical encoding of that value.
fn decode(bytes: &[u8]) -> Ipld {
    let value: Ipld = serde_ipld_dagcbor::from_slice(bytes).unwrap_or_else(|e| {
        eprintln!("kappa: not DAG-CBOR: {e}");
        exit(3)
    });
    if encode(&value) != bytes {
        eprintln!("kappa: not the canonical DAG-CBOR encoding; refused");
        exit(3)
    }
    value
}

fn block_cid(bytes: &[u8]) -> Cid {
    cid_of(DAG_CBOR, &digest_of(bytes))
}

fn write_new(root: &str, dir: &str, name: &str, bytes: &[u8]) {
    let dir = Path::new(root).join(dir);
    let tmp = Path::new(root).join("tmp");
    let temporary = tmp.join(format!("{name}.{}", std::process::id()));
    let done = std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::create_dir_all(&tmp))
        .and_then(|()| std::fs::write(&temporary, bytes))
        .and_then(|()| std::fs::rename(&temporary, dir.join(name)));
    if let Err(e) = done {
        fail(format!("{name}: {e}"));
    }
}

fn links(pairs: &[&str], check: impl Fn(&[u8; 32]) -> bool) -> BTreeMap<String, Ipld> {
    let mut map = BTreeMap::new();
    for pair in pairs {
        let (role, k) = pair.split_once('=').unwrap_or_else(|| fail(format!("not ROLE=κ: {pair}")));
        let (codec, d) = parse(k);
        if !check(&d) {
            fail(format!("{k} is not stored"));
        }
        map.insert(role.to_string(), Ipld::Link(cid_of(codec, &d)));
    }
    map
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["of", file] => println!("{}", text_of(&cid_of(RAW, &digest_of(&read(file))))),
        ["put", root, file] => {
            let bytes = read(file);
            match store(root).put("blake3", &bytes) {
                Ok(k) => println!("{}", text_of(&cid_of(RAW, &digest_of_label(k.as_str()).unwrap_or_else(|| fail("put".into()))))),
                Err(e) => fail(format!("put: {e:?}")),
            }
        }
        ["get", root, k, out] => {
            let (_, d) = parse(k);
            match store(root).get(&store_label(&d)) {
                // The store outlives the job: a name alone is not trusted. The bytes' own κ is
                // computed again, and a blob that is not what its name says is refused.
                Ok(Some(bytes)) if digest_of(&bytes) == d => std::fs::write(out, &bytes[..]).unwrap_or_else(|e| fail(format!("{out}: {e}"))),
                Ok(Some(_)) => {
                    eprintln!("kappa: get: the blob named {k} is not those bytes; refused");
                    exit(3)
                }
                _ => exit(1),
            }
        }
        ["cid", k] => println!("{}", text_of(&cid_of(parse(k).0, &parse(k).1))),
        ["cid", k, codec] => {
            let codec = match *codec {
                "raw" => RAW,
                "dag-cbor" => DAG_CBOR,
                other => fail(format!("a codec is raw or dag-cbor, not {other}")),
            };
            println!("{}", text_of(&cid_of(codec, &parse(k).1)))
        }
        ["label", k] => println!("blake3:{}", hex(&parse(k).1)),
        ["from-json", input, out] => {
            let text = read(input);
            let value: Ipld = serde_ipld_dagjson::from_slice(&text).unwrap_or_else(|e| fail(format!("not DAG-JSON: {e}")));
            let bytes = encode(&value);
            if bytes.len() > PAYLOAD {
                fail(format!("a block of {} bytes is over {PAYLOAD}; refused", bytes.len()));
            }
            std::fs::write(out, &bytes).unwrap_or_else(|e| fail(format!("{out}: {e}")));
            println!("{}", text_of(&block_cid(&bytes)))
        }
        ["to-json", input, rest @ ..] => {
            let bytes = read(input);
            if bytes.len() > PAYLOAD {
                eprintln!("kappa: a block over {PAYLOAD} bytes; refused");
                exit(3)
            }
            if let [k] = rest {
                if parse(k).1 != digest_of(&bytes) {
                    eprintln!("kappa: the block is not {k}; refused");
                    exit(3)
                }
            }
            let value = decode(&bytes);
            let json = serde_ipld_dagjson::to_vec(&value).unwrap_or_else(|e| fail(format!("dag-json: {e}")));
            println!("{}", String::from_utf8_lossy(&json))
        }
        ["block-of", file] => {
            let bytes = read(file);
            decode(&bytes);
            println!("{}", text_of(&block_cid(&bytes)))
        }
        ["step-key", step, tool, inputs @ ..] => {
            let mut key = BTreeMap::new();
            key.insert("inputs".to_string(), Ipld::Map(links(inputs, |_| true)));
            key.insert("spec".to_string(), Ipld::String(SPEC.to_string()));
            key.insert("step".to_string(), Ipld::String(step.to_string()));
            key.insert("tool".to_string(), Ipld::String(tool.to_string()));
            println!("{}", text_of(&block_cid(&encode(&Ipld::Map(key)))))
        }
        ["memo", root, key, outputs @ ..] => {
            let (_, key) = parse(key);
            let st = store(root);
            let mut memo = BTreeMap::new();
            memo.insert("outputs".to_string(), Ipld::Map(links(outputs, |d| st.contains(&store_label(d)))));
            write_new(root, "memo", &kappa_file_name(&store_label(&key)), &encode(&Ipld::Map(memo)));
        }
        ["recall", root, key] => {
            let (_, key) = parse(key);
            let path = Path::new(root).join("memo").join(kappa_file_name(&store_label(&key)));
            let bytes = std::fs::read(path).unwrap_or_else(|_| exit(1));
            let st = store(root);
            let Ipld::Map(memo) = decode(&bytes) else { exit(1) };
            let Some(Ipld::Map(outputs)) = memo.get("outputs") else { exit(1) };
            let mut shown = Vec::new();
            // Every output named must be present, or the memo is not trusted.
            for (role, link) in outputs {
                let Ipld::Link(cid) = link else { exit(1) };
                let (_, d) = parse(&text_of(cid));
                if !st.contains(&store_label(&d)) {
                    exit(1)
                }
                shown.push(format!("\"{role}\":\"{}\"", text_of(cid)));
            }
            println!("{{\"outputs\":{{{}}}}}", shown.join(","))
        }
        ["blocks", file, rest @ ..] => {
            let bytes = read(file);
            let mut next: Option<Cid> = None;
            let mut end = bytes.len();
            let mut count = 0;
            loop {
                let start = end.saturating_sub(PAYLOAD);
                let mut block = BTreeMap::new();
                block.insert("data".to_string(), Ipld::Bytes(bytes[start..end].to_vec()));
                if let Some(n) = next {
                    block.insert("next".to_string(), Ipld::Link(n));
                }
                let encoded = encode(&Ipld::Map(block));
                let cid = block_cid(&encoded);
                if let [dir] = rest {
                    std::fs::create_dir_all(dir).unwrap_or_else(|e| fail(format!("{dir}: {e}")));
                    std::fs::write(Path::new(dir).join(text_of(&cid)), &encoded).unwrap_or_else(|e| fail(format!("{dir}: {e}")));
                }
                next = Some(cid);
                count += 1;
                end = start;
                if end == 0 {
                    break;
                }
            }
            println!("{} {count}", text_of(&next.unwrap_or_else(|| fail("no block".into()))))
        }
        ["unblocks", root, dir, out] => {
            let mut cid = Some(parse(root));
            let mut data = Vec::new();
            let mut first = true;
            while let Some((_, d)) = cid {
                let name = text_of(&cid_of(DAG_CBOR, &d));
                let bytes = std::fs::read(Path::new(dir).join(&name)).unwrap_or_else(|_| exit(1));
                if digest_of(&bytes) != d {
                    eprintln!("kappa: block {name}: its bytes are not this κ; refused");
                    exit(3)
                }
                let Ipld::Map(block) = decode(&bytes) else { exit(3) };
                let (Some(Ipld::Bytes(part)), true) = (block.get("data"), block.keys().all(|k| k == "data" || k == "next")) else {
                    eprintln!("kappa: a block is {{ data, next? }}; refused");
                    exit(3)
                };
                let next = block.get("next");
                if part.len() > PAYLOAD || (!first && part.len() != PAYLOAD && next.is_some()) || (next.is_some() && part.is_empty()) {
                    eprintln!("kappa: payloads are full but the first, and never empty before a next; refused");
                    exit(3)
                }
                data.extend_from_slice(part);
                cid = match next {
                    Some(Ipld::Link(c)) => Some(parse(&text_of(c))),
                    Some(_) => exit(3),
                    None => None,
                };
                first = false;
            }
            std::fs::write(out, &data).unwrap_or_else(|e| fail(format!("{out}: {e}")))
        }
        _ => {
            eprintln!(
                "usage: kappa of FILE | put ROOT FILE | get ROOT κ OUT | cid κ [CODEC] | label κ | from-json IN OUT | to-json IN [CID] \
                 | block-of FILE | step-key STEP TOOL ROLE=κ… | memo ROOT KEY ROLE=κ… | recall ROOT KEY | blocks FILE [DIR] | unblocks CID DIR OUT"
            );
            exit(2)
        }
    }
}
