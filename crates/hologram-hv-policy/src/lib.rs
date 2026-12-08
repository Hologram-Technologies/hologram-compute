//! hologram-hv's policy: the LexLean words, unedited (see the README).
//!
//! Every module below is a byte-for-byte copy of the `src/lib.rs` of a package `lexlean
//! production build` emitted; its entry point is `run`. The lints are off for them because they
//! are generated code, held to their provenance digests rather than to this crate's style.

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_call.rs"]
pub mod hv_call;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_egress4.rs"]
pub mod hv_egress4;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_egress6.rs"]
pub mod hv_egress6;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_engine.rs"]
pub mod hv_engine;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_forward.rs"]
pub mod hv_forward;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_grant.rs"]
pub mod hv_grant;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_input.rs"]
pub mod hv_input;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_link_in.rs"]
pub mod hv_link_in;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_link_out.rs"]
pub mod hv_link_out;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_link_seat.rs"]
pub mod hv_link_seat;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_listed.rs"]
pub mod hv_listed;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_next.rs"]
pub mod hv_next;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_screen.rs"]
pub mod hv_screen;

#[cfg(test)]
mod tests {
    /// Every module is the bytes its provenance names.
    #[test]
    fn modules_are_what_lexlean_emitted() {
        let gen = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for name in [
            "hv_call",
            "hv_egress4",
            "hv_egress6",
            "hv_engine",
            "hv_forward",
            "hv_grant",
            "hv_input",
            "hv_link_in",
            "hv_link_out",
            "hv_link_seat",
            "hv_listed",
            "hv_next",
            "hv_screen",
        ] {
            let src = std::fs::read(gen.join(format!("src/gen/{name}.rs"))).unwrap();
            let prov =
                std::fs::read_to_string(gen.join(format!("provenance/{name}.json"))).unwrap();
            let key = "\"src/lib.rs\":\"blake3:";
            let at = prov.find(key).unwrap() + key.len();
            let want = &prov[at..at + 64];
            assert_eq!(
                blake3::hash(&src).to_hex().as_str(),
                want,
                "{name} differs from its provenance"
            );
        }
    }
}
