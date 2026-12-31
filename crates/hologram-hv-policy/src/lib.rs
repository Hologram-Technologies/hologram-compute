//! hologram-hv's policy: the LexLean words, unedited (see the README).
//!
//! Every module below is a byte-for-byte copy of the `src/lib.rs` of a package `lexlean
//! production build` emitted; its entry point is `run`. The lints are off for them because they
//! are generated code, held to their provenance digests rather than to this crate's style.
//!
//! The emulator asks `hv_stream_*` where there is no standard library too; the one rule that needs
//! it is left out there.

#![cfg_attr(any(target_arch = "wasm32", target_os = "none"), no_std)]

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_again.rs"]
pub mod hv_again;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_append.rs"]
pub mod hv_append;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_block.rs"]
pub mod hv_block;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_block_new.rs"]
pub mod hv_block_new;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_block_wake.rs"]
pub mod hv_block_wake;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_byte.rs"]
pub mod hv_byte;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_call.rs"]
pub mod hv_call;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_card_out.rs"]
pub mod hv_card_out;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_closing.rs"]
pub mod hv_closing;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_device_memory.rs"]
pub mod hv_device_memory;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_device_processors.rs"]
pub mod hv_device_processors;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_device_says.rs"]
pub mod hv_device_says;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_device_screen.rs"]
pub mod hv_device_screen;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_disk_fits.rs"]
pub mod hv_disk_fits;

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
#[path = "gen/hv_filled.rs"]
pub mod hv_filled;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_form.rs"]
pub mod hv_form;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_forward.rs"]
pub mod hv_forward;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_gpu.rs"]
pub mod hv_gpu;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_gpu_admit.rs"]
pub mod hv_gpu_admit;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_grant.rs"]
pub mod hv_grant;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_image.rs"]
pub mod hv_image;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_input.rs"]
pub mod hv_input;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_keys.rs"]
pub mod hv_keys;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_line.rs"]
pub mod hv_line;

#[cfg(not(any(target_arch = "wasm32", target_os = "none")))]
#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_listed.rs"]
pub mod hv_listed;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_mark.rs"]
pub mod hv_mark;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_mark_form.rs"]
pub mod hv_mark_form;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_may_wake.rs"]
pub mod hv_may_wake;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_name.rs"]
pub mod hv_name;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_next.rs"]
pub mod hv_next;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_off.rs"]
pub mod hv_off;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_page.rs"]
pub mod hv_page;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_phase.rs"]
pub mod hv_phase;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_read_code.rs"]
pub mod hv_read_code;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_record.rs"]
pub mod hv_record;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_release.rs"]
pub mod hv_release;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_same_processor.rs"]
pub mod hv_same_processor;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_say.rs"]
pub mod hv_say;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_say_step.rs"]
pub mod hv_say_step;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_screen.rs"]
pub mod hv_screen;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_settled.rs"]
pub mod hv_settled;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_sleep_form.rs"]
pub mod hv_sleep_form;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_sleep_helper.rs"]
pub mod hv_sleep_helper;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_sleep_kept.rs"]
pub mod hv_sleep_kept;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_start.rs"]
pub mod hv_start;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_start_without.rs"]
pub mod hv_start_without;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_started.rs"]
pub mod hv_started;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_stream_next.rs"]
pub mod hv_stream_next;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_stream_say_again.rs"]
pub mod hv_stream_say_again;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_stream_takes.rs"]
pub mod hv_stream_takes;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_stream_window.rs"]
pub mod hv_stream_window;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_sync.rs"]
pub mod hv_sync;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_sync_time.rs"]
pub mod hv_sync_time;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_time_ask.rs"]
pub mod hv_time_ask;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_time_says.rs"]
pub mod hv_time_says;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_wake.rs"]
pub mod hv_wake;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_wake_do.rs"]
pub mod hv_wake_do;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_wake_fresh.rs"]
pub mod hv_wake_fresh;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_wake_missing.rs"]
pub mod hv_wake_missing;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_wake_says.rs"]
pub mod hv_wake_says;

#[rustfmt::skip]
#[allow(warnings, unused_attributes, clippy::all, clippy::pedantic, missing_docs)]
#[path = "gen/hv_way_in.rs"]
pub mod hv_way_in;

#[cfg(test)]
mod tests {
    /// Every module is the bytes its provenance names.
    #[test]
    fn modules_are_what_lexlean_emitted() {
        let gen = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for name in [
            "hv_again",
            "hv_append",
            "hv_block",
            "hv_block_new",
            "hv_block_wake",
            "hv_byte",
            "hv_call",
            "hv_card_out",
            "hv_closing",
            "hv_device_memory",
            "hv_device_processors",
            "hv_device_says",
            "hv_device_screen",
            "hv_disk_fits",
            "hv_egress4",
            "hv_egress6",
            "hv_engine",
            "hv_filled",
            "hv_form",
            "hv_forward",
            "hv_gpu",
            "hv_gpu_admit",
            "hv_grant",
            "hv_image",
            "hv_input",
            "hv_keys",
            "hv_line",
            "hv_listed",
            "hv_mark",
            "hv_mark_form",
            "hv_may_wake",
            "hv_name",
            "hv_next",
            "hv_off",
            "hv_page",
            "hv_phase",
            "hv_read_code",
            "hv_record",
            "hv_release",
            "hv_same_processor",
            "hv_say",
            "hv_say_step",
            "hv_screen",
            "hv_settled",
            "hv_sleep_form",
            "hv_sleep_helper",
            "hv_sleep_kept",
            "hv_start",
            "hv_start_without",
            "hv_started",
            "hv_stream_next",
            "hv_stream_say_again",
            "hv_stream_takes",
            "hv_stream_window",
            "hv_sync",
            "hv_sync_time",
            "hv_time_ask",
            "hv_time_says",
            "hv_wake",
            "hv_wake_do",
            "hv_wake_fresh",
            "hv_wake_missing",
            "hv_wake_says",
            "hv_way_in",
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
