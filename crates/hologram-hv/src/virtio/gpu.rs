//! virtio-gpu (device 16), 2D only: the guest's screen.
//!
//! The guest's own driver (Linux `virtio_gpu`, unmodified) creates a resource, attaches guest
//! pages as its backing, makes it the scanout, and after each frame says which rectangle it
//! finished (`TRANSFER_TO_HOST_2D` then `RESOURCE_FLUSH`). This device keeps no copy of the
//! pixels: the backing pages are the screen. A flush only adds its rectangle to the damage, and
//! [`Display::look`] reads the damaged rectangles, and nothing else, straight out of guest
//! memory. So an idle screen costs nothing.
//!
//! A desktop that draws through a software renderer flushes the whole screen for every frame,
//! whatever it changed. So a look does not trust the damage: it cuts what was flushed into
//! tiles of [`TILE`] pixels a side, keeps one 64-bit sum of what can be seen in each tile it has
//! shown, and returns only the tiles whose sum differs. A frame then costs one read of what was
//! flushed and one copy of what changed. The sum is not a proof: two different tiles share one
//! with a chance of about one in 2^64, and then that tile stays stale until it next changes.
//!
//! Because nothing is copied at the flush, a look may see pixels the guest drew after it (a
//! later frame, never an earlier one). Each look takes the damage it returns, so nothing is
//! reported twice.
//!
//! The pointer is the guest's cursor plane: its image and position are reported apart from the
//! frame, for the host to draw, so moving the pointer damages nothing.
//!
//! Everything the guest sends is bounded: sizes, the number of resources, the pages of a
//! backing. A command that breaks a bound is answered with an error, never obeyed.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::{Chain, Device, GuestMem, Queue, F_VERSION_1};
use crate::kappa::Reader;

#[cfg(all(feature = "gpu3d", target_os = "linux", target_arch = "x86_64"))]
#[path = "gpu3d.rs"]
pub mod gpu3d;

/// The side of a compared tile, in pixels.
pub const TILE: u32 = 64;
/// The widest screen offered.
pub const MAX_WIDTH: u32 = 7680;
/// The tallest screen offered.
pub const MAX_HEIGHT: u32 = 4320;
/// Bytes per pixel of every format the device takes.
pub const BPP: usize = 4;

/// A compositor keeps a buffer for each pointer image it has shown, so this is generous; what
/// bounds the device's memory is [`MAX_ENTRIES`].
const MAX_RESOURCES: usize = 1024;
/// Backing entries held across all resources (an 8K screen of single pages is 32 400).
const MAX_ENTRIES: usize = 1 << 18;
/// The longest command read (a backing list of [`MAX_ENTRIES`]).
const MAX_CMD: usize = 32 + 16 * MAX_ENTRIES;
/// Damage rectangles kept before they are merged into their bounding box.
const MAX_RECTS: usize = 16;
const CURSOR_SIDE: u32 = 64;

const CMD_GET_DISPLAY_INFO: u32 = 0x0100;
const CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
const CMD_RESOURCE_UNREF: u32 = 0x0102;
const CMD_SET_SCANOUT: u32 = 0x0103;
const CMD_RESOURCE_FLUSH: u32 = 0x0104;
const CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
const CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
const CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;
const CMD_UPDATE_CURSOR: u32 = 0x0300;
const CMD_MOVE_CURSOR: u32 = 0x0301;
const RESP_OK_NODATA: u32 = 0x1100;
const RESP_OK_DISPLAY_INFO: u32 = 0x1101;
const RESP_ERR_UNSPEC: u32 = 0x1200;
const RESP_ERR_INVALID_SCANOUT_ID: u32 = 0x1202;
const RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1203;
const RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;
const FLAG_FENCE: u32 = 1;
const EVENT_DISPLAY: u32 = 1;

/// What one tile takes in the buffer [`Display::look_tiles`] fills: four `u32`, then its pixels.
pub const TILE_BYTES: usize = 16 + (TILE * TILE) as usize * BPP;

/// Where in a pixel the byte is that nobody sees, for the eight 4-byte formats of the
/// specification (VIRTIO 1.2, 5.7.6.8); `None` for any other. It is the format's X, or its A: a
/// screen is opaque, whatever the guest left there. The specification only names the formats;
/// that a name gives the bytes in the order they stand in memory is our reading of it, seen on a
/// real screen for format 2 alone (B8G8R8X8, what Linux uses).
fn unseen(format: u32) -> Option<usize> {
    match format {
        1 | 2 | 67 | 134 => Some(3),
        3 | 4 | 68 | 121 => Some(0),
        _ => None,
    }
}

/// Names the tiles [`Display::look_tiles`] wrote: `names` is emptied and given one name a tile,
/// in the buffer's order. A tile's name is the plain BLAKE3 of its pixels as that look left them,
/// and nothing is changed here: exactly `TILE` rows of `TILE` pixels (16384 bytes), in the
/// screen's own byte order, the padding of an edge tile all zero. Where the tile is on the screen
/// is not in its name, so the same picture anywhere has one name. Whoever is given a tile's pixels
/// and its name can check one against the other; a part of the buffer that is not a whole tile is
/// named nothing.
///
/// A plain name of plain pixels tells whoever holds it whether a known picture is on the screen:
/// these names are for this device, and a name that leaves it is first made a keyed one by its
/// sender.
pub fn name_tiles(tiles: &mut [u8], names: &mut Vec<[u8; 32]>) {
    names.clear();
    for tile in tiles.as_chunks::<TILE_BYTES>().0 {
        names.push(*blake3::hash(&tile[16..]).as_bytes());
    }
}

/// A rectangle of the screen, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width.
    pub w: u32,
    /// Height.
    pub h: u32,
}

impl Rect {
    fn right(self) -> u32 {
        self.x.saturating_add(self.w)
    }
    fn bottom(self) -> u32 {
        self.y.saturating_add(self.h)
    }
    fn contains(self, o: Rect) -> bool {
        self.x <= o.x && self.y <= o.y && self.right() >= o.right() && self.bottom() >= o.bottom()
    }
    fn union(self, o: Rect) -> Rect {
        let (x, y) = (self.x.min(o.x), self.y.min(o.y));
        Rect {
            x,
            y,
            w: self.right().max(o.right()) - x,
            h: self.bottom().max(o.bottom()) - y,
        }
    }
    fn clip(self, o: Rect) -> Option<Rect> {
        let (x, y) = (self.x.max(o.x), self.y.max(o.y));
        let (r, b) = (self.right().min(o.right()), self.bottom().min(o.bottom()));
        (r > x && b > y).then(|| Rect {
            x,
            y,
            w: r - x,
            h: b - y,
        })
    }
    /// Pixels inside.
    #[must_use]
    pub fn area(self) -> u64 {
        u64::from(self.w) * u64::from(self.h)
    }
}

/// The guest's pointer, for the host to draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pointer {
    /// Whether the guest shows one.
    pub visible: bool,
    /// Where its hot spot is on the screen.
    pub x: u32,
    /// Where its hot spot is on the screen.
    pub y: u32,
    /// The hot spot within the image.
    pub hot_x: u32,
    /// The hot spot within the image.
    pub hot_y: u32,
    /// Counts the images: a new number means [`Display::pointer_image`] changed.
    pub image: u64,
}

/// What a look returns: the rectangles that changed since the look before, and their pixels.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    /// The screen's width in pixels (0 while the guest shows nothing).
    pub width: u32,
    /// The screen's height in pixels.
    pub height: u32,
    /// The pixel format, as virtio-gpu numbers it (2 is B8G8R8X8, what Linux uses).
    pub format: u32,
    /// How many frames the guest has finished.
    pub frames: u64,
    /// The changed rectangles.
    pub rects: Vec<Rect>,
    /// Their pixels, one rectangle after another, rows top to bottom, 4 bytes a pixel.
    pub pixels: Vec<u8>,
    /// How long ago the guest finished the oldest frame reported here.
    pub waited: Option<Duration>,
    /// The pointer.
    pub pointer: Pointer,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Resource {
    format: u32,
    width: u32,
    height: u32,
    /// Guest pages behind the pixels: `(address, bytes)`, in order.
    backing: Vec<(u64, u32)>,
    /// The pixels themselves, where the host holds them: a resource the host's renderer drew,
    /// read back when the guest flushed it. Not carried across a sleep.
    pixels: Option<Vec<u8>>,
}

impl Resource {
    /// Copy `out.len()` bytes that start `off` bytes into the backing.
    fn read(&self, mem: &dyn GuestMem, mut off: u64, mut out: &mut [u8]) -> bool {
        if let Some(p) = &self.pixels {
            let from = usize::try_from(off).ok().and_then(|o| p.get(o..));
            return match from.and_then(|p| p.get(..out.len())) {
                Some(p) => {
                    out.copy_from_slice(p);
                    true
                }
                None => false,
            };
        }
        for &(addr, len) in &self.backing {
            let len = u64::from(len);
            if off >= len {
                off -= len;
                continue;
            }
            let n = ((len - off) as usize).min(out.len());
            if mem.read(addr + off, &mut out[..n]).is_err() {
                return false;
            }
            out = &mut out[n..];
            off = 0;
            if out.is_empty() {
                return true;
            }
        }
        out.is_empty()
    }

    fn bounds(&self) -> Rect {
        Rect {
            x: 0,
            y: 0,
            w: self.width,
            h: self.height,
        }
    }
}

/// What the host has been shown: one sum per tile of a screen of one size and format.
#[derive(Default)]
struct Seen {
    width: u32,
    height: u32,
    format: u32,
    sums: Vec<Option<u64>>,
}

impl Seen {
    /// Forget everything unless this is the screen the sums are of.
    fn of(&mut self, width: u32, height: u32, format: u32) {
        let n = (width.div_ceil(TILE) * height.div_ceil(TILE)) as usize;
        if (self.width, self.height, self.format) != (width, height, format) || self.sums.len() != n
        {
            (self.width, self.height, self.format) = (width, height, format);
            self.sums.clear();
            self.sums.resize(n, None);
        }
    }
}

/// A 64-bit sum of a tile's rows: 16 bytes a multiply, each folded into the next. The byte at
/// `unseen` in each pixel counts as 255, whatever it is.
fn sum<'a>(rows: impl Iterator<Item = &'a [u8]>, unseen: Option<usize>) -> u64 {
    const K: [u64; 2] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F];
    let fold = |acc: u64, a: u64, b: u64| {
        let m = u128::from(a ^ acc) * u128::from(b ^ K[1]);
        (m as u64) ^ ((m >> 64) as u64)
    };
    let covered = unseen.map_or(0, |at| 0x0000_00FF_0000_00FF << (8 * at));
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap_or_default()) | covered;
    let mut acc = K[0];
    for row in rows {
        let (chunks, rest) = row.as_chunks::<16>();
        for c in chunks {
            acc = fold(acc, word(&c[..8]), word(&c[8..]));
        }
        let mut last = [0u8; 16];
        last[..rest.len()].copy_from_slice(rest);
        // The row's length goes in, so rows of different widths never sum alike by padding.
        acc = fold(acc, word(&last[..8]) ^ row.len() as u64, word(&last[8..]));
    }
    acc
}

#[derive(Default)]
struct Shared {
    /// The screen the host offers; `None` is no screen.
    size: Option<(u32, u32)>,
    resources: BTreeMap<u32, Resource>,
    /// The resource shown and the part of it that is the screen.
    scanout: Option<(u32, Rect)>,
    damage: Vec<Rect>,
    oldest: Option<Instant>,
    frames: u64,
    pointer: Pointer,
    pointer_image: Vec<u8>,
    events: u32,
    config_irq: bool,
    seen: Seen,
    /// Pixels the guest has flushed to the screen, and pixels looks have read from guest memory.
    flushed: u64,
    read: u64,
    /// Scratch a look reuses, so a look allocates nothing once it has run: the tiles what was
    /// flushed touches, and the band of pixels being compared.
    marked: Vec<bool>,
    band: Vec<u8>,
    /// Whether the guest's drawing commands are run by the host's GPU renderer.
    gpu: bool,
    /// With the renderer: nanoseconds spent waiting for it to finish what a guest fenced,
    /// nanoseconds spent reading what it drew back for the screen, the bytes read back, and
    /// nanoseconds spent obeying the guest's control commands in all (the read-back among
    /// them, the fence waits not). Then, of the guest's frames: nanoseconds from a frame's
    /// first control command to its flush answered, and the control commands counted.
    gpu_work: (u64, u64, u64, u64, u64, u64),
}

impl Shared {
    fn entries(&self) -> usize {
        self.resources.values().map(|r| r.backing.len()).sum()
    }

    fn add_damage(&mut self, r: Rect) {
        if self.damage.iter().any(|d| d.contains(r)) {
            return;
        }
        self.damage.retain(|d| !r.contains(*d));
        self.damage.push(r);
        if self.damage.len() > MAX_RECTS {
            let all = self.damage.iter().copied().reduce(Rect::union);
            self.damage = all.into_iter().collect();
        }
        self.oldest.get_or_insert_with(Instant::now);
    }

    fn damage_all(&mut self) {
        if let Some((_, r)) = self.scanout {
            self.damage.clear();
            self.add_damage(r);
        }
    }
}

/// The size a guest will take when offered `width` by `height`: within the limits, and the width a
/// whole number of eights. Linux's driver makes the offered size a CVT mode (`drm_cvt_mode`), whose
/// width is rounded down to 8 pixels; offering what it will take keeps [`Display::size`] equal to
/// the screen the guest then draws, so nothing waits for a width that never comes.
#[must_use]
pub fn offered(width: u32, height: u32) -> (u32, u32) {
    ((width.min(MAX_WIDTH) & !7).max(8), height.min(MAX_HEIGHT))
}

/// The host's side of the screen.
#[derive(Clone, Default)]
pub struct Display(Arc<(Mutex<Shared>, Condvar)>);

impl Display {
    /// A screen of `size` pixels (`None`: the machine has no screen).
    #[must_use]
    pub fn new(size: Option<(u32, u32)>) -> Self {
        let d = Self::default();
        if let Ok(mut s) = d.0 .0.lock() {
            s.size = size.map(|(w, h)| offered(w, h));
        }
        d
    }

    /// Whether the guest's drawing commands are run by the host's GPU renderer (false: the
    /// guest draws in software and sends pixels).
    #[must_use]
    pub fn gpu(&self) -> bool {
        self.0 .0.lock().is_ok_and(|s| s.gpu)
    }

    /// The size offered to the guest.
    #[must_use]
    pub fn size(&self) -> Option<(u32, u32)> {
        self.0 .0.lock().ok().and_then(|s| s.size)
    }

    /// Offer the guest another size. The guest hears of it once the device is next polled.
    pub fn resize(&self, width: u32, height: u32) {
        if let Ok(mut s) = self.0 .0.lock() {
            let size = Some(offered(width, height));
            if s.size != size {
                s.size = size;
                s.events |= EVENT_DISPLAY;
                s.config_irq = true;
            }
        }
    }

    /// Wait at most `limit` for the guest to finish a frame. Returns whether one is waiting.
    #[must_use]
    pub fn wait(&self, limit: Duration) -> bool {
        let Ok(s) = self.0 .0.lock() else {
            return false;
        };
        self.0
             .1
            .wait_timeout_while(s, limit, |s| s.damage.is_empty())
            .is_ok_and(|(s, _)| !s.damage.is_empty())
    }

    /// The pointer's image: 64 by 64 pixels, B8G8R8A8.
    #[must_use]
    pub fn pointer_image(&self) -> Vec<u8> {
        self.0
             .0
            .lock()
            .map(|s| s.pointer_image.clone())
            .unwrap_or_default()
    }

    /// With the GPU renderer, since the machine started: nanoseconds spent waiting for it to
    /// finish what the guest fenced, nanoseconds spent reading what it drew back for the screen,
    /// the bytes read back, and nanoseconds spent obeying the guest's control commands in all
    /// (the read-back among them, the fence waits not). All zero for a guest that draws in
    /// software. Then, of the guest's frames: nanoseconds from a frame's first control command
    /// to its flush answered (the rest of a frame's time the guest spent away from the device),
    /// and the control commands counted. For measuring.
    #[must_use]
    pub fn gpu_work(&self) -> (u64, u64, u64, u64, u64, u64) {
        self.0 .0.lock().map_or((0, 0, 0, 0, 0, 0), |s| s.gpu_work)
    }

    /// How many pixels the guest has flushed to the screen since the machine started, and how
    /// many the looks have read from guest memory to compare. For measuring: a guest that
    /// flushes only what it drew keeps both near what changed.
    #[must_use]
    pub fn work(&self) -> (u64, u64) {
        self.0 .0.lock().map_or((0, 0), |s| (s.flushed, s.read))
    }

    /// What changed on the screen since the last look, copied from guest memory: of what the
    /// guest flushed, the tiles that differ, in what can be seen, from what the host was last
    /// shown (`whole`: the whole screen instead). Their pixels are as the guest left them.
    #[must_use]
    pub fn look(&self, mem: &dyn GuestMem, whole: bool) -> Frame {
        self.scan(mem, whole, None)
    }

    /// [`Display::look`], with the changed tiles written into `out` in place of rectangles (the
    /// frame returned has no rectangles and no pixels). `out` is emptied first and keeps its
    /// room, so a caller that hands the same buffer to every look has the machine allocate
    /// nothing. Each tile is [`TILE_BYTES`]: its place and size on the screen as four
    /// little-endian `u32` (x, y, width, height), then `TILE` rows of `TILE` pixels, 4 bytes a
    /// pixel. A tile at the screen's right or bottom edge is narrower or shorter than `TILE`;
    /// its pixels are still laid out `TILE` wide and `TILE` high, the rest zero. The byte of a
    /// pixel nobody sees is 255, whatever the guest left there.
    #[must_use]
    pub fn look_tiles(&self, mem: &dyn GuestMem, whole: bool, out: &mut Vec<u8>) -> Frame {
        out.clear();
        self.scan(mem, whole, Some(out))
    }

    fn scan(&self, mem: &dyn GuestMem, whole: bool, mut tiles: Option<&mut Vec<u8>>) -> Frame {
        let Ok(mut s) = self.0 .0.lock() else {
            return Frame::default();
        };
        let s = &mut *s;
        let mut f = Frame {
            frames: s.frames,
            pointer: s.pointer,
            ..Frame::default()
        };
        let Some((id, view)) = s.scanout else {
            return f;
        };
        let damage = std::mem::take(&mut s.damage);
        f.waited = s.oldest.take().map(|t| t.elapsed());
        let Some(res) = s.resources.get(&id) else {
            return f;
        };
        (f.width, f.height, f.format) = (view.w, view.h, res.format);
        // The part of the screen the resource really has, in the resource's own pixels.
        let Some(shown) = view.clip(res.bounds()) else {
            return f;
        };
        s.seen.of(view.w, view.h, res.format);
        let unseen = unseen(res.format);
        let (cols, rows) = (view.w.div_ceil(TILE), view.h.div_ceil(TILE));

        // The tiles what was flushed touches, in screen pixels. A changed tile is returned
        // whole, never cut to what was flushed: its sum is of all of it, and the guest may
        // already have drawn in the rest of it for a frame it has not flushed yet.
        let mut marked = std::mem::take(&mut s.marked);
        marked.clear();
        marked.resize(s.seen.sums.len(), false);
        for r in if whole { vec![view] } else { damage } {
            let Some(r) = r.clip(shown) else {
                continue;
            };
            let r = Rect {
                x: r.x - view.x,
                y: r.y - view.y,
                ..r
            };
            for ty in r.y / TILE..=(r.y + r.h - 1) / TILE {
                for tx in r.x / TILE..=(r.x + r.w - 1) / TILE {
                    marked[(ty * cols + tx) as usize] = true;
                }
            }
        }
        let (limit_x, limit_y) = (shown.x - view.x + shown.w, shown.y - view.y + shown.h);
        let stride = u64::from(res.width) * BPP as u64;
        let mut band = std::mem::take(&mut s.band);
        for ty in 0..rows {
            let row = &marked[(ty * cols) as usize..((ty + 1) * cols) as usize];
            let (Some(first), Some(last)) =
                (row.iter().position(|m| *m), row.iter().rposition(|m| *m))
            else {
                continue;
            };
            // Read the band from its first marked tile to its last, once.
            let (x0, y0) = (first as u32 * TILE, ty * TILE);
            let x1 = ((last as u32 + 1) * TILE).min(limit_x);
            let y1 = (y0 + TILE).min(limit_y);
            let wide = (x1 - x0) as usize * BPP;
            band.resize(wide * (y1 - y0) as usize, 0);
            s.read += u64::from(x1 - x0) * u64::from(y1 - y0);
            let at = |y: u32| u64::from(view.y + y) * stride + u64::from(view.x + x0) * BPP as u64;
            let ok = if x1 - x0 == res.width {
                res.read(mem, at(y0), &mut band)
            } else {
                band.chunks_mut(wide)
                    .zip(y0..)
                    .all(|(out, y)| res.read(mem, at(y), out))
            };
            if !ok {
                // A backing outside RAM: these pixels are not the guest's to show.
                for tx in first..=last {
                    s.seen.sums[ty as usize * cols as usize + tx] = None;
                }
                continue;
            }
            let part = |tx: usize| {
                let from = (tx - first) * TILE as usize * BPP;
                (from, (from + TILE as usize * BPP).min(wide))
            };
            let (top, bottom) = (y0, y1);
            let mut run: Option<(usize, usize)> = None;
            for tx in first..=last + 1 {
                let changed = tx <= last && row[tx] && {
                    let (from, to) = part(tx);
                    let now = Some(sum(band.chunks(wide).map(|r| &r[from..to]), unseen));
                    let seen = &mut s.seen.sums[ty as usize * cols as usize + tx];
                    let differs = *seen != now;
                    *seen = now;
                    differs || whole
                };
                // As tiles: this one goes out now, padded to a whole tile, and joins no run.
                let changed = match tiles.as_deref_mut() {
                    Some(out) if changed => {
                        let (from, to) = part(tx);
                        let head = [
                            x0 + (from / BPP) as u32,
                            top,
                            ((to - from) / BPP) as u32,
                            bottom - top,
                        ];
                        out.extend(head.iter().flat_map(|v| v.to_le_bytes()));
                        let full = TILE as usize * BPP;
                        for r in band.chunks(wide) {
                            let start = out.len();
                            out.extend_from_slice(&r[from..to]);
                            if let Some(at) = unseen {
                                for px in out[start..].as_chunks_mut::<BPP>().0 {
                                    px[at] = 255;
                                }
                            }
                            out.resize(out.len() + full - (to - from), 0);
                        }
                        out.resize(out.len() + (TILE - (bottom - top)) as usize * full, 0);
                        false
                    }
                    _ => changed,
                };
                match (changed, run) {
                    (true, None) => run = Some((tx, tx)),
                    (true, Some((a, _))) => run = Some((a, tx)),
                    (false, None) => {}
                    (false, Some((a, b))) => {
                        run = None;
                        let (from, to) = (part(a).0, part(b).1);
                        let left = x0 + (from / BPP) as u32;
                        let right = x0 + (to / BPP) as u32;
                        for r in band
                            .chunks(wide)
                            .skip((top - y0) as usize)
                            .take((bottom - top) as usize)
                        {
                            f.pixels.extend_from_slice(&r[from..to]);
                        }
                        // A run directly under the last rectangle, and as wide, lengthens it.
                        match f.rects.last_mut() {
                            Some(up) if (up.x, up.w, up.y + up.h) == (left, right - left, top) => {
                                up.h += bottom - top;
                            }
                            _ => f.rects.push(Rect {
                                x: left,
                                y: top,
                                w: right - left,
                                h: bottom - top,
                            }),
                        }
                    }
                }
            }
        }
        (s.marked, s.band) = (marked, band);
        f
    }
}

/// The device.
pub struct Gpu {
    host: Display,
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}
fn rect_at(b: &[u8], at: usize) -> Option<Rect> {
    Some(Rect {
        x: u32_at(b, at)?,
        y: u32_at(b, at + 4)?,
        w: u32_at(b, at + 8)?,
        h: u32_at(b, at + 12)?,
    })
}

impl Gpu {
    /// The device behind `host`.
    #[must_use]
    pub fn new(host: Display) -> Self {
        Self { host }
    }

    /// Obey one control command; the answer's type and any data after its header.
    fn control(s: &mut Shared, mem: &dyn GuestMem, b: &[u8]) -> Option<(u32, Vec<u8>)> {
        let ok = (RESP_OK_NODATA, Vec::new());
        let bad_resource = (RESP_ERR_INVALID_RESOURCE_ID, Vec::new());
        let bad_parameter = (RESP_ERR_INVALID_PARAMETER, Vec::new());
        Some(match u32_at(b, 0)? {
            CMD_GET_DISPLAY_INFO => {
                let mut d = vec![0u8; 16 * 24];
                if let Some((w, h)) = s.size {
                    d[8..12].copy_from_slice(&w.to_le_bytes());
                    d[12..16].copy_from_slice(&h.to_le_bytes());
                    d[16..20].copy_from_slice(&1u32.to_le_bytes());
                }
                (RESP_OK_DISPLAY_INFO, d)
            }
            CMD_RESOURCE_CREATE_2D => {
                let (id, format) = (u32_at(b, 24)?, u32_at(b, 28)?);
                let (width, height) = (u32_at(b, 32)?, u32_at(b, 36)?);
                if id == 0 || s.resources.contains_key(&id) {
                    return Some(bad_resource);
                }
                if unseen(format).is_none()
                    || width == 0
                    || height == 0
                    || width > MAX_WIDTH
                    || height > MAX_HEIGHT
                    || s.resources.len() >= MAX_RESOURCES
                {
                    return Some(bad_parameter);
                }
                s.resources.insert(
                    id,
                    Resource {
                        format,
                        width,
                        height,
                        backing: Vec::new(),
                        pixels: None,
                    },
                );
                ok
            }
            CMD_RESOURCE_UNREF => {
                let id = u32_at(b, 24)?;
                if s.resources.remove(&id).is_none() {
                    return Some(bad_resource);
                }
                if s.scanout.is_some_and(|(r, _)| r == id) {
                    s.scanout = None;
                    s.damage.clear();
                }
                ok
            }
            CMD_SET_SCANOUT => {
                let (r, scanout, id) = (rect_at(b, 24)?, u32_at(b, 40)?, u32_at(b, 44)?);
                if scanout != 0 {
                    return Some((RESP_ERR_INVALID_SCANOUT_ID, Vec::new()));
                }
                if id == 0 {
                    s.scanout = None;
                    s.damage.clear();
                    return Some(ok);
                }
                let Some(res) = s.resources.get(&id) else {
                    return Some(bad_resource);
                };
                if r.w == 0 || r.h == 0 || !res.bounds().contains(r) {
                    return Some(bad_parameter);
                }
                // The same screen on another buffer: the guest's flush says what differs.
                let same = s.scanout.is_some_and(|(_, old)| old == r);
                s.scanout = Some((id, r));
                if !same {
                    s.damage_all();
                }
                ok
            }
            CMD_RESOURCE_FLUSH => {
                let (r, id) = (rect_at(b, 24)?, u32_at(b, 40)?);
                if !s.resources.contains_key(&id) {
                    return Some(bad_resource);
                }
                if let Some((shown, view)) = s.scanout {
                    if shown == id {
                        if let Some(r) = r.clip(view) {
                            s.add_damage(r);
                            s.frames += 1;
                            s.flushed += r.area();
                        }
                    }
                }
                ok
            }
            // Nothing to transfer: the backing is the screen.
            CMD_TRANSFER_TO_HOST_2D => {
                if !s.resources.contains_key(&u32_at(b, 48)?) {
                    return Some(bad_resource);
                }
                ok
            }
            CMD_RESOURCE_ATTACH_BACKING => {
                let (id, n) = (u32_at(b, 24)?, u32_at(b, 28)? as usize);
                if !s.resources.contains_key(&id) {
                    return Some(bad_resource);
                }
                if n > MAX_ENTRIES || s.entries() + n > MAX_ENTRIES || b.len() < 32 + 16 * n {
                    return Some(bad_parameter);
                }
                let mut backing: Vec<(u64, u32)> = Vec::new();
                for i in 0..n {
                    let (addr, len) = (u64_at(b, 32 + 16 * i)?, u32_at(b, 40 + 16 * i)?);
                    // Neighbouring pages are one run.
                    match backing.last_mut() {
                        Some((a, l))
                            if *a + u64::from(*l) == addr && l.checked_add(len).is_some() =>
                        {
                            *l += len;
                        }
                        _ => backing.push((addr, len)),
                    }
                }
                backing.shrink_to_fit();
                if let Some(res) = s.resources.get_mut(&id) {
                    res.backing = backing;
                }
                ok
            }
            CMD_RESOURCE_DETACH_BACKING => {
                let Some(res) = s.resources.get_mut(&u32_at(b, 24)?) else {
                    return Some(bad_resource);
                };
                res.backing = Vec::new();
                ok
            }
            CMD_UPDATE_CURSOR | CMD_MOVE_CURSOR => {
                Self::cursor(s, mem, b);
                ok
            }
            _ => (RESP_ERR_UNSPEC, Vec::new()),
        })
    }

    fn cursor(s: &mut Shared, mem: &dyn GuestMem, b: &[u8]) -> Option<()> {
        let update = u32_at(b, 0)? == CMD_UPDATE_CURSOR;
        (s.pointer.x, s.pointer.y) = (u32_at(b, 28)?, u32_at(b, 32)?);
        if !update {
            return Some(());
        }
        let id = u32_at(b, 40)?;
        (s.pointer.hot_x, s.pointer.hot_y) = (u32_at(b, 44)?, u32_at(b, 48)?);
        let mut image = vec![0u8; (CURSOR_SIDE * CURSOR_SIDE) as usize * BPP];
        s.pointer.visible = s.resources.get(&id).is_some_and(|r| {
            r.width == CURSOR_SIDE && r.height == CURSOR_SIDE && r.read(mem, 0, &mut image)
        });
        if s.pointer.visible && image != s.pointer_image {
            s.pointer_image = image;
            s.pointer.image += 1;
        }
        Some(())
    }

    fn answer(c: &Chain, mem: &dyn GuestMem, req: &[u8], ty: u32, data: &[u8]) -> u32 {
        let mut r = vec![0u8; 24];
        r[0..4].copy_from_slice(&ty.to_le_bytes());
        // A fenced command's answer carries its fence back.
        if u32_at(req, 4).is_some_and(|f| f & FLAG_FENCE != 0) && req.len() >= 24 {
            r[4..8].copy_from_slice(&FLAG_FENCE.to_le_bytes());
            r[8..24].copy_from_slice(&req[8..24]);
        }
        r.extend_from_slice(data);
        c.write_at(mem, 0, &r).unwrap_or(0) as u32
    }
}

impl Device for Gpu {
    fn id(&self) -> u32 {
        16
    }
    fn features(&self) -> u64 {
        F_VERSION_1
    }
    fn queues(&self) -> usize {
        2
    }
    fn config(&self) -> Vec<u8> {
        let events = self.host.0 .0.lock().map(|s| s.events).unwrap_or(0);
        let mut c = vec![0u8; 16];
        c[0..4].copy_from_slice(&events.to_le_bytes());
        c[8..12].copy_from_slice(&1u32.to_le_bytes()); // num_scanouts
        c
    }
    fn config_write(&mut self, off: usize, data: &[u8]) {
        // events_clear
        if off == 4 {
            if let (Some(v), Ok(mut s)) = (u32_at(data, 0), self.host.0 .0.lock()) {
                s.events &= !v;
            }
        }
    }
    fn config_changed(&mut self) -> bool {
        self.host
            .0
             .0
            .lock()
            .is_ok_and(|mut s| std::mem::take(&mut s.config_irq))
    }
    fn notify(&mut self, q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let Some(queue) = queues.get_mut(q) else {
            return false;
        };
        let Ok(mut s) = self.host.0 .0.lock() else {
            return false;
        };
        let (mut used, before) = (false, s.frames);
        while let Ok(Some(c)) = queue.pop(mem) {
            let req = c.read_all(mem, MAX_CMD).unwrap_or_default();
            let n = if q == 0 {
                let (ty, data) = Self::control(&mut s, mem, &req)
                    .unwrap_or((RESP_ERR_INVALID_PARAMETER, Vec::new()));
                Self::answer(&c, mem, &req, ty, &data)
            } else {
                let _ = Self::cursor(&mut s, mem, &req);
                0
            };
            let _ = queue.put(mem, c.head, n);
            used = true;
        }
        if s.frames != before {
            self.host.0 .1.notify_all();
        }
        used
    }
    fn reset(&mut self) {
        if let Ok(mut s) = self.host.0 .0.lock() {
            s.resources.clear();
            s.scanout = None;
            s.seen = Seen::default();
            s.damage.clear();
            s.oldest = None;
            s.pointer = Pointer {
                image: s.pointer.image,
                ..Pointer::default()
            };
        }
    }
    fn save(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let Ok(s) = self.host.0 .0.lock() else {
            return o;
        };
        let put = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
        let (w, h) = s.size.unwrap_or((0, 0));
        put(&mut o, w);
        put(&mut o, h);
        put(&mut o, s.events);
        let (id, view) = s.scanout.unwrap_or_default();
        for v in [id, view.x, view.y, view.w, view.h] {
            put(&mut o, v);
        }
        let p = s.pointer;
        for v in [u32::from(p.visible), p.x, p.y, p.hot_x, p.hot_y] {
            put(&mut o, v);
        }
        o.extend_from_slice(&(s.pointer_image.len() as u64).to_le_bytes());
        o.extend_from_slice(&s.pointer_image);
        put(&mut o, s.resources.len() as u32);
        for (id, r) in &s.resources {
            for v in [*id, r.format, r.width, r.height, r.backing.len() as u32] {
                put(&mut o, v);
            }
            for (addr, len) in &r.backing {
                o.extend_from_slice(&addr.to_le_bytes());
                put(&mut o, *len);
            }
        }
        o
    }
    fn restore(&mut self, state: &[u8]) {
        let Ok(mut s) = self.host.0 .0.lock() else {
            return;
        };
        let mut r = Reader::new(state);
        let mut load = || -> Option<()> {
            let saved = (r.u32().ok()?, r.u32().ok()?);
            s.events = r.u32().ok()?;
            let id = r.u32().ok()?;
            let view = Rect {
                x: r.u32().ok()?,
                y: r.u32().ok()?,
                w: r.u32().ok()?,
                h: r.u32().ok()?,
            };
            s.pointer = Pointer {
                visible: r.u32().ok()? != 0,
                x: r.u32().ok()?,
                y: r.u32().ok()?,
                hot_x: r.u32().ok()?,
                hot_y: r.u32().ok()?,
                image: s.pointer.image + 1,
            };
            s.pointer_image = r.bytes().ok()?.to_vec();
            s.resources.clear();
            for _ in 0..r.u32().ok()?.min(MAX_RESOURCES as u32) {
                let id = r.u32().ok()?;
                let (format, width, height) = (r.u32().ok()?, r.u32().ok()?, r.u32().ok()?);
                let n = (r.u32().ok()? as usize).min(MAX_ENTRIES);
                let mut backing = Vec::with_capacity(n);
                for _ in 0..n {
                    backing.push((r.u64().ok()?, r.u32().ok()?));
                }
                s.resources.insert(
                    id,
                    Resource {
                        format,
                        width,
                        height,
                        backing,
                        pixels: None,
                    },
                );
            }
            s.scanout = (id != 0 && s.resources.contains_key(&id)).then_some((id, view));
            // The host looks at a woken screen for the first time: all of it is new. And if the
            // screen offered now is not the one the guest went to sleep with, the guest is told.
            s.seen = Seen::default();
            s.damage_all();
            if s.size.is_some() && s.size != Some(saved) {
                s.events |= EVENT_DISPLAY;
                s.config_irq = true;
            }
            Some(())
        };
        let _ = load();
    }
}

#[cfg(test)]
mod tests {
    use super::super::testmem::VecMem;
    use super::*;

    fn cmd(ty: u32, body: &[u32]) -> Vec<u8> {
        let mut b = vec![0u8; 24];
        b[0..4].copy_from_slice(&ty.to_le_bytes());
        for v in body {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    fn screen(mem: &VecMem, w: u32, h: u32) -> Display {
        screen_at(mem, w, h, 0x8000)
    }

    /// A screen whose first half of rows is at `first` and whose second half is at 0x1000.
    fn screen_at(mem: &VecMem, w: u32, h: u32, first: u64) -> Display {
        screen_in(mem, 2, w, h, first)
    }

    /// [`screen_at`] in a pixel format of the specification.
    fn screen_in(mem: &VecMem, format: u32, w: u32, h: u32, first: u64) -> Display {
        let d = Display::new(Some((w, h)));
        let mut s = d.0 .0.lock().unwrap();
        let run = |s: &mut Shared, b: Vec<u8>| Gpu::control(s, mem, &b).unwrap().0;
        assert_eq!(
            run(&mut s, cmd(CMD_RESOURCE_CREATE_2D, &[7, format, w, h])),
            RESP_OK_NODATA
        );
        // Two runs of pages, out of order in memory: the second half first.
        let half = w * h * 2;
        let mut attach = cmd(CMD_RESOURCE_ATTACH_BACKING, &[7, 2]);
        for (addr, len) in [(first, half), (0x1000u64, half)] {
            attach.extend_from_slice(&addr.to_le_bytes());
            attach.extend_from_slice(&len.to_le_bytes());
            attach.extend_from_slice(&0u32.to_le_bytes());
        }
        assert_eq!(run(&mut s, attach), RESP_OK_NODATA);
        assert_eq!(
            run(&mut s, cmd(CMD_SET_SCANOUT, &[0, 0, w, h, 0, 7])),
            RESP_OK_NODATA
        );
        drop(s);
        d
    }

    #[test]
    fn a_look_as_tiles_holds_the_same_pixels_padded_to_whole_tiles() {
        let mem = VecMem(Mutex::new(vec![0; 0x10000]));
        mem.write(0x1000 + (16 + 3) * 4, &[1, 2, 3, 4]).unwrap();
        let rects = screen(&mem, 16, 8).look(&mem, false);
        let d = screen(&mem, 16, 8);
        let mut out = vec![9; 5];
        let f = d.look_tiles(&mem, false, &mut out);
        assert_eq!((f.width, f.height), (16, 8));
        assert!(f.rects.is_empty() && f.pixels.is_empty());
        assert_eq!(out.len(), TILE_BYTES);
        let head: Vec<u32> = out[..16]
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(head, [0, 0, 16, 8]);
        let row = TILE as usize * BPP;
        for y in 0..8 {
            let at = 16 + y * row;
            let mut row_of = rects.pixels[y * 64..(y + 1) * 64].to_vec();
            row_of.iter_mut().skip(3).step_by(4).for_each(|b| *b = 255);
            assert_eq!(out[at..at + 64], row_of);
            assert!(out[at + 64..at + row].iter().all(|b| *b == 0));
        }
        assert!(out[16 + 8 * row..].iter().all(|b| *b == 0));
        // Nothing changed since: the buffer comes back empty, its room kept.
        let room = out.capacity();
        let _ = d.look_tiles(&mem, false, &mut out);
        assert!(out.is_empty() && out.capacity() == room);
    }

    #[test]
    fn a_tile_is_named_by_its_picture_and_not_by_its_place() {
        // Tiles as a look writes them: the same picture at two places, and an edge tile, 16 by 8,
        // with the same first pixels.
        let tile = |x: u32, y: u32, w: u32, h: u32| {
            let mut t = vec![0u8; TILE_BYTES];
            for (i, v) in [x, y, w, h].iter().enumerate() {
                t[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for py in 0..h as usize {
                for px in 0..w as usize {
                    let at = 16 + (py * TILE as usize + px) * BPP;
                    t[at..at + 4].copy_from_slice(&[px as u8, py as u8, 7, 255]);
                }
            }
            t
        };
        let mut all = [
            tile(0, 0, 64, 64),
            tile(640, 128, 64, 64),
            tile(0, 0, 16, 8),
        ]
        .concat();
        all.extend_from_slice(&[1, 2, 3]);
        let before = all.clone();
        let mut names = vec![[1u8; 32]; 9];
        name_tiles(&mut all, &mut names);
        assert_eq!(all, before, "naming changes nothing");
        assert_eq!(names.len(), 3, "the three whole tiles and not the rest");
        assert_eq!(names[0], names[1], "one picture, one name, wherever it is");
        assert_ne!(names[0], names[2]);
        // The name is the plain BLAKE3 of the pixels as they stand: a reader checks it so.
        for (t, name) in all.as_chunks::<TILE_BYTES>().0.iter().zip(&names) {
            assert_eq!(blake3::hash(&t[16..]).as_bytes(), name);
        }
        // Against a value worked out apart from this code: a black tile.
        let mut by_hand = vec![0u8; 16384];
        by_hand.iter_mut().skip(3).step_by(4).for_each(|b| *b = 255);
        let mut flat = tile(0, 0, 64, 64);
        flat[16..].copy_from_slice(&by_hand);
        name_tiles(&mut flat, &mut names);
        assert_eq!(names, [*blake3::hash(&by_hand).as_bytes()]);
    }

    /// A screen `w` by 8 in `format`, black and already shown. Its last pixel becomes `px` and
    /// everything is flushed: that pixel as it is sent, or `None` where nothing is.
    fn sent_when_the_last_pixel_becomes(w: u32, format: u32, px: [u8; 4]) -> Option<[u8; 4]> {
        let mem = VecMem(Mutex::new(vec![0; 0x10000]));
        let d = screen_in(&mem, format, w, 8, 0x8000);
        let (mut tiles, mut names) = (Vec::new(), Vec::new());
        let _ = d.look_tiles(&mem, false, &mut tiles);
        assert_eq!(tiles.len(), TILE_BYTES, "the first look shows it");
        // Row 7 is the fourth of the second run of pages.
        mem.write(0x1000 + u64::from(4 * w - 1) * 4, &px).unwrap();
        flush(&d, &mem, [0, 0, w, 8]);
        let _ = d.look_tiles(&mem, false, &mut tiles);
        name_tiles(&mut tiles, &mut names);
        assert_eq!(names.len(), tiles.len() / TILE_BYTES);
        let at = 16 + (7 * TILE + w - 1) as usize * BPP;
        tiles.get(at..at + BPP).map(|p| p.try_into().unwrap())
    }

    #[test]
    fn a_change_only_in_the_unseen_fourth_byte_sends_nothing() {
        assert_eq!(sent_when_the_last_pixel_becomes(16, 2, [0, 0, 0, 9]), None);
    }

    #[test]
    fn a_change_of_one_seen_byte_of_the_last_pixel_is_sent() {
        let sent = sent_when_the_last_pixel_becomes(16, 2, [0, 0, 9, 0]);
        assert_eq!(sent, Some([0, 0, 9, 255]));
    }

    #[test]
    fn a_change_only_in_an_unseen_first_byte_sends_nothing() {
        assert_eq!(sent_when_the_last_pixel_becomes(16, 4, [9, 0, 0, 0]), None);
    }

    #[test]
    fn a_fourth_byte_that_is_a_colour_is_sent_as_it_is() {
        let sent = sent_when_the_last_pixel_becomes(16, 4, [0, 0, 0, 9]);
        assert_eq!(sent, Some([255, 0, 0, 9]));
    }

    #[test]
    fn each_format_has_one_byte_nobody_sees() {
        for (formats, unseen) in [([1, 2, 67, 134], 3), ([3, 4, 68, 121], 0)] {
            for format in formats {
                // Rows are summed 16 bytes at a time: 15 pixels leave the last three over.
                for (w, byte) in [16, 15].iter().flat_map(|w| (0..BPP).map(move |b| (*w, b))) {
                    let mut px = [0; 4];
                    px[byte] = 9;
                    let sent = sent_when_the_last_pixel_becomes(w, format, px);
                    px[unseen] = 255;
                    let expected = (byte != unseen).then_some(px);
                    assert_eq!(sent, expected, "width {w}, format {format}, byte {byte}");
                }
            }
        }
    }

    #[test]
    fn a_look_returns_the_tiles_of_what_was_flushed() {
        let mem = VecMem(Mutex::new(vec![0; 0x10000]));
        let d = screen(&mem, 16, 8);
        // Setting the scanout shows the whole screen once.
        let f = d.look(&mem, false);
        assert_eq!((f.width, f.height, f.format), (16, 8, 2));
        assert_eq!(
            f.rects,
            vec![Rect {
                x: 0,
                y: 0,
                w: 16,
                h: 8
            }]
        );
        assert_eq!(f.pixels.len(), 16 * 8 * 4);
        assert!(
            d.look(&mem, false).rects.is_empty(),
            "nothing changed since"
        );

        // The guest paints pixel (3, 5): row 5 is in the second run (rows 4..8 at 0x1000).
        mem.write(0x1000 + (16 + 3) * 4, &[1, 2, 3, 4]).unwrap();
        // And already pixel (10, 1) of its next frame, not flushed yet (row 1, first run).
        mem.write(0x8000 + (16 + 10) * 4, &[5, 6, 7, 8]).unwrap();
        let mut s = d.0 .0.lock().unwrap();
        let flush = cmd(CMD_RESOURCE_FLUSH, &[2, 5, 4, 1, 7, 0]);
        assert_eq!(
            Gpu::control(&mut s, &mem, &flush).unwrap().0,
            RESP_OK_NODATA
        );
        drop(s);
        assert!(d.wait(Duration::ZERO));
        let f = d.look(&mem, false);
        // The tile comes back whole: with the pixel the guest drew beside what it flushed, which
        // its next flush would otherwise find already summed and never send.
        let tile = Rect {
            x: 0,
            y: 0,
            w: 16,
            h: 8,
        };
        assert_eq!(f.rects, vec![tile]);
        assert_eq!(&f.pixels[(5 * 16 + 3) * 4..][..4], &[1, 2, 3, 4]);
        assert_eq!(&f.pixels[(16 + 10) * 4..][..4], &[5, 6, 7, 8]);
        assert!(f.waited.is_some());
        assert_eq!(f.frames, 1);
    }

    fn flush(d: &Display, mem: &VecMem, r: [u32; 4]) {
        let mut s = d.0 .0.lock().unwrap();
        let b = cmd(CMD_RESOURCE_FLUSH, &[r[0], r[1], r[2], r[3], 7, 0]);
        assert_eq!(Gpu::control(&mut s, mem, &b).unwrap().0, RESP_OK_NODATA);
    }

    #[test]
    fn a_flush_of_everything_returns_only_the_tiles_that_changed() {
        // 200 by 150: four columns and three rows of tiles, the last of each cut short.
        let (w, h) = (200u32, 150u32);
        let mem = VecMem(Mutex::new(vec![0; 0x40000]));
        let d = screen_at(&mem, w, h, 0x20000);
        let half = u64::from(w * h * 2);
        // Row `y` of the screen in memory: the second half of the rows comes first.
        let px = |x: u32, y: u32| {
            let off = u64::from(y * w + x) * 4;
            if off < half {
                0x20000 + off
            } else {
                0x1000 + off - half
            }
        };
        let f = d.look(&mem, false);
        let all = Rect { x: 0, y: 0, w, h };
        assert_eq!(f.rects, vec![all], "the first look is one rectangle");
        assert_eq!(f.pixels.len(), (w * h * 4) as usize);

        // The guest flushes everything and changed nothing.
        flush(&d, &mem, [0, 0, w, h]);
        let f = d.look(&mem, false);
        assert!(f.rects.is_empty() && f.pixels.is_empty());
        assert!(f.waited.is_some(), "the frame is still reported");
        // The first look read the screen once, this one again; the guest flushed it once.
        let all_px = u64::from(w * h);
        assert_eq!(d.work(), (all_px, 2 * all_px));

        // One pixel in tile (1, 0), one in tile (3, 2): the bottom right, 8 by 22.
        mem.write(px(70, 3), &[9, 9, 9, 9]).unwrap();
        mem.write(px(199, 149), &[7, 7, 7, 7]).unwrap();
        flush(&d, &mem, [0, 0, w, h]);
        let f = d.look(&mem, false);
        let (a, b) = (
            Rect {
                x: 64,
                y: 0,
                w: 64,
                h: 64,
            },
            Rect {
                x: 192,
                y: 128,
                w: 8,
                h: 22,
            },
        );
        assert_eq!(f.rects, vec![a, b]);
        assert_eq!(f.pixels.len(), ((a.area() + b.area()) * 4) as usize);
        assert_eq!(&f.pixels[(3 * 64 + 6) * 4..][..4], &[9, 9, 9, 9]);
        assert_eq!(&f.pixels[f.pixels.len() - 4..], &[7, 7, 7, 7]);

        // A column of tiles that changed comes back as one rectangle.
        for y in [10, 80, 140] {
            mem.write(px(130, y), &[5, 5, 5, 5]).unwrap();
        }
        flush(&d, &mem, [0, 0, w, h]);
        let f = d.look(&mem, false);
        assert_eq!(
            f.rects,
            vec![Rect {
                x: 128,
                y: 0,
                w: 64,
                h
            }]
        );
        assert_eq!(&f.pixels[(80 * 64 + 2) * 4..][..4], &[5, 5, 5, 5]);

        // A whole look returns everything, and what it returned is then known.
        assert_eq!(d.look(&mem, true).rects, vec![all]);
        flush(&d, &mem, [0, 0, w, h]);
        assert!(d.look(&mem, false).rects.is_empty());
    }

    #[test]
    fn the_size_offered_is_one_the_guest_takes() {
        assert_eq!(offered(1627, 1217), (1624, 1217));
        assert_eq!(offered(1920, 1080), (1920, 1080));
        assert_eq!(offered(9000, 5000), (MAX_WIDTH, MAX_HEIGHT));
        assert_eq!(offered(3, 2), (8, 2));
        let d = Display::new(Some((1627, 1217)));
        assert_eq!(d.size(), Some((1624, 1217)));
        d.resize(1001, 700);
        assert_eq!(d.size(), Some((1000, 700)));
    }

    #[test]
    fn rows_of_different_widths_do_not_sum_alike() {
        let z = [0u8; 32];
        assert_ne!(
            sum([&z[..16]].into_iter(), None),
            sum([&z[..20]].into_iter(), None)
        );
        assert_ne!(
            sum([&z[..16], &z[..16]].into_iter(), None),
            sum([&z[..]].into_iter(), None)
        );
        let mut one = z;
        one[31] = 1;
        assert_ne!(
            sum([&z[..]].into_iter(), None),
            sum([&one[..]].into_iter(), None)
        );
    }

    #[test]
    fn what_breaks_a_bound_is_refused() {
        let mem = VecMem(Mutex::new(vec![0; 0x1000]));
        let d = Display::new(Some((1920, 1080)));
        let mut s = d.0 .0.lock().unwrap();
        let mut run = |b: Vec<u8>| Gpu::control(&mut s, &mem, &b).map(|a| a.0);
        let wide = cmd(CMD_RESOURCE_CREATE_2D, &[1, 2, MAX_WIDTH + 1, 8]);
        assert_eq!(run(wide), Some(RESP_ERR_INVALID_PARAMETER));
        assert_eq!(
            run(cmd(CMD_RESOURCE_CREATE_2D, &[1, 99, 8, 8])),
            Some(RESP_ERR_INVALID_PARAMETER)
        );
        assert_eq!(
            run(cmd(CMD_RESOURCE_CREATE_2D, &[1, 2, 8, 8])),
            Some(RESP_OK_NODATA)
        );
        // A scanout larger than its resource, another scanout, a missing resource.
        assert_eq!(
            run(cmd(CMD_SET_SCANOUT, &[0, 0, 9, 8, 0, 1])),
            Some(RESP_ERR_INVALID_PARAMETER)
        );
        assert_eq!(
            run(cmd(CMD_SET_SCANOUT, &[0, 0, 8, 8, 1, 1])),
            Some(RESP_ERR_INVALID_SCANOUT_ID)
        );
        assert_eq!(
            run(cmd(CMD_RESOURCE_FLUSH, &[0, 0, 8, 8, 5, 0])),
            Some(RESP_ERR_INVALID_RESOURCE_ID)
        );
        // A backing list longer than the command that carries it.
        assert_eq!(
            run(cmd(CMD_RESOURCE_ATTACH_BACKING, &[1, 4])),
            Some(RESP_ERR_INVALID_PARAMETER)
        );
        assert_eq!(run(cmd(0x0200, &[])), Some(RESP_ERR_UNSPEC));
        assert_eq!(run(vec![1, 2]), None, "a truncated command");
    }

    #[test]
    fn a_backing_outside_ram_shows_nothing() {
        let mem = VecMem(Mutex::new(vec![0; 0x1000]));
        let d = screen(&mem, 16, 8);
        let f = d.look(&mem, true);
        assert!(f.rects.is_empty() && f.pixels.is_empty());
    }

    #[test]
    fn the_screen_survives_a_sleep_and_a_new_size_is_announced() {
        let mem = VecMem(Mutex::new(vec![0; 0x10000]));
        let d = screen(&mem, 16, 8);
        let _ = d.look(&mem, false);
        let saved = Gpu::new(d).save();
        let woke = Display::new(Some((32, 16)));
        let mut g = Gpu::new(woke.clone());
        g.restore(&saved);
        assert!(g.config_changed(), "the guest is told the size changed");
        assert_eq!(g.config()[0], 1);
        g.config_write(4, &1u32.to_le_bytes());
        assert_eq!(g.config()[0], 0);
        let f = woke.look(&mem, false);
        assert_eq!(
            f.rects,
            vec![Rect {
                x: 0,
                y: 0,
                w: 16,
                h: 8
            }]
        );
    }

    #[test]
    fn many_small_rectangles_become_one() {
        let mut s = Shared {
            scanout: Some((
                1,
                Rect {
                    x: 0,
                    y: 0,
                    w: 100,
                    h: 100,
                },
            )),
            ..Shared::default()
        };
        for i in 0..=MAX_RECTS as u32 {
            s.add_damage(Rect {
                x: i * 2,
                y: i * 2,
                w: 1,
                h: 1,
            });
        }
        assert_eq!(s.damage.len(), 1);
        assert_eq!(s.damage[0].w, MAX_RECTS as u32 * 2 + 1);
        s.add_damage(Rect {
            x: 1,
            y: 1,
            w: 1,
            h: 1,
        });
        assert_eq!(s.damage.len(), 1, "inside what is already damaged");
    }
}
