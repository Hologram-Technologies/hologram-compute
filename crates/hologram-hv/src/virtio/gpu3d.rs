//! The host renderer behind a 3D screen device (feature `gpu3d`, Linux hosts).
//!
//! A guest with a 3D virtio-gpu device sends drawing commands, not pixels. They are run on the
//! host's GPU by a renderer that already exists: virglrenderer, reached through `rutabaga_gfx`
//! as crosvm and libkrun reach it. It offers the guest *capsets*, one per way of drawing:
//! [`CAPSET_VIRGL2`] carries OpenGL (what a desktop's compositor uses) and [`CAPSET_VENUS`]
//! carries Vulkan. [`Renderer`] starts it and says what it offers; [`Gpu3d`] is the device that
//! carries a guest's commands to it.
//!
//! What the device does today: OpenGL only (no blob resources, so no Vulkan yet). What the
//! guest's own kernel puts on the screen as plain pixels (the console, the pointer) stays on the
//! software device's path, untouched. What the guest draws with the GPU is read back from the
//! renderer when the guest flushes it, and shown through the same looks as before. A fenced
//! command is answered when the renderer says the work is done, waited for in place. A machine
//! with this device does not sleep yet: the renderer's state is not saved.
//!
//! Not done, and why the feature is for its own test only. The renderer runs inside the
//! engine's own process, not in a confined process of its own. Its command path has a storm
//! test of malformed commands from fixed seeds and no coverage-guided fuzzer. The Windows
//! engine does not use the device. It has never run on a real GPU: every run so far drew with
//! the host's software drivers. The model's theorems (`hvGpu`, `hvGpuAdmit`) cover which
//! commands this device passes on; they say nothing about the renderer.

use std::collections::{BTreeMap, BTreeSet};
use std::io::IoSliceMut;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{channel, sync_channel, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rutabaga_gfx::{
    ResourceCreate3D, Rutabaga, RutabagaBuilder, RutabagaComponentType, RutabagaFence,
    RutabagaFenceHandler, RutabagaIovec, Transfer3D,
};

use super::{
    rect_at, u32_at, u64_at, Display, Gpu, Rect, Resource, Shared, BPP,
    CMD_RESOURCE_ATTACH_BACKING, CMD_RESOURCE_CREATE_2D, CMD_RESOURCE_DETACH_BACKING,
    CMD_RESOURCE_FLUSH, CMD_RESOURCE_UNREF, CMD_SET_SCANOUT, CMD_TRANSFER_TO_HOST_2D, FLAG_FENCE,
    MAX_CMD, MAX_ENTRIES, MAX_HEIGHT, MAX_WIDTH, RESP_ERR_INVALID_PARAMETER,
    RESP_ERR_INVALID_RESOURCE_ID, RESP_ERR_UNSPEC, RESP_OK_NODATA,
};
use crate::policy::{self, GpuCommand, GpuRefusal};
use crate::virtio::{Device, GuestMem, Queue, F_VERSION_1};

/// `VIRTIO_GPU_F_VIRGL`: the device runs 3D commands.
const F_VIRGL: u64 = 1 << 0;
const CMD_GET_CAPSET_INFO: u32 = 0x0108;
const CMD_GET_CAPSET: u32 = 0x0109;
const CMD_CTX_CREATE: u32 = 0x0200;
const CMD_CTX_DESTROY: u32 = 0x0201;
const CMD_CTX_ATTACH_RESOURCE: u32 = 0x0202;
const CMD_CTX_DETACH_RESOURCE: u32 = 0x0203;
const CMD_RESOURCE_CREATE_3D: u32 = 0x0204;
const CMD_TRANSFER_TO_HOST_3D: u32 = 0x0205;
const CMD_TRANSFER_FROM_HOST_3D: u32 = 0x0206;
const CMD_SUBMIT_3D: u32 = 0x0207;
const RESP_OK_CAPSET_INFO: u32 = 0x1102;
const RESP_OK_CAPSET: u32 = 0x1103;
const RESP_ERR_INVALID_CONTEXT_ID: u32 = 0x1204;
/// The longest a fenced command's answer waits for the renderer before it is given anyway.
const FENCE_LIMIT: Duration = Duration::from_millis(250);

/// The capset that carries OpenGL (virtio 1.2 §5.7.6.9, `VIRTIO_GPU_CAPSET_VIRGL2`).
pub const CAPSET_VIRGL2: u32 = 2;
/// The capset that carries Vulkan (`VIRTIO_GPU_CAPSET_VENUS`).
pub const CAPSET_VENUS: u32 = 4;

/// One way of drawing the renderer offers a guest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capset {
    /// Its number, as the guest's driver knows it.
    pub id: u32,
    /// The newest version of it the renderer speaks.
    pub version: u32,
    /// The length in bytes of its description, which the guest's driver reads whole.
    pub size: u32,
}

/// Why the renderer did not start.
#[derive(Debug)]
pub struct NoRenderer(pub String);

impl std::fmt::Display for NoRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the 3D renderer did not start: {}", self.0)
    }
}

impl std::error::Error for NoRenderer {}

/// A started renderer.
pub struct Renderer {
    rutabaga: Rutabaga,
    /// Fences the renderer has said are done, not yet looked at.
    done: Arc<Mutex<Vec<u64>>>,
}

impl Renderer {
    /// Start the renderer offering the capsets in `ids`, on the host's own GPU driver with no
    /// window (the frames are read back, never shown by the renderer itself).
    ///
    /// Vulkan runs in the renderer's own server process, which virglrenderer starts; OpenGL
    /// runs in this one.
    ///
    /// # Errors
    ///
    /// [`NoRenderer`] when the host has no usable driver or the library refuses: the caller
    /// then gives the guest the software screen, which needs none of this.
    pub fn start(ids: &[u32]) -> Result<Self, NoRenderer> {
        let mask = ids.iter().fold(0u64, |m, &id| m | (1 << id));
        let done = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&done);
        let fences = RutabagaFenceHandler::new(move |f: RutabagaFence| {
            if let Ok(mut d) = seen.lock() {
                d.push(f.fence_id);
            }
        });
        let rutabaga = RutabagaBuilder::new(mask, fences)
            .set_default_component(RutabagaComponentType::Rutabaga2D)
            .set_use_egl(true)
            .set_use_gles(false)
            .set_use_surfaceless(true)
            .set_use_render_server(ids.contains(&CAPSET_VENUS))
            .set_use_external_blob(true)
            .build()
            .map_err(|e| NoRenderer(e.to_string()))?;
        Ok(Self { rutabaga, done })
    }

    /// What the renderer offers, in the order the guest's driver will ask for it.
    #[must_use]
    pub fn capsets(&self) -> Vec<Capset> {
        (0..self.rutabaga.get_num_capsets())
            .filter_map(|i| self.rutabaga.get_capset_info(i).ok())
            .map(|(id, version, size)| Capset { id, version, size })
            .collect()
    }

    /// The description of capset `id` at `version`, as the guest's driver reads it. None for
    /// one that is not offered: the library itself answers for any number, so the check is here.
    #[must_use]
    pub fn capset(&self, id: u32, version: u32) -> Option<Vec<u8>> {
        if !self.capsets().iter().any(|c| c.id == id) {
            return None;
        }
        self.rutabaga.get_capset(id, version).ok()
    }

    /// Ask for fence `id` and wait until the renderer says the work before it is done, or
    /// [`FENCE_LIMIT`] has passed. Returns whether it was done.
    fn fence(&mut self, flags: u32, id: u64, ctx: u32, ring: u8) -> bool {
        let fence = RutabagaFence {
            flags,
            fence_id: id,
            ctx_id: ctx,
            ring_idx: ring,
        };
        if self.rutabaga.create_fence(fence).is_err() {
            return false;
        }
        let start = Instant::now();
        loop {
            self.rutabaga.event_poll();
            if let Ok(mut d) = self.done.lock() {
                if let Some(at) = d.iter().position(|&f| f == id) {
                    d.swap_remove(at);
                    return true;
                }
            }
            if start.elapsed() > FENCE_LIMIT {
                return false;
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

/// What the device remembers of a resource the renderer holds.
/// The most one resource may be across, and deep (layers times depth).
const MAX_SIDE: u32 = 16384;
const MAX_DEEP: u64 = 2048;
/// The most one resource, and all a guest's resources together, may ask of the host by this
/// device's own count (four bytes a sample, a third more for smaller levels). A count, not a
/// measure: what the renderer and the host's driver really take is theirs to know.
const MAX_RESOURCE_BYTES: u64 = 1 << 30;
const MAX_HELD_BYTES: u64 = 4 << 30;
const RESP_ERR_OUT_OF_MEMORY: u32 = 0x1201;

/// What a 3D resource of these sizes is counted as, or `None` past the bounds above.
fn counted(c: &ResourceCreate3D) -> Option<u64> {
    // Target 0 is a buffer (vertices, uniforms, uploads): its width is its length in bytes, not
    // a side, and a desktop makes them megabytes long.
    if c.target == 0 {
        let all = u64::from(c.width) * u64::from(c.height.max(1)) * u64::from(c.depth.max(1));
        return (all <= MAX_RESOURCE_BYTES).then_some(all);
    }
    let deep = u64::from(c.depth.max(1)) * u64::from(c.array_size.max(1));
    if c.width > MAX_SIDE || c.height > MAX_SIDE || deep > MAX_DEEP || c.nr_samples > 16 {
        return None;
    }
    let flat = u64::from(c.width) * u64::from(c.height) * 4 * u64::from(c.nr_samples.max(1));
    let all = flat.checked_mul(deep)?;
    let all = if c.last_level > 0 { all + all / 3 } else { all };
    (all <= MAX_RESOURCE_BYTES).then_some(all)
}

/// Whether `asked` more may be taken when `taken` already is and `limit` is the most.
fn room(taken: u64, asked: u64, limit: u64) -> bool {
    taken.checked_add(asked).is_some_and(|all| all <= limit)
}

/// What a guest's resources in the renderer are counted as now: the 3D ones it holds and the
/// plain pixel ones the renderer was also told of. Summed from what is held, so it falls when
/// a resource is given up.
fn taken_now(held: &BTreeMap<u32, Held>, twins: &BTreeSet<u32>, s: &Shared) -> u64 {
    let plain = twins.iter().filter_map(|id| s.resources.get(id));
    held.values().map(|h| h.bytes).sum::<u64>()
        + plain
            .map(|r| u64::from(r.width) * u64::from(r.height) * 4)
            .sum::<u64>()
}

struct Held {
    /// What it is counted as against [`MAX_HELD_BYTES`].
    bytes: u64,
    format: u32,
    width: u32,
    height: u32,
    /// The guest pages lent to the renderer: `(address, bytes)`.
    backing: Vec<(u64, u32)>,
    /// The device's count of drawing commands when the whole of this was last read back for
    /// the screen: while the count has not moved, the pixels the host holds are still it.
    fresh: Option<u64>,
}

/// One thread that runs what it is handed, one job at a time. The renderer's OpenGL context
/// belongs to the thread that made it, and a guest's commands arrive on whichever processor
/// thread the guest wrote from, so everything that touches the renderer is run here.
struct Worker {
    jobs: Option<Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

/// A job borrowed from its caller, who waits until `done` is sent.
struct Job {
    run: *mut (dyn FnMut() + Send),
    done: SyncSender<()>,
}

// SAFETY: `run` points at a `Send` closure on the caller's stack; the caller waits in `call`
// until the worker has run it, so it is used by one thread at a time and outlives its use.
#[allow(unsafe_code)]
unsafe impl Send for Job {}

impl Worker {
    #[allow(unsafe_code)]
    fn new() -> std::io::Result<Self> {
        let (jobs, taken) = channel::<Job>();
        let thread = std::thread::Builder::new()
            .name("hv-gpu".into())
            .spawn(move || {
                for job in taken {
                    // SAFETY: see `Job`; the caller is still waiting in `call`.
                    unsafe { (*job.run)() };
                    let _ = job.done.send(());
                }
            })?;
        Ok(Self {
            jobs: Some(jobs),
            thread: Some(thread),
        })
    }

    /// Run `f` on the worker's thread and wait for it. None when the thread is gone.
    #[allow(unsafe_code)]
    fn call<R: Send>(&self, f: impl FnOnce() -> R + Send) -> Option<R> {
        let (mut f, mut out) = (Some(f), None);
        let mut run = || {
            if let Some(f) = f.take() {
                out = Some(f());
            }
        };
        let borrowed: *mut (dyn FnMut() + Send + '_) = &mut run;
        // SAFETY: only the lifetime is forgotten. This call does not return before the worker
        // has run the closure and answered, or has gone (then the closure is no longer running:
        // `done` is dropped only after it returned or unwound).
        let run = unsafe {
            std::mem::transmute::<*mut (dyn FnMut() + Send + '_), *mut (dyn FnMut() + Send)>(
                borrowed,
            )
        };
        let (done, wait) = sync_channel(1);
        self.jobs.as_ref()?.send(Job { run, done }).ok()?;
        wait.recv().ok()?;
        out
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The 3D screen device: the software device's screen, pointer and looks, with the guest's
/// drawing commands run by the host's renderer.
pub struct Gpu3d {
    // Declared before the worker, and emptied on its thread in `drop`.
    inner: Option<Inner>,
    worker: Worker,
    host: Display,
    capsets: u32,
}

impl Gpu3d {
    /// Start the renderer offering the capsets in `ids`, and the device behind `host` that
    /// draws with it.
    ///
    /// # Errors
    ///
    /// [`NoRenderer`]: the caller then gives the guest the software device.
    pub fn start(host: Display, ids: &[u32]) -> Result<Self, NoRenderer> {
        let worker = Worker::new().map_err(|e| NoRenderer(e.to_string()))?;
        let screen = host.clone();
        let inner = worker
            .call(move || Renderer::start(ids).map(|r| Inner::new(screen, r)))
            .ok_or_else(|| NoRenderer("its thread ended".into()))??;
        let capsets = inner.capsets.len() as u32;
        Ok(Self {
            inner: Some(inner),
            worker,
            host,
            capsets,
        })
    }

    /// Run `f` with the device on the renderer's thread.
    fn on<R: Send>(&mut self, f: impl FnOnce(&mut Inner) -> R + Send) -> Option<R> {
        let inner = self.inner.as_mut()?;
        self.worker.call(move || f(inner))
    }
}

impl Drop for Gpu3d {
    fn drop(&mut self) {
        // The renderer is let go on the thread that holds its context.
        let inner = self.inner.take();
        self.worker.call(move || drop(inner));
    }
}

impl Device for Gpu3d {
    fn id(&self) -> u32 {
        16
    }
    fn features(&self) -> u64 {
        F_VERSION_1 | F_VIRGL
    }
    fn queues(&self) -> usize {
        2
    }
    fn config(&self) -> Vec<u8> {
        let mut c = Gpu::new(self.host.clone()).config();
        c[12..16].copy_from_slice(&self.capsets.to_le_bytes());
        c
    }
    fn config_write(&mut self, off: usize, data: &[u8]) {
        Gpu::new(self.host.clone()).config_write(off, data);
    }
    fn config_changed(&mut self) -> bool {
        Gpu::new(self.host.clone()).config_changed()
    }
    fn notify(&mut self, q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        self.on(move |d| d.notify(q, queues, mem)).unwrap_or(false)
    }
    fn later(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        self.on(Inner::reset);
    }
}

/// The device's state and the renderer, used only on the renderer's thread.
struct Inner {
    two: Gpu,
    renderer: Renderer,
    held: BTreeMap<u32, Held>,
    /// The plain pixel resources the renderer was also told of, so that a drawing command
    /// that names one finds it there. The software device still shows them and reads the
    /// pointer from them.
    twins: BTreeSet<u32>,
    /// The most a guest's resources may be counted as together: [`MAX_HELD_BYTES`].
    max_held: u64,
    contexts: BTreeSet<u32>,
    capsets: Vec<Capset>,
    /// How many commands that can change what a resource holds have been obeyed.
    drawn: u64,
    /// When the frame the guest is drawing sent its first control command.
    frame_began: Option<Instant>,
    /// When the last control command was taken up.
    last_command: Option<Instant>,
}

impl Inner {
    /// The device behind `host`, drawing with `renderer`.
    fn new(host: Display, renderer: Renderer) -> Self {
        let capsets = renderer.capsets();
        if let Ok(mut s) = host.0 .0.lock() {
            s.gpu = true;
        }
        Self {
            two: Gpu::new(host),
            renderer,
            held: BTreeMap::new(),
            twins: BTreeSet::new(),
            max_held: MAX_HELD_BYTES,
            contexts: BTreeSet::new(),
            capsets,
            drawn: 0,
            frame_began: None,
            last_command: None,
        }
    }

    /// Read the part `r` of resource `id` back from the renderer into its pixels on the host.
    fn read_back(&mut self, s: &mut Shared, id: u32, r: Rect) -> Option<()> {
        let res = s.resources.get_mut(&id)?;
        let r = r.clip(res.bounds())?;
        let (w, h) = (r.w as usize, r.h as usize);
        let mut part = vec![0u8; w * h * BPP];
        let began = Instant::now();
        self.renderer.rutabaga.force_ctx_0();
        self.renderer
            .rutabaga
            .transfer_read(
                0,
                id,
                Transfer3D::new_2d(r.x, r.y, r.w, r.h, 0),
                Some(IoSliceMut::new(&mut part)),
            )
            .ok()?;
        let took = began.elapsed().as_nanos() as u64;
        let pixels = res.pixels.as_mut()?;
        let stride = res.width as usize * BPP;
        for row in 0..h {
            let at = (r.y as usize + row) * stride + r.x as usize * BPP;
            pixels
                .get_mut(at..at + w * BPP)?
                .copy_from_slice(&part[row * w * BPP..(row + 1) * w * BPP]);
        }
        s.gpu_work.1 += took;
        s.gpu_work.2 += part.len() as u64;
        Some(())
    }

    /// Obey one control command; the answer's type and any data after its header.
    fn control(&mut self, s: &mut Shared, mem: &dyn GuestMem, b: &[u8]) -> Option<(u32, Vec<u8>)> {
        let ok = (RESP_OK_NODATA, Vec::new());
        let unspec = (RESP_ERR_UNSPEC, Vec::new());
        let bad_resource = (RESP_ERR_INVALID_RESOURCE_ID, Vec::new());
        let bad_parameter = (RESP_ERR_INVALID_PARAMETER, Vec::new());
        let (ty, ctx) = (u32_at(b, 0)?, u32_at(b, 16)?);
        // Whether a command is passed on is the model's decision (`hvGpuAdmit`), from what the
        // device knows: which contexts and resources the guest made, and how many.
        let (known, contexts, resources) = (
            self.contexts.contains(&ctx),
            self.contexts.len(),
            self.held.len(),
        );
        let refused = |command: GpuCommand, resource_known: bool| {
            let no = policy::gpu_admit(command, ctx, known, resource_known, contexts, resources);
            no.err().map(|why| {
                let ty = match why {
                    GpuRefusal::Context => RESP_ERR_INVALID_CONTEXT_ID,
                    GpuRefusal::Resource => RESP_ERR_INVALID_RESOURCE_ID,
                    GpuRefusal::Command => RESP_ERR_UNSPEC,
                };
                (ty, Vec::new())
            })
        };
        let done = |r: Result<(), rutabaga_gfx::RutabagaError>| match r {
            Ok(()) => (RESP_OK_NODATA, Vec::new()),
            Err(e) => {
                // Said a few times only: a guest can repeat a refused command without end.
                static SAID: AtomicU32 = AtomicU32::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                    eprintln!("hv: the renderer did not obey command {ty:#x}: {e:?}");
                }
                (RESP_ERR_UNSPEC, Vec::new())
            }
        };
        let rutabaga = &mut self.renderer.rutabaga;
        Some(match ty {
            CMD_GET_CAPSET_INFO => {
                let Some(c) = self.capsets.get(u32_at(b, 24)? as usize) else {
                    return Some(bad_parameter);
                };
                let mut d = vec![0u8; 16];
                d[0..4].copy_from_slice(&c.id.to_le_bytes());
                d[4..8].copy_from_slice(&c.version.to_le_bytes());
                d[8..12].copy_from_slice(&c.size.to_le_bytes());
                (RESP_OK_CAPSET_INFO, d)
            }
            CMD_GET_CAPSET => match self.renderer.capset(u32_at(b, 24)?, u32_at(b, 28)?) {
                Some(d) => (RESP_OK_CAPSET, d),
                None => bad_parameter,
            },
            CMD_CTX_CREATE => {
                if let Some(no) = refused(GpuCommand::ContextMake, false) {
                    return Some(no);
                }
                let (n, init) = (u32_at(b, 24)? as usize, u32_at(b, 28)?);
                let name = b
                    .get(32..32 + n.min(64))
                    .and_then(|n| std::str::from_utf8(n).ok());
                if rutabaga.create_context(ctx, init, name).is_err() {
                    return Some(unspec);
                }
                self.contexts.insert(ctx);
                ok
            }
            CMD_CTX_DESTROY => {
                if let Some(no) = refused(GpuCommand::ContextUse, false) {
                    return Some(no);
                }
                self.contexts.remove(&ctx);
                done(rutabaga.destroy_context(ctx))
            }
            CMD_CTX_ATTACH_RESOURCE | CMD_CTX_DETACH_RESOURCE => {
                let id = u32_at(b, 24)?;
                let held = self.held.contains_key(&id);
                // A plain pixel resource is the software device's. A guest's driver attaches
                // those to its contexts too: the renderer is told when it has the twin, and
                // when it has not there is nothing to do, and it is no error.
                let plain = !held && s.resources.contains_key(&id);
                if let Some(no) = refused(GpuCommand::ContextResource, held || plain) {
                    return Some(no);
                }
                if plain && !self.twins.contains(&id) {
                    return Some(ok);
                }
                done(if ty == CMD_CTX_ATTACH_RESOURCE {
                    rutabaga.context_attach_resource(ctx, id)
                } else {
                    rutabaga.context_detach_resource(ctx, id)
                })
            }
            CMD_RESOURCE_CREATE_3D => {
                let id = u32_at(b, 24)?;
                let c = ResourceCreate3D {
                    target: u32_at(b, 28)?,
                    format: u32_at(b, 32)?,
                    bind: u32_at(b, 36)?,
                    width: u32_at(b, 40)?,
                    height: u32_at(b, 44)?,
                    depth: u32_at(b, 48)?,
                    array_size: u32_at(b, 52)?,
                    last_level: u32_at(b, 56)?,
                    nr_samples: u32_at(b, 60)?,
                    flags: u32_at(b, 64)?,
                };
                // Resource 0 is "none" in the protocol; one number names one resource, plain
                // pixels or 3D.
                let taken = self.held.contains_key(&id) || s.resources.contains_key(&id);
                if id == 0 {
                    return Some(bad_resource);
                }
                if let Some(no) = refused(GpuCommand::ResourceMake, taken) {
                    return Some(no);
                }
                // What it may ask of the host is bounded before the renderer hears of it.
                let Some(bytes) = counted(&c) else {
                    // Said a few times only, as a refusal by the renderer is.
                    static SAID: AtomicU32 = AtomicU32::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                        eprintln!(
                            "hv: a 3D resource past the bounds was refused: target {}, {} by {} by {}, {} layers",
                            c.target, c.width, c.height, c.depth, c.array_size
                        );
                    }
                    return Some(bad_parameter);
                };
                if !room(taken_now(&self.held, &self.twins, s), bytes, self.max_held) {
                    static SAID: AtomicU32 = AtomicU32::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                        eprintln!("hv: a 3D resource of {bytes} bytes was refused: the guest's resources are at their bound");
                    }
                    return Some((RESP_ERR_OUT_OF_MEMORY, Vec::new()));
                }
                if rutabaga.resource_create_3d(id, c).is_err() {
                    return Some(unspec);
                }
                self.held.insert(
                    id,
                    Held {
                        bytes,
                        format: c.format,
                        width: c.width,
                        height: c.height,
                        backing: Vec::new(),
                        fresh: None,
                    },
                );
                ok
            }
            CMD_TRANSFER_TO_HOST_3D | CMD_TRANSFER_FROM_HOST_3D => {
                let id = u32_at(b, 56)?;
                let t = Transfer3D {
                    x: u32_at(b, 24)?,
                    y: u32_at(b, 28)?,
                    z: u32_at(b, 32)?,
                    w: u32_at(b, 36)?,
                    h: u32_at(b, 40)?,
                    d: u32_at(b, 44)?,
                    offset: u64_at(b, 48)?,
                    level: u32_at(b, 60)?,
                    stride: u32_at(b, 64)?,
                    layer_stride: u32_at(b, 68)?,
                };
                if let Some(no) = refused(GpuCommand::ResourceUse, self.held.contains_key(&id)) {
                    return Some(no);
                }
                let Some(held) = self.held.get(&id) else {
                    return Some(bad_resource);
                };
                if ty == CMD_TRANSFER_TO_HOST_3D {
                    self.drawn += 1;
                    done(rutabaga.transfer_write(ctx, id, t, None))
                } else {
                    let r = rutabaga.transfer_read(ctx, id, t, None);
                    // The renderer wrote into the guest's pages by their host address.
                    for &(addr, len) in &held.backing {
                        mem.wrote(addr, len as usize);
                    }
                    done(r)
                }
            }
            CMD_SUBMIT_3D => {
                if let Some(no) = refused(GpuCommand::ContextUse, false) {
                    return Some(no);
                }
                let n = u32_at(b, 24)? as usize;
                let mut commands = b.get(32..32 + n)?.to_vec();
                self.drawn += 1;
                done(rutabaga.submit_command(ctx, &mut commands, &[]))
            }
            // A plain pixel resource is made in the software device and, as other hosts of
            // this renderer do, in the renderer too: a guest's drawing commands may name it.
            CMD_RESOURCE_CREATE_2D => {
                let answer = Gpu::control(s, mem, b)?;
                let (id, format) = (u32_at(b, 24)?, u32_at(b, 28)?);
                let c = ResourceCreate3D {
                    target: 2,
                    format,
                    bind: 2,
                    width: u32_at(b, 32)?,
                    height: u32_at(b, 36)?,
                    depth: 1,
                    array_size: 1,
                    last_level: 0,
                    nr_samples: 0,
                    flags: 1,
                };
                // Past what the guest may take, it stays the software device's alone.
                let fits = counted(&c)
                    .is_some_and(|n| room(taken_now(&self.held, &self.twins, s), n, self.max_held));
                if answer.0 == RESP_OK_NODATA
                    && fits
                    && !self.held.contains_key(&id)
                    && rutabaga.resource_create_3d(id, c).is_ok()
                {
                    self.twins.insert(id);
                }
                answer
            }
            CMD_RESOURCE_ATTACH_BACKING if self.twins.contains(&u32_at(b, 24)?) => {
                let answer = Gpu::control(s, mem, b)?;
                let (id, n) = (u32_at(b, 24)?, u32_at(b, 28)? as usize);
                if answer.0 == RESP_OK_NODATA {
                    let mut vecs = Vec::with_capacity(n);
                    for i in 0..n {
                        let (addr, len) = (u64_at(b, 32 + 16 * i)?, u32_at(b, 40 + 16 * i)?);
                        if let Some(base) = mem.host(addr, len as usize) {
                            vecs.push(RutabagaIovec {
                                base: base.cast(),
                                len: len as usize,
                            });
                        }
                    }
                    // Lent whole or not at all: the renderer reads by offset into the list.
                    if vecs.len() == n {
                        let _ = rutabaga.attach_backing(id, vecs);
                    }
                }
                answer
            }
            CMD_RESOURCE_DETACH_BACKING if self.twins.contains(&u32_at(b, 24)?) => {
                let _ = rutabaga.detach_backing(u32_at(b, 24)?);
                Gpu::control(s, mem, b)?
            }
            CMD_RESOURCE_UNREF if self.twins.contains(&u32_at(b, 24)?) => {
                let id = u32_at(b, 24)?;
                self.twins.remove(&id);
                let _ = rutabaga.unref_resource(id);
                Gpu::control(s, mem, b)?
            }
            CMD_TRANSFER_TO_HOST_2D if self.twins.contains(&u32_at(b, 48)?) => {
                let (r, offset, id) = (rect_at(b, 24)?, u64_at(b, 40)?, u32_at(b, 48)?);
                self.drawn += 1;
                rutabaga.force_ctx_0();
                let _ = rutabaga.transfer_write(
                    0,
                    id,
                    Transfer3D::new_2d(r.x, r.y, r.w, r.h, offset),
                    None,
                );
                Gpu::control(s, mem, b)?
            }
            CMD_RESOURCE_ATTACH_BACKING if self.held.contains_key(&u32_at(b, 24)?) => {
                let (id, n) = (u32_at(b, 24)?, u32_at(b, 28)? as usize);
                if n > MAX_ENTRIES || b.len() < 32 + 16 * n {
                    return Some(bad_parameter);
                }
                let (mut backing, mut vecs) = (Vec::with_capacity(n), Vec::with_capacity(n));
                for i in 0..n {
                    let (addr, len) = (u64_at(b, 32 + 16 * i)?, u32_at(b, 40 + 16 * i)?);
                    // Only whole pieces of the guest's own RAM are lent.
                    let Some(base) = mem.host(addr, len as usize) else {
                        return Some(bad_parameter);
                    };
                    backing.push((addr, len));
                    vecs.push(RutabagaIovec {
                        base: base.cast(),
                        len: len as usize,
                    });
                }
                if rutabaga.attach_backing(id, vecs).is_err() {
                    return Some(unspec);
                }
                if let Some(h) = self.held.get_mut(&id) {
                    h.backing = backing;
                }
                ok
            }
            CMD_RESOURCE_DETACH_BACKING if self.held.contains_key(&u32_at(b, 24)?) => {
                let id = u32_at(b, 24)?;
                if let Some(h) = self.held.get_mut(&id) {
                    h.backing = Vec::new();
                }
                done(rutabaga.detach_backing(id))
            }
            CMD_RESOURCE_UNREF if self.held.contains_key(&u32_at(b, 24)?) => {
                let id = u32_at(b, 24)?;
                self.held.remove(&id);
                // If it was the screen, the software device forgets it there too.
                if s.resources.contains_key(&id) {
                    Gpu::control(s, mem, b);
                }
                done(rutabaga.unref_resource(id))
            }
            CMD_SET_SCANOUT if self.held.contains_key(&u32_at(b, 44)?) => {
                let id = u32_at(b, 44)?;
                let h = self.held.get(&id)?;
                let known = matches!(h.format, 1..=4 | 67 | 68 | 121 | 134);
                if !known || h.width > MAX_WIDTH || h.height > MAX_HEIGHT {
                    return Some(bad_parameter);
                }
                // The software device shows it as any resource, from pixels the host holds.
                s.resources.entry(id).or_insert_with(|| Resource {
                    format: h.format,
                    width: h.width,
                    height: h.height,
                    backing: Vec::new(),
                    pixels: Some(vec![0; h.width as usize * h.height as usize * BPP]),
                });
                let whole = s.resources.get(&id)?.bounds();
                let answer = Gpu::control(s, mem, b)?;
                if answer.0 == RESP_OK_NODATA && self.read_back(s, id, whole).is_some() {
                    let drawn = self.drawn;
                    if let Some(h) = self.held.get_mut(&id) {
                        h.fresh = Some(drawn);
                    }
                }
                answer
            }
            CMD_RESOURCE_FLUSH if self.held.contains_key(&u32_at(b, 40)?) => {
                let (r, id) = (rect_at(b, 24)?, u32_at(b, 40)?);
                let _ = rutabaga.resource_flush(id);
                if !s.resources.contains_key(&id) {
                    // Flushed, but not the screen: nothing to show.
                    return Some(ok);
                }
                // A guest that flips pages shows a resource and then flushes it: the whole of
                // it was read when it was shown, and is not read again unless it drew since.
                let fresh = self.held.get(&id).and_then(|h| h.fresh) == Some(self.drawn);
                if !fresh {
                    let _ = self.read_back(s, id, r);
                }
                Gpu::control(s, mem, b)?
            }
            // Everything else is the software device's: the screen's size, plain pixel
            // resources, the pointer.
            _ => Gpu::control(s, mem, b)?,
        })
    }
}

impl Inner {
    fn notify(&mut self, q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let Some(queue) = queues.get_mut(q) else {
            return false;
        };
        let host = self.two.host.clone();
        let mut used = false;
        while let Ok(Some(c)) = queue.pop(mem) {
            let req = c.read_all(mem, MAX_CMD).unwrap_or_default();
            // The screen is held only while one command is obeyed, so a look is never kept
            // waiting by a fence.
            let (n, shown) = {
                let Ok(mut s) = host.0 .0.lock() else {
                    return used;
                };
                let before = s.frames;
                let n = if q == 0 {
                    let began = Instant::now();
                    // A command a quarter of a second after the last begins a frame anew: one
                    // left unflushed before a pause must not lend the pause to the next frame.
                    let stale = self
                        .last_command
                        .is_some_and(|t| began.duration_since(t).as_millis() > 250);
                    if self.frame_began.is_none() || stale {
                        self.frame_began = Some(began);
                    }
                    self.last_command = Some(began);
                    s.gpu_work.5 += 1;
                    let (ty, data) = self
                        .control(&mut s, mem, &req)
                        .unwrap_or((RESP_ERR_INVALID_PARAMETER, Vec::new()));
                    s.gpu_work.3 += began.elapsed().as_nanos() as u64;
                    Some((ty, data))
                } else {
                    let _ = Gpu::cursor(&mut s, mem, &req);
                    None
                };
                (n, s.frames != before)
            };
            let n = match n {
                Some((ty, data)) => {
                    if let (Some(flags), Some(fence), Some(ctx)) =
                        (u32_at(&req, 4), u64_at(&req, 8), u32_at(&req, 16))
                    {
                        if flags & FLAG_FENCE != 0 {
                            let ring = req.get(20).copied().unwrap_or(0);
                            let began = Instant::now();
                            self.renderer.fence(flags, fence, ctx, ring);
                            if let Ok(mut s) = host.0 .0.lock() {
                                s.gpu_work.0 += began.elapsed().as_nanos() as u64;
                            }
                        }
                    }
                    Gpu::answer(&c, mem, &req, ty, &data)
                }
                None => 0,
            };
            let _ = queue.put(mem, c.head, n);
            used = true;
            if shown {
                // The frame is the guest's again: what it took from its first command to here.
                if let (Some(began), Ok(mut s)) = (self.frame_began.take(), host.0 .0.lock()) {
                    s.gpu_work.4 += began.elapsed().as_nanos() as u64;
                }
                host.0 .1.notify_all();
            }
        }
        used
    }
    fn reset(&mut self) {
        for &ctx in &self.contexts {
            let _ = self.renderer.rutabaga.destroy_context(ctx);
        }
        for &id in self.held.keys() {
            let _ = self.renderer.rutabaga.unref_resource(id);
        }
        for &id in &self.twins {
            let _ = self.renderer.rutabaga.unref_resource(id);
        }
        self.contexts.clear();
        self.held.clear();
        self.twins.clear();
        self.two.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::testmem::VecMem;

    fn cmd(ty: u32, ctx: u32, body: &[u32]) -> Vec<u8> {
        let mut b = vec![0u8; 24];
        b[0..4].copy_from_slice(&ty.to_le_bytes());
        b[16..20].copy_from_slice(&ctx.to_le_bytes());
        for w in body {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b
    }

    // One renderer a process: virglrenderer keeps its state in the process and cannot start
    // twice, so these run as one test.
    #[test]
    fn the_renderer_starts_and_a_guests_commands_draw_what_a_look_then_shows() {
        // The device, spoken to as a guest's driver speaks to it. The renderer is started and
        // used on the device's own thread, as it must be: a guest writes from any processor.
        let mem = VecMem(Mutex::new(vec![0; 0x10000]));
        let screen = Display::new(Some((64, 64)));
        let mut g = Gpu3d::start(screen.clone(), &[CAPSET_VIRGL2])
            .expect("a host OpenGL driver, software or not");
        let offered = g.on(|d| d.renderer.capsets()).expect("the thread");
        println!("capsets {offered:?}");
        let gl = offered
            .iter()
            .find(|c| c.id == CAPSET_VIRGL2)
            .expect("OpenGL is offered");
        assert!(gl.size > 0);
        let version = gl.version;
        let text = g
            .on(|d| d.renderer.capset(CAPSET_VIRGL2, version))
            .expect("the thread")
            .expect("its description");
        assert_eq!(text.len(), gl.size as usize);
        assert!(
            g.on(|d| d.renderer.capset(CAPSET_VENUS, 0))
                .expect("the thread")
                .is_none(),
            "a capset not asked for is not described"
        );

        assert_eq!(g.features() & F_VIRGL, F_VIRGL);
        assert_eq!(g.config()[12], offered.len() as u8);
        let say = |g: &mut Gpu3d, b: Vec<u8>| {
            g.on(|d| {
                let mut s = screen.0 .0.lock().unwrap();
                d.control(&mut s, &mem, &b)
            })
            .expect("the thread")
            .expect("a whole command")
        };
        let (ty, info) = say(&mut g, cmd(CMD_GET_CAPSET_INFO, 0, &[0]));
        assert_eq!(ty, RESP_OK_CAPSET_INFO);
        assert_eq!(u32_at(&info, 0), Some(offered[0].id));
        let (ty, got) = say(&mut g, cmd(CMD_GET_CAPSET, 0, &[CAPSET_VIRGL2, gl.version]));
        assert_eq!((ty, got.len()), (RESP_OK_CAPSET, gl.size as usize));

        // A context, and in it a 64 by 64 colour buffer (target 2 is a 2D texture, format 2 is
        // B8G8R8X8, bind 2 is a render target).
        let mut create = cmd(CMD_CTX_CREATE, 1, &[4, 0]);
        create.extend_from_slice(b"test");
        create.resize(24 + 8 + 64, 0);
        // Made from another thread than the one the device was started on, as a guest's
        // processor threads do: the renderer's context is current only on the device's own.
        let made = std::thread::scope(|t| {
            t.spawn(|| say(&mut g, create))
                .join()
                .expect("the other thread")
        });
        assert_eq!(made.0, RESP_OK_NODATA);
        let res = cmd(
            CMD_RESOURCE_CREATE_3D,
            1,
            &[7, 2, 2, 2, 64, 64, 1, 1, 0, 0, 0, 0],
        );
        assert_eq!(say(&mut g, res).0, RESP_OK_NODATA);
        assert_eq!(
            say(&mut g, cmd(CMD_CTX_ATTACH_RESOURCE, 1, &[7, 0])).0,
            RESP_OK_NODATA
        );
        assert_eq!(
            say(&mut g, cmd(CMD_SUBMIT_3D, 2, &[0, 0])).0,
            RESP_ERR_INVALID_CONTEXT_ID,
            "a context never made runs nothing"
        );

        // Three virgl commands: make a surface on the buffer, draw to it, clear it to red.
        let head = |command: u32, object: u32, len: u32| command | object << 8 | len << 16;
        let one = 1.0f32.to_bits();
        let virgl = [
            head(1, 8, 5), // create object: surface
            1,             // its handle
            7,             // the resource
            2,             // B8G8R8X8
            0,             // level
            0,             // first and last layer
            head(5, 0, 3), // set framebuffer state
            1,             // one colour buffer
            0,             // no depth
            1,             // the surface
            head(7, 0, 8), // clear
            4,             // colour buffer 0
            one,           // red
            0,
            0,
            one, // alpha
            0,   // depth (a double)
            0,
            0, // stencil
        ];
        let mut body = vec![(virgl.len() * 4) as u32, 0];
        body.extend_from_slice(&virgl);
        assert_eq!(say(&mut g, cmd(CMD_SUBMIT_3D, 1, &body)).0, RESP_OK_NODATA);
        assert!(
            g.on(|d| d.renderer.fence(FLAG_FENCE, 9, 0, 0))
                .expect("the thread"),
            "the work is done in time"
        );

        // The guest shows the buffer and flushes it; a look returns red.
        let shown = cmd(CMD_SET_SCANOUT, 0, &[0, 0, 64, 64, 0, 7]);
        assert_eq!(say(&mut g, shown).0, RESP_OK_NODATA);
        let flush = cmd(CMD_RESOURCE_FLUSH, 0, &[0, 0, 64, 64, 7, 0]);
        assert_eq!(say(&mut g, flush).0, RESP_OK_NODATA);
        let frame = screen.look(&mem, true);
        assert_eq!((frame.width, frame.height), (64, 64));
        let px = &frame.pixels[..4];
        println!("pixel {px:?}");
        assert_eq!(&px[..3], &[0, 0, 255], "blue 0, green 0, red 255");

        // Unreferenced, it is the screen no more.
        assert_eq!(
            say(&mut g, cmd(CMD_RESOURCE_UNREF, 0, &[7, 0])).0,
            RESP_OK_NODATA
        );
        assert!(screen.0 .0.lock().unwrap().scanout.is_none());
        // A storm: commands no driver would send, by the thousand, from fixed seeds so a
        // failure can be run again. What is asked of the device and the renderer is only
        // that they neither stop the process nor stop answering; what each command answers
        // is not judged. Sizes are kept small: nothing here bounds what a resource may ask
        // of the host's memory, and a runner that ran out would say nothing.
        let say_each = std::env::var_os("HV_GPU_STORM_SAY").is_some();
        let mut answers = BTreeMap::<u32, u32>::new();
        let mut short = 0u32;
        for seed in [
            0x9E37_79B9_7F4A_7C15u64,
            1,
            0xDEAD_BEEF,
            0x0123_4567_89AB_CDEF,
        ] {
            let mut x = seed;
            let mut next = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            for i in 0..5000u32 {
                let b = storm(&mut next);
                if say_each || i % 1000 == 0 {
                    eprintln!("storm seed {seed:#x} command {i}: {b:02x?}");
                }
                let answer = g
                    .on(|d| {
                        let mut s = screen.0 .0.lock().unwrap();
                        d.control(&mut s, &mem, &b)
                    })
                    .expect("the thread lives");
                match answer {
                    Some((ty, _)) => *answers.entry(ty).or_default() += 1,
                    None => short += 1,
                }
                if i % 200 == 199 {
                    g.on(|d| d.renderer.fence(FLAG_FENCE, u64::from(i), 0, 0))
                        .expect("the thread lives");
                    let _ = screen.look(&mem, true);
                }
                if i % 1700 == 1699 {
                    g.reset();
                }
            }
        }
        println!("storm answers {answers:x?}, cut short {short}");

        // What a guest's resources take together, with a small limit in place of the shipped
        // one: two 64 by 64 resources are counted as 16384 bytes each.
        g.reset();
        g.on(|d| d.max_held = 2 * 16384).expect("the thread");
        let make = |id: u32| {
            cmd(
                CMD_RESOURCE_CREATE_3D,
                0,
                &[id, 2, 2, 2, 64, 64, 1, 1, 0, 0, 0, 0],
            )
        };
        assert_eq!(say(&mut g, make(40)).0, RESP_OK_NODATA, "under the limit");
        assert_eq!(say(&mut g, make(41)).0, RESP_OK_NODATA, "exactly at it");
        assert_eq!(say(&mut g, make(42)).0, RESP_ERR_OUT_OF_MEMORY, "over");
        // A plain pixel resource is still made, in the software device alone.
        let plain = cmd(CMD_RESOURCE_CREATE_2D, 0, &[43, 2, 64, 64]);
        assert_eq!(say(&mut g, plain).0, RESP_OK_NODATA);
        assert!(!g.on(|d| d.twins.contains(&43)).expect("the thread"));
        // One given up makes room again: the count falls.
        assert_eq!(
            say(&mut g, cmd(CMD_RESOURCE_UNREF, 0, &[40, 0])).0,
            RESP_OK_NODATA
        );
        assert_eq!(say(&mut g, make(42)).0, RESP_OK_NODATA, "room again");
        assert_eq!(
            say(&mut g, make(40)).0,
            RESP_ERR_OUT_OF_MEMORY,
            "and full again"
        );
        g.on(|d| d.max_held = MAX_HELD_BYTES).expect("the thread");

        // A buffer megabytes long, as a desktop makes (target 0, format 64 is R8, bind 0x10 is a
        // vertex buffer), is within the bounds: the renderer hears of it and makes it.
        g.reset();
        let buffer = cmd(
            CMD_RESOURCE_CREATE_3D,
            0,
            &[50, 0, 64, 0x10, 8 << 20, 1, 1, 1, 0, 0, 0, 0],
        );
        assert_eq!(say(&mut g, buffer).0, RESP_OK_NODATA);

        // A resource past the bounds is refused before the renderer hears of it.
        g.reset();
        for sizes in [
            [MAX_SIDE + 1, 1, 1, 1],
            [1, 1, 4096, 1],
            [16384, 16384, 2, 1],
        ] {
            let [w, h, depth, layers] = sizes;
            let big = cmd(
                CMD_RESOURCE_CREATE_3D,
                0,
                &[30, 2, 2, 2, w, h, depth, layers, 0, 0, 0, 0],
            );
            assert_eq!(say(&mut g, big).0, RESP_ERR_INVALID_PARAMETER);
        }
        assert!(
            answers.get(&RESP_OK_NODATA).copied().unwrap_or(0) > 100,
            "the storm reached the device: some commands were obeyed"
        );

        // After it, reset as a guest's driver resets, the device draws as before.
        g.reset();
        let mut create = cmd(CMD_CTX_CREATE, 3, &[4, 0]);
        create.extend_from_slice(b"test");
        create.resize(24 + 8 + 64, 0);
        assert_eq!(say(&mut g, create).0, RESP_OK_NODATA);
        let res = cmd(
            CMD_RESOURCE_CREATE_3D,
            3,
            &[21, 2, 2, 2, 64, 64, 1, 1, 0, 0, 0, 0],
        );
        assert_eq!(say(&mut g, res).0, RESP_OK_NODATA);
        assert_eq!(
            say(&mut g, cmd(CMD_CTX_ATTACH_RESOURCE, 3, &[21, 0])).0,
            RESP_OK_NODATA
        );
        let green = [
            head(1, 8, 5),
            1,
            21,
            2,
            0,
            0,
            head(5, 0, 3),
            1,
            0,
            1,
            head(7, 0, 8),
            4,
            0,
            one, // green
            0,
            one,
            0,
            0,
            0,
        ];
        let mut body = vec![(green.len() * 4) as u32, 0];
        body.extend_from_slice(&green);
        assert_eq!(say(&mut g, cmd(CMD_SUBMIT_3D, 3, &body)).0, RESP_OK_NODATA);
        assert!(g
            .on(|d| d.renderer.fence(FLAG_FENCE, 10, 0, 0))
            .expect("the thread"));
        let shown = cmd(CMD_SET_SCANOUT, 0, &[0, 0, 64, 64, 0, 21]);
        assert_eq!(say(&mut g, shown).0, RESP_OK_NODATA);
        let flush = cmd(CMD_RESOURCE_FLUSH, 0, &[0, 0, 64, 64, 21, 0]);
        assert_eq!(say(&mut g, flush).0, RESP_OK_NODATA);
        let frame = screen.look(&mem, true);
        let px = &frame.pixels[..4];
        println!("pixel after the storm {px:?}");
        assert_eq!(&px[..3], &[0, 255, 0], "blue 0, green 255, red 0");
    }

    // The rule itself, with small numbers and no renderer.
    #[test]
    fn what_resources_take_together_is_a_sum_against_a_limit() {
        assert!(room(0, 10, 10), "exactly at the limit");
        assert!(room(4, 5, 10), "under");
        assert!(!room(4, 7, 10), "one over");
        assert!(
            !room(u64::MAX, 1, u64::MAX),
            "a sum past what a number holds"
        );
        let c = |width, height, depth, last_level| ResourceCreate3D {
            target: 2,
            format: 2,
            bind: 2,
            width,
            height,
            depth,
            array_size: 1,
            last_level,
            nr_samples: 0,
            flags: 0,
        };
        assert_eq!(counted(&c(64, 64, 1, 0)), Some(16384));
        assert_eq!(counted(&c(64, 64, 2, 0)), Some(32768));
        assert_eq!(counted(&c(60, 60, 1, 1)), Some(14400 + 4800));
        assert_eq!(
            counted(&c(16384, 16384, 1, 0)),
            Some(1 << 30),
            "exactly 1 GiB"
        );
        assert_eq!(counted(&c(16384, 16384, 2, 0)), None);
        assert_eq!(counted(&c(MAX_SIDE + 1, 1, 1, 0)), None);
        // A buffer is counted by its length, which is far past any side.
        let buffer = |width| ResourceCreate3D {
            target: 0,
            width,
            height: 1,
            ..c(1, 1, 1, 0)
        };
        assert_eq!(counted(&buffer(64 << 20)), Some(64 << 20));
        assert_eq!(counted(&buffer(1 << 30)), Some(1 << 30));
        assert_eq!(counted(&buffer((1 << 30) + 1)), None);
    }

    /// One command of the storm: a known type more often than not, with numbers that are
    /// mostly small (so they name things that exist) and sometimes anything at all.
    fn storm(next: &mut impl FnMut() -> u64) -> Vec<u8> {
        let mut r = |n: u64| (next() % n) as u32;
        // A number that names something, or now and then any number.
        let id = |r: &mut dyn FnMut(u64) -> u32| match r(20) {
            0 => r(u64::from(u32::MAX)),
            1 => 0,
            _ => 1 + r(12),
        };
        // A size: small, now and then nothing, large, or anything.
        let size = |r: &mut dyn FnMut(u64) -> u32| match r(100) {
            0 => r(u64::from(u32::MAX)),
            1 | 2 => 1 + r(4096),
            3..=6 => 0,
            _ => 1 + r(256),
        };
        let any = |r: &mut dyn FnMut(u64) -> u32| match r(4) {
            0 => r(u64::from(u32::MAX)),
            _ => r(16),
        };
        let format = |r: &mut dyn FnMut(u64) -> u32| match r(4) {
            0 => r(400),
            _ => [1, 2, 3, 4, 67, 68, 121, 134][r(8) as usize],
        };
        let ctx = match r(10) {
            0 => r(u64::from(u32::MAX)),
            _ => r(5),
        };
        let kind = r(22);
        let (ty, mut body): (u32, Vec<u32>) = match kind {
            0 => (CMD_CTX_CREATE, vec![r(80), [0, 0, 2, 4][r(4) as usize]]),
            1 => (CMD_CTX_DESTROY, vec![]),
            2 => (CMD_CTX_ATTACH_RESOURCE, vec![id(&mut r), 0]),
            3 => (CMD_CTX_DETACH_RESOURCE, vec![id(&mut r), 0]),
            4 | 5 => (
                CMD_RESOURCE_CREATE_3D,
                vec![
                    id(&mut r),
                    r(10),
                    format(&mut r),
                    1 << r(20),
                    size(&mut r),
                    size(&mut r),
                    1 + r(3) * r(2),
                    1 + r(3) * r(2),
                    r(4),
                    r(5),
                    r(4),
                    0,
                ],
            ),
            6 | 7 => {
                let ty = if kind == 6 {
                    CMD_TRANSFER_TO_HOST_3D
                } else {
                    CMD_TRANSFER_FROM_HOST_3D
                };
                let at = [any(&mut r), any(&mut r), any(&mut r)];
                let by = [size(&mut r), size(&mut r), r(3)];
                (
                    ty,
                    vec![
                        at[0],
                        at[1],
                        at[2],
                        by[0],
                        by[1],
                        by[2],
                        any(&mut r),
                        r(2) * any(&mut r),
                        id(&mut r),
                        r(4),
                        any(&mut r),
                        any(&mut r),
                    ],
                )
            }
            8..=11 => {
                // Drawing commands for the renderer's own reader: a head of command, object
                // and length, then words; the length is right more often than not.
                let mut words = Vec::new();
                for _ in 0..1 + r(6) {
                    let len = r(12);
                    words.push(r(64) | r(16) << 8 | len << 16);
                    let said = if r(8) == 0 { r(20) } else { len };
                    for _ in 0..said {
                        words.push(match r(3) {
                            0 => id(&mut r),
                            1 => any(&mut r),
                            _ => 1.0f32.to_bits(),
                        });
                    }
                }
                let n = if r(10) == 0 {
                    any(&mut r)
                } else {
                    (words.len() * 4) as u32
                };
                let mut body = vec![n, 0];
                body.extend_from_slice(&words);
                (CMD_SUBMIT_3D, body)
            }
            12 => (
                CMD_RESOURCE_CREATE_2D,
                vec![id(&mut r), format(&mut r), size(&mut r), size(&mut r)],
            ),
            13 => (CMD_RESOURCE_UNREF, vec![id(&mut r), 0]),
            14 => (
                CMD_SET_SCANOUT,
                vec![
                    any(&mut r),
                    any(&mut r),
                    size(&mut r),
                    size(&mut r),
                    r(2),
                    id(&mut r),
                ],
            ),
            15 => (
                CMD_RESOURCE_FLUSH,
                vec![
                    any(&mut r),
                    any(&mut r),
                    size(&mut r),
                    size(&mut r),
                    id(&mut r),
                    0,
                ],
            ),
            16 => (
                CMD_TRANSFER_TO_HOST_2D,
                vec![
                    any(&mut r),
                    any(&mut r),
                    size(&mut r),
                    size(&mut r),
                    any(&mut r),
                    0,
                    id(&mut r),
                    0,
                ],
            ),
            17 => {
                // Pieces of the test's memory, in it or not.
                let n = r(4);
                let mut body = vec![id(&mut r), if r(10) == 0 { any(&mut r) } else { n }];
                for _ in 0..n {
                    body.extend_from_slice(&[r(0x12000), r(2) * r(2), r(0x4000), 0]);
                }
                (CMD_RESOURCE_ATTACH_BACKING, body)
            }
            18 => (CMD_RESOURCE_DETACH_BACKING, vec![id(&mut r), 0]),
            19 => (
                [CMD_GET_CAPSET_INFO, CMD_GET_CAPSET, 0x0100][r(3) as usize],
                vec![any(&mut r), any(&mut r)],
            ),
            20 => (
                [0x0300, 0x0301][r(2) as usize],
                vec![
                    any(&mut r),
                    any(&mut r),
                    0,
                    0,
                    id(&mut r),
                    any(&mut r),
                    any(&mut r),
                    0,
                ],
            ),
            _ => {
                let n = r(24);
                (r(0x400), (0..n).map(|_| any(&mut r)).collect())
            }
        };
        if ty == CMD_CTX_CREATE {
            // The context's name: bytes, text or not.
            for _ in 0..16 {
                body.push(if r(2) == 0 { 0x7473_6574 } else { any(&mut r) });
            }
        }
        let mut b = cmd(ty, ctx, &body);
        if r(20) == 0 {
            // Cut short, as a driver gone wrong would.
            let keep = r(b.len() as u64 + 1) as usize;
            b.truncate(keep);
        }
        b
    }
}
