//! The host renderer behind a 3D screen device (feature `gpu3d`, Linux hosts).
//!
//! A guest with a 3D virtio-gpu device sends drawing commands, not pixels. They are run on the
//! host's GPU by a renderer that already exists: virglrenderer, reached through `rutabaga_gfx`
//! as crosvm and libkrun reach it. It offers the guest *capsets*, one per way of drawing:
//! [`CAPSET_VIRGL2`] carries OpenGL (what a desktop's compositor uses) and [`CAPSET_VENUS`]
//! carries Vulkan. This module starts the renderer and says what it offers; the device that
//! carries a guest's commands to it is built on top.

use rutabaga_gfx::{Rutabaga, RutabagaBuilder, RutabagaComponentType, RutabagaFenceHandler};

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
        // Fences are completed on the device's queue; until the device carries commands there
        // are none to complete.
        let fences = RutabagaFenceHandler::new(|_| {});
        let rutabaga = RutabagaBuilder::new(mask, fences)
            .set_default_component(RutabagaComponentType::Rutabaga2D)
            .set_use_egl(true)
            .set_use_gles(false)
            .set_use_surfaceless(true)
            .set_use_render_server(ids.contains(&CAPSET_VENUS))
            .set_use_external_blob(true)
            .build()
            .map_err(|e| NoRenderer(e.to_string()))?;
        Ok(Self { rutabaga })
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
}

#[cfg(test)]
mod tests {
    use super::*;

    // One renderer a process: virglrenderer keeps its state in the process and cannot start
    // twice, so these run as one test.
    #[test]
    fn the_renderer_starts_and_offers_opengl_with_a_description_of_the_stated_length() {
        let r = Renderer::start(&[CAPSET_VIRGL2]).expect("a host OpenGL driver, software or not");
        let offered = r.capsets();
        println!("capsets {offered:?}");
        let gl = offered
            .iter()
            .find(|c| c.id == CAPSET_VIRGL2)
            .expect("OpenGL is offered");
        assert!(gl.size > 0);
        let text = r
            .capset(CAPSET_VIRGL2, gl.version)
            .expect("its description");
        assert_eq!(text.len(), gl.size as usize);
        assert!(
            r.capset(CAPSET_VENUS, 0).is_none(),
            "a capset not asked for is not described"
        );
    }
}
