//! virtio-9p (device 9): `/workspace`, served by the tab emulator's own 9P2000.L server.
//!
//! The workspace is a tree in the monitor's memory, never a host directory: the guest can reach
//! no host file at all. It is saved whole at sleep in the emulator's own snapshot encoding, so a
//! workspace written natively reads the same in the tab. The host reads and writes it through
//! [`Workspace`].

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use hologram_emulator::emulator::ninep::{self, Fs9p};

use super::{Device, GuestMem, Queue, F_VERSION_1};

/// The largest T-message taken from the guest.
const MAX_MSG: usize = 1 << 20;
const F_MOUNT_TAG: u64 = 1;

/// The workspace, shared between the device and the host.
pub type Workspace = Arc<Mutex<Fs9p>>;

/// The 9P device.
pub struct P9 {
    fs: Workspace,
    fids: BTreeMap<u32, u64>,
}

impl P9 {
    /// A device serving `fs`.
    #[must_use]
    pub fn new(fs: Workspace) -> Self {
        Self {
            fs,
            fids: BTreeMap::new(),
        }
    }
}

impl Device for P9 {
    fn id(&self) -> u32 {
        9
    }
    fn features(&self) -> u64 {
        F_VERSION_1 | F_MOUNT_TAG
    }
    fn queues(&self) -> usize {
        1
    }
    fn config(&self) -> Vec<u8> {
        let tag = hologram_emulator::emulator::WORKSPACE_TAG.as_bytes();
        let mut c = (tag.len() as u16).to_le_bytes().to_vec();
        c.extend_from_slice(tag);
        c
    }
    fn notify(&mut self, _q: usize, queues: &mut [Queue], mem: &dyn GuestMem) -> bool {
        let mut used = false;
        while let Ok(Some(c)) = queues[0].pop(mem) {
            let reply = match (c.read_all(mem, MAX_MSG), self.fs.lock()) {
                (Ok(msg), Ok(mut fs)) => ninep::handle(&mut fs, &mut self.fids, &msg),
                _ => Vec::new(),
            };
            let n = c.write_at(mem, 0, &reply).unwrap_or(0);
            let _ = queues[0].put(mem, c.head, n as u32);
            used = true;
        }
        used
    }
    fn reset(&mut self) {
        self.fids.clear();
    }
    fn save(&self) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend_from_slice(&(self.fids.len() as u32).to_le_bytes());
        for (f, i) in &self.fids {
            o.extend_from_slice(&f.to_le_bytes());
            o.extend_from_slice(&i.to_le_bytes());
        }
        if let Ok(fs) = self.fs.lock() {
            fs.snapshot_into(&mut o);
        }
        o
    }
    fn restore(&mut self, state: &[u8]) {
        let mut r = crate::kappa::Reader::new(state);
        let Ok(n) = r.u32() else { return };
        self.fids.clear();
        for _ in 0..n {
            let (Ok(f), Ok(i)) = (r.u32(), r.u64()) else {
                return;
            };
            self.fids.insert(f, i);
        }
        let rest = r.take(state.len() - 4 - 12 * n as usize).unwrap_or(&[]);
        if let (Some(fs), Ok(mut cur)) = (ninep::from_snapshot(rest), self.fs.lock()) {
            *cur = fs;
        }
    }
}
