//! The face every backend shows: boot or wake, run, type, read the console, read and write
//! `/workspace`, sleep. Every call is first put to the model (`policy::allowed`), and every
//! state change goes through `policy::next`, so a backend cannot run a command on a machine that
//! is not awake or wake one that is.

use std::path::PathBuf;
use std::time::Duration;

use hologram_space::KappaLabel71;

pub use crate::agent_proto::Output;
use crate::policy::{self, Call, Event, State};

/// How to run a machine.
#[derive(Clone, Debug)]
pub struct Config {
    /// Guest RAM in MiB.
    pub mem_mib: u64,
    /// Virtual processors.
    pub vcpus: u32,
    /// The κ store directory (pieces, manifests).
    pub store: PathBuf,
    /// A scratch directory for the disk overlay.
    pub scratch: PathBuf,
    /// Names the guest may reach (and their subdomains); empty means no network at all.
    pub allow: Vec<String>,
    /// Copy the guest's console to standard error as it is written.
    pub echo_console: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mem_mib: 2048,
            vcpus: 4,
            store: PathBuf::from("hvstore"),
            scratch: std::env::temp_dir(),
            allow: Vec::new(),
            echo_console: false,
        }
    }
}

/// What a machine is booted from: every input is a κ in the store, except the published disk,
/// whose verified pieces are read in place from `disk_path`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Base {
    /// The kernel's ELF (unpacked once from the pinned `vmlinuz`).
    pub kernel: KappaLabel71,
    /// The initrd (agent and modules).
    pub initrd: KappaLabel71,
    /// The published disk.
    pub disk: KappaLabel71,
    /// Its 1 MiB piece table.
    pub disk_tree: KappaLabel71,
    /// Where the disk's bytes are on this computer.
    pub disk_path: PathBuf,
}

impl Base {
    /// The base as a small text record (itself stored as a κ).
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        format!(
            "hologram-hv base 1\nkernel {}\ninitrd {}\ndisk {}\ndisk_tree {}\ndisk_path {}\n",
            self.kernel.as_str(),
            self.initrd.as_str(),
            self.disk.as_str(),
            self.disk_tree.as_str(),
            self.disk_path.display()
        )
        .into_bytes()
    }

    /// The dual of [`Base::encode`].
    #[must_use]
    pub fn decode(b: &[u8]) -> Option<Self> {
        let t = std::str::from_utf8(b).ok()?;
        let mut lines = t.lines();
        if lines.next()? != "hologram-hv base 1" {
            return None;
        }
        let mut get = |k: &str| -> Option<String> {
            let l = lines.next()?;
            l.strip_prefix(k)?.strip_prefix(' ').map(str::to_string)
        };
        let label = |s: String| KappaLabel71::from_bytes(s.as_bytes()).ok();
        Some(Self {
            kernel: label(get("kernel")?)?,
            initrd: label(get("initrd")?)?,
            disk: label(get("disk")?)?,
            disk_tree: label(get("disk_tree")?)?,
            disk_path: PathBuf::from(get("disk_path")?),
        })
    }
}

/// A sleeping machine: its manifest's κ.
pub type Snapshot = KappaLabel71;

/// Measurements a backend reports (each `None` where it does not apply).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Pages named in the manifest.
    pub pages_named: u64,
    /// Pages hashed at this sleep (written since the last wake).
    pub pages_hashed: u64,
    /// Disk blocks hashed at this sleep.
    pub blocks_hashed: u64,
    /// Piece bytes written to the store at this sleep.
    pub bytes_written: u64,
    /// The manifest's own bytes.
    pub manifest_bytes: u64,
    /// Piece bytes read from the store since wake (pages and disk blocks).
    pub bytes_read: u64,
    /// Pages fetched on first touch since wake.
    pub pages_fetched: u64,
    /// Base disk bytes read (and verified) since boot or wake.
    pub base_bytes_read: u64,
}

/// Why a call failed.
#[derive(Debug)]
pub enum MachineError {
    /// The model refuses this call in this state.
    Refused(State, Call),
    /// The hypervisor is not available here.
    NoHypervisor(String),
    /// A boot input is wrong.
    Boot(String),
    /// The store failed or lacks a piece.
    Store(String),
    /// The hypervisor or the host failed.
    Host(String),
    /// The guest agent did not answer.
    Agent(String),
}

impl std::fmt::Display for MachineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for MachineError {}

/// The lifecycle, held to the model.
#[derive(Debug, Clone, Copy)]
pub struct Lifecycle(State);

impl Default for Lifecycle {
    fn default() -> Self {
        Self(State::Asleep)
    }
}

impl Lifecycle {
    /// The current state.
    #[must_use]
    pub fn state(self) -> State {
        self.0
    }
    /// Refuse `call` unless the model allows it now.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`].
    pub fn check(self, call: Call) -> Result<(), MachineError> {
        if policy::allowed(self.0, call) {
            Ok(())
        } else {
            Err(MachineError::Refused(self.0, call))
        }
    }
    /// Move by `event`, as the model says.
    pub fn on(&mut self, event: Event) {
        self.0 = policy::next(self.0, event);
    }
}

/// A running machine, whatever runs it.
pub trait Machine {
    /// Where it is in its lifecycle.
    fn state(&self) -> State;
    /// Run `cmd` in the guest through the agent.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`] unless awake; [`MachineError::Agent`] on no answer.
    fn run(&mut self, cmd: &str, timeout: Duration) -> Result<Output, MachineError>;
    /// Type into the serial console.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`] unless awake.
    fn type_input(&mut self, bytes: &[u8]) -> Result<(), MachineError>;
    /// The console's recent output.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`] unless waking or awake.
    fn console(&self) -> Result<Vec<u8>, MachineError>;
    /// A file of `/workspace`.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`] unless awake.
    fn read_file(&self, path: &str) -> Result<Option<Vec<u8>>, MachineError>;
    /// Write a file of `/workspace`.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`] unless awake.
    fn write_file(&mut self, path: &str, data: &[u8]) -> Result<(), MachineError>;
    /// Sleep: every page and block written since wake named, the manifest stored; returns its κ.
    ///
    /// # Errors
    ///
    /// [`MachineError::Refused`] unless awake; the store's error.
    fn sleep(&mut self) -> Result<(Snapshot, Stats), MachineError>;
    /// Power off, keeping nothing.
    fn stop(&mut self);
}
