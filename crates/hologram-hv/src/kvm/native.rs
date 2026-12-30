//! The machine as the desktop app holds it, on KVM.

/// The handle (see [`crate::native`]).
pub type NativeMachine = crate::native::NativeMachine<super::KvmMachine>;
