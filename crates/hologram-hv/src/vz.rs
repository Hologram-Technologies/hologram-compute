//! The macOS backend: Apple's Virtualization framework (`objc2-virtualization`).
//!
//! The framework brings its own devices, so this backend is a configuration: the kernel and
//! initrd (as files materialised from their κ pieces), the root disk, a virtio console, a vsock
//! device for the agent, and `/workspace` as a virtio-fs share of one directory (the only host
//! directory the guest sees). [`configure`] builds and validates it. Starting it needs the
//! framework's dispatch queue and the app's `com.apple.security.virtualization` entitlement,
//! which the Tauri plugin provides; memory snapshots there use `saveMachineStateTo` (macOS 14),
//! which writes one file rather than κ pages, so lazy wake is Linux-only for now.
#![allow(unsafe_code)]

use std::path::Path;

use objc2::rc::Retained;
use objc2::AllocAnyThread;
use objc2_foundation::{NSArray, NSFileHandle, NSString, NSURL};
use objc2_virtualization::{
    VZDiskImageStorageDeviceAttachment, VZFileHandleSerialPortAttachment, VZLinuxBootLoader,
    VZSharedDirectory, VZSingleDirectoryShare, VZVirtioBlockDeviceConfiguration,
    VZVirtioConsoleDeviceSerialPortConfiguration, VZVirtioFileSystemDeviceConfiguration,
    VZVirtioSocketDeviceConfiguration, VZVirtualMachineConfiguration,
};

use crate::machine::MachineError;

fn url(p: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()))
}

/// Build and validate a machine configuration.
///
/// # Errors
///
/// [`MachineError::Boot`] with the framework's reason.
pub fn configure(
    kernel: &Path,
    initrd: &Path,
    disk: &Path,
    workspace: &Path,
    cmdline: &str,
    vcpus: usize,
    mem_bytes: u64,
) -> Result<Retained<VZVirtualMachineConfiguration>, MachineError> {
    let err = |e: Retained<objc2_foundation::NSError>| {
        MachineError::Boot(e.localizedDescription().to_string())
    };
    // SAFETY: plain framework calls on objects created here; none is shared across threads.
    unsafe {
        let boot = VZLinuxBootLoader::initWithKernelURL(VZLinuxBootLoader::alloc(), &url(kernel));
        boot.setInitialRamdiskURL(Some(&url(initrd)));
        boot.setCommandLine(&NSString::from_str(cmdline));

        let attachment = VZDiskImageStorageDeviceAttachment::initWithURL_readOnly_error(
            VZDiskImageStorageDeviceAttachment::alloc(),
            &url(disk),
            false,
        )
        .map_err(err)?;
        let blk = VZVirtioBlockDeviceConfiguration::initWithAttachment(
            VZVirtioBlockDeviceConfiguration::alloc(),
            &attachment,
        );

        let console = VZVirtioConsoleDeviceSerialPortConfiguration::new();
        let out = NSFileHandle::fileHandleWithStandardError();
        let serial =
            VZFileHandleSerialPortAttachment::initWithFileHandleForReading_fileHandleForWriting(
                VZFileHandleSerialPortAttachment::alloc(),
                None,
                Some(&out),
            );
        console.setAttachment(Some(&serial));

        let vsock = VZVirtioSocketDeviceConfiguration::new();

        let shared = VZSharedDirectory::initWithURL_readOnly(
            VZSharedDirectory::alloc(),
            &url(workspace),
            false,
        );
        let share =
            VZSingleDirectoryShare::initWithDirectory(VZSingleDirectoryShare::alloc(), &shared);
        let fs = VZVirtioFileSystemDeviceConfiguration::initWithTag(
            VZVirtioFileSystemDeviceConfiguration::alloc(),
            &NSString::from_str("workspace"),
        );
        fs.setShare(Some(&share));

        let c = VZVirtualMachineConfiguration::new();
        c.setBootLoader(Some(&boot));
        c.setCPUCount(vcpus);
        c.setMemorySize(mem_bytes);
        c.setStorageDevices(&NSArray::from_retained_slice(&[Retained::into_super(blk)]));
        c.setSerialPorts(&NSArray::from_retained_slice(&[Retained::into_super(
            console,
        )]));
        c.setSocketDevices(&NSArray::from_retained_slice(&[Retained::into_super(
            vsock,
        )]));
        c.setDirectorySharingDevices(&NSArray::from_retained_slice(&[Retained::into_super(fs)]));
        c.validateWithError().map_err(err)?;
        Ok(c)
    }
}
