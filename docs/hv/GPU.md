# The guest's drawing device

What exists today, by host. The 3D device (`gpu3d`) is off by default. `scripts/gpu3d-off.py` fails CI if any other build turns it on. The desktop app pins hologram-compute at `3fcff6f9df6cba3933bd4bb08609324bd7cda7f1` and does not enable `gpu3d`.

## Linux

- Software screen: `virtio/gpu.rs`. The guest draws in software and sends pixels. This is what every shipped build uses.
- 3D screen, feature `gpu3d`, Linux x86-64 only: `virtio/gpu3d.rs`. Guest OpenGL commands go to virglrenderer through `rutabaga_gfx`. Venus (Vulkan) is named and not offered: the device starts with the virgl2 capset only, and blob resources are not built.
- KVM (`kvm/mod.rs`) starts the 3D device only when the feature is on, the caller set `Config::gpu`, and `hvGpu` agrees. `hv --gpu` is the command-line form of that flag.
- `.github/workflows/hv-gpu.yml` builds the feature and runs its tests on a hosted runner. That runner has no graphics card; the host drivers are Mesa's software ones. The workflow says so.
- Choice, once this change is in: detect the render node and the host renderer name; use the card only when `hvGpuWhy` says so; otherwise keep software drawing; print which one is in use and, on a fallback, the named reason.

## Windows

- WHP (`whp/mod.rs`) always attaches the software `Gpu` device. There is no `gpu3d` path, no virglrenderer, and no `--gpu`.
- The desktop app on Windows therefore also draws in software.

## Mac

- `vz.rs` builds a Virtualization.framework machine with disk, console, vsock and a shared folder. It attaches no virtio-gpu device of this crate, 2D or 3D.
- The desktop app comment says macOS has no engine yet.

## The proof command

```sh
scripts/hv-gpu-card.sh
scripts/hv-gpu-card.sh --require-card
HV_STORE=S HV_BASE=K HV_DISK=disk.img scripts/hv-gpu-card.sh --require-card
```

`--require-card` fails loudly if `/dev/kvm` is missing, if there is no DRM render node, or if the host or guest renderer name is a software driver (`llvmpipe`, `lavapipe`, `softpipe`, `swrast`, SwiftShader). A guest run prints the renderer name inside the guest, compares a drawn 64×64 image (left red, right blue) with a per-channel tolerance of 2, records frame times at 1920×1080 and 3840×2160, and repeats the same sizes with software drawing for comparison.

A run without a real card is labelled `software`. Those figures are not GPU figures.

## The choice rule

`hvGpuWhy` in `Policy.lex.tex`, proved in `PolicyProofs.lex.tex`, projected by `lexlean production build`. It uses the card only when the window is Hologram's own, the caller asked, a card was detected, the driver is not software, the real check passed, and the renderer started. Any other case falls back to software drawing and names the first failing fact: window, not asked, no card, software driver, check failed, renderer did not start.
