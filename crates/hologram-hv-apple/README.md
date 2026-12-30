# hologram-hv-apple

The Hypervisor.framework calls `hologram-hv` makes on Apple silicon. They live here so the Windows-call scan of `hologram-hv` stays a scan of Windows calls.

Every call is `unsafe` at the boundary. The wrappers are the only users, and each states what it relies on.
