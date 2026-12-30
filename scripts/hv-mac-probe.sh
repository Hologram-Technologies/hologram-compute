#!/bin/sh
# Print what this Mac runner allows: processor, kern.hv_support, and whether hv_vm_create works.
# Always exits 0: a refused guest is a reported fact, not a job failure.
set -eu
echo "uname $(uname -s) $(uname -m) $(uname -r)"
echo "hw $(sysctl -n hw.model 2>/dev/null || true) ncpu $(sysctl -n hw.ncpu 2>/dev/null || true) mem $(sysctl -n hw.memsize 2>/dev/null || true)"
HV=$(sysctl -n kern.hv_support 2>/dev/null || echo missing)
echo "kern.hv_support $HV"
TMP=$(mktemp -d)
# Intel and Apple silicon disagree on hv_vm_create's argument: flags vs config pointer.
cat > "$TMP/probe.c" <<'C'
#include <stdio.h>
#include <Hypervisor/Hypervisor.h>
int main(void) {
#if defined(__arm64__)
    hv_return_t r = hv_vm_create(NULL);
#else
    hv_return_t r = hv_vm_create(0);
#endif
    printf("hv_vm_create %d\n", (int)r);
    if (r == HV_SUCCESS) hv_vm_destroy();
    return r == HV_SUCCESS ? 0 : 2;
}
C
cat > "$TMP/ent.plist" <<'P'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>com.apple.security.hypervisor</key><true/></dict></plist>
P
set +e
cc -o "$TMP/probe" "$TMP/probe.c" -framework Hypervisor
CC=$?
if [ "$CC" -ne 0 ]; then
  echo "probe_compile failed"
  echo "guest_start refused"
  exit 0
fi
codesign --sign - --entitlements "$TMP/ent.plist" --force "$TMP/probe"
"$TMP/probe"
RC=$?
set -e
echo "probe_exit $RC"
if [ "$RC" -eq 0 ]; then
  echo "guest_start allowed"
else
  echo "guest_start refused"
fi
exit 0
