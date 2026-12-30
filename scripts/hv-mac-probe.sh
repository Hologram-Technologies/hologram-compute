#!/bin/sh
# Print what this Mac runner allows: processor, kern.hv_support, and whether hv_vm_create works.
set -eu
echo "uname $(uname -s) $(uname -m) $(uname -r)"
echo "hw $(sysctl -n hw.model 2>/dev/null || true) ncpu $(sysctl -n hw.ncpu 2>/dev/null || true) mem $(sysctl -n hw.memsize 2>/dev/null || true)"
HV=$(sysctl -n kern.hv_support 2>/dev/null || echo missing)
echo "kern.hv_support $HV"
# A tiny C probe so the answer does not depend on the Rust backend compiling first.
TMP=$(mktemp -d)
cat > "$TMP/probe.c" <<'C'
#include <stdio.h>
#include <Hypervisor/Hypervisor.h>
int main(void) {
    hv_return_t r = hv_vm_create(NULL);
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
cc -o "$TMP/probe" "$TMP/probe.c" -framework Hypervisor
codesign --sign - --entitlements "$TMP/ent.plist" --force "$TMP/probe"
set +e
"$TMP/probe"
RC=$?
set -e
echo "probe_exit $RC"
if [ "$RC" -eq 0 ]; then
  echo "guest_start allowed"
else
  echo "guest_start refused"
fi
# The probe reports; it does not fail the job when the runner cannot nest.
exit 0
