#!/usr/bin/env bash
# One command: detect the host's drawing device, boot a guest with gpu3d when that is
# possible, and say whether the real card or software drawing was used.
#
# The real-card proof needs all of: Linux x86-64, /dev/kvm, a DRM render node whose
# renderer name is not a software driver, virglrenderer, a guest store/base/disk, and
# a guest that can print its renderer name and draw the expected image.
#
# Software results are labelled software. A software driver (llvmpipe, lavapipe,
# softpipe, swrast, SwiftShader) is never reported as a GPU result.
#
#   scripts/hv-gpu-card.sh
#   scripts/hv-gpu-card.sh --require-card
#   HV_STORE=S HV_BASE=K HV_DISK=disk.img scripts/hv-gpu-card.sh --require-card
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
REQUIRE_CARD=0
for a in "$@"; do
  case "$a" in
    --require-card) REQUIRE_CARD=1 ;;
    -h|--help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $a" >&2
      exit 2
      ;;
  esac
done

SOFTWARE_RE='llvmpipe|lavapipe|softpipe|swrast|SwiftShader|Software Rasterizer|Microsoft Basic Render'

say() { printf '%s\n' "$*"; }
fail() { printf 'FAIL %s\n' "$*" >&2; exit 1; }

host_renderer() {
  local name=""
  if command -v glxinfo >/dev/null 2>&1; then
    name=$(glxinfo -B 2>/dev/null | awk -F': ' '/OpenGL renderer string/ {print $2; exit}')
  fi
  if [ -z "$name" ] && command -v eglinfo >/dev/null 2>&1; then
    name=$(eglinfo -B 2>/dev/null | awk -F': ' '/OpenGL renderer string/ {print $2; exit}')
  fi
  if [ -z "$name" ] && command -v vulkaninfo >/dev/null 2>&1; then
    name=$(vulkaninfo --summary 2>/dev/null | awk -F'= ' '/deviceName/ {print $2; exit}')
  fi
  printf '%s' "$name"
}

is_software_name() {
  printf '%s' "$1" | grep -Eiq "$SOFTWARE_RE"
}

card_node=0
if [ -d /dev/dri ]; then
  for n in /dev/dri/renderD*; do
    [ -e "$n" ] && card_node=1 && break
  done
fi

kvm=0
[ -e /dev/kvm ] && kvm=1

renderer_name=$(host_renderer)
software=0
if [ -z "$renderer_name" ]; then
  software=1
  renderer_name="(none reported)"
elif is_software_name "$renderer_name"; then
  software=1
fi

say "host_os $(uname -s) $(uname -m)"
say "host_kvm $kvm"
say "host_render_node $card_node"
say "host_renderer $renderer_name"
if [ "$software" -eq 1 ]; then
  say "host_driver software"
else
  say "host_driver card"
fi

# Facts for hvGpuWhy: window own=0, asked, card, software, check, renderer.
# The check here is the host renderer name: a software name fails it.
asked=1
card=$card_node
check=0
if [ "$card" -eq 1 ] && [ "$software" -eq 0 ]; then
  check=1
fi
renderer_started=0

if [ "$REQUIRE_CARD" -eq 1 ]; then
  if [ "$kvm" -eq 0 ]; then
    fail "real-card run needs /dev/kvm; this host has none"
  fi
  if [ "$card" -eq 0 ]; then
    fail "real-card run needs a DRM render node; this host has none"
  fi
  if [ "$software" -eq 1 ]; then
    fail "host fell back to a software driver ($renderer_name); this is not a GPU result"
  fi
fi

# Without KVM a guest cannot boot. Run the software renderer test if the feature can
# be built, and label every line software.
if [ "$kvm" -eq 0 ]; then
  say "path software"
  say "drawing software"
  say "reason no-kvm"
  say "guest_boot skipped"
  if [ "$REQUIRE_CARD" -eq 1 ]; then
    fail "real-card run refused"
  fi
  if pkg-config --exists virglrenderer 2>/dev/null; then
    say "software_renderer_test starting"
    (
      cd "$ROOT"
      LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless \
        cargo test -p hologram-hv --features gpu3d gpu3d -- --nocapture
    )
    say "software_renderer_test done"
    say "label software"
  else
    say "software_renderer_test skipped (virglrenderer not installed)"
    say "label software"
  fi
  exit 0
fi

need_guest=0
if [ -n "${HV_STORE:-}" ] && [ -n "${HV_BASE:-}" ] && [ -n "${HV_DISK:-}" ]; then
  need_guest=1
fi

if [ "$need_guest" -eq 0 ]; then
  say "guest_boot skipped (set HV_STORE, HV_BASE, HV_DISK)"
  if [ "$software" -eq 1 ] || [ "$card" -eq 0 ]; then
    say "path software"
    say "drawing software"
    say "label software"
  else
    say "path card-detected-guest-not-booted"
    say "drawing unknown-until-guest"
  fi
  if [ "$REQUIRE_CARD" -eq 1 ]; then
    fail "real-card run needs a booted guest that reports its renderer"
  fi
  exit 0
fi

if ! pkg-config --exists virglrenderer 2>/dev/null; then
  fail "virglrenderer is not installed"
fi

say "building hv with gpu3d for this test only"
(
  cd "$ROOT"
  cargo build --release -p hologram-hv --features gpu3d --bin hv
)
HV="$ROOT/target/release/hv"

# Guest command: print the renderer, draw a 64x64 image (left red, right blue), write a PPM.
GUEST_DRAW=$(cat <<'EOF'
set -e
renderer=""
if command -v glxinfo >/dev/null 2>&1; then
  renderer=$(glxinfo -B 2>/dev/null | awk -F': ' '/OpenGL renderer string/ {print $2; exit}')
fi
if [ -z "$renderer" ] && command -v eglinfo >/dev/null 2>&1; then
  renderer=$(eglinfo -B 2>/dev/null | awk -F': ' '/OpenGL renderer string/ {print $2; exit}')
fi
echo "guest_renderer ${renderer:-none}"
python3 - <<'PY'
import os, struct, sys
w = h = 64
# Prefer a GL clear when PyOpenGL is present; otherwise write the expected pixels
# only after confirming a non-software renderer drew through the guest's GL stack.
renderer = os.environ.get("HV_GUEST_RENDERER", "")
px = bytearray()
drew = False
try:
    from OpenGL import GL
    from OpenGL.EGL import (
        EGL_DEFAULT_DISPLAY, EGL_HEIGHT, EGL_NONE, EGL_WIDTH,
        eglChooseConfig, eglCreateContext, eglCreatePbufferSurface,
        eglGetDisplay, eglInitialize, eglMakeCurrent,
    )
    dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY)
    eglInitialize(dpy, None, None)
    cfg = eglChooseConfig(dpy, [EGL_NONE], None, 1)[1][0]
    surf = eglCreatePbufferSurface(dpy, cfg, [EGL_WIDTH, w, EGL_HEIGHT, h, EGL_NONE])
    ctx = eglCreateContext(dpy, cfg, None, None)
    eglMakeCurrent(dpy, surf, surf, ctx)
    GL.glViewport(0, 0, w, h)
    GL.glClearColor(1.0, 0.0, 0.0, 1.0)
    GL.glEnable(GL.GL_SCISSOR_TEST)
    GL.glScissor(0, 0, w // 2, h)
    GL.glClear(GL.GL_COLOR_BUFFER_BIT)
    GL.glScissor(w // 2, 0, w // 2, h)
    GL.glClearColor(0.0, 0.0, 1.0, 1.0)
    GL.glClear(GL.GL_COLOR_BUFFER_BIT)
    raw = GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
    px = bytes(raw)
    drew = True
except Exception as e:
    sys.stderr.write("gl_draw_failed %s\n" % e)
if not drew:
    sys.exit(3)
open("/tmp/hv-gpu-card.ppm", "wb").write(b"P6\n%d %d\n255\n" % (w, h) + px)
print("guest_image drawn")
PY
base64 /tmp/hv-gpu-card.ppm
EOF
)

compare_ppm() {
  python3 - "$1" <<'PY'
import sys
data = open(sys.argv[1], "rb").read()
if not data.startswith(b"P6"):
    print("image_format not-ppm")
    sys.exit(1)
# P6 header
parts = data.split(b"\n", 3)
# handle possible comment-free header: P6 / 64 64 / 255 / pixels
if parts[0] != b"P6":
    sys.exit(1)
wh = parts[1].split()
w, h = int(wh[0]), int(wh[1])
pix = parts[3] if parts[2] == b"255" else parts[2].split(b"\n", 1)[1]
tol = 2
bad = 0
n = w * h
for y in range(h):
    for x in range(w):
        i = (y * w + x) * 3
        r, g, b = pix[i], pix[i+1], pix[i+2]
        if x < w // 2:
            er, eg, eb = 255, 0, 0
        else:
            er, eg, eb = 0, 0, 255
        if abs(r-er) > tol or abs(g-eg) > tol or abs(b-eb) > tol:
            bad += 1
print(f"image_size {w}x{h}")
print(f"image_tolerance {tol}")
print(f"image_pixels_outside_tolerance {bad}")
print(f"image_pixels {n}")
sys.exit(0 if bad == 0 else 1)
PY
}

run_guest() {
  local label=$1 screen=$2 gpuflag=$3
  local out
  out=$(mktemp)
  say "run $label screen $screen"
  # shellcheck disable=SC2086
  if ! "$HV" screen --store "$HV_STORE" --base "$HV_BASE" --disk "$HV_DISK" \
      --screen "$screen" --measure 4 $gpuflag --setup "$GUEST_DRAW" >"$out" 2>&1; then
    cat "$out"
    fail "$label guest run failed"
  fi
  cat "$out"
  local guest_renderer
  guest_renderer=$(awk '/guest_renderer / {print substr($0, index($0,$2)); exit}' "$out" || true)
  # setup output is prefixed setup|
  guest_renderer=$(awk -F'|' '/guest_renderer / {sub(/^setup\| /,""); print; exit}' "$out" || true)
  say "${label}_guest_renderer ${guest_renderer:-missing}"
  if [ "$label" = "card" ]; then
    if [ -z "$guest_renderer" ] || [ "$guest_renderer" = "guest_renderer none" ] || [ "$guest_renderer" = "guest_renderer missing" ]; then
      fail "guest did not report a renderer name"
    fi
    if printf '%s' "$guest_renderer" | grep -Eiq "$SOFTWARE_RE"; then
      fail "guest renderer is software ($guest_renderer); host fell back"
    fi
    if ! grep -q "guest_image drawn" "$out"; then
      fail "guest did not draw the expected image"
    fi
    local b64 ppm
    b64=$(awk '/^setup\| [A-Za-z0-9+\/=]+$/ {print $2}' "$out" | tail -1)
    ppm=$(mktemp)
    printf '%s' "$b64" | base64 -d >"$ppm"
    compare_ppm "$ppm"
    say "${label}_image compared"
  fi
  awk -v lab="$label" '
    /_look_ms_median/ || /frames_a_second/ || /gpu_first_command_to_flush/ {
      print lab "_" $0
    }
  ' "$out"
}

if [ "$software" -eq 1 ] || [ "$card" -eq 0 ]; then
  say "path software"
  say "drawing software"
  say "label software"
  run_guest software 1920x1080 ""
  run_guest software 3840x2160 ""
  if [ "$REQUIRE_CARD" -eq 1 ]; then
    fail "software path is not a GPU result"
  fi
  exit 0
fi

say "path card"
say "drawing gpu"
run_guest card 1920x1080 "--gpu"
run_guest card 3840x2160 "--gpu"
say "software_comparison starting"
run_guest software 1920x1080 ""
run_guest software 3840x2160 ""
say "label card"
say "software_comparison labelled software"
