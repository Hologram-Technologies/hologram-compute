#!/usr/bin/env bash
#
# Build the holospaces egress extension into the **upload zip** for the Chrome
# Developer Console. The artifact contains ONLY the files Chrome loads at runtime
# — the page-side connector, the test, the build tooling, and the docs are NOT in
# it — so the package is exactly what the store expects, minimal and reviewable.
#
# Output: spaces/holospaces-browser/extension/dist/holospaces-egress-extension-v<ver>.zip
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/spaces/holospaces-browser/extension"
DIST="$EXT/dist"

# The runtime files Chrome loads — and ONLY these.
RUNTIME=(manifest.json background.js content.js hands.js icons/icon16.png icons/icon48.png icons/icon128.png)

# Validate the manifest (MV3, minimal, referenced files declared) and read the version.
VERSION=$(python3 - "$EXT/manifest.json" "$EXT" <<'PY'
import json, os, re, sys
m = json.load(open(sys.argv[1]))
ext = sys.argv[2]
assert m["manifest_version"] == 3, "must be Manifest V3"
assert m["background"]["service_worker"] == "background.js", "service worker must be background.js"
assert set(m["icons"].keys()) == {"16", "48", "128"}, "icons 16/48/128 required"
# The router's content role (CORS-free fetch of registry layers) needs host
# access; the egress role needs none; the live view needs declarativeNetRequest
# (one session rule, for frames Hologram opens). Nothing else: never
# tabs/storage/scripting/webRequest.
assert m.get("permissions", []) == ["declarativeNetRequest"], \
    f"permissions must be exactly declarativeNetRequest (the live view): {m.get('permissions')}"
# The hands script runs in every frame by design and gates itself on its parent's origin (hands.js); it is the
# one content script on <all_urls>, and the only entry allowed there.
scripts = m.get("content_scripts", [])
hands = [cs for cs in scripts if cs["matches"] == ["<all_urls>"]]
assert len(hands) == 1 and hands[0]["js"] == ["hands.js"] and hands[0].get("all_frames") is True, \
    f"the one <all_urls> content script is hands.js in all frames: {hands}"
# Only https origins ship; local development origins (localhost, 127.0.0.1) belong in an unpacked dev copy.
origins = m["externally_connectable"]["matches"] + [p for cs in scripts if cs not in hands for p in cs["matches"]]
assert all(o.startswith("https://") and "localhost" not in o and "127.0.0.1" not in o for o in origins), \
    f"only public https origins ship: {origins}"
# The same rule for the Hologram origins named in code: the live view's initiator hosts (background.js) and the
# parents the hands answer (hands.js).
for name, var in (("background.js", "HOLOGRAM_HOSTS"), ("hands.js", "HOLOGRAM")):
    found = re.search(r"const " + var + r" = \[([^\]]*)\]", open(os.path.join(ext, name), encoding="utf-8").read())
    assert found, f"{name}: no {var} list"
    listed = re.findall(r'"([^"]*)"', found.group(1))
    assert listed and not any("localhost" in o or "127.0.0.1" in o or o.startswith("http://") for o in listed), \
        f"{name}: {var} ships public Hologram origins only: {listed}"
assert len(m.get("name", "")) <= 75 and len(m.get("description", "")) <= 132, "store name/description limits"
print(m["version"])
PY
)

# Every runtime file must exist (icons are committed source assets).
for f in "${RUNTIME[@]}"; do
    [ -f "$EXT/$f" ] || { echo "build-extension: missing runtime file $f" >&2; exit 1; }
done

mkdir -p "$DIST"
ZIP="$DIST/holospaces-egress-extension-v$VERSION.zip"
rm -f "$ZIP"
# -X strips extra file attributes for a reproducible, lean archive.
( cd "$EXT" && zip -q -X "$ZIP" "${RUNTIME[@]}" )

# Validate the artifact: it must contain EXACTLY the runtime files — no dev,
# test, page, or build files leaked in.
CONTENTS=$(unzip -Z1 "$ZIP" | sort | tr '\n' ' ')
EXPECTED=$(printf '%s\n' "${RUNTIME[@]}" | sort | tr '\n' ' ')
if [ "$CONTENTS" != "$EXPECTED" ]; then
    echo "build-extension: zip contents are not exactly the runtime files" >&2
    echo "  got:      $CONTENTS" >&2
    echo "  expected: $EXPECTED" >&2
    exit 1
fi

echo "build-extension: $ZIP"
echo "  ready to upload to the Chrome Developer Console (one zip, $(du -h "$ZIP" | cut -f1))."
