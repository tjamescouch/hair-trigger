#!/bin/bash
# Copy the built web game into the app bundle. Never copy a .npz checkpoint into the IPA.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/files/web"
DST="${TARGET_BUILD_DIR}/${UNLOCALIZED_RESOURCES_FOLDER_PATH}/www"
if [[ ! -f "$SRC/index.html" ]]; then
  echo "files/web/index.html is missing. Run: cd src && npm run build:web" >&2
  exit 1
fi
rm -rf "$DST"
mkdir -p "$DST"
cp -R "$SRC/." "$DST/"
find "$DST" -name '*.npz' -delete
find "$DST" -name '*.partial' -delete
find "$DST" -name '.DS_Store' -delete
echo "Copied web build to $DST ($(du -sh "$DST" | awk '{print $1}'))"
