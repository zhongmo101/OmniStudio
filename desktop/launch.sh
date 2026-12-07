#!/usr/bin/env bash
# OmniStudio v3.0 Desktop App Launcher (Porcelain Light / Obsidian Dark Editorial UI)
set -e

SRC_HTML="${OMNI_HUB_DIR:-$HOME/model_hub}/static/index.html"
DESK_HTML="${OMNI_DESK_DIR:-$HOME/OmniStudio}/desktop_app.html"
KEY_FILE="${OMNI_HUB_DIR:-$HOME/model_hub}/api_key.txt"

# Regenerate chmod-600 local desktop HTML with local API key pre-filled (never exposed on public GET /)
python3 - <<'PY'
import os
from pathlib import Path

src = Path("${OMNI_HUB_DIR:-$HOME/model_hub}/static/index.html").read_text(encoding="utf-8")
key_file = Path("${OMNI_HUB_DIR:-$HOME/model_hub}/api_key.txt")
key = key_file.read_text(encoding="utf-8").strip() if key_file.exists() else ""
out = Path("${OMNI_DESK_DIR:-$HOME/OmniStudio}/desktop_app.html")
out.write_text(src.replace("__INJECT_API_KEY__", key), encoding="utf-8")
os.chmod(out, 0o600)
PY

if command -v google-chrome >/dev/null 2>&1; then
    exec google-chrome \
        --app="file://${DESK_HTML}" \
        --user-data-dir="${HOME}/.config/omnistudio/chrome_app" \
        --class="OmniStudio" \
        --window-size=1420,900 \
        "$@"
elif command -v chromium >/dev/null 2>&1; then
    exec chromium \
        --app="file://${DESK_HTML}" \
        --user-data-dir="${HOME}/.config/omnistudio/chrome_app" \
        --class="OmniStudio" \
        --window-size=1420,900 \
        "$@"
else
    exec /usr/bin/python3 ${OMNI_DESK_DIR:-$HOME/OmniStudio}/main.py "$@"
fi
