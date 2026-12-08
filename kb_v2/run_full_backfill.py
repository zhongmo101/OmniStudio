#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Persistent Resumable Background Full-KB Backfill Runner:
  Stage 1: Vectorize remaining large scopes (yixue -> novels -> guji) into
           nemotron_3_5_embed_2048d.db using Nemotron-3.5-Embed-1B (float16, resumable).
  Stage 2: Parse all 21 scanned TCM textbooks via Granite-Docling-V2-2B (per-page resumable)
           and incrementally embed newly parsed TCM chunks into nemotron_3_5_embed_2048d.db.
  Hot-reloads kb-vec-v2.service after each stage so newly vectorized data is searchable immediately!
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

KB_DIR = Path.home() / "知识库/kb_v2"
COMFY_PY = str(Path.home() / "生图/ComfyUI/venv/bin/python")
EMBED_PY = str(Path.home() / "agents-workspace/embed-venv/bin/python")
HUB_KEY_FILE = Path.home() / "model_hub/api_key.txt"


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [backfill] {msg}", flush=True)


def unload_hub_gpu():
    try:
        key = HUB_KEY_FILE.read_text(encoding="utf-8").strip()
        req = urllib.request.Request(
            "http://127.0.0.1:8800/admin/unload",
            data=b"{}",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=20).read()
    except Exception:
        pass


def reload_kb_v2():
    try:
        req = urllib.request.Request("http://127.0.0.1:8779/reload", data=b"{}", method="POST")
        urllib.request.urlopen(req, timeout=30).read()
        log("Hot-reloaded kb-vec-v2.service index cache.")
    except Exception as e:
        log(f"Reload warning: {e}")


def run_step(desc: str, cmd: list):
    log(f"=== START: {desc} ===")
    unload_hub_gpu()
    time.sleep(1.5)
    rc = subprocess.call(cmd, cwd=str(KB_DIR))
    log(f"=== END: {desc} (rc={rc}) ===")
    reload_kb_v2()
    return rc


def wait_for_models_disk():
    """Wait patiently after boot until the NTFS/external models volume is mounted."""
    sys.path.insert(0, str(KB_DIR))
    from schema import find_ext_model_root
    warned = False
    while True:
        root = find_ext_model_root()
        if (root / "Embedding" / "Nemotron-3.5-Embed-1B").is_dir():
            log(f"Models volume ready at: {root}")
            return
        if not warned:
            log("Waiting for models volume (~/models) to be mounted...")
            warned = True
        time.sleep(15)


def main():
    wait_for_models_disk()
    # Stage 1: Remaining large scopes -> Nemotron-3.5-Embed-1B (2048d)
    for scope in ("yixue", "novels", "guji"):
        run_step(
            f"Nemotron 2048d vectorization for '{scope}'",
            [COMFY_PY, str(KB_DIR / "build_v2_index.py"), "--model", "nemotron", "--scopes", scope, "--batch-size", "24"],
        )

    # Stage 2: All 21 scanned TCM PDFs -> Granite-Docling-V2-2B (per-page resumable)
    run_step(
        "Granite-Docling-V2-2B OCR for all 21 scanned TCM PDFs",
        [EMBED_PY, str(KB_DIR / "batch_docling_tcm.py"), "--all"],
    )

    # Stage 3: Embed newly parsed TCM PDF chunks into Nemotron 2048d
    run_step(
        "Nemotron 2048d vectorization for newly OCR'd tcm_pdf chunks",
        [COMFY_PY, str(KB_DIR / "build_v2_index.py"), "--model", "nemotron", "--scopes", "tcm_pdf", "--batch-size", "24"],
    )

    log("ALL BACKFILL STAGES COMPLETE!")


if __name__ == "__main__":
    main()
