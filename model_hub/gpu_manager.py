#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
8 GB VRAM Single-Slot Mutual-Exclusion GPU Manager for Model API Hub.
Prevents OOM across Ollama, local llama.cpp / llama-prism, ComfyUI, sd.cpp,
Embedding, and Rerank models on RTX 4060 Laptop 8 GB VRAM.
"""

import asyncio
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from comfy_workflows import COMFY_MODELS, DEFAULT_NEG
from cloud_providers import build_cloud_catalog

HUB_DIR = Path.home() / "model_hub"
OUTPUTS_DIR = HUB_DIR / "outputs"
LOGS_DIR = HUB_DIR / "logs"

COMFY_DIR = Path.home() / "生图/ComfyUI"
COMFY_OUT = COMFY_DIR / "output"
COMFY_PORT = 18188
COMFY_URL = f"http://127.0.0.1:{COMFY_PORT}"

LLAMA_PORT = 18100
LLAMA_URL = f"http://127.0.0.1:{LLAMA_PORT}"

EMBED_WORKER_PORT = 18190
EMBED_WORKER_URL = f"http://127.0.0.1:{EMBED_WORKER_PORT}"
COMFY_PYTHON = Path.home() / "生图/ComfyUI/venv/bin/python"
EMBED_WORKER_SCRIPT = HUB_DIR / "embed_worker.py"

OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_SVC_URL = "http://127.0.0.1:9091"

BENCH_ROOT = Path.home() / "Documents/Antigravity/model_bench_20261206"
LLAMA_B13019 = BENCH_ROOT / "llama-bin/llama-b13019"
LLAMA_CUDART = BENCH_ROOT / "llama-bin/cudart-llama-b13019-bin-ubuntu-cuda-12.8-x64"
LLAMA_PRISM = BENCH_ROOT / "llama-prism/llama-prism-b12303-ba8becb"

SD_CLI = Path.home() / "生图/image-model-lab/bin/sd-cli"
QWEN_TE = Path.home() / "生图/models/text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
QWEN_VAE = Path.home() / "生图/models/vae/qwen_image_2.1_vae_bf16.safetensors"

IDLE_UNLOAD_SECONDS = int(os.environ.get("HUB_IDLE_UNLOAD_SEC", "300"))


def find_ext_model_root() -> Path:
    local_root = Path.home() / "models"
    if (local_root / "LLM").is_dir() or (local_root / "ComfyUI").is_dir():
        return local_root
    return local_root


def heal_ext_symlink() -> Path:
    root = find_ext_model_root()
    link = Path.home() / "生图/ext_models"
    try:
        if not link.is_symlink() or link.resolve() != root.resolve():
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(root)
    except Exception:
        pass
    return root


def get_vram_stats() -> Tuple[int, int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        u, f, t = [int(x.strip()) for x in out.split(",")]
        return u, f, t
    except Exception:
        return 0, 0, 8188


def build_local_catalog(ext_root: Path) -> Dict[str, dict]:
    llm_dir = ext_root / "LLM"
    comfy_diff = ext_root / "ComfyUI/diffusion_models"
    comfy_lora = ext_root / "ComfyUI/loras"
    emb_dir = ext_root / "Embedding"

    cat = {}

    # 1. Local GGUF LLMs / VLMs
    llm_defs = [
        ("llm/ternary-bonsai-27b-uncensored", "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf",
         "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf", "prism", True, "文本/无审查#1 (27B 1.58-bit + 识图)"),
        ("llm/inkling-2-mini-unbound-v3.1", "Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-Q2_K_XL.gguf",
         "mmproj-Inkling-2-Mini-BF16.gguf", "b13019", True, "识图#1 / 推理#2 (无审查 + 识图)"),
        ("llm/gemma-4-e4b-uncensored", "gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf",
         "gemma-4-E4B-it-mmproj-BF16.gguf", "b13019", False, "极速轻量无审查常驻 (51 t/s, 3.6G 显存 + 识图)"),
        ("llm/medgemma-2-e4b", "medgemma-2-E4B-it-UD-Q4_K_XL.gguf",
         "medgemma-2-E4B-mmproj-BF16.gguf", "b13019", False, "医学专精多模态 (46 t/s, 4.2G 显存 + 识图)"),
        ("llm/nemotron-3.5-bolt-e4b-uncensored", "NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-AD-Q4_K_M.gguf",
         "Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf", "b13019", False, "NVIDIA 4B 无审查多模态 (46 t/s + 识图)"),
    ]
    for mid, gguf, mmproj, engine, heavy, desc in llm_defs:
        p = llm_dir / gguf
        mp = llm_dir / mmproj if mmproj else None
        if p.exists():
            cat[mid] = {
                "id": mid,
                "kind": "chat",
                "backend": "llama_cpp",
                "engine": engine,
                "file": str(p),
                "mmproj": str(mp) if (mp and mp.exists()) else None,
                "heavy_vram": heavy,
                "description": desc,
            }

    # 2. sd.cpp Image Models
    qwen_diff = comfy_diff / "qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors"
    if qwen_diff.exists() and SD_CLI.exists():
        cat["img/qwen21-int8-turbo8"] = {
            "id": "img/qwen21-int8-turbo8",
            "kind": "image",
            "backend": "sd_cpp",
            "diffusion": str(qwen_diff),
            "lora_dir": str(comfy_lora),
            "lora_tag": " <lora:chatrlabs-omni-turbo-8step-fp32:1.0>",
            "default_steps": 8,
            "cfg": 1.0,
            "heavy_vram": True,
            "description": "生图总冠军#1 · 中文海报/写实/无审查全能 (sd.cpp 8步)",
        }
        cat["img/qwen21-int8-turbo4"] = {
            "id": "img/qwen21-int8-turbo4",
            "kind": "image",
            "backend": "sd_cpp",
            "diffusion": str(qwen_diff),
            "lora_dir": str(comfy_lora),
            "lora_tag": " <lora:chatrlabs-omni-turbo-4step-fp32:1.0>",
            "default_steps": 4,
            "cfg": 1.0,
            "heavy_vram": True,
            "description": "极速预览 · Qwen-Image 2.1 INT8 (sd.cpp 4步)",
        }

    noctq_diff = comfy_diff / "NoctQ_V4_int8_convrot.safetensors"
    if noctq_diff.exists() and SD_CLI.exists():
        cat["img/noctq-v4"] = {
            "id": "img/noctq-v4",
            "kind": "image",
            "backend": "sd_cpp",
            "diffusion": str(noctq_diff),
            "lora_dir": str(comfy_lora),
            "lora_tag": " <lora:chatrlabs-omni-turbo-8step-fp32:1.0>",
            "default_steps": 8,
            "cfg": 1.0,
            "heavy_vram": True,
            "description": "NoctQ V4 INT8 · 无审查电影质感写实旗舰 (sd.cpp 8步)",
        }

    qwen_q5_diff = comfy_diff / "qwen-image-2.1-step90000-Q5_K_M.gguf"
    if qwen_q5_diff.exists() and SD_CLI.exists():
        omni_lora = comfy_lora / "chatrlabs-omni-lora-v0.1-bf16.safetensors"
        q5_lora_tag = " <lora:chatrlabs-omni-turbo-8step-fp32:1.0>"
        if omni_lora.exists():
            q5_lora_tag += " <lora:chatrlabs-omni-lora-v0.1-bf16:0.8>"
        cat["img/qwen21-q5-omni"] = {
            "id": "img/qwen21-q5-omni",
            "kind": "image",
            "backend": "sd_cpp",
            "diffusion": str(qwen_q5_diff),
            "lora_dir": str(comfy_lora),
            "lora_tag": q5_lora_tag,
            "default_steps": 8,
            "cfg": 1.0,
            "heavy_vram": True,
            "description": "Qwen-Image 2.1 Q5_K_M · Omni LoRA 增强版 (sd.cpp 8步)",
        }

    # 3. ComfyUI Image Models
    for mid, info in COMFY_MODELS.items():
        cat[mid] = {
            "id": mid,
            "kind": "image",
            "backend": "comfyui",
            "default_steps": info["default_steps"],
            "heavy_vram": info["heavy_vram"],
            "description": info["name"],
        }

    # 4. Flagship Embedding & Rerank Models (Nemotron-3.5 Dual Champion Slot)
    if (emb_dir / "Nemotron-3.5-Embed-1B").is_dir():
        cat["embed/nemotron-3.5-embed-1b"] = {
            "id": "embed/nemotron-3.5-embed-1b",
            "kind": "embedding",
            "backend": "torch_embed",
            "adapter": "nemotron",
            "dim": 2048,
            "heavy_vram": True,
            "description": "2048维 文本+图文多模态向量旗舰#1 (Nemotron-3.5 1B)",
        }
    if (emb_dir / "Nemotron-3.5-Rerank-1B").is_dir():
        cat["rerank/nemotron-3.5-rerank-1b"] = {
            "id": "rerank/nemotron-3.5-rerank-1b",
            "kind": "rerank",
            "backend": "torch_rerank",
            "heavy_vram": True,
            "description": "文本+图文跨模态重排旗舰#1 (Top-1 72.5% · Nemotron 1B)",
        }

    return cat


class GPUManager:
    def __init__(self):
        HUB_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.ext_root = heal_ext_symlink()
        self.catalog = build_local_catalog(self.ext_root)
        self._last_catalog_retry_ts: float = 0.0

        self.lock = asyncio.Lock()
        self.active_slot: Optional[str] = None
        self.last_used_ts: float = time.time()
        self.embed_svc_paused_by_hub: bool = False
        self.backfill_paused_by_hub: bool = False
        self.img_progress: Dict[str, Any] = {"active": False, "percent": 0, "stage": "就绪", "model": "", "elapsed_s": 0.0, "est_s": 40.0}

        self.llama_proc: Optional[subprocess.Popen] = None
        self.llama_model_id: Optional[str] = None
        self.comfy_proc: Optional[subprocess.Popen] = None
        self.worker_proc: Optional[subprocess.Popen] = None
        self.worker_slot: Optional[str] = None

    def refresh_catalog(self):
        self.ext_root = heal_ext_symlink()
        self.catalog = build_local_catalog(self.ext_root)
        self._last_catalog_retry_ts: float = 0.0

    def list_ollama_models(self) -> List[dict]:
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as r:
                data = json.load(r)
            out = []
            for m in data.get("models", []):
                name = m.get("name", "")
                mid = f"ollama/{name}"
                kind = "embedding" if "embed" in name.lower() or "bge" in name.lower() else "chat"
                out.append({
                    "id": mid,
                    "kind": kind,
                    "backend": "ollama",
                    "ollama_name": name,
                    "heavy_vram": False,
                    "description": f"Ollama 本地模型 ({round(m.get('size', 0)/1024/1024/1024, 2)} GB)",
                })
            return out
        except Exception:
            return []

    def all_models(self) -> Dict[str, dict]:
        # Auto-heal if the NTFS/external model volume was mounted AFTER boot!
        if not (self.ext_root / "LLM").is_dir() and (time.time() - self._last_catalog_retry_ts) >= 10.0:
            self._last_catalog_retry_ts = time.time()
            self.refresh_catalog()
        merged = dict(self.catalog)
        for om in self.list_ollama_models():
            merged[om["id"]] = om
        # Dynamically attach all configured & enabled cloud providers (0 local VRAM!)
        merged.update(build_cloud_catalog())
        return merged

    def _pause_embed_service(self):
        self._pause_backfill_service()

    def _pause_backfill_service(self):
        """Automatically yield background kb-backfill.service whenever user needs RTX 4060 (prevents CUDA OOM / KB 500!)."""
        try:
            st = subprocess.run(["systemctl", "--user", "is-active", "kb-backfill.service"],
                                capture_output=True, text=True, timeout=5)
            if st.stdout.strip() == "active":
                subprocess.run(["systemctl", "--user", "stop", "kb-backfill.service"], timeout=20)
                self.backfill_paused_by_hub = True
                time.sleep(1.5)
        except Exception:
            pass

    def ensure_embed_service_ready_sync(self, timeout_s: int = 90) -> bool:
        return True

    def _restore_embed_service(self):
        if self.backfill_paused_by_hub:
            try:
                subprocess.run(["systemctl", "--user", "start", "kb-backfill.service"], timeout=15)
            except Exception:
                pass
            self.backfill_paused_by_hub = False

    def set_img_progress(self, active: bool, percent: int = 0, stage: str = "就绪", model: str = "", est_s: float = 40.0, started_ts: Optional[float] = None):
        now = time.time()
        st = started_ts if started_ts is not None else self.img_progress.get("started_ts", now)
        self.img_progress = {
            "active": active,
            "percent": max(0, min(100, int(percent))),
            "stage": stage,
            "model": model,
            "started_ts": st,
            "elapsed_s": round(max(0.0, now - st), 1) if active else 0.0,
            "est_s": est_s,
        }

    def get_img_progress(self) -> Dict[str, Any]:
        d = dict(self.img_progress)
        if d.get("active"):
            elapsed = round(max(0.0, time.time() - d.get("started_ts", time.time())), 1)
            d["elapsed_s"] = elapsed
            # Smoothly advance estimated percentage while sampling runs so progress bar never freezes
            est = max(8.0, float(d.get("est_s") or 40.0))
            base_p = int(d.get("percent", 15))
            if base_p >= 30 and base_p < 92:
                dyn = int(30 + min(62, (elapsed / est) * 62))
                d["percent"] = max(base_p, dyn)
        return d

    def _unload_ollama(self):
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=3) as r:
                ps = json.load(r)
            for m in ps.get("models", []):
                name = m.get("name")
                if not name:
                    continue
                for ep in ("/api/generate", "/api/embed"):
                    try:
                        req = urllib.request.Request(
                            f"{OLLAMA_URL}{ep}",
                            data=json.dumps({"model": name, "keep_alive": 0}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        urllib.request.urlopen(req, timeout=5).read()
                    except Exception:
                        pass
        except Exception:
            pass

    def _stop_llama(self):
        if self.llama_proc is not None:
            try:
                self.llama_proc.terminate()
                self.llama_proc.wait(timeout=10)
            except Exception:
                try:
                    self.llama_proc.kill()
                except Exception:
                    pass
            self.llama_proc = None
            self.llama_model_id = None

    def _free_comfy(self):
        try:
            req = urllib.request.Request(
                f"{COMFY_URL}/free",
                data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=15).read()
        except Exception:
            pass

    def _stop_comfy(self):
        if self.comfy_proc is not None:
            self._free_comfy()
            try:
                self.comfy_proc.terminate()
                self.comfy_proc.wait(timeout=10)
            except Exception:
                try:
                    self.comfy_proc.kill()
                except Exception:
                    pass
            self.comfy_proc = None

    def _unload_torch_models(self):
        if self.worker_proc is not None:
            try:
                self.worker_proc.terminate()
                self.worker_proc.wait(timeout=10)
            except Exception:
                try:
                    self.worker_proc.kill()
                except Exception:
                    pass
            self.worker_proc = None
            self.worker_slot = None

    def _wait_vram_free(self, min_free_mib: int = 5800, timeout_s: int = 20):
        for _ in range(timeout_s):
            _, f, _ = get_vram_stats()
            if f >= min_free_mib:
                return
            time.sleep(1.0)

    def unload_all_sync(self, restore_embed: bool = True):
        self._stop_llama()
        self._stop_comfy()
        self._unload_torch_models()
        self._unload_ollama()
        self.active_slot = None
        if restore_embed:
            self._restore_embed_service()

    def _prepare_slot_sync(self, target_slot: str, heavy_vram: bool):
        self.last_used_ts = time.time()
        if self.active_slot == target_slot:
            if target_slot.startswith("llama:") and self.llama_proc and self.llama_proc.poll() is None:
                return
            if target_slot == "comfyui" and self.comfy_proc and self.comfy_proc.poll() is None:
                return
            if target_slot in ("nemotron_dual", "torch_rerank") or target_slot.startswith("torch_embed:"):
                if self.worker_proc and self.worker_proc.poll() is None and self.worker_slot == target_slot:
                    return

        # Evict whatever was previously occupying GPU
        if not target_slot.startswith("llama:") or self.llama_model_id != target_slot:
            self._stop_llama()

        if target_slot != "comfyui":
            self._stop_comfy()

        if not (target_slot in ("nemotron_dual", "torch_rerank") or target_slot.startswith("torch_embed:")) or self.worker_slot != target_slot:
            self._unload_torch_models()

        if not target_slot.startswith("ollama"):
            self._unload_ollama()

        if heavy_vram:
            self._pause_embed_service()
            self._wait_vram_free(6000, timeout_s=15)
        else:
            _, f, _ = get_vram_stats()
            if f < 3500:
                self._pause_embed_service()
                self._wait_vram_free(4500, timeout_s=10)

        self.active_slot = target_slot

    def ensure_llama_sync(self, mdef: dict) -> str:
        slot = f"llama:{mdef['id']}"
        self._prepare_slot_sync(slot, heavy_vram=mdef["heavy_vram"])
        if self.llama_proc is not None and self.llama_proc.poll() is None and self.llama_model_id == slot:
            return LLAMA_URL

        if mdef["engine"] == "prism":
            bin_dir = LLAMA_PRISM
            ld_path = f"{LLAMA_PRISM}:{LLAMA_CUDART}:{os.environ.get('LD_LIBRARY_PATH', '')}"
        else:
            bin_dir = LLAMA_B13019
            ld_path = f"{LLAMA_B13019}:{LLAMA_CUDART}:{os.environ.get('LD_LIBRARY_PATH', '')}"

        srv_bin = bin_dir / "llama-server"
        cmd = [
            str(srv_bin),
            "-m", mdef["file"],
            "--host", "127.0.0.1",
            "--port", str(LLAMA_PORT),
            "-c", "4096",
            "--fit", "on",
            "--fit-target", "1200",
            "--reasoning-budget", "256",
        ]
        if mdef.get("mmproj"):
            cmd += ["--mmproj", mdef["mmproj"]]

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ld_path
        logf = open(LOGS_DIR / "llama_server.log", "w", encoding="utf-8")
        self.llama_proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        self.llama_model_id = slot

        for _ in range(90):
            if self.llama_proc.poll() is not None:
                raise RuntimeError("llama-server exited early; inspect ~/model_hub/logs/llama_server.log")
            try:
                with urllib.request.urlopen(f"{LLAMA_URL}/health", timeout=2) as r:
                    if r.status == 200:
                        return LLAMA_URL
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError("llama-server startup timeout")

    def ensure_comfy_sync(self, heavy_vram: bool):
        self._prepare_slot_sync("comfyui", heavy_vram=heavy_vram)
        if self.comfy_proc is not None and self.comfy_proc.poll() is None:
            try:
                with urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass

        logf = open(LOGS_DIR / "comfyui_hub.log", "w", encoding="utf-8")
        self.comfy_proc = subprocess.Popen(
            [
                str(COMFY_DIR / "venv/bin/python"),
                "main.py",
                "--listen", "127.0.0.1",
                "--port", str(COMFY_PORT),
                "--lowvram",
                "--reserve-vram", "1.5",
            ],
            cwd=str(COMFY_DIR),
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
        for _ in range(120):
            if self.comfy_proc.poll() is not None:
                raise RuntimeError("ComfyUI exited early; inspect ~/model_hub/logs/comfyui_hub.log")
            try:
                with urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError("ComfyUI startup timeout")

    def generate_comfy_image_sync(self, model_id: str, prompt: str, neg: str, w: int, h: int, seed: int, steps: Optional[int]) -> Path:
        info = COMFY_MODELS[model_id]
        est_map = {"img/anima-turbo": 22.0, "img/anima-aesthetic": 35.0, "img/flux3-klein": 55.0, "img/flux3-klein-uncensored": 85.0, "img/krea2-turbo-snofs": 80.0, "img/kromoss-dmd2": 95.0, "img/moss-sft-4step": 95.0}
        est_s = est_map.get(model_id, 55.0)
        t_start = time.time()
        self.set_img_progress(True, 12, "正在释放冲突显存并启动 ComfyUI 引擎...", model_id, est_s, t_start)
        self.ensure_comfy_sync(heavy_vram=info["heavy_vram"])
        self.set_img_progress(True, 30, "模型权重加载与扩散采样生成中...", model_id, est_s, t_start)
        prefix = f"hub_{uuid.uuid4().hex[:10]}"
        wf = info["builder"](prefix, prompt, neg or DEFAULT_NEG, w, h, seed, steps)

        req = urllib.request.Request(
            f"{COMFY_URL}/prompt",
            data=json.dumps({"prompt": wf}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            pid = json.loads(r.read().decode())["prompt_id"]

        t0 = time.time()
        src_path = None
        while time.time() - t0 < 600:
            time.sleep(0.8)
            try:
                with urllib.request.urlopen(f"{COMFY_URL}/history/{pid}", timeout=10) as r:
                    hist = json.loads(r.read().decode())
            except Exception:
                continue
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    self._free_comfy()
                    self.set_img_progress(False, 0, "生成出错", model_id)
                    raise RuntimeError(f"ComfyUI error: {str(st.get('messages', ''))[-400:]}")
                for _, out in entry.get("outputs", {}).items():
                    if out.get("images"):
                        im = out["images"][0]
                        sub = im.get("subfolder", "")
                        src_path = COMFY_OUT / sub / im["filename"] if sub else COMFY_OUT / im["filename"]
                        break
                break

        self.set_img_progress(True, 95, "VAE 解码完成，正在保存高清原图并释放显存...", model_id, est_s, t_start)
        # Critical anti-OOM rule from Round 2: always free ComfyUI VRAM after EVERY image!
        self._free_comfy()
        if not src_path or not src_path.exists():
            self.set_img_progress(False, 0, "未产出图像", model_id)
            raise RuntimeError("ComfyUI did not produce an output image")
        dst = OUTPUTS_DIR / f"{prefix}.png"
        shutil.copy2(src_path, dst)
        self.last_used_ts = time.time()
        self.set_img_progress(False, 100, "生成完成", model_id)
        return dst

    def generate_sdcpp_image_sync(self, mdef: dict, prompt: str, neg: str, w: int, h: int, seed: int, steps: Optional[int]) -> Path:
        est_s = 60.0 if (steps or mdef["default_steps"]) >= 6 else 40.0
        t_start = time.time()
        self.set_img_progress(True, 12, "正在释放显存并准备 sd.cpp 引擎...", mdef["id"], est_s, t_start)
        self._prepare_slot_sync("sdcpp", heavy_vram=True)
        self.set_img_progress(True, 32, f"正在通过 {mdef['id']} (sd.cpp) 扩散采样生成...", mdef["id"], est_s, t_start)
        out_png = OUTPUTS_DIR / f"sdcpp_{uuid.uuid4().hex[:10]}.png"
        st = steps or mdef["default_steps"]
        full_prompt = prompt + mdef.get("lora_tag", "")
        cmd = [
            str(SD_CLI),
            "--diffusion-model", mdef["diffusion"],
            "--llm", str(QWEN_TE),
            "--vae", str(QWEN_VAE),
            "--offload-to-cpu",
            "--vae-tiling",
            "-W", str(w), "-H", str(h),
            "-s", str(seed),
            "-p", full_prompt,
            "-n", neg or DEFAULT_NEG,
            "-o", str(out_png),
            "--cfg-scale", str(mdef.get("cfg", 1.0)),
            "--steps", str(st),
            "--sampling-method", "euler",
            "--scheduler", "simple",
            "--lora-model-dir", mdef["lora_dir"],
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        self.active_slot = None
        self.last_used_ts = time.time()
        if p.returncode != 0 or not out_png.exists():
            self.set_img_progress(False, 0, "sd-cli 生成失败", mdef["id"])
            raise RuntimeError(f"sd-cli failed: {(p.stdout or '')[-500:]}")
        self.set_img_progress(False, 100, "生成完成", mdef["id"])
        return out_png

    def _ensure_worker_sync(self, slot: str, kind: str, adapter: str, heavy_vram: bool):
        self._prepare_slot_sync(slot, heavy_vram=heavy_vram)
        if self.worker_proc is not None and self.worker_proc.poll() is None and self.worker_slot == slot:
            return
        logf = open(LOGS_DIR / "embed_worker.log", "w", encoding="utf-8")
        self.worker_proc = subprocess.Popen(
            [str(COMFY_PYTHON), str(EMBED_WORKER_SCRIPT), "--port", str(EMBED_WORKER_PORT),
             "--kind", kind, "--adapter", adapter],
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
        self.worker_slot = slot
        for _ in range(90):
            if self.worker_proc.poll() is not None:
                raise RuntimeError("embed_worker exited early; inspect ~/model_hub/logs/embed_worker.log")
            try:
                with urllib.request.urlopen(f"{EMBED_WORKER_URL}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.8)
        raise RuntimeError("embed_worker startup timeout")

    def embed_torch_sync(self, mdef: dict, texts: List[str], input_type: str = "passage") -> List[List[float]]:
        # Co-resident Nemotron-3.5 Embed + Rerank dual slot (6.46 GiB / 8 GiB, 0.16s warm search!)
        self._ensure_worker_sync("nemotron_dual", "dual", mdef.get("adapter", "nemotron"), True)
        req = urllib.request.Request(
            f"{EMBED_WORKER_URL}/embed",
            data=json.dumps({"texts": texts, "input_type": input_type}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.load(r)
        self.last_used_ts = time.time()
        return d["embeddings"]

    def rerank_torch_sync(self, query: str, docs: List[str]) -> List[float]:
        self._ensure_worker_sync("nemotron_dual", "dual", "nemotron", True)
        req = urllib.request.Request(
            f"{EMBED_WORKER_URL}/rerank",
            data=json.dumps({"query": query, "documents": docs}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.load(r)
        self.last_used_ts = time.time()
        return d["scores"]

    def status_dict(self) -> dict:
        u, f, t = get_vram_stats()
        return {
            "active_slot": self.active_slot or "idle",
            "embed_service_paused_by_hub": self.embed_svc_paused_by_hub,
            "idle_seconds": round(time.time() - self.last_used_ts, 1),
            "idle_unload_seconds": IDLE_UNLOAD_SECONDS,
            "vram_used_mib": u,
            "vram_free_mib": f,
            "vram_total_mib": t,
            "ext_model_root": str(self.ext_root),
            "model_count": len(self.all_models()),
        }
