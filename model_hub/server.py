#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified OpenAI-Compatible Model API Aggregation Gateway (0.0.0.0:8800)
Aggregates:
  - Ollama models (dynamic auto-discovery)
  - Local GGUF LLMs/VLMs (llama-b13019 + llama-prism-b12303)
  - ComfyUI image generation models (6 verified models)
  - sd.cpp image generation models (Qwen-Image 2.1 INT8 8-step/4-step)
  - Embedding & Rerank models (Nemotron-3.5 / Qwen3-VL / bge-m3 / bge-reranker)
  - Built-in 8 GB VRAM single-slot mutex scheduler + LAN Bearer API Key + Web Console.
"""

import asyncio
import base64
import hashlib
import json
import os
import random
import re
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cloud_providers import get_provider_credentials, list_providers_public, update_provider
from gpu_manager import (
    EMBED_SVC_URL,
    HUB_DIR,
    IDLE_UNLOAD_SECONDS,
    OLLAMA_URL,
    OUTPUTS_DIR,
    GPUManager,
)

KEY_FILE = HUB_DIR / "api_key.txt"
SF_KEY_FILE = HUB_DIR / "siliconflow_key.txt"
SF_BASE = os.environ.get("SILICONFLOW_BASE", "https://api.siliconflow.cn/v1")
STATIC_DIR = HUB_DIR / "static"
KB_V2_URL = os.environ.get("KB_V2_URL", "http://127.0.0.1:8779")


def load_sf_key() -> str:
    if SF_KEY_FILE.exists():
        return SF_KEY_FILE.read_text(encoding="utf-8").strip()
    return ""


def save_sf_key(k: str):
    k = k.strip()
    SF_KEY_FILE.write_text(k + "\n", encoding="utf-8")
    os.chmod(SF_KEY_FILE, 0o600)


def load_or_create_api_key() -> str:
    HUB_DIR.mkdir(parents=True, exist_ok=True)
    if KEY_FILE.exists():
        k = KEY_FILE.read_text(encoding="utf-8").strip()
        if k:
            return k
    k = "sk-agy-" + secrets.token_urlsafe(28)
    KEY_FILE.write_text(k + "\n", encoding="utf-8")
    os.chmod(KEY_FILE, 0o600)
    return k


API_KEY = load_or_create_api_key()
gpu = GPUManager()


async def idle_watcher():
    while True:
        await asyncio.sleep(30)
        try:
            if gpu.active_slot is not None and (time.time() - gpu.last_used_ts) >= IDLE_UNLOAD_SECONDS:
                async with gpu.lock:
                    if gpu.active_slot is not None and (time.time() - gpu.last_used_ts) >= IDLE_UNLOAD_SECONDS:
                        await asyncio.to_thread(gpu.unload_all_sync, True)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(idle_watcher())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.to_thread(gpu.unload_all_sync, True)


app = FastAPI(title="Antigravity Local Model API Hub", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def verify_auth(authorization: Optional[str] = Header(default=None), x_api_key: Optional[str] = Header(default=None)):
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_api_key:
        token = x_api_key.strip()
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer API Key")


# ---------------- Schemas ----------------

class ChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 1024
    stream: Optional[bool] = False
    top_p: Optional[float] = None


class ImageGenRequest(BaseModel):
    model: str = "img/qwen21-int8-turbo8"
    prompt: str
    negative_prompt: Optional[str] = ""
    size: Optional[str] = "1024x1024"
    steps: Optional[int] = None
    seed: Optional[int] = None
    n: Optional[int] = 1
    response_format: Optional[str] = "url"  # url | b64_json


class EmbeddingRequest(BaseModel):
    model: str = "embed/nemotron-3.5-embed-1b"
    input: Union[str, List[str]]
    input_type: Optional[str] = "passage"  # passage | query


class RerankRequest(BaseModel):
    model: str = "rerank/nemotron-3.5-rerank-1b"
    query: str
    documents: List[str]
    top_n: Optional[int] = None


# ---------------- Routes ----------------

@app.get("/", response_class=HTMLResponse)
async def web_console():
    idx = STATIC_DIR / "index.html"
    if idx.exists():
        return HTMLResponse(idx.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Antigravity Model API Hub</h1><p>API running on /v1/*</p>")


@app.get("/health")
async def health():
    return {"ok": True, "service": "model-hub", "version": "3.5.0", "vram": gpu.status_dict()}


ANDROID_DIR = Path(os.environ.get("OMNI_ANDROID_DIR", str(Path.home() / "OmniStudio-Android")))
APP_CHANGELOG = [
    "新增内置 OTA 自动更新：界面热更新 0.5 秒生效（免重装 APK），原生外壳支持一键下载安装",
    "生图阵容精简提纯：写实/电影类精选保留 NoctQ V4 INT8（99.5 分冠军），搭配 Qwen-Image 2.1 系列、Anima 二次元双雄与云端 Kolors",
    "知识库 kb-vec-v2 升级 mmap 内存映射，释放 7.5 GB 内存并大幅提升本地生图速度",
]


def _get_latest_apk_info() -> dict:
    manifest = ANDROID_DIR / "AndroidManifest.xml"
    v_name, v_code = "3.5.0", 8
    if manifest.exists():
        txt = manifest.read_text(encoding="utf-8", errors="ignore")
        m_name = re.search(r'android:versionName="([^"]+)"', txt)
        m_code = re.search(r'android:versionCode="(\d+)"', txt)
        if m_name:
            v_name = m_name.group(1)
        if m_code:
            v_code = int(m_code.group(1))

    dist = ANDROID_DIR / "dist"
    apk_path = None
    if dist.exists():
        latest_link = dist / "OmniStudio-latest.apk"
        if latest_link.exists():
            apk_path = latest_link.resolve()
        else:
            apks = sorted(dist.glob("OmniStudio-v*.apk"), key=lambda p: p.stat().st_mtime, reverse=True)
            if apks:
                apk_path = apks[0]

    apk_size = 0
    apk_sha = ""
    apk_name = f"OmniStudio-v{v_name}.apk"
    if apk_path and apk_path.exists():
        raw = apk_path.read_bytes()
        apk_size = len(raw)
        apk_sha = hashlib.sha256(raw).hexdigest()[:16]
        apk_name = apk_path.name
    return {
        "apk_path": apk_path,
        "apk_version": v_name,
        "apk_version_code": v_code,
        "apk_filename": apk_name,
        "apk_size": apk_size,
        "apk_sha256": apk_sha,
    }


def _get_web_bundle_info() -> dict:
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        return {"web_hash": "", "web_version": "", "web_size": 0}
    raw = idx.read_bytes()
    h = hashlib.sha256(raw).hexdigest()[:12]
    mt = time.strftime("%Y-%m-%d %H:%M", time.localtime(idx.stat().st_mtime))
    return {"web_hash": h, "web_version": mt, "web_size": len(raw)}


@app.get("/app/version", dependencies=[Depends(verify_auth)])
async def app_version():
    apk = _get_latest_apk_info()
    web = _get_web_bundle_info()
    return {
        "ok": True,
        "app_name": "OmniStudio",
        "apk_version": apk["apk_version"],
        "apk_version_code": apk["apk_version_code"],
        "apk_filename": apk["apk_filename"],
        "apk_size": apk["apk_size"],
        "apk_sha256": apk["apk_sha256"],
        "apk_available": bool(apk["apk_path"] and apk["apk_path"].exists()),
        "apk_url": "/app/apk",
        "web_hash": web["web_hash"],
        "web_version": web["web_version"],
        "web_size": web["web_size"],
        "web_url": "/app/bundle",
        "changelog": APP_CHANGELOG,
    }


@app.get("/app/bundle", dependencies=[Depends(verify_auth)])
async def app_bundle():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Web bundle not found")
    raw = idx.read_text(encoding="utf-8")
    web_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    patched = raw.replace("__INJECT_WEB_HASH__", web_hash)
    return PlainTextResponse(patched, headers={"Cache-Control": "no-store"})


@app.get("/app/apk")
async def app_download_apk(
    token: Optional[str] = None,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
):
    tok = (token or "").strip()
    if not tok and authorization and authorization.lower().startswith("bearer "):
        tok = authorization[7:].strip()
    elif not tok and x_api_key:
        tok = x_api_key.strip()
    if not tok or not secrets.compare_digest(tok, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")
    apk = _get_latest_apk_info()
    if not apk["apk_path"] or not apk["apk_path"].exists():
        raise HTTPException(status_code=404, detail="APK build not found on server")
    return FileResponse(
        path=str(apk["apk_path"]),
        media_type="application/vnd.android.package-archive",
        filename=apk["apk_filename"],
        headers={"Cache-Control": "no-store"},
    )


@app.get("/v1/ping", dependencies=[Depends(verify_auth)])
async def v1_ping():
    return {"ok": True, "ts": time.time(), "vram": gpu.status_dict()}


@app.get("/v1/images/history", dependencies=[Depends(verify_auth)])
async def images_history(request: Request, limit: int = 30):
    base_url = str(request.base_url).rstrip("/")
    files = sorted(OUTPUTS_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)[:max(1, min(limit, 100))]
    items = [
        {
            "filename": f.name,
            "url": f"{base_url}/outputs/{f.name}",
            "size_kb": round(f.stat().st_size / 1024, 1),
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime)),
        }
        for f in files
    ]
    return {"ok": True, "count": len(items), "data": items}


@app.get("/admin/status", dependencies=[Depends(verify_auth)])
async def admin_status():
    return {"ok": True, **gpu.status_dict()}


@app.post("/admin/unload", dependencies=[Depends(verify_auth)])
async def admin_unload():
    async with gpu.lock:
        await asyncio.to_thread(gpu.unload_all_sync, True)
    return {"ok": True, "message": "GPU unloaded cleanly", **gpu.status_dict()}


@app.get("/v1/images/progress", dependencies=[Depends(verify_auth)])
async def images_progress():
    return {"ok": True, **gpu.get_img_progress()}


@app.get("/admin/providers", dependencies=[Depends(verify_auth)])
async def get_cloud_providers():
    return {"ok": True, "providers": list_providers_public()}


@app.post("/admin/providers", dependencies=[Depends(verify_auth)])
async def set_cloud_provider(body: Dict[str, Any]):
    pid = str(body.get("id", "")).strip()
    if not pid:
        raise HTTPException(status_code=400, detail="provider id required")
    try:
        res = update_provider(
            pid,
            api_key=body.get("api_key"),
            base_url=body.get("base_url"),
            enabled=body.get("enabled"),
            custom_models=body.get("custom_models"),
            clear_key=bool(body.get("clear_key", False)),
        )
        return {"ok": True, **res}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/admin/providers/sync", dependencies=[Depends(verify_auth)])
async def sync_cloud_provider_models(body: Dict[str, Any]):
    """Live-fetch available models from a configured provider's /models endpoint."""
    pid = str(body.get("id", "")).strip()
    creds = get_provider_credentials(pid)
    if not creds:
        raise HTTPException(status_code=400, detail="请先保存该厂商的 API Key 再拉取模型列表")
    url = f"{creds['base_url']}/models"
    if pid == "siliconflow":
        url += "?sub_type=chat"
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(url, headers={"Authorization": f"Bearer {creds['api_key']}"})
            if r.status_code >= 400:
                raise HTTPException(status_code=r.status_code, detail=f"拉取失败: {r.text[:200]}")
            data = r.json().get("data") or []
        ids = [str(m.get("id", "")).strip() for m in data if m.get("id")]
        return {"ok": True, "id": pid, "count": len(ids), "models": ids[:80]}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"连接厂商失败: {e}")


@app.get("/admin/siliconflow", dependencies=[Depends(verify_auth)])
async def get_siliconflow_cfg():
    for p in list_providers_public():
        if p["id"] == "siliconflow":
            return {"ok": True, "configured": p["configured"], "masked": p["masked"], "base_url": p["base_url"]}
    return {"ok": True, "configured": False, "masked": "", "base_url": SF_BASE}


@app.post("/admin/siliconflow", dependencies=[Depends(verify_auth)])
async def set_siliconflow_cfg(body: Dict[str, Any]):
    k = str(body.get("api_key", "")).strip()
    if not k:
        raise HTTPException(status_code=400, detail="api_key cannot be empty")
    res = update_provider("siliconflow", api_key=k, enabled=True)
    return {"ok": True, **res}


@app.get("/v1/models", dependencies=[Depends(verify_auth)])
async def list_models():
    models = gpu.all_models()
    now = int(time.time())
    data = []
    for mid, info in sorted(models.items()):
        data.append({
            "id": mid,
            "object": "model",
            "created": now,
            "owned_by": info["backend"],
            "kind": info["kind"],
            "description": info.get("description", ""),
            "heavy_vram": info.get("heavy_vram", False),
            "provider_id": info.get("provider_id", "local"),
            "provider_name": info.get("provider_name", "本机 RTX 4060"),
            "label": info.get("label", ""),
            "badge": info.get("badge", ""),
        })
    return {"object": "list", "data": data}


def _parse_size(size_str: str):
    try:
        w, h = [int(x) for x in size_str.lower().split("x")]
        w = max(512, min(1536, (w // 64) * 64))
        h = max(512, min(1536, (h // 64) * 64))
        return w, h
    except Exception:
        return 1024, 1024


@app.post("/v1/chat/completions", dependencies=[Depends(verify_auth)])
async def chat_completions(req: ChatRequest):
    models = gpu.all_models()
    mdef = models.get(req.model)
    # Allow bare Ollama names too (e.g. "qwen2.5:7b" -> "ollama/qwen2.5:7b")
    if mdef is None and f"ollama/{req.model}" in models:
        mdef = models[f"ollama/{req.model}"]
    if mdef is None:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not found")
    if mdef["kind"] != "chat":
        raise HTTPException(status_code=400, detail=f"Model '{req.model}' is kind={mdef['kind']}, not chat")

    payload = req.model_dump(exclude_none=True)

    # Unified Multi-Provider Cloud OpenAI-Compatible Backend (0 Local GPU VRAM, bypasses gpu.lock!)
    if mdef["backend"] in ("cloud_openai", "siliconflow"):
        c_key = mdef.get("api_key") or load_sf_key()
        c_base = (mdef.get("base_url") or SF_BASE).rstrip("/")
        c_model = mdef.get("remote_model") or mdef.get("sf_model")
        pname = mdef.get("provider_name", "云端厂商")
        if not c_key:
            raise HTTPException(status_code=400, detail=f"尚未配置 {pname} API Key，请在「连接」页云端厂商中心填入")
        payload["model"] = c_model
        c_hdrs = {"Authorization": f"Bearer {c_key}", "Content-Type": "application/json"}
        if mdef.get("provider_id") == "openrouter":
            c_hdrs["HTTP-Referer"] = "https://github.com/zhongmo101/OmniStudio"
            c_hdrs["X-Title"] = "OmniStudio"
        if req.stream:
            async def _cloud_stream():
                async with httpx.AsyncClient(timeout=180) as client:
                    async with client.stream("POST", f"{c_base}/chat/completions", json=payload, headers=c_hdrs) as resp:
                        async for chunk in resp.aiter_bytes():
                            yield chunk
            return StreamingResponse(_cloud_stream(), media_type="text/event-stream")
        async with httpx.AsyncClient(timeout=180) as client:
            resp = await client.post(f"{c_base}/chat/completions", json=payload, headers=c_hdrs)
            if resp.status_code == 402:
                raise HTTPException(status_code=402, detail=f"{pname} 账号余额不足 (HTTP 402)，请前往官网充值/实名或在「连接」页切换其他厂商 Key")
            if resp.status_code >= 400:
                raise HTTPException(status_code=resp.status_code, detail=f"{pname} 调用失败: {resp.text[:240]}")
            return JSONResponse(status_code=resp.status_code, content=resp.json())

    if mdef["backend"] == "ollama":
        payload["model"] = mdef["ollama_name"]
        target_url = f"{OLLAMA_URL}/v1/chat/completions"
        if req.stream:
            async def _ollama_stream():
                async with gpu.lock:
                    await asyncio.to_thread(gpu._prepare_slot_sync, f"ollama:{mdef['ollama_name']}", False)
                    async with httpx.AsyncClient(timeout=300) as client:
                        async with client.stream("POST", target_url, json=payload) as resp:
                            async for chunk in resp.aiter_bytes():
                                yield chunk
            return StreamingResponse(_ollama_stream(), media_type="text/event-stream")
        async with gpu.lock:
            await asyncio.to_thread(gpu._prepare_slot_sync, f"ollama:{mdef['ollama_name']}", False)
            async with httpx.AsyncClient(timeout=300) as client:
                resp = await client.post(target_url, json=payload)
                return JSONResponse(status_code=resp.status_code, content=resp.json())

    # Local llama-server backend
    if req.stream:
        async def _llama_stream():
            async with gpu.lock:
                base = await asyncio.to_thread(gpu.ensure_llama_sync, mdef)
                async with httpx.AsyncClient(timeout=300) as client:
                    async with client.stream("POST", f"{base}/v1/chat/completions", json=payload) as resp:
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                gpu.last_used_ts = time.time()
        return StreamingResponse(_llama_stream(), media_type="text/event-stream")

    async with gpu.lock:
        base = await asyncio.to_thread(gpu.ensure_llama_sync, mdef)
        async with httpx.AsyncClient(timeout=300) as client:
            resp = await client.post(f"{base}/v1/chat/completions", json=payload)
            gpu.last_used_ts = time.time()
            return JSONResponse(status_code=resp.status_code, content=resp.json())


@app.post("/v1/images/generations", dependencies=[Depends(verify_auth)])
async def images_generations(req: ImageGenRequest, request: Request):
    models = gpu.all_models()
    mdef = models.get(req.model)
    if mdef is None or mdef["kind"] != "image":
        avail = [k for k, v in models.items() if v["kind"] == "image"]
        raise HTTPException(status_code=404, detail=f"Image model '{req.model}' not found. Available: {avail}")

    w, h = _parse_size(req.size or "1024x1024")
    seed = req.seed if req.seed is not None else random.randint(1, 2_000_000_000)

    # Unified Cloud Image Generation (0 Local GPU VRAM, bypasses gpu.lock!)
    if mdef["backend"] in ("cloud_image", "siliconflow_img"):
        c_key = mdef.get("api_key") or load_sf_key()
        c_base = (mdef.get("base_url") or SF_BASE).rstrip("/")
        c_model = mdef.get("remote_model") or mdef.get("sf_model")
        pname = mdef.get("provider_name", "云端生图")
        if not c_key:
            raise HTTPException(status_code=400, detail=f"尚未配置 {pname} API Key，请在「连接」页填入")
        t0 = time.time()
        gpu.set_img_progress(True, 25, f"正在调用 {pname} 云端生成（零本机显存）...", req.model, 12.0, t0)
        sf_body: Dict[str, Any] = {
            "model": c_model,
            "prompt": req.prompt,
            "image_size": f"{w}x{h}",
            "seed": seed,
            "batch_size": 1,
        }
        if req.negative_prompt:
            sf_body["negative_prompt"] = req.negative_prompt
        if req.steps:
            sf_body["num_inference_steps"] = req.steps
        try:
            async with httpx.AsyncClient(timeout=180) as client:
                resp = await client.post(
                    f"{c_base}/images/generations",
                    json=sf_body,
                    headers={"Authorization": f"Bearer {c_key}", "Content-Type": "application/json"},
                )
                if resp.status_code == 402:
                    raise HTTPException(status_code=402, detail=f"{pname} 账号余额不足 (HTTP 402)，请前往官网实名/充值或在「连接」页更换 Key")
                if resp.status_code >= 400:
                    raise HTTPException(status_code=resp.status_code, detail=f"{pname} 生图失败: {resp.text[:240]}")
                sd = resp.json()
                imgs = sd.get("images") or sd.get("data") or []
                if not imgs:
                    raise HTTPException(status_code=502, detail=f"{pname} 未返回图片结果")
                gpu.set_img_progress(True, 85, "正在下载云端高清成图...", req.model, 12.0, t0)
                first = imgs[0]
                out_path = OUTPUTS_DIR / f"cloud_{secrets.token_hex(5)}.png"
                if first.get("b64_json"):
                    out_path.write_bytes(base64.b64decode(first["b64_json"]))
                elif first.get("url"):
                    ir = await client.get(first["url"])
                    ir.raise_for_status()
                    out_path.write_bytes(ir.content)
                else:
                    raise HTTPException(status_code=502, detail=f"{pname} 返回格式异常")
        finally:
            gpu.set_img_progress(False, 100, "完成", req.model)
        elapsed = round(time.time() - t0, 2)
        base_url = str(request.base_url).rstrip("/")
        item: Dict[str, Any] = {
            "revised_prompt": req.prompt,
            "seed": seed,
            "size": f"{w}x{h}",
            "elapsed_s": elapsed,
            "url": f"{base_url}/outputs/{out_path.name}",
        }
        if req.response_format == "b64_json":
            item["b64_json"] = base64.b64encode(out_path.read_bytes()).decode("ascii")
        return {"created": int(time.time()), "model": req.model, "data": [item]}

    async with gpu.lock:
        t0 = time.time()
        if mdef["backend"] == "comfyui":
            out_path = await asyncio.to_thread(
                gpu.generate_comfy_image_sync,
                mdef["id"], req.prompt, req.negative_prompt or "", w, h, seed, req.steps
            )
        elif mdef["backend"] == "sd_cpp":
            out_path = await asyncio.to_thread(
                gpu.generate_sdcpp_image_sync,
                mdef, req.prompt, req.negative_prompt or "", w, h, seed, req.steps
            )
        else:
            raise HTTPException(status_code=500, detail=f"Unsupported image backend: {mdef['backend']}")
        elapsed = round(time.time() - t0, 2)

    base_url = str(request.base_url).rstrip("/")
    img_url = f"{base_url}/outputs/{out_path.name}"
    item: Dict[str, Any] = {
        "revised_prompt": req.prompt,
        "seed": seed,
        "size": f"{w}x{h}",
        "elapsed_s": elapsed,
        "url": img_url,
    }
    if req.response_format == "b64_json":
        item["b64_json"] = base64.b64encode(out_path.read_bytes()).decode("ascii")

    return {"created": int(time.time()), "model": req.model, "data": [item]}


@app.post("/v1/embeddings", dependencies=[Depends(verify_auth)])
async def embeddings(req: EmbeddingRequest):
    models = gpu.all_models()
    mdef = models.get(req.model)
    if mdef is None and f"ollama/{req.model}" in models:
        mdef = models[f"ollama/{req.model}"]
    if mdef is None or mdef["kind"] != "embedding":
        avail = [k for k, v in models.items() if v["kind"] == "embedding"]
        raise HTTPException(status_code=404, detail=f"Embedding model '{req.model}' not found. Available: {avail}")

    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts:
        raise HTTPException(status_code=400, detail="input cannot be empty")

    if mdef["backend"] == "ollama":
        async with gpu.lock:
            await asyncio.to_thread(gpu._prepare_slot_sync, f"ollama:{mdef['ollama_name']}", False)
            async with httpx.AsyncClient(timeout=120) as client:
                r = await client.post(
                    f"{OLLAMA_URL}/api/embed",
                    json={"model": mdef["ollama_name"], "input": texts, "keep_alive": "15m"},
                )
                r.raise_for_status()
                vecs = r.json()["embeddings"]
    else:
        async with gpu.lock:
            vecs = await asyncio.to_thread(gpu.embed_torch_sync, mdef, texts, req.input_type or "passage")

    data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]
    return {"object": "list", "model": req.model, "data": data, "usage": {"prompt_tokens": 0, "total_tokens": 0}}


@app.post("/v1/rerank", dependencies=[Depends(verify_auth)])
async def rerank(req: RerankRequest):
    models = gpu.all_models()
    mdef = models.get(req.model)
    if mdef is None or mdef["kind"] != "rerank":
        avail = [k for k, v in models.items() if v["kind"] == "rerank"]
        raise HTTPException(status_code=404, detail=f"Rerank model '{req.model}' not found. Available: {avail}")

    async with gpu.lock:
        scores = await asyncio.to_thread(gpu.rerank_torch_sync, req.query, req.documents)
    res = [
        {"index": i, "relevance_score": float(s), "document": {"text": req.documents[i]}}
        for i, s in enumerate(scores)
    ]
    res.sort(key=lambda x: -x["relevance_score"])

    if req.top_n:
        res = res[: req.top_n]
    return {"model": req.model, "results": res}


@app.post("/v1/kb/search", dependencies=[Depends(verify_auth)])
async def kb_search_proxy(body: Dict[str, Any]):
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{KB_V2_URL}/search", json=body)
        return JSONResponse(status_code=r.status_code, content=r.json())


@app.get("/v1/kb/status", dependencies=[Depends(verify_auth)])
async def kb_status_proxy():
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(f"{KB_V2_URL}/db_status")
        return JSONResponse(status_code=r.status_code, content=r.json())


# Background KB Maintenance Job Runner (Docling OCR / Incremental 2048d Vector Build)
_kb_job: Dict[str, Any] = {"proc": None, "name": None, "log_path": None, "started_at": None}


@app.get("/v1/kb/jobs", dependencies=[Depends(verify_auth)])
async def kb_jobs_status():
    proc = _kb_job.get("proc")
    running = proc is not None and proc.poll() is None
    log_tail = ""
    lp = _kb_job.get("log_path")
    if lp and Path(lp).exists():
        lines = Path(lp).read_text(encoding="utf-8", errors="ignore").splitlines()
        log_tail = "\n".join(lines[-35:])
    return {
        "ok": True,
        "running": running,
        "name": _kb_job.get("name"),
        "started_at": _kb_job.get("started_at"),
        "exit_code": None if running else (proc.poll() if proc else None),
        "log_tail": log_tail,
    }


@app.post("/v1/kb/jobs/start", dependencies=[Depends(verify_auth)])
async def kb_jobs_start(body: Dict[str, Any]):
    import subprocess

    if _kb_job.get("proc") is not None and _kb_job["proc"].poll() is None:
        raise HTTPException(status_code=409, detail=f"Job '{_kb_job['name']}' is already running")

    job_type = body.get("job_type", "")
    log_path = HUB_DIR / "logs" / f"kb_job_{int(time.time())}.log"
    if job_type == "index_scope":
        scope = (body.get("scope") or "").strip()
        model = (body.get("model") or "nemotron").strip()
        if scope not in ("yixue", "guji", "novels", "tcm_pdf", "av_transcript", "tianya_posts", "tianya_ebook", "tianya_pages", "pdf_books", "yiyao", "guyi", "pcb"):
            raise HTTPException(status_code=400, detail=f"Invalid scope: {scope}")
        cmd = [
            "~/生图/ComfyUI/venv/bin/python",
            "~/知识库/kb_v2/build_v2_index.py",
            "--model", model, "--scopes", scope, "--batch-size", "8",
        ]
        name = f"向量化 {scope} ({model})"
    elif job_type == "docling_tcm":
        book = (body.get("book") or "中医诊断学").strip()
        max_p = int(body.get("max_pages") or 50)
        cmd = [
            "~/agents-workspace/embed-venv/bin/python",
            "~/知识库/kb_v2/batch_docling_tcm.py",
            "--book", book, "--max-pages-per-book", str(max_p),
        ]
        name = f"Docling OCR: {book} (上限 {max_p} 页)"
    else:
        raise HTTPException(status_code=400, detail="Unsupported job_type (use index_scope or docling_tcm)")

    # Release Hub GPU before starting heavy KB job
    async with gpu.lock:
        await asyncio.to_thread(gpu.unload_all_sync, False)
        await asyncio.to_thread(gpu._pause_embed_service)

    logf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    _kb_job.update({"proc": proc, "name": name, "log_path": str(log_path), "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    return {"ok": True, "name": name, "pid": proc.pid, "log_path": str(log_path)}


@app.post("/v1/kb/jobs/stop", dependencies=[Depends(verify_auth)])
async def kb_jobs_stop():
    proc = _kb_job.get("proc")
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
    async with gpu.lock:
        await asyncio.to_thread(gpu._restore_embed_service)
    # Reload kb-vec-v2 indices in case new vectors were committed
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(f"{KB_V2_URL}/reload")
    except Exception:
        pass
    return {"ok": True, "message": "Job stopped, embed.service restored & KB v2 reloaded"}
