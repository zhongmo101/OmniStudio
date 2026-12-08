#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Provider Cloud AI Registry (2026 Edition) for OmniStudio Model API Hub.
Supports SiliconFlow, Zhipu BigModel, DeepSeek, Alibaba DashScope (Qwen),
Moonshot Kimi, OpenRouter, Google Gemini, and OpenAI / Custom OpenAI-compatible relays.
Includes live `/v1/models` sync per provider. All cloud calls bypass local RTX 4060 GPU lock (0 VRAM!).
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

HUB_DIR = Path.home() / "model_hub"
PROVIDERS_FILE = HUB_DIR / "cloud_providers.json"
LEGACY_SF_KEY_FILE = HUB_DIR / "siliconflow_key.txt"

PROVIDER_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "siliconflow",
        "name": "硅基流动 SiliconFlow",
        "tag": "免费过渡推荐（实测全通）",
        "base_url": "https://api.siliconflow.cn/v1",
        "chat_models": [
            {"id": "Qwen/Qwen3.5-9B", "label": "硅基 · Qwen3.5-9B", "badge": "2026免费", "desc": "2026 新一代轻量主力（实测秒回，零本机显存）"},
            {"id": "Qwen/Qwen3-8B", "label": "硅基 · Qwen3-8B", "badge": "长期免费", "desc": "官方长期免费主力 · 128K 上下文与思考模式（零显存）"},
            {"id": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "label": "硅基 · DeepSeek-R1 8B", "badge": "免费推理", "desc": "DeepSeek-R1 轻量蒸馏免费推理版，支持思考链（零显存）"},
            {"id": "THUDM/GLM-4-9B-0414", "label": "硅基 · 智谱 GLM-4 9B", "badge": "长期免费", "desc": "智谱 9B 免费对话与代码模型（零显存）"},
            {"id": "THUDM/GLM-Z1-9B-0414", "label": "硅基 · 智谱 GLM-Z1 9B", "badge": "免费推理", "desc": "智谱 Z1 9B 免费推理模型（零显存）"},
            {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "硅基 · Qwen2.5-7B", "badge": "长期免费", "desc": "经典免费轻量模型，首字延迟极低（零显存）"},
            {"id": "tencent/Hunyuan-MT-7B", "label": "硅基 · 混元翻译 MT-7B", "badge": "免费翻译", "desc": "腾讯混元专精多语言高质量翻译模型（零显存）"},
        ],
        "image_models": [
            {"id": "Kwai-Kolors/Kolors", "label": "硅基 · 快手可图 Kolors", "badge": "官方免费", "desc": "官方免费中文文生图模型，零本机显存占用"},
        ],
    },
    {
        "id": "zhipu",
        "name": "智谱清言 BigModel (GLM)",
        "tag": "GLM-5.3 + 永久免费 Flash",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "chat_models": [
            {"id": "glm-4-flash", "label": "智谱 · GLM-4-Flash", "badge": "永久免费", "desc": "智谱官方永久免费高速中文大模型（零显存）"},
            {"id": "glm-4v-flash", "label": "智谱 · GLM-4V-Flash 识图", "badge": "免费识图", "desc": "智谱官方永久免费视觉识图模型，支持上传图片（零显存）"},
            {"id": "glm-5.3-flash", "label": "智谱 · GLM-5.3-Flash", "badge": "2026高速", "desc": "2026 新一代高性价比多模态高速模型（零显存）"},
            {"id": "glm-5.3", "label": "智谱 · GLM-5.3 旗舰", "badge": "2026旗舰", "desc": "2026 智谱 1M 上下文长程编程与智能体旗舰"},
        ],
        "image_models": [],
    },
    {
        "id": "deepseek",
        "name": "DeepSeek 官方",
        "tag": "V4.1 Flash / V4 Pro",
        "base_url": "https://api.deepseek.com/v1",
        "chat_models": [
            {"id": "deepseek-chat", "label": "DeepSeek · Chat (默认)", "badge": "官方主力", "desc": "DeepSeek 官方主力对话模型，中文写作与代码全能"},
            {"id": "deepseek-reasoner", "label": "DeepSeek · Reasoner 推理", "badge": "深度思考", "desc": "DeepSeek 官方深度思考链推理，适合复杂考据与数学"},
            {"id": "deepseek-flash", "label": "DeepSeek · V4.1 Flash", "badge": "2026多模态", "desc": "2026 原生图文多模态 1M 上下文极速版"},
            {"id": "deepseek-v4-pro", "label": "DeepSeek · V4 Pro 旗舰", "badge": "2026旗舰", "desc": "2026 DeepSeek 顶级代码、逻辑与 Agent 旗舰"},
        ],
        "image_models": [],
    },
    {
        "id": "dashscope",
        "name": "阿里通义千问 DashScope",
        "tag": "Qwen4 Max / Qwen3.8",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "chat_models": [
            {"id": "qwen3.8-max", "label": "通义 · Qwen3.8 Max", "badge": "2026主力", "desc": "2026 通义千问高性价比综合旗舰模型"},
            {"id": "qwen4-max", "label": "通义 · Qwen4 Max 旗舰", "badge": "2026顶配", "desc": "2026 阿里新一代多模态前沿旗舰模型"},
            {"id": "qwen-plus", "label": "通义 · Qwen-Plus", "badge": "均衡", "desc": "通义千问长文本与日常均衡主力"},
            {"id": "qwen-vl-max", "label": "通义 · Qwen-VL-Max 识图", "badge": "旗舰识图", "desc": "旗舰级视觉识图、OCR 与图表解析模型"},
        ],
        "image_models": [],
    },
    {
        "id": "moonshot",
        "name": "月之暗面 Kimi",
        "tag": "Kimi K3.1 Pro (1M)",
        "base_url": "https://api.moonshot.cn/v1",
        "chat_models": [
            {"id": "kimi-k3.1-pro", "label": "Kimi · K3.1 Pro", "badge": "2026旗舰", "desc": "2026 1M 上下文原生视觉与深度研究旗舰"},
            {"id": "kimi-k3.1-pro-highspeed", "label": "Kimi · K3.1 极速版", "badge": "高速", "desc": "K3.1 Pro 高吞吐低延迟加速版本"},
            {"id": "kimi-latest", "label": "Kimi · Latest 自适应", "badge": "长文本", "desc": "Kimi 智能长文本与文件总结模型"},
        ],
        "image_models": [],
    },
    {
        "id": "openrouter",
        "name": "OpenRouter (全球模型聚合)",
        "tag": "多款 :free 免费模型",
        "base_url": "https://openrouter.ai/api/v1",
        "chat_models": [
            {"id": "deepseek/deepseek-r1:free", "label": "OpenRouter · DeepSeek-R1", "badge": "免费", "desc": "OpenRouter 免费 DeepSeek-R1 满血推理（零显存）"},
            {"id": "google/gemini-2.0-flash-exp:free", "label": "OpenRouter · Gemini Flash", "badge": "免费识图", "desc": "OpenRouter 免费多模态 Gemini Flash"},
            {"id": "meta-llama/llama-3.3-70b-instruct:free", "label": "OpenRouter · Llama-3.3 70B", "badge": "免费70B", "desc": "OpenRouter 免费 70B 开源大模型"},
            {"id": "anthropic/claude-sonnet-4", "label": "OpenRouter · Claude Sonnet 4", "badge": "旗舰", "desc": "顶级编程与深度长文模型（需额度）"},
        ],
        "image_models": [],
    },
    {
        "id": "gemini",
        "name": "Google Gemini 官方",
        "tag": "Gemini 4 / 3.8 Flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "chat_models": [
            {"id": "gemini-3.8-flash", "label": "Gemini · 3.8 Flash", "badge": "2026高速", "desc": "2026 高性价比可调思考模式高速多模态模型"},
            {"id": "gemini-4-hydrogen", "label": "Gemini · 4 Hydrogen", "badge": "2026日常", "desc": "2026 日常编码与极速智能体主力模型"},
            {"id": "gemini-4-carbon", "label": "Gemini · 4 Carbon 旗舰", "badge": "2026顶配", "desc": "2026 1M 上下文顶级深度推理与科研旗舰"},
            {"id": "gemini-2.5-flash", "label": "Gemini · 2.5 Flash", "badge": "经典", "desc": "稳定高速多模态思考模型"},
        ],
        "image_models": [],
    },
    {
        "id": "openai",
        "name": "OpenAI / 自定义中转站",
        "tag": "GPT-6.2 / 任意中转站",
        "base_url": "https://api.openai.com/v1",
        "chat_models": [
            {"id": "gpt-6.2-sol", "label": "OpenAI · GPT-6.2 Sol", "badge": "2026主力", "desc": "2026 高效编程与 Agent 主力模型"},
            {"id": "gpt-6.2-astra", "label": "OpenAI · GPT-6.2 Astra", "badge": "2026旗舰", "desc": "2026 OpenAI 顶级复杂项目与研究旗舰"},
            {"id": "gpt-6-luna", "label": "OpenAI · GPT-6 Luna", "badge": "轻量极速", "desc": "2026 轻量低延迟日常高频模型"},
            {"id": "gpt-4o-mini", "label": "OpenAI · GPT-4o Mini", "badge": "兼容", "desc": "通用兼容轻量多模态模型"},
        ],
        "image_models": [],
    },
]

PRESET_BY_ID = {p["id"]: p for p in PROVIDER_PRESETS}


def _mask_key(k: str) -> str:
    k = (k or "").strip()
    if not k:
        return ""
    if len(k) <= 10:
        return "已配置"
    return f"{k[:6]}...{k[-4:]}"


def load_store() -> Dict[str, Dict[str, Any]]:
    store: Dict[str, Dict[str, Any]] = {}
    if PROVIDERS_FILE.exists():
        try:
            store = json.loads(PROVIDERS_FILE.read_text(encoding="utf-8"))
        except Exception:
            store = {}
    if "siliconflow" not in store and LEGACY_SF_KEY_FILE.exists():
        k = LEGACY_SF_KEY_FILE.read_text(encoding="utf-8").strip()
        if k:
            store["siliconflow"] = {
                "api_key": k,
                "base_url": PRESET_BY_ID["siliconflow"]["base_url"],
                "enabled": True,
                "custom_models": [],
            }
            save_store(store)
    return store


def save_store(store: Dict[str, Dict[str, Any]]):
    HUB_DIR.mkdir(parents=True, exist_ok=True)
    PROVIDERS_FILE.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(PROVIDERS_FILE, 0o600)


def list_providers_public() -> List[Dict[str, Any]]:
    store = load_store()
    out = []
    for p in PROVIDER_PRESETS:
        pid = p["id"]
        saved = store.get(pid, {})
        key = (saved.get("api_key") or "").strip()
        out.append({
            "id": pid,
            "name": p["name"],
            "tag": p["tag"],
            "base_url": saved.get("base_url") or p["base_url"],
            "default_base_url": p["base_url"],
            "configured": bool(key),
            "masked": _mask_key(key),
            "enabled": bool(saved.get("enabled", True)) if key else False,
            "custom_models": saved.get("custom_models") or [],
            "chat_count": len(p["chat_models"]) + len(saved.get("custom_models") or []),
            "image_count": len(p["image_models"]),
        })
    return out


def update_provider(pid: str, api_key: Optional[str] = None, base_url: Optional[str] = None,
                    enabled: Optional[bool] = None, custom_models: Optional[List[str]] = None,
                    clear_key: bool = False) -> Dict[str, Any]:
    if pid not in PRESET_BY_ID:
        raise ValueError(f"Unknown provider: {pid}")
    store = load_store()
    cur = dict(store.get(pid, {
        "api_key": "",
        "base_url": PRESET_BY_ID[pid]["base_url"],
        "enabled": True,
        "custom_models": [],
    }))
    if clear_key:
        cur["api_key"] = ""
        cur["enabled"] = False
    elif api_key is not None and api_key.strip():
        cur["api_key"] = api_key.strip()
        if enabled is None:
            cur["enabled"] = True
    if base_url is not None and base_url.strip():
        cur["base_url"] = base_url.strip().rstrip("/")
    if enabled is not None:
        cur["enabled"] = bool(enabled)
    if custom_models is not None:
        cur["custom_models"] = [m.strip() for m in custom_models if m.strip()]
    store[pid] = cur
    save_store(store)
    if pid == "siliconflow" and cur.get("api_key"):
        LEGACY_SF_KEY_FILE.write_text(cur["api_key"] + "\n", encoding="utf-8")
        os.chmod(LEGACY_SF_KEY_FILE, 0o600)
    return {
        "id": pid,
        "configured": bool(cur.get("api_key")),
        "masked": _mask_key(cur.get("api_key", "")),
        "enabled": bool(cur.get("enabled")),
        "base_url": cur.get("base_url"),
    }


def get_provider_credentials(pid: str) -> Optional[Dict[str, str]]:
    if pid not in PRESET_BY_ID:
        return None
    store = load_store()
    saved = store.get(pid, {})
    key = (saved.get("api_key") or "").strip()
    if not key:
        return None
    return {
        "api_key": key,
        "base_url": (saved.get("base_url") or PRESET_BY_ID[pid]["base_url"]).rstrip("/"),
    }


def build_cloud_catalog() -> Dict[str, Dict[str, Any]]:
    """Build catalog entries ONLY for providers that are configured & enabled."""
    store = load_store()
    cat: Dict[str, Dict[str, Any]] = {}
    for p in PROVIDER_PRESETS:
        pid = p["id"]
        saved = store.get(pid, {})
        key = (saved.get("api_key") or "").strip()
        if not key or not saved.get("enabled", True):
            continue
        base_url = (saved.get("base_url") or p["base_url"]).rstrip("/")
        prefix = "sf" if pid == "siliconflow" else f"cloud/{pid}"

        for m in p["chat_models"]:
            mid = f"{prefix}/{m['id']}"
            cat[mid] = {
                "id": mid,
                "kind": "chat",
                "backend": "cloud_openai",
                "provider_id": pid,
                "provider_name": p["name"],
                "base_url": base_url,
                "api_key": key,
                "remote_model": m["id"],
                "label": m["label"],
                "badge": m["badge"],
                "heavy_vram": False,
                "description": m["desc"],
            }
        for cm in saved.get("custom_models") or []:
            mid = f"{prefix}/{cm}"
            if mid not in cat:
                cat[mid] = {
                    "id": mid,
                    "kind": "chat",
                    "backend": "cloud_openai",
                    "provider_id": pid,
                    "provider_name": p["name"],
                    "base_url": base_url,
                    "api_key": key,
                    "remote_model": cm,
                    "label": f"{p['name'].split()[0]} · {cm}",
                    "badge": "同步/自定",
                    "heavy_vram": False,
                    "description": f"{p['name']} 模型 {cm}（零显存）",
                }
        for im in p["image_models"]:
            mid = f"sf-img/{im['id']}" if pid == "siliconflow" else f"cloud-img/{pid}/{im['id']}"
            cat[mid] = {
                "id": mid,
                "kind": "image",
                "backend": "cloud_image",
                "provider_id": pid,
                "provider_name": p["name"],
                "base_url": base_url,
                "api_key": key,
                "remote_model": im["id"],
                "label": im["label"],
                "badge": im["badge"],
                "default_steps": 20,
                "heavy_vram": False,
                "description": im["desc"],
            }
    return cat
