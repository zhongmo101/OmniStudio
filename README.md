# OmniStudio

> **Local & Public-Net All-in-One AI Workstation** — Unified OpenAI-Compatible Model API Hub (8 GB VRAM Mutex Scheduler) + Multimodal Vector Knowledge Base v2 + Porcelain/Obsidian Flagship Web, Desktop & Zero-Gradle Android App.

OmniStudio 是一套面向消费级单卡（如 **8 GB 显存 RTX 4060**）打造的全栈本地 + 公网 AI 工作站：集成了统一 OpenAI 兼容模型网关、多模态 2048 维知识库检索与精排引擎，以及一套「晨雾瓷白 / 曜石暖炭」双主题响应式旗舰客户端（同时驱动 **Web 控制台**、**Linux 桌面独立应用** 与 **零 Gradle 原生 Android APK**）。

---

## 核心特性 (Features)

### 1. 统一模型 API 聚合网关 (`model_hub/`)
- **8 GB 显存单槽互斥调度 (`GPUManager`)**：在同一张 8 GB 显卡上自动协调 `llama.cpp`（GGUF 聊天与视觉模型）、`ComfyUI`、`sd.cpp`（Qwen-Image 2.1 INT8）与孤立 CUDA 进程运行的 `Nemotron-3.5-Embed-1B + Nemotron-3.5-Rerank-1B` 双模型共驻检索槽，切换毫秒级释放显存，闲置自动归零（待机显存 < 400 MiB）。
- **零显存云端混合路由（SiliconFlow 硅基流动适配）**：无缝融合硅基流动免费对话模型（`Qwen3-8B` / `DeepSeek-R1-0528-Qwen3-8B` / `GLM-4-9B-0414` / `GLM-Z1-9B-0414` / `Qwen2.5-7B`）与免费生图模型（`Kwai-Kolors/Kolors`），直接绕开本机 GPU 锁，后台刷库期间依然可零显存流畅对话与出图。
- **公网就绪与鉴权隔离**：固定 Bearer API Key 保护全部 `/v1/*` 与 `/admin/*` 接口，支持反向代理 HTTPS（Cloudflare Tunnel / FRP / Nginx）与自定义附加请求头（如 Cloudflare Access）。

### 2. 解耦式多模态知识库 v2 (`kb_v2/`)
- **三层解耦架构**：标准 SQLite 语料库（`kb_corpus.db`）与向量索引（`indices/<model_id>.db`，`float16` 存储）完全解耦，未来切换新模型无需重新解析原始文件。
- **双旗舰检索与精排**：默认采用 `Nemotron-3.5-Embed-1B`（2048 维文本+图文）+ `Nemotron-3.5-Rerank-1B`（跨模态精排）双模型共驻，兼容零显存 SQLite FTS5 全文召回与断点续跑后台增量向量化 / `Granite-Docling-V2` PDF OCR / `Nemotron ASR` 音视频转写。

### 3. 三端统一旗舰 UI (`model_hub/static/index.html` / `desktop/` / `android/`)
- **双主题编辑感美学**：默认「晨雾瓷白 · Porcelain Editorial」与夜间「曜石暖炭 · Obsidian Studio」一键切换（Android 端状态栏与导航栏同步变色），100% 定制矢量 SVG 图标。
- **零原生下拉框体验**：全站定制卡片式底部抽屉（手机端）/ 磨砂浮层（桌面端）模型与参数选择器，支持分组、能力标签与快速筛选。
- **沉浸式知识库精读器**：点击任意检索结果方框弹出全屏/居中书籍精读界面，支持关键词高亮、字号调节（`A-`/`A+`）、上下翻条、**「全部精读」连贯浏览**与**「全部发给 AI 总结」**。
- **侧滑全文历史会话**：支持按会话标题或聊天正文全文实时检索、本地持久保存多达 80 组会话。
- **零 Gradle 极速 Android 构建器 (`android/build_apk.py`)**：直接调用 Android SDK `aapt2 + javac + d8 + zipalign + apksigner`，4 秒编译签名（内置原生 `OmniAndroid` 零 CORS 网络桥、自签名 HTTPS 开关与相册直存）。

---

## 目录结构

```text
OmniStudio/
├── model_hub/              # 统一 OpenAI 兼容模型网关 (FastAPI, 默认 :8800)
│   ├── server.py           # /v1/chat/completions, /v1/images/generations, /v1/embeddings, /v1/rerank, /v1/kb/*
│   ├── gpu_manager.py      # 8GB VRAM 单槽互斥调度器 + SiliconFlow 云端路由
│   ├── comfy_workflows.py  # ComfyUI 多架构生图工作流封装
│   ├── embed_worker.py     # 孤立 CUDA 子进程（Nemotron Embed + Rerank 双模型共驻）
│   └── static/index.html   # 三端共用的 v3.3 旗舰前端界面
├── kb_v2/                  # 解耦式多模态知识库 v2 引擎 (默认 :8779)
│   ├── schema.py           # 语料库与元数据 Schema
│   ├── model_gateway.py    # 可插拔 Embedding / Rerank 模型适配层
│   ├── build_corpus.py     # 全量清洗、去重与分块构建
│   ├── build_v2_index.py   # 断点续跑 float16 向量索引构建器
│   ├── kb_v2_server.py     # 混合检索与 Nemotron 精排 HTTP 服务
│   ├── ingest_asr.py       # 音视频 ASR 转写流水线
│   ├── ingest_docling.py   # 扫描版 PDF Docling V2 OCR 解析
│   ├── batch_docling_tcm.py# 批量可续跑 PDF 解析脚本
│   └── run_full_backfill.py# 持久化后台全库自动补刷守护脚本
├── desktop/                # Linux 桌面独立应用启动器
│   ├── launch.sh           # 生成 chmod 600 本机应用页并以独立窗口启动
│   └── icon.png            # OmniStudio 品牌图标
├── android/                # 零 Gradle 原生 Android APK 工程
│   ├── AndroidManifest.xml
│   ├── build_apk.py        # 4 秒原生构建与 v2/v3 签名脚本
│   ├── src/com/omnistudio/mobile/MainActivity.java
│   ├── assets/app.html
│   └── res/
└── requirements.txt
```

---

## 快速开始 (Quick Start)

### 1. 安装依赖并启动统一网关

```bash
pip install -r requirements.txt

# 可选环境变量
export OMNI_MODELS_DIR="$HOME/models"
export OMNI_KB_ROOT="$HOME/knowledge_base"

# 启动统一模型网关（首次启动会在 ~/model_hub/api_key.txt 自动生成随机 Bearer Key）
cd model_hub
uvicorn server:app --host 0.0.0.0 --port 8800 --proxy-headers --forwarded-allow-ips="*"
```

### 2. 配置硅基流动（可选 · 零显存免费云端过渡）
启动网关后，在客户端 **「连接」页** 底部填入你的 SiliconFlow API Key（或写入 `~/model_hub/siliconflow_key.txt`，权限 `600`），即可在对话与生图模型列表中直接使用云端免费模型。

### 3. 启动桌面应用 / 编译 Android APK

```bash
# Linux 桌面独立窗口启动
bash desktop/launch.sh

# 编译 Android APK（需安装 Android SDK build-tools 36 & JDK 11+）
export ANDROID_HOME="$HOME/Android/Sdk"
export OMNI_KEYSTORE_PASS="your-keystore-password"
python3 android/build_apk.py
```

---

## 安全与隐私说明

- 仓库中**不包含任何 API Key、签名密钥库（`.keystore`）、个人语料数据库或本地生成图片**。
- 生产公网暴露（Cloudflare Tunnel / FRP / Nginx）时，公网 `GET /` 页面不会下发本机 `api_key.txt`，请务必使用 HTTPS 与强随机 Bearer Key。

## License

MIT
