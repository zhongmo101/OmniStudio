#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
L2 Pluggable Model Gateway for kb_v2
Unified adapter layer so the corpus layer (kb_corpus.db) and vector index builder
are 100% decoupled from any specific Embedding or Rerank model.
"""

import gc
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from schema import find_ext_model_root

EMBED_MODEL_BASE = find_ext_model_root() / "Embedding"


def vram_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return int(out.splitlines()[0])


class BaseEmbedder:
    model_id: str = "base"
    dim: int = 0
    supports_image: bool = False

    def embed_passages(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        raise NotImplementedError

    def embed_queries(self, queries: List[str], batch_size: int = 8) -> np.ndarray:
        raise NotImplementedError

    def embed_images(self, image_paths: List[Path], captions: Optional[List[str]] = None) -> np.ndarray:
        raise NotImplementedError

    def close(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class BgeM3OllamaEmbedder(BaseEmbedder):
    model_id = "bge_m3_1024d"
    dim = 1024
    supports_image = False

    def __init__(self, endpoint: str = "http://127.0.0.1:11434/api/embed"):
        self.endpoint = endpoint

    def _call(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            part = [t[:3000] for t in texts[i:i + batch_size]]
            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps({"model": "bge-m3", "input": part, "keep_alive": "15m"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            vecs.extend(d["embeddings"])
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def embed_passages(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        return self._call(texts, batch_size=batch_size)

    def embed_queries(self, queries: List[str], batch_size: int = 16) -> np.ndarray:
        return self._call(queries, batch_size=batch_size)


class NemotronEmbedder(BaseEmbedder):
    model_id = "nemotron_3_5_embed_2048d"
    dim = 2048
    supports_image = True

    def __init__(self, model_path: Optional[str] = None, max_len: int = 1024):
        from transformers import AutoModel, AutoProcessor

        self.model_path = model_path or str(EMBED_MODEL_BASE / "Nemotron-3.5-Embed-1B")
        self.max_len = max_len
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            self.model_path, dtype=torch.bfloat16, trust_remote_code=True
        ).to("cuda:0").eval()

    def _embed_one(self, prefix: str, text: Optional[str] = None, image: Optional[Image.Image] = None) -> np.ndarray:
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        if text is not None:
            content.append({"type": "text", "text": text[:2400]})
        inputs = self.processor.apply_chat_template(
            [{"role": "system", "content": prefix}, {"role": "user", "content": content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_len,
        ).to("cuda:0")
        if inputs.get("pixel_values") is not None:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            emb = (hidden * mask).sum(1) / mask.sum(1)
            return F.normalize(emb.float(), dim=-1).cpu().numpy()[0]

    def _embed_batch(self, prefix: str, texts: List[str], batch_size: int = 8) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            convs = [
                [{"role": "system", "content": prefix}, {"role": "user", "content": [{"type": "text", "text": t[:2000]}]}]
                for t in batch
            ]
            try:
                inputs = self.processor.apply_chat_template(
                    convs,
                    tokenize=True,
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_dict=True,
                    return_tensors="pt",
                ).to("cuda:0")
                with torch.inference_mode():
                    hidden = self.model(**inputs).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    emb = (hidden * mask).sum(1) / mask.sum(1)
                    out.append(F.normalize(emb.float(), dim=-1).cpu().numpy())
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                out.append(np.stack([self._embed_one(prefix, text=t) for t in batch]))
        return np.vstack(out)

    def embed_passages(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        return self._embed_batch("passage:", texts, batch_size=batch_size)

    def embed_queries(self, queries: List[str], batch_size: int = 8) -> np.ndarray:
        return self._embed_batch("query:", queries, batch_size=batch_size)

    def embed_images(self, image_paths: List[Path], captions: Optional[List[str]] = None) -> np.ndarray:
        out = []
        for idx, p in enumerate(image_paths):
            im = Image.open(p).convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            cap = captions[idx] if captions and captions[idx] else None
            out.append(self._embed_one("passage:", text=cap, image=im))
        return np.stack(out)

    def close(self):
        del self.model, self.processor
        super().close()


class Qwen3VLEmbedder(BaseEmbedder):
    model_id = "qwen3_vl_embed_2048d"
    dim = 2048
    supports_image = True

    def __init__(self, model_path: Optional[str] = None, max_len: int = 1024):
        from transformers import AutoModel, AutoProcessor

        self.model_path = model_path or str(EMBED_MODEL_BASE / "Qwen3-VL-Embedding-2B")
        self.max_len = max_len
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            self.model_path, dtype=torch.bfloat16, trust_remote_code=True
        ).to("cuda:0").eval()

    def _embed_one(self, instruction: str, text: Optional[str] = None, image: Optional[Image.Image] = None) -> np.ndarray:
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        if text is not None:
            content.append({"type": "text", "text": text[:2400]})
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": content},
        ]
        txt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        if image is not None:
            inputs = self.processor(text=[txt], images=[image], padding=True, truncation=True,
                                    max_length=self.max_len, return_tensors="pt").to("cuda:0")
        else:
            inputs = self.processor(text=[txt], padding=True, truncation=True,
                                    max_length=self.max_len, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            hs = self.model(**inputs).last_hidden_state
            seq_len = inputs["attention_mask"].sum(dim=1) - 1
            emb = hs[torch.arange(hs.size(0), device=hs.device), seq_len]
            return F.normalize(emb.float(), dim=-1).cpu().numpy()[0]

    def embed_passages(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        return np.stack([self._embed_one("Represent the user's input.", text=t) for t in texts])

    def embed_queries(self, queries: List[str], batch_size: int = 8) -> np.ndarray:
        return np.stack([self._embed_one("Retrieve relevant documents for the query.", text=q) for q in queries])

    def embed_images(self, image_paths: List[Path], captions: Optional[List[str]] = None) -> np.ndarray:
        out = []
        for idx, p in enumerate(image_paths):
            im = Image.open(p).convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            cap = captions[idx] if captions and captions[idx] else None
            out.append(self._embed_one("Represent the user's input.", text=cap, image=im))
        return np.stack(out)

    def close(self):
        del self.model, self.processor
        super().close()


class BgeRerankerService:
    """Calls running embed.service /rerank (BAAI/bge-reranker-v2-m3) or loads locally if requested."""
    model_id = "bge_reranker_v2_m3"
    supports_image = False

    def __init__(self, endpoint: str = "http://127.0.0.1:9091/rerank", local: bool = False):
        self.endpoint = endpoint
        self.local = local
        self.model = None
        self.tok = None
        if local:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3", local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                "BAAI/bge-reranker-v2-m3", dtype=torch.bfloat16, local_files_only=True
            ).to("cuda:0").eval()

    def score_texts(self, query: str, docs: List[str]) -> List[float]:
        if self.local:
            pairs = [[query, d[:1800]] for d in docs]
            scores = []
            for i in range(0, len(pairs), 16):
                batch = pairs[i:i + 16]
                inp = self.tok(batch, padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    logits = self.model(**inp).logits.squeeze(-1).float().cpu().tolist()
                if isinstance(logits, float):
                    logits = [logits]
                scores.extend(logits)
            return scores
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps({"query": query, "documents": [d[:1800] for d in docs]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.load(r)
        # Map back in original index order
        out = [0.0] * len(docs)
        for it in d.get("results", []):
            out[int(it["index"])] = float(it["relevance_score"])
        return out

    def close(self):
        if self.model is not None:
            del self.model, self.tok
            gc.collect()
            torch.cuda.empty_cache()


class NemotronReranker:
    model_id = "nemotron_3_5_rerank_1b"
    supports_image = True

    def __init__(self, model_path: Optional[str] = None):
        from transformers import AutoModelForSequenceClassification, AutoProcessor

        self.model_path = model_path or str(EMBED_MODEL_BASE / "Nemotron-3.5-Rerank-1B")
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path, trust_remote_code=True, dtype=torch.bfloat16
        ).to("cuda:0").eval()

    def score_one(self, query: str, text: Optional[str] = None, image: Optional[Image.Image] = None) -> float:
        doc_content = []
        if image is not None:
            doc_content.append({"type": "image", "image": image})
        if text is not None:
            doc_content.append({"type": "text", "text": text[:1800]})
        inputs = self.processor.apply_chat_template(
            [
                {"role": "query", "content": [{"type": "text", "text": query}]},
                {"role": "document", "content": doc_content},
            ],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to("cuda:0")
        if inputs.get("pixel_values") is not None:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        with torch.inference_mode():
            return float(self.model(**inputs).logits.squeeze().float().item())

    def score_texts(self, query: str, docs: List[str]) -> List[float]:
        return [self.score_one(query, text=d) for d in docs]

    def score_images(self, query: str, image_paths: List[Path]) -> List[float]:
        out = []
        for p in image_paths:
            im = Image.open(p).convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            out.append(self.score_one(query, image=im))
        return out

    def close(self):
        del self.model, self.processor
        gc.collect()
        torch.cuda.empty_cache()


def create_embedder(name: str) -> BaseEmbedder:
    name = name.lower()
    if name in ("bge-m3", "bge_m3", "bgem3"):
        return BgeM3OllamaEmbedder()
    if name in ("nemotron", "nemotron-3.5-embed", "nemotron_embed"):
        return NemotronEmbedder()
    if name in ("qwen3vl", "qwen3-vl-embed", "qwen3vl_embed"):
        return Qwen3VLEmbedder()
    raise ValueError(f"Unknown embedder: {name}")
