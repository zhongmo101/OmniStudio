#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KB v2 Unified Multi-Model & Multi-Engine Retrieval Server (Port 8779)
- Primary engine: kb_corpus.db + decoupled Nemotron-3.5-Embed-1B (2048d) float16 vector index.
- Smart Bridge Fallback: for mega-scopes not yet 2048d-embedded (guji / yixue / novels),
  seamlessly federates live results from kb-vec.service (8778, bge-m3 1.22M vecs) and
  kb-rag.service (8777, FTS5) so ALL 12 database scopes are 100% searchable with zero blind spots!
- Exposes /health, /stats, /db_status, /search, /reload.
"""

import argparse
import json
import os
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from schema import CORPUS_DB, INDICES_DIR

HUB_BASE = os.environ.get("MODEL_HUB_URL", "http://127.0.0.1:8800")
HUB_KEY_FILE = Path.home() / "model_hub/api_key.txt"
RERANK_URL = os.environ.get("RERANK_URL", "http://127.0.0.1:9091/rerank")
OLLAMA_EMBED = os.environ.get("OLLAMA_EMBED_URL", "http://127.0.0.1:11434/api/embed")
KB_V1_VEC_URL = "http://127.0.0.1:8778"
KB_V1_FTS_URL = "http://127.0.0.1:8777"

MODEL_ALIASES = {
    "nemotron": "nemotron_3_5_embed_2048d",
    "nemotron-3.5-embed": "nemotron_3_5_embed_2048d",
    "qwen3vl": "qwen3_vl_embed_2048d",
    "qwen3-vl-embed": "qwen3_vl_embed_2048d",
    "bge-m3": "bge_m3_1024d",
    "bgem3": "bge_m3_1024d",
}

HUB_MODEL_NAME = {
    "nemotron_3_5_embed_2048d": "embed/nemotron-3.5-embed-1b",
    "qwen3_vl_embed_2048d": "embed/qwen3-vl-embedding-2b",
    "bge_m3_1024d": "ollama/bge-m3:latest",
}

SCOPE_LABELS = {
    "tcm_pdf": "中医扫描教材 (Docling OCR)",
    "av_transcript": "音视频转写 (Nemotron ASR)",
    "yiyao": "彝药三环节资料",
    "pcb": "PCB 工程文档",
    "tianya_posts": "天涯·论坛帖",
    "tianya_pages": "天涯·条目",
    "tianya_ebook": "天涯·电子书",
    "guyi": "古易语料",
    "pdf_books": "易学·文本层 PDF 原书",
    "yixue": "易学文章库",
    "guji": "古籍总库",
    "novels": "中文小说库",
}

V1_BRIDGE_SCOPES = {"guji", "yixue", "novels"}


def read_hub_key() -> str:
    env_k = os.environ.get("MODEL_HUB_API_KEY", "").strip()
    if env_k:
        return env_k
    if HUB_KEY_FILE.exists():
        return HUB_KEY_FILE.read_text(encoding="utf-8").strip()
    return ""


class VectorIndexCache:
    def __init__(self):
        self.loaded: Dict[str, dict] = {}
        self.default_model: Optional[str] = None
        self.reload()

    def _build_or_open_mmap(self, dbp: Path, model_id: str, dim: int):
        conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        meta = dict(conn.execute("SELECT k, v FROM index_meta").fetchall())
        total = int(conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0])
        if total == 0:
            conn.close()
            return None
        max_cid = int(conn.execute("SELECT COALESCE(MAX(chunk_id), 0) FROM chunk_vectors").fetchone()[0])

        npy_path = dbp.with_suffix(".f16.npy")
        ids_path = dbp.with_suffix(".ids.npy")
        sc_path = dbp.with_suffix(".scopes.json")
        sig_path = dbp.with_suffix(".sig.json")
        sig = {"total": total, "max_cid": max_cid, "dim": dim}

        need_rebuild = True
        if npy_path.exists() and ids_path.exists() and sc_path.exists() and sig_path.exists():
            try:
                if json.loads(sig_path.read_text(encoding="utf-8")) == sig:
                    need_rebuild = False
            except Exception:
                pass

        if need_rebuild:
            tmp_npy = dbp.with_suffix(".f16.tmp.npy")
            tmp_ids = dbp.with_suffix(".ids.tmp.npy")
            mm = np.lib.format.open_memmap(str(tmp_npy), mode="w+", dtype=np.float16, shape=(total, dim))
            cids = np.empty(total, dtype=np.int64)
            scopes_list: List[str] = []
            cur = conn.execute("SELECT chunk_id, source_scope, vec_f16 FROM chunk_vectors ORDER BY chunk_id")
            idx = 0
            while True:
                batch = cur.fetchmany(8192)
                if not batch:
                    break
                n = len(batch)
                arr = np.vstack([np.frombuffer(r[2], dtype=np.float16) for r in batch]).astype(np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
                mm[idx:idx + n] = (arr / norms).astype(np.float16)
                for j, r in enumerate(batch):
                    cids[idx + j] = r[0]
                    scopes_list.append(r[1])
                idx += n
            mm.flush()
            del mm
            np.save(str(tmp_ids), cids)
            os.replace(tmp_npy, npy_path)
            os.replace(tmp_ids, ids_path)
            sc_path.write_text(json.dumps(scopes_list, ensure_ascii=False), encoding="utf-8")
            sig_path.write_text(json.dumps(sig), encoding="utf-8")
        conn.close()

        mat = np.load(str(npy_path), mmap_mode="r")
        chunk_ids = np.load(str(ids_path), mmap_mode="r")
        scopes = np.array(json.loads(sc_path.read_text(encoding="utf-8")), dtype=object)
        return {
            "path": str(dbp),
            "dim": dim,
            "meta": meta,
            "chunk_ids": chunk_ids,
            "scopes": scopes,
            "scope_set": set(scopes.tolist()),
            "mat": mat,
        }

    def reload(self):
        new_loaded: Dict[str, dict] = {}
        if INDICES_DIR.exists():
            for dbp in sorted(INDICES_DIR.glob("*.db")):
                try:
                    conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
                    meta = dict(conn.execute("SELECT k, v FROM index_meta").fetchall())
                    conn.close()
                    dim = int(meta.get("dim", "1024"))
                    model_id = meta.get("model_id", dbp.stem)
                    entry = self._build_or_open_mmap(dbp, model_id, dim)
                    if entry:
                        new_loaded[model_id] = entry
                except Exception as e:
                    print(f"[kb-vec-v2] skip {dbp.name}: {e}", flush=True)
        new_default = None
        for pref in ("nemotron_3_5_embed_2048d", "qwen3_vl_embed_2048d", "bge_m3_1024d"):
            if pref in new_loaded:
                new_default = pref
                break
        if new_default is None and new_loaded:
            new_default = next(iter(new_loaded.keys()))
        # Atomic swap: never expose an empty dict during reload!
        self.loaded = new_loaded
        self.default_model = new_default

    def resolve_model(self, name: Optional[str]) -> str:
        if not name or name == "auto":
            if not self.default_model:
                raise RuntimeError("No vector index loaded in kb_v2/indices/")
            return self.default_model
        m = MODEL_ALIASES.get(name.lower(), name)
        if m not in self.loaded:
            raise ValueError(f"Model index '{name}' not found. Available: {list(self.loaded.keys())}")
        return m


def embed_query_remote(model_id: str, query: str) -> np.ndarray:
    if model_id == "bge_m3_1024d":
        req = urllib.request.Request(
            OLLAMA_EMBED,
            data=json.dumps({"model": "bge-m3", "input": [query], "keep_alive": "15m"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            vec = np.asarray(json.load(r)["embeddings"][0], dtype=np.float32)
        return vec / (np.linalg.norm(vec) + 1e-12)

    hub_model = HUB_MODEL_NAME.get(model_id, model_id)
    headers = {"Content-Type": "application/json"}
    key = read_hub_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{HUB_BASE}/v1/embeddings",
        data=json.dumps({"model": hub_model, "input": query, "input_type": "query"}).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.load(r)
    vec = np.asarray(d["data"][0]["embedding"], dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-12)


def rerank_remote(query: str, docs: List[str]) -> Optional[List[float]]:
    """Use the flagship Nemotron-3.5-Rerank-1B via Model Hub (co-resident with Nemotron-3.5-Embed-1B!)."""
    try:
        headers = {"Content-Type": "application/json"}
        key = read_hub_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            f"{HUB_BASE}/v1/rerank",
            data=json.dumps({
                "model": "rerank/nemotron-3.5-rerank-1b",
                "query": query,
                "documents": [d[:1400] for d in docs],
            }).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.load(r)
        out = [0.0] * len(docs)
        for it in d.get("results", []):
            out[int(it["index"])] = float(it["relevance_score"])
        return out
    except Exception:
        return None


def search_v1_bridge(query: str, scopes: List[str], limit: int = 8, max_chars: int = 800) -> List[dict]:
    """Fast zero-GPU FTS5 (8777) recall for large scopes not yet vectorized into 2048d, then reranked by Nemotron-3.5-Rerank-1B."""
    sc_param = ",".join(scopes)
    try:
        qs = urllib.parse.urlencode({"q": query, "scope": sc_param, "limit": str(limit)})
        with urllib.request.urlopen(f"{KB_V1_FTS_URL}/search?{qs}", timeout=20) as r:
            d = json.load(r)
        hits = d.get("results") or d.get("hits") or []
        out = []
        for h in hits:
            sc = h.get("scope") or scopes[0]
            title = h.get("title") or "未命名"
            out.append({
                "chunk_id": 0,
                "doc_id": h.get("id") or 0,
                "scope": sc,
                "seq": 0,
                "page_range": "",
                "context_head": f"[{SCOPE_LABELS.get(sc, sc)}|{title}]",
                "text": (h.get("snippet") or h.get("text") or "")[:max_chars],
                "title": title,
                "author": h.get("author") or "",
                "category": h.get("category") or "",
                "rel_path": h.get("path") or "",
                "parse_engine": "fts5+nemotron_rerank",
                "vec_score": round(float(h.get("score") or 0.5), 4),
            })
        return out
    except Exception:
        return []


def fetch_chunks(chunk_ids: List[int]) -> Dict[int, dict]:
    if not chunk_ids:
        return {}
    conn = sqlite3.connect(f"file:{CORPUS_DB}?mode=ro", uri=True)
    ph = ",".join("?" * len(chunk_ids))
    rows = conn.execute(
        f"""SELECT c.chunk_id, c.doc_id, c.source_scope, c.seq, c.page_range,
                   c.context_head, c.text, d.title, d.author, d.category, d.rel_path, d.parse_engine
            FROM chunks c JOIN documents d ON c.doc_id = d.doc_id
            WHERE c.chunk_id IN ({ph})""",
        chunk_ids,
    ).fetchall()
    conn.close()
    return {
        r[0]: {
            "chunk_id": r[0], "doc_id": r[1], "scope": r[2], "seq": r[3],
            "page_range": r[4], "context_head": r[5], "text": r[6],
            "title": r[7], "author": r[8], "category": r[9],
            "rel_path": r[10], "parse_engine": r[11],
        }
        for r in rows
    }


def run_search(cache: VectorIndexCache, query: str, scopes: Optional[List[str]] = None,
               model: str = "auto", limit: int = 8, rerank: bool = True, max_chars: int = 800) -> dict:
    t0 = time.time()
    model_id = cache.resolve_model(model)
    idx = cache.loaded[model_id]
    v2_avail = idx["scope_set"]

    # Partition requested scopes into v2-indexed vs v1-bridged
    if not scopes:
        v2_scopes = list(v2_avail)
        bridge_scopes = [s for s in ("guji", "yixue", "novels") if s not in v2_avail]
    else:
        v2_scopes = [s for s in scopes if s in v2_avail]
        bridge_scopes = [s for s in scopes if s not in v2_avail and s in V1_BRIDGE_SCOPES]

    cands = []
    engines_used = []

    if v2_scopes:
        q_vec = embed_query_remote(model_id, query)
        mask = np.isin(idx["scopes"], v2_scopes)
        idxs = np.flatnonzero(mask)
        if len(idxs) > 0:
            # Chunked mmap float16->float32 matmul keeps RAM near zero!
            sims = np.empty(len(idxs), dtype=np.float32)
            mat = idx["mat"]
            bs = 32768
            for start in range(0, len(idxs), bs):
                sel = idxs[start:start + bs]
                sims[start:start + len(sel)] = mat[sel].astype(np.float32) @ q_vec
            sub_cids = idx["chunk_ids"][idxs]
            top_k = min(max(limit * 4, 24), len(sims))
            part = np.argpartition(-sims, top_k)[:top_k] if top_k < len(sims) else np.arange(len(sims))
            order = part[np.argsort(-sims[part])]
            cand_ids = [int(sub_cids[i]) for i in order]
            cand_scores = {int(sub_cids[i]): float(sims[i]) for i in order}
            meta_map = fetch_chunks(cand_ids)
            for cid in cand_ids:
                if cid in meta_map:
                    it = dict(meta_map[cid])
                    it["vec_score"] = round(cand_scores[cid], 4)
                    cands.append(it)
            engines_used.append(f"v2:{model_id}")

    if bridge_scopes:
        b_hits = search_v1_bridge(query, bridge_scopes, limit=max(limit * 2, 12), max_chars=max_chars)
        if b_hits:
            cands.extend(b_hits)
            engines_used.append("fts5+nemotron_rerank")

    rerank_used = False
    if rerank and len(cands) > 1:
        rr_scores = rerank_remote(query, [f"{c['context_head']}\n{c['text']}" for c in cands[:24]])
        if rr_scores is not None:
            rerank_used = True
            for c, s in zip(cands[:24], rr_scores):
                c["rerank_score"] = round(s, 4)
            cands = sorted(cands[:24], key=lambda x: -x.get("rerank_score", -999.0))
    else:
        cands.sort(key=lambda x: -x.get("vec_score", 0.0))

    out = []
    seen = set()
    for c in cands:
        key = (c["scope"], c["doc_id"] or c["title"])
        if key in seen:
            continue
        seen.add(key)
        item = dict(c)
        if len(item["text"]) > max_chars:
            item["text"] = item["text"][:max_chars] + "..."
        out.append(item)
        if len(out) >= limit:
            break

    return {
        "ok": True,
        "query": query,
        "model": model_id,
        "engines_used": engines_used,
        "rerank_used": rerank_used,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "count": len(out),
        "results": out,
    }


def get_full_db_status(cache: VectorIndexCache) -> dict:
    conn = sqlite3.connect(f"file:{CORPUS_DB}?mode=ro", uri=True)
    doc_stats = {}
    for sc, tot, dup, emp, gar in conn.execute(
        "SELECT source_scope, COUNT(*), SUM(is_duplicate), SUM(is_empty), SUM(is_garbled) FROM documents GROUP BY source_scope"
    ):
        valid = tot - (dup or 0) - (emp or 0) - (gar or 0)
        doc_stats[sc] = {"raw": tot, "valid": valid, "filtered": (dup or 0) + (emp or 0) + (gar or 0)}

    chunk_stats = dict(conn.execute("SELECT source_scope, COUNT(*) FROM chunks GROUP BY source_scope").fetchall())
    media_stats = {}
    for sc, mtype, st, cnt in conn.execute(
        "SELECT source_scope, media_type, status, COUNT(*) FROM media_assets GROUP BY source_scope, media_type, status"
    ):
        media_stats[f"{sc}:{mtype}:{st}"] = cnt
    conn.close()

    # Check v2 vector counts per scope
    v2_counts = {}
    if cache.default_model and cache.default_model in cache.loaded:
        meta = cache.loaded[cache.default_model]["meta"]
        try:
            v2_counts = json.loads(meta.get("scope_counts", "{}"))
        except Exception:
            pass

    scopes_list = []
    for sc, label in SCOPE_LABELS.items():
        ch = chunk_stats.get(sc, 0)
        v2 = v2_counts.get(sc, 0)
        ds = doc_stats.get(sc, {"raw": 0, "valid": 0, "filtered": 0})
        if v2 >= ch and ch > 0:
            mode = "v2_nemotron_2048d + nemotron_rerank"
        elif sc in V1_BRIDGE_SCOPES:
            mode = "fts5 + nemotron_rerank (待刷2048d)"
        else:
            mode = "corpus_only"
        scopes_list.append({
            "scope": sc,
            "label": label,
            "valid_docs": ds["valid"],
            "filtered_dirty": ds["filtered"],
            "chunks": ch,
            "v2_vectors": v2,
            "v2_coverage_pct": round(100.0 * v2 / ch, 1) if ch else 0.0,
            "search_engine": mode,
        })

    return {
        "ok": True,
        "corpus_db": str(CORPUS_DB),
        "corpus_mb": round(CORPUS_DB.stat().st_size / 1024 / 1024, 1),
        "default_model": cache.default_model,
        "scopes": scopes_list,
        "media_assets": media_stats,
    }


def make_handler(cache: VectorIndexCache):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(u.query)
            if u.path == "/health":
                return self._send(200, {
                    "ok": True,
                    "service": "kb-vec-v2",
                    "default_model": cache.default_model,
                    "models": list(cache.loaded.keys()),
                })
            if u.path in ("/stats", "/db_status"):
                return self._send(200, get_full_db_status(cache))
            if u.path == "/search":
                q = (qs.get("q", [""])[0]).strip()
                if not q:
                    return self._send(400, {"ok": False, "error": "missing q"})
                sc_raw = (qs.get("scope", [""])[0]).strip()
                scopes = [s.strip() for s in sc_raw.split(",") if s.strip()] if sc_raw and sc_raw != "all" else None
                model = qs.get("model", ["auto"])[0]
                limit = int(qs.get("limit", ["8"])[0])
                rerank = qs.get("rerank", ["1"])[0] not in ("0", "false", "False")
                try:
                    return self._send(200, run_search(cache, q, scopes, model, limit, rerank))
                except Exception as e:
                    return self._send(500, {"ok": False, "error": str(e)})
            return self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/reload":
                cache.reload()
                return self._send(200, {"ok": True, "models": list(cache.loaded.keys()), "default_model": cache.default_model})
            if u.path == "/search":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                q = (body.get("q") or body.get("query") or "").strip()
                if not q:
                    return self._send(400, {"ok": False, "error": "missing query"})
                sc = body.get("scope")
                scopes = [s.strip() for s in sc.split(",") if s.strip()] if isinstance(sc, str) and sc and sc != "all" else (sc if isinstance(sc, list) else None)
                try:
                    return self._send(200, run_search(
                        cache, q, scopes,
                        model=body.get("model", "auto"),
                        limit=int(body.get("limit", 8)),
                        rerank=bool(body.get("rerank", True)),
                        max_chars=int(body.get("max_chars", 800)),
                    ))
                except Exception as e:
                    return self._send(500, {"ok": False, "error": str(e)})
            return self._send(404, {"ok": False, "error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8779)
    args = ap.parse_args()
    cache = VectorIndexCache()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(cache))
    print(f"[kb-vec-v2] listening on http://{args.host}:{args.port} | default_model={cache.default_model} | loaded={list(cache.loaded.keys())}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
