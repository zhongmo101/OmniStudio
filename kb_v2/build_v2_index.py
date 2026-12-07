#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
L3 Decoupled Vector Index Builder for kb_v2
- Reads model-agnostic chunks from kb_corpus.db.
- Computes normalized embeddings via pluggable model_gateway.py.
- Stores float16 vector BLOBs in indices/<model_id>.db (half disk/RAM, >99.99% cosine fidelity).
- Fully incremental & resumable via (chunk_id, text_hash): swap models without touching kb_corpus.db!
"""

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model_gateway import create_embedder, vram_used_mib
from schema import CORPUS_DB, INDICES_DIR

DEFAULT_HIGH_VALUE_SCOPES = [
    "tcm_pdf",
    "av_transcript",
    "yiyao",
    "pcb",
    "tianya_posts",
    "tianya_pages",
    "tianya_ebook",
    "guyi",
    "pdf_books",
]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def init_index_db(idx_path: Path, model_id: str, dim: int) -> sqlite3.Connection:
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(idx_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-64000")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS index_meta (
            k TEXT PRIMARY KEY,
            v TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunk_vectors (
            chunk_id     INTEGER PRIMARY KEY,
            doc_id       INTEGER NOT NULL,
            source_scope TEXT NOT NULL,
            text_hash    TEXT NOT NULL,
            vec_f16      BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_cv_scope ON chunk_vectors(source_scope);
        CREATE TABLE IF NOT EXISTS image_vectors (
            asset_id     INTEGER PRIMARY KEY,
            source_scope TEXT NOT NULL,
            rel_path     TEXT NOT NULL,
            caption      TEXT DEFAULT '',
            vec_f16      BLOB NOT NULL
        );
        """
    )
    conn.execute("INSERT OR REPLACE INTO index_meta(k,v) VALUES('model_id', ?)", (model_id,))
    conn.execute("INSERT OR REPLACE INTO index_meta(k,v) VALUES('dim', ?)", (str(dim),))
    conn.execute("INSERT OR REPLACE INTO index_meta(k,v) VALUES('dtype', 'float16')")
    conn.commit()
    return conn


def build_index(model_name: str, scopes: list, batch_size: int = 32, max_per_scope: int = 0):
    embedder = create_embedder(model_name)
    idx_path = INDICES_DIR / f"{embedder.model_id}.db"
    idx_conn = init_index_db(idx_path, embedder.model_id, embedder.dim)
    src_conn = sqlite3.connect(f"file:{CORPUS_DB}?mode=ro", uri=True)

    # Load existing (chunk_id -> text_hash) for exact incremental resume
    existing = dict(idx_conn.execute("SELECT chunk_id, text_hash FROM chunk_vectors"))
    log(f"Index {idx_path.name} (dim={embedder.dim}): {len(existing):,} existing vectors | VRAM={vram_used_mib()} MiB")

    total_written = 0
    vram_peak = vram_used_mib()
    t_all = time.time()

    for scope in scopes:
        lim_sql = f" LIMIT {max_per_scope}" if max_per_scope > 0 else ""
        rows = src_conn.execute(
            f"SELECT chunk_id, doc_id, source_scope, context_head, text, text_hash "
            f"FROM chunks WHERE source_scope=? ORDER BY chunk_id{lim_sql}",
            (scope,),
        ).fetchall()
        todo = [r for r in rows if existing.get(r[0]) != r[5]]
        log(f"  Scope '{scope}': total={len(rows):,}, todo={len(todo):,}")
        if not todo:
            continue

        t0 = time.time()
        done_scope = 0
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            texts = [f"{r[3]}\n{r[4]}" for r in batch]
            embs = embedder.embed_passages(texts, batch_size=batch_size)
            vram_peak = max(vram_peak, vram_used_mib())

            ins_rows = []
            for r, vec in zip(batch, embs):
                blob = np.asarray(vec, dtype=np.float16).tobytes()
                ins_rows.append((r[0], r[1], r[2], r[5], blob))
            idx_conn.executemany(
                "INSERT OR REPLACE INTO chunk_vectors(chunk_id, doc_id, source_scope, text_hash, vec_f16) VALUES (?,?,?,?,?)",
                ins_rows,
            )
            done_scope += len(batch)
            total_written += len(batch)
            if done_scope % (batch_size * 10) == 0 or done_scope == len(todo):
                idx_conn.commit()
                rate = done_scope / max(time.time() - t0, 0.01)
                log(f"    {scope}: {done_scope:,}/{len(todo):,} ({rate:.1f} chunks/s, VRAM={vram_peak} MiB)")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_cnt = idx_conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
    scope_counts = dict(idx_conn.execute("SELECT source_scope, COUNT(*) FROM chunk_vectors GROUP BY source_scope").fetchall())
    idx_conn.execute("INSERT OR REPLACE INTO index_meta(k,v) VALUES('updated_at', ?)", (now,))
    idx_conn.execute("INSERT OR REPLACE INTO index_meta(k,v) VALUES('total_vectors', ?)", (str(total_cnt),))
    idx_conn.execute("INSERT OR REPLACE INTO index_meta(k,v) VALUES('scope_counts', ?)",
                     (json.dumps(scope_counts, ensure_ascii=False),))
    idx_conn.commit()
    idx_conn.close()
    src_conn.close()
    embedder.close()

    elapsed = round(time.time() - t_all, 2)
    log(f"=== INDEX DONE: {idx_path.name} | +{total_written:,} new (total={total_cnt:,}) in {elapsed}s | peak VRAM={vram_peak} MiB ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nemotron", help="nemotron | qwen3vl | bge-m3")
    ap.add_argument("--scopes", default=",".join(DEFAULT_HIGH_VALUE_SCOPES))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-per-scope", type=int, default=0)
    args = ap.parse_args()
    scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
    build_index(args.model, scopes, batch_size=args.batch_size, max_per_scope=args.max_per_scope)


if __name__ == "__main__":
    main()
