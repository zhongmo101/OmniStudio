#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model-agnostic standard corpus schema for kb_v2/kb_corpus.db."""

import sqlite3
from pathlib import Path

import os
KB_ROOT = Path(os.environ.get("OMNI_KB_ROOT", str(Path.home() / "知识库")))
DB_DIR = KB_ROOT / "数据库"
V2_ROOT = KB_ROOT / "kb_v2"
CORPUS_DB = V2_ROOT / "kb_corpus.db"
INDICES_DIR = V2_ROOT / "indices"
PARSED_DIR = V2_ROOT / "parsed_docs"
REPORTS_DIR = V2_ROOT / "reports"


def find_ext_model_root() -> Path:
    """Resolve external models directory via OMNI_MODELS_DIR or ~/models."""
    env_dir = os.environ.get("OMNI_MODELS_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    return Path.home() / "models"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    source_scope  TEXT NOT NULL,
    source_uid    TEXT UNIQUE NOT NULL,
    title         TEXT NOT NULL,
    author        TEXT DEFAULT '',
    category      TEXT DEFAULT '',
    rel_path      TEXT DEFAULT '',
    content_hash  TEXT NOT NULL,
    is_duplicate  INTEGER DEFAULT 0,
    dup_of_doc_id INTEGER DEFAULT NULL,
    is_empty      INTEGER DEFAULT 0,
    is_garbled    INTEGER DEFAULT 0,
    char_count    INTEGER DEFAULT 0,
    parse_engine  TEXT DEFAULT 'native',
    meta_json     TEXT DEFAULT '{}',
    updated_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_docs_scope ON documents(source_scope);
CREATE INDEX IF NOT EXISTS idx_docs_hash ON documents(content_hash);
CREATE INDEX IF NOT EXISTS idx_docs_valid ON documents(source_scope, is_duplicate, is_empty, is_garbled);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id        INTEGER NOT NULL REFERENCES documents(doc_id),
    source_scope  TEXT NOT NULL,
    seq           INTEGER NOT NULL,
    page_range    TEXT DEFAULT '',
    context_head  TEXT NOT NULL,
    text          TEXT NOT NULL,
    text_hash     TEXT NOT NULL,
    char_count    INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_scope ON chunks(source_scope);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(text_hash);

CREATE TABLE IF NOT EXISTS media_assets (
    asset_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id        INTEGER DEFAULT NULL,
    source_scope  TEXT NOT NULL,
    media_type    TEXT NOT NULL,
    rel_path      TEXT UNIQUE NOT NULL,
    file_size     INTEGER DEFAULT 0,
    file_hash     TEXT DEFAULT '',
    priority      TEXT DEFAULT 'normal',
    caption       TEXT DEFAULT '',
    meta_json     TEXT DEFAULT '{}',
    status        TEXT DEFAULT 'registered',
    updated_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_media_type_status ON media_assets(media_type, status, priority);
"""


def init_corpus_db(db_path: Path = CORPUS_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    INDICES_DIR.mkdir(parents=True, exist_ok=True)
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-128000")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn
