#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 1 ETL Pipeline: Build Model-Agnostic Standard Corpus (kb_corpus.db)
- Strictly READ-ONLY against all original databases and files.
- Deduplicates by normalized content hash (preserving first doc_id).
- Flags empty shells, path_lost, and high-garble OCR fragments.
- Produces uniform context-headed chunks ready for ANY embedding model.
- Registers scanned PDFs, audio/video files, and image assets in media_assets.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent))
from schema import CORPUS_DB, DB_DIR, KB_ROOT, REPORTS_DIR, init_corpus_db

NOW_STR = lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")

CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_NL_RE = re.compile(r"\n{3,}")
WS_RE = re.compile(r"\s+")
TITLE_PREFIX_RE = re.compile(r"^(docx|pdf|chm|txt|录音)_[^_]*_")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean_title(t: Optional[str]) -> str:
    t = (t or "").strip()
    t = TITLE_PREFIX_RE.sub("", t)
    return t[:200] or "未命名"


def clean_text(raw: Optional[str]) -> str:
    if not raw:
        return ""
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    s = CTRL_RE.sub("", s)
    s = MULTI_NL_RE.sub("\n\n", s)
    return s.strip()


def is_garbled_text(text: str) -> bool:
    if not text:
        return False
    sample = text[:2000]
    n = len(sample)
    if n < 30:
        return False
    bad = sample.count("\ufffd")
    # Count readable CJK + ASCII letters/digits/basic punctuation
    good = sum(
        1
        for ch in sample
        if ("\u4e00" <= ch <= "\u9fff")
        or ("a" <= ch.lower() <= "z")
        or ("0" <= ch <= "9")
        or ch in " \n\t，。！？、；：（）《》“”‘’,.!?;:()-_[]{}%/"
    )
    if bad / n > 0.12:
        return True
    if good / n < 0.45:
        return True
    return False


def content_hash(text: str) -> str:
    norm = WS_RE.sub("", text[:12000])
    # Include total length bucket so a 500-char prefix doesn't collide with a 50k full text
    sig = f"{len(text) // 100}:{norm}"
    return hashlib.sha256(sig.encode("utf-8", errors="ignore")).hexdigest()[:24]


def text_hash(context_head: str, text: str) -> str:
    return hashlib.sha256(f"{context_head}\n{text}".encode("utf-8", errors="ignore")).hexdigest()[:24]


def read_text_file(path: Path, max_bytes: int = 2_000_000) -> Optional[str]:
    try:
        sz = path.stat().st_size
        if sz == 0:
            return ""
        with open(path, "rb") as f:
            raw = f.read(min(sz, max_bytes))
    except OSError:
        return None
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_novel_segments(path: Path) -> Optional[Tuple[int, List[Tuple[str, str]]]]:
    """Read head/mid/tail from large novel files cleanly without loading 10MB into RAM."""
    try:
        sz = path.stat().st_size
    except OSError:
        return None
    if sz == 0:
        return 0, []

    def decode_bytes(raw: bytes) -> str:
        for enc in ("utf-8-sig", "gb18030"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    if sz <= 32_000:
        txt = clean_text(decode_bytes(path.read_bytes()))
        if not txt:
            return sz, []
        if len(txt) <= 1600:
            return sz, [("全文", txt)]
        return sz, [("开头", txt[:1500]), ("结尾", txt[-1500:])]

    segs = []
    with open(path, "rb") as f:
        head_raw = f.read(8192)
        f.seek(max(0, sz // 2))
        mid_raw = f.read(8192)
        f.seek(max(0, sz - 8192))
        tail_raw = f.read(8192)
    h = clean_text(decode_bytes(head_raw))[:1500]
    m = clean_text(decode_bytes(mid_raw))[100:1600].strip()
    t = clean_text(decode_bytes(tail_raw))[-1500:]
    if len(h) >= 40:
        segs.append(("开头", h))
    if len(m) >= 80:
        segs.append(("中段", m))
    if len(t) >= 80:
        segs.append(("结尾", t))
    return sz, segs


def split_chunks(text: str, chunk_size: int = 1400, overlap: int = 150, max_chunks: int = 12) -> List[Tuple[str, str]]:
    """
    Clean sentence/paragraph-aware sliding chunker.
    If text exceeds chunk_size * max_chunks, take first half consecutively + evenly sampled remainder.
    Returns list of (page_range_label, chunk_text).
    """
    text = text.strip()
    if not text:
        return []
    n = len(text)
    if n <= chunk_size:
        return [("1/1", text)]

    step = max(200, chunk_size - overlap)
    est_chunks = (n - overlap + step - 1) // step

    if est_chunks <= max_chunks:
        out = []
        pos = 0
        while pos < n and len(out) < max_chunks:
            end = min(n, pos + chunk_size)
            # Snap end to a clean boundary if near end
            if end < n:
                cut = max(text.rfind("\n", pos + int(chunk_size * 0.7), end),
                          text.rfind("。", pos + int(chunk_size * 0.7), end))
                if cut > pos + int(chunk_size * 0.5):
                    end = cut + 1
            part = text[pos:end].strip()
            if len(part) >= 30:
                out.append((f"seg_{len(out)+1}", part))
            if end >= n:
                break
            pos = max(pos + 200, end - overlap)
        return out

    # Ultra-long document: keep first 3 consecutive chunks + evenly sampled coverage through the end
    out = []
    head_n = min(3, max_chunks - 1)
    pos = 0
    for _ in range(head_n):
        end = min(n, pos + chunk_size)
        part = text[pos:end].strip()
        if len(part) >= 30:
            out.append((f"head_{len(out)+1}", part))
        pos = max(pos + 200, end - overlap)

    rem_slots = max_chunks - len(out)
    rem_start = pos
    rem_span = max(1, n - rem_start - chunk_size)
    for k in range(rem_slots):
        s_pos = rem_start + int((k + 1) * rem_span / rem_slots)
        s_pos = min(s_pos, max(0, n - chunk_size))
        part = text[s_pos:s_pos + chunk_size].strip()
        if len(part) >= 30:
            pct = int(100 * s_pos / n)
            out.append((f"sample_{pct}%", part))
    return out


class CorpusBuilder:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.hash_cache = {}  # (scope, content_hash) -> first doc_id
        self.stats = {}
        # Preload existing hashes for idempotency on resume
        for did, sc, ch in conn.execute("SELECT doc_id, source_scope, content_hash FROM documents WHERE is_duplicate=0"):
            self.hash_cache.setdefault((sc, ch), did)

    def clear_scope(self, scopes: List[str]):
        ph = ",".join("?" * len(scopes))
        self.conn.execute(f"DELETE FROM chunks WHERE source_scope IN ({ph})", scopes)
        self.conn.execute(f"DELETE FROM documents WHERE source_scope IN ({ph})", scopes)
        self.conn.commit()
        for k in list(self.hash_cache.keys()):
            if k[0] in scopes:
                del self.hash_cache[k]

    def init_stat(self, scope: str):
        self.stats[scope] = {
            "raw_rows": 0,
            "valid_docs": 0,
            "duplicates": 0,
            "empty_or_lost": 0,
            "garbled": 0,
            "chunks": 0,
            "elapsed_s": 0.0,
        }

    def add_document_and_chunks(
        self,
        scope: str,
        source_uid: str,
        title: str,
        text: str,
        author: str = "",
        category: str = "",
        rel_path: str = "",
        context_head: str = "",
        meta: Optional[dict] = None,
        parse_engine: str = "native",
        chunk_size: int = 1400,
        overlap: int = 150,
        max_chunks: int = 12,
        pre_chunks: Optional[List[Tuple[str, str]]] = None,
        force_empty: bool = False,
    ):
        st = self.stats[scope]
        st["raw_rows"] += 1

        cleaned = clean_text(text)
        empty = force_empty or (len(cleaned) < 25 and not pre_chunks)
        garbled = (not empty) and is_garbled_text(cleaned if cleaned else (pre_chunks[0][1] if pre_chunks else ""))

        ch_src = cleaned if cleaned else "\n".join(c[1] for c in (pre_chunks or []))
        chash = content_hash(ch_src) if ch_src else f"empty:{source_uid}"

        is_dup = 0
        dup_of = None
        if not empty and not garbled:
            prev = self.hash_cache.get((scope, chash))
            if prev is not None:
                is_dup = 1
                dup_of = prev

        cur = self.conn.execute(
            """INSERT INTO documents(
                source_scope, source_uid, title, author, category, rel_path,
                content_hash, is_duplicate, dup_of_doc_id, is_empty, is_garbled,
                char_count, parse_engine, meta_json, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                scope, source_uid, clean_title(title), author or "", category or "", rel_path or "",
                chash, is_dup, dup_of, int(empty), int(garbled),
                len(ch_src), parse_engine, json.dumps(meta or {}, ensure_ascii=False), NOW_STR(),
            ),
        )
        doc_id = cur.lastrowid

        if empty:
            st["empty_or_lost"] += 1
            return doc_id
        if garbled:
            st["garbled"] += 1
            return doc_id
        if is_dup:
            st["duplicates"] += 1
            return doc_id

        self.hash_cache[(scope, chash)] = doc_id
        st["valid_docs"] += 1

        ctx = context_head or f"[{scope}|{clean_title(title)}]"
        chunks = pre_chunks if pre_chunks is not None else split_chunks(cleaned, chunk_size, overlap, max_chunks)
        rows = []
        for seq, (prange, ctext) in enumerate(chunks):
            rows.append((doc_id, scope, seq, prange, ctx, ctext, text_hash(ctx, ctext), len(ctext)))
        if rows:
            self.conn.executemany(
                """INSERT INTO chunks(
                    doc_id, source_scope, seq, page_range, context_head, text, text_hash, char_count
                ) VALUES (?,?,?,?,?,?,?,?)""",
                rows,
            )
            st["chunks"] += len(rows)
        return doc_id

    # ---------------- Scope Builders ----------------

    def build_tianya(self):
        t0 = time.time()
        scopes = ["tianya_posts", "tianya_ebook", "tianya_pages"]
        self.clear_scope(scopes)
        for s in scopes:
            self.init_stat(s)

        src = sqlite3.connect(f"file:{DB_DIR / '天涯神贴/index.db'}?mode=ro", uri=True)

        # 1. Forum posts
        for rid, cat, title, date, body, thread in src.execute(
            "SELECT id, category, title, date, body, thread FROM chan_posts ORDER BY id"
        ):
            ctx = f"[天涯论坛|{cat or '综合'}|{clean_title(title)}]"
            self.add_document_and_chunks(
                "tianya_posts", f"tianya_posts:{rid}", title, body or "",
                category=cat or "", rel_path="数据库/天涯神贴/index.db",
                context_head=ctx, meta={"date": date or "", "thread": thread or ""},
                chunk_size=1200, overlap=150, max_chunks=16,
            )

        # 2. Ebooks
        for rid, cat, title, chapter, body, source in src.execute(
            "SELECT id, category, title, chapter, body, source FROM ebook_posts ORDER BY id"
        ):
            ctx = f"[天涯电子书|{clean_title(title)}|{chapter or ''}]"
            self.add_document_and_chunks(
                "tianya_ebook", f"tianya_ebook:{rid}", title, body or "",
                category=cat or chapter or "", rel_path=f"数据库/天涯神贴/{source}" if source else "",
                context_head=ctx, meta={"chapter": chapter or ""},
                chunk_size=1400, overlap=150, max_chunks=24,
            )

        # 3. Pages (filter empty shells & path_lost)
        cols = {r[1] for r in src.execute("PRAGMA table_info(pages)")}
        has_path_lost = "path_lost" in cols
        q = "SELECT id, title, text, excerpt, summary, category, author, path, bundle_path, pdf_path"
        if has_path_lost:
            q += ", path_lost"
        q += " FROM pages ORDER BY id"
        for row in src.execute(q):
            rid, title, text, excerpt, summary, cat, author, path, bpath, pdf_path = row[:10]
            path_lost = row[10] if has_path_lost else 0
            combined = "\n".join(x for x in [text, summary, excerpt] if x and x.strip())
            rel = f"数据库/天涯神贴/{pdf_path or bpath or path}" if (pdf_path or bpath or path) else ""
            ctx = f"[天涯条目|{cat or '精选'}|{clean_title(title)}]"
            self.add_document_and_chunks(
                "tianya_pages", f"tianya_pages:{rid}", title, combined,
                author=author or "", category=cat or "", rel_path=rel,
                context_head=ctx, meta={"path_lost": path_lost, "pdf_path": pdf_path or ""},
                chunk_size=1400, overlap=150, max_chunks=16,
                force_empty=(len(clean_text(combined)) < 40),
            )

        src.close()
        self.conn.commit()
        elapsed = round(time.time() - t0, 2)
        for s in scopes:
            self.stats[s]["elapsed_s"] = elapsed
            log(f"  {s}: {self.stats[s]}")

    def build_extra(self):
        t0 = time.time()
        scopes = ["yiyao", "guyi", "pdf_books", "pcb"]
        self.clear_scope(scopes)
        for s in scopes:
            self.init_stat(s)

        # 1. yiyao
        root = KB_ROOT / "彝药三环节资料"
        tmp = Path("/tmp/kb_v2_yiyao")
        tmp.mkdir(parents=True, exist_ok=True)
        if root.exists():
            for idx, p in enumerate(sorted(root.rglob("*"))):
                if not p.is_file():
                    continue
                suf = p.suffix.lower()
                txt = None
                if suf == ".pdf":
                    try:
                        r = subprocess.run(["pdftotext", "-q", str(p), "-"], capture_output=True, timeout=60)
                        txt = r.stdout.decode("utf-8", errors="replace")
                    except Exception:
                        txt = None
                elif suf in (".docx", ".doc"):
                    od = tmp / f"d{idx}"
                    od.mkdir(exist_ok=True)
                    try:
                        subprocess.run(
                            ["libreoffice", "--headless", "-env:UserInstallation=file:///tmp/kb_v2_lo",
                             "--convert-to", "txt:Text", "--outdir", str(od), str(p)],
                            capture_output=True, timeout=60,
                        )
                        cand = od / (p.stem + ".txt")
                        txt = read_text_file(cand) if cand.exists() else None
                    except Exception:
                        txt = None
                elif suf in (".md", ".txt"):
                    txt = read_text_file(p)
                else:
                    continue
                rel = str(p.relative_to(KB_ROOT))
                ctx = f"[彝药资料|{p.parent.name}|{p.stem}]"
                self.add_document_and_chunks(
                    "yiyao", f"yiyao:{rel}", p.stem, txt or "",
                    category=p.parent.name, rel_path=rel, context_head=ctx,
                    chunk_size=1400, overlap=150, max_chunks=16,
                )

        # 2. guyi
        groot = KB_ROOT / "古易" / "corpus" / "raw"
        if groot.exists():
            for p in sorted(groot.glob("*.txt")):
                sz = p.stat().st_size
                if sz < 500:
                    continue
                pre = []
                with open(p, "rb") as f:
                    for k in range(8):
                        f.seek(int(k * sz / 8))
                        part = clean_text(f.read(3000).decode("utf-8", errors="replace"))[:1500]
                        if len(part) >= 80:
                            pre.append((f"win_{k+1}", part))
                rel = str(p.relative_to(KB_ROOT))
                cat = p.stem.split("_")[0]
                ctx = f"[古易语料|{cat}|{p.stem}]"
                self.add_document_and_chunks(
                    "guyi", f"guyi:{rel}", p.stem, "", category=cat, rel_path=rel,
                    context_head=ctx, pre_chunks=pre, meta={"file_size": sz},
                )

        # 3. yixue pdf_books (text-layer extracted PDFs)
        proot = DB_DIR / "易学" / "pdf_extracted"
        if proot.exists():
            for p in sorted(proot.rglob("full_text.txt")):
                txt = read_text_file(p) or ""
                rel_book = p.parent.relative_to(proot)
                cat = rel_book.parts[0] if rel_book.parts else ""
                rel = str(p.relative_to(KB_ROOT))
                ctx = f"[易学PDF原书|{cat}|{rel_book.name}]"
                self.add_document_and_chunks(
                    "pdf_books", f"pdf_books:{rel_book}", str(rel_book), txt,
                    category=cat, rel_path=rel, context_head=ctx,
                    chunk_size=1500, overlap=150, max_chunks=10,
                    force_empty=(len(clean_text(txt)) < 100),
                )

        # 4. pcb READMEs
        pcb_root = KB_ROOT / "PCB"
        if pcb_root.exists():
            for p in sorted(pcb_root.rglob("*.md")):
                txt = read_text_file(p) or ""
                rel = str(p.relative_to(KB_ROOT))
                ctx = f"[PCB工程|{p.parent.name}|{p.stem}]"
                self.add_document_and_chunks(
                    "pcb", f"pcb:{rel}", f"{p.parent.name}/{p.name}", txt,
                    category=p.parent.name, rel_path=rel, context_head=ctx,
                )

        self.conn.commit()
        elapsed = round(time.time() - t0, 2)
        for s in scopes:
            self.stats[s]["elapsed_s"] = elapsed
            log(f"  {s}: {self.stats[s]}")

    def build_yixue(self):
        t0 = time.time()
        scope = "yixue"
        self.clear_scope([scope])
        self.init_stat(scope)

        base_dir = DB_DIR / "易学"
        src = sqlite3.connect(f"file:{base_dir / 'index.db'}?mode=ro", uri=True)
        n = 0
        for rid, fname, fpath, cat, title, preview in src.execute(
            "SELECT id, filename, filepath, category, title, preview FROM articles ORDER BY id"
        ):
            full_p = base_dir / (fpath or "")
            txt = read_text_file(full_p, max_bytes=400_000) if fpath and full_p.is_file() else None
            if not txt:
                txt = preview or ""
            t_show = clean_title(title or Path(fname or "").stem)
            rel = f"数据库/易学/{fpath}" if fpath else ""
            ctx = f"[易学|{cat or '综合'}|{t_show}]"
            self.add_document_and_chunks(
                scope, f"yixue:{rid}", t_show, txt,
                category=cat or "", rel_path=rel, context_head=ctx,
                chunk_size=1400, overlap=150, max_chunks=10,
            )
            n += 1
            if n % 25000 == 0:
                self.conn.commit()
                log(f"  yixue progress: {n:,} rows ({self.stats[scope]['valid_docs']:,} valid, {self.stats[scope]['duplicates']:,} dups, {self.stats[scope]['chunks']:,} chunks)")
        src.close()
        self.conn.commit()
        self.stats[scope]["elapsed_s"] = round(time.time() - t0, 2)
        log(f"  yixue DONE: {self.stats[scope]}")

    def build_guji(self):
        t0 = time.time()
        scope = "guji"
        self.clear_scope([scope])
        self.init_stat(scope)

        src = sqlite3.connect(f"file:{DB_DIR / '古籍/index.db'}?mode=ro", uri=True)
        n = 0
        for rid, cat, title, dynasty, author, chapter, cidx, text, spath in src.execute(
            "SELECT id, category, title, dynasty, author, chapter, chapter_index, text, source_path FROM guji_posts ORDER BY id"
        ):
            parts = ["古籍"]
            if dynasty:
                parts.append(dynasty.strip())
            if cat:
                parts.append(cat.strip())
            parts.append(clean_title(title))
            if chapter:
                parts.append(chapter.strip()[:60])
            ctx = "[" + "|".join(parts) + "]"
            self.add_document_and_chunks(
                scope, f"guji:{rid}", title or "", text or "",
                author=author or "", category=cat or "", rel_path="数据库/古籍/index.db",
                context_head=ctx,
                meta={"dynasty": dynasty or "", "chapter": chapter or "", "chapter_index": cidx},
                chunk_size=1400, overlap=150, max_chunks=6,
            )
            n += 1
            if n % 50000 == 0:
                self.conn.commit()
                log(f"  guji progress: {n:,} rows ({self.stats[scope]['valid_docs']:,} valid, {self.stats[scope]['duplicates']:,} dups, {self.stats[scope]['chunks']:,} chunks)")
        src.close()
        self.conn.commit()
        self.stats[scope]["elapsed_s"] = round(time.time() - t0, 2)
        log(f"  guji DONE: {self.stats[scope]}")

    def build_novels(self):
        t0 = time.time()
        scope = "novels"
        self.clear_scope([scope])
        self.init_stat(scope)

        base_dir = DB_DIR / "小说"
        src = sqlite3.connect(f"file:{base_dir / 'index.db'}?mode=ro", uri=True)
        n = 0
        for rid, fname, fpath, fsize, fhash, preview in src.execute(
            "SELECT id, filename, filepath, size, hash, preview FROM articles ORDER BY id"
        ):
            full_p = base_dir / (fpath or "")
            segs = None
            real_sz = fsize or 0
            if fpath and full_p.is_file():
                res = read_novel_segments(full_p)
                if res is not None:
                    real_sz, segs = res
            if not segs and preview:
                p_clean = clean_text(preview)
                if len(p_clean) >= 30:
                    segs = [("摘要", p_clean[:1500])]
            t_show = clean_title(Path(fname or fpath or f"novel_{rid}").stem)
            rel = f"数据库/小说/{fpath}" if fpath else ""
            ctx = f"[小说|{t_show}]"
            self.add_document_and_chunks(
                scope, f"novels:{rid}", t_show, "",
                rel_path=rel, context_head=ctx,
                meta={"file_size": real_sz, "orig_hash": fhash or ""},
                pre_chunks=segs or [],
                force_empty=(not segs),
            )
            n += 1
            if n % 25000 == 0:
                self.conn.commit()
                log(f"  novels progress: {n:,} rows ({self.stats[scope]['valid_docs']:,} valid, {self.stats[scope]['duplicates']:,} dups, {self.stats[scope]['chunks']:,} chunks)")
        src.close()
        self.conn.commit()
        self.stats[scope]["elapsed_s"] = round(time.time() - t0, 2)
        log(f"  novels DONE: {self.stats[scope]}")

    def register_media_assets(self):
        log("=== Registering Media Assets (PDFs, Audio/Video, Image Collections) ===")
        self.conn.execute("DELETE FROM media_assets")
        now = NOW_STR()
        counts = {
            "tcm_pdf_scanned": 0,
            "yixue_pdf_scanned": 0,
            "yixue_pdf_text": 0,
            "av_high_priority": 0,
            "audiobook_mp3": 0,
            "image_collections": 0,
        }

        def ins(scope, mtype, rel, sz, priority="normal", caption="", meta=None, status="registered"):
            self.conn.execute(
                """INSERT OR REPLACE INTO media_assets(
                    source_scope, media_type, rel_path, file_size, priority, caption, meta_json, status, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?)""",
                (scope, mtype, rel, sz, priority, caption, json.dumps(meta or {}, ensure_ascii=False), status, now),
            )

        # 1. 21 Scanned TCM PDFs (HIGH PRIORITY for Granite-Docling-V2-2B)
        tcm_dir = DB_DIR / "专属PDF"
        if tcm_dir.exists():
            for p in sorted(tcm_dir.glob("*.pdf")):
                rel = str(p.relative_to(KB_ROOT))
                ins("tcm_pdf", "pdf_scanned", rel, p.stat().st_size,
                    priority="high", caption=p.stem, status="pending_docling")
                counts["tcm_pdf_scanned"] += 1

        # 2. Yixue PDFs (separate text-layer vs scanned)
        yixue_ext = DB_DIR / "易学" / "pdf_extracted"
        text_stems = set()
        if yixue_ext.exists():
            for ft in yixue_ext.rglob("full_text.txt"):
                if ft.stat().st_size >= 300:
                    text_stems.add(ft.parent.name)
        yixue_dir = DB_DIR / "易学"
        for p in sorted(yixue_dir.rglob("*.pdf")):
            rel = str(p.relative_to(KB_ROOT))
            if p.stem in text_stems:
                ins("yixue_pdf", "pdf_with_text", rel, p.stat().st_size,
                    priority="low", caption=p.stem, status="text_extracted")
                counts["yixue_pdf_text"] += 1
            else:
                ins("yixue_pdf", "pdf_scanned", rel, p.stat().st_size,
                    priority="medium", caption=p.stem, status="pending_docling")
                counts["yixue_pdf_scanned"] += 1

        # 3. Audio / Video files (535 total: 16 high-priority + 519 Ming audiobook)
        ty_dir = DB_DIR / "天涯神贴"
        for p in sorted(ty_dir.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in (".mp3", ".mp4", ".wav", ".m4a"):
                continue
            rel = str(p.relative_to(KB_ROOT))
            if "明朝那些事儿" in rel:
                ins("av_audiobook", "audiobook_mp3", rel, p.stat().st_size,
                    priority="low", caption=p.stem, status="registered_only")
                counts["audiobook_mp3"] += 1
            else:
                mtype = "video_mp4" if ext == ".mp4" else "audio_mp3"
                ins("av_transcript", mtype, rel, p.stat().st_size,
                    priority="high", caption=f"{p.parent.name}/{p.stem}", status="pending_asr")
                counts["av_high_priority"] += 1

        # 4. Register top-level image directory collections (avoid bloating with 490k scan-page rows)
        for scope, img_root in [("yixue_img", DB_DIR / "易学"), ("tianya_img", DB_DIR / "天涯神贴")]:
            for sub in sorted(img_root.iterdir()):
                if not sub.is_dir():
                    continue
                img_cnt = 0
                img_bytes = 0
                samples = []
                for f in sub.rglob("*"):
                    if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".jpx"):
                        img_cnt += 1
                        img_bytes += f.stat().st_size
                        if len(samples) < 5:
                            samples.append(str(f.relative_to(KB_ROOT)))
                if img_cnt > 0:
                    rel = str(sub.relative_to(KB_ROOT))
                    kind = "image_scan_collection" if ("pdf" in sub.name.lower() or img_cnt > 10000) else "image_diagram_collection"
                    ins(scope, kind, rel, img_bytes, priority="medium",
                        caption=f"{sub.name} ({img_cnt:,} 张图)",
                        meta={"image_count": img_cnt, "sample_paths": samples},
                        status="cataloged")
                    counts["image_collections"] += 1

        self.conn.commit()
        self.stats["media_assets"] = counts
        log(f"  media_assets DONE: {counts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scopes", default="tianya,extra,yixue,guji,novels,media",
                    help="Comma-separated scopes to build")
    args = ap.parse_args()
    wanted = [x.strip() for x in args.scopes.split(",") if x.strip()]

    t_all = time.time()
    conn = init_corpus_db(CORPUS_DB)
    b = CorpusBuilder(conn)

    if "tianya" in wanted:
        log("=== [1/6] Building tianya ===")
        b.build_tianya()
    if "extra" in wanted:
        log("=== [2/6] Building extra (yiyao, guyi, pdf_books, pcb) ===")
        b.build_extra()
    if "yixue" in wanted:
        log("=== [3/6] Building yixue ===")
        b.build_yixue()
    if "guji" in wanted:
        log("=== [4/6] Building guji ===")
        b.build_guji()
    if "novels" in wanted:
        log("=== [5/6] Building novels ===")
        b.build_novels()
    if "media" in wanted:
        log("=== [6/6] Registering media_assets ===")
        b.register_media_assets()

    # Save summary meta
    summary = {
        "built_at": NOW_STR(),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "corpus_db": str(CORPUS_DB),
        "corpus_db_mb": round(CORPUS_DB.stat().st_size / 1024 / 1024, 1),
        "scope_stats": b.stats,
    }
    # Add global DB totals
    doc_tot = conn.execute("SELECT COUNT(*), SUM(is_duplicate), SUM(is_empty), SUM(is_garbled) FROM documents").fetchone()
    chk_tot = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    med_tot = conn.execute("SELECT COUNT(*) FROM media_assets").fetchone()[0]
    summary["totals"] = {
        "documents_all": doc_tot[0],
        "duplicates_flagged": doc_tot[1] or 0,
        "empty_or_lost_flagged": doc_tot[2] or 0,
        "garbled_flagged": doc_tot[3] or 0,
        "valid_documents": (doc_tot[0] or 0) - (doc_tot[1] or 0) - (doc_tot[2] or 0) - (doc_tot[3] or 0),
        "clean_chunks": chk_tot,
        "media_assets": med_tot,
    }
    conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('phase1_summary', ?)",
                 (json.dumps(summary, ensure_ascii=False),))
    conn.commit()
    conn.close()

    out_json = REPORTS_DIR / "phase1_corpus_audit.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"=== PHASE 1 COMPLETE in {summary['total_elapsed_s']}s | DB={summary['corpus_db_mb']} MB ===")
    log(json.dumps(summary["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
