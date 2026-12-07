#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2B: Scanned PDF Ingestion via Granite-Docling-V2-2B (Resumable Per-Page)
- Renders scanned PDF pages with pdftoppm, runs Granite-Docling-V2-2B on CUDA bf16.
- Converts <doclang> XML to clean, model-agnostic Markdown (headings, tables, body).
- Checkpoints every single page to kb_v2/parsed_docs/docling/<book>/pages/pXXXX.json.
- Writes clean document + chunks into kb_corpus.db (source_scope='tcm_pdf' or 'yixue_pdf').
"""

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).parent))
from build_corpus import clean_text, content_hash, split_chunks, text_hash
from schema import CORPUS_DB, KB_ROOT, PARSED_DIR, REPORTS_DIR, init_corpus_db

DOCLING_MODEL_DIR = str(Path.home()) + "/Documents/Antigravity/model_bench_20261206/staging/granite-docling-v2-2b"
OUT_BASE = PARSED_DIR / "docling"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def vram_used() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return int(out.splitlines()[0])


def doclang_to_markdown(raw: str) -> str:
    """Convert Granite-Docling <doclang> markup into clean human/RAG-friendly Markdown."""
    s = raw or ""
    # Strip outer tags and location coordinate tags
    s = re.sub(r"</?doclang>", "", s)
    s = re.sub(r"<location\s+value=\"[^\"]*\"\s*/?>", "", s)

    # Convert tables into Markdown tables
    def _tbl_rep(m):
        inner = m.group(1)
        rows = [r.strip() for r in inner.split("<nl/>") if r.strip()]
        md_rows = []
        for idx, r in enumerate(rows):
            cells = re.split(r"<(?:ched|fcel|ecel|lcel|ucel|xcel)\s*/?>", r)
            cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]
            # Drop leading empty cell from split
            if cells and cells[0] == "":
                cells = cells[1:]
            if not cells:
                continue
            md_rows.append("| " + " | ".join(cells) + " |")
            if idx == 0:
                md_rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
        return "\n\n" + "\n".join(md_rows) + "\n\n"

    s = re.sub(r"<table>(.*?)</table>", _tbl_rep, s, flags=re.S)

    # Headings
    def _h_rep(m):
        lvl = int(m.group(1)) if m.group(1).isdigit() else 2
        lvl = max(1, min(4, lvl))
        txt = re.sub(r"<[^>]+>", "", m.group(2)).strip()
        return f"\n\n{'#' * lvl} {txt}\n\n" if txt else ""

    s = re.sub(r"<heading[^>]*level=\"(\d+)\"[^>]*>(.*?)</heading>", _h_rep, s, flags=re.S)
    s = re.sub(r"<section_header[^>]*>(.*?)</section_header>", lambda m: "\n\n## " + re.sub(r"<[^>]+>", "", m.group(1)).strip() + "\n\n", s, flags=re.S)
    s = re.sub(r"<list_item[^>]*>(.*?)</list_item>", lambda m: "\n- " + re.sub(r"<[^>]+>", "", m.group(1)).strip(), s, flags=re.S)
    s = re.sub(r"<(?:text|caption|footnote|formula)[^>]*>(.*?)</(?:text|caption|footnote|formula)>",
               lambda m: "\n" + re.sub(r"<[^>]+>", "", m.group(1)).strip() + "\n", s, flags=re.S)
    # Remove any leftover XML tags
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    return clean_text(s)


def get_pdf_page_count(pdf_path: Path) -> int:
    out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True, errors="replace")
    m = re.search(r"Pages:\s+(\d+)", out)
    return int(m.group(1)) if m else 0


def parse_pdf_pages(pdf_path: Path, scope: str, start_page: int, end_page: int, asset_id: int = None):
    total_pages = get_pdf_page_count(pdf_path)
    end_page = min(end_page, total_pages) if end_page > 0 else total_pages
    start_page = max(1, start_page)

    slug = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", pdf_path.stem).strip("_")[:80]
    book_dir = OUT_BASE / slug
    pages_dir = book_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # Check which pages still need inference
    todo_pages = [p for p in range(start_page, end_page + 1) if not (pages_dir / f"p{p:04d}.json").exists()]
    log(f"Book: {pdf_path.name} (total={total_pages}p) | range={start_page}..{end_page} | todo={len(todo_pages)} pages")

    vram_peak = vram_used()
    t_all = time.time()

    if todo_pages:
        t0 = time.time()
        processor = AutoProcessor.from_pretrained(DOCLING_MODEL_DIR)
        model = AutoModelForImageTextToText.from_pretrained(
            DOCLING_MODEL_DIR, dtype=torch.bfloat16
        ).to("cuda:0").eval()
        vram_peak = max(vram_peak, vram_used())
        log(f"Loaded Granite-Docling-V2-2B in {time.time()-t0:.2f}s | VRAM={vram_peak} MiB")

        with tempfile.TemporaryDirectory(prefix="docling_pages_") as tmpdir:
            for idx, pno in enumerate(todo_pages, 1):
                prefix = Path(tmpdir) / f"page_{pno:04d}"
                subprocess.check_call(
                    ["pdftoppm", "-png", "-r", "140", "-f", str(pno), "-l", str(pno), str(pdf_path), str(prefix)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                pngs = sorted(Path(tmpdir).glob(f"page_{pno:04d}*.png"))
                if not pngs:
                    continue
                img = Image.open(pngs[0]).convert("RGB")
                if max(img.size) > 1024:
                    img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

                messages = [{"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": "<doclang>"},
                ]}]
                inputs = processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
                ).to("cuda:0")
                if inputs.get("pixel_values") is not None:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

                t1 = time.time()
                with torch.inference_mode():
                    gen = model.generate(**inputs, max_new_tokens=1536, do_sample=False)
                torch.cuda.synchronize()
                elapsed = round(time.time() - t1, 2)
                vram_peak = max(vram_peak, vram_used())

                raw = processor.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
                eos = processor.tokenizer.eos_token or ""
                if eos and raw.endswith(eos):
                    raw = raw[:-len(eos)]
                md = doclang_to_markdown(raw)

                rec = {"page": pno, "elapsed_s": elapsed, "chars": len(md), "markdown": md, "raw_len": len(raw)}
                (pages_dir / f"p{pno:04d}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                pngs[0].unlink(missing_ok=True)
                if idx % 5 == 0 or idx == len(todo_pages) or idx == 1:
                    log(f"  [{idx}/{len(todo_pages)}] p.{pno}: {elapsed}s, {len(md)} chars, VRAM={vram_peak} MiB")

    # Assemble all parsed pages for this book into permanent Markdown + ingest into kb_corpus.db
    parsed_files = sorted(pages_dir.glob("p*.json"))
    page_records = [json.loads(f.read_text(encoding="utf-8")) for f in parsed_files]
    md_parts = [f"# {pdf_path.stem}", "", f"> 源文件：`{pdf_path.relative_to(KB_ROOT)}` ｜ 总页数：{total_pages} ｜ 已解析页数：{len(page_records)} ｜ 引擎：`granite-docling-v2-2b`", ""]
    combined_chunks = []
    full_text_acc = []

    for rec in page_records:
        pno = rec["page"]
        txt = (rec["markdown"] or "").strip()
        if not txt:
            continue
        md_parts.append(f"## 第 {pno} 页\n\n{txt}\n")
        full_text_acc.append(f"[第{pno}页]\n{txt}")
        # Chunk each page (or merge short adjacent pages cleanly)
        if len(txt) >= 35:
            for sub_idx, (_, ct) in enumerate(split_chunks(txt, chunk_size=1400, overlap=150, max_chunks=4)):
                combined_chunks.append((f"p.{pno}" if sub_idx == 0 else f"p.{pno}.{sub_idx+1}", ct))

    md_out = book_dir / f"{slug}.md"
    md_out.write_text("\n".join(md_parts), encoding="utf-8")

    # Ingest into kb_corpus.db
    conn = init_corpus_db(CORPUS_DB)
    rel = str(pdf_path.relative_to(KB_ROOT))
    suid = f"{scope}:{rel}"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_plain = "\n\n".join(full_text_acc)
    ctx = f"[中医扫描教材OCR|{pdf_path.stem}]" if scope == "tcm_pdf" else f"[易学扫描PDF|{pdf_path.stem}]"

    old = conn.execute("SELECT doc_id FROM documents WHERE source_uid=?", (suid,)).fetchone()
    if old:
        conn.execute("DELETE FROM chunks WHERE doc_id=?", (old[0],))
        conn.execute("DELETE FROM documents WHERE doc_id=?", (old[0],))

    cur = conn.execute(
        """INSERT INTO documents(
            source_scope, source_uid, title, author, category, rel_path,
            content_hash, is_duplicate, is_empty, is_garbled, char_count,
            parse_engine, meta_json, updated_at
        ) VALUES (?,?,?,?,?,?,?,0,?,0,?,?,?,?)""",
        (
            scope, suid, pdf_path.stem, "", "中医药学高级丛书" if scope == "tcm_pdf" else "易学扫描PDF",
            rel, content_hash(full_plain) if full_plain else f"empty:{suid}",
            int(len(full_plain) < 40), len(full_plain), "granite-docling-v2-2b",
            json.dumps({
                "total_pages": total_pages,
                "parsed_pages": len(page_records),
                "page_span": f"{page_records[0]['page']}..{page_records[-1]['page']}" if page_records else "",
                "md_path": str(md_out.relative_to(KB_ROOT)),
            }, ensure_ascii=False),
            now,
        ),
    )
    doc_id = cur.lastrowid
    for seq, (pr, ct) in enumerate(combined_chunks):
        conn.execute(
            """INSERT INTO chunks(doc_id, source_scope, seq, page_range, context_head, text, text_hash, char_count)
            VALUES (?,?,?,?,?,?,?,?)""",
            (doc_id, scope, seq, pr, ctx, ct, text_hash(ctx, ct), len(ct)),
        )
    status = "parsed" if len(page_records) >= total_pages else "partial_parsed"
    if asset_id is not None:
        conn.execute("UPDATE media_assets SET doc_id=?, status=?, updated_at=? WHERE asset_id=?",
                     (doc_id, status, now, asset_id))
    else:
        conn.execute("UPDATE media_assets SET doc_id=?, status=?, updated_at=? WHERE rel_path=?",
                     (doc_id, status, now, rel))
    conn.commit()
    conn.close()

    avg_s = round(sum(r["elapsed_s"] for r in page_records) / max(len(page_records), 1), 2)
    summary = {
        "completed_at": now,
        "book": pdf_path.name,
        "rel_path": rel,
        "total_pages": total_pages,
        "parsed_pages": len(page_records),
        "avg_s_per_page": avg_s,
        "est_full_book_min": round(total_pages * avg_s / 60, 1),
        "total_chars": len(full_plain),
        "chunks_inserted": len(combined_chunks),
        "vram_peak_mib": vram_peak,
        "elapsed_s": round(time.time() - t_all, 2),
        "md_path": str(md_out),
        "sample_pages": [
            {"page": r["page"], "chars": r["chars"], "preview": (r["markdown"] or "")[:240]}
            for r in page_records[:6]
        ],
    }
    (REPORTS_DIR / "phase2b_docling_sample_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"=== PHASE 2B SAMPLE DONE: {pdf_path.name} ({len(page_records)}/{total_pages}p) | {avg_s}s/p | {len(full_plain)} chars | {len(combined_chunks)} chunks | peak VRAM={vram_peak} MiB ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="Absolute path or substring match in 专属PDF/")
    ap.add_argument("--scope", default="tcm_pdf")
    ap.add_argument("--start-page", type=int, default=1)
    ap.add_argument("--end-page", type=int, default=20)
    args = ap.parse_args()

    p = Path(args.pdf)
    if not p.exists():
        cands = sorted((KB_ROOT / "数据库/专属PDF").glob(f"*{args.pdf}*.pdf"))
        if not cands:
            raise FileNotFoundError(f"No PDF matching {args.pdf}")
        p = cands[0]
    parse_pdf_pages(p, args.scope, args.start_page, args.end_page)


if __name__ == "__main__":
    main()
