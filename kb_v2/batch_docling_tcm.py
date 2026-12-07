#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resumable batch runner for parsing the 21 scanned TCM textbooks in 专属PDF/
using Granite-Docling-V2-2B (per-page checkpointed, safe to stop & resume anytime).
Usage:
  ~/agents-workspace/embed-venv/bin/python batch_docling_tcm.py --book "中医诊断学"
  ~/agents-workspace/embed-venv/bin/python batch_docling_tcm.py --all --max-pages-per-book 100
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ingest_docling import parse_pdf_pages
from schema import DB_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default="", help="Substring match for a specific TCM PDF")
    ap.add_argument("--all", action="store_true", help="Process all 21 TCM PDFs smallest->largest")
    ap.add_argument("--start-page", type=int, default=1)
    ap.add_argument("--max-pages-per-book", type=int, default=0, help="0 = full book")
    args = ap.parse_args()

    tcm_dir = DB_DIR / "专属PDF"
    pdfs = sorted(tcm_dir.glob("*.pdf"), key=lambda p: p.stat().st_size)
    if args.book:
        pdfs = [p for p in pdfs if args.book in p.name]
    elif not args.all:
        print("Specify --book <name> or --all. Available books (smallest -> largest):")
        for p in pdfs:
            print(f"  {p.stat().st_size/1024/1024:6.1f} MB  {p.name}")
        return

    for p in pdfs:
        end_p = (args.start_page + args.max_pages_per_book - 1) if args.max_pages_per_book > 0 else 0
        parse_pdf_pages(p, scope="tcm_pdf", start_page=args.start_page, end_page=end_p)


if __name__ == "__main__":
    main()
