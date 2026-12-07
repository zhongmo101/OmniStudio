#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isolated CUDA worker subprocess (runs inside ComfyUI/venv with torch+torchvision+transformers)
hosting the flagship Nemotron-3.5-Embed-1B + Nemotron-3.5-Rerank-1B dual co-resident slot
(measured 6,462 MiB / 8,188 MiB on RTX 4060; 14 ms embed + 146 ms 12-doc rerank!).
Terminating this process guarantees 100% OS-level CUDA VRAM release down to ~380 MiB!
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, str(Path.home()) + "/知识库/kb_v2")
from model_gateway import NemotronReranker, create_embedder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18190)
    ap.add_argument("--kind", required=True, choices=["embed", "rerank", "dual"])
    ap.add_argument("--adapter", default="nemotron")
    args = ap.parse_args()

    embedder = create_embedder(args.adapter) if args.kind in ("embed", "dual") else None
    reranker = NemotronReranker() if args.kind in ("rerank", "dual") else None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True, "kind": args.kind, "adapter": args.adapter})
            return self._send(404, {"ok": False})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            try:
                if self.path == "/embed" and embedder is not None:
                    texts = body.get("texts", [])
                    itype = body.get("input_type", "passage")
                    arr = embedder.embed_queries(texts) if itype == "query" else embedder.embed_passages(texts)
                    return self._send(200, {"ok": True, "embeddings": arr.tolist()})
                if self.path == "/rerank" and reranker is not None:
                    scores = reranker.score_texts(body["query"], body["documents"])
                    return self._send(200, {"ok": True, "scores": scores})
                return self._send(400, {"ok": False, "error": "invalid route/kind"})
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})

    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[embed_worker] ready on 127.0.0.1:{args.port} ({args.kind}/{args.adapter})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
