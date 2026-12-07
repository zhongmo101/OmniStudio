#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2A: High-Priority Audio/Video ASR Ingestion into kb_corpus.db
- Uses Nemotron-3.5-ASR-Streaming-0.6B (.nemo loaded directly into Transformers AutoModelForRNNT).
- Chunks long audio into 60s segments so VRAM stays <= 2.2 GB on RTX 4060 8 GB.
- Saves permanent model-agnostic Markdown transcripts to kb_v2/parsed_docs/asr/.
- Inserts clean documents + chunks into kb_corpus.db and updates media_assets.status='parsed'.
"""

import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
import torch
from transformers import AutoConfig, AutoModelForRNNT, AutoProcessor, GenerationConfig

sys.path.insert(0, str(Path(__file__).parent))
from build_corpus import clean_text, content_hash, split_chunks, text_hash
from schema import CORPUS_DB, KB_ROOT, PARSED_DIR, REPORTS_DIR, find_ext_model_root, init_corpus_db

ASR_DIR = find_ext_model_root() / "ASR" / "nemotron-3.5-asr-streaming-0.6b"
NEMO_FILE = ASR_DIR / "nemotron-3.5-asr-streaming-0.6b.nemo"
OUT_MD_DIR = PARSED_DIR / "asr"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def vram_used() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return int(out.splitlines()[0])


def map_nemo_key(k: str):
    if k.startswith("preprocessor."):
        return None
    reps = [
        ("encoder.pre_encode.out.", "encoder.subsampling.linear."),
        ("encoder.pre_encode.conv.0.", "encoder.subsampling.conv_in."),
        ("encoder.pre_encode.conv.2.", "encoder.subsampling.layers.0.depthwise_conv."),
        ("encoder.pre_encode.conv.3.", "encoder.subsampling.layers.0.pointwise_conv."),
        ("encoder.pre_encode.conv.5.", "encoder.subsampling.layers.1.depthwise_conv."),
        ("encoder.pre_encode.conv.6.", "encoder.subsampling.layers.1.pointwise_conv."),
        (".conv.batch_norm.", ".conv.norm."),
        (".self_attn.pos_bias_u", ".self_attn.bias_u"),
        (".self_attn.pos_bias_v", ".self_attn.bias_v"),
        (".self_attn.linear_q.", ".self_attn.q_proj."),
        (".self_attn.linear_k.", ".self_attn.k_proj."),
        (".self_attn.linear_v.", ".self_attn.v_proj."),
        (".self_attn.linear_out.", ".self_attn.o_proj."),
        (".self_attn.linear_pos.", ".self_attn.relative_k_proj."),
        ("decoder.prediction.embed.", "decoder.embedding."),
        ("decoder.prediction.dec_rnn.lstm.", "decoder.lstm."),
        ("joint.enc.", "encoder_projector."),
        ("joint.pred.", "decoder.decoder_projector."),
        ("joint.joint_net.2.", "joint.head."),
        ("prompt_kernel.0.", "prompt_projector.linear_1."),
        ("prompt_kernel.2.", "prompt_projector.linear_2."),
    ]
    for old, new in reps:
        if old in k:
            k = k.replace(old, new)
    return k


def load_asr_model():
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(str(ASR_DIR))
    cfg = AutoConfig.from_pretrained(str(ASR_DIR))
    with tarfile.open(str(NEMO_FILE), "r") as tf:
        raw = tf.extractfile("model_weights.ckpt").read()
    nemo_sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    hf_sd = {}
    for k, v in nemo_sd.items():
        nk = map_nemo_key(k)
        if nk is not None:
            hf_sd[nk] = v
    del nemo_sd, raw

    model = AutoModelForRNNT.from_config(cfg)
    model.generation_config = GenerationConfig.from_pretrained(str(ASR_DIR))
    missing, unexpected = model.load_state_dict(hf_sd, strict=True)
    assert not missing and not unexpected, f"Mismatch: missing={missing}, unexpected={unexpected}"
    model = model.to(device="cuda:0", dtype=torch.bfloat16).eval()
    log(f"Loaded Nemotron-3.5-ASR-0.6B from .nemo in {time.time()-t0:.2f}s | VRAM={vram_used()} MiB")
    return processor, model


def media_to_16k_float(media_path: Path):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.check_call(
            ["ffmpeg", "-y", "-i", str(media_path), "-vn", "-ar", "16000", "-ac", "1", "-f", "wav", wav_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        sr, data = wavfile.read(wav_path)
        if data.ndim > 1:
            data = data[:, 0]
        audio = data.astype(np.float32) / 32768.0
        return audio, sr
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


def fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def transcribe_long(processor, model, audio: np.ndarray, sr: int, win_s: int = 55):
    total_s = len(audio) / sr
    win = win_s * sr
    segs = []
    pos = 0
    while pos < len(audio):
        end = min(len(audio), pos + win)
        chunk = audio[pos:end]
        if len(chunk) < int(0.3 * sr):
            break
        inputs = processor(chunk, sampling_rate=sr, language="auto")
        inputs.to("cuda:0", dtype=torch.bfloat16)
        with torch.inference_mode():
            out = model.generate(**inputs, return_dict_in_generate=True)
        txt = processor.decode(out.sequences, skip_special_tokens=True)
        if isinstance(txt, list):
            txt = txt[0]
        txt = clean_text(txt)
        if txt:
            segs.append((pos / sr, end / sr, txt))
        pos = end
    return total_s, segs


def main():
    OUT_MD_DIR.mkdir(parents=True, exist_ok=True)
    conn = init_corpus_db(CORPUS_DB)
    rows = conn.execute(
        "SELECT asset_id, rel_path, caption, media_type FROM media_assets WHERE status='pending_asr' AND priority='high' ORDER BY asset_id"
    ).fetchall()
    log(f"Found {len(rows)} high-priority audio/video assets for ASR.")
    if not rows:
        return

    processor, model = load_asr_model()
    vram_peak = vram_used()
    results = []

    for idx, (aid, rel_path, caption, mtype) in enumerate(rows, 1):
        abs_p = KB_ROOT / rel_path
        if not abs_p.exists():
            log(f"  [{idx}/{len(rows)}] MISSING: {rel_path}")
            continue
        t0 = time.time()
        try:
            audio, sr = media_to_16k_float(abs_p)
            dur_s, segs = transcribe_long(processor, model, audio, sr)
            torch.cuda.synchronize()
            elapsed = round(time.time() - t0, 2)
            vram_peak = max(vram_peak, vram_used())

            # Build permanent model-agnostic Markdown transcript
            title = abs_p.stem
            cat = abs_p.parent.name
            md_lines = [
                f"# {title}",
                "",
                f"> 来源：`{rel_path}` ｜ 时长：`{fmt_ts(dur_s)}` ｜ 转写引擎：`nemotron-3.5-asr-streaming-0.6b`",
                "",
            ]
            plain_parts = []
            for st_s, ed_s, txt in segs:
                md_lines.append(f"- **[{fmt_ts(st_s)}–{fmt_ts(ed_s)}]** {txt}")
                plain_parts.append(f"[{fmt_ts(st_s)}–{fmt_ts(ed_s)}] {txt}")
            md_text = "\n".join(md_lines) + "\n"
            full_plain = "\n".join(plain_parts)

            md_file = OUT_MD_DIR / f"{aid:04d}_{title}.md"
            md_file.write_text(md_text, encoding="utf-8")

            # Insert/update into kb_corpus.db
            suid = f"av_transcript:{rel_path}"
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            chash = content_hash(full_plain) if full_plain else f"empty:{suid}"
            ctx = f"[音视频转写|{cat}|{title}]"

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
                    "av_transcript", suid, title, "", cat, rel_path,
                    chash, int(len(full_plain) < 10), len(full_plain),
                    "nemotron-asr-0.6b",
                    json.dumps({"duration_s": round(dur_s, 1), "media_type": mtype, "md_path": str(md_file.relative_to(KB_ROOT))}, ensure_ascii=False),
                    now,
                ),
            )
            doc_id = cur.lastrowid
            chunks = split_chunks(full_plain, chunk_size=1200, overlap=150, max_chunks=24)
            for seq, (pr, ct) in enumerate(chunks):
                conn.execute(
                    """INSERT INTO chunks(doc_id, source_scope, seq, page_range, context_head, text, text_hash, char_count)
                    VALUES (?,?,?,?,?,?,?,?)""",
                    (doc_id, "av_transcript", seq, pr, ctx, ct, text_hash(ctx, ct), len(ct)),
                )
            conn.execute(
                "UPDATE media_assets SET doc_id=?, status='parsed', updated_at=? WHERE asset_id=?",
                (doc_id, now, aid),
            )
            conn.commit()
            rtf = round(elapsed / max(dur_s, 0.1), 4)
            results.append({
                "title": title, "rel_path": rel_path, "duration_s": round(dur_s, 1),
                "elapsed_s": elapsed, "rtf": rtf, "chars": len(full_plain), "chunks": len(chunks),
                "preview": full_plain[:180],
            })
            log(f"  [{idx}/{len(rows)}] OK {title}: {dur_s:.1f}s -> {elapsed}s (RTF={rtf}), {len(full_plain)} chars, {len(chunks)} chunks")
        except Exception as e:
            log(f"  [{idx}/{len(rows)}] ERR {rel_path}: {e}")
            results.append({"title": abs_p.stem, "rel_path": rel_path, "error": str(e)})

    report = {
        "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "vram_peak_mib": vram_peak,
        "total_items": len(results),
        "ok_items": sum(1 for r in results if "error" not in r),
        "total_audio_s": round(sum(r.get("duration_s", 0) for r in results), 1),
        "total_elapsed_s": round(sum(r.get("elapsed_s", 0) for r in results), 2),
        "items": results,
    }
    (REPORTS_DIR / "phase2a_asr_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    conn.close()
    log(f"=== PHASE 2A DONE: {report['ok_items']}/{report['total_items']} OK | audio={report['total_audio_s']}s in {report['total_elapsed_s']}s | peak VRAM={vram_peak} MiB ===")


if __name__ == "__main__":
    main()
