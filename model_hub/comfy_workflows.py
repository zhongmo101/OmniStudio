#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verified ComfyUI workflow JSON builders (all use VAEDecodeTiled for 8 GB VRAM safety)."""


def _node(cls, **inputs):
    return {"class_type": cls, "inputs": inputs}


DEFAULT_NEG = (
    "lowres, bad anatomy, bad hands, extra fingers, missing fingers, blurry, "
    "deformed, worst quality, low quality, watermark, signature"
)


def wf_anima(unet_name, default_steps, cfg, prefix, pos, neg, w, h, seed, steps=None):
    st = steps or default_steps
    return {
        "1": _node("UNETLoader", unet_name=unet_name, weight_dtype="default"),
        "2": _node("CLIPLoader", clip_name="qwen_3_06b_base.safetensors", type="stable_diffusion", device="default"),
        "3": _node("VAELoader", vae_name="qwen_image_vae.safetensors"),
        "4": _node("CLIPTextEncode", text=pos, clip=["2", 0]),
        "5": _node("CLIPTextEncode", text=neg or DEFAULT_NEG, clip=["2", 0]) if cfg > 1.0 else _node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": _node("EmptySD3LatentImage", width=w, height=h, batch_size=1),
        "7": _node("KSampler", seed=seed, steps=st, cfg=cfg, sampler_name="euler",
                   scheduler="simple", denoise=1.0, model=["1", 0],
                   positive=["4", 0], negative=["5", 0], latent_image=["6", 0]),
        "8": _node("VAEDecodeTiled", samples=["7", 0], vae=["3", 0],
                   tile_size=384, overlap=64, temporal_size=64, temporal_overlap=8),
        "9": _node("SaveImage", filename_prefix=prefix, images=["8", 0]),
    }


COMFY_MODELS = {
    "img/anima-aesthetic": {
        "name": "Anima Aesthetic v1.1 (Pixiv 二次元#1)",
        "default_steps": 24,
        "heavy_vram": False,
        "builder": lambda p, pos, neg, w, h, s, st: wf_anima("anima-aesthetic-v1.1.safetensors", 24, 4.0, p, pos, neg, w, h, s, st),
    },
    "img/anima-turbo": {
        "name": "Anima Turbo v1.2b (15s 极速二次元)",
        "default_steps": 8,
        "heavy_vram": False,
        "builder": lambda p, pos, neg, w, h, s, st: wf_anima("anima-turbo-v1.2b.safetensors", 8, 1.0, p, pos, neg, w, h, s, st),
    },
}
