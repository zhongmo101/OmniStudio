#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verified ComfyUI workflow JSON builders (all use VAEDecodeTiled for 8 GB VRAM safety)."""


def _node(cls, **inputs):
    return {"class_type": cls, "inputs": inputs}


DEFAULT_NEG = (
    "lowres, bad anatomy, bad hands, extra fingers, missing fingers, blurry, "
    "deformed, worst quality, low quality, watermark, signature"
)


def wf_flux3_klein(prefix, pos, neg, w, h, seed, steps=16):
    return {
        "1": _node("UnetLoaderGGUF", unet_name="FLUX-3-Image-Klein-AD-Q5_K.gguf"),
        "2": _node("CLIPLoader", clip_name="qwen3vl_4b_int8_convrot.safetensors", type="flux3", device="default"),
        "3": _node("VAELoader", vae_name="flux2-vae.safetensors"),
        "4": _node("CLIPTextEncode", text=pos, clip=["2", 0]),
        "5": _node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": _node("EmptyFlux2LatentImage", width=w, height=h, batch_size=1),
        "7": _node("Flux2Scheduler", steps=steps, width=w, height=h),
        "8": _node("KSamplerSelect", sampler_name="euler"),
        "9": _node("CFGGuider", model=["1", 0], positive=["4", 0], negative=["5", 0], cfg=1.0),
        "10": _node("RandomNoise", noise_seed=seed),
        "11": _node("SamplerCustomAdvanced", noise=["10", 0], guider=["9", 0],
                    sampler=["8", 0], sigmas=["7", 0], latent_image=["6", 0]),
        "12": _node("VAEDecodeTiled", samples=["11", 0], vae=["3", 0],
                    tile_size=384, overlap=64, temporal_size=64, temporal_overlap=8),
        "13": _node("SaveImage", filename_prefix=prefix, images=["12", 0]),
    }


def wf_flux3_klein_uncensored(prefix, pos, neg, w, h, seed, steps=16):
    return {
        "1": _node("UnetLoaderGGUF", unet_name="FLUX-3-Image-Klein-AD-Q5_K.gguf"),
        "2": _node("CLIPLoaderGGUF", clip_name="Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf", type="flux3"),
        "3": _node("VAELoader", vae_name="flux2-vae.safetensors"),
        "4": _node("CLIPTextEncode", text=pos, clip=["2", 0]),
        "5": _node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": _node("EmptyFlux2LatentImage", width=w, height=h, batch_size=1),
        "7": _node("Flux2Scheduler", steps=steps, width=w, height=h),
        "8": _node("KSamplerSelect", sampler_name="euler"),
        "9": _node("CFGGuider", model=["1", 0], positive=["4", 0], negative=["5", 0], cfg=1.0),
        "10": _node("RandomNoise", noise_seed=seed),
        "11": _node("SamplerCustomAdvanced", noise=["10", 0], guider=["9", 0],
                    sampler=["8", 0], sigmas=["7", 0], latent_image=["6", 0]),
        "12": _node("VAEDecodeTiled", samples=["11", 0], vae=["3", 0],
                    tile_size=384, overlap=64, temporal_size=64, temporal_overlap=8),
        "13": _node("SaveImage", filename_prefix=prefix, images=["12", 0]),
    }


def wf_krea2_snofs(prefix, pos, neg, w, h, seed, steps=8):
    return {
        "1": _node("UnetLoaderGGUF", unet_name="krea2_turbo-Q4_K_M.gguf"),
        "10": _node("LoraLoaderModelOnly", model=["1", 0], lora_name="snofs_krea_v1_4.safetensors", strength_model=0.85),
        "2": _node("CLIPLoader", clip_name="qwen3vl_4b_int8_convrot.safetensors", type="krea2", device="default"),
        "3": _node("VAELoader", vae_name="qwen_image_vae.safetensors"),
        "4": _node("CLIPTextEncode", text=pos, clip=["2", 0]),
        "5": _node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": _node("EmptySD3LatentImage", width=w, height=h, batch_size=1),
        "7": _node("KSampler", seed=seed, steps=steps, cfg=1.0, sampler_name="euler",
                   scheduler="simple", denoise=1.0, model=["10", 0],
                   positive=["4", 0], negative=["5", 0], latent_image=["6", 0]),
        "8": _node("VAEDecodeTiled", samples=["7", 0], vae=["3", 0],
                   tile_size=384, overlap=64, temporal_size=64, temporal_overlap=8),
        "9": _node("SaveImage", filename_prefix=prefix, images=["8", 0]),
    }


def wf_kromoss_dmd2(prefix, pos, neg, w, h, seed, steps=8):
    return {
        "1": _node("UNETLoader", unet_name="kromoss_int8_convrot.safetensors", weight_dtype="default"),
        "10": _node("LoraLoaderModelOnly", model=["1", 0], lora_name="8-steps-dmd2-lora.safetensors", strength_model=1.0),
        "2": _node("CLIPLoader", clip_name="qwen3.5_9b_w4a8_gptq.safetensors", type="moss_image", device="default"),
        "3": _node("VAELoader", vae_name="flux2-vae.safetensors"),
        "4": _node("CLIPTextEncode", text=pos, clip=["2", 0]),
        "5": _node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": _node("EmptyFlux2LatentImage", width=w, height=h, batch_size=1),
        "7": _node("KSampler", seed=seed, steps=steps, cfg=1.0, sampler_name="euler",
                   scheduler="simple", denoise=1.0, model=["10", 0],
                   positive=["4", 0], negative=["5", 0], latent_image=["6", 0]),
        "8": _node("VAEDecodeTiled", samples=["7", 0], vae=["3", 0],
                   tile_size=384, overlap=64, temporal_size=64, temporal_overlap=8),
        "9": _node("SaveImage", filename_prefix=prefix, images=["8", 0]),
    }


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


def wf_moss_sft_4step(prefix, pos, neg, w, h, seed, steps=4):
    return {
        "1": _node("UNETLoader", unet_name="moss_image_sft_int8_convrot.safetensors", weight_dtype="default"),
        "10": _node("LoraLoaderModelOnly", model=["1", 0], lora_name="moss_sft_4step_rank_64_lora_comfyui.safetensors", strength_model=1.0),
        "2": _node("CLIPLoader", clip_name="qwen3.5_9b_w4a8_gptq.safetensors", type="moss_image", device="default"),
        "3": _node("VAELoader", vae_name="flux2-vae.safetensors"),
        "4": _node("CLIPTextEncode", text=pos, clip=["2", 0]),
        "5": _node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": _node("EmptyFlux2LatentImage", width=w, height=h, batch_size=1),
        "7": _node("KSampler", seed=seed, steps=steps, cfg=1.0, sampler_name="euler",
                   scheduler="simple", denoise=1.0, model=["10", 0],
                   positive=["4", 0], negative=["5", 0], latent_image=["6", 0]),
        "8": _node("VAEDecodeTiled", samples=["7", 0], vae=["3", 0],
                   tile_size=384, overlap=64, temporal_size=64, temporal_overlap=8),
        "9": _node("SaveImage", filename_prefix=prefix, images=["8", 0]),
    }


COMFY_MODELS = {
    "img/flux3-klein": {
        "name": "FLUX.3-Image-Klein (AD-Q5_K)",
        "default_steps": 16,
        "heavy_vram": False,
        "builder": lambda p, pos, neg, w, h, s, st: wf_flux3_klein(p, pos, neg, w, h, s, st or 16),
    },
    "img/flux3-klein-uncensored": {
        "name": "FLUX.3-Klein Q5 + Uncensored Q8 TE (无审查赛博/写实)",
        "default_steps": 16,
        "heavy_vram": True,
        "builder": lambda p, pos, neg, w, h, s, st: wf_flux3_klein_uncensored(p, pos, neg, w, h, s, st or 16),
    },
    "img/krea2-turbo-snofs": {
        "name": "Krea-2-Turbo + SNOFS v1.4 (写实摄影#1)",
        "default_steps": 8,
        "heavy_vram": True,
        "builder": lambda p, pos, neg, w, h, s, st: wf_krea2_snofs(p, pos, neg, w, h, s, st or 8),
    },
    "img/kromoss-dmd2": {
        "name": "Kromoss INT8 + 8-step DMD2 (油画/时尚)",
        "default_steps": 8,
        "heavy_vram": True,
        "builder": lambda p, pos, neg, w, h, s, st: wf_kromoss_dmd2(p, pos, neg, w, h, s, st or 8),
    },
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
    "img/moss-sft-4step": {
        "name": "MOSS-Image SFT + 4-step LoRA (极速写实)",
        "default_steps": 4,
        "heavy_vram": True,
        "builder": lambda p, pos, neg, w, h, s, st: wf_moss_sft_4step(p, pos, neg, w, h, s, st or 4),
    },
}
