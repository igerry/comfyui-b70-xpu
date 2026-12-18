"""Work around a torch XPU SDPA bug: half-precision attention against a very short key/value sequence (2026-12-18).

torch 2.14.1+xpu F.scaled_dot_product_attention in bf16 intermittently returns NaN/inf when the key/value sequence
is short and the query sequence long. Measured on the B70 with random inputs (build/upgrade049/sdpa_sweep.py,
100 calls per cell, bad calls out of 100), heads 16:
    head dim 128, kv 16:  q 4096: 0   q 5248: 3   q 8192: 10   q 16384: 49
    head dim 128, kv 32:  q 8192: 7   q 16384: 22;   kv 64: q 5248: 1;   kv >= 128: 0 everywhere
    head dim 64,  kv 16:  q 5248: 4   q 8192: 58   q 16384: 86;   kv 64: q 4096: 2
Making q/k/v contiguous does not help (repro 5-9 bad of 200 at q 5248); the math backend and fp32 inputs give 0 of 200.
This is what broke ACE Music V1 Flash songs: RefinerBlock's bank attention (5248 audio queries for a 210 s song against
a 16-entry key/value bank) put NaN rows into the latent, and the decoder's normalisation turned the whole song into
constant noise. 210 s songs were bad every time, 60 s songs (1491 queries) occasionally.

ComfyUI's attention_pytorch looks up comfy.ops.scaled_dot_product_attention at call time, so wrapping that one
function covers every model that reaches PyTorch attention, whether or not the OmniXPU attention adapter is on
(the adapter's own fallback is attention_pytorch). Calls on XPU with a half-precision query, a key/value sequence
shorter than 128 and a query sequence of at least 1024 run in fp32 and are cast back; everything else is untouched.
Cost at q 5248, kv 16: 0.81 ms (bf16) -> 1.36 ms per call.
OMNIXPU_SDPA_TINY_KV=0 disables. Deployed as ComfyUI-OmniXPU/fixes/xpu_sdpa_tiny_kv.py.
"""
import logging
import os

log = logging.getLogger("ComfyUI-OmniXPU")
_applied = False
KV_BELOW = 128
Q_FROM = 1024
_COUNTS = {}
_REASONS = {}


def get_stats():
    return {"applied": _applied, "counts": dict(_COUNTS), "reasons": dict(_REASONS)}


def apply():
    global _applied
    if _applied:
        return True, "already applied"
    if os.environ.get("OMNIXPU_SDPA_TINY_KV", "1") == "0":
        return False, "disabled by OMNIXPU_SDPA_TINY_KV=0"
    try:
        import torch
        import comfy.ops
    except ImportError as e:
        return False, f"import failed: {e}"
    if not hasattr(comfy.ops, "scaled_dot_product_attention"):
        return False, "comfy.ops has no scaled_dot_product_attention"

    orig = comfy.ops.scaled_dot_product_attention
    half = (torch.bfloat16, torch.float16)
    _COUNTS.update(fp32=0)

    def scaled_dot_product_attention(q, k, v, *args, **kwargs):
        if (q.device.type == "xpu" and q.dtype in half and q.dim() >= 3
                and k.shape[-2] < KV_BELOW and q.shape[-2] >= Q_FROM):
            _COUNTS["fp32"] += 1
            key = f"q{q.shape[-2]},kv{k.shape[-2]},d{q.shape[-1]}"
            if key not in _REASONS and len(_REASONS) < 32:
                log.info("[OmniXPU] tiny-kv attention in fp32: %s %s", key, q.dtype)
            _REASONS[key] = _REASONS.get(key, 0) + 1
            args = list(args)
            mask = args[0] if args else kwargs.get("attn_mask")
            if mask is not None and mask.is_floating_point():
                mask = mask.float()
                if args:
                    args[0] = mask
                else:
                    kwargs["attn_mask"] = mask
            out = orig(q.float(), k.float(), v.float(), *args, **kwargs)
            return out.to(q.dtype)
        return orig(q, k, v, *args, **kwargs)

    scaled_dot_product_attention.__wrapped__ = orig
    comfy.ops.scaled_dot_product_attention = scaled_dot_product_attention
    _applied = True
    return True, f"applied (kv < {KV_BELOW}, q >= {Q_FROM})"
