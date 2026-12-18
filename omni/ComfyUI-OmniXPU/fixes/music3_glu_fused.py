"""MiniMax Music 3: GLU gate folded into the down-projection's INT8 quantizer (2026-10-09).

Stock FeedForward is proj -> `value, gate = chunk(2)` -> value * silu(gate) -> Linear. With INT8
ConvRot weights the down-projection then rotates and quantizes that product again. On XPU the
chunk halves are strided views, so the gate multiply alone is 6.2 ms per layer at batch 58 x 690
tokens (a third of the layer's non-GEMM time), plus the separate rotate+quantize pass.
omni_xpu_kernel's quantize_int8_convrot_silu_mul_split does SiLU*mul + Hadamard + rowwise INT8 in
one pass over the dense [M, 2K] proj output; phase-9 added gate_second=1 for Music 3's [up | gate]
row order. The result goes straight to the prequantized INT8 GEMM.

Only for INT8 ConvRot-256 down-projection weights with no weight/bias functions attached (LoRA)
and outside training; everything else, including a kernel without gate_second, takes the stock forward.
Weights not already on the XPU (DynamicVRAM keeps the module weight on the CPU and faults it into its
VBAR on use; lowvram streams it) are fetched with ComfyUI's CastBiasWeightContext, as the stock INT8
Linear does. 2026-12-18: before this, `w.device == x.device` failed under --enable-dynamic-vram, every
call took the stock forward, and the separate rotate+quantize of the [M, 8192] product cost 2.1 ms a
layer (Music 3 INT8 job 52.7 -> 57.3 s).
OMNIXPU_MUSIC3_GLU=0 disables. Deployed as ComfyUI-OmniXPU/fixes/music3_glu_fused.py.
"""
import logging
import os

import torch

log = logging.getLogger("ComfyUI-OmniXPU")
_applied = False
# Hit / fallback counters for OmniXPUStatus (2026-12-18). A fallback is recorded with the first failed
# condition, so an expected one (an fp16 model on an INT8-only fusion) can be told from a lost one.
_COUNTS = {}
_REASONS = {}


def _note(reason):
    _REASONS[reason] = _REASONS.get(reason, 0) + 1


def get_stats():
    return {"applied": _applied, "counts": dict(_COUNTS), "reasons": dict(_REASONS)}


def apply():
    global _applied
    if _applied:
        return True, "already applied"
    if os.environ.get("OMNIXPU_MUSIC3_GLU", "1") == "0":
        return False, "disabled by OMNIXPU_MUSIC3_GLU=0"
    try:
        import comfy.ldm.minimax_music.dit as m3
        import comfy.model_management
        import comfy.ops
        from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout
        from omni_xpu_kernel import int8 as oint8
    except ImportError as e:
        return False, f"import failed: {e}"
    native = oint8._get_native()
    fn = getattr(native, "quantize_int8_convrot_silu_mul_split", None)
    if fn is None or "gate_second" not in (fn.__doc__ or ""):
        return False, "omni_xpu_kernel has no gate_second (needs the phase-9 build)"
    if not hasattr(oint8, "int8_linear_prequantized"):
        return False, "omni_xpu_kernel has no int8_linear_prequantized"
    split = int(os.environ.get("OMNIXPU_MUSIC3_GLU_SPLIT", "16"))

    _orig_forward = m3.FeedForward.forward
    stats = _COUNTS
    stats.update(fused=0, fused_cast=0, fallback=0, fallback_after_proj=0, error=0)

    def _eligible(w):
        return (
            isinstance(w, QuantizedTensor)
            and w._layout_cls == "TensorWiseINT8Layout"
            and getattr(w._params, "convrot", False)
            and not getattr(w._params, "transposed", False)
            and int(getattr(w._params, "convrot_groupsize", 256)) == 256
        )

    def _plain_of(w):
        q, s = TensorWiseINT8Layout.get_plain_tensors(w)
        if q.dim() != 2 or not q.is_contiguous() or q.shape[1] % 256 != 0:
            return None
        return q, s

    def _unusable_reason(lin):
        w = getattr(lin, "weight", None)
        if not isinstance(w, QuantizedTensor): return "weight_not_quantized"
        if w._layout_cls != "TensorWiseINT8Layout": return "layout:" + str(w._layout_cls)
        if not getattr(w._params, "convrot", False): return "no_convrot"
        if getattr(w._params, "transposed", False): return "transposed"
        if int(getattr(w._params, "convrot_groupsize", 256)) != 256: return "convrot_groupsize"
        if getattr(lin, "weight_function", None) or getattr(lin, "bias_function", None): return "weight_function"
        if getattr(lin, "_full_precision_mm", False): return "full_precision_mm"
        return "force_forward"

    def _usable(lin):
        return (
            _eligible(getattr(lin, "weight", None))
            and not getattr(lin, "weight_function", None)
            and not getattr(lin, "bias_function", None)
            and not getattr(lin, "_full_precision_mm", False)
            and not getattr(lin, "comfy_force_forward", False)
        )

    def _needs_cast(lin, x):
        # DynamicVRAM modules carry a VBAR handle (`_v`); lowvram sets comfy_cast_weights.
        return lin.weight.device != x.device or hasattr(lin, "_v") or getattr(lin, "comfy_cast_weights", False)

    def _fused(lin, p, q, s, bias):
        if p.shape[-1] != 2 * q.shape[1] or p.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("unexpected GLU width or dtype")
        x_int8, x_scale = fn(p.reshape(-1, p.shape[-1]), 256, split, 1)
        out = oint8.int8_linear_prequantized(x_int8, x_scale, q, s, bias, p.dtype)
        return out.reshape(*p.shape[:-1], out.shape[-1])

    def _stock_tail(self, p):
        value, gate = p.chunk(2, dim=-1)
        return self.ff[2](self.ff[1](value * torch.nn.functional.silu(gate)))

    def forward(self, x):
        if not (
            not comfy.model_management.in_training
            and x.device.type == "xpu"
            and x.dtype in (torch.float16, torch.bfloat16)
            and len(self.ff) == 3
        ):
            stats["fallback"] += 1
            _note("training" if comfy.model_management.in_training else "not_xpu" if x.device.type != "xpu"
                  else "input_dtype" if x.dtype not in (torch.float16, torch.bfloat16) else "ff_shape")
            return _orig_forward(self, x)
        lin = self.ff[2]
        if not _usable(lin):
            stats["fallback"] += 1
            _note(_unusable_reason(lin))
            return _orig_forward(self, x)
        if not _needs_cast(lin, x):
            plain = _plain_of(lin.weight)
            if plain is None:
                stats["fallback"] += 1
                _note("weight_storage")
                return _orig_forward(self, x)
        p = self.ff[0].proj(x)
        try:
            if not _needs_cast(lin, x):
                bias = getattr(lin, "bias", None)
                if bias is not None:
                    bias = comfy.model_management.cast_to(bias, dtype=p.dtype, device=p.device)
                out = _fused(lin, p, plain[0], plain[1], bias)
                stats["fused"] += 1
                return out
            # Same call the stock INT8 Linear makes for a weight-only cast: keep the weight's own dtype
            # (no dequantize), bias in the activation dtype, offloadable so the context releases the VBAR pin.
            with comfy.ops.CastBiasWeightContext(lin, None, dtype=lin.weight.dtype, device=p.device,
                                                 bias_dtype=p.dtype, offloadable=True,
                                                 compute_dtype=p.dtype, want_requant=False) as (w, bias):
                plain = _plain_of(w) if _eligible(w) and w.device == p.device else None
                if plain is not None:
                    out = _fused(lin, p, plain[0], plain[1], bias)
                    stats["fused_cast"] += 1
                    return out
            stats["fallback_after_proj"] += 1
            _note("cast_weight_not_int8")
            return _stock_tail(self, p)
        except Exception as e:  # noqa: BLE001
            if stats["error"] == 0:
                log.warning("[OmniXPU] Music 3 fused GLU failed, using stock: %s", e)
            stats["error"] += 1
            _note("exception:" + type(e).__name__)
            return _stock_tail(self, p)

    m3.FeedForward.forward = forward
    forward.stats = stats
    _applied = True
    log.info("[OmniXPU] Music 3 GLU fused into the INT8 down-projection (row_split=%d)", split)
    return True, None
