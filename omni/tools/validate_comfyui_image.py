#!/usr/bin/env python3
"""Acceptance check for the comfyui-b70-xpu image.

    docker run --rm --device=/dev/dri <image> /llm/entrypoints/validate_comfyui_image.sh

Verifies package identity, the Torch ABI of the native wheel, the two XPU runtime providers (Kitchen and AIMDO,
routed by ComfyUI-OmniXPU before torch is imported, the way ComfyUI's prestartup does it), XPU availability, the
Kitchen XPU backend and the pieces that broke silently on earlier upgrades. Exits non-zero if any check failed.
`--no-gpu` skips the checks that need a device (for CI on a build host).
"""
import importlib.metadata as md
import importlib.util
import inspect
import os
import subprocess
import sys

NO_GPU = "--no-gpu" in sys.argv
COMFY = os.environ.get("B70_COMFYUI_DIR", "/llm/ComfyUI")  # override only to try the checks outside the image
OMNIXPU = f"{COMFY}/custom_nodes/ComfyUI-OmniXPU"
failed = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail != '' else ''}")
    if not ok:
        failed.append(name)


def env(name, default):
    return os.environ.get(name, default)


# --- identity (no torch import yet: the providers must be routed first) ----------------
check("python 3.13", sys.version_info[:2] == (3, 13), sys.version.split()[0])
tv = md.version("torch")
check("torch 2.14 xpu", tv.startswith("2.14.") and "+xpu" in tv, tv)
kver = md.version("omni_xpu_kernel")
check("omni_xpu_kernel built for torch 2.14 / bmg",
      "torch214" in kver and kver.endswith(env("B70_IMAGE_XPU_TARGET", "bmg").replace("-", "")), kver)
for dist, var in (("comfy-kitchen", "B70_COMFY_KITCHEN_VERSION"), ("comfy-aimdo", "B70_COMFY_AIMDO_VERSION")):
    v = md.version(dist)
    check(f"{dist} version", v == env(var, v), v)
    try:
        pv = md.version(f"{dist}-xpu-runtime")
        check(f"{dist}-xpu-runtime matches", pv == v, pv)
    except md.PackageNotFoundError:
        check(f"{dist}-xpu-runtime installed", False)
rev = subprocess.run(["git", "-C", COMFY, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
check("ComfyUI revision", rev == env("B70_COMFYUI_REVISION", rev), rev[:12])
check("ComfyUI-OmniXPU present", os.path.isfile(f"{OMNIXPU}/__init__.py"))
for f in ("xpu_pinned_memory", "xpu_int8_compute", "xpu_sdpa_tiny_kv", "music3_window_batch", "music3_rope_dense",
          "music3_glu_fused", "h3_block_fused", "h3_adaln_fused"):
    check(f"fixes/{f}.py", os.path.isfile(f"{OMNIXPU}/fixes/{f}.py"))
check("ComfyUI-MiniMax-H3-Turbo present", os.path.isfile(f"{COMFY}/custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py"))
check("Wusong Studio present", os.path.isfile("/llm/webui/studio/__main__.py"))
check("LD_LIBRARY_PATH not inherited from the base image", not os.environ.get("LD_LIBRARY_PATH"),
      os.environ.get("LD_LIBRARY_PATH", ""))

# --- runtime providers -----------------------------------------------------------------
spec = importlib.util.spec_from_file_location("_b70_runtime_bootstrap", f"{OMNIXPU}/runtime_bootstrap.py")
rb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rb
spec.loader.exec_module(rb)
providers, errors = rb.discover_providers()
check("runtime providers verified (no 'rejected')", not errors, "; ".join(errors)[:300])
for pid in ("comfy_kitchen.xpu", "comfy_aimdo.xpu"):
    check(f"provider {pid} found", pid in providers)
try:
    preload = rb.prepare_native_preload(allow_inactive=True)
    check("AIMDO allocator preload for DynamicVRAM resolves", bool(preload) and os.path.isfile(preload), preload)
except Exception as e:  # noqa: BLE001
    check("AIMDO allocator preload for DynamicVRAM resolves", False, e)
state = rb.bootstrap(dynamic_vram_override=False)
kstate = state["providers"].get("comfy_kitchen.xpu", {})
check("Kitchen provider active", kstate.get("status") == "active", kstate.get("reason", ""))
check("torch not imported by provider routing", "torch" not in sys.modules)

# --- native kernels ------------------------------------------------------------------
import torch  # noqa: E402

import omni_xpu_kernel as ok_  # noqa: E402,F401

for m in ("sdp", "norm", "rotary", "int8"):
    try:
        __import__(f"omni_xpu_kernel.{m}")
        good = True
    except Exception as e:  # noqa: BLE001
        good = False
        print("   ", e)
    check(f"omni_xpu_kernel.{m} imports", good)
try:
    from omni_xpu_kernel import _C  # noqa: F401

    check("native extension loads (omni_xpu_kernel._C)", True)
except Exception as e:  # noqa: BLE001
    check("native extension loads (omni_xpu_kernel._C)", False, e)
try:
    from omni_xpu_kernel import cute as _cute

    check("CUTE attention extension loads", bool(_cute.is_available()))
except Exception as e:  # noqa: BLE001
    check("CUTE attention extension loads", False, e)
from omni_xpu_kernel import int8 as _i8  # noqa: E402

check("INT8 fused silu_mul quantize entry exported", hasattr(_i8, "fused_silu_mul_quantize_rowwise"))
check("INT8 linear flattens >2-D activations", "lead_shape" in inspect.getsource(_i8))

# --- Kitchen XPU backend -------------------------------------------------------------
import comfy_kitchen as kitchen  # noqa: E402

backends = kitchen.list_backends()
check("kitchen has an xpu backend", "xpu" in backends)
check("kitchen xpu backend comes from the provider",
      "comfy_kitchen_xpu_runtime" in (getattr(sys.modules.get("comfy_kitchen"), "__file__", "") or ""),
      getattr(sys.modules.get("comfy_kitchen"), "__file__", ""))

if not NO_GPU:
    check("torch.xpu.is_available()", torch.xpu.is_available())
    if torch.xpu.is_available():
        check("device", True, torch.xpu.get_device_name(0))
        info = backends.get("xpu", {})
        caps = info.get("capabilities", info) if isinstance(info, dict) else info
        n = len(caps) if hasattr(caps, "__len__") else 0
        avail = info.get("available", True) if isinstance(info, dict) else True
        check("kitchen xpu backend available", bool(avail) and n > 0, f"{n} capabilities")
        with torch.inference_mode():
            a = torch.randn(64, 256, device="xpu", dtype=torch.bfloat16)
            b = (a @ a.T).float().sum().item()
        check("bf16 matmul on xpu", b == b)
        sys.path.insert(0, COMFY)
        sys.argv = [sys.argv[0]]
        try:
            import comfy.model_management as mm

            spec = importlib.util.spec_from_file_location("b70_i8fix", f"{OMNIXPU}/fixes/xpu_int8_compute.py")
            fix = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fix)
            fix.apply()
            fn = getattr(mm, "supports_int8_compute", None)
            check("ComfyUI treats XPU INT8 as native", fn is None or bool(fn(torch.device("xpu"))))
        except Exception as e:  # noqa: BLE001
            check("ComfyUI treats XPU INT8 as native", False, repr(e)[:200])

print()
if failed:
    print(f"FAILED ({len(failed)}): " + ", ".join(failed))
    sys.exit(1)
print(f"comfyui-b70-xpu {env('B70_IMAGE_VERSION', '?')}: all checks passed")
