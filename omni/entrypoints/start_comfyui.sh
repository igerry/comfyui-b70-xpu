#!/usr/bin/env bash
# Default command: ComfyUI listening on all interfaces, with host models / input / output / user data
# under the same mount points as Intel's image, and Wusong Studio (the web front end) next to it.
#
#   B70_STUDIO=0            do not start Wusong Studio (default 1; port STUDIO_PORT, default 8288)
#   B70_DYNAMIC_VRAM=0      start ComfyUI without DynamicVRAM (default 1). With it, as in Intel's image: AIMDO XPU
#                           allocator preloaded, --enable-dynamic-vram --reserve-vram 4 (B70_RESERVE_VRAM_GB), plus
#                           --async-offload 2 --force-non-blocking: ComfyUI 0.49 on XPU otherwise asserts
#                           "Writable weights require prefetch" on ACE Music V1 Flash (XPU has no offload streams
#                           by default, so no prefetch queue is ever made). DynamicVRAM is what makes model swaps
#                           fast: H3 with a new prompt 77.2 s without it, 67.8 s with it (bare metal, 3 runs each).
# Extra arguments are passed to ComfyUI's main.py.
set -euo pipefail
export no_proxy="${no_proxy:-localhost,127.0.0.1}"
cd /llm/ComfyUI
port="${COMFYUI_PORT:-8188}"
args=(
    --listen 0.0.0.0
    --port "${port}"
    --extra-model-paths-config /llm/configs/comfyui_host_models.yaml
    --input-directory /data/input
    --output-directory /data/output
    --user-directory /data/user
)

if [ "${B70_DYNAMIC_VRAM:-1}" = 1 ]; then
    # The preloaded aimdo_xpu.so needs the Intel runtime inside the venv (libsvml, libsycl).
    export LD_LIBRARY_PATH=/opt/venv-b70/lib
    preload="$(python custom_nodes/ComfyUI-OmniXPU/runtime_bootstrap.py --allocator-preload-path)"
    if [ -n "${preload}" ]; then
        export LD_PRELOAD="${preload}" AIMDO_XPU_ALLOCATOR_MODE=native_hook
    fi
    args+=(--enable-dynamic-vram --reserve-vram "${B70_RESERVE_VRAM_GB:-4}" --async-offload 2 --force-non-blocking)
fi

if [ "${B70_STUDIO:-1}" = 1 ]; then
    # Weights downloaded from the studio go to /models/host (mount it writable for that).
    (cd /llm/webui && env -u LD_PRELOAD python -m studio \
        --comfy "http://127.0.0.1:${port}" --port "${STUDIO_PORT:-8288}" \
        --models-dir /models/host --data-dir /data/user/wusong-studio) &
fi

exec python main.py "${args[@]}" "$@"
