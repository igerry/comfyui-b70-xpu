# syntax=docker/dockerfile:1
#
# comfyui-b70-xpu: ComfyUI for Intel Arc Pro B70, built from Intel's published image.
#
# Intel's image supplies the OS, the GPU user-space drivers (Level Zero, compute-runtime, ocloc),
# the oneAPI 2026.1 compiler used for the build stages and the pinned sycl-tla checkout. Its
# ComfyUI 0.45 / torch 2.14.0 / Python 3.12 stack is removed and replaced by:
#
#   /opt/venv-b70   Python 3.13, torch 2.14.1+xpu (brings Intel runtime 2026.1)
#   /llm/ComfyUI    ComfyUI v0.49.0
#   omni_xpu_kernel +torch214, built from ../omni_xpu_kernel
#   comfy-kitchen 0.2.44 and comfy-aimdo 0.6.2 (stock), each with an XPU runtime provider
#                   built from ../patches
#   ../ComfyUI-OmniXPU, ComfyUI-MiniMax-H3-Turbo (pinned upstream commit)
#   /llm/webui      Wusong Studio (the repository's webui/, passed as the `webui` build context)
#
# The image is the finished filesystem copied into capped layers (tools/split_layers.py), so the
# removed files do not stay behind in lower layers and no layer is too large to push.
#
# Build with ../build.sh (context is the omni/ directory, plus `--build-context webui=../webui`).
#
ARG BASE_IMAGE=intel/llm-scaler-omni:0.2.0-b3

# --------------------------------------------------------------------------------------
# pybase: Python 3.13 + torch (shared by the build stages and the runtime)
# --------------------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS pybase
# Intel's image exports PIP_CONSTRAINT (its own torch 2.14.0 pins), PIP_EXTRA_INDEX_URL and an
# LD_LIBRARY_PATH into its venv and oneAPI. None of them may leak into this stack.
SHELL ["/usr/bin/env", "-u", "PIP_CONSTRAINT", "-u", "PIP_EXTRA_INDEX_URL", "-u", "LD_LIBRARY_PATH", \
       "-u", "VIRTUAL_ENV", "/bin/bash", "-c"]
ARG TORCH_VERSION=2.14.1+xpu
ARG TORCHVISION_VERSION=0.29.1+xpu
ARG TORCHAUDIO_VERSION=2.11.0+xpu
ARG ONEDNN_VERSION=2026.0.2
ENV B70_VENV=/opt/venv-b70
RUN apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends software-properties-common gpg-agent curl ca-certificates git patch \
 && add-apt-repository -y ppa:deadsnakes/ppa \
 && apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends python3.13 python3.13-venv python3.13-dev \
 && rm -rf /var/lib/apt/lists/*
# torchaudio 2.11.0 is the newest XPU build; it declares torch==2.11, hence --no-deps.
RUN python3.13 -m venv ${B70_VENV} \
 && ${B70_VENV}/bin/pip install --no-cache-dir -U pip setuptools wheel \
 && ${B70_VENV}/bin/pip install --no-cache-dir \
      torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} --index-url https://download.pytorch.org/whl/xpu \
 && ${B70_VENV}/bin/pip install --no-cache-dir --no-deps \
      torchaudio==${TORCHAUDIO_VERSION} --index-url https://download.pytorch.org/whl/xpu
# oneDNN runtime (libdnnl.so.3) for omni_xpu_kernel's INT8 GEMM. torch does not depend on it.
RUN ${B70_VENV}/bin/pip install --no-cache-dir onednn==${ONEDNN_VERSION}

# --------------------------------------------------------------------------------------
# kernel: omni_xpu_kernel and the two runtime providers, against torch 2.14.1
# --------------------------------------------------------------------------------------
FROM pybase AS kernel
# torch 2.14+xpu ships Intel runtime 2026.1; the base image's compiler is the same generation.
# oneDNN headers 3.11.4 = onednn-devel 2026.0.2.
ARG ONEDNN_VERSION=2026.0.2
ARG ONEDNN_API_VERSION=3.11.4
ARG XPU_TARGET=bmg
ARG OCLOC_DEVICE=bmg-g31
ARG MAX_JOBS=16
ARG TORCH_VERSION=2.14.1+xpu
ARG COMFY_KITCHEN_VERSION=0.2.44
ARG COMFY_KITCHEN_REPOSITORY=https://github.com/Comfy-Org/comfy-kitchen.git
ARG COMFY_KITCHEN_XPU_REVISION=a03e7d6e3ab24da3622d72d85d3c564a87a0c168
ARG COMFY_AIMDO_VERSION=0.6.2
ARG COMFY_AIMDO_XPU_REPOSITORY=https://github.com/xiangyuT/comfy-aimdo-xpu.git
ARG COMFY_AIMDO_XPU_BASE=fb657cb96f67dfa3fa4c507b1525b9de81ca22c4
ARG COMFY_AIMDO_XPU_REVISION=d38485d6193958f60da0d43a3122933e92a03af3
RUN ${B70_VENV}/bin/pip install --no-cache-dir onednn-devel==${ONEDNN_VERSION} "setuptools-scm>=8"
# sycl-tla (CUTLASS-SYCL headers) is already in the base image at the pinned revision.
COPY patches/sycl-tla-fmha-b70.patch /tmp/
RUN cd /llm/sycl-tla && test "$(git rev-parse HEAD)" = 2fc09973bfdf15755090fcb0e3b6ad236408a992 \
 && patch -p1 --no-backup-if-mismatch < /tmp/sycl-tla-fmha-b70.patch
RUN rm -rf /llm/omni_xpu_kernel
COPY omni_xpu_kernel /llm/omni_xpu_kernel
# No `set -u`: Intel's env scripts reference unset variables. LD_LIBRARY_PATH is rebuilt so that
# torch's bundled 2026.1 runtime comes first. ESIMD kernels are compiled for the B70 (bmg-g31);
# `-device bmg` alone means bmg-g21 (B580).
RUN set -e; \
    source /opt/intel/oneapi/compiler/2026.1/env/vars.sh >/dev/null 2>&1; \
    export LD_LIBRARY_PATH=${B70_VENV}/lib:${LD_LIBRARY_PATH:-}; \
    export OMNI_BUILD_JOBS=${MAX_JOBS} OMNI_ONEDNN_VERSION=${ONEDNN_API_VERSION} OMNI_ONEDNN_PIP_VERSION=${ONEDNN_VERSION}; \
    export CUTLASS_SYCL_ROOT=/llm/sycl-tla OMNI_XPU_REQUIRE_CUTE=1 OMNI_XPU_DEVICE=${XPU_TARGET} OMNI_XPU_OCLOC_DEVICE=${OCLOC_DEVICE}; \
    icpx --version | head -1; \
    cd /llm/omni_xpu_kernel; \
    ${B70_VENV}/bin/python -m pip wheel . --no-build-isolation --no-deps --wheel-dir /wheels-b70; \
    ls -l /wheels-b70
# comfy-kitchen: upstream v0.2.44 + Intel's XPU fork + our fixes, packaged as a runtime provider
# (pure Python; ComfyUI-OmniXPU routes `comfy_kitchen` to it during prestartup).
COPY patches/comfy-kitchen-${COMFY_KITCHEN_VERSION}-xpu.patch /tmp/
RUN set -e; git clone -q --depth 1 --branch v${COMFY_KITCHEN_VERSION} ${COMFY_KITCHEN_REPOSITORY} /build/kitchen; \
    cd /build/kitchen && git apply /tmp/comfy-kitchen-${COMFY_KITCHEN_VERSION}-xpu.patch; \
    ${B70_VENV}/bin/python -m pip wheel . --no-build-isolation --no-deps --wheel-dir /build/kitchen-dist; \
    ${B70_VENV}/bin/python packaging/xpu_runtime_provider/build_wheel.py \
      --source-wheel /build/kitchen-dist/comfy_kitchen-${COMFY_KITCHEN_VERSION}-py3-none-any.whl \
      --output-dir /wheels-b70 --source-revision ${COMFY_KITCHEN_XPU_REVISION} \
      --torch-version ${TORCH_VERSION} --xpu-target ${XPU_TARGET}; \
    ls -l /wheels-b70
# comfy-aimdo: Intel's XPU fork + upstream v0.6.2 merged in, packaged as a runtime provider
# (native aimdo_xpu.so; active only with DynamicVRAM).
COPY patches/comfy-aimdo-${COMFY_AIMDO_VERSION}-xpu.patch /tmp/
RUN set -e; git clone -q ${COMFY_AIMDO_XPU_REPOSITORY} /build/aimdo; \
    cd /build/aimdo && git checkout -q ${COMFY_AIMDO_XPU_BASE} && git apply /tmp/comfy-aimdo-${COMFY_AIMDO_VERSION}-xpu.patch; \
    source /opt/intel/oneapi/compiler/2026.1/env/vars.sh >/dev/null 2>&1; \
    UR_INCLUDE_DIR=/opt/intel/oneapi/compiler/2026.1/include/unified-runtime bash scripts/build-linux-xpu.sh; \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_COMFY_AIMDO=${COMFY_AIMDO_VERSION} \
      ${B70_VENV}/bin/python -m pip wheel . --no-build-isolation --no-deps --wheel-dir /build/aimdo-dist; \
    ${B70_VENV}/bin/python packaging/xpu_runtime_provider/build_wheel.py \
      --source-wheel /build/aimdo-dist/comfy_aimdo-${COMFY_AIMDO_VERSION}-*.whl \
      --output-dir /wheels-b70 --source-revision ${COMFY_AIMDO_XPU_REVISION} \
      --torch-version ${TORCH_VERSION} --xpu-target ${XPU_TARGET}; \
    ls -l /wheels-b70

# --------------------------------------------------------------------------------------
# assemble: the finished filesystem
# --------------------------------------------------------------------------------------
FROM pybase AS assemble
ARG COMFYUI_REPOSITORY=https://github.com/Comfy-Org/ComfyUI.git
ARG COMFYUI_COMMIT=81ede5430d11d1b4020e8bf0d84fbf990896696e
ARG COMFYUI_VERSION=0.49.0
ARG COMFY_KITCHEN_VERSION=0.2.44
ARG COMFY_AIMDO_VERSION=0.6.2
ARG H3_TURBO_REPOSITORY=https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo.git
ARG H3_TURBO_COMMIT=4274783a23afcfdbea3b4876cb79effd6c510785
# IMAGE_TAG / SOURCE_REVISION are declared only in the last stage: an ARG that changes invalidates
# every RUN after it, and a new label must not rebuild the filesystem.

# The base image's working directory is /llm/entrypoints, which is replaced below.
WORKDIR /llm
RUN rm -rf /llm/ComfyUI /llm/entrypoints /llm/tools /llm/manifests /llm/patches \
 && git clone -q ${COMFYUI_REPOSITORY} /llm/ComfyUI \
 && cd /llm/ComfyUI && git checkout -q ${COMFYUI_COMMIT} \
 && grep -q "__version__ = \"${COMFYUI_VERSION}\"" comfyui_version.py

# constraints.txt is the package list of the host that the published numbers were measured on.
# torch / torchvision / torchaudio are already installed; leaving them in the requirements would
# make pip try to satisfy torchaudio 2.11's torch==2.11 pin.
COPY docker/constraints.txt /tmp/constraints.txt
RUN grep -vE '^(torch|torchvision|torchaudio)\s*$' /llm/ComfyUI/requirements.txt > /tmp/requirements.txt \
 && ${B70_VENV}/bin/pip install --no-cache-dir -r /tmp/requirements.txt -c /tmp/constraints.txt \
 && ${B70_VENV}/bin/pip freeze | grep -qx "comfy-kitchen==${COMFY_KITCHEN_VERSION}" \
 && ${B70_VENV}/bin/pip freeze | grep -qx "comfy-aimdo==${COMFY_AIMDO_VERSION}" \
 && ${B70_VENV}/bin/pip freeze | grep -qx "torch==2.14.1+xpu"

# Native kernels and the two runtime providers.
COPY --from=kernel /wheels-b70 /tmp/wheels
# (no `pip check`: torchaudio 2.11.0+xpu declares torch==2.11.0 and always fails it)
RUN ${B70_VENV}/bin/pip install --no-cache-dir --no-deps /tmp/wheels/*.whl && rm -rf /tmp/wheels
# oneCCL ships libccl.so, .so.1 and .so.1.0 as three identical 207 MB files.
RUN cd ${B70_VENV}/lib && for f in libccl.so libccl.so.1; do \
      if [ -f "$f" ] && [ ! -L "$f" ] && cmp -s "$f" libccl.so.1.0; then ln -sf libccl.so.1.0 "$f"; fi; done

# Sources shipped in the image, like the base image does; custom nodes; the studio.
RUN rm -rf /llm/omni_xpu_kernel
COPY omni_xpu_kernel /llm/omni_xpu_kernel
COPY ComfyUI-OmniXPU /llm/ComfyUI/custom_nodes/ComfyUI-OmniXPU
RUN git clone -q ${H3_TURBO_REPOSITORY} /llm/ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Turbo \
 && cd /llm/ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Turbo && git checkout -q ${H3_TURBO_COMMIT} && rm -rf .git
COPY --from=webui . /llm/webui
COPY entrypoints/ /llm/entrypoints/
COPY configs/ /llm/configs/
COPY tools/ /llm/tools/
COPY benchmarks/ /llm/benchmarks/
RUN chmod +x /llm/entrypoints/*.sh \
 && find /llm/webui -name __pycache__ -prune -exec rm -rf {} + \
 && rm -rf /llm/webui/assets \
 && mkdir -p /llm/manifests /data/input /data/output /data/user /models/host \
 && ${B70_VENV}/bin/pip freeze > /llm/manifests/comfyui-b70-python-freeze.txt \
 && rm -f /tmp/constraints.txt /tmp/requirements.txt /tmp/*.patch

# Remove Intel's original stack: its venv (torch 2.14.0, Python 3.12), the oneAPI toolkit, the
# old source checkouts and wheels. At run time the GPU drivers under /usr and the runtime inside
# /opt/venv-b70 are all that is needed.
RUN rm -rf /opt/venv /opt/intel /wheels /llm/sycl-tla /llm/comfy-kitchen-xpu /llm/comfy-aimdo-xpu \
           /root/.cache /tmp/* /var/tmp/* /var/lib/apt/lists/* \
 && apt-get clean

# --------------------------------------------------------------------------------------
# split: the assembled filesystem copied into 32 directories of at most 640 MB each
# --------------------------------------------------------------------------------------
# One big layer is uploaded and downloaded over a single connection and restarts from zero when
# the transfer breaks. Docker moves layers in parallel, so every part of the image is capped.
# The only layers allowed above the cap hold one file that cannot be split (libtriton.so).
FROM pybase AS split
COPY tools/split_layers.py /split_layers.py
RUN --mount=type=bind,from=assemble,source=/,target=/src \
    /usr/bin/python3.13 /split_layers.py /src /stage 32 640

# --------------------------------------------------------------------------------------
# runtime-comfyui: 32 layers, nothing from the base image's layer history
# --------------------------------------------------------------------------------------
FROM scratch AS runtime-comfyui
ARG COMFYUI_COMMIT=81ede5430d11d1b4020e8bf0d84fbf990896696e
ARG COMFYUI_VERSION=0.49.0
ARG COMFY_KITCHEN_VERSION=0.2.44
ARG COMFY_AIMDO_VERSION=0.6.2
ARG IMAGE_TAG=dev
ARG XPU_TARGET=bmg
ARG SOURCE_REVISION=unknown
ARG SOURCE_DIRTY=unknown
ARG BASE_IMAGE
COPY --from=split /stage/00/ /
COPY --from=split /stage/01/ /
COPY --from=split /stage/02/ /
COPY --from=split /stage/03/ /
COPY --from=split /stage/04/ /
COPY --from=split /stage/05/ /
COPY --from=split /stage/06/ /
COPY --from=split /stage/07/ /
COPY --from=split /stage/08/ /
COPY --from=split /stage/09/ /
COPY --from=split /stage/10/ /
COPY --from=split /stage/11/ /
COPY --from=split /stage/12/ /
COPY --from=split /stage/13/ /
COPY --from=split /stage/14/ /
COPY --from=split /stage/15/ /
COPY --from=split /stage/16/ /
COPY --from=split /stage/17/ /
COPY --from=split /stage/18/ /
COPY --from=split /stage/19/ /
COPY --from=split /stage/20/ /
COPY --from=split /stage/21/ /
COPY --from=split /stage/22/ /
COPY --from=split /stage/23/ /
COPY --from=split /stage/24/ /
COPY --from=split /stage/25/ /
COPY --from=split /stage/26/ /
COPY --from=split /stage/27/ /
COPY --from=split /stage/28/ /
COPY --from=split /stage/29/ /
COPY --from=split /stage/30/ /
COPY --from=split /stage/31/ /

ENV PATH=/opt/venv-b70/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    VIRTUAL_ENV=/opt/venv-b70 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    B70_BASE_IMAGE=${BASE_IMAGE} \
    OMNIXPU_BLOCK_FUSED=0 \
    OMNIXPU_ADALN_FUSED=0 \
    OMNIXPU_H3_TE_INT8_CR=1 \
    B70_IMAGE_VERSION=${IMAGE_TAG} \
    B70_IMAGE_XPU_TARGET=${XPU_TARGET} \
    B70_COMFYUI_VERSION=${COMFYUI_VERSION} \
    B70_COMFYUI_REVISION=${COMFYUI_COMMIT} \
    B70_COMFY_KITCHEN_VERSION=${COMFY_KITCHEN_VERSION} \
    B70_COMFY_AIMDO_VERSION=${COMFY_AIMDO_VERSION} \
    B70_SOURCE_REVISION=${SOURCE_REVISION} \
    B70_SOURCE_DIRTY=${SOURCE_DIRTY}
LABEL org.opencontainers.image.title="comfyui-b70-xpu" \
      org.opencontainers.image.version="${IMAGE_TAG}" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      org.opencontainers.image.source="https://github.com/igerry/comfyui-b70-xpu" \
      org.opencontainers.image.description="ComfyUI 0.49 + torch 2.14 XPU with tuned kernels and Wusong Studio for Intel Arc Pro B70, built from intel/llm-scaler-omni"
WORKDIR /llm/ComfyUI
EXPOSE 8188 8288
CMD ["/llm/entrypoints/start_comfyui.sh"]
