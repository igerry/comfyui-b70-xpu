"""Bounded run-ahead, so a cancelled prompt stops within a few ops (2026-12-19).

ComfyUI checks for an interrupt in comfy.ops.run_every_op(), which every Linear / Conv forward calls (and so do
our adapters). The check runs on the host, and XPU kernels are asynchronous: the host enqueues a whole sampling
step, then waits at the sampler's first sync point while the device works through it. An interrupt that arrives
meanwhile is seen only when the step is done. Measured in the container with H3 (6 steps, turbo), time from
/interrupt to an idle queue: 480p 5 s 2.7 s, 720p 5 s 20.9 s (the step is ~15 s), 1080p 5 s 4.1 s (weights stream
from host memory there, which keeps the host in step with the device).

Here run_every_op also records an event on the current stream and, when more than N events are outstanding,
waits for the oldest, then checks again. The device always has N ops queued, so it does not starve; the host is
never more than N ops ahead, so an interrupt is seen within N ops.

OMNIXPU_INTERRUPT_LOOKAHEAD=N sets the depth (default 8); 0 disables.
Deployed as ComfyUI-OmniXPU/fixes/xpu_interrupt_lookahead.py.
"""
import collections
import logging
import os

import torch

log = logging.getLogger("ComfyUI-OmniXPU")
_applied = False
_COUNTS = {"ops": 0, "waits": 0}


def get_stats():
    return {"applied": _applied, "counts": dict(_COUNTS)}


def apply():
    global _applied
    if _applied:
        return True, "already applied"
    depth = int(os.environ.get("OMNIXPU_INTERRUPT_LOOKAHEAD", "8"))
    if depth <= 0:
        return False, "disabled by OMNIXPU_INTERRUPT_LOOKAHEAD=0"
    try:
        import comfy.ops as ops
        import comfy.model_management as mm
    except ImportError as e:
        return False, f"import failed: {e}"
    if not callable(getattr(ops, "run_every_op", None)) or not hasattr(torch.xpu, "Event"):
        return False, "comfy.ops.run_every_op or torch.xpu.Event missing"

    original = ops.run_every_op
    pending = collections.deque()
    stats = _COUNTS

    def run_every_op():
        original()   # the stock check (it returns at once while torch.compile traces)
        if torch.compiler.is_compiling():
            return
        try:
            event = torch.xpu.Event()
            event.record()
        except RuntimeError:   # no XPU stream here (a CPU op); nothing to bound
            return
        stats["ops"] += 1
        pending.append(event)
        if len(pending) > depth:
            oldest = pending.popleft()
            if not oldest.query():
                stats["waits"] += 1
                oldest.synchronize()
            mm.throw_exception_if_processing_interrupted()

    # comfy.ops calls run_every_op() through its module globals, the adapters through the module attribute:
    # replacing the attribute covers both
    ops.run_every_op = run_every_op
    _applied = True
    log.info("[OmniXPU] interrupt lookahead: %d ops", depth)
    return True, "applied"
