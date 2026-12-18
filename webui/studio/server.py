"""HTTP API and static page."""
import json
import logging
import os
import time

import aiohttp
from aiohttp import web

from . import guides, tasks
from .estimates import Estimator
from .errors import StudioError
from .weights import SOURCES, WEIGHTS

log = logging.getLogger("studio.server")
STATIC = os.path.join(os.path.dirname(__file__), "static")
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_UPLOAD = 30 * 1024 * 1024


def build_app(comfy, weights, jobs, title, comfy_ui=""):
    app = web.Application(client_max_size=MAX_UPLOAD * 4)
    routes = web.RouteTableDef()
    estimator = Estimator(jobs)
    jobs.estimator = estimator

    @routes.get("/")
    async def index(request):
        html = open(os.path.join(STATIC, "index.html"), encoding="utf-8").read().replace("{{TITLE}}", title)
        return web.Response(text=html, content_type="text/html")

    @routes.get("/api/status")
    async def status(request):
        device = None
        try:
            stats = await comfy.system_stats()
            comfy_ok, comfy_error = True, ""
            dev = (stats.get("devices") or [{}])[0]
            device = {"name": dev.get("name", ""), "vram_total": dev.get("vram_total", 0),
                      "comfyui": (stats.get("system") or {}).get("comfyui_version", "")}
        except Exception as error:
            comfy_ok, comfy_error = False, str(error)
        names = await weights.refresh(max_age=10) if comfy_ok else {}
        try:
            node_types = await comfy.node_types() if comfy_ok else set()
        except Exception:
            node_types = None    # unknown: do not report nodes as missing
        task_info = {k: {"title": t.title, "model": t.model, "kind": t.kind, "experimental": t.experimental,
                         "missing": [w for w in t.weights if w not in names], "options": tasks.OPTIONS[k],
                         "missing_nodes": [n for n in t.nodes if n not in node_types] if node_types else [],
                         "max_images": t.max_images,
                         "multi": tasks.MULTI.get(k, {}), "multi_max": tasks.MAX_INSTRUMENTS,
                         "defaults": {n: tasks.default_option(k, n) for n in tasks.OPTIONS[k]},
                         **({"max_seconds": tasks.VIDEO_MAX_SECONDS} if t.kind == "video" else {})}
                     for k, t in tasks.TASKS.items()}
        return web.json_response({
            "title": title, "comfy": {"ok": comfy_ok, "error": comfy_error}, "device": device, "comfy_ui": comfy_ui,
            "tasks": task_info, "expander": tasks.EXPANDER in names, "expander_model": tasks.EXPANDER_MODEL,
            "weights": weights.status(), "download": weights.download,
            "can_download": bool(weights.models_dir), "sources": {k: v["title"] for k, v in SOURCES.items()},
            "queue": sum(1 for j in jobs.jobs.values() if j["status"] == "queued"),
        })

    @routes.get("/api/jobs")
    async def list_jobs(request):
        return web.json_response([_public(j) for j in jobs.list()])

    @routes.get("/api/estimate")
    async def estimate(request):
        q = request.query
        task_key = q.get("task", "")
        if task_key not in tasks.TASKS:
            return _bad("unknown_task", "未知的类型")
        try:
            options = json.loads(q.get("options") or "{}")
            n_images = max(0, int(q.get("images") or 0))
        except ValueError:
            options, n_images = {}, 0
        names = await weights.refresh(max_age=30)
        expand = q.get("expand") == "1" and tasks.EXPANDER in names
        return web.json_response(estimator.estimate(task_key, options, n_images, expand))

    @routes.get("/api/jobs/{id}")
    async def get_job(request):
        job = jobs.jobs.get(request.match_info["id"])
        if not job:
            raise web.HTTPNotFound()
        return web.json_response(_public(job, full=True))

    @routes.post("/api/jobs")
    async def create_job(request):
        form = await request.post()
        task_key = form.get("task", "")
        if task_key not in tasks.TASKS:
            return _bad("unknown_task", "未知的类型")
        text = (form.get("text") or "").strip()
        lyrics = (form.get("lyrics") or "").strip()
        final = json.loads(form["final"]) if form.get("final") else None
        if not text and not final:
            return _bad("no_text", "请先写一句话描述你想要什么")
        options = json.loads(form.get("options") or "{}")
        images = []
        for field in form.getall("images", []):
            if not isinstance(field, web.FileField):
                continue
            if field.content_type not in IMAGE_TYPES:
                return _bad("bad_image_type", "只支持 PNG、JPG、WebP 图片")
            data = field.file.read(MAX_UPLOAD + 1)
            if len(data) > MAX_UPLOAD:
                return _bad("image_too_large", f"图片太大（上限 {MAX_UPLOAD // 2**20} MB）", mb=MAX_UPLOAD // 2**20)
            images.append(await comfy.upload_image(_safe_name(field.filename), data, field.content_type))
        images += [i for i in json.loads(form.get("reuse_images") or "[]") if isinstance(i, str) and i.startswith("studio/")]
        images = images[:tasks.TASKS[task_key].max_images]
        if final is not None and not isinstance(final, dict):
            return _bad("bad_final", "提示词格式不对")
        seed = int(form["seed"]) if form.get("seed") else None
        lang = form.get("lang") if form.get("lang") in ("zh", "en") else "en"   # the expansion is written in the page's language
        job = jobs.add(task_key, text, options, images, lyrics=lyrics, expand=form.get("expand", "1") == "1",
                       final=final, seed=seed, lang=lang)
        return web.json_response(_public(job, full=True))

    @routes.post("/api/jobs/{id}/cancel")
    async def cancel_job(request):
        job = await jobs.cancel(request.match_info["id"])
        return web.json_response(_public(job) if job else {})

    @routes.delete("/api/jobs/{id}")
    async def delete_job(request):
        jobs.remove(request.match_info["id"])
        return web.json_response({})

    @routes.get("/api/file")
    async def file(request):
        """Stream a result from ComfyUI's /view, passing Range through so video and audio can seek."""
        params = {k: request.query.get(k, "") for k in ("filename", "subfolder", "type")}
        if not params["subfolder"].startswith("studio") and params["type"] != "input":
            raise web.HTTPForbidden()
        headers = {"Range": request.headers["Range"]} if "Range" in request.headers else {}
        async with comfy.session.get(comfy.base + "/view", params=params, headers=headers,
                                     timeout=aiohttp.ClientTimeout(total=None, sock_read=60)) as r:
            if r.status not in (200, 206):
                raise web.HTTPNotFound()
            response = web.StreamResponse(status=r.status)
            for h in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges"):
                if h in r.headers:
                    response.headers[h] = r.headers[h]
            if request.query.get("download"):
                response.headers["Content-Disposition"] = f'attachment; filename="{params["filename"]}"'
            await response.prepare(request)
            async for chunk in r.content.iter_chunked(1 << 20):
                await response.write(chunk)
            await response.write_eof()
            return response

    @routes.post("/api/weights/download")
    async def download(request):
        body = await request.json()
        ids = body.get("ids") or []
        if body.get("task") in tasks.TASKS:
            ids = list(tasks.TASKS[body["task"]].weights)
            if body.get("with_expander", True):
                ids.append(tasks.EXPANDER)
        if body.get("all"):
            ids = list(WEIGHTS)
        await weights.refresh()
        try:
            state = weights.start(ids, body.get("source", "hf"))
        except StudioError as error:
            return _bad(error.code, str(error), **error.params)
        return web.json_response(state)

    @routes.post("/api/weights/cancel")
    async def cancel_download(request):
        weights.cancel()
        return web.json_response({})

    official = guides.Official(os.path.dirname(jobs.path))

    @routes.get("/guide/{task}")
    async def guide(request):
        task = request.match_info["task"]
        if task not in tasks.TASKS or not guides.has_guide(task):
            raise web.HTTPNotFound()
        titles = {k: t.model for k, t in tasks.TASKS.items()}
        return web.Response(text=guides.guide_page(task, guides.lang_of(request), titles), content_type="text/html")

    @routes.get("/guide/{task}/official/{doc}")
    async def guide_official(request):
        page = await official.page(request.match_info["task"], request.match_info["doc"], guides.lang_of(request),
                                   original=request.query.get("orig") == "1")
        if page is None:
            raise web.HTTPNotFound()
        return web.Response(text=page, content_type="text/html")

    app.add_routes(routes)
    app.router.add_static("/static", STATIC)
    return app


def _public(job, full=False):
    keys = ["id", "task", "title", "text", "options", "status", "stage", "progress", "outputs", "error", "created",
            "started", "finished", "final", "seed", "images", "lyrics", "expand", "error_code", "error_params", "eta"]
    if full:
        keys.append("expanded_raw")
    out = {k: job.get(k) for k in keys}
    if job["status"] in ("expanding", "generating") and job.get("started"):
        # seconds as the server sees them, so the page's timer does not depend on the viewer's clock
        now = time.time()
        stage_start = job.get("gen_started") if job["status"] == "generating" else job["started"]
        out["live"] = {"elapsed": round(now - job["started"], 1), "stage_elapsed": round(now - (stage_start or now), 1)}
        if job["status"] == "expanding" and job.get("draft_raw"):
            out["draft"] = tasks.TASKS[job["task"]].draft(job["draft_raw"])
    return out


def _bad(code, message, **params):
    return web.json_response({"error": message, "code": code, "params": params}, status=400)


def _safe_name(name):
    base = os.path.basename(name or "upload.png")
    return "".join(c for c in base if c.isalnum() or c in "._-") or "upload.png"
