"""Jobs: one at a time, in order. Each job is prompt expansion (optional) then generation, both run by ComfyUI.

Jobs are kept in <data_dir>/jobs.json so the list survives a restart; results stay in ComfyUI's output folder
and are served through /api/file.
"""
import asyncio
import json
import logging
import os
import time
import uuid

from . import tasks
from .comfy import ComfyError
from .errors import StudioError

log = logging.getLogger("studio.jobs")
KEEP = 200


class Jobs:
    def __init__(self, comfy, weights, data_dir):
        self.comfy = comfy
        self.weights = weights
        self.path = os.path.join(data_dir, "jobs.json")
        os.makedirs(data_dir, exist_ok=True)
        self.jobs = {}
        if os.path.exists(self.path):
            try:
                for job in json.load(open(self.path, encoding="utf-8")):
                    if job["status"] in ("queued", "expanding", "generating"):
                        job.update(status="error", error="服务重启，任务中断", error_code="interrupted", error_params={})
                    self.jobs[job["id"]] = job
            except Exception:
                log.exception("cannot read %s", self.path)
        self.queue = asyncio.Queue()
        self.current = None
        self._worker = None
        self.estimator = None   # set by the server; gives each running job its expected stage times

    def start(self):
        self._worker = asyncio.create_task(self._loop())

    def save(self):
        items = sorted(self.jobs.values(), key=lambda j: j["created"])[-KEEP:]
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump([{k: v for k, v in j.items() if k != "draft_raw"} for j in items], f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def list(self):
        return sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)

    def add(self, task_key, text, options, images, lyrics="", expand=True, final=None, seed=None, lang="en", audios=None, videos=None):
        job = {
            "id": uuid.uuid4().hex[:12], "task": task_key, "title": tasks.TASKS[task_key].title,
            "text": text, "lyrics": lyrics, "options": tasks.clean_options(task_key, options), "images": images, "audios": audios or [], "videos": videos or [], "lang": lang,
            "expand": bool(expand) and not final, "final": final, "seed": seed or tasks.new_seed(),
            "status": "queued", "stage": "", "progress": None, "outputs": [], "error": "",
            "created": time.time(), "started": None, "finished": None, "prompt_id": None,
        }
        self.jobs[job["id"]] = job
        self.save()
        self.queue.put_nowait(job["id"])
        return job

    async def cancel(self, job_id):
        job = self.jobs.get(job_id)
        if not job or job["status"] not in ("queued", "expanding", "generating"):
            return job
        job["cancel"] = True
        if job["status"] == "queued":
            job.update(status="cancelled", finished=time.time())
        elif job.get("prompt_id"):
            await self.comfy.cancel(job["prompt_id"])
        self.save()
        return job

    def remove(self, job_id):
        job = self.jobs.get(job_id)
        if job and job["status"] not in ("expanding", "generating"):
            del self.jobs[job_id]
            self.save()

    async def _loop(self):
        while True:
            job_id = await self.queue.get()
            job = self.jobs.get(job_id)
            if not job or job["status"] != "queued":
                continue
            self.current = job
            try:
                await self._run(job)
                job["status"] = "done"
            except ComfyError as error:
                job.update(status="cancelled" if job.get("cancel") else "error", error=str(error))
            except StudioError as error:
                job.update(status="error", error=str(error)[:500], error_code=error.code, error_params=error.params)
            except Exception as error:
                log.exception("job %s", job_id)
                job.update(status="error", error=str(error)[:500])
            finally:
                job["finished"] = time.time()
                job["progress"] = None
                self.current = None
                self.save()

    def _on_event(self, job):
        def handle(kind, data):
            if kind == "text":
                if job["status"] == "expanding":
                    job["draft_raw"] = data.get("text", "")[-12000:]
            elif job["status"] == "expanding":
                return   # the text writer counts tokens against max_length, not a useful percentage
            elif kind == "progress":
                job["progress"] = {"value": data.get("value"), "max": data.get("max")}
            elif kind == "executing":
                job["progress"] = None
        return handle

    async def _run(self, job):
        task = tasks.TASKS[job["task"]]
        job["started"] = time.time()
        names = await self.weights.refresh(max_age=30)
        missing = self.weights.missing(task.weights)
        if missing:
            raise StudioError("missing_models", "缺少模型文件：" + "、".join(missing) + "。请先在「模型库」下载。", files=missing)
        if task.nodes:
            lacking = [n for n in task.nodes if n not in await self.comfy.node_types()]
            if lacking:
                raise StudioError("missing_nodes", "ComfyUI 缺少节点：" + "、".join(lacking), nodes=lacking)
        expanding = job["expand"] and tasks.EXPANDER in names
        if self.estimator:
            n = len(job["images"] or [])
            job["eta"] = {"expand": round(self.estimator.expand(job["task"], n)) if expanding else 0,
                          "generate": round(self.estimator.generate(job["task"], job["options"], n, len(job.get("videos") or [])))}
        if expanding:
            job.update(status="expanding", stage="AI 正在把你的描述写成完整提示词")
            for attempt in range(2):
                # The expander now and then drops section labels (1 in 4 ref-mode takes on 12-18); a second draw
                # with another seed is cheaper than failing the job.
                graph, node = task.expand(job, names, job["images"])
                t0 = time.time()
                try:
                    entry = await self.comfy.run(graph, self._on_event(job), on_submit=lambda pid: job.update(prompt_id=pid))
                finally:
                    job.pop("draft_raw", None)
                job["t_expand"] = round(time.time() - t0, 1)   # for estimates.py
                job["expanded_raw"] = _text_output(entry, node)
                job["expand_attempt"] = attempt
                try:
                    task.apply_raw(job, job["expanded_raw"])
                    break
                except StudioError as e:
                    if e.code != "bad_expansion" or attempt or job.get("cancel"):
                        raise
                    job["seed"] = job["seed"] % 2 ** 48 + 1   # tasks.new_seed's range
        elif not job.get("final"):
            task.plain(job)
        if job.get("cancel"):
            raise ComfyError("已取消")
        job.update(status="generating", stage="正在生成", progress=None, gen_started=time.time())
        job["image_sizes"] = [list(await self.comfy.image_size(n)) for n in job["images"]]
        graph, node = task.graph(job, names, job["images"])
        entry = await self.comfy.run(graph, self._on_event(job), on_submit=lambda pid: job.update(prompt_id=pid))
        job["outputs"] = _files(entry, node)
        if not job["outputs"]:
            raise StudioError("no_output", "ComfyUI 没有返回结果文件")
        extras = {}
        for name, text_node in task.text_outputs.items():   # ACE's score and plan
            try:
                extras[name] = _text_output(entry, text_node)
            except StudioError:
                pass
        if extras:
            job["extras"] = extras
        job["t_gen"] = round(time.time() - job["gen_started"], 1)


def _text_output(entry, node):
    out = (entry.get("outputs") or {}).get(node) or {}
    for key in ("text", "string", "STRING"):
        value = out.get(key)
        if isinstance(value, list) and value:
            return "".join(str(v) for v in value)
        if isinstance(value, str):
            return value
    raise StudioError("no_expansion", "扩写没有返回文字")


def _files(entry, node):
    out = (entry.get("outputs") or {}).get(node) or {}
    files = []
    for key, items in out.items():
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("filename"):
                    files.append({"filename": item["filename"], "subfolder": item.get("subfolder", ""), "type": item.get("type", "output")})
    return files
