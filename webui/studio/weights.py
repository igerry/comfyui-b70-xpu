"""Which model files are present, and a resumable one-click downloader (Hugging Face or ModelScope).

Presence is checked through ComfyUI (/models/<folder>), matching by file name, so files in sub-directories or in
extra_model_paths locations count. Downloads go to <models_dir>/<folder>/<file name>: first to a .part file
(resumed with an HTTP Range request), then checked against the manifest's size and sha256, then renamed.
"""
import asyncio
import hashlib
import json
import logging
import os
import time

import aiohttp

from .errors import StudioError

log = logging.getLogger("studio.weights")
MANIFEST = json.load(open(os.path.join(os.path.dirname(__file__), "manifest.json"), encoding="utf-8"))
WEIGHTS = MANIFEST["weights"]
SOURCES = MANIFEST["sources"]
CHUNK = 8 * 1024 * 1024


def file_name(weight_id):
    return os.path.basename(WEIGHTS[weight_id]["path"])


def source_url(source, weight_id):
    s, w = SOURCES[source], WEIGHTS[weight_id]
    endpoint = os.environ.get(s["endpoint_env"], s["endpoint"]).rstrip("/")
    return s["url"].format(endpoint=endpoint, repo=w["repo"], path=w["path"])


class Weights:
    def __init__(self, comfy, models_dir=None):
        self.comfy = comfy
        self.models_dir = models_dir
        self.names = {}          # weight id -> name as ComfyUI lists it (may include a sub-directory)
        self.checked_at = 0
        self.download = None     # state of the running download, for the page
        self._task = None

    async def refresh(self, max_age=0):
        if time.time() - self.checked_at < max_age:
            return self.names
        names = {}
        listings = {}
        for wid, w in WEIGHTS.items():
            folder = w["folder"]
            if folder not in listings:
                try:
                    listings[folder] = await self.comfy.models(folder)
                except Exception as error:
                    log.warning("cannot list %s: %s", folder, error)
                    listings[folder] = []
            base = file_name(wid)
            match = [n for n in listings[folder] if n.replace("\\", "/").split("/")[-1] == base]
            if match:
                names[wid] = sorted(match, key=len)[0]
        self.names, self.checked_at = names, time.time()
        return names

    def missing(self, ids):
        return [i for i in ids if i not in self.names]

    def status(self):
        return [{"id": wid, "title": w["title"], "file": file_name(wid), "folder": w["folder"], "size": w["size"],
                 "present": wid in self.names} for wid, w in WEIGHTS.items()]

    # --- downloading ---------------------------------------------------------------------------------------------

    def start(self, ids, source):
        if not self.models_dir:
            raise StudioError("no_models_dir", "没有配置模型目录（启动参数 --models-dir），不能下载")
        if source not in SOURCES:
            raise StudioError("unknown_source", "未知的下载源：" + source, source=source)
        if self._task and not self._task.done():
            raise StudioError("download_running", "已经有下载在进行")
        todo = [i for i in ids if i in WEIGHTS and i not in self.names]
        self.download = {"source": source, "queue": todo, "done": [], "failed": {}, "current": None,
                         "received": 0, "total": sum(WEIGHTS[i]["size"] for i in todo), "speed": 0, "phase": "starting"}
        self._task = asyncio.create_task(self._run(todo, source))
        return self.download

    def cancel(self):
        if self._task and not self._task.done():
            self._task.cancel()

    async def _run(self, ids, source):
        state = self.download
        try:
            for wid in ids:
                state["current"] = wid
                try:
                    await self._fetch(wid, source, state)
                    state["done"].append(wid)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    log.exception("download %s failed", wid)
                    state["failed"][wid] = {"error": str(error)[:300], "code": getattr(error, "code", None),
                                            "params": getattr(error, "params", {})}
            state["phase"] = "finished"
        except asyncio.CancelledError:
            state["phase"] = "cancelled"
        finally:
            state["current"] = None
            await self.refresh()

    async def _fetch(self, wid, source, state):
        w = WEIGHTS[wid]
        folder = os.path.join(self.models_dir, w["folder"])
        os.makedirs(folder, exist_ok=True)
        final = os.path.join(folder, file_name(wid))
        part = final + ".part"
        done_before = sum(WEIGHTS[i]["size"] for i in state["done"])
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > w["size"]:
            os.remove(part)
            have = 0
        url = source_url(source, wid)
        headers = {"User-Agent": "b70-studio-downloader"}
        token_file = os.path.expanduser("~/.cache/huggingface/token")
        if source == "hf" and os.path.exists(token_file):
            headers["Authorization"] = "Bearer " + open(token_file).read().strip()
        state["phase"] = "downloading"
        tries = 0
        while have < w["size"]:
            if have:
                headers["Range"] = f"bytes={have}-"
            try:
                timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(url, headers=headers) as r:
                        if r.status == 200 and have:
                            have = 0  # server ignored the range: start over
                            mode = "wb"
                        elif r.status in (200, 206):
                            mode = "ab" if have else "wb"
                        else:
                            raise RuntimeError(f"HTTP {r.status} from {url}")
                        t0, n0 = time.time(), have
                        with open(part, mode) as out:
                            async for chunk in r.content.iter_chunked(CHUNK):
                                out.write(chunk)
                                have += len(chunk)
                                state["received"] = done_before + have
                                dt = time.time() - t0
                                if dt > 2:
                                    state["speed"] = (have - n0) / dt
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                tries += 1
                if tries > 20:
                    raise StudioError("net_failed", f"网络中断太多次：{error}", error=str(error))
                log.warning("download %s interrupted (%s), resuming", wid, error)
                await asyncio.sleep(min(60, 3 * tries))
        if have != w["size"]:
            raise StudioError("size_mismatch", f"大小不对：{have} != {w['size']}", have=have, want=w["size"])
        state["phase"] = "verifying"
        digest = await asyncio.to_thread(_sha256, part)
        if digest != w["sha256"]:
            os.remove(part)
            raise StudioError("sha_failed", "sha256 校验失败，已删除，请重试")
        os.replace(part, final)
        state["phase"] = "downloading"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                return h.hexdigest()
            h.update(block)
