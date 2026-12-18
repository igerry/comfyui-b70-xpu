"""Small async client for the ComfyUI HTTP and websocket API."""
import asyncio
import io
import json
import logging
import struct
import time
import uuid

import aiohttp

log = logging.getLogger("studio.comfy")


class ComfyError(RuntimeError):
    pass


class Comfy:
    def __init__(self, base_url):
        self.base = base_url.rstrip("/")
        self.client_id = "studio-" + uuid.uuid4().hex
        self.session = None
        self._listeners = {}  # prompt_id -> callback(event_type, data)
        self._ws_task = None

    async def start(self):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=None))
        self._ws_task = asyncio.create_task(self._ws_loop())

    async def close(self):
        if self._ws_task:
            self._ws_task.cancel()
        if self.session:
            await self.session.close()

    async def _ws_loop(self):
        url = self.base.replace("http", "ws", 1) + "/ws?clientId=" + self.client_id
        while True:
            try:
                async with self.session.ws_connect(url, max_msg_size=0, heartbeat=30) as ws:
                    # Ask for the prompt id on streamed text (TextGenerate sends what it has written so far)
                    await ws.send_json({"type": "feature_flags", "data": {"supports_progress_text_metadata": True}})
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            event = json.loads(msg.data)
                            kind, data = event.get("type"), event.get("data") or {}
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            kind, data = _binary_event(msg.data)
                            if kind is None:
                                continue
                        else:
                            continue
                        callback = self._listeners.get(data.get("prompt_id"))
                        if callback is None and kind == "text" and not data.get("prompt_id") and len(self._listeners) == 1:
                            # ComfyUI 0.49 sends the streamed text from a decoder thread, where the prompt-id context
                            # variable is unset, so the frame carries an empty prompt id. The studio runs one prompt
                            # at a time: the only prompt being listened to is the one writing.
                            callback = next(iter(self._listeners.values()))
                        if callback:
                            try:
                                callback(kind, data)
                            except Exception:  # a listener must never kill the socket
                                log.exception("progress listener failed")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                log.debug("websocket: %s", error)
            await asyncio.sleep(3)

    async def get_json(self, path, timeout=30):
        async with self.session.get(self.base + path, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            if r.status != 200:
                raise ComfyError(f"GET {path}: HTTP {r.status}")
            return await r.json(content_type=None)

    async def post_json(self, path, body, timeout=60):
        async with self.session.post(self.base + path, json=body, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            text = await r.text()
            if r.status != 200:
                raise ComfyError(_explain_error(text) or f"POST {path}: HTTP {r.status}")
            return json.loads(text) if text.strip() else {}

    async def image_size(self, name):
        """(width, height) of an image in ComfyUI's input folder ("subfolder/file" as returned by upload_image)."""
        from PIL import Image  # ComfyUI's Python has Pillow
        sub, _, file = name.rpartition("/")
        params = {"filename": file, "subfolder": sub, "type": "input"}
        async with self.session.get(self.base + "/view", params=params, timeout=aiohttp.ClientTimeout(total=60)) as r:
            r.raise_for_status()
            data = await r.read()
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            # LoadImage applies the EXIF orientation, so a phone photo stored sideways arrives upright
            if im.getexif().get(0x0112) in (5, 6, 7, 8):
                w, h = h, w
            return w, h

    async def node_types(self, max_age=60):
        """Node class names this ComfyUI has (from /object_info), cached for max_age seconds."""
        now = time.time()
        if getattr(self, "_nodes", None) is None or now - self._nodes_at > max_age:
            self._nodes, self._nodes_at = set(await self.get_json("/object_info", timeout=60)), now
        return self._nodes

    async def system_stats(self):
        return await self.get_json("/system_stats", timeout=5)

    async def models(self, folder):
        """File names (relative to the folder, may include sub-directories) ComfyUI sees in a model folder."""
        return await self.get_json(f"/models/{folder}", timeout=15)

    async def upload_image(self, filename, data, content_type="image/png", subfolder="studio"):
        form = aiohttp.FormData()
        form.add_field("image", data, filename=filename, content_type=content_type)
        form.add_field("subfolder", subfolder)
        form.add_field("overwrite", "true")
        async with self.session.post(self.base + "/upload/image", data=form, timeout=aiohttp.ClientTimeout(total=120)) as r:
            if r.status != 200:
                raise ComfyError(f"upload failed: HTTP {r.status}")
            info = await r.json(content_type=None)
        return f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else info["name"]

    async def submit(self, graph):
        result = await self.post_json("/prompt", {"prompt": graph, "client_id": self.client_id})
        if result.get("node_errors"):
            raise ComfyError(_explain_error(json.dumps(result)))
        return result["prompt_id"]

    async def run(self, graph, on_event=None, on_submit=None, poll=1.5):
        """Submit a graph and wait for it. Returns the /history entry. Raises ComfyError on failure."""
        prompt_id = await self.submit(graph)
        if on_submit:
            on_submit(prompt_id)
        if on_event:
            self._listeners[prompt_id] = on_event
        try:
            while True:
                await asyncio.sleep(poll)
                history = await self.get_json(f"/history/{prompt_id}")
                entry = history.get(prompt_id)
                if entry and entry.get("status", {}).get("completed") is not None:
                    break
            status = entry["status"]
            if status.get("status_str") != "success":
                messages = {m[0]: m[1] for m in status.get("messages", [])}
                err = messages.get("execution_error") or {}
                if "execution_interrupted" in messages:
                    raise ComfyError("已取消")
                raise ComfyError(f"{err.get('exception_type', 'error')}: {err.get('exception_message', '').strip()[:500]}")
            entry["prompt_id"] = prompt_id
            return entry
        finally:
            self._listeners.pop(prompt_id, None)

    async def cancel(self, prompt_id):
        """Remove a queued prompt, or interrupt it if it is running."""
        try:
            await self.post_json("/queue", {"delete": [prompt_id]})
            queue = await self.get_json("/queue")
            if any(item[1] == prompt_id for item in queue.get("queue_running", [])):
                await self.post_json("/interrupt", {"prompt_id": prompt_id})
        except ComfyError as error:
            log.warning("cancel %s: %s", prompt_id, error)


TEXT_EVENT = 3   # protocol.BinaryEventTypes.TEXT


def _binary_event(raw):
    """("text", {prompt_id, node, text}) from a progress-text frame sent with the prompt id; (None, None) otherwise.

    Layout: event type, then prompt id, then node id (each a 4-byte big-endian length and UTF-8 bytes), then the text."""
    try:
        if len(raw) < 12 or struct.unpack(">I", raw[:4])[0] != TEXT_EVENT:
            return None, None
        pos, parts = 4, []
        for _ in range(2):
            (n,) = struct.unpack(">I", raw[pos:pos + 4])
            parts.append(raw[pos + 4:pos + 4 + n].decode("utf-8"))
            pos += 4 + n
        return "text", {"prompt_id": parts[0], "node": parts[1], "text": raw[pos:].decode("utf-8", "replace")}
    except (struct.error, UnicodeDecodeError):
        return None, None


def _explain_error(text):
    """Turn a ComfyUI validation error body into one readable line."""
    try:
        body = json.loads(text)
    except Exception:
        return text[:300]
    parts = []
    err = body.get("error")
    if isinstance(err, dict):
        parts.append(err.get("message", ""))
    for node_id, info in (body.get("node_errors") or {}).items():
        for e in info.get("errors", []):
            parts.append(f"node {node_id} ({info.get('class_type')}): {e.get('message')} {e.get('details', '')}".strip())
    return "; ".join(p for p in parts if p)[:600]
