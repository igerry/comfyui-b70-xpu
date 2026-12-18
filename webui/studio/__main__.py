"""python -m studio --comfy http://127.0.0.1:8188 --models-dir /path/to/ComfyUI/models

Runs with the Python of the ComfyUI install (it needs only aiohttp and Pillow, which ComfyUI already has)."""
import argparse
import asyncio
import logging
import os

from aiohttp import web

from .comfy import Comfy
from .jobs import Jobs
from .server import build_app
from .weights import Weights


def main():
    p = argparse.ArgumentParser(prog="studio")
    p.add_argument("--comfy", default=os.environ.get("STUDIO_COMFY", "http://127.0.0.1:8188"), help="ComfyUI address")
    p.add_argument("--host", default=os.environ.get("STUDIO_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("STUDIO_PORT", "8288")))
    p.add_argument("--models-dir", default=os.environ.get("STUDIO_MODELS_DIR"),
                   help="ComfyUI's models directory; needed only for downloading weights")
    p.add_argument("--data-dir", default=os.environ.get("STUDIO_DATA_DIR", os.path.expanduser("~/.local/share/b70-studio")))
    p.add_argument("--title", default=os.environ.get("STUDIO_TITLE", "武松工坊"))
    p.add_argument("--comfy-ui", default=os.environ.get("STUDIO_COMFY_UI", ""),
                   help="address of ComfyUI's own page as the viewer's browser should open it; default: the --comfy address, "
                        "with a loopback host replaced by the host the page was opened with")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.models_dir and not os.path.isdir(args.models_dir):
        p.error(f"--models-dir {args.models_dir} is not a directory")

    async def make():
        comfy = Comfy(args.comfy)
        await comfy.start()
        weights = Weights(comfy, args.models_dir)
        jobs = Jobs(comfy, weights, args.data_dir)
        jobs.start()
        app = build_app(comfy, weights, jobs, args.title, args.comfy_ui or args.comfy)

        async def close(_):
            await comfy.close()
        app.on_cleanup.append(close)
        return app

    logging.getLogger("studio").info("studio on http://%s:%d -> ComfyUI %s", args.host, args.port, args.comfy)
    web.run_app(make(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
