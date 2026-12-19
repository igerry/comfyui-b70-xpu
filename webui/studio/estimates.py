"""How long a job will take: the median of recent finished jobs of the same kind on this machine, or, until there are
some, the times measured on one Intel Arc Pro B70 (32 GB) with ComfyUI 0.49.

Each finished job records how long its prompt expansion (t_expand) and its generation (t_gen) took, so the estimate
follows whatever machine the studio runs on. Generation is keyed by what changes its cost: the video's resolution and
length (and whether it starts from an image), the image's size tier (and whether it edits), the song's length.
"""
import statistics
import time

from . import tasks

HISTORY = 5   # finished jobs per key that the median is taken over

# Generation only (seconds), from the studio on the B70, single runs, 2026-12-18. The first job after the model was
# swapped out is slower (H3 480p 5 s: 98 s cold vs 84 s); the history takes that in once the studio has been used.
DEFAULT_GEN = {
    ("video", "480p", 5): 84, ("video", "720p", 5): 174, ("video", "768p", 5): 206, ("video", "1080p", 5): 706,
    ("video", "480p", 10): 152, ("video", "720p", 10): 559, ("video", "768p", 10): 696, ("video", "1080p", 10): 2534,
    ("image", "1K", "t2i"): 35, ("image", "2K", "t2i"): 35, ("image", "4K", "t2i"): 62,
    ("image", "2K", "edit"): 53,
    ("ace", 30): 109, ("ace", 60): 169, ("ace", 210): 466,
}
# A reference video rides through every sampling step: 480p 5 s with one 5 s reference video took 417 s to generate
# against 71-78 s without (studio on the B70, single run, 2026-12-19). Not measured at other sizes or lengths.
REF_VIDEO_FACTOR = 4.5   # extra cost per reference video, as a multiple of the same job without one
I2V_EXTRA = 20
# Without the speed-up LoRA (20 steps instead of 6): 480p 5 s took 149 s from text and 159 s in reference mode, against
# 66-84 s with it (studio on the B70, single runs, 2026-12-19). Loading, encoding and decoding do not change, so the
# whole job is about 2x, not the 20/6 of the steps; at larger sizes sampling is a bigger share and it will be more.
FULL_FACTOR = 2.0   # starting from an image: 720p 5 s took 194 s vs 174 s from text

# Prompt expansion with Qwen3.5 9B, including loading it (seconds).
DEFAULT_EXPAND = {("image", "t2i"): 194, ("image", "edit"): 113, "video": 90, "video_ref": 90, "music3": 120, "ace": 100}


def gen_key(task, options, n_images, n_videos=0):
    o = options or {}
    if task == "video":
        return ("video", o.get("resolution"), tasks.video_seconds(o), "i2v" if n_images else "t2v", o.get("turbo") is False)
    if task == "video_ref":
        return ("video_ref", o.get("resolution"), tasks.video_seconds(o), min(n_images, 9), min(n_videos, 3), o.get("turbo") is False)
    if task == "image":
        return ("image", o.get("resolution"), "edit" if n_images else "t2i")
    return (task, o.get("seconds"))


def expand_key(task, n_images):
    return (task, "edit" if n_images else "t2i") if task == "image" else task


def _default_gen(key):
    if key[0] == "video_ref":
        # without reference videos not measured apart: the video tab's figure until this machine has its own history
        return _default_gen(("video",) + key[1:3] + ("t2v", key[5])) * (1 + REF_VIDEO_FACTOR * key[4])
    if key[0] == "video":
        _, res, sec, mode, full = key
        extra = I2V_EXTRA if mode == "i2v" else 0
        k = FULL_FACTOR if full else 1
        base = DEFAULT_GEN.get(("video", res, sec))
        if base:
            return (base + extra) * k
        ten = DEFAULT_GEN.get(("video", res, 10)) or DEFAULT_GEN[("video", "1080p", 10)]
        # 15 s not measured yet: 1.49x the frames of 10 s, and attention grows faster than the frame count
        return (ten * {5: 0.3, 10: 1, 15: 1.9}.get(sec, sec / 10) + extra) * k
    if key[0] == "image":
        _, res, mode = key
        t2i = DEFAULT_GEN.get(("image", res, "t2i"), 40)
        return DEFAULT_GEN.get(key) or (t2i + 18 if mode == "edit" else t2i)
    if key in DEFAULT_GEN:
        return DEFAULT_GEN[key]
    task, sec = key
    points = sorted((k[1], v) for k, v in DEFAULT_GEN.items() if k[0] == task)
    if not points:
        return 60 + (sec or 60)            # music3 before it has been measured here
    if len(points) == 1:
        return points[0][1] * sec / points[0][0]
    # straight line through the measured lengths, extended at the ends
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if sec <= x1 or (x1, y1) == points[-1]:
            return y0 + (y1 - y0) * (sec - x0) / (x1 - x0)


class Estimator:
    def __init__(self, jobs):
        self.jobs = jobs

    def _history(self, field, match):
        done = [j for j in self.jobs.list() if j.get("status") == "done" and j.get(field) and match(j)]
        return [j[field] for j in done[:HISTORY]]

    def generate(self, task, options, n_images, n_videos=0):
        if task in ("video", "video_ref") and (options or {}).get("seconds") == "audio":
            return self._between(task, options, n_images, n_videos)
        key = gen_key(task, options, n_images, n_videos)
        hist = self._history("t_gen", lambda j: gen_key(j["task"], j["options"], len(j.get("images") or []),
                                                         len(j.get("videos") or [])) == key)
        return statistics.median(hist) if hist else _default_gen(key)

    def _between(self, task, options, n_images, n_videos=0):
        """A length that is not one of the offered ones ("match the audio"): a straight line through the estimates for
        the offered lengths (each from this machine's history when it has some), by the frames actually made."""
        x = tasks.h3_frames(tasks.video_seconds(options)) / 24
        pts = [(tasks.h3_frames(s) / 24, self.generate(task, dict(options, seconds=s), n_images, n_videos))
               for s in tasks.OPTIONS[task]["seconds"] if s != "audio"]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1 or (x1, y1) == pts[-1]:
                return max(1.0, y0 + (y1 - y0) * (x - x0) / (x1 - x0))

    def expand(self, task, n_images):
        key = expand_key(task, n_images)
        hist = self._history("t_expand", lambda j: j["task"] == task and expand_key(task, len(j.get("images") or [])) == key)
        return statistics.median(hist) if hist else DEFAULT_EXPAND[key]

    def job_total(self, task, options, n_images, expand):
        return (self.expand(task, n_images) if expand else 0) + self.generate(task, options, n_images)

    def ahead(self):
        """Jobs before a new one, and roughly how long until they are done."""
        now, n, secs = time.time(), 0, 0.0
        for job in self.jobs.list():
            if job["status"] not in ("queued", "expanding", "generating"):
                continue
            n += 1
            imgs = len(job.get("images") or [])
            gen = self.generate(job["task"], job["options"], imgs, len(job.get("videos") or []))
            if job["status"] == "queued":
                secs += (self.expand(job["task"], imgs) if job.get("expand") else 0) + gen
            elif job["status"] == "expanding":
                secs += max(0.0, self.expand(job["task"], imgs) - (now - (job.get("started") or now))) + gen
            else:
                secs += max(0.0, gen - (now - (job.get("gen_started") or now)))
        return n, secs

    def estimate(self, task, options, n_images, expand, n_videos=0):
        options = tasks.clean_options(task, options)
        e = self.expand(task, n_images) if expand else 0
        g = self.generate(task, options, n_images, n_videos)
        n, wait = self.ahead()
        return {"expand": round(e), "generate": round(g), "total": round(e + g), "ahead_jobs": n, "ahead_seconds": round(wait)}
