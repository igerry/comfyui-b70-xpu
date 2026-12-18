#!/usr/bin/env python3
"""Copy a root filesystem into N staging directories of similar size, none larger than a cap.

    split_layers.py <src_root> <stage_dir> <n> <max_mb> [descend_mb=150]

`<src_root>` is the finished filesystem, bind-mounted read-only from the assemble stage
(`RUN --mount=type=bind,from=assemble,target=/src`). Each staging directory `<stage_dir>/<nn>/`
receives a part of it under the original absolute paths, and the final stage rebuilds the image
with N `COPY --from=split /stage/<nn>/ /` instructions, so the image is N layers and nothing else.

Why: a push or pull moves layers in parallel and a broken transfer repeats only the unfinished
layers. One 10.8 GB layer never made it through; with the venv in 16 layers, the system part
(2-3 GB) was still a single layer. Here every layer is capped.

Directories larger than `descend_mb` are descended into; everything else is copied as a unit
(`cp -a`: owners, modes, timestamps, symlinks). Items are packed largest-first into the currently
lightest bucket. A single file above the cap gets a bucket of its own; any other bucket above the
cap fails the build, so raise <n>.

Not copied: /proc /sys /dev /run /tmp (recreated empty, as mount points) and /etc/hosts,
/etc/hostname, /etc/resolv.conf (Docker provides them when a container starts).
"""
import os
import shutil
import stat
import subprocess
import sys

src = os.path.abspath(sys.argv[1])
stage = os.path.abspath(sys.argv[2])
n = int(sys.argv[3])
cap = int(sys.argv[4]) * 1024 * 1024
descend = (int(sys.argv[5]) if len(sys.argv) > 5 else 150) * 1024 * 1024

MOUNT_POINTS = {"/proc": 0o555, "/sys": 0o555, "/dev": 0o755, "/run": 0o755, "/tmp": 0o1777}
SKIP_FILES = {"/etc/hosts", "/etc/hostname", "/etc/resolv.conf"}


def rel(path):
    """The absolute path inside the image."""
    return "/" + os.path.relpath(path, src) if path != src else "/"


def size_of(path):
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode):
        return st.st_size
    total = 0
    for base, dirs, files in os.walk(path):
        for name in files + dirs:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except OSError:
                pass
    return total


items = []        # (size, src path)
skeleton = []     # directories that were descended into: recreated (empty, same mode/owner) in bucket 00


def collect(directory):
    skeleton.append(directory)
    for entry in sorted(os.scandir(directory), key=lambda e: e.name):
        path = rel(entry.path)
        if path in MOUNT_POINTS or path in SKIP_FILES or path == stage:
            continue
        size = size_of(entry.path)
        holds_skipped = any(s.startswith(path + "/") for s in SKIP_FILES)
        if entry.is_dir(follow_symlinks=False) and (size > descend or holds_skipped):
            collect(entry.path)
        else:
            items.append((size, entry.path))


collect(src)
buckets = [[0, []] for _ in range(n)]
for size, path in sorted(items, reverse=True):
    bucket = min(buckets, key=lambda b: b[0])
    bucket[0] += size
    bucket[1].append((size, path))

too_big = []
for index, (total, entries) in enumerate(buckets):
    base = os.path.join(stage, f"{index:02d}")
    os.makedirs(base, exist_ok=True)
    for _, path in entries:
        target = base + rel(path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        subprocess.run(["cp", "-a", path, target], check=True)
    largest = max((s for s, _ in entries), default=0)
    note = ""
    if total > cap:
        if len(entries) == 1:
            note = "  (one file, cannot be split)"
        else:
            too_big.append(index)
            note = "  ABOVE CAP"
    print(f"layer {index:02d}: {total / 1048576:7.0f} MB, {len(entries):5d} items, largest {largest / 1048576:5.0f} MB{note}")

root00 = os.path.join(stage, "00")
for directory in skeleton:
    target = root00 + rel(directory)
    os.makedirs(target, exist_ok=True)
    shutil.copystat(directory, target, follow_symlinks=False)
    st = os.lstat(directory)
    os.chown(target, st.st_uid, st.st_gid)
for path, mode in MOUNT_POINTS.items():
    os.makedirs(root00 + path, exist_ok=True)
    os.chmod(root00 + path, mode)

print(f"total {sum(b[0] for b in buckets) / 1073741824:.2f} GB in {n} layers, cap {cap // 1048576} MB")
if too_big:
    sys.exit(f"layers {too_big} are above the {cap // 1048576} MB cap: raise the layer count")
