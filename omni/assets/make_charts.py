#!/usr/bin/env python3
"""Regenerate the README charts (plain SVG, no dependencies). Numbers are the ones in
omni/docs/BENCHMARKS.md; a range is drawn at its midpoint and labelled with the range.

    python3 omni/assets/make_charts.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT, MUTED, BASE, OURS, GAIN = "#768390", "#768390", "#8b949e", "#2f81f7", "#3fb950"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"


def chart(name, title, legend, rows):
    """rows: (label, sublabel, base_mid, base_text, ours_mid, ours_text)"""
    left, bar_w, row_h, top = 250, 420, 62, 86
    width, height = left + bar_w + 190, top + row_h * len(rows) + 14
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           f'font-family="{FONT}" role="img" aria-label="{title}">',
           f'<text x="0" y="24" font-size="18" font-weight="600" fill="{TEXT}">{title}</text>',
           f'<text x="0" y="46" font-size="13" fill="{MUTED}">seconds per job, lower is better · one Arc Pro B70 · each pair is scaled to its own baseline</text>']
    x = 0
    for colour, text in ((BASE, legend[0]), (OURS, legend[1])):
        out.append(f'<rect x="{x}" y="60" width="12" height="12" rx="2" fill="{colour}"/>')
        out.append(f'<text x="{x + 18}" y="71" font-size="13" fill="{TEXT}">{text}</text>')
        x += 30 + 7.2 * len(text)
    for i, (label, sub, b, bt, o, ot) in enumerate(rows):
        y = top + i * row_h
        out.append(f'<text x="0" y="{y + 20}" font-size="14" font-weight="600" fill="{TEXT}">{label}</text>')
        out.append(f'<text x="0" y="{y + 38}" font-size="12" fill="{MUTED}">{sub}</text>')
        ow = bar_w * o / b
        out.append(f'<rect x="{left}" y="{y + 6}" width="{bar_w}" height="17" rx="3" fill="{BASE}"/>')
        out.append(f'<text x="{left + bar_w + 8}" y="{y + 19}" font-size="13" fill="{TEXT}">{bt} s</text>')
        out.append(f'<rect x="{left}" y="{y + 27}" width="{ow:.1f}" height="17" rx="3" fill="{OURS}"/>')
        out.append(f'<text x="{left + ow + 8:.1f}" y="{y + 40}" font-size="13" font-weight="600" fill="{OURS}">{ot} s</text>')
        pct = round((1 - o / b) * 100)
        out.append(f'<text x="{width}" y="{y + 31}" font-size="16" font-weight="700" fill="{GAIN}" text-anchor="end">−{pct}%</text>')
    out.append("</svg>")
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


chart("results-h3.svg", "MiniMax H3 video: Intel's image vs. this repo",
      ("intel/llm-scaler-omni:0.2.0-b1", "comfyui-b70-xpu"), [
    ("480×864, new prompt", "a real job: text encoder + model swap", 87.65, "87.5–87.8", 71.15, "69.9–72.4"),
    ("480×864, new seed", "kernels only", 59.3, "59.2–59.4", 55.85, "55.7–56.0"),
    ("704×1280, new prompt", "a real job", 212.1, "210.9–213.3", 185.15, "185.1–185.2"),
    ("704×1280, new seed", "kernels only", 181.6, "181.5–181.7", 169.65, "169.5–169.8"),
])
chart("results-int8.svg", "Other models on this stack: float weights vs. official INT8 ConvRot weights",
      ("float weights (bf16 / fp16)", "INT8 ConvRot weights"), [
    ("Krea-2 Turbo, new prompt", "8 steps, 1024²", 15.0, "14–16", 7.6, "7.6"),
    ("Krea-2 Turbo, new seed", "8 steps, 1024²", 9.9, "9.9", 7.1, "6.9–7.3"),
    ("Qwen-Image 2.1, 1280×720", "25 steps", 15.6, "15.4–15.8", 10.45, "10.3–10.6"),
    ("Qwen-Image 2.1, 2048²", "25 steps", 89.75, "89.7–89.8", 67.5, "67–68"),
    ("Music 3, same lyrics", "2 minutes, 30 steps", 79.0, "79.0", 53.2, "53.2"),
    ("Music 3, new song", "2 minutes, 30 steps", 111.5, "110–113", 88.5, "87–90"),
])
print("wrote results-h3.svg, results-int8.svg")

# ---- 0.2.0-b1 charts (README). Each pair scaled to its own baseline; rows may be section headers
# ("§", title), a no-baseline row (base None) or slower than the baseline (shown as +x%, muted).
FONT_ZH = "-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei','Noto Sans CJK SC',Helvetica,Arial,sans-serif"


def chart2(name, title, subtitle, legend, rows, zh=False, unit=" s"):
    left, bar_w, row_h, sec_h, top = 290, 400, 62, 34, 86
    width = left + bar_w + 190
    height = top + sum(sec_h if r[0] == "§" else row_h for r in rows) + 14
    font = FONT_ZH if zh else FONT
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           f'font-family="{font}" role="img" aria-label="{title}">',
           f'<text x="0" y="24" font-size="18" font-weight="600" fill="{TEXT}">{title}</text>',
           f'<text x="0" y="46" font-size="13" fill="{MUTED}">{subtitle}</text>']
    x = 0
    for colour, text in ((BASE, legend[0]), (OURS, legend[1])):
        out.append(f'<rect x="{x}" y="60" width="12" height="12" rx="2" fill="{colour}"/>')
        out.append(f'<text x="{x + 18}" y="71" font-size="13" fill="{TEXT}">{text}</text>')
        x += 30 + (13 if zh else 7.2) * len(text)
    y = top
    for r in rows:
        if r[0] == "§":
            out.append(f'<text x="0" y="{y + 22}" font-size="13" font-weight="700" fill="{MUTED}" letter-spacing="0.5">{r[1]}</text>')
            out.append(f'<line x1="0" y1="{y + 30}" x2="{width}" y2="{y + 30}" stroke="{BASE}" stroke-opacity="0.35"/>')
            y += sec_h
            continue
        label, sub, b, bt, o, ot = r
        out.append(f'<text x="0" y="{y + 20}" font-size="14" font-weight="600" fill="{TEXT}">{label}</text>')
        out.append(f'<text x="0" y="{y + 38}" font-size="12" fill="{MUTED}">{sub}</text>')
        if b is None:
            out.append(f'<text x="{left}" y="{y + 19}" font-size="13" fill="{MUTED}">{bt}</text>')
            out.append(f'<rect x="{left}" y="{y + 27}" width="{bar_w}" height="17" rx="3" fill="{OURS}"/>')
            out.append(f'<text x="{left + bar_w + 8}" y="{y + 40}" font-size="13" font-weight="600" fill="{OURS}">{ot}{unit}</text>')
        else:
            ow = bar_w * o / b
            bw = bar_w if o <= b else bar_w * b / o
            if o > b:
                ow = bar_w
            out.append(f'<rect x="{left}" y="{y + 6}" width="{bw:.1f}" height="17" rx="3" fill="{BASE}"/>')
            out.append(f'<text x="{left + bw + 8:.1f}" y="{y + 19}" font-size="13" fill="{TEXT}">{bt}{unit}</text>')
            out.append(f'<rect x="{left}" y="{y + 27}" width="{ow:.1f}" height="17" rx="3" fill="{OURS}"/>')
            out.append(f'<text x="{left + ow + 8:.1f}" y="{y + 40}" font-size="13" font-weight="600" fill="{OURS}">{ot}{unit}</text>')
            pct = round((o / b - 1) * 100)
            colour, sign = (GAIN, "−") if pct < 0 else (MUTED, "+" if pct > 0 else "±")
            out.append(f'<text x="{width}" y="{y + 31}" font-size="16" font-weight="700" fill="{colour}" text-anchor="end">{sign}{abs(pct)}%</text>')
        y += row_h
    out.append("</svg>")
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


# Bare-metal medians of three rounds, both stacks with DynamicVRAM (omni/docs/BENCHMARKS.md, 0.2.0-b1).
VS_B3 = {
    "en": ("Intel's 0.2.0-b3 vs. this repo, same card",
           "seconds per job, lower is better · one Arc Pro B70 · bare metal, median of 3 · each pair scaled to its own baseline",
           ("intel/llm-scaler-omni:0.2.0-b3", "comfyui-b70-xpu 0.2.0-b1"),
           [("§", "FASTER"),
            ("MiniMax H3, new prompt", "image to video, 480×864, 124 frames", 69.9, "69.9", 67.8, "67.8"),
            ("MiniMax H3, INT8 VAE, new prompt", "the same with the INT8 video VAE", 67.0, "67.0", 64.7, "64.7"),
            ("MiniMax H3, new seed", "same prompt", 58.9, "58.9", 56.6, "56.6"),
            ("MiniMax Music 3, fp16", "2 minutes, new seed", 85.7, "85.7", 76.3, "76.3"),
            ("MiniMax Music 3, INT8 ¹", "2 minutes, new seed", 79.1, "79.1", 57.3, "57.3"),
            ("MiniMax Music 3, INT8 ¹", "2 minutes, new song", 133.4, "133.4", 99.8, "99.8"),
            ("Qwen-Image 2.1, INT8", "2048², 25 steps", 72.3, "72.3", 67.9, "67.9"),
            ("MiniMax H3-Image, 16 MP", "same prompt", 52.1, "52.1", 49.4, "49.4"),
            ("MiniMax H3-Image, 4 MP ²", "new prompt", 16.5, "16.5", 15.9, "15.9"),
            ("FLUX 3 Klein", "1024², same prompt", 6.8, "6.8", 4.9, "4.9"),
            ("§", "ONLY HERE"),
            ("ACE Music V1 Flash ³", "60 s song, new song", None, "Intel 0.2.0-b3: does not run (node missing)", 174.4, "174.4"),
            ("§", "NOT FASTER (THE RUNS' RANGES OVERLAP)"),
            ("Krea-2 Turbo, bf16", "1024², new prompt", 11.9, "11.9", 12.2, "12.2"),
            ("Qwen-Image 2.1, bf16", "1280×720, same prompt", 15.3, "15.3", 16.3, "16.3"),
            ("Qwen-Image 2.1 + Viggle Turbo", "6 steps", 5.3, "5.3", 5.9, "5.9"),
            ("FLUX 3 Klein", "1024², new prompt", 6.6, "6.6", 6.5, "6.5")]),
    "zh": ("官方 0.2.0-b3 对比本仓库，同一张卡",
           "每个任务的秒数，越短越好 · 一张 Arc Pro B70 · 裸机，三轮中位数 · 每一对按自己的基线缩放",
           ("intel/llm-scaler-omni:0.2.0-b3", "comfyui-b70-xpu 0.2.0-b1"),
           [("§", "更快"),
            ("MiniMax H3，换提示词", "图生视频，480×864，124 帧", 69.9, "69.9", 67.8, "67.8"),
            ("MiniMax H3，INT8 VAE，换提示词", "同上，视频 VAE 用 INT8", 67.0, "67.0", 64.7, "64.7"),
            ("MiniMax H3，只换种子", "提示词不变", 58.9, "58.9", 56.6, "56.6"),
            ("MiniMax Music 3，fp16", "两分钟，换种子", 85.7, "85.7", 76.3, "76.3"),
            ("MiniMax Music 3，INT8 ¹", "两分钟，换种子", 79.1, "79.1", 57.3, "57.3"),
            ("MiniMax Music 3，INT8 ¹", "两分钟，新歌", 133.4, "133.4", 99.8, "99.8"),
            ("Qwen-Image 2.1，INT8", "2048²，25 步", 72.3, "72.3", 67.9, "67.9"),
            ("MiniMax H3-Image，16 MP", "提示词不变", 52.1, "52.1", 49.4, "49.4"),
            ("MiniMax H3-Image，4 MP ²", "换提示词", 16.5, "16.5", 15.9, "15.9"),
            ("FLUX 3 Klein", "1024²，提示词不变", 6.8, "6.8", 4.9, "4.9"),
            ("§", "只有这里能跑"),
            ("ACE Music V1 Flash ³", "60 秒，新歌", None, "官方 0.2.0-b3：跑不了（缺节点）", 174.4, "174.4"),
            ("§", "没有更快（各轮范围重叠）"),
            ("Krea-2 Turbo，bf16", "1024²，换提示词", 11.9, "11.9", 12.2, "12.2"),
            ("Qwen-Image 2.1，bf16", "1280×720，提示词不变", 15.3, "15.3", 16.3, "16.3"),
            ("Qwen-Image 2.1 + Viggle Turbo", "6 步", 5.3, "5.3", 5.9, "5.9"),
            ("FLUX 3 Klein", "1024²，换提示词", 6.6, "6.6", 6.5, "6.5")]),
}
# Float vs. INT8 ConvRot weights on this stack, same jobs (bare metal, DynamicVRAM, median of 3).
INT8 = {
    "en": ("Float weights vs. INT8 ConvRot weights on this stack",
           "seconds per job, lower is better · one Arc Pro B70 · bare metal, median of 3 · each pair scaled to its own baseline",
           ("float weights (bf16 / fp16)", "INT8 ConvRot weights"),
           [("Krea-2 Turbo", "8 steps, 1024², same prompt", 10.4, "10.4", 8.3, "8.3"),
            ("Qwen-Image 2.1", "25 steps, 1280×720, same prompt", 16.3, "16.3", 12.2, "12.2"),
            ("MiniMax Music 3 DiT ¹", "2 minutes, new seed", 76.3, "76.3", 57.3, "57.3"),
            ("MiniMax H3 video VAE", "480×864 video, new prompt", 67.8, "67.8", 64.7, "64.7")]),
    "zh": ("同一套栈上：浮点权重对比 INT8 ConvRot 权重",
           "每个任务的秒数，越短越好 · 一张 Arc Pro B70 · 裸机，三轮中位数 · 每一对按自己的基线缩放",
           ("浮点权重（bf16 / fp16）", "INT8 ConvRot 权重"),
           [("Krea-2 Turbo", "8 步，1024²，提示词不变", 10.4, "10.4", 8.3, "8.3"),
            ("Qwen-Image 2.1", "25 步，1280×720，提示词不变", 16.3, "16.3", 12.2, "12.2"),
            ("MiniMax Music 3 DiT ¹", "两分钟，换种子", 76.3, "76.3", 57.3, "57.3"),
            ("MiniMax H3 视频 VAE", "480×864 视频，换提示词", 67.8, "67.8", 64.7, "64.7")]),
}
for lang, suffix in (("en", ""), ("zh", ".zh")):
    chart2(f"results-vs-b3{suffix}.svg", *VS_B3[lang], zh=lang == "zh")
    chart2(f"results-int8-020{suffix}.svg", *INT8[lang], zh=lang == "zh")
print("wrote results-vs-b3[.zh].svg, results-int8-020[.zh].svg")

