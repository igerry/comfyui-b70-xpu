"""Prompt guides: one short page per model (static/guide/<task>.<lang>.html), and the model makers' own prompt
documents.

The makers' documents are not copied into this repository (most are under the models' own licences). The studio fetches
each one from where it is published the first time someone opens it, keeps the copy in <data_dir>/guides/, and serves it
from there, so the page works on the local network once it has been opened. A copy is refreshed after a week; if the
source cannot be reached, the old copy is served.

Most of these documents exist only in English. Chinese translations made for the studio are read from guides_zh/<id>.md
in this package and from <data_dir>/guides_zh/<id>.md (a local copy there is used first). In each directory,
sources.json records the SHA-256 of the English text each translation was made from, so a page can say when the
original has changed since.
"""
import hashlib
import html
import json
import logging
import os
import re
import time

import aiohttp

log = logging.getLogger("studio.guides")
STATIC = os.path.join(os.path.dirname(__file__), "static")
TRANSLATION_DIRS = [os.path.join(os.path.dirname(__file__), "guides_zh")]   # Official() adds <data_dir>/guides_zh
REFRESH = 7 * 24 * 3600

_H3 = "https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/HEAD/skills/h3-prompt-writing/references/"
_H3_PAGE = "https://github.com/MiniMax-AI/MiniMax-H3/blob/HEAD/skills/h3-prompt-writing/references/"
_ACE = "https://raw.githubusercontent.com/ACE-Music/ACE-Music-V1-Flash/HEAD/docs/"
_ACE_PAGE = "https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/HEAD/docs/"

# task -> documents: id, title, where the text is fetched from, the page to link to, and its licence
OFFICIAL = {
    "video": [
        {"id": "h3-base", "title": {"en": "MiniMax H3 · Video Prompt Writing Guide (T2VA / I2VA / FL2VA / L2VA)",
                                    "zh": "MiniMax H3 · 视频提示词写作指南（T2VA / I2VA / FL2VA / L2VA）"},
         "raw": _H3 + "base-en.txt", "page": _H3_PAGE + "base-en.txt", "licence": "MiniMax H3 Community License"},
    ],
    "video_ref": [
        {"id": "h3-ref", "title": {"en": "MiniMax H3 · Full-Reference Mode (Ref2VA) Output Format Guide",
                                   "zh": "MiniMax H3 · 全参考模式（Ref2VA）改写输出格式指南"},
         "raw": _H3 + "ref-en.txt", "page": _H3_PAGE + "ref-en.txt", "licence": "MiniMax H3 Community License"},
    ],
    "image": [
        {"id": "h3i-t2i", "title": {"en": "MiniMax H3-Image PE · text-to-image task prompt",
                                    "zh": "MiniMax H3-Image PE · 提示词扩写规则（文生图）"},
         "raw": "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/raw/main/prompt/t2i/task_prompt.txt",
         "page": "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/main/prompt/t2i/task_prompt.txt",
         "licence": "MiniMax H3-Image Community License"},
        {"id": "h3i-edit", "title": {"en": "MiniMax H3-Image PE · image editing task prompt",
                                     "zh": "MiniMax H3-Image PE · 提示词扩写规则（改图）"},
         "raw": "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/raw/main/prompt/edit/task_prompt.txt",
         "page": "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/main/prompt/edit/task_prompt.txt",
         "licence": "MiniMax H3-Image Community License"},
    ],
    "music3": [
        {"id": "m3-card", "title": {"en": "MiniMax Music 3 · model card", "zh": "MiniMax Music 3 · 模型卡"},
         "raw": "https://huggingface.co/MiniMaxAI/MiniMax-Music3/raw/main/README.md",
         "page": "https://huggingface.co/MiniMaxAI/MiniMax-Music3", "licence": "MiniMax-Music3 Community License"},
        {"id": "m3-caption", "title": {"en": "MiniMax Music 3 · music-caption-rewriter",
                                       "zh": "MiniMax Music 3 · 音乐描述改写器（music-caption-rewriter）"},
         "raw": "https://raw.githubusercontent.com/MiniMax-AI/MiniMax-Music3/HEAD/skills/music-caption-rewriter/SKILL.md",
         "page": "https://github.com/MiniMax-AI/MiniMax-Music3/blob/HEAD/skills/music-caption-rewriter/SKILL.md",
         "licence": "MiniMax-Music3 Community License"},
    ],
    "ace": [
        {"id": "ace-prompting-zh", "lang": "zh",
         "title": {"en": "ACE Music V1 Flash · Prompting (official Chinese edition)", "zh": "ACE Music V1 Flash · 提示词指南（官方中文版）"},
         "raw": _ACE + "i18n/zh/docs/PROMPTING.md", "page": _ACE_PAGE + "i18n/zh/docs/PROMPTING.md", "licence": "Apache-2.0"},
        {"id": "ace-prompting", "lang": "en",
         "title": {"en": "ACE Music V1 Flash · Prompting", "zh": "ACE Music V1 Flash · Prompting（英文原版）"},
         "raw": _ACE + "PROMPTING.md", "page": _ACE_PAGE + "PROMPTING.md", "licence": "Apache-2.0"},
    ],
}

TEXT = {
    "zh": {"official": "官方文档", "back": "返回工坊", "source": "来源", "licence": "许可", "fetched": "取自官方，存于本机",
           "offline": "暂时取不到官方原文，请直接打开来源链接。", "guide": "提示词规格",
           "translated": "中文译文：武松工坊据官方英文原文翻译，非官方，以英文原文为准",
           "original": "英文原文", "translation": "中文译文", "english": "（英文）",
           "stale": "官方英文原文在翻译之后有过更新，译文可能与原文有出入，请以英文原文为准。"},
    "en": {"official": "Official documents", "back": "Back to the studio", "source": "Source", "licence": "Licence",
           "fetched": "Fetched from the source, kept on this machine",
           "offline": "The official document cannot be fetched right now; open the source link instead.", "guide": "Prompt guide",
           "translated": "", "original": "", "translation": "", "english": "", "stale": ""},
}


def _t(value, lang):
    return value.get(lang) or value["en"] if isinstance(value, dict) else value


def translation(doc_id):
    """(markdown, sha256 of the English it was made from) for a Chinese translation, or (None, None)."""
    for folder in TRANSLATION_DIRS:
        path = os.path.join(folder, doc_id + ".md")
        if os.path.exists(path):
            try:
                sha = json.load(open(os.path.join(folder, "sources.json"), encoding="utf-8")).get(doc_id, {}).get("sha256")
            except (OSError, ValueError):
                sha = None
            return open(path, encoding="utf-8").read(), sha
    return None, None


def _title(doc, lang):
    """A document's title as the list and the page show it in the interface language."""
    if lang == "zh" and doc.get("lang", "en") == "en" and translation(doc["id"])[0] is None:
        return _t(doc["title"], "en") + TEXT["zh"]["english"]
    return _t(doc["title"], lang)


def lang_of(request):
    q = request.query.get("lang")
    if q in TEXT:
        return q
    return "zh" if "zh" in request.headers.get("Accept-Language", "zh").lower() else "en"


def has_guide(task):
    return os.path.exists(os.path.join(STATIC, "guide", f"{task}.zh.html"))


def _page(lang, title, body, task):
    t = TEXT[lang]
    back = f'<a class="g-back" href="/#{task}">← {t["back"]}</a>' if task else ""
    return f"""<!doctype html>
<html lang="{'zh-CN' if lang == 'zh' else 'en'}" data-theme="dark">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#0b1016">
<title>{html.escape(title)}</title>
<link rel="stylesheet" href="/static/style.css"><link rel="stylesheet" href="/static/guide/guide.css">
<script src="/static/theme.js"></script>
</head>
<body class="guide"><main class="g-main">{back}{body}</main></body>
</html>"""


def guide_page(task, lang, titles):
    """The studio's own guide for a task, with links to the makers' documents."""
    path = os.path.join(STATIC, "guide", f"{task}.{lang}.html")
    if not os.path.exists(path):
        path = os.path.join(STATIC, "guide", f"{task}.zh.html")
    body = open(path, encoding="utf-8").read()
    t = TEXT[lang]
    docs = sorted(OFFICIAL.get(task, []), key=lambda d: d.get("lang") not in (None, lang))
    items = "".join(f'<li><a href="/guide/{task}/official/{d["id"]}?lang={lang}">{html.escape(_title(d, lang))}</a>'
                    f' <span class="g-src">· <a href="{d["page"]}" target="_blank" rel="noopener">{t["source"]}</a>'
                    f' · {t["licence"]}: {html.escape(d["licence"])}</span></li>' for d in docs)
    body += f'<section class="g-official"><h2>{t["official"]}</h2><ul>{items}</ul></section>'
    return _page(lang, f'{titles.get(task, task)} · {t["guide"]}', body, task)


class Official:
    def __init__(self, data_dir):
        self.dir = os.path.join(data_dir, "guides")
        os.makedirs(self.dir, exist_ok=True)
        local = os.path.join(data_dir, "guides_zh")
        if local not in TRANSLATION_DIRS:
            TRANSLATION_DIRS.insert(0, local)

    async def text(self, doc):
        path = os.path.join(self.dir, doc["id"] + ".txt")
        fresh = os.path.exists(path) and time.time() - os.path.getmtime(path) < REFRESH
        if not fresh:
            try:
                timeout = aiohttp.ClientTimeout(total=30)
                async with aiohttp.ClientSession(timeout=timeout) as s, s.get(doc["raw"]) as r:
                    r.raise_for_status()
                    data = await r.text()
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(data)
                os.replace(tmp, path)
            except Exception as error:
                log.warning("cannot fetch %s: %s", doc["raw"], error)
        if os.path.exists(path):
            return open(path, encoding="utf-8").read()
        return None

    async def page(self, task, doc_id, lang, original=False):
        """The document in the interface language: in Chinese, the studio's translation if there is one, unless the
        English original is asked for."""
        doc = next((d for d in OFFICIAL.get(task, []) if d["id"] == doc_id), None)
        if not doc:
            return None
        t = TEXT[lang]
        text = await self.text(doc)
        base = doc["page"].rsplit("/", 1)[0] + "/"
        src = (f'<a href="{doc["page"]}" target="_blank" rel="noopener">{t["source"]}</a> · '
               f'{t["licence"]}: {html.escape(doc["licence"])}')
        here = f"/guide/{task}/official/{doc_id}?lang={lang}"
        zh, sha = translation(doc_id) if lang == "zh" else (None, None)
        if zh is not None and not original:
            stale = text is not None and sha and hashlib.sha256(text.encode("utf-8")).hexdigest() != sha
            zh = re.sub(r"\A(---\n.*?\n---\n)?\s*#[^\n]*\n(\s*>[^\n]*\n)?", "", zh, flags=re.S)  # its own title and note
            head = (f'<h1>{html.escape(_t(doc["title"], "zh"))}</h1><p class="g-meta">{t["translated"]} · '
                    f'<a href="{here}&orig=1">{t["original"]}</a> · {src}</p>'
                    + (f'<p class="g-stale">{t["stale"]}</p>' if stale else ""))
            return _page(lang, _t(doc["title"], "zh"), f'<article class="g-doc">{head}{markdown(zh, base)}</article>', task)
        switch = f' · <a href="{here}">{t["translation"]}</a>' if zh is not None else ""
        head = f'<h1>{html.escape(_t(doc["title"], "en" if zh is not None else lang))}</h1><p class="g-meta">{t["fetched"]}{switch} · {src}</p>'
        body = head + (markdown(text, base) if text is not None else f'<p>{t["offline"]}</p>')
        content_lang = doc.get("lang", "en")
        return _page(lang, _t(doc["title"], lang), f'<article class="g-doc" lang="{content_lang}">{body}</article>', task)


# ---------- a small Markdown renderer: enough for these documents ----------

def _inline(text, base):
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)

    def link(m):
        label, url = m.group(1), m.group(2)
        if not re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", url) and not url.startswith("#"):   # relative to the document
            url = base + url
        return f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{label}</a>'
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, out)


_CJK = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]")


def _join(parts):
    """Join wrapped lines: a space between words, nothing between Chinese characters."""
    out = ""
    for p in parts:
        out += p if not out or _CJK.match(out[-1]) or _CJK.match(p[0]) else " " + p
    return out


def _row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def markdown(text, base=""):
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)   # front matter
    lines = text.split("\n")
    out, i, para = [], 0, []

    def flush():
        if para:
            out.append("<p>" + _inline(_join(para), base) + "</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            flush()
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
        elif not s:
            flush()
        elif s.startswith("<"):
            flush()                         # raw HTML in a model card: badges, images; left out
        elif m := re.match(r"(#{1,6})\s+(.*)", s):
            flush()
            n = min(len(m.group(1)) + 1, 6)
            out.append(f"<h{n}>{_inline(m.group(2), base)}</h{n}>")
        elif s.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
            flush()
            head = _row(s)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_row(lines[i]))
                i += 1
            out.append("<div class='g-table'><table><thead><tr>" + "".join(f"<th>{_inline(c, base)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c, base)}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")
            continue
        elif re.match(r"^\s*([-*]|\d+\.)\s+", line):
            flush()
            ordered = bool(re.match(r"^\s*\d+\.", line))
            items = []
            while i < len(lines) and (re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]) or (lines[i].startswith("  ") and lines[i].strip() and items)):
                if re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                    items.append(re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i]))
                else:
                    items[-1] = _join([items[-1], lines[i].strip()])
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{_inline(x, base)}</li>" for x in items) + f"</{tag}>")
            continue
        elif s.startswith(">"):
            flush()
            out.append("<blockquote>" + _inline(s.lstrip("> "), base) + "</blockquote>")
        else:
            para.append(s)
        i += 1
    flush()
    return "\n".join(out)
