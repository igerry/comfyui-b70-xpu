# 武松工坊（Wusong Studio）

[English](README.md)

给不想碰工作流的人用的 ComfyUI 单页前端。选好要做什么，写一句话（有图就传一张），点「生成」。
页面会自己拼好 ComfyUI 工作流、提交运行，然后把结果显示出来。每个页签和每件作品上都标着用的是哪个模型。

| 页签 | 模型 | 你提供 | 你得到 |
|---|---|---|---|
| 视频 | MiniMax H3（turbo LoRA，6 步） | 一句话，可选首帧、尾帧或首尾帧，可传一段音频作为音轨 | 5、10 或 15 秒带声音的视频，或跟音频一样长；480p 到 1080p（1080p 最长 10 秒） |
| 视频 · 参考 | MiniMax H3 Ref2VA（turbo LoRA v4，6 步） | 一句话、最多 9 张参考图（人物、场景、风格），可选一段参考视频（动作、运镜）和一段参考音频（人声、音乐） | 同「视频」 |
| 图片 | MiniMax H3-Image | 一句话，可选最多 3 张参考图来改图 | 一张图，长边 1K、2K 或 4K |
| 歌曲 | MiniMax Music 3 | 一句话，可选自己的歌词，可选曲风、情绪、人声、速度、乐器 | 60–240 秒的歌或纯音乐 |
| 歌曲 ACE | ACE Music V1 Flash | 同「歌曲」 | 30–180 秒的歌或纯音乐，另可下载模型先写出的乐谱（ABC）和编排计划（YAML） |

**提示词扩写。** 一句话对这些模型来说是很差的提示词：H3 要分段的镜头描述，Music 3 要结构化的风格描述和带段落标记的歌词。
打开「AI 扩写提示词」后，网站会先通过 ComfyUI 的 `TextGenerateV2` 节点跑 Qwen3.5 9B，把一句话扩写成模型要的格式
（H3-Image 用的是 ComfyUI 官方 H3-Image 模板自带的扩写提示词）。扩写结果显示在每个作品上，可以修改后再生成。

**尺寸出来就是准的。** 视频用标准尺寸：短边 480、720、768 或 1080 像素，长边按画幅算（720p 竖屏是 720×1280，480p 是 480×854）。
H3 的尺寸以 32 像素为单位，所以网站按向上取整到 32 的倍数来生成，再居中裁掉多出的部分，每边最多 16 像素（720×1280 是按 736×1280 生成的）。
1080p 很慢：在 B70 上，5 秒视频生成用了 706 秒，10 秒用了 2534 秒（各一次，文生视频）；480p 是 84 秒和 152 秒。
传了首帧或尾帧时，长边跟着（第一张）图的比例走（限制在 9:16 到 16:9 之间），图会缩放并居中裁成生成尺寸。
图片按长边定档（1024、2048 或 4096），列出的画幅都能整除（2K 竖屏 9:16 是 1152×2048）。改图时结果跟第一张参考图的比例。

**模型下载。** 「模型库」列出每个页签需要的文件，标出 ComfyUI 已经能看到哪些，并从 Hugging Face 或 ModelScope 下载缺少的文件
（两边的仓库和路径相同）。下载断了会续传，放到位之前会按 [`studio/manifest.json`](studio/manifest.json) 里的大小和 sha256 校验。

## 依赖

- 足够新的 ComfyUI，带 MiniMax H3、H3-Image、Music 3、ACE Music V1 Flash 和 `TextGenerateV2` 节点（开发时用的是 ComfyUI 0.49.0）。
- 只有「视频 · 参考」页签另外需要自定义节点包 [ComfyUI-MiniMax-H3-Turbo](https://github.com/larryvrh/ComfyUI-MiniMax-H3-Turbo)：
  它的 turbo LoRA v4 要用包里自己的加载节点和采样器，核心的 LoRA 加载节点加载不全。没装时这个页签会写出缺哪些节点，不能开始任务。
  其余页签只用核心节点。
- 带 `aiohttp` 和 Pillow 的 Python。ComfyUI 自己的环境里都有，最省事的是直接用 ComfyUI 的 Python 来跑。
- PATH 里要有 `ffmpeg` 和 `ffprobe`：参考视频要转码（24 fps、最长 15 秒、短边最多 720，不到 2 秒的不收），「随音频」要量音频长度。

## 运行

```bash
cd webui
/path/to/comfyui-venv/bin/python -m studio \
    --comfy http://127.0.0.1:8188 \
    --models-dir /path/to/ComfyUI/models
```

然后打开 `http://<这台机器>:8288/`。

| 参数 | 环境变量 | 默认值 | |
|---|---|---|---|
| `--comfy` | `STUDIO_COMFY` | `http://127.0.0.1:8188` | ComfyUI 地址 |
| `--comfy-ui` | `STUDIO_COMFY_UI` | 同 `--comfy` | 页面上「ComfyUI 工作流」链接指向的地址 |
| `--host` | `STUDIO_HOST` | `0.0.0.0` | 监听地址 |
| `--port` | `STUDIO_PORT` | `8288` | 监听端口 |
| `--models-dir` | `STUDIO_MODELS_DIR` | 无 | ComfyUI 的 `models` 目录；不给就不能下载 |
| `--data-dir` | `STUDIO_DATA_DIR` | `~/.local/share/b70-studio` | 任务列表存放的位置 |
| `--title` | `STUDIO_TITLE` | `武松工坊` | 页面标题 |

`HF_ENDPOINT` 和 `MODELSCOPE_ENDPOINT` 可以换下载站点（用镜像时）。`~/.cache/huggingface/token` 里有 Hugging Face token
就会带上；清单里的仓库都不需要。

## 需要知道的

- **没有登录。** 能访问这个端口的人都能提交任务、触发下载。只在家里或办公室的内网里用，或者放到有认证的反向代理后面。
- 任务一个一个按提交顺序跑。结果留在 ComfyUI 的 `output/studio/` 目录里。
- 取消会中断 ComfyUI，下一个任务接着开始。在 Intel Arc 上靠 OmniXPU 节点的 `xpu_interrupt_lookahead` 才能几秒内停下：
  没有它，ComfyUI 要到一个采样步结束才看到中断（H3 720p 从取消到停下 21 秒，有它 1.7 秒）。
- 网站做的事都走 ComfyUI 的 HTTP API，自己不加载任何模型。ComfyUI 原来的页面照常可用。
- 全部模型下载下来约 126 GB；只用视频页签约 53 GB，「视频 · 参考」再加约 22 GB。
- 侧栏有一个进 ComfyUI 原版页面的链接，想自己试工作流的人可以从这里进。链接里的回环地址会换成打开页面时用的主机名，
  所以用默认的 `--comfy` 时，只要 ComfyUI 监听在局域网上（`--listen 0.0.0.0`），别的电脑也能点开。ComfyUI 要用别的地址访问时用 `--comfy-ui`。
- 有中文和英文两种界面。默认跟浏览器的语言走（列表里有中文就用中文），点侧栏底部的「EN / 中」按钮后记住选择；
  在网址后加 `?lang=zh` 或 `?lang=en` 也行。
- 有浅色和深色两种主题。默认是自动：日落变深色、日出变浅色，由浏览器按所在时区的主要城市算出来。
  点「定位」改用浏览器的位置来算；浏览器只在 https 或本机地址下允许定位。在网址后加 `?theme=light`、`?theme=dark` 或 `?theme=auto` 也能设定。
- 每个页签有自己的网址（`#video`、`#image`、`#music3`、`#ace`），`#models` 直接打开模型库。
- 在 Intel Arc 上跑 ACE Music V1 Flash 需要 OmniXPU 节点里的 `xpu_sdpa_tiny_kv` 修复。没有它时，torch 2.14.1 的 XPU 注意力
  在「很长的查询对很短的键值」时偶尔返回 NaN，ACE 的 refiner 正好是这种形状。测试里 210 秒的歌每首都成了噪音（6/6）；
  加上修复后 12/12 正常，生成时间不变。页签最长给 180 秒，测过最长 210 秒。
