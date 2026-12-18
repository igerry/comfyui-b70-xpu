---
library_name: diffusers
pipeline_tag: text-to-audio
tags:
  - music-generation
  - text-to-music
  - pytorch
  - sglang-omni
---

# MiniMax Music 3 模型卡

> 译自 MiniMax Music 3 模型卡（Hugging Face 上的 README.md）。本译文仅供阅读理解，以英文原文为准。

**MiniMax Music 3** 是一款高性能的音乐生成模型，能生成最长 **五分钟** 的完整歌曲。它以歌词和一段详细的音乐描述为条件，生成结构连贯的歌曲：人声富有表现力，编曲层层推进，长篇幅音频的音质保持稳定。

MiniMax Music 3 由三部分组成：负责长程音乐结构的 **8B Global LLM**（全局语言模型）、负责帧级声学细节的 **0.6B Local LLM**（局部语言模型），以及基于 **Flow Matching** 和 **Flow-VAE** 的连续隐状态合成系统。模型输出 32 kHz、16-bit 立体声 WAV 音频。

## 演示

在 [MiniMax Music 3 Demo](https://minimax-ai.github.io/music3-demo/) 页面可以试听音乐生成示例。

## 长程连贯的完整歌曲

MiniMax Music 3 原生支持生成最长五分钟的整首歌曲。在很长的序列里，模型能保持音乐主题、节奏、演唱者的嗓音特征和编曲的推进，因此能生成完整的歌曲结构，例如前奏、主歌、导歌、副歌、桥段、器乐间奏和尾奏。

## 细粒度的音乐控制

模型接受两种互为补充的输入：

- **歌词（Lyrics）**：规定要唱的词，可以包含明确的段落标签，例如 `[Intro]`、`[Verse]`、`[Pre-Chorus]`、`[Chorus]`、`[Post-Chorus]`、`[Bridge]`、`[Instrumental]`、`[Solo]` 和 `[Outro]`。
- **音乐描述（Music description）**：规定音乐风格、情绪走向、人声演绎、配器、编曲和制作特征。

如需精确控制，我们建议使用包含三个部分的结构化音乐描述（Structured Caption）：

- **`Global Metadata`**（全局元数据）：流派、子流派、BPM、调、调式、情绪走向、聆听场景和制作特征。
- **`Vocal Details`**（人声细节）：人声性别、音色、演唱风格、和声、伴唱和人声效果。
- **`Arrangement`**（编曲）：主要乐器和次要乐器、各段落的乐器变化、律动、贝斯、打击乐、织体和空间效果。

这种表示方式让模型不仅能遵循整体风格，还能跟随歌曲在时间上的音乐发展。

## Hybrid-LM（混合语言模型）

MiniMax Music 3 采用分层的自回归架构，把全局的音乐建模和局部的声学建模分开。

- **Global LLM（8B）** 逐帧预测第一个 RVQ 码本，对歌曲长程的语义和结构推进建模。
- **Local LLM（0.6B）** 在每一帧内预测其余的声学码本，还原细粒度的声学信息。

Global LLM 以 Qwen3-8B 初始化。训练时，先让它的嵌入层和输出层适配语义音乐 token，再把 Global LLM 和 Local LLM 联合训练，对全部 RVQ 码本建模。

## 连续隐状态合成

合成模块并不只从离散的 RVQ token 解码，而是融合 Global LLM 和 Local LLM 的最终隐状态。这些连续表示保留了更丰富的声学信息，有利于人声的咬字吐字、器乐的质感和时间上的连贯。

合成路径如下：

```text
Global and Local LLM hidden states
                ↓
       Hidden-state fusion
                ↓
     Flow Matching (2.4B)
                ↓
        Flow-VAE latent
                ↓
    Flow-VAE Decoder (123M)
                ↓
       32 kHz stereo audio
```

Flow-VAE 架构改自 MiniMax Speech，并针对音乐的动态范围和频谱特性重新训练。

## 音乐分词器（Music Tokenizer）

训练所用的分词器采用八层残差向量量化（Residual Vector Quantization，RVQ）：

- 第一个是语义码本，有 **16,384** 个条目，捕捉音乐的核心语义和结构。
- 其余七个是声学码本，各有 **1,024** 个条目，表示残余的声学细节。

训练时先优化语义码本，再联合训练全部八个码本。推理时，波形合成使用融合后的 LLM 隐状态，不需要离散分词器的解码器。

## 使用方法

MiniMax Music 3 已获 [SGLang-Omni](https://github.com/sgl-project/sglang-omni) 支持。请按照官方的[安装指南](https://sgl-project.github.io/sglang-omni/get_started/installation.html)准备运行环境。

### 下载模型

```bash
hf download MiniMaxAI/MiniMax-Music3 --local-dir /path/to/minimax_ttm
```

我们推荐用以下推理框架部署模型：

- [SGLang](https://docs.sglang.io/)：参见 [cookbook](https://sgl-project.github.io/sglang-omni/cookbook/minimax_music3.html)

- [diffusers](https://github.com/huggingface/diffusers)：参见 [diffusers 文档](https://github.com/huggingface/diffusers/blob/minimax-music3-integration/docs/source/en/api/pipelines/minimax_music3.md)

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI)：参见 [ComfyUI 教程](https://docs.comfy.org/tutorials/audio/minimax/minimax-music-3)

### 用 SGLang-Omni 部署

```bash
sgl-omni serve --model-path MiniMaxAI/MiniMax-Music3 --port 8000
```

### 生成音乐

这个服务沿用语音合成共用的 speech API。把歌词放进 `input`，把音乐描述放进 `instructions`。`[Verse]`、`[Chorus]` 这类歌词结构标签要各自单独占一行。

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MiniMaxAI/MiniMax-Music3",
    "input": "[Verse]\nMorning light filtering through the pine\n[Chorus]\nSoftly the world begins to breathe",
    "instructions": "A warm acoustic pop song with intimate female vocals, fingerpicked guitar, soft piano, and a gradual emotional build into a wide final chorus.",
    "response_format": "wav",
    "seed": 7,
    "max_new_tokens": 750,
    "stream": false
  }' \
  --output minimax_music3.wav
```

`max_new_tokens` 设定音频帧数的上限，帧率为每秒 25 帧。如果模型输出了音频结束 token，生成可能在达到这个上限之前就结束。返回结果是 32 kHz、16-bit 立体声 WAV 文件。

### 可复现示例

下面这个端到端示例包含了生成参考音频时所用的完整歌词、音乐描述和生成参数。

| 用途 | 请求 | 结果 |
|---|---|---|
| 文生音乐（Text-to-music） | [查看脚本](https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/scripts/end_to_end/minimax_ttm_test.py) | [minimax_ttm.wav](https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/assets/minimax_ttm.wav) |

## 🧨 Diffusers

MiniMax Music 3 已有 [diffusers](https://github.com/huggingface/diffusers) 的模块化流水线（modular pipeline）版本。在 [huggingface/diffusers#14456](https://github.com/huggingface/diffusers/pull/14456) 合并之前，请从这个 PR 的提交安装 diffusers：

下面的代码适用于 24GB 及以上显存的 GPU

```bash
pip install git+https://github.com/huggingface/diffusers@dafe3733fcfdbf3c48915fe77be3aef65b5d6a2d transformers accelerate soundfile
```

```python
import soundfile as sf
import torch
from diffusers import ModularPipeline

pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3")
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")

lyrics = """[verse]
Morning light filtering through the pine
Every quiet street is yours and mine
[chorus]
Softly the world begins to breathe"""

prompt = (
    "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently into the chorus. "
    "Vocals: soft female lead, close and breathy, light stacked harmonies in the chorus. "
    "Arrangement: fingerpicked guitar and soft piano; brushed drums and upright bass enter in the chorus."
)

audio = pipe(
    prompt=prompt,
    lyrics=lyrics,
    audio_duration=60.0,
    generator=torch.Generator("cuda").manual_seed(7),
    output="audios",
)[0]

sf.write("song.wav", audio.T.float().cpu().numpy(), pipe.sampling_rate)
```

### 低显存

全精度运行所需的显存在 24GB 以内。开启自动 CPU 卸载后，生成约占 22 GB 显存；再把语言模型逐层流式加载，连 8 GB 显存的显卡也能运行：

```python
import torch
from diffusers import ComponentsManager, ModularPipeline
from diffusers.hooks import apply_group_offloading

manager = ComponentsManager()
manager.enable_auto_cpu_offload(device="cuda")
pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3", components_manager=manager)
pipe.load_components(dtype=torch.bfloat16)

# Only needed below ~22 GB of VRAM — slower, but fits in 8 GB.
apply_group_offloading(
    pipe.language_model, onload_device=torch.device("cuda"), offload_type="leaf_level", use_stream=True
)


```

（注：代码中的英文注释意为「只有显存低于约 22 GB 时才需要这一步：速度更慢，但 8 GB 也能放下。」）

## 提示词增强

简短的自然语言描述可以直接使用。如果想要更丰富的提示词、更精确的控制，可以用官方提供的 [`music-caption-rewriter`](https://github.com/MiniMax-AI/MiniMax-Music3/tree/main/skills/music-caption-rewriter) 技能（skill），把描述扩写成包含 `Global Metadata`、`Vocal Details` 和 `Arrangement` 三部分的结构化音乐描述。这个技能会把附在歌词段落标签上的音乐指示保留到编曲描述里，同时让歌词文本留在歌词输入中。

```bash
npx skills add MiniMax-AI/MiniMax-Music3 --skill music-caption-rewriter
```

## 局限

- 推理需要 CUDA。
- 目前只支持非流式生成。
- 分词后的文本提示词上限为 5,000 个 token。
- 音频生成上限为 9,000 个声学帧。
- 段落标签和音乐描述提供的是生成层面的引导，而不是严格的符号级保证。生成结果的速度、调、配器、歌词和歌曲结构，未必每个细节都完全符合要求。

## 联系我们

请通过 [model@minimax.io](mailto:model@minimax.io) 联系我们。
