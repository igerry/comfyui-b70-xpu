<div align="center">

# comfyui-b70-xpu

**让最新版 ComfyUI 在 Intel Arc Pro B70 上跑起来，真的走在快路径上，上面再加一个一页就能用的网站。**

[![Release](https://img.shields.io/badge/release-0.2.0--b1-2f81f7)](https://github.com/igerry/comfyui-b70-xpu/releases/tag/omni-0.2.0-b1)
[![Docker](https://img.shields.io/badge/docker-gerrywang%2Fcomfyui--b70--xpu-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/gerrywang/comfyui-b70-xpu/tags)
[![Image size](https://img.shields.io/badge/image-10.7%20GB-informational)](omni/docs/IMAGE_BUILD.md)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-0.49.0-8A2BE2)](https://github.com/comfyanonymous/ComfyUI)
[![PyTorch](https://img.shields.io/badge/torch-2.14.1%2Bxpu-EE4C2C?logo=pytorch&logoColor=white)](https://download.pytorch.org/whl/xpu)
[![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20Pro%20B70-0071C5?logo=intel&logoColor=white)](#适用范围和局限)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

[English](README.md) · **简体中文**

[快速开始](#快速开始) · [武松工坊](#武松工坊) · [实测结果](#实测结果) · [INT8](#专为-int8-加速) · [支持的模型](#支持的模型) · [里面有什么](#里面有什么) · [文档](#文档)

</div>

---

Intel 官方给 Arc 显卡做的 ComfyUI 镜像（[`intel/llm-scaler-omni`](https://github.com/intel/llm-scaler)）速度不错，
最新发布的 `0.2.0-b3` 是 ComfyUI 0.45 + torch 2.14.0。这个项目从这个镜像出发，把整套栈升到
**ComfyUI 0.49.0 + torch 2.14.1**：把 XPU 后端移植到 0.49 要求的 comfy-kitchen 和 comfy-aimdo 版本上，
修好升级时悄悄坏掉的地方，再加上我们自己写的算子和修复。最上面是**武松工坊**：一个网页，一句话出视频、出图、出歌。
成品是一个 **10.7 GB 的 Docker 镜像**，从官方镜像构建而来，挂载点和运行命令与官方一致。

在一张 Arc Pro B70（32 GB）上实测了七个模型：**MiniMax H3**、**MiniMax H3-Image**、**MiniMax Music 3**、
**ACE Music V1 Flash**、**Krea-2 Turbo**、**Qwen-Image 2.1**、**FLUX 3 Klein**。

## 要点

| | |
|---|---|
| ⚡ **多数任务比官方 0.2.0-b3 快** | H3 换提示词出视频快 3%；Music 3 快 11% 到 28%；Qwen-Image 2.1 2048² 快 6%；FLUX 3 快 28%。没有更快的项目，下面照实列出 |
| 🧩 **官方镜像跑不了的模型** | ACE Music V1 Flash 需要 ComfyUI 0.49；在 b3 上工作流卡在缺节点 |
| 🎨 **武松工坊** | 用中文或英文写一句话，网站替你写成每个模型要的提示词格式，模型在网页上就能下载 |
| 🔢 **专为 INT8 加速** | INT8 是 B70 上快的格式（207–238 TOPS，bf16 是 129–133 TFLOPS）。每个模型都原生跑官方 INT8 ConvRot 权重：Krea-2、Qwen-Image 2.1、Music 3 比浮点快 20% 到 25%；[怎么做到的](#专为-int8-加速) |
| ✅ **验收脚本查的是真东西** | `validate_comfyui_image.sh` 会真的加载算子、运行时 provider 和 GPU 路径，不看启动日志是不是全绿 |

## 实测结果

同一张卡、同一份工作流，每套环境跑三轮，每轮重新起服务（H3-Image、FLUX 3、ACE 另外交替跑三轮）。
两边都开 DynamicVRAM，和官方镜像的启动方式一样。

<p align="center">
  <img src="omni/assets/results-vs-b3.zh.svg" alt="官方 0.2.0-b3 对比本仓库：一张 Arc Pro B70 上每个任务的秒数" width="860">
</p>

¹ 在 Music 3 的 DynamicVRAM 修复之前测的（`fixes/music3_glu_fused.py` 现在按 ComfyUI 自己的 INT8 层的方式取权重）；
修复后另测一次，换种子 51.7 秒。² 打开 INT8 ConvRot 文本编码器（`OMNIXPU_H3_TE_INT8_CR=1`，官方镜像和我们的镜像都这样设），两轮。
³ 不开 DynamicVRAM，6 次；在 b3 上工作流报 `Node 'AceMusicFlashGenerateABC' not found`。

> [!NOTE]
> **「换提示词」才是一个真实任务的耗时。** ComfyUI 按输入缓存节点的输出，只换种子重跑会跳过文本编码器
> 以及围绕它的模型换进换出。时间取服务端记录的执行时间（`execution_start` → `execution_success`）。
> 上图来自构建镜像所用的裸机环境。全部表格、测试机和测法见 **[BENCHMARKS.md](omni/docs/zh/BENCHMARKS.md)**。

**Docker 镜像的验证：** 验收脚本 41 项全过；在镜像里跑完整基准 42 项全部成功（每项单次），武松工坊五个页签共 9 个任务全部做完。把容器内存限制在 64 GB 再跑一遍：仍是 42 项全部成功、9 个任务全部做完，没有用到 swap，也没有被 OOM 杀掉。数字见 [BENCHMARKS.md](omni/docs/zh/BENCHMARKS.md#docker-镜像的验证)。

## 专为 INT8 加速

在 B70 上，快的格式是 INT8。在这张卡上实测，INT8 ConvRot 矩阵乘跑到 207–238 TOPS，同样形状的 bf16 只有
129–133 TFLOPS；FP8 权重和 bf16 一样快，因为这张卡没有 FP8 矩阵单元。这里的每个模型都有官方的 INT8 ConvRot 权重，
整套栈就是为了让它们一直走在快路径上：

- **让 ComfyUI 认对能力。** ComfyUI 0.49 仍然认为 XPU 不能算 INT8，INT8 权重会被反量化成浮点来算。
  OmniXPU 的修复让 `int8_tensorwise` 和 `convrot_w4a4` 成为原生格式。
- **旋转和量化一遍完成。** ConvRot 激活量化用向量化的 Hadamard 蝶形：和官方版本相比，
  1.21 → 0.58 毫秒（K = 5376），4.19 → 1.43 毫秒（K = 14336）。
- **矩阵乘前后的活也融合了。** oneDNN INT8 矩阵乘带后处理；Music 3 的 GLU 并进 INT8 下投影；
  三维激活先摊平，才能进融合算子（逐位一致，单个矩阵乘最多快 30%）。
- **大文本编码器也走 INT8。** H3 的 32B 文本编码器的线性层走 INT8 ConvRot（`OMNIXPU_H3_TE_INT8_CR=1`），
  INT8 视频 VAE 在 480p 现在也有收益。

<p align="center">
  <img src="omni/assets/results-int8-020.zh.svg" alt="同一套栈上：浮点权重对比 INT8 ConvRot 权重" width="860">
</p>

¹ Music 3 的 DynamicVRAM 修复之前测的；修复后 INT8 换种子 51.7 秒。
每个模型该用哪个文件：见[支持的模型](#支持的模型)。

## 快速开始

**要求：** Linux，Intel Arc B 系列显卡且驱动正常，装有 Docker，**内存至少 64 GB**。
**32 GB 内存的机器请不要下载。** 光是一条 H3 视频就要加载 27.1 GB 的文本编码器和 21.0 GB 的主模型；
H3-Image 用的也是这个文本编码器。在 64 GB 下测过（容器加 `--memory=64g`）：全部能跑，H3 换提示词 65.3 秒（256 GB 时 64.6 秒）。文件缓存小了，换模型会变慢：H3-Image 换提示词 64 GB 下 29.2 秒，256 GB 下约 17 秒。都是单次。

```bash
# 1. 拉取（10.7 GB，32 层，下载量 4.2 GB）
docker pull gerrywang/comfyui-b70-xpu:0.2.0-b1

# 2. 验收：算子能加载、运行时 provider 就位、显卡可见、INT8 是原生格式
docker run --rm --device=/dev/dri gerrywang/comfyui-b70-xpu:0.2.0-b1 \
    /llm/entrypoints/validate_comfyui_image.sh

# 3. 运行
docker run -itd --name comfyui \
    --device=/dev/dri --network=host --shm-size=16g --memory=96g \
    -v /path/to/comfyui_models:/models/host:ro \
    -v /path/to/comfyui_input:/data/input \
    -v /path/to/comfyui_output:/data/output \
    -v /path/to/comfyui_user:/data/user \
    gerrywang/comfyui-b70-xpu:0.2.0-b1
```

武松工坊在 `http://<主机>:8288`，ComfyUI 在 `http://<主机>:8188`。挂载点和参数就是官方文档里给官方镜像写的那一套。

> [!IMPORTANT]
> **`--memory` 要填 ComfyUI 可以指望的内存**：物理机的内存；Docker 跑在 LXC 里时，填 LXC 的内存大小。
> 锁页内存最多会用掉它的 90%。嵌套在 LXC 里的 Docker 看到的是物理机的内存：在测试机上，
> 不加这个参数时预算被算成了 917 GB，加上 `--memory=96g` 后才是 80 GB。

<details>
<summary><b>更多运行选项</b></summary>

- **DynamicVRAM** 默认开，和官方镜像一样（`--enable-dynamic-vram --reserve-vram 4`，配 AIMDO XPU 分配器），
  另外加了 `--async-offload 2 --force-non-blocking`，不加的话 ACE Music V1 Flash 会报 `Writable weights require prefetch`。
  `-e B70_DYNAMIC_VRAM=0` 关掉它；这时换模型会变慢（H3 换提示词 77.2 秒而不是 67.8 秒，Krea-2 bf16 18.6 秒而不是 12.2 秒），
  一直用同一个模型的任务可能略快一点（Music 3 INT8 新歌 86.8 秒对 99.8 秒，后者是注 ¹ 那个修复之前测的）。
- **`--privileged`**：我们所有的运行都加了它（测试机是 LXC 容器，必须加）。不加的情况没有测过，尤其是锁页内存。
- **内存少于 64 GB 左右**：加 `-e OMNIXPU_PIN_MEMORY=0`。开着 DynamicVRAM 时，锁页内存没有可测出的差别（H3 换提示词 67.8 对 67.9 秒）。
- **Qwen-Image 2.1 的 Viggle Turbo** 需要 Viggle 的单文件节点，镜像里没有：把它挂到
  `/llm/ComfyUI/custom_nodes/viggle_turbo.py`（见 [COMFYUI.md](omni/docs/COMFYUI.md)，英文）。
- **自定义节点**：把节点一个个挂到 `/llm/ComfyUI/custom_nodes/<名字>`（不要整个目录覆盖挂载，
  里面有 `ComfyUI-OmniXPU` 和 `ComfyUI-MiniMax-H3-Turbo`），依赖用 `docker exec comfyui pip install ...` 装。
- **参数**：镜像名后面写命令会替换默认命令。`/llm/entrypoints/start_comfyui.sh --lowvram`
  会把 `--lowvram` 传给 `main.py`；也可以像用官方镜像那样自己写 `python main.py ...`。
- **模型目录里有软链接**：把链接指向的目录也按相同的绝对路径挂进去。

</details>

<details>
<summary><b>自己构建</b></summary>

```bash
git clone https://github.com/igerry/comfyui-b70-xpu.git
cd comfyui-b70-xpu/omni
bash build.sh                 # 得到 comfyui-b70-xpu:0.2.0-b1-comfyui-bmg
```

需要 BuildKit、官方基础镜像（19.7 GB），以及在它之外约 30 GB 空闲磁盘以及构建时能联网：构建会按钉住的版本克隆 ComfyUI、
comfy-kitchen、comfy-aimdo 和 H3-Turbo 节点包，再打上 `omni/patches/` 里的补丁。在测试机上整个构建用了
18 分钟（算子按 16 个并行任务编译）。构建阶段、可调变量、不用 Docker 的裸机安装见 [IMAGE_BUILD.md](omni/docs/IMAGE_BUILD.md)（英文）。

</details>

<details>
<summary><b>确认快路径真的在用</b></summary>

```bash
docker logs comfyui 2>&1 | grep -E "OmniXPU|Native ops|runtime provider"
```

1. 有这一行：`[OmniXPU] omni_xpu_kernel 0.2.0b4+torch214.bmg - available: sdp, norm, rotary, linear_fp8, int8, layout`
2. `Native ops: ...` 里有 `int8_tensorwise` 和 `convrot_w4a4`。如果它们出现在 `emulated ops` 里，
   说明 INT8 权重正在被反量化成浮点来算。
3. 没有 `runtime provider rejected` 这一行：有它说明用的是原版 comfy-kitchen，没有 XPU 算子。
4. 跑过一个工作流之后，`python3 omni/benchmarks/xpu_status.py` 会打印路由计数。

</details>

## 武松工坊

从 `0.2.0-b1` 起，镜像里还带了**武松工坊（Wusong Studio）**：给不想自己连 ComfyUI 工作流的人用的单页网站。
写一句话，有图就传一张，点按钮；网站会自己拼好工作流，交给同一个 ComfyUI 去跑，再把结果显示出来。
它随容器一起启动。打开 **`http://<主机>:8288`**（ComfyUI 本身还是 8188）。

<p align="center">
  <img src="webui/assets/studio-works.zh.jpg" alt="武松工坊：作品页，容器测试里做出的视频、图片和歌曲" width="860">
</p>

| 页签 | 模型 | 你提供 | 你得到 |
|---|---|---|---|
| 视频 | MiniMax H3（turbo LoRA，6 步） | 一句话，可选首帧、尾帧或首尾帧，可传一段音频作为音轨 | 5、10 或 15 秒带声音的视频，或跟音频一样长；480p 到 1080p（1080p 最长 10 秒） |
| 视频 · 参考 | MiniMax H3 Ref2VA（turbo LoRA v4，6 步） | 一句话、最多 9 张参考图（人物、场景、风格），可选一段参考视频（动作、运镜）和一段参考音频（人声、音乐） | 同上 |
| 图片 | MiniMax H3-Image | 一句话，可选最多 3 张图用来改图 | 一张图，长边 1K、2K 或 4K |
| 歌曲 | MiniMax Music 3 | 一句话，可选自己的歌词、曲风、情绪、人声、速度、乐器 | 60–240 秒的歌或纯音乐 |
| 歌曲 · ACE | ACE Music V1 Flash | 同「歌曲」 | 30–180 秒的歌或纯音乐，另有模型先写出的乐谱（ABC）和编排计划 |

**第一次用**

1. **下模型。** 「模型库」（侧栏，或 `http://<主机>:8288/#models`）列出每个页签要的文件，标出 ComfyUI 已经能看到哪些，
   缺的从 Hugging Face 或 ModelScope 下载：断了会续传，放到位之前核对大小和 sha256。要在这里下载，模型目录得可写
   （运行命令里去掉 `:ro`）。全部下载约 126 GB，只用「视频」页签约 53 GB。提示词扩写要用 Qwen3.5 9B（7.3 GB，也在模型库里）；
   没有它时，网站把你写的那句话原样交给模型。
2. **开始做。** 选一个页签，用中文或英文写想要什么，选好时长、清晰度或画幅，点「生成视频」「生成图片」或「生成歌曲」。
   按钮旁的估时一开始用在 B70 上实测的时间，之后按这台机器上同类作品最近的用时。
3. **提示词扩写。** 「AI 扩写提示词」默认打开：先由 ComfyUI 里跑的 Qwen3.5 9B 把一句话改写成各模型官方提示词指南要的格式
   （H3 要分段的镜头描述，两个歌曲模型要结构化的风格描述和带段落标记的歌词），用的是页面的语言。
   文本框旁的「提示词规格」打开这份指南，官方文档放在本地（中文页面配了中文译文）。
4. **改了再生成。** 首页「作品」保存做过的一切。打开一件作品能看到交给模型的完整提示词，改了点「再生成」，
   或者提示词不动，点「换种子再生成」。「做同款」打开同一个页签，参数和素材都照这件作品填好；作品上的种子可以拿来再用，
   也可以自己填。任务随时可以取消：几秒内停下，队列里的下一个接着开始。

<p align="center">
  <img src="webui/assets/studio-video.zh.jpg" alt="「视频」页签" width="49%">
  <img src="webui/assets/studio-prompt.zh.jpg" alt="一件作品的提示词，由 AI 扩写" width="49%">
</p>

截图里是这个版本容器测试时做出的作品，每个页签各一个任务。

界面有中文和英文（`?lang=zh` / `?lang=en`），浅色和深色主题跟着日落切换；侧栏有进 ComfyUI 原版页面的链接，想自己试工作流的人可以从那里进。

> [!WARNING]
> **没有登录。** 能访问 8288 端口的人都能提交任务、触发下载。只在家里或办公室的内网里用，或者放到有认证的反向代理后面。

<details>
<summary><b>武松工坊的选项</b></summary>

- `-e B70_STUDIO=0`：不启动武松工坊。`-e STUDIO_PORT=<端口>`：换端口。
- 任务按提交顺序一个一个跑。文件放在输出目录的 `output/studio/` 下；任务列表存在用户目录（`wusong-studio/`）里。
- 武松工坊只调用 ComfyUI 的 HTTP API，自己不加载模型。它也能在镜像外面、对着任何装了这些模型的 ComfyUI 0.49 运行：
  参数、依赖和细节见 [webui/README.zh-CN.md](webui/README.zh-CN.md)。

</details>

## 支持的模型

模型文件不在镜像里。请挂载你自己的 ComfyUI 模型目录，或者在武松工坊的「模型库」里下载；文件名列在
[COMFYUI.md](omni/docs/COMFYUI.md)（英文）。

| 模型 | 在 B70 上该用的权重 | 耗时 | 说明 |
|---|---|---|---|
| **MiniMax H3**，图生视频，6 步，124 帧带声音，480×864 | 主模型 INT8，视频 VAE INT8 | 换提示词 64.7 秒 | INT8 VAE 现在在 480p 也有收益（fp16 VAE：67.8 秒） |
| **MiniMax H3-Image**，6 步，4 MP | INT8（剪枝版），H3 的 INT8 文本编码器 | 换提示词 15.9 秒 | 16 MP：49.4 秒 |
| **MiniMax Music 3**，两分钟，30 步 | DiT 用 INT8，文本编码器用 bf16 | 每首新歌 99.8 秒 ¹ | |
| **ACE Music V1 Flash**，60 秒，15 步 | INT8 | 每首新歌 174.4 秒 | 大头是逐 token 生成（约 16.7 token/秒） |
| **Krea-2 Turbo**，8 步，1024² | INT8 | 首跑 9.8 秒，之后 8.3 秒 | |
| **Qwen-Image 2.1**，25 步，1280×720 | INT8 | 首跑 13.7 秒，之后 12.2 秒 | |
| **Qwen-Image 2.1 + Viggle Turbo**，6 步 | bf16 | 5.9 秒 | INT8 上人脸发灰发糊；节点不在镜像里 |
| **FLUX 3 Klein**，15 步，1024² | INT8 | 换提示词 6.5 秒 | |

都是上面对比里的裸机中位数（¹ 见那里的注）。

## 里面有什么

```mermaid
flowchart TB
    W["<b>武松工坊</b> · 端口 8288<br/>单页网站，用 Qwen3.5 9B 扩写提示词"] --> C
    C["<b>ComfyUI</b> 0.49.0 · 端口 8188<br/>+ ComfyUI-MiniMax-H3-Turbo"] --> N
    N["<b>ComfyUI-OmniXPU</b><br/>适配层和修复：锁页内存、INT8 能力识别、短 KV 的 SDPA、<br/>Music 3、H3；运行时 provider 引导"] --> K
    K["<b>comfy-kitchen</b> 0.2.44 + XPU 运行时 provider<br/><b>comfy-aimdo</b> 0.6.2 + XPU 运行时 provider（DynamicVRAM）"] --> O
    O["<b>omni_xpu_kernel</b> · 为 torch 2.14 编译<br/>SYCL / ESIMD / CUTLASS-SYCL 算子，oneDNN INT8 矩阵乘"] --> T
    T["<b>torch 2.14.1+xpu</b> · Python 3.13 · Intel 运行时 2026.1"] --> G["Intel Arc Pro B70"]
```

| 方面 | 改了什么 | 实测效果 |
|---|---|---|
| **移植到 ComfyUI 0.49** | 我们的改动搬到了官方当前的 `main` 上；XPU 后端跟到 comfy-kitchen 0.2.44 和 comfy-aimdo 0.6.2，按官方的方式打成运行时 provider 轮子 | 基准里的每个模型都能跑；ComfyUI 0.49 多了 ACE Music V1 Flash |
| **comfy-kitchen 0.2.44 在 XPU 上** | `sol_attn` 多了两个 XPU 算子不收的参数（静态比对全部 60 个分派算子时查到：每次调用都会 `TypeError`）；gated-delta 的槽数从 8 变成 16，超出了 XPU 算子的编译规格 | ACE 能跑了；之前报 `proj buffer shape/device/dtype mismatch` |
| **ACE 的音频** | 键少于 128、查询至少 1024 的半精度 SDPA 改用 fp32 算（torch 2.14.1 在 XPU 上这里会间歇出 NaN） | 210 秒的歌：6 首全坏 → 12 首全好，速度不变 |
| **锁页内存** | 官方的内存暂存适配层用一个替身设好锁页预算，替身只回报成功、内存仍是可分页的，于是我们的实现让开了；现在照样接管 | 日志重新出现 `XPU pinned host memory enabled`；在 0.49 上没有单独计时 |
| **三维输入的 INT8 快路径** | 在官方按精确形状走的三维路线之后，把激活摊平成二维，放在算子包里 | 3650×12288→3072：1.86 → 1.31 毫秒；逐位一致 |
| **INT8 ConvRot 蝶形** | 向量化的 radix-4 Hadamard，一遍完成 | 激活量化 1.21 → 0.58 毫秒（K = 5376），4.19 → 1.43 毫秒（K = 14336） |
| **DynamicVRAM 下的 Music 3** | 融合的 GLU 路径经 ComfyUI 的类型转换上下文取权重，不再要求权重已在显卡上 | INT8 换种子 56.9 → 51.7 秒，输出和不开 DynamicVRAM 逐采样相同 |
| **H3 文本编码器** | 默认打开 INT8 ConvRot 文本编码器，和官方镜像一样 | H3-Image 换提示词 16.9 → 15.9 秒 |

从 0.1.0-b1 沿用、在那一版里讲过的：Music 3 的窗口并批、稠密 RoPE 和 GLU 合并，H3 的算子（RMSNorm + AdaLN、RoPE、
生产者融合、VAE 注意力分块），以及为了同种子可复现而默认关闭的两个 H3 层内融合。每一项的细节、微基准，以及**没有用**的方向：
**[OPTIMIZATIONS.md](omni/docs/zh/OPTIMIZATIONS.md)**。

## 配置

环境变量，启动时读取，`0` 为关。完整列表在 [COMFYUI.md](omni/docs/COMFYUI.md#runtime-switches)（英文）。

| 变量 | 默认 | 作用 |
|---|---|---|
| `B70_DYNAMIC_VRAM` | 1 | DynamicVRAM，配 AIMDO XPU 分配器；`--reserve-vram` 取 `B70_RESERVE_VRAM_GB`（4） |
| `B70_STUDIO`、`STUDIO_PORT` | 1、8288 | 武松工坊 |
| `COMFYUI_PORT` | 8188 | ComfyUI 的端口 |
| `OMNIXPU_PIN_MEMORY` | 1 | 锁页内存 |
| `OMNIXPU_H3_TE_INT8_CR` | 1 | H3 文本编码器走 INT8 ConvRot |
| `OMNIXPU_SDPA_TINY_KV` | 1 | 短键序列的 SDPA 用 fp32 算（ACE 的修复） |
| `OMNIXPU_BLOCK_FUSED`、`OMNIXPU_ADALN_FUSED` | **0** | H3 的层内融合：每条视频快不到 1 秒，但同一个种子不再可复现 |
| `OMNIXPU_MUSIC3_BATCH`、`_ROPE`、`_GLU` | 1 | Music 3 的三项优化 |
| `OMNIXPU_DEBUG` | 0 | 打印每一次算子路由和回退 |

## 适用范围和局限

- 只在**一张** Arc Pro B70 上测过。算子按 `bmg` 编译（ESIMD 针对 B70 的 `bmg-g31`，CUTE 同时编 `bmg-g21` 和 `bmg-g31`）；
  没有在 B580 或 B60 上跑过。
- 只测了上面七个模型。别的模型也会经过同样的几层，但没有测过。武松工坊的「视频 · 参考」页签
  （H3 Ref2VA 配 H3-Turbo 节点包）跑通过，没有做基准。
- 对比的对象是官方**已发布**的 `0.2.0-b3` 镜像。官方 `main` 上还有之后未发布的工作（W4A4 DPAS、三维邻域注意力），
  我们没有构建和测过。
- 整套版本是钉住的（ComfyUI v0.49.0、comfy-kitchen 0.2.44、comfy-aimdo 0.6.2、torch 2.14.1）。torchaudio 是
  2.11.0+xpu，这是目前最新的 XPU 版本。升级检查清单在 [IMAGE_BUILD.md](omni/docs/IMAGE_BUILD.md#upgrading-comfyui-later)（英文）。
- 功耗上限保持在额定的 230 W。这是一套自己在用的方案，按现状公开。

## 文档

| | |
|---|---|
| [BENCHMARKS.md](omni/docs/zh/BENCHMARKS.md) | 测试机、测法、全部表格、容器内的验证 |
| [OPTIMIZATIONS.md](omni/docs/zh/OPTIMIZATIONS.md) | 每项改动的细节，以及没有用的方向 |
| [COMFYUI.md](omni/docs/COMFYUI.md)（英文） | 模型文件、工作流、自定义节点、全部运行开关 |
| [IMAGE_BUILD.md](omni/docs/IMAGE_BUILD.md)（英文） | 构建阶段和变量、验收、裸机安装、升级检查清单 |
| [webui/README.zh-CN.md](webui/README.zh-CN.md) | 武松工坊的详细说明，以及在镜像外运行 |
| [omni/README.md](omni/README.md)（英文） | 按官方 `omni/README.md` 的格式写的镜像说明 |
| [Releases.md](Releases.md) · [发布说明](omni/docs/RELEASE_NOTES_0.2.0-b1.md)（英文） | 各版本及其内容 |

<details>
<summary><b>目录结构</b>（和 <code>intel/llm-scaler</code> 同样的形状）</summary>

```
README.md、README.zh-CN.md   本页
Releases.md                  发布列表
webui/                       武松工坊（Python、aiohttp；一个 HTML 页面）
omni/
  build.sh                   构建镜像（版本号读 omni/VERSION）
  docker/Dockerfile          FROM intel/llm-scaler-omni:0.2.0-b3，最终镜像 FROM scratch，分层有上限
  entrypoints/               start_comfyui.sh、validate_comfyui_image.sh
  configs/                   comfyui_host_models.yaml（模型挂在 /models/host）
  tools/                     validate_comfyui_image.py、split_layers.py
  omni_xpu_kernel/           原生算子，含我们改动的完整源码
  ComfyUI-OmniXPU/           ComfyUI 节点，含我们的适配和 fixes/ 的完整源码
  patches/                   comfy-kitchen 和 comfy-aimdo 的 XPU 移植、sycl-tla；vs-intel-0.2.0-b3/ 是我们的改动量
  benchmarks/                表格背后的脚本；kernel/ 是微基准和探针
  assets/                    README 里的图和生成它们的脚本
  docs/                      上面这些文档；history/ 是逐步的补丁脚本
```

</details>

## 许可和致谢

Apache-2.0，与 `intel/llm-scaler` 相同。例外：comfy-aimdo 的补丁和 comfy-aimdo 一样是 GPL-3.0；`webui/` 里 MiniMax
提示词指南的中文译文沿用 MiniMax 的许可。我们对上游源码改了什么、镜像里还有什么，列在 [NOTICE.md](NOTICE.md)。
版本号是我们自己的；每个版本会写明它是从哪个官方镜像构建的。

这项工作建立在这些项目之上：[intel/llm-scaler](https://github.com/intel/llm-scaler)
（`omni_xpu_kernel`、`ComfyUI-OmniXPU`、Docker 镜像）、[intel/sycl-tla](https://github.com/intel/sycl-tla)、
[xiangyuT/comfy-kitchen-xpu](https://github.com/xiangyuT/comfy-kitchen-xpu)、
[xiangyuT/comfy-aimdo-xpu](https://github.com/xiangyuT/comfy-aimdo-xpu)、
[Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)、
[Comfy-Org/comfy-aimdo](https://github.com/Comfy-Org/comfy-aimdo)、
[Larryvrh/ComfyUI-MiniMax-H3-Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo)、
[ComfyUI](https://github.com/comfyanonymous/ComfyUI)。这是一个独立项目，与它们均无隶属或背书关系。
