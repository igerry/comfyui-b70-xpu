# 视频提示词写作指南（T2VA / I2VA / FL2VA / L2VA）
> 译自 Video Prompt Writing Guide (T2VA / I2VA / FL2VA / L2VA)。本译文仅供阅读理解，以英文原文为准。

## 1. 任务概览

- **T2VA**（文生音视频）：根据文字构建一条完整的音画时间线。
- **I2VA**（首帧生音视频）：T2VA 正文 + 首帧指令 + 从首帧出发、向后发展的画面路径。
- **FL2VA**（首尾帧生音视频）：T2VA 正文 + 首尾帧指令 + 从首帧连续过渡到尾帧的路径。
- **L2VA**（尾帧生音视频）：T2VA 正文 + 尾帧指令 + 从一个合理的前置状态逐步收拢到尾帧的路径。

## 2. 最终提示词的结构

### 2.1 第一部分：指令

**T2VA** 没有图片对齐指令，直接从三个核心字段开始。

**I2VA** 固定使用：

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.
```

**FL2VA** 固定使用：

```text
How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.
```

**L2VA** 固定使用：

```text
How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the S.SS-second mark of the target video.
```

其中 `N` 是实际最后一个镜头的编号，`S.SS` 是视频的有效时长，格式固定为两位小数。这条指令必须是最终提示词的第一行，后面空一行，再接核心字段。

### 2.2 第二部分：三个核心字段

```text
integrated_multimodal_description: [Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...
```

- **integrated_multimodal_description**：沿时间线描述画面、动作、镜头、说话人、对白、演唱，以及画内声音（角色听得到的声音）。
- **overall_soundscape**：概括整段视频的环境声、物理动作发出的声音和非语言的人声。
- **non_diegetic_music**：描述角色听不到、只有观众听得到的背景音乐。

## 3. 怎样把关键帧写进多模态描述

### 3.1 I2VA：从图片出发，向后发展

`<Picture 1>` 就是视频在 0.00 秒的实际首帧，属于 `[Shot 1]`。描述要先交代图中的风格、主体、构图和场景锚点，再写接下来的动作。人物身份、服装、颜色、关键物体和空间关系都要保持一致。

推荐结构：**首帧锚点 → 动作开始 → 连续发展 → 结果或反应**。

### 3.2 FL2VA：描述首帧到尾帧之间的路径

`Picture 1` 是开头，`Picture 2` 是结尾。重点写主体怎样移动、姿态怎样变化、物体怎样被摆弄、构图怎样演变、场景或光线怎样过渡。

FL2VA 一般倾向于用单个镜头，好让模型从首帧到尾帧连续插值。只有在明确指定时才用多个镜头。尾帧必须由最后一个 `[Shot N]` 在视频结尾时到达。

推荐结构：**首帧状态 → 可观察到的中间变化 → 差异逐步缩小 → 尾帧状态**。

### 3.3 L2VA：推断开头，在结尾落到图片上

`<Picture 1>` 是视频的最后一帧，属于最后一个 `[Shot N]`；它本身并不属于 `Shot 1`。根据用户意图和尾帧推断出一个合理的先前状态，再描述人物、物体、镜头和场景怎样逐步接近参考图。

推荐结构：**合理的前置状态 → 明确的动作与过渡路径 → 在最后一个镜头中逐步收拢 → 落到尾帧**。

## 4. 三个通用核心段怎么写

### 4.1 沿时间线展开多模态描述

`integrated_multimodal_description` 是改写后提示词的主体。每个细节都要对应看得见或听得见的东西：画面风格、初始构图、主体的外貌和位置、场景和关键道具、动作和反应、镜头变化、说出口的话，以及与之同步的画内声音。

在 `[Shot 1]` 开头交代整体风格和初始构图。常见风格有 `Cinematic`（电影感）、`live-action`（真人实拍）、`2D-animated`（二维动画）、`3D CG`（三维 CG）、`claymation`（黏土动画）、`watercolor`（水彩）和 `vintage film`（老胶片）。关键帧任务从参考图里推出风格；T2VA 则根据用户的文字来选。

```text
[Shot 1] Live-action, cinematic, a medium-wide shot frames...
```

### 4.2 镜头与切镜

第一个镜头不加时间戳。后面的镜头按顺序编号，每个镜头开头写切镜时间；切镜时间必须严格递增，并落在视频时长之内：

```text
[Shot 2] At 00:03.500, the camera cuts to...
```

普通切镜用 `the camera cuts to`、`the shot cuts to`、`the shot transitions to`、`the shot changes to` 或 `the shot switches to`（意思都是「镜头切到……」）。用户明确要求时，也可以用叠化（cross-dissolve）、淡入淡出（fade）或划像（wipe）。切镜应当带来关于主体、空间、状态、视角或时间的新信息。如果只需要改变远近（景别）或稍微换个角度，优先用运镜。

### 4.3 运镜：运动类型 + 幅度 + 速度

一个完整的运镜表达有三个维度：**运动类型**决定摄影机怎样动，**幅度**决定构图变化的范围，**速度**决定这种变化的节奏。幅度和速度只在有意义时才写；中等幅度和正常速度通常省略。

| 维度 | 可用表达 | 说明 |
|-|-|-|
| 运动类型 | `Zoom In / Zoom Out`（变焦推近 / 变焦拉远） | 机身不动，只改变焦距 |
| 运动类型 | `Push In / Pull Out`（推 / 拉） | 摄影机向前 / 向后移动 |
| 运动类型 | `Pan Left / Pan Right`（左摇 / 右摇） | 摄影机原地不动，镜头水平转动 |
| 运动类型 | `Truck Left / Truck Right`（左移 / 右移） | 摄影机水平平移 |
| 运动类型 | `Tilt Up / Tilt Down`（上摇 / 下摇） | 摄影机原地不动，镜头上下转动 |
| 运动类型 | `Pedestal Up / Pedestal Down`（升 / 降） | 整台摄影机向上 / 向下移动 |
| 运动类型 | `Arc Shot`（环绕） | 摄影机围绕主体做弧线运动 |
| 运动类型 | `Tracking Shot`（跟拍） | 摄影机跟随运动中的主体 |
| 运动类型 | `Static Shot`（固定镜头） | 机位和镜头都保持不动 |
| 运动类型 | `Shake Slightly / Shake Strongly`（轻微晃动 / 剧烈晃动） | 轻微 / 强烈的镜头晃动 |
| 运动类型 | `POV`（主观视角） | 主体的视角 |
| 运动类型 | `Roll Clockwise / Roll Counterclockwise`（顺时针旋转 / 逆时针旋转） | 摄影机绕镜头光轴顺时针 / 逆时针旋转 |
| 幅度 | `with small amplitude`（小幅度） | 小范围变化 |
| 幅度 | `with large amplitude`（大幅度） | 大范围变化 |
| 速度 | `at slow speed`（慢速） | 移动缓慢 |
| 速度 | `at fast speed`（快速） | 移动迅速 |

运镜要写成镜头里一个自然的英文动作，而不是作为单独的标签堆在句末：

```text
The camera pushes in with small amplitude at slow speed toward the folded letter in her hands.
The camera pans right with large amplitude at fast speed, revealing the open doorway.
The camera holds a static shot as the runner exits the frame.
```

### 4.4 说话人、对白与演唱

会说话、唱歌或发出画外人声的主体，使用 `(S1)`、`(S2)` 这样固定的编号。多个已经编号的说话人一起说或一起唱时，用组合编号，如 `(S1,S2)`。同一个说话人在各个镜头里保持同一编号；从不发声的角色不给说话人编号。

说话人第一次出现时，要根据画面和声音的上下文给出足够的信息，确立一个稳定的身份，比如角色类型、年龄、性别、是否在画面中、音高、音色、语速或口音。说话人的身份描述、编号、动作和说话方式都放在 `<d>` 外面。`<d>` 里面只放语言标签和用户提供的实际台词。台词原文的每个字、每个标点都要原样保留，不要翻译，也不要改写。

```text
The young woman with a quiet, breathy voice (S1) says: <d>[English] I get off at the next station.</d>
The two children (S1,S2) shout together, <d>[English] Wait for us!</d>
```

画外音要用固定短语 `says in an off-screen voiceover`（用画外音说）。每个画外音的 `<d>` 块之后，都要紧接着说明画面上对应角色的嘴唇保持闭合：

```text
The man (S1) says in an off-screen voiceover: <d>[English] I still remember that road.</d> while his lips remain completely closed.
```

同一句对白或歌词跨过切镜时，在前后两部分的衔接处都写上 `<scenetrans>`，并明确说明声音跨过切镜继续。台词被视频结尾截断时用 `<cutoff>`。声音的延续可以用 `continues seamlessly across the cut`（跨过切镜无缝延续）、`continues uninterrupted into the next shot`（不间断地延续到下一个镜头）、`carries over from the previous shot`（从上一个镜头延续过来）或 `remains audible across the transition`（转场过程中仍然听得到）来表达。

### 4.5 画面上的文字

画面上真正看得到的横幅、招牌、标签、字幕或霓虹字，都放在英文双引号里。原文和标点逐字保留，不要翻译。

```text
A red neon sign reading "营业中" glows above the doorway.
```

### 4.6 overall_soundscape

用 1–4 句英文，写成一个连续的段落，概括整段视频的环境声、物理动作发出的声音和非语言的人声，例如风声、雨声、车流声、脚步声、衣物摩擦声、撞击声、呼吸声、笑声或喘息声。对白、演唱和画内音乐已经写在多模态描述里，这里不要重复。只有用户明确要求整段视频完全无声时，才用 `N/A`。

```text
overall_soundscape: Steady rain taps against the café windows while low room ambience continues underneath. The entrance bell rings once, followed by wet footsteps and the soft scrape of a chair.
```

### 4.7 non_diegetic_music

用 1–3 句英文描述角色听不到、只有观众听得到的背景音乐。重点写配器、速度、节奏和力度变化；不要用抽象的情绪词，也不要解释配乐起什么情绪作用。角色听得到的演唱、乐器、收音机、电视或手机里的音乐属于画内事件，应当写进多模态描述。没有画外配乐时用 `N/A`。

```text
non_diegetic_music: Sparse piano notes at a slow tempo, joined by sustained low strings that gradually increase in volume before fading out.
```

## 5. 示例

### 示例 1：T2VA

没有参考图，直接根据文字构建完整的时间线。可以补充与用户意图一致的场景、人物、动作和声音细节。

```text
integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium-wide shot frames a baker opening the shutters of a small street bakery before sunrise. The camera pushes in with small amplitude at slow speed as the middle-aged baker with a calm, slightly raspy voice (S1) places a fresh loaf on the wooden counter and says: <d>[English] First batch of the morning.</d> [Shot 2] At 00:05.000, the camera cuts to a close-up of steam rising from the sliced bread while the baker's final words carry over from the previous shot.

overall_soundscape: Wooden shutters scrape open over a quiet street as trays clink softly inside the bakery. The doorbell rings once, followed by light footsteps and the crisp sound of bread being sliced.

non_diegetic_music: A soft acoustic-guitar pattern at a moderate tempo, joined by sparse upright-bass notes and a gentle fade at the end.
```

### 示例 2：I2VA

先写首帧指令，再把 `Picture 1` 里的主体、构图和场景作为 `Shot 1` 的起点，然后描述场景怎样继续发展。

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, cinematic, the young woman shown in <Picture 1> remains beside the rain-covered train window, preserving her appearance, clothing, seat position, and the carriage layout. The camera trucks right with small amplitude at slow speed as she lifts her gaze from the folded letter toward the passing city lights. Her reflection moves across the glass while the quiet, breathy young woman (S1) says: <d>[English] I get off at the next station.</d> She folds the letter along its existing crease.

overall_soundscape: The train wheels produce a steady metallic rhythm beneath a low ventilation hum. Rain ticks against the window while paper rustles softly in her hands.

non_diegetic_music: Sustained cello notes at a slow tempo with widely spaced piano tones, gradually decreasing in volume.
```

### 示例 3：FL2VA

两张图分别锚定开头和结尾。正文不要把两张静态图片各描述一遍，而要补出连接它们的运动路径。下面的例子是一个 8 秒的单镜头。

```text
How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the 8.00-second mark of the target video.

integrated_multimodal_description: [Shot 1] Live-action, cinematic, a rain-soaked cyclist begins in the position and framing established by Picture 1, holding a closed black umbrella beside a silver bicycle. The camera pulls out with small amplitude at slow speed as she releases the bicycle handle, raises the umbrella above her shoulder, and presses the runner upward until the canopy opens. Water rolls from the expanding fabric while she steps beneath it, rotates the handle into the final angle, and settles into the pose, spacing, and composition established by Picture 2 at the end of the shot.

overall_soundscape: Rain falls steadily on the pavement, followed by the metallic click of the umbrella runner and the soft snap of the canopy opening. Water drips from the bicycle frame as distant traffic passes.

non_diegetic_music: N/A
```

### 示例 4：L2VA

图片只锚定最后一刻。先建立一个与它相容的先前状态，再让动作、物体状态和构图在最后一个镜头里逐步落到 `Picture 1` 上。下面的例子是一个 6 秒的单镜头。

```text
How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the 6.00-second mark of the target video.

integrated_multimodal_description: [Shot 1] Live-action, cinematic, a close shot begins with an intact drinking glass near the edge of a dark wooden table, while the same hand and sleeve visible in <Picture 1> approach from the right. The camera pushes in with small amplitude at slow speed as the fingertips strike the rim. The glass tips, falls, and hits the floor with a sharp impact; cracks spread through it as fragments slide outward. Toward the end, the moving pieces lose momentum and settle into the exact broken arrangement, hand position, camera angle, lighting, and final composition established by <Picture 1>.

overall_soundscape: Fingertips tap the glass before it scrapes across the tabletop, falls, and breaks with a sharp crash. Small fragments scatter and gradually stop sliding across the floor.

non_diegetic_music: A low electronic pulse at a slow tempo, ending immediately after the glass breaks.
```
