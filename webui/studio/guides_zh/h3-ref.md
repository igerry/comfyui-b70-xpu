# 全参考模式（Ref2VA）改写输出格式指南
> 译自 Full-Reference Mode Rewrite Output Format Guide。本译文仅供阅读理解，以英文原文为准。

本指南说明全参考模式下，改写输出怎样组织、怎样写。

改写输出的六个段全部用英文写。只有 `<d>` 里的对白和歌词，以及场景中看得见的文字，保留原语言。

**描述的详细程度：** `detailed_description` 要写得尽可能详细、明确。每个镜头都要交代清楚：当前的构图，主体的外观和位置，环境和光线，动作和状态变化，运镜，当前的声音，以及参考内容在哪些地方实际出现或开始起作用。不要把描述写成剧情梗概，也不要写成一串参考关系的罗列。

> 镜头、运镜、说话人、对白和普通声音的基本格式，与《视频提示词写作指南》通用；那份指南适用于 T2VA（文生音视频）、I2VA（首帧生音视频）、FL2VA（首尾帧生音视频）和 L2VA（尾帧生音视频）。本指南重点讲全参考模式特有的参考标签、分析段和格式差异。

## 1. 整体结构

一份完整的改写输出由六个段组成，按以下顺序排列：

| 段 | 作用 |
| --- | --- |
| `subject_definitions` | 定义参考内容及其参考标签 |
| `summary` | 概括任务类型、目标视频和主要的参考关系 |
| `retention_analysis` | 说明参考内容怎样被保留、迁移或复用 |
| `detailed_description` | 按播放顺序描述画面、动作、镜头、声音和对白 |
| `overall_soundscape` | 概括环境声和物理声响 |
| `non_diegetic_music` | 描述只有观众听得到的背景音乐 |

## 2. 参考标签与定义（`subject_definitions`）

全参考改写用四类标签来标明参考内容的来源和作用：

| 标签 | 含义 |
| --- | --- |
| `<Subject N>` | 从参考素材中提炼出来、可以在目标视频中复用或修改的可见内容 |
| `<Picture N>` | 用作具体目标画面或镜头规划锚点的参考图 |
| `<Video N>` | 参考视频，提供被编辑的源视频、续写的起点，或整段视频的时间结构 |
| `<Audio N>` | 被复制或被参考的音频信号 |

> 某个参考标签一旦分配给某项内容，它在 `subject_definitions`、`summary`、`retention_analysis`、`detailed_description` 以及各音频段中都保持同一个含义。

`subject_definitions` 逐项定义后文需要单独跟踪的每一项参考内容，例如一个人物、一个环境、源视频的结构，或一条音轨。每项单独占一行，说明它的标签指的是什么、参考作用是什么、要遵循哪些主要特征；需要把出处交代清楚时，写明对应的来源素材。如果某个 `<Picture N>` 或 `<Video N>` 只是用来标明另一项参考内容的出处，后文不会单独分析或使用，就在那一项的定义里引用它，不要另起一行。`retention_analysis` 记录每项参考内容出现在哪里，以及它是完全保留、部分保留、迁移，还是复用。

### 2.1 `<Subject N>`

`<Subject N>` 用于可复用的可见内容，包括：

- 人物、动物或物体
- 场景、背景或环境
- 服装、道具、界面或视觉特效
- 风格、动作、表情或姿势

它代表目标视频中实际会用到的一个内容单元，而不是来源文件本身。一个主体可以由多份参考素材共同定义，一份参考素材也可以提供多个主体。

```text
<Subject 1> is the young woman in <Picture 1>, with long dark hair, a blue cardigan, and a thin silver necklace.
```

同一个主体来自多份素材时，把这些来源合在一起写，并说明每份素材各提供了什么：

```text
<Subject 1> is the woman whose appearance comes from <Picture 1> and whose walking motion comes from <Video 1>.
```

### 2.2 `<Picture N>`

当参考图本身就用作某个镜头的首帧、关键帧、尾帧、改图后的关键帧或构图锚点时，单独使用 `<Picture N>`：

```text
<Picture 2> is the first frame of [Shot 1], showing a woman seated beside a café window.
```

如果一张图只是用来定义角色、场景、服装或风格，不要为它单独建一条图片条目，而是在对应的 `<Subject N>` 定义里注明这张图是出处。

当一张图用作分镜图或镜头规划参考时，说明它对应哪些镜头、提供了哪些规划信息：

```text
<Picture 3> is a storyboard reference for [Shot 1] and [Shot 2], defining their viewpoint, subject placement, and shot order.
```

### 2.3 `<Video N>`

`<Video N>` 专门用于整段视频层面的关系，例如：

- 编辑一段原视频
- 从原视频的结尾接着往下续写
- 参考原视频的运镜、切镜、节奏或时间结构

```text
<Video 1> is the source video for the target video edit.
```

如果参考视频里的人物、物体、场景、动作或特效被当作可见内容复用，它仍然归在 `<Subject N>` 下。`<Video N>` 标明的是素材本身或结构上的来源，不能代替主体标签。

### 2.4 `<Audio N>`

`<Audio N>` 代表一份独立的音频素材，或参考视频中启用的同步音轨。常见用途包括：

- 复制全部或部分音频信号
- 参考背景音乐的风格
- 参考某个说话人的音色和说话方式
- 使用原音频中的对白、歌词或音效
- 参考节拍、节奏或音频的连贯性

当某个 `<Audio N>` 明确对应目标视频中的某个说话人时，在定义里沿用该说话人的全局编号：如果说话人对应一个已定义的主体，写 `<Subject N> (Sx)`；否则写一个固定不变的声音描述，后面跟 `(Sx)`。这个编号来自目标视频中说话人的全局顺序，不在音频定义里另行分配或重新编号。说话人编号规则见第 5.4 节：

```text
<Audio 1> is the voice-timbre reference for <Subject 1> (S1).
```

一份音频素材同时承担多种作用时，用一句自然的句子把这些作用说清楚，不要再拆出多个小项。

### 2.5 同一参考视频的画面轨与音轨

`<Video N>` 和 `<Audio N>` 各自独立编号。编号只表示该标签在本类中的顺序，并不表示两类之间的配对关系。因此同一段参考视频可能对应 `<Video 1>` 和 `<Audio 2>`；编号不同，并不妨碍它们来自同一份来源素材。

普通的参考视频不会仅仅因为文件里带声音，就产生一个 `<Audio N>`。

`<Audio N>` 的定义主要说明这段音频的作用，不必写明它来自哪个 `<Video N>`。只有在需要消除出处上的歧义时，才写明二者同源，例如：

```text
<Video 1> is the source video for the target video edit.
<Audio 2> is the synchronized audio track of <Video 1> and is reused in the target video.
```

## 3. `summary`

这一段用一小段英文概括目标视频及其参考关系，开头是一个用方括号括起来的任务类型前缀：

```text
[reference generation] ...
[video editing + reference generation + audio reuse] ...
```

按每份参考素材在目标视频中实际起的作用来选择任务类型：

| 任务类型 | 何时使用 |
| --- | --- |
| `keyframe completion`（关键帧补全） | 某张图用作目标视频的首帧、关键帧、尾帧、改图后的关键帧，或其他具体的画面锚点 |
| `reference generation`（参考生成） | 图片、视频或音频素材为角色、场景、风格、动作、运镜、分镜等提供生成指引，但既不作为具体画面，也不是被编辑或被续写的源视频 |
| `video editing`（视频编辑） | 直接修改一段已有的源视频；改图，或在静态关键帧之间生成视频，都不属于这一类 |
| `video continuation`（视频续写） | 新内容从一段已有的源视频接着往下走：继续、延长、接续，或从它过渡出来 |
| `audio reuse`（音频复用） | 同一段音频信号被完整或部分复用 |
| `audio reference`（音频参考） | 不直接复制音频信号，只参考它的音乐风格、音色、对白或歌词内容、音效质感、节拍或连贯性 |

一个任务同时满足多种关系时，用 ` + ` 把任务类型连起来，同一类型不要重复写。例如，从源视频续写、同时用一张图作尾帧，写成 `[video continuation + keyframe completion]`。编辑源视频、同时保留它的原声，可以写成 `[video editing + audio reuse]`。

有视频或音频素材，并不会自动构成对应的任务类型。如果一段参考视频只提供运镜、切镜或节奏，通常归为 `reference generation`。只有在直接编辑或续写这段视频时，才用 `video editing` 或 `video continuation`。

编辑源视频时，如果它的原声仍然听得到，还要加上 `audio reuse`。续写源视频时，如果没有直接复制音频信号，新音频只是延续原音轨听得出来的特征，就用 `audio reference`。

`summary` 用前面已经定义好的 `<Subject N>`、`<Picture N>`、`<Video N>` 和 `<Audio N>` 标签，描述主要主体、镜头流程和各参考素材的作用。这一段里不要引入新的参考标签。

对于视频编辑任务，`summary` 在任务类型前缀之后，以下面这句开头：

```text
The target video is an edited version of <Video 1>.
```

## 4. `retention_analysis`

这一段说明每项参考内容在目标视频中是怎样被保留、迁移、复制或参考的。每个参考标签占一行，含义与 `subject_definitions` 中确立的保持一致。

### 4.1 可见内容

`<Subject N>`、`<Picture N>` 和 `<Video N>` 使用以下关系标记。这些标记在输出格式中是固定的英文取值：

| 关系标记 | 含义 |
| --- | --- |
| `fully_preserved` | 参考内容在定义中承担的作用被完整保留 |
| `partially_preserved` | 参考内容仍在使用，但部分已定义的特征被改动，或只保留了一部分 |
| `attribute_transfer` | 参考特征被迁移到另一个可辨认的目标主体上 |
| `weak_reference` | 只保留风格、类别、构图或氛围上的大致相似 |

主体条目：

```text
<Subject 1> (appears in [Shot 1], [Shot 3]): fully_preserved - ...
```

图片条目：

```text
<Picture 2> ([Shot 1] first frame): fully_preserved - ...
```

视频结构条目：

```text
<Video 1> (cut and pacing structure): weak_reference - ...
```

### 4.2 音频

`<Audio N>` 使用以下关系标记：

| 关系标记 | 含义 |
| --- | --- |
| `fully_copy` | 完整的源音频直接作为目标视频完整的最终音轨 |
| `partially_copy` | 只复制了部分时间段或部分音频层，或者复制之后又增加、删除、替换了其他声音 |
| `reference` | 不直接复制信号，只参考音色、节奏、音乐风格、对白内容或声音质感 |
| `weak_reference` | 只保留类别或氛围上的大致相似 |

```text
<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target video's complete final audio track.
```

```text
<Audio 2>: reference - the target speaker follows <Audio 2>'s voice timbre and measured delivery without copying the original signal.
```

选择关系标记时，只在该标签已在 `subject_definitions` 中定义的参考作用范围内判断。目标视频里新加的动作、背景或情节，不要当作参考还原度的损失。

## 5. `detailed_description`

这是全参考改写的主体部分。它按目标视频的播放顺序，逐个镜头描述画面、动作、声音和对白，并在相应的位置插入参考标签。

### 5.1 基本格式

基本格式沿用《视频提示词写作指南（T2VA / I2VA / FL2VA / L2VA）》：

- 正文用英文写。对白、歌词和画面上的文字保留原语言。
- `[Shot 1]` 标记开场镜头，不带时间戳。之后的镜头用 `[Shot N] At MM:SS.mmm, ...` 标出切镜时间。
- 运镜在当前镜头里用自然的英文写；需要表达时，写明运镜类型、幅度和速度。
- 给每个发声源分配固定的编号 `(S1)`、`(S2)`，依此类推。对白和歌词写成 `<d>[Language] ...</d>`。
- 跨切镜的对白、被视频结尾截断的话语，以及跨镜头连续的音频，用 `<scenetrans>`、`<cutoff>` 和相应的连续性描述来表示。

运镜词汇、多人同时说话、画外音、跨切镜对白、画面上的文字等方面的完整规则和示例，见《视频提示词写作指南（T2VA / I2VA / FL2VA / L2VA）》。

### 5.2 全参考模式的不同之处

| 维度 | T2VA | 全参考模式 |
| --- | --- | --- |
| 主字段 | `integrated_multimodal_description` | `detailed_description` |
| 风格开场句 | 写在 `[Shot 1]` 之后 | 在 `[Shot 1]` 之前用一两句英文交代 |
| 参考信息 | 不使用全参考标签 | 在 `<Subject N>`、`<Picture N>`、`<Video N>` 和 `<Audio N>` 首次出现处，以及它们起作用的地方插入这些标签 |
| 音频关系 | 描述目标视频自身的声音 | 在对应的镜头或音频阶段引用 `<Audio N>`，并说明信号是复制的还是参考的 |

开头示例：

```text
The target video is in a cinematic, literary music-video style with soft lighting and a slightly desaturated color palette.
[Shot 1] The scene opens in a crowded urban street...
[Shot 2] At 00:09.000, the shot cuts to an extreme close-up...
```

对于生成类任务，`detailed_description` 通常为 350-500 个英文单词。对白密集的内容，优先保证完整的说话时间线都写得下，而不是机械地凑字数。视频编辑任务的描述长度随源视频的复杂程度而定，不必遵守生成类任务的字数范围。只有一个镜头，并不意味着描述就可以写短；有多个镜头时，按各镜头的信息量分配细节。

### 5.3 在镜头中使用参考标签

重要的 `<Subject N>` 第一次清楚出现时，在镜头里实际看得到的范围内，描述它被参考的特征、在画面中的位置和当下的动作。后面的镜头继续使用同一个标签，不要重新定义它代表什么。

具体的画面锚点用自然的说法来写：

```text
the shot begins from <Picture 1>
the shot's keyframe corresponds to <Picture 2>
the shot ends on <Picture 3>
```

编辑或续写原视频时，在原视频的原始状态、结构或续写关系起作用的地方，自然地引用 `<Video N>`。在音频关系生效的镜头或语义阶段里引用 `<Audio N>`。

### 5.4 说话人、音源与对白

说话人编号和 `<d>` 的基本格式沿用 T2VA。被参考的主体实际开口说话时，视觉参考标签和说话人编号都要保留：

```text
<Subject 2> (S1) turns toward the woman and says, <d>[English] Last summer, I went to my grandfather's house. He talked about you.</d>
```

`<Subject N>` 标明被参考的主体，`(Sx)` 标明实际的说话人。主体说话时写 `<Subject N> (Sx)`。同一个主体在画外说话时，保持同样的写法，并标注 `off-screen`。说话人不对应任何已定义的主体时，用一个固定的声音描述，后面跟 `(Sx)`。

如果一段话语只是直接复用的 BGM 或完整音轨里的一句，并没有哪个人、角色、旁白者或其他独立发声源实际发出它，就以 `<Audio N>` 作为听到的声音来源，不要另外编一个 `(Sx)`。如果是某个具体的人、角色、旁白者或其他独立发声源发出的声音，就给这个声源分配 `(Sx)` 并沿用下去：

```text
When <Audio 1> reaches the phrase <d>[English] I'm lonely lonely lonely lonely lonely I'm lonely</d>, <Subject 1> performs the corresponding hand gesture without becoming a separate speaker source.
```

当参考音频里的对白、旁白或歌词被直接复用，或者输入的提示词明确要求重新演绎它们时，在 `<d>` 里保留原话的确切字词和原语言。听不清的部分写 `[unclear]`，不要猜，也不要意译。标点统一成表达句子所需的基本书面标点，例如 `,`、`.`、`?` 和 `!`；去掉连续的波浪号、表情符号、项目符号，以及重复或装饰性的标点。完整的陈述句、疑问句和感叹句，在 `</d>` 之前分别以 `.`、`?` 或 `!` 结尾。

如果只参考音色、节奏、情绪或说话方式，不要把参考音频里的原对白带进目标视频。

`(Sx)` 按目标视频中实际发声事件的先后顺序一次性分配。在 `detailed_description` 中，每一次实际发声都沿用对应的编号；`subject_definitions` 里与目标说话人绑定的 `<Audio N>` 定义也沿用同一个 `(Sx)`，但绝不自行分配新编号。`retention_analysis` 里不写 `(Sx)`。只存在于直接复用的 BGM 或完整音轨中的话语用 `<Audio N>`；由具体的人、角色、旁白者或其他独立发声源实际发出的声音用 `(Sx)`。

## 6. `overall_soundscape` 与 `non_diegetic_music`

这两类声音的定义沿用《视频提示词写作指南（T2VA / I2VA / FL2VA / L2VA）》。

`overall_soundscape` 概括贯穿整段视频的环境声和物理声响。对白、歌声，以及和某个特定镜头同步的声音事件，仍然写在 `detailed_description` 里：

```text
overall_soundscape: Quiet indoor room tone and a low ventilation hum continue throughout the video.
```

`non_diegetic_music` 描述画外配乐，即角色听不到、只有观众听得到的背景音乐。有音乐时，写明它的配器、速度和力度变化：

```text
non_diegetic_music: A restrained solo-piano score at a slow tempo, with sustained low cello underneath and no swell.
```

使用参考音频时，只在与所听到的声音层相对应的段里说明复制或参考关系：环境声和音效归 `overall_soundscape`，只有观众听得到的配乐归 `non_diegetic_music`。如果同一段音频两类内容都提供，就在两个段里各自写明对应的关系：

```text
overall_soundscape: The copied ambience layer from <Audio 1> continues throughout the target video.
non_diegetic_music: <Audio 2> is directly reused as the complete audience-only score.
```

完整的对白和歌词只写在 `detailed_description` 的 `<d>` 里，不要在这两个段里重复。

## 7. 完整示例

```text
subject_definitions:
<Subject 1> is the coffee-shop environment in <Picture 1>, featuring an exposed brick wall, an orange tufted sofa with patterned pillows, a neon sign, and a wooden coffee table.
<Subject 2> is the fluffy white Samoyed in <Picture 2>, <Picture 3>, and <Picture 4>, with thick white fur, pointed ears, a dark nose, and a curved tail.
<Subject 3> is the young blonde woman in <Video 1>, with long blonde hair and a light-pink button-down shirt with rolled-up sleeves.
<Subject 4> is the young man in <Video 2>, with short wavy brown hair and a dark-grey hoodie with drawstrings.
<Audio 1> is the voice-timbre reference for <Subject 3> (S1), containing a spoken English vocal layer.

summary:
[reference generation + audio reference] The target video shows <Subject 3> eating a cookie in <Subject 1>. <Subject 4> enters with <Subject 2>, which lunges toward the cookie. The three-shot exchange uses <Audio 1> as the voice-timbre reference for <Subject 3> and ends with a canned audience laugh.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2], [Shot 3]): fully_preserved - the exposed brick wall, orange tufted sofa, patterned pillows, neon sign, and wooden coffee table are retained.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - the Samoyed's thick white fur, pointed ears, dark nose, and curved tail are retained.
<Subject 3> (appears in [Shot 1], [Shot 2], [Shot 3]): fully_preserved - the blonde woman's identity, long hair, and light-pink shirt are retained.
<Subject 4> (appears in [Shot 1], [Shot 2]): fully_preserved - the young man's short wavy brown hair and dark-grey hoodie are retained.
<Audio 1>: reference - its vocal timbre guides the dialogue delivery of <Subject 3> without copying the original signal.

detailed_description:
The target video uses a realistic multi-camera sitcom style with warm indoor lighting.
[Shot 1] A medium shot establishes <Subject 1>, the coffee shop with its exposed brick wall, orange tufted sofa, patterned pillows, neon sign, and wooden coffee table. <Subject 3> (S1), the young woman with long blonde hair and a light-pink button-down shirt with rolled-up sleeves, sits on the sofa holding a chocolate-chip cookie. From the left, <Subject 4>, the young man with short wavy brown hair and a dark-grey hoodie with drawstrings, enters holding the leash of <Subject 2>, the thick-furred white Samoyed with pointed ears, a dark nose, and a curved tail. The dog lunges toward the cookie and pulls the leash taut. <Subject 3> (S1) jerks her hand back and, using the clear youthful voice timbre referenced from <Audio 1>, exclaims with light annoyance, <d>[English] Hey! Watch your dog!</d> She closes her lips and guards the cookie while <Subject 4> pulls the dog back.
[Shot 2] At 00:03.000, the shot cuts to a close-up of <Subject 4> (S2), the young man in the dark-grey hoodie from Shot 1, sitting beside <Subject 3> on the sofa and holding <Subject 2> securely in his arms. <Subject 4> (S2) says in a casual young male voice with a playful tone and an easy conversational pace, <d>[English] He just likes cookies more than me.</d> He closes his mouth into an apologetic smile and strokes the dog's thick white fur.
[Shot 3] At 00:05.000, the shot cuts to a close-up of <Subject 3> (S1), the blonde woman in the light-pink shirt from Shot 1. Her annoyance softens as she looks toward the Samoyed. <Subject 3> (S1) replies in the same clear youthful voice referenced from <Audio 1> with an amused cadence, <d>[English] Well, he has good taste at least.</d> She smiles and raises the cookie in a small toast-like gesture. A classic canned audience laugh begins immediately after the line and continues through the final frame.

overall_soundscape:
Soft indoor coffee-shop room tone continues throughout the scene.

non_diegetic_music:
N/A
```
