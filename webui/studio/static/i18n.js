"use strict";
// Page text in Chinese and English. ?lang=zh|en in the address, or the button in the rail, picks one (remembered);
// otherwise Chinese when the browser lists any Chinese among its languages, English when it does not.
// Strings may hold {name} placeholders; a function entry gets the params object.
const I18N = {
  zh: {
    brand: "武松工坊", brandSub: "AI 创作工作台", langNow: "中", switchLangTitle: "Switch to English",
    works: "作品", create: "创作", myWorks: "我的作品", allWorks: "全部作品", allWorksArrow: "全部作品 →",
    worksRunning: "{n} 件进行中", worksCount: "{n} 件",
    machine: "本机", foldTitle: "收起 / 展开", railCollapse: "收起侧栏", railExpand: "展开侧栏", sizeL: "大图", sizeM: "中图", sizeS: "小图", sizeList: "列表", connecting: "连接中…", missingModelsTitle: "缺少的模型",
    ready: "就绪", readyQueued: "就绪 · 排队 {n} 个", comfyDown: "ComfyUI 未连接", serverDown: "服务未连接",
    expanderState: "提示词助手 {m}", notDownloaded: "（未下载）", missingShort: "缺 {n}",
    comfyLink: "ComfyUI 工作流", comfyLinkTitle: "ComfyUI 原版界面：自己搭工作流", models: "模型库",
    pickImage: "选择图片", pickHint: "或拖进来、粘贴", pickAudio: "选择音频", pickVideo: "选择视频", soundtrack: "音轨", remove: "移除",
    lyrics: "歌词", optional: "可选", guideLink: "提示词规格", lyricsPlaceholder: "已有歌词就贴在这里",
    expandSwitch: "AI 扩写提示词", expandMissing: "{m} 未下载，按原文生成",
    noComfy: "连不上 ComfyUI：{e}", missingFiles: "{model} 还缺 {n} 个模型文件（共 {size}）。", goDownload: "去下载",
    badgeExperimental: "实验", badgeMissing: "缺模型", upTo: "最高 {v}",
    sizeVideoRef: "短边 {p} · 比例随图片 · 24 fps", frameFirst: "首帧", frameLast: "尾帧",
    missingNodes: "ComfyUI 缺少节点 {nodes}，要先装 ComfyUI-MiniMax-H3-Turbo。", sizeVideo: "输出 {w} × {h} · 24 fps",
    sizeImageRef: "长边 {L} · 比例随参考图", sizeImageAuto: "长边 {L}", sizeImage: "输出 {w} × {h}",
    submitted: "已提交", resubmitted: "已重新提交",
    eta: "约 {t}", etaAhead: "排队中 · 约 {t}后开始",
    etaTitle: "写提示词约 {e}，生成约 {g}。按这台机器上最近同类作品的用时估算，换模型后的第一次会慢一些",
    etaTitleNoExpand: "生成约 {g}。按这台机器上最近同类作品的用时估算，换模型后的第一次会慢一些",
    span: s => (s < 90 ? `${Math.max(5, Math.round(s / 5) * 5)} 秒` : s < 3600 ? `${Math.round(s / 60)} 分钟` : `${Math.floor(s / 3600)} 小时 ${Math.round((s % 3600) / 60)} 分`),
    took: "用时 {t}", refImages: "{n} 张参考图", withAudio: "{n} 段音频", withVideo: "{n} 段参考视频", openFull: "看原图",
    download: "下载", prompt: "提示词", retry: "重试", cancel: "取消", delete: "删除",
    stageExpanding: "AI 正在写提示词", stageGenerating: "正在生成", stageThinking: "AI 正在构思", elapsedOf: "{a} / 约 {b}",
    emptyAll: "还没有作品", emptyFilter: "这一类还没有作品", recent: "最近的{name}作品",
    fieldPrompt: "提示词", fieldCaption: "风格描述", fieldLyrics: "歌词", fieldAspect: "画幅",
    promptTitle: "提示词", reseed: "换种子再生成", runAgain: "再生成", close: "关闭",
    modelsKicker: "模型库", modelsTitle: "所需模型", source: "下载源", stopDownload: "停止下载",
    expander: "提示词助手", modelReady: "已就绪", modelMissing: "缺少",
    noModelsDir: "未配置模型目录，不能下载", downloadMissing: "一键下载缺少的模型（{size}）", allReady: "模型都已就绪", newFrom: "做同款", fromWork: "已载入作品的参数", fromWorkMissing: "已载入作品的参数，{n} 个素材已不在", overLimit: "超过数量上限，{n} 个文件没有加入", extra_abc: "乐谱", extra_plan: "编排", inTitle: "输入参数", inModel: "模型", inText: "描述", inExpand: "AI 扩写", inOn: "开", inOff: "关", inMedia: "素材", inWhen: "时间", inExpandTook: "扩写 {t}", inGenTook: "生成 {t}", pagePrev: "上一页", pageNext: "下一页", noTurbo: "不加速", seedLabel: "种子", seedRandom: "随机", seedMeta: "种子 {s}", seedFilled: "已填入种子 {s}", downloadOne: "下载（{size}）",
    verifying: "正在校验 {f}", downloading: "正在下载 {f}", downloadDone: "下载完成", downloadStopped: "已停止",
    downloadEta: " · {speed}/s · 还要约 {eta}",
    themeAuto: "自动", themeLight: "浅色", themeDark: "深色", themeAutoTitle: "白天浅色，日落后深色",
    themeAtSet: "日落 {t} 后切深色", themeAtRise: "日出 {t} 后切浅色", themeAlwaysLight: "一直用浅色", themeAlwaysDark: "一直用深色",
    locate: "定位", locateTitle: "用浏览器定位算日落（只有 https 或本机打开时浏览器才允许）",
    useZone: "改回时区", useZoneTitle: "改回按时区推断", placeOffset: "按时区估算", placeGeo: "浏览器定位",
    locateInsecure: "http 网址下浏览器不允许定位", locateFailed: "定位失败：{e}",
    themeBtnTitle: "现在：{mode}，点一下换成{next}", themeToast: "主题：{mode}",
    seconds: v => (v >= 60 && v % 60 === 0 ? `${v / 60} 分钟` : `${v} 秒`), secondsAudio: "随音频", secondsAudioLen: "随音频 {s} 秒",
    duration: s => (s < 60 ? `${s} 秒` : `${Math.floor(s / 60)} 分 ${s % 60} 秒`),
    status: { queued: "排队中", expanding: "写提示词", generating: "生成中", done: "完成", error: "出错了", cancelled: "已取消" },
    filters: { all: "全部作品", video: "视频", image: "图片", audio: "歌曲", active: "进行中" },
    options: {
      aspect: { "9:16": "竖屏 9:16", "16:9": "横屏 16:9", "1:1": "方形 1:1", "3:4": "3:4", "4:3": "4:3", auto: "AI 决定" },
      resolution: { "1K": "1K 快速", "2K": "2K 标准", "4K": "4K 高清" },
      instrumental: { false: "有人声", true: "纯音乐" },
      turbo: { true: "开 · 6 步", false: "关 · 20 步" },
      frame: { first: "首帧", last: "尾帧" },
      genre: { auto: "AI 定", pop: "流行", ballad: "抒情", folk: "民谣", rock: "摇滚", chinese: "国风", rnb: "R&B", hiphop: "说唱",
               electronic: "电子", jazz: "爵士", lofi: "Lo-fi", anime: "动漫", children: "儿歌" },
      mood: { auto: "AI 定", happy: "欢快", warm: "温暖", sad: "伤感", epic: "热血", calm: "放松", romantic: "浪漫", energetic: "动感" },
      vocal: { auto: "AI 定", male: "男声", female: "女声", duet: "男女对唱", choir: "合唱" },
      tempo: { auto: "AI 定", slow: "慢", mid: "中", fast: "快" },
      instruments: { piano: "钢琴", acoustic_guitar: "木吉他", electric_guitar: "电吉他", strings: "弦乐", synth: "合成器", drums: "鼓",
                     bass: "贝斯", guzheng: "古筝", erhu: "二胡", dizi: "笛子", pipa: "琵琶", sax: "萨克斯", violin: "小提琴", ukulele: "尤克里里" },
    },
    errors: {
      unknown_task: "未知的类型", no_text: "请先写一句话描述你想要什么", bad_image_type: "只支持 PNG、JPG、WebP 图片",
      image_too_large: "图片太大（上限 {mb} MB）", bad_audio_type: "只支持 WAV、MP3、FLAC、M4A、OGG 音频", audio_too_large: "音频太大（上限 {mb} MB）", bad_video_type: "只支持 MP4、MOV、WebM、MKV 视频", video_too_large: "视频太大（上限 {mb} MB）", video_too_short: "参考视频至少 2 秒", bad_video: "视频读不了", bad_final: "提示词格式不对", interrupted: "服务重启，任务中断",
      missing_models: "缺少模型文件：{files}。请先在「模型库」下载。", no_output: "ComfyUI 没有返回结果文件",
      no_expansion: "扩写没有返回文字", bad_expansion: "扩写结果不是 JSON：{text}",
      no_models_dir: "没有配置模型目录（启动参数 --models-dir），不能下载", unknown_source: "未知的下载源：{source}",
      download_running: "已经有下载在进行", net_failed: "网络中断太多次：{error}", size_mismatch: "大小不对：{have} != {want}",
      sha_failed: "sha256 校验失败，已删除，请重试", missing_nodes: "ComfyUI 缺少节点：{nodes}",
    },
    tabs: {
      video: {
        name: "视频", goText: "生成视频", headline: '一句话，拍一段<span class="b">带声音</span>的短视频',
        specs: [{ k: "时长", v: "5–15 秒", main: true }, { k: "清晰度", v: "最高 1080p", maxres: true }, { k: "帧率", v: "24 fps" }, { k: "声音", v: "一起生成" }],
        label: "首帧 / 尾帧", hint: "可选", textLabel: "描述", placeholder: "例：一只橘猫在窗台上伸懒腰，窗外下着小雨",
        examples: ["一只橘猫在窗台上伸懒腰，窗外下着小雨", "夜晚的街边小吃摊，老板在铁板上翻炒鱿鱼，火光一闪", "海边的小女孩放风筝，风筝越飞越高"],
        optionNames: { seconds: "时长", aspect: "画幅", resolution: "清晰度", frame: "这张图是", turbo: "加速" },
      },
      video_ref: {
        name: "视频 · 参考", kicker: "视频", goText: "生成视频", headline: '给几张图，<span class="b">人物和场景</span>照着拍',
        specs: [{ k: "参考图", v: "最多 9 张", main: true }, { k: "时长", v: "5–15 秒" }, { k: "清晰度", v: "最高 1080p", maxres: true }, { k: "声音", v: "一起生成" }],
        label: "参考图", hint: "人物 · 场景 · 风格", textLabel: "描述", placeholder: "例：<Picture 1> 的女孩在 <Picture 2> 的咖啡馆里看书，抬头冲镜头笑",
        examples: ["<Picture 1> 的女孩在 <Picture 2> 的咖啡馆里看书，抬头冲镜头笑", "<Picture 1> 和 <Picture 2> 两个人在雨里的街口相遇"],
        optionNames: { seconds: "时长", aspect: "画幅", resolution: "清晰度", turbo: "加速" },
      },
      image: {
        name: "图片", goText: "生成图片", headline: '一句话出图，或者<span class="b">在原图上改</span>',
        specs: [{ k: "最高清晰度", v: "4K", main: true }, { k: "参考图", v: "最多 3 张" }, { k: "画幅", v: "AI 来定" }],
        label: "参考图", hint: "可选", textLabel: "描述", placeholder: "例：一张水彩风格的江南古镇海报，标题写着「烟雨」",
        examples: ["一张水彩风格的江南古镇海报，标题写着「烟雨」", "一个毛绒小狐狸玩偶的产品图，白色背景", "把图里的天空换成晚霞"],
        optionNames: { aspect: "画幅", resolution: "清晰度" },
      },
      music3: {
        name: "歌曲", goText: "生成歌曲", headline: '一句话，写成<span class="b">一首完整的歌</span>',
        specs: [{ k: "时长", v: "1–4 分钟", main: true }, { k: "歌词", v: "AI 来写" }, { k: "纯音乐", v: "可选" }],
        textLabel: "描述", placeholder: "例：一首关于下雨天想念一个人的中文抒情歌，男声，钢琴和弦乐",
        examples: ["一首关于下雨天想念一个人的中文抒情歌，男声，钢琴和弦乐", "轻快的夏日海边流行歌，女声", "适合学习时听的 lo-fi 纯音乐"],
        optionNames: { seconds: "时长", instrumental: "类型", genre: "曲风", mood: "情绪", vocal: "人声", tempo: "速度", instruments: "乐器" },
      },
      ace: {
        name: "歌曲 · ACE", kicker: "歌曲", goText: "生成歌曲", headline: '一句话写歌，<span class="b">换一个模型</span>试试',
        specs: [{ k: "时长", v: "30 秒–3 分钟", main: true }, { k: "歌词", v: "AI 来写" }, { k: "纯音乐", v: "可选" }],
        textLabel: "描述", placeholder: "例：一首节奏明快的日系动画片头曲，女声",
        examples: ["一首节奏明快的日系动画片头曲，女声", "温柔的木吉他民谣，讲小城的黄昏"],
        optionNames: { seconds: "时长", instrumental: "类型", genre: "曲风", mood: "情绪", vocal: "人声", tempo: "速度", instruments: "乐器" },
      },
    },
  },
  en: {
    brand: "Wusong Studio", brandSub: "AI creative studio", langNow: "EN", switchLangTitle: "切换到中文",
    works: "Works", create: "Create", myWorks: "My works", allWorks: "All works", allWorksArrow: "All works →",
    worksRunning: "{n} in progress", worksCount: p => `${p.n} item${p.n === 1 ? "" : "s"}`,
    machine: "Machine", foldTitle: "Collapse / expand", railCollapse: "Collapse sidebar", railExpand: "Expand sidebar", sizeL: "Large", sizeM: "Medium", sizeS: "Small", sizeList: "List", connecting: "Connecting…", missingModelsTitle: "Missing models",
    ready: "Ready", readyQueued: "Ready · {n} queued", comfyDown: "ComfyUI not connected", serverDown: "Studio server not reachable",
    expanderState: "Prompt assistant {m}", notDownloaded: " (not downloaded)", missingShort: "{n} missing",
    comfyLink: "ComfyUI workflows", comfyLinkTitle: "ComfyUI's own interface: build your own workflows", models: "Models",
    pickImage: "Choose image", pickHint: "or drop or paste", pickAudio: "Choose audio", pickVideo: "Choose video", soundtrack: "Soundtrack", remove: "Remove",
    lyrics: "Lyrics", optional: "Optional", guideLink: "Prompt guide", lyricsPlaceholder: "Paste your lyrics here",
    expandSwitch: "AI prompt expansion", expandMissing: "{m} is not downloaded; your text is used as is",
    noComfy: "Can't reach ComfyUI: {e}", missingFiles: p => `${p.model} is missing ${p.n} model file${p.n === 1 ? "" : "s"} (${p.size}). `,
    goDownload: "Download", badgeExperimental: "Beta", badgeMissing: "Missing", upTo: "up to {v}",
    sizeVideoRef: "Short side {p} · shape follows the image · 24 fps", frameFirst: "First", frameLast: "Last",
    missingNodes: "ComfyUI lacks the nodes {nodes}; install ComfyUI-MiniMax-H3-Turbo first.", sizeVideo: "Output {w} × {h} · 24 fps",
    sizeImageRef: "Long side {L} · shape follows the reference", sizeImageAuto: "Long side {L}", sizeImage: "Output {w} × {h}",
    submitted: "Submitted", resubmitted: "Submitted again",
    eta: "about {t}", etaAhead: "Queued · starts in about {t}",
    etaTitle: "Prompt about {e}, generation about {g}. From recent jobs like this on this machine; the first one after a model change is slower",
    etaTitleNoExpand: "Generation about {g}. From recent jobs like this on this machine; the first one after a model change is slower",
    span: s => (s < 90 ? `${Math.max(5, Math.round(s / 5) * 5)} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`),
    took: "took {t}", refImages: p => `${p.n} reference${p.n === 1 ? "" : "s"}`, withAudio: p => `${p.n} audio`, withVideo: p => `${p.n} reference video${p.n === 1 ? "" : "s"}`, openFull: "Open full size",
    download: "Download", prompt: "Prompt", retry: "Retry", cancel: "Cancel", delete: "Delete",
    stageExpanding: "AI is writing the prompt", stageGenerating: "Generating", stageThinking: "AI is thinking", elapsedOf: "{a} / ~{b}",
    emptyAll: "No works yet", emptyFilter: "Nothing here yet", recent: "Recent · {name}",
    fieldPrompt: "Prompt", fieldCaption: "Style", fieldLyrics: "Lyrics", fieldAspect: "Aspect",
    promptTitle: "Prompt", reseed: "New seed", runAgain: "Run again", close: "Close",
    modelsKicker: "Models", modelsTitle: "Required models", source: "Source", stopDownload: "Stop",
    expander: "Prompt assistant", modelReady: "Ready", modelMissing: "Missing",
    noModelsDir: "No models directory set; downloads are off", downloadMissing: "Download missing models ({size})", allReady: "All models ready", newFrom: "Make similar", fromWork: "Loaded the work's settings", extra_abc: "Score", extra_plan: "Plan", overLimit: p => `Over the limit: ${p.n} file${p.n === 1 ? "" : "s"} left out`, fromWorkMissing: p => `Loaded the work's settings; ${p.n} upload${p.n === 1 ? " is" : "s are"} gone`, inTitle: "Inputs", inModel: "Model", inText: "Description", inExpand: "AI expansion", inOn: "On", inOff: "Off", inMedia: "Uploads", inWhen: "When", inExpandTook: "expansion {t}", inGenTook: "generation {t}", pagePrev: "Previous page", pageNext: "Next page", noTurbo: "no speed-up", seedLabel: "Seed", seedRandom: "Random", seedMeta: "seed {s}", seedFilled: "Seed {s} filled in", downloadOne: "Download ({size})",
    verifying: "Verifying {f}", downloading: "Downloading {f}", downloadDone: "Download finished", downloadStopped: "Stopped",
    downloadEta: " · {speed}/s · about {eta} left",
    themeAuto: "Auto", themeLight: "Light", themeDark: "Dark", themeAutoTitle: "Light by day, dark after sunset",
    themeAtSet: "dark at sunset, {t}", themeAtRise: "light at sunrise, {t}", themeAlwaysLight: "Always light", themeAlwaysDark: "Always dark",
    locate: "Locate", locateTitle: "Use the browser's location for sunset times (browsers allow it only on https or localhost)",
    useZone: "Use time zone", useZoneTitle: "Go back to the time zone's city", placeOffset: "From the time zone", placeGeo: "Browser location",
    locateInsecure: "Browsers don't allow location on plain http", locateFailed: "Location failed: {e}",
    themeBtnTitle: "Now: {mode}. Click for {next}", themeToast: "Theme: {mode}",
    seconds: v => (v >= 60 && v % 60 === 0 ? `${v / 60} min` : `${v} s`), secondsAudio: "Match audio", secondsAudioLen: "audio length, {s} s",
    duration: s => (s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`),
    status: { queued: "Queued", expanding: "Writing prompt", generating: "Generating", done: "Done", error: "Failed", cancelled: "Cancelled" },
    filters: { all: "All works", video: "Video", image: "Images", audio: "Songs", active: "In progress" },
    options: {
      aspect: { "9:16": "Portrait 9:16", "16:9": "Landscape 16:9", "1:1": "Square 1:1", "3:4": "3:4", "4:3": "4:3", auto: "AI decides" },
      resolution: { "1K": "1K fast", "2K": "2K standard", "4K": "4K high" },
      instrumental: { false: "Vocals", true: "Instrumental" },
      turbo: { true: "On · 6 steps", false: "Off · 20 steps" },
      frame: { first: "First frame", last: "Last frame" },
      genre: { auto: "AI picks", pop: "Pop", ballad: "Ballad", folk: "Folk", rock: "Rock", chinese: "Guofeng", rnb: "R&B", hiphop: "Hip-hop",
               electronic: "Electronic", jazz: "Jazz", lofi: "Lo-fi", anime: "Anime", children: "Kids" },
      mood: { auto: "AI picks", happy: "Happy", warm: "Warm", sad: "Sad", epic: "Epic", calm: "Calm", romantic: "Romantic", energetic: "Energetic" },
      vocal: { auto: "AI picks", male: "Male", female: "Female", duet: "Duet", choir: "Choir" },
      tempo: { auto: "AI picks", slow: "Slow", mid: "Medium", fast: "Fast" },
      instruments: { piano: "Piano", acoustic_guitar: "Acoustic guitar", electric_guitar: "Electric guitar", strings: "Strings", synth: "Synth",
                     drums: "Drums", bass: "Bass", guzheng: "Guzheng", erhu: "Erhu", dizi: "Dizi", pipa: "Pipa", sax: "Sax", violin: "Violin", ukulele: "Ukulele" },
    },
    errors: {
      unknown_task: "Unknown type", no_text: "Write a sentence about what you want first", bad_image_type: "Only PNG, JPG and WebP images",
      image_too_large: "Image too large (limit {mb} MB)", bad_audio_type: "Only WAV, MP3, FLAC, M4A and OGG audio", audio_too_large: "Audio too large (limit {mb} MB)", bad_video_type: "Only MP4, MOV, WebM and MKV video", video_too_large: "Video too large (limit {mb} MB)", video_too_short: "A reference video needs at least 2 seconds", bad_video: "The video cannot be read", bad_final: "The prompt is malformed", interrupted: "Interrupted by a server restart",
      missing_models: "Missing model files: {files}. Download them in Models first.", no_output: "ComfyUI returned no file",
      no_expansion: "The prompt assistant returned no text", bad_expansion: "The prompt assistant's answer is not JSON: {text}",
      no_models_dir: "No models directory set (--models-dir); downloads are off", unknown_source: "Unknown download source: {source}",
      download_running: "A download is already running", net_failed: "Too many network interruptions: {error}",
      size_mismatch: "Wrong size: {have} != {want}", sha_failed: "sha256 check failed; the file was deleted, try again",
      missing_nodes: "ComfyUI lacks the nodes: {nodes}",
    },
    tabs: {
      video: {
        name: "Video", goText: "Make video", headline: 'One sentence, a short video <span class="b">with sound</span>',
        specs: [{ k: "Length", v: "5–15 s", main: true }, { k: "Resolution", v: "up to 1080p", maxres: true }, { k: "Frame rate", v: "24 fps" }, { k: "Sound", v: "made with it" }],
        label: "First / last frame", hint: "Optional", textLabel: "Description", placeholder: "e.g. An orange cat stretches on a windowsill while it rains outside",
        examples: ["An orange cat stretches on a windowsill while it rains outside", "A night street-food stall, the cook tosses squid on a hot plate and flames flare up", "A little girl flies a kite on the beach and it climbs higher and higher"],
        optionNames: { seconds: "Length", aspect: "Aspect", resolution: "Resolution", frame: "This image is", turbo: "Speed-up" },
      },
      video_ref: {
        name: "Video · Reference", kicker: "Video", goText: "Make video", headline: 'A few pictures, and the video <span class="b">keeps who and where</span>',
        specs: [{ k: "References", v: "up to 9", main: true }, { k: "Length", v: "5–15 s" }, { k: "Resolution", v: "up to 1080p", maxres: true }, { k: "Sound", v: "made with it" }],
        label: "Reference images", hint: "People · places · style", textLabel: "Description", placeholder: "e.g. The girl in <Picture 1> reads in the café from <Picture 2>, then looks up and smiles",
        examples: ["The girl in <Picture 1> reads in the café from <Picture 2>, then looks up and smiles", "<Picture 1> and <Picture 2> meet at a street corner in the rain"],
        optionNames: { seconds: "Length", aspect: "Aspect", resolution: "Resolution", turbo: "Speed-up" },
      },
      image: {
        name: "Image", goText: "Make image", headline: 'One sentence makes a picture, or <span class="b">edits yours</span>',
        specs: [{ k: "Up to", v: "4K", main: true }, { k: "References", v: "up to 3" }, { k: "Aspect", v: "AI picks" }],
        label: "Reference images", hint: "Optional", textLabel: "Description", placeholder: "e.g. A watercolour poster of an old water town, titled “Misty Rain”",
        examples: ["A watercolour poster of an old water town, titled “Misty Rain”", "A product shot of a plush fox toy on a white background", "Replace the sky in the picture with a sunset glow"],
        optionNames: { aspect: "Aspect", resolution: "Resolution" },
      },
      music3: {
        name: "Song", goText: "Make song", headline: 'One sentence becomes <span class="b">a whole song</span>',
        specs: [{ k: "Length", v: "1–4 min", main: true }, { k: "Lyrics", v: "by AI" }, { k: "Instrumental", v: "optional" }],
        textLabel: "Description", placeholder: "e.g. A ballad about missing someone on a rainy day, male voice, piano and strings",
        examples: ["A ballad about missing someone on a rainy day, male voice, piano and strings", "A breezy summer beach pop song, female voice", "Lo-fi instrumental for studying"],
        optionNames: { seconds: "Length", instrumental: "Type", genre: "Genre", mood: "Mood", vocal: "Voice", tempo: "Tempo", instruments: "Instruments" },
      },
      ace: {
        name: "Song · ACE", kicker: "Song", goText: "Make song", headline: 'Write a song with <span class="b">another model</span>',
        specs: [{ k: "Length", v: "30 s–3 min", main: true }, { k: "Lyrics", v: "by AI" }, { k: "Instrumental", v: "optional" }],
        textLabel: "Description", placeholder: "e.g. An upbeat anime opening theme, female voice",
        examples: ["An upbeat anime opening theme, female voice", "A gentle acoustic folk song about dusk in a small town"],
        optionNames: { seconds: "Length", instrumental: "Type", genre: "Genre", mood: "Mood", vocal: "Voice", tempo: "Tempo", instruments: "Instruments" },
      },
    },
  },
};

let LANG = (() => {
  const asked = new URLSearchParams(location.search).get("lang");
  if (asked in I18N) { try { localStorage.setItem("studio-lang", asked); } catch { /* private mode */ } return asked; }
  try { const saved = localStorage.getItem("studio-lang"); if (saved in I18N) return saved; } catch { /* private mode */ }
  const langs = navigator.languages && navigator.languages.length ? navigator.languages : [navigator.language || ""];
  return langs.some(l => /^zh\b/i.test(l)) ? "zh" : "en";
})();

function t(key, params = {}) {
  const v = I18N[LANG][key] ?? I18N.zh[key] ?? key;
  if (typeof v === "function") return v(params);
  return typeof v === "string" ? v.replace(/\{(\w+)\}/g, (m, k) => (k in params ? params[k] : m)) : v;
}

// A server message: its code picks the text in the page's language; unknown codes fall back to the server's text.
function tError(code, params, fallback) {
  const m = code && I18N[LANG].errors[code];
  if (!m) return fallback || code || "";
  return m.replace(/\{(\w+)\}/g, (s, k) => (params && k in params ? (Array.isArray(params[k]) ? params[k].join(LANG === "zh" ? "、" : ", ") : params[k]) : s));
}

function setLang(lang) {
  LANG = lang;
  try { localStorage.setItem("studio-lang", lang); } catch { /* private mode */ }
}
