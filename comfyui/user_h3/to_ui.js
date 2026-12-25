// Convert user/h3/api/*.api.json into laid-out UI workflows in the ComfyUI
// workflow library (user/default/workflows). Run in the ComfyUI page console
// (or via the browser pane's JS tool) after copying the API files to
// user/default/h3_api/.
const WORKFLOWS = {
  motion_transfer: {
    title: "H3 ④ 动作迁移",
    note: "【动作迁移】把舞蹈视频的动作迁移到你图片里的人身上，背景保持图片里的。\n\n要改的只有：\n1. Reference image：你的人物图（全身、带背景）\n2. Source video：要模仿的舞蹈视频（自动取前 5 秒、24fps）\n3. Reference to Video 里的提示词（<Picture 1> 指你的图）\n输出比例跟随参考图（约 48 万像素，竖图 480×864、横图 864×480），舞蹈视频会居中裁成同样比例\n\n人只占画面上半身时，把 Align skeleton 的 anchor 改成 head。\n一次约 12–15 分钟。音轨用原舞蹈视频的。",
  },
  outfit_swap: {
    title: "H3 ① 换装",
    note: "【换装】只重画衣服区域，人脸、动作、背景都保留原视频。\n\n输出比例跟随原视频（约 48 万像素：竖屏 480×864、横屏 864×480），不裁剪。遮罩外的画面（脸、背景等）逐帧保持原视频。\n\n要改的只有：\n1. Source video：原视频\n2. New outfit：新衣服图片（平铺图或模特图都行）\n3. SAM3 prompt：原视频里要换掉的衣服，用英文写，如 dress / shirt / jacket, pants\n4. 提示词里写清新衣服的颜色、花纹、款式（只给图片时颜色和花纹经常丢，实测会变成白裙子）\n\n新衣服比原衣服更宽大时，把 Grow mask 调大（12 → 24）。一次约 15 分钟。\n\n【长视频】每次运行处理原视频的下一段约 5 秒：第一次运行做 0–5 秒，再点运行做下一段……直到提示「all segments are done」。每段开头会接上一段的结尾，衣服/头发保持连贯。每次运行后 output/video/ 里都会出一个「到目前为止的完整视频」（用 h3-x264 参数），最后一次的就是完整成片。\n分段存在 output/segments/<视频名>_<task>_seg_*；想对同一个视频重新做一遍，把 Source video 节点的 task 改个名字（如 outfit2），或删掉对应的分段文件。",
  },
  head_swap: {
    title: "H3 ② 换头",
    note: "【换头】只重画头部和头发，身体、衣服、背景都保留原视频。\n\n输出比例跟随原视频（约 48 万像素：竖屏 480×864、横屏 864×480），不裁剪。遮罩外的画面（脸、背景等）逐帧保持原视频。\n\n要改的只有：\n1. Source video：原视频\n2. New head：新人物的正脸照（清晰、光线均匀最好）\n3. 提示词里描述新发型、发色、肤色\n\n人要离镜头近一些（半身以内）：全身远景里头太小（480p 下约 60 像素），模型画不出脸，会变成一块肉色。\n新发型比原来大很多时，把 Head mask to padded box 的 padding 调大。只用于你本人、你有授权的人或虚构人物。一次约 15 分钟。\n\n【长视频】每次运行处理原视频的下一段约 5 秒：第一次运行做 0–5 秒，再点运行做下一段……直到提示「all segments are done」。每段开头会接上一段的结尾，衣服/头发保持连贯。每次运行后 output/video/ 里都会出一个「到目前为止的完整视频」（用 h3-x264 参数），最后一次的就是完整成片。\n分段存在 output/segments/<视频名>_<task>_seg_*；想对同一个视频重新做一遍，把 Source video 节点的 task 改个名字（如 outfit2），或删掉对应的分段文件。",
  },
  background_swap: {
    title: "H3 ③ 换背景",
    note: "【换背景】保留原视频里的人物和动作，只重画背景。\n\n输出比例跟随原视频（约 48 万像素：竖屏 480×864、横屏 864×480），不裁剪。遮罩外的画面（脸、背景等）逐帧保持原视频。\n\n要改的只有：\n1. Source video：原视频\n2. New background：新场景图片\n3. 提示词\n\n镜头运动会跟着原视频；新背景图最好和原视频机位、光线方向接近。一次约 12 分钟。\n\n【长视频】每次运行处理原视频的下一段约 5 秒：第一次运行做 0–5 秒，再点运行做下一段……直到提示「all segments are done」。每段开头会接上一段的结尾，衣服/头发保持连贯。每次运行后 output/video/ 里都会出一个「到目前为止的完整视频」（用 h3-x264 参数），最后一次的就是完整成片。\n分段存在 output/segments/<视频名>_<task>_seg_*；想对同一个视频重新做一遍，把 Source video 节点的 task 改个名字（如 outfit2），或删掉对应的分段文件。",
  },
  outfit_swap_qi: {
    title: "图片 ① 换装（Qwen）",
    columns: "qi",
    note: "【换装 · 图片 · Qwen-Image 2.1】把 <image1> 里人物的衣服换成 <image2> 的衣服。输出 PNG，在 output/image/ 里，单张约 2–2.5 分钟。\n\n要改的只有：\n1. Source image：原图\n2. New outfit：新衣服图片\n3. Edit instruction 里的提示词：写清换哪件、新衣服的样子",
  },
  head_swap_qi: {
    title: "图片 ② 换头（Qwen）",
    columns: "qi",
    note: "【换头 · 图片 · Qwen-Image 2.1】把 <image1> 里人物的脸和发型换成 <image2> 里的人。输出 PNG，在 output/image/ 里，单张约 2–2.5 分钟。\n\n要改的只有：\n1. Source image：原图\n2. New head：新人物的正脸照\n3. Edit instruction 里的提示词\n\n只用于你本人、你有授权的人或虚构人物。",
  },
  background_swap_qi: {
    title: "图片 ③ 换背景（Qwen）",
    columns: "qi",
    note: "【换背景 · 图片 · Qwen-Image 2.1】把 <image1> 里的人放进 <image2> 的场景。输出 PNG，在 output/image/ 里，单张约 2–2.5 分钟。\n\n要改的只有：\n1. Source image：原图\n2. New background：新场景图片\n3. Edit instruction 里的提示词",
  },
  character_swap: {
    title: "H3 ⑤ 换人（整个人换成新角色）",
    note: "【换人】把原视频里的人整个换成你图片里的角色（脸、发型、衣服、身材都按角色图），动作、表情、口型、镜头和背景保留原视频。用的是社区的 Character Swap LoRA v1.5（akatz-ai），比遮罩换头更自然，不会出现“帽子”。\n\n要改的只有：\n1. Source video：原视频\n2. New character：新角色图（最好是全身或半身、正面清晰）\n3. 提示词一般不用改\n\n输出比例跟随原视频，声音用原视频的。8 步采样，很慢：每 5 秒约 45 分钟。只用于你本人、你有授权的人或虚构角色。\n\n【长视频】每次运行处理下一段约 5 秒，再点运行接着做下一段，直到提示「all segments are done」；每段开头接上一段的结尾。每次运行后 output/video/ 里都会出一个到目前为止的完整视频（h3-x264 参数）。重做同一个视频时把 task 改个名字。",
  },
  drama_first_shot: {
    title: "短剧 ① 第一镜",
    columns: "drama",
    note: "【短剧 · 第一镜】按提示词生成 5 秒带声音的竖屏镜头（480×864）。\n\n要改的：\n1. Character 1：主角形象图（可以再加 Character 2…，提示词里用 <Picture 1>、<Picture 2> 指代）\n2. 提示词：按官方格式分段写。画面写在 detailed_description（可用 [0s-2s] 时间标签），台词按官方格式写在画面描述里：<Subject 1> (S1) says: <d>[Chinese] 台词</d>。不要用英文双引号（引号里的字会被画成字幕）；overall_soundscape 只写环境声\n3. Save shot 的文件名前缀 drama/ep01_shot：ep01 就是这一集的名字，新的一集改成 ep02 等\n\n镜头存在 output/drama/。接着用「短剧 ② 接下一镜」往下拍，最后「短剧 ③ 拼接成片」。",
  },
  drama_next_shot: {
    title: "短剧 ② 接下一镜",
    columns: "drama",
    note: "【短剧 · 接下一镜】自动接这一集最新的一镜继续拍 5 秒，不用选文件：上一镜最后 22 帧画面和声音作为开头，生成后自动剪掉重叠并校正颜色漂移；第一镜的声音作为音色参考，人声前后一致。\n\n用法：改提示词 → 运行；再改提示词 → 再运行……每次都会接在最新一镜后面。\n\n要改的：\n1. 两个 H3 Episode Shot 节点的 episode：和第一镜同一集（默认 ep01）\n2. Character 1：和第一镜同一张角色图\n3. 提示词：写这一镜的画面和台词（台词用 <d>[Chinese] …</d> 写在画面描述里，不要用双引号）\n\n某一镜不满意：删掉 output/drama 里那一镜的文件再运行即可重拍。连续接 4–5 镜以上可能慢慢走样，换场景时用「短剧 ① 第一镜」重新起一镜（硬切）。",
  },
  drama_assemble: {
    title: "短剧 ③ 拼接成片",
    columns: "drama",
    note: "【短剧 · 拼接成片】把 output/drama/ 里这一集（默认 ep01）的所有镜头按顺序接起来，用你的 h3-x264 输出参数编码成一个视频，存到 output/video/。\n\n要改的只有 episode。",
  },
};

const DRAMA_COLUMNS = [
  ["1 输入（角色 / 声音 / 上一镜）", ["LoadImage", "LoadAudio", "Previous shot (latest of the episode)", "First shot (voice reference)", "GetImageSize", "Previous shot: last frames",
    "Previous shot: last audio", "All shots of the episode"]],
  ["2 模型（一般不用动）", ["UnetLoaderGGUF", "LoraLoaderModelOnly", "CLIPLoaderGGUF", "VAELoader"]],
  ["3 提示词 / 条件", ["MiniMaxH3ReferenceToVideo", "MiniMaxH3AddGuide", "H3FreeMemory"]],
  ["4 采样", ["RandomNoise", "KSamplerSelect", "BasicScheduler", "BasicGuider", "SamplerCustomAdvanced"]],
  ["5 输出", ["VAEDecode", "VAEDecodeAudio", "H3MatchOverlap", "Cut overlap audio", "VHS_VideoCombine"]],
];

const QI_NOTE_TAIL = "\n\n提示词里用 <image1> 指要改的图，<image2> 指参考图。写清楚要改什么、哪些保持不变。\n输出比例跟随 <image1>，约 100 万像素；想要更大，把 Edit instruction 的 resolution 调到 1536 或 2048（更慢、更吃显存）。\n换 seed 可以得到不同结果。";
const QI_COLUMNS = [
  ["1 输入（图片 + 指令）", ["LoadImage", "TextEncodeQwenImage21"]],
  ["2 模型（一般不用动）", ["UNETLoader", "LoraLoaderModelOnly", "CLIPLoader", "SelectCLIPDevice", "H3FreeMemoryForCLIP", "VAELoader"]],
  ["3 采样", ["RandomNoise", "KSamplerSelect", "ManualSigmas", "CFGGuider", "SamplerCustomAdvanced"]],
  ["4 输出", ["VAEDecode", "SaveImage"]],
];

const COLUMNS = [
  ["1 输入", ["H3SourceSegment", "LoadImage", "H3LoadVideo", "ImageScale", "ImageScaleToTotalPixels", "GetImageSize"]],
  ["2 预处理（骨架 / 遮罩）", ["ResizeImageMaskNode", "UNETLoader", "RTDETR_detect", "CheckpointLoaderSimple", "SDPoseKeypointExtractor",
    "SDPoseDrawKeypoints", "H3PoseAlign", "CLIPTextEncode", "SAM3_Detect", "GrowMask", "InvertMask", "H3MaskBox"]],
  ["3 模型（一般不用动）", ["UnetLoaderGGUF", "LoraLoaderModelOnly", "CLIPLoaderGGUF", "VAELoader", "ModelPatchLoader"]],
  ["4 条件（提示词在这里）", ["MiniMaxH3SigmaShift", "MiniMaxH3ReferenceToVideo", "H3SegmentGuide", "MiniMaxH3AddGuide", "MiniMaxH3FunControlNetApply", "H3FreeMemory"]],
  ["5 采样", ["RandomNoise", "KSamplerSelect", "BasicScheduler", "BasicGuider", "SamplerCustomAdvanced"]],
  ["6 输出", ["VAEDecode", "VAEDecodeAudio", "VHS_VideoCombine", "ImageFromBatch", "MaskToImage", "ImageBlur", "ImageToMask", "ImageCompositeMasked", "Drop the overlap", "Drop the overlap (audio)", "H3ConcatClips", "SaveImage"]],
];
const COLORS = ["#3f789e", "#8a6a3a", "#555555", "#3f6e45", "#6a4a7a", "#7a3f3f"];

async function layoutOne(key) {
  const { title, note: baseNote, columns } = WORKFLOWS[key];
  const note = columns === "qi" ? baseNote + QI_NOTE_TAIL : baseNote;
  const api = await (await fetch(`/api/userdata/${encodeURIComponent(`h3_api/${key}.api.json`)}`, { cache: "no-store" })).json();
  await app.loadApiJson(api, `${title}.json`);
  await new Promise(r => setTimeout(r, 800));
  const g = app.graph;
  for (const grp of [...(g._groups || [])]) g.remove(grp);

  const GAP = 40, TOP = 330, PAD = 30;
  let x = 40;
  // Column entries match a node's type or, for nodes that play different roles, its title.
  const slot = (n, types) => types.includes(n.title) ? n.title : n.type;
  ({ qi: QI_COLUMNS, drama: DRAMA_COLUMNS }[columns] || COLUMNS).forEach(([label, types], ci) => {
    const nodes = g._nodes.filter(n => types.includes(slot(n, types)))
      .sort((a, b) => types.indexOf(slot(a, types)) - types.indexOf(slot(b, types)) || a.id - b.id);
    if (!nodes.length) return;
    // Media nodes grow once their preview loads; reserve that height now.
    for (const n of nodes) if (["LoadImage", "H3LoadVideo"].includes(n.type))
      n.size = [Math.max(n.size[0], 320), Math.max(n.size[1], 460)];
    const width = Math.max(...nodes.map(n => n.size[0]));
    let y = TOP;
    for (const n of nodes) { n.pos = [x, y]; y += n.size[1] + GAP + 30; }
    const grp = new LiteGraph.LGraphGroup(label);
    grp.pos = [x - PAD, TOP - 70]; grp.size = [width + 2 * PAD, y - TOP + 50];
    grp.color = COLORS[ci];
    g.add(grp);
    x += width + 2 * PAD + 60;
  });

  const n = LiteGraph.createNode("Note");
  n.title = `使用说明 · ${title}`;
  n.widgets[0].value = note;
  n.pos = [40, 20]; n.size = [760, 230];
  g.add(n);

  g.setDirtyCanvas(true, true);
  const wf = g.serialize();
  const res = await fetch(`/api/userdata/${encodeURIComponent(`workflows/${title}.json`)}?overwrite=true`,
    { method: "POST", body: JSON.stringify(wf) });
  return `${key}: ${wf.nodes.length} nodes, save ${res.status}`;
}

const results = [];
for (const key of Object.keys(WORKFLOWS)) results.push(await layoutOne(key));
results;
