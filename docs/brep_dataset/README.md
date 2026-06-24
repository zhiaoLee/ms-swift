# B-Rep 三模态训练数据集组织指南

> 配套主文档：[`../brep_encoder_integration.md`](../brep_encoder_integration.md)（第 8 章「数据构造详解」）。
> 本目录提供两个阶段的**可直接使用的示例数据**与**数据集组织规范**，教你如何把工业零件的「图纸 + B-Rep + 文本」组织成 ms-swift 能加载的训练数据。

本目录文件：

```
docs/brep_dataset/
├── README.md                              ← 本文件：数据集组织规范
├── stage2_projector_align.example.jsonl   ← 阶段二示例（3 条，brep + 文本）
└── stage3_trimodal_sft.example.jsonl      ← 阶段三示例（2 条，图纸 + brep + 文本）
```

---

## 1. 两个阶段的数据差异（先理解再动手）

| 维度 | 阶段二：Projector 对齐 | 阶段三：三模态对齐（指令微调） |
|------|----------------------|------------------------------|
| 训练目标 | 让 `brep_projector` 学会把 UV-Net 几何特征"翻译"进 LLM 语义空间 | 让模型读懂「图纸 + B-Rep + 指令」并作答 |
| 输入模态 | **仅 B-Rep + 文本**（不需要图纸） | **图纸 + B-Rep + 文本**三模态 |
| 可训练参数 | 仅 `brep_projector` | `brep_projector` + LLM(LoRA) |
| 数据形态 | brep ↔ 几何描述 配对 | 图纸 + brep + 多类型指令问答 |
| 问题（user） | 固定通用提示即可 | 多任务、多样化指令 |
| 答案（assistant） | 准确的几何描述（多样化重点在此） | 有工程深度的多任务回答 |
| 建议规模 | 5,000 – 50,000 对 | 2,000 – 20,000 条（+ 防遗忘混合数据） |

**为什么阶段二不放图纸？** 阶段二只是给 LLM "接上 B-Rep 这根线"，让它认得几何 token。此时引入图纸会让训练目标变复杂、收敛变慢。图纸要到阶段三才加入。

---

## 2. ⚠️ 前置依赖：数据能被加载的前提（必读）

`<brep>` 是 ms-swift 原本不认识的新媒体类型。**在跑训练前，必须先完成主文档第 7 章的框架改造**，否则数据加载即报错。涉及三个文件：

| 文件 | 改动 | 作用 | 出处 |
|------|------|------|------|
| `swift/template/template_inputs.py` | `StdTemplateInputs` 加 `breps` 字段；`remove_messages_media` 的 `res` 加 `'breps': []` | 让框架能从消息里抽出 brep 路径 | 主文档 7.4 |
| `swift/template/base.py` | `special_tokens`（约 line 56）加 `'<brep>'`；`_add_default_tags`（约 line 1052）的媒体循环加 `'brep'` | 让 `<brep>` 标签被识别并触发 `replace_tag` | **本文补充** |
| `swift/dataset/preprocessor/core.py` | `_pair_keys`（line 24）加 `'breps'`；`_cast_mm_data` 增加对 `breps` 的 `str→[str]` 归一 | 让顶层 `breps` 列不被数据集预处理丢弃 | **本文补充** |

> 这三处是「让 brep 成为一等公民媒体类型」的最小框架改动。前两处主文档已覆盖大部分，`base.py` 的 `special_tokens` 与 `core.py` 的 `_pair_keys` 是容易遗漏的点——**强烈建议把这两条补进主文档第 7.4 节**。

`core.py` 的两处改动示意：

```python
# swift/dataset/preprocessor/core.py
_pair_keys = ['messages', 'images', 'videos', 'audios', 'breps', 'tools', 'objects']  # 加 'breps'

@staticmethod
def _cast_mm_data(row: Dict[str, Any]) -> None:
    ...
    for key in ['videos', 'audios', 'breps']:   # 把 breps 一起归一为 list
        mm_data = row.get(key)
        if mm_data is None:
            continue
        elif isinstance(mm_data, str):
            row[key] = [mm_data]
```

---

## 3. 数据格式总则（采用 ms-swift 主流风格）

每条样本是一行 JSON（JSONL 格式），核心是 `messages` + 顶层媒体列（`images` / `breps`）：

```json
{
  "messages": [
    {"role": "user", "content": "<image><brep>你的指令文本"},
    {"role": "assistant", "content": "模型应当输出的回答"}
  ],
  "images": ["图纸图片路径.png"],
  "breps": ["三维模型路径.step"]
}
```

**三条铁律：**

1. **`content` 始终是字符串**，媒体只用 `<image>` / `<brep>` 占位标签表示"插入位置"，真实文件路径放在顶层的 `images` / `breps` 列表里。
   > 这是 ms-swift 训练数据的主流写法，好处是 `content` 列类型恒定为 string，HuggingFace datasets 加载本地 JSONL 时 schema 稳定，不会因 content 多态报错。

2. **标签顺序 = 列表顺序**。`content` 里 `<image>` 出现的先后，对应 `images` 列表的下标；`<brep>` 同理对应 `breps` 列表。多图/多 brep 时尤其要对齐。

3. **标签数量 = 文件数量**。有几个 `<brep>` 就要在 `breps` 里放几个路径（反之亦然）。数量不匹配会触发框架告警或报错。

> 路径推荐用**绝对路径**；用相对路径时，是相对于训练启动时的工作目录。

---

## 4. 阶段二数据格式：Projector 对齐

**形态**：每条 = 1 个 B-Rep 文件 + 1 段几何描述。无图纸。

参见 [`stage2_projector_align.example.jsonl`](./stage2_projector_align.example.jsonl)，逐字段拆解第 1 条：

```json
{
  "messages": [
    {"role": "user", "content": "<brep>请描述该零件的几何组成。"},
    {"role": "assistant", "content": "该零件为典型的阶梯轴类回转体，由 14 个面围合而成：包含 6 个圆柱面、4 个平面和 4 个圆锥面。整体包络尺寸约为 60mm × 60mm × 120mm……"}
  ],
  "breps": ["data/breps/part_00042.step"]
}
```

| 字段 | 含义 | 要点 |
|------|------|------|
| `content`（user） | `<brep>` + 提问 | 提问用**固定通用提示**即可，如"描述几何组成""列出各类型面数量" |
| `content`（assistant） | 几何描述答案 | **质量核心**。需准确反映 B-Rep 的真实几何：面总数、各类型面数量、包围盒尺寸、关键特征 |
| `breps` | STEP 文件路径列表 | 与 `<brep>` 标签一一对应 |

**答案怎么来？** 不要手写。用 OpenCASCADE 从 STEP 程序化提取几何元数据（面类型统计、包围盒、体积、面级参数），再用模板或 LLM 生成自然语言描述。完整管线见主文档 8.2 节（`extract_metadata.py` + 模板/LLM 扩写）。

**多样化原则**：阶段二的提问可以单调（甚至固定一句），但**答案要多样、要准确**——因为训练信号来自答案。答案里的数字必须与 STEP 实际几何自洽（面数 = 各类型面之和，尺寸来自包围盒）。

---

## 5. 阶段三数据格式：三模态对齐

**形态**：每条 = 图纸图片 + B-Rep 文件 + 指令 + 回答。

参见 [`stage3_trimodal_sft.example.jsonl`](./stage3_trimodal_sft.example.jsonl)，第 1 条结构：

```json
{
  "messages": [
    {"role": "user", "content": "<image><brep>结合工程图纸和三维模型，分析该零件适合采用哪种加工工艺，并说明判断依据。"},
    {"role": "assistant", "content": "该零件为圆柱直齿轮……推荐工艺路线为：1) 棒料下料后车削…… 2) 滚齿或插齿…… 判断依据是……"}
  ],
  "images": ["data/drawings/dwg_00305.png"],
  "breps": ["data/breps/part_00305.step"]
}
```

注意 `content` 开头是 `<image><brep>`——图纸在前、B-Rep 在后，分别对应 `images[0]` 和 `breps[0]`。

### 5.1 建议覆盖的任务类型（从易到难）

| 任务类型 | 难度 | 示例指令 | 答案要点 |
|---------|------|---------|---------|
| 几何描述 | ★ | 描述该零件的几何构成 | 面数/类型/尺寸 |
| 面统计与测量 | ★★ | 最大圆柱面的直径是多少 | 程序化提取的精确数值 |
| 加工特征识别 | ★★ | 该零件有哪些加工特征（孔/槽/倒角） | 特征列表 |
| 图纸一致性验证 | ★★★ | 图纸标注的内孔直径与三维模型是否一致 | 跨模态比对结论 |
| 工艺与材料推断 | ★★★ | 分析适合的加工工艺并说明理由 | 工艺路线 + 依据 |
| 跨模态对比 | ★★★★ | 三维模型中有哪些图纸里省略的细节 | 两模态差异 |

示例文件里给了「工艺推断」（齿轮）和「图纸一致性 + 特征识别」（轴套）两条，分别覆盖 ★★★ 与 ★★★ 难度。

### 5.2 防遗忘混合（重要）

阶段三**不能只喂三模态数据**，否则模型会遗忘原有的纯图文理解能力。实际训练集应混入：

```
三模态数据（图纸+brep+文本）        ~40%   ← 本目录示例属于这部分
纯图文数据（原 Qwen3-VL 图文对话）  ~35%   ← 防止遗忘图像能力
纯文本数据（机械工程领域）          ~15%
纯 brep 数据（阶段二格式，热身）    ~10%
```

纯图文/纯文本数据直接用 ms-swift 标准格式（`<image>` + `images`，或纯 `messages`），与三模态数据放在不同 jsonl，训练时用 `--dataset a.jsonl b.jsonl c.jsonl` 一起传入。

---

## 6. 推荐的目录组织

```
your_project/
├── data/
│   ├── breps/                  # B-Rep 源文件（STEP/STP）
│   │   ├── part_00042.step
│   │   ├── part_00305.step
│   │   └── ...
│   ├── breps_bin/              # 预处理后的 DGL 图（强烈推荐，见第 7 节）
│   │   ├── part_00042.bin
│   │   └── ...
│   ├── drawings/               # 工程图纸（PNG），仅阶段三需要
│   │   ├── dwg_00305.png
│   │   └── ...
│   └── jsonl/
│       ├── stage2_projector_align.jsonl   # 阶段二全量
│       ├── stage3_trimodal.jsonl          # 阶段三三模态部分
│       ├── mix_image_text.jsonl           # 防遗忘：纯图文
│       └── mix_text_only.jsonl            # 防遗忘：纯文本
```

> JSONL 里写 `data/breps/part_00042.step`，框架会按该路径找 STEP；若你做了离线预处理，Template 的 `_load_brep_as_dgl_graph` 会优先加载同名 `.bin`（见主文档 7.7）。建议 `.step` 与 `.bin` 同名不同扩展名、并存放，便于自动命中。

---

## 7. B-Rep 预处理：STEP → DGL 图（强烈建议离线做）

STEP 解析 + UV-grid 采样较慢（每文件 0.1–1 秒），在线转换会拖慢训练。务必离线批量预处理成 `.bin`：

```bash
python scripts/preprocess_brep.py   # 遍历 data/breps/*.step → 产出同名 .bin
```

预处理要点（详见主文档 8.7）：
- 每个面采样 10×10×7 的 UV-grid，每条边采样 10×6 的 UV-grid，构建 DGL 异构图；
- **离线构图与训练时在线加载必须共用同一套采样逻辑**，保证「面数、特征维度」完全一致——否则占位 token 数与 UV-Net 输出的 face 数对不齐，masked_scatter 会报错（主文档 7.7 要点 3）。

---

## 8. 接入训练

完成第 2 节框架改造、第 7 节预处理后，按主文档第 6 章的三阶段配置训练。最小命令示意：

**阶段二（仅训 brep_projector）：**

```bash
export UVNET_CKPT=checkpoints/uvnet_pretrained/best.pth   # 阶段一预训练的 UV-Net 权重
swift sft \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --model_type qwen3_vl_brep \
  --template qwen3_vl_brep \
  --dataset docs/brep_dataset/stage2_projector_align.example.jsonl \
  --freeze_vit true --freeze_aligner true --freeze_llm true \
  --learning_rate 2e-4 --num_train_epochs 2
# brep_projector 未注册到任何冻结组 → 是唯一可训练参数（见主文档 7.5）
```

**阶段三（brep_projector + LLM LoRA，三模态 + 防遗忘混合）：**

```bash
export UVNET_CKPT=checkpoints/uvnet_pretrained/best.pth
swift sft \
  --model output/stage2_checkpoint \
  --model_type qwen3_vl_brep \
  --template qwen3_vl_brep \
  --dataset docs/brep_dataset/stage3_trimodal_sft.example.jsonl mix_image_text.jsonl mix_text_only.jsonl \
  --freeze_vit true --freeze_aligner true --freeze_llm false \
  --train_type lora --lora_rank 64 --lora_alpha 16 \
  --learning_rate 2e-4 --num_train_epochs 2
```

> 启动后第一件事：打印 `requires_grad=True` 的参数名核对冻结是否正确（主文档 11.6 第 6 步）。阶段二应当只有 `brep_projector.*` 可训练。

---

## 9. 数据校验清单（生成数据后逐项自查）

```
□ 1. 每行是合法 JSON（用 `python -c "import json;[json.loads(l) for l in open(f)]"` 校验）
□ 2. content 是字符串，不是数组；媒体只用 <image>/<brep> 标签
□ 3. <brep> 标签数量 == breps 列表长度；<image> 标签数量 == images 列表长度
□ 4. 标签顺序与列表顺序一致（先 <image> 后 <brep> → images[0]、breps[0]）
□ 5. 阶段二样本不含 images 字段与 <image> 标签
□ 6. breps 路径指向的 STEP 文件真实存在（且同名 .bin 已预处理）
□ 7. 答案中的几何数字与 STEP 实际几何自洽（面数 = 各类型面之和，尺寸来自包围盒）
□ 8. assistant content 非空、长度合理（过短可能是抽取失败）
□ 9. 阶段三已按比例混入纯图文/纯文本防遗忘数据
```

---

## 10. 附录：content 数组风格（替代格式）

ms-swift 也支持 OpenAI vision 风格的 `content` 数组（主文档第 8 章早期示例即此风格）：

```json
{"messages": [
  {"role": "user", "content": [
    {"type": "image", "image": "data/drawings/dwg_00305.png"},
    {"type": "brep",  "brep":  "data/breps/part_00305.step"},
    {"type": "text",  "text":  "分析该零件的加工工艺。"}
  ]},
  {"role": "assistant", "content": "……"}
]}
```

- **优点**：媒体路径就近写在消息里，无需顶层 `breps` 列，因此**不必改 `core.py`**（`remove_messages_media` 会把 `{"type":"brep"}` 抽出，转成 `<brep>` 标签 + 内部 breps）。
- **缺点**：同一文件里 user 的 content 是数组、assistant 的 content 是字符串，HuggingFace datasets 加载本地 JSONL 时 content 列类型多态，可能引发 schema 推断问题；需要统一写法或依赖框架归一。
- **结论**：训练数据**优先用第 3 节的标签风格（更稳）**；content 数组风格更适合推理时的单条输入构造。

> 无论哪种风格，最终都要求第 2 节的 `base.py` / `template_inputs.py` 框架改造到位——因为两者最后都依赖 `<brep>` 标签被 Template 识别。
