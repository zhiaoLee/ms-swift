# Qwen3-VL 三模态对齐改造详解（B-Rep 几何模态）

> 面向"想看懂、能维护、能改造"的读者。本文用尽量通俗的语言，把"我们到底改了什么、为什么这么改、每一步数据长什么样"讲透。
> 配套文档：[`brep_integration_implementation.md`](./brep_integration_implementation.md)（技术备忘）、[`brep_integration_usage.md`](./brep_integration_usage.md)（命令手册）。

---

## 0. 读完你能获得什么

- 理解"多模态大模型为什么能把图片/几何当成一种'外语单词'塞进语言模型"这一核心原理；
- 知道 B-Rep（三维几何）这条新通路从 `.bin` 文件到参与 Qwen3-VL 计算的**每一步**；
- 清楚我们改了哪些文件、每处改动的目的；
- 掌握训练时三个模块（UV-Net / resampler / projector）谁冻结谁训练、为什么；
- 了解模型保存/加载的特殊处理，以及真实环境中踩过的坑；
- 能据此自行改造（换编码器、改 token 数、加数据、调训练策略）。

---

## 1. 一句话概述

> **把"三维几何文件"先用一个几何神经网络（UV-Net）编码成一串向量，再用一个小投影器把这些向量"翻译"成语言模型能听懂的词向量，最后塞到文字序列里和文本、图片一起喂给 Qwen3-VL。**

文本、图片、几何，最终都变成同一种东西——**[序列长度, 2048] 的向量序列**，语言模型一视同仁地处理。

---

## 2. 先讲原理：多模态大模型凭什么能"看懂"非文字？

语言模型（LLM）本质是一个**序列处理器**：输入是一串向量 `[seq_len, hidden]`（hidden=2048），输出还是一串向量。它**根本不在乎**某个位置的向量是从"词表"查出来的，还是别的东西算出来的——只要维度对（都是 2048），它就能用自注意力把它们关联起来。

所以多模态的套路永远是三步：

1. **占位**：在文字里插入一些"占位符 token"（比如图片用 `<|image_pad|>`，几何用 `<|brep_pad|>`），先当普通 token 排进序列；
2. **编码**：用专门的编码器把图片/几何编码成向量，再投影到 2048 维；
3. **替换**：把序列里那些占位符位置的向量，**就地替换**成第 2 步算出来的真实向量。

替换用的就是一个 PyTorch 操作 `masked_scatter`（按掩码把值散射进去）。替换完，整条序列送进 LLM，占位符的位置现在装的是"几何语义向量"，LLM 在自注意力里就能让文字 token "注意到"几何信息。

> 关键直觉：**占位符本身的初始 embedding 是什么不重要，因为它会被覆盖掉。** 几何信息 100% 来自编码器那条路。

Qwen3-VL 原生就是这么处理图片的（`<|image_pad|>` + ViT + masked_scatter）。我们做的，就是给它**再加一条一模一样思路的通路**给几何（B-Rep）。

---

## 3. 全局数据流（一张图看懂）

```
训练数据 JSONL
  {"messages":[{"role":"user","content":"<brep>这个零件有几种面?"},{"role":"assistant","content":"..."}],
   "breps":["/datasets/breps/xxx.bin"]}
        │
        ▼  ① 数据预处理：保留 breps 列；把 <brep> 识别为媒体标签
   StdTemplateInputs(breps=[".../xxx.bin"], messages=...)
        │
        ▼  ② Template（Qwen3VLBrepTemplate）
   - replace_tag('brep')      : 文本里的 <brep> → 1 个 <|brep_pad|>
   - _encode                  : 把这 1 个占位符"铺开"成 64 个 <|brep_pad|>（用框架 _extend_tokens，
                                 labels/loss_scale 同步扩展）；同时 dgl.load_graphs 读出这块几何的图
   - data_collator            : 一个 batch 的多张图用 dgl.batch 合并 → encoded['brep_graphs']
        │
        ▼  ③ 模型 forward（注入发生在这里，见第 7 节）
   inputs_embeds = embed(input_ids)                      # 文字 + 各种占位符的初始词向量
   （原生）图片：ViT → merger → 替换 <|image_pad|> 位置
   （新增）几何：
       face_feat   = UV-Net(brep_graphs)                 # [总面数, 192]
       brep_feat   = Resampler(face_feat, 各图面数)       # [batch×64, 192]   固定每图 64 个 token
       brep_embeds = Projector(brep_feat)                # [batch×64, 2048]  对齐到 LLM 维度
       inputs_embeds.masked_scatter_(<|brep_pad|>位置, brep_embeds)
        │
        ▼
   Qwen3 语言模型（因果注意力，文本/图片/几何 token 统一处理）
        │
        ▼
   生成文字回答
```

---

## 4. B-Rep 这条通路的每一步（细节全展开）

### 4.1 输入数据长什么样

一行 JSON（JSONL 格式）：

```json
{"messages": [
   {"role": "user", "content": "<brep>这个 B-rep 文件中的 CAD 模型表示什么？"},
   {"role": "assistant", "content": "一个顶部和底部平整、边缘笔直的矩形块。"}],
 "breps": ["/datasets/breps/00359148.bin"]}
```

- `content` 里的 `<brep>` 是一个**占位标签**（和 `<image>` 同级），表示"这里插入一块几何"；
- 真实文件路径放在顶层 `breps` 列表里；
- `<brep>` 的个数 = `breps` 的个数，顺序一一对应（多块几何时尤其重要）。

> 路径远端用的是 `/datasets/breps/...`；如果数据是在别的机器生成、路径对不上，可用环境变量 `BREP_DATA_ROOT`（按文件名去这个目录找）或 `BREP_PATH_PREFIX_FROM/TO`（前缀替换）做重映射，**不用改数据**。这段逻辑在 `_resolve_brep_path`（`swift/template/templates/qwen.py`）。

### 4.2 `.bin` 到底是什么

`.bin` 是 UV-Net 官方预处理脚本（`solid_to_graph.py`）把一个 STEP 三维零件转成的 **DGL 图文件**（同构的"面邻接图"）：

- **节点 = 面（Face）**，节点特征 `ndata['x']`：形状 `[面数, 10, 10, 7]`
  - 在每个面的参数域上采 10×10=100 个点，每个点 7 个通道：3 维坐标 + 3 维法向 + 1 维裁剪掩码；
- **边 = 相邻面之间的公共棱（Edge）**，边特征 `edata['x']`：形状 `[棱数, 10, 6]`
  - 每条棱采 10 个点，每点 6 通道：3 维坐标 + 3 维切向；
- 每个 `.bin` 只存 **1 张图**。

> 我们**只吃预处理好的 `.bin`**，训练机不需要装 OpenCASCADE。STEP→`.bin` 的转换是离线、独立的一步。
> 校验小技巧：DGL 序列化文件头 8 字节是魔数 `0xDD2E4FF046B4A13F`。

### 4.3 UV-Net 编码器（把几何图编码成"每个面一个向量"）

UV-Net 网络我们**直接拷贝（vendor）进了仓库** `swift/model/models/uvnet/`，所以部署时**不依赖外部 UV-Net 仓库**。它由三部分组成（子模块命名与 checkpoint 完全对齐，所以权重能直接加载）：

| 子模块 | 作用 | 输入 → 输出 |
|---|---|---|
| `curv_encoder` | 1D CNN，编码每条棱的几何 | `[棱数, 6, 10]` → `[棱数, 64]` |
| `surf_encoder` | 2D CNN，编码每个面的几何 | `[面数, 7, 10, 10]` → `[面数, 64]` |
| `graph_encoder` | 图神经网络（消息传递 3 层），让每个面"看到"相邻面/棱 | → `(node_emb[面数,64], graph_emb[图数,128])` |

最终把"每个面自己的特征(64)"和"整张图的全局特征(128，广播到每个面)"拼起来：

```
per_face_feature = concat(node_emb, graph_emb) = [面数, 192]
```

**为什么是 192 维而不是 16 维？** UV-Net 原本是做"面分割"的（判断每个面是平面/柱面/锥面…共 16 类），它的 `forward` 最后会经一个分类头 `seg` 输出 16 维 logits。但 16 维类别分数信息太少。我们**砍掉分类头**，取分类头**前**那 192 维的丰富几何表示。加载预训练权重时，`seg.*` 这 14 个张量会被报告为 "unexpected"（多余），这是**正常的、预期内的**。

> 对应代码：`swift/model/models/uvnet/models.py` 的 `UVNetBrepBackbone`。它内部还顺手做了两件杂活：
> - `.bin` 里的特征是 channels-last（`[面,10,10,7]`），而卷积要 channels-first（`[面,7,10,10]`），所以做一次 permute（带防呆，不会重复 permute）；
> - 特征 dtype 统一成编码器参数的 dtype（float32）。

### 4.4 Resampler：把"不定个数的面"压成"固定 64 个 token"

问题：不同零件面数差别极大（10 个面 vs 500 个面）。如果"一个面一个 token"，序列长度会随零件剧烈波动，且 DGL 枚举面的顺序不稳定。

解法：`BrepTokenResampler`（`swift/model/models/brep_encoder.py`）用**学习查询的注意力池化**，把任意数量的面特征压成**固定 64 个** token：

- 有 64 个可学习的"查询向量" `queries: [64, 192]`；
- 对每张图，用这 64 个查询去 cross-attention 它的所有面特征（`MultiheadAttention`，8 个头）；
- 输出 `[64, 192]`，**与面的个数、面的顺序无关**（置换不变）。

```
输入: face_feat [总面数, 192], 各图面数=[14, 1, 233]
输出: [3×64, 192] = [192, 192]
```

> 好处：序列长度固定可控、对面顺序鲁棒、显存稳定。
> token 数可通过环境变量 `BREP_NUM_TOKENS` 改（默认 64）；注意 `192 % 头数 == 0`（默认 8 头，192/8=24）。

### 4.5 Projector：把几何向量"翻译"到 LLM 语义空间

`BrepProjector` 是一个两层 MLP（结构刻意和 Qwen3-VL 的图像投影器 `merger` 一致）：

```
LayerNorm(192) → Linear(192, 1024) → GELU → Linear(1024, 2048)
```

输入 `[batch×64, 192]` → 输出 `[batch×64, 2048]`。这 2048 正好是 Qwen3-VL-2B 的 LLM 隐藏维度。到这一步，几何向量已经"长得和词向量一样"了。

### 4.6 占位符 `<|brep_pad|>` 与"词表/分词器"改造（重要原理）

为了让序列里有"几何占位符"，我们**新增了一个专用 token `<|brep_pad|>`**：

- 在加载模型时调用 `tokenizer.add_special_tokens({...})` 注册它（**改了分词器**）；
- 然后 `model.resize_token_embeddings(...)` 给 embedding 矩阵加一行（**改了词表**，因为 lm_head 与 embedding 权重绑定，会一起 +1 行）。

**为什么必须是"专用"的新 token，不复用图片的 `<|image_pad|>`？** 因为 stage-3 里图片和几何会同时出现，注入时图片按 `image_token_id` 找位置、几何按 `brep_token_id` 找位置——**两者 id 必须不同，否则会互相写穿对方的位置**。

**那新增的这行 embedding 会被训练吗？有意义吗？** 它的"值"其实**从不参与计算**——因为 `<|brep_pad|>` 位置在进 LLM 前就被 `masked_scatter` 用几何向量整行覆盖了。新增这行只是为了"查 embedding 表时不越界"。我们并不是在学一个"brep 这个词的词向量"。

> 真实数字（本项目）：原词表 151669 → 加 1 → **151670**；`<|brep_pad|>` 的 id = **151669**；图片 token id = 151655（原生）。
> 维护提醒：分词器会随 checkpoint 一起保存，续训时 `<|brep_pad|>` 已存在 → 不再 resize → 维度天然一致（详见第 9 节）。

### 4.7 注入：把几何向量写进序列（masked_scatter）

```python
brep_mask = (input_ids == brep_token_id)          # 找到所有 <|brep_pad|> 位置（布尔）
face_feat   = brep_encoder(brep_graphs)            # [总面数, 192]
brep_feat   = brep_resampler(face_feat, 各图面数)   # [batch×64, 192]
brep_embeds = brep_projector(brep_feat)            # [batch×64, 2048]
# 占位符总数 必须 == brep_embeds 行数，否则报错（有断言保护）
inputs_embeds = inputs_embeds.masked_scatter(brep_mask, brep_embeds)
```

`labels`（训练目标）里，这些占位符位置会被框架自动设成 `-100`（不计损失）——因为我们不希望模型去"预测占位符"。

---

## 5. 我们改了哪些文件（清单 + 目的）

### 5.1 让框架认识 "brep" 这种新媒体类型（9 个文件的小改动）

ms-swift 原本只认识 `images / videos / audios`。要让 `brep` 成为"一等公民"，改了：

| 文件 | 改了什么 | 为什么 |
|---|---|---|
| `swift/model/constant.py` | 加 `MLLMModelType.qwen3_vl_brep` | 新模型类型名 |
| `swift/template/constant.py` | 加 `MLLMTemplateType.qwen3_vl_brep` | 新模板类型名 |
| `swift/model/model_arch.py` | 加 `qwen3_vl_brep` 架构注册 | 声明各部件路径→决定冻结策略（见第 8 节） |
| `swift/template/template_inputs.py` | `StdTemplateInputs` 加 `breps` 字段、`brep_idx`、`is_multimodal` 纳入 breps、`remove_messages_media` 收集 brep | 让 brep 路径进入数据结构、触发多模态钩子 |
| `swift/dataset/preprocessor/core.py` | `_pair_keys`/`columns` 加 breps、`_cast_mm_data` 把单个路径归一为 list | 否则顶层 `breps` 列会在数据集预处理时被丢弃 |
| `swift/template/base.py` | `special_tokens` 加 `<brep>`、`special_keys` 加 breps、分词与默认标签循环纳入 brep | 让 `<brep>` 被识别并触发 `replace_tag` |
| `swift/infer_engine/protocol.py` | `InferRequest` 加 `breps` 字段 | 推理时能直接传 `breps=[...]` |
| `swift/template/templates/qwen.py` | 新增 `Qwen3VLBrepTemplate` + `_load_brep_graph` + `_resolve_brep_path` + 注册模板 | Template 的三件事 + 读 `.bin` + 路径重映射 |
| `swift/model/models/qwen.py` | forward 注入分支、透传 `brep_graphs`、`Qwen3VLBrepLoader`、`_load_attached_brep_weights`、`_patch_brep_generate`、注册模型 | 挂载编码器/桥接 + 注入 + 加载/保存/生成 |

### 5.2 新增的模块（核心实现）

| 文件 | 内容 |
|---|---|
| `swift/model/models/uvnet/encoders.py` | **逐字 vendor** 的 UV-Net 网络（curve/surface/graph 三个编码器） |
| `swift/model/models/uvnet/models.py` | `UVNetBrepBackbone`：复用上面编码器，`forward(图)→[面数,192]`（砍掉分类头，处理 permute/dtype） |
| `swift/model/models/uvnet/__init__.py` | 包导出（导入即拉 dgl，所以只被"惰性"导入） |
| `swift/model/models/brep_encoder.py` | `BrepEncoderConfig`（配置）、`ExternalUVNetEncoder`（编码器包装）、`BrepTokenResampler`、`BrepProjector`、权重加载工具 |

> 为什么把 dgl 相关代码做成"惰性导入"（只在加载 brep 模型时才 import）？这样**没装 dgl 的环境也能正常 `import swift`**、跑纯文本/纯图像，不受影响。

---

## 6. Template（Qwen3VLBrepTemplate）做的三件事

在 `swift/template/templates/qwen.py`：

1. **`replace_tag('brep')`** → 返回 `['<|brep_pad|>']`：把文本里的 `<brep>` 先换成 1 个占位 token；
2. **`_encode`**：
   - 调父类完成文本+图像的标准编码；
   - 对每个 brep 文件 `dgl.load_graphs` 读出图，记下面数；
   - 用框架的 `_extend_tokens` 把那 1 个 `<|brep_pad|>` **铺开成 `面数→固定64` 个**（`labels/loss_scale` 会被同步扩展，保证长度一致）；
   - 把这一条样本的多张图先 `dgl.batch` 合并，存进 `encoded['brep_graphs']`；
3. **`_data_collator_mm_data`**：一个 batch 的多条样本的图，再用 `dgl.batch` 合并成一张大图，传给模型 forward。

> 健壮性：占位符数与 brep 文件数不一致、`.bin` 里不止一张图、传了非 `.bin`、空图（0 个面）、找不到文件……都会抛出**带路径和原因**的明确错误。

---

## 7. 注入发生在哪里（最容易搞混的点）

注入逻辑写在 `swift/model/models/qwen.py` 的 `_forward_qwen3_vl_or_qwen3_omni` 里。关键点：

- 这个 forward 被打补丁绑定到**内层** `Qwen3VLModel`（即 `model.model`），不是最外层。所以代码里 `self.brep_encoder` 指的是 `model.model.brep_encoder`；
- 这与 `model_arch.py` 里注册的路径 `model.brep_encoder` 完全对齐（这些路径是相对最外层 `Qwen3VLForConditionalGeneration` 的，`model.` 前缀正好就是 `.model`）；
- **训练和推理走同一条注入路径**（不搞两套），减少不一致风险；
- 自回归生成时，第一步（prefill）的 `input_ids` 里有 `<|brep_pad|>` → 正常注入；后续逐字生成的步里没有 `<|brep_pad|>` → 自动跳过 UV-Net，不重复编码。

---

## 8. 训练策略：谁冻结、谁训练（原理）

### 8.1 部件分组（决定冻结）

`model_arch.py` 把模型部件分组：

```
vision_tower   = ['model.visual', 'model.brep_encoder']            # ViT + UV-Net
aligner        = ['model.visual.merger', 'model.visual.deepstack_merger_list']  # 图像投影器
language_model = ['model.language_model', 'lm_head']               # LLM
# brep_resampler / brep_projector 故意"不进任何组"
```

- `--freeze_vit true` → 冻结 `vision_tower`（含 UV-Net）；
- `--freeze_aligner true` → 冻结图像投影器；
- `--freeze_llm true` → 冻结 LLM；
- `brep_resampler/brep_projector` 不在任何组 → 默认可训练（再用 `--trainable_parameters` 显式声明最稳妥）。

### 8.2 Stage-2：投影器对齐（冻结一切，只训桥接）

```
冻结：LLM + ViT + 图像投影器 + UV-Net
训练：brep_resampler + brep_projector（约 2000 万参数）
目的：让"几何向量"学会对齐到 LLM 能听懂的语义空间
命令：--tuner_type full --freeze_llm true --freeze_vit true --freeze_aligner true \
      --trainable_parameters model.brep_resampler model.brep_projector
```

> 本项目实测：267k 条 brep 数据、1 epoch、2×A800、约 1h50m，loss 3.48→1.61，token_acc 0.37→0.63。
> 训练后即使 LLM 全程冻结，模型已能对真实零件给出**几何正确**的描述（矩形块/圆柱体/带孔板…）。脚本：`/workspace/brep_stage2.sh`。

### 8.3 Stage-3：LoRA 指令微调（解冻 LLM 走 LoRA + 继续训桥接）

```
冻结：ViT + 图像投影器 + UV-Net（基座）
训练：LLM 的 LoRA 适配器（只挂在 language_model 上）+ brep_resampler + brep_projector
命令要点：--tuner_type lora \
         --target_regex '^model\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$' \
         --modules_to_save brep_resampler brep_projector
数据：brep 指令 Q&A + CAD 图文 + 通用纯文本（防遗忘混合）
```

- **LoRA**：用极少参数（低秩矩阵）"微调" LLM，既获得新能力又不轻易遗忘旧能力；
- `--target_regex` 把 LoRA **只**加在语言模型上（不碰 ViT/UV-Net）；
- `--modules_to_save` 让 brep_resampler/projector 继续**全量**训练（不是 LoRA）；
- **防遗忘混合**：只喂 brep 数据会让模型偏科，所以混入图文、纯文本，保住原有视觉/语言能力。

> 实测可训练占比：`PeftModelForCausalLM 2150M 参数，19.89M 可训练 (0.925%)` = LoRA + 两个桥接模块。脚本：`/workspace/brep_stage3.sh`。

### 8.4 其它可配置模式
- 冻结 LLM、**同时训练 projector 和 UV-Net**：把 `model.brep_encoder` 也加进 `--trainable_parameters`（或 `--freeze_vit false`）；
- 全参联合：`--tuner_type full --freeze_llm false --freeze_vit false --freeze_aligner false`。

> 一个工程改良：UV-Net 里的 BatchNorm 默认被"锁定"在 eval（用预训练统计量），即使 Trainer 把整个模型切到 train 模式也不漂移——这是冻结/微调预训练编码器的标准做法。可用 `BREP_FREEZE_BATCHNORM=false` 关闭。

---

## 9. 模型怎么保存、怎么恢复（有两个特殊处理）

### 9.1 加载流程（`Qwen3VLBrepLoader.get_model`）
1. 父类加载原始 Qwen3-VL；
2. `add_special_tokens('<|brep_pad|>')` + `resize_token_embeddings`，并**把新词表大小写回 `config.vocab_size` 和 `text_config.vocab_size`**（关键改良，见 9.3）；
3. 把 `brep_encoder / brep_resampler / brep_projector` 三个子模块**直接挂到** `model.model` 上（不包装外壳，保证原参数路径不变）；
4. 恢复 brep 权重（见 9.2）；如果没恢复到、且设了 `BREP_UVNET_CKPT`，就加载 UV-Net 预训练权重；
5. 锁定 UV-Net 的 BatchNorm；给 `generate()` 打补丁（见第 10 节）。

### 9.2 为什么需要"二次加载"brep 权重
`from_pretrained` 加载 checkpoint 时，brep 子模块**还没挂上去**，所以它会把 safetensors 里的 `model.brep_*.*` 当成"多余权重"丢弃（日志里那一大段 "were not used" 就是这个，**属正常**）。因此 loader 在挂好子模块后，用 `_load_attached_brep_weights` **再从 safetensors 里把这些张量读回来**装上。
> 实测验证：重载后 resampler/projector/UV-Net 权重与磁盘**逐位一致**（误差 0）。

### 9.3 为什么要写回 vocab_size
加了 1 个 token、embedding 多了一行。如果不把 `vocab_size` 写回 config，存档时配置说"151669"、权重却是"151670 行"，下次 `from_pretrained` 会因维度不匹配报错。写回后：存档配置与权重一致；续训时 `<|brep_pad|>` 已在分词器里 → 不再 resize → 天然对齐。

### 9.4 续训/推理
- 续训：直接把上一阶段 `checkpoint-xxx` 作为 `--model`，brep 权重和配置都会自动恢复，**不需要再设任何 `BREP_*` 环境变量**；
- stage-3 LoRA 推理：base 用 stage-2 全量目录，`--adapter` 指 stage-3 LoRA 目录。

---

## 10. 真实环境踩的坑与修复（含原理，维护必看）

| 现象 | 根因 | 修复 |
|---|---|---|
| 加载 UV-Net ckpt 报 `No module named 'pytorch_lightning'` | UV-Net 的 `best.ckpt` 是 PyTorch-Lightning 存的，反序列化要 import 它的类 | 写了 `convert_uvnet_ckpt.py`：用**自定义 Unpickler** 把 Lightning 类替换成空壳，只抽出张量 state_dict，存成干净文件 → 此后**零 PL 依赖**。一步执行：`python3 /workspace/convert_uvnet_ckpt.py` |
| 推理 `generate()` 报 `model_kwargs are not used: ['brep_graphs']` | transformers 的 `generate` 会校验 kwargs 是否在模型签名里，`brep_graphs` 是我们的自定义参数、不在签名里（训练直接调 forward 不走这个校验，所以没暴露） | `_patch_brep_generate`：校验前把 `brep_graphs` 摘掉，再在 `prepare_inputs_for_generation` 里把它塞回每步输入（prefill 用、decode 自动跳过） |
| stage-3 加图像后 step 1 就崩：`Bus error ... insufficient shared memory (shm)` | Docker 容器 `/dev/shm` 默认很小（64MB）；DataLoader 多 worker 用共享内存传大图张量 → 撑爆 | `--dataloader_num_workers 0`（数据在主进程加载，不走 worker 的 shm）。**治本**是用 `docker run --shm-size=16g` 重启容器（需宿主权限） |
| 满屏 `lazyInitCUDA is deprecated` | torch 内部 C++ 弃用提示（dgl+torch2.6 触发） | 纯噪声，对训练/结果零影响；想消可 `export TORCH_CPP_LOG_LEVEL=ERROR` |
| 双卡 GPU 利用率不均（如 23%/100%） | 混合模态下不同 batch 轻重不一（图像重、文本轻）+ num_workers=0 偶有数据等待 | 不影响正确性；如需提速可加大 shm 后恢复多 worker |

---

## 11. 我想改造，从哪下手？（常见改造点）

| 想做的事 | 改哪里 |
|---|---|
| 换一个别的几何编码器 | 设 `BREP_ENCODER_CLASS=包.模块:类名`（返回 `[总面数, dim]`）+ `BREP_ENCODER_OUTPUT_DIM`；或直接改 `swift/model/models/uvnet/` |
| 改每个零件的 token 数（默认 64） | 环境变量 `BREP_NUM_TOKENS`（注意要能被注意力头数整除） |
| 改 projector 结构/中间维度 | `BrepProjector`（`brep_encoder.py`）/ `BREP_PROJECTOR_HIDDEN_DIM` |
| 取 UV-Net 不同层的特征 | 改 `UVNetBrepBackbone.forward` 的拼接逻辑（`models.py`），同步改 `encoder_output_dim` |
| 让 UV-Net 也参与训练 | `--trainable_parameters` 里加 `model.brep_encoder`；视情况设 `BREP_FREEZE_BATCHNORM=false` |
| 加"图纸+几何"真三模态样本 | 一行里同时给 `images` 和 `breps` + `content` 里 `<image><brep>`；架构已支持，注入互不干扰 |
| 调 LoRA 范围/秩 | `--target_regex`、`--lora_rank`、`--lora_alpha` |
| 数据路径对不上 | `BREP_DATA_ROOT` 或 `BREP_PATH_PREFIX_FROM/TO`（几何）；图像把路径改成绝对路径最稳 |

---

## 12. 关键文件速查

```
swift/model/models/uvnet/encoders.py   UV-Net 网络（vendored）
swift/model/models/uvnet/models.py     UVNetBrepBackbone：forward→[面数,192]
swift/model/models/brep_encoder.py     Config + 编码器包装 + Resampler + Projector
swift/model/models/qwen.py             注入(_forward_qwen3_vl_or_qwen3_omni) + Loader + 保存恢复 + generate补丁
swift/template/templates/qwen.py       Qwen3VLBrepTemplate + 读.bin + 路径重映射
swift/model/model_arch.py              部件分组（冻结策略）
swift/{model,template}/constant.py     类型名
swift/template/{base.py,template_inputs.py}, swift/dataset/preprocessor/core.py   让 brep 成为一等媒体
examples/train/multimodal/brep/        env 模板 + stage2/stage3 脚本 + 推理脚本
/workspace/convert_uvnet_ckpt.py       UV-Net Lightning ckpt → 干净 state_dict（一步执行）
/workspace/brep_stage2.sh、brep_stage3.sh   两阶段训练启动脚本
```

### 调试技巧
- **核对可训练参数**：训练启动日志里搜 `trainable_parameters` / `model_parameter_info`，确认只有该训的在训；
- **核对 UV-Net 加载**：搜 `loaded UV-Net checkpoint: missing=0, unexpected=14`（14=分类头，正常）；
- **核对占位符铺开**：日志里能看到一长串 `<|brep_pad|>`（默认 64 个）接在问题前；
- **看显存/进度**：日志里的 `memory(GiB)` 与 `global_step/max_steps`。

---

> 有任何一处想更深入（比如 UV-Net 的消息传递公式、注意力 resampler 的数学、LoRA 原理），告诉我，我可以再展开成单独一节。

---

## 13. 深入：三处核心数学原理（基于本仓库真实代码）

> 记号：`h_i` = 第 i 个面(节点)的特征向量；`e_ij` = 面 i、j 之间那条棱(边)的特征；`N(i)` = i 的邻接面集合；`‖` = 向量拼接。

### 13.1 UV-Net 的消息传递（faithful to `uvnet/encoders.py`）

网络配置：节点(面)初始 64 维、边(棱)初始 64 维、`num_layers=3`（即做 **2 轮**消息传递）。每轮有"更新节点"和"更新边"两步。

**(1) 节点更新 `_NodeConv`（论文 Eq.1）。** 核心是 DGL 的 `NNConv`（边条件卷积 ECC）：每条边的特征先经一个线性层生成一个**逐边的变换矩阵** `Φ(e_ij) = reshape(Linear(e_ij)) ∈ R^{d×d'}`，邻居特征被这个矩阵变换后求和：

```
# (1+ε_n) 是 GIN 风格的可学习标量，先缩放节点特征
m_i = NNConv(g, (1+ε_n)·h, e)_i = Σ_{j∈N(i)}  Φ(e_ij) · ((1+ε_n)·h_j)     # 邻居、按边条件加权、求和
h_i' = LeakyReLU( BatchNorm( MLP( m_i ) ) )
```

直觉：**每条棱决定"相邻面的信息该怎么变换后传过来"**——所以平面接圆柱面、圆柱面接圆锥面，传递方式不同。这正是 B-Rep 几何的关键：面与面"怎么连"和面本身一样重要。

**(2) 边更新 `_EdgeConv`（论文 Eq.2）。** 每条棱用它两端的面特征来更新：

```
e_ij' = LeakyReLU( BatchNorm( MLP( (1+ε_e)·e_ij + P(h_i) + P(h_j) ) ) )
# P = Linear(节点维 → 边维)，把两端节点投影到边空间再相加
```

**(3) 读出（Jumping-Knowledge readout）。** 记每轮后的节点特征为 `h^(0), h^(1), h^(2)`（`h^(0)` 是初始）：

```
node_emb = h^(2)                              # 每个面的最终局部特征, [面数, 64]
graph_emb = Σ_{l=0..2} Linear_l( MaxPool_g( h^(l) ) )   # 全局特征(跨层跳连+最大池化), [图数, 128]
每个面最终特征 = [ node_emb_i ‖ graph_emb_{该面所属图} ]  ∈ R^192      # 局部64 ‖ 全局128
```

> "局部+全局拼接"是关键：单看一个面只知道它自己；拼上全局，模型才知道"这个平面是在一个带孔的板上还是在一个轴上"。这 192 维就是喂给 Resampler 的东西。

### 13.2 注意力 Resampler 的数学（faithful to `BrepTokenResampler`）

把任意 N 个面特征 `X ∈ R^{N×192}` 压成固定 64 个 token。核心是**交叉注意力**，其中"查询"是 64 个**可学习参数**（不来自输入）：

```
Q0 = queries                       # 可学习参数, [64, 192]，是模型权重
Q  = LayerNorm(Q0)                 # [64, 192]
V  = K = LayerNorm(X)              # [N, 192]   (键、值都来自面特征)
# 多头交叉注意力, 8 头, 每头维度 d_h = 192/8 = 24
head_h = softmax( (Q·W_h^Q)(K·W_h^K)^T / sqrt(d_h) ) · (V·W_h^V)     # [64, 24]
pooled = Concat(head_1..head_8) · W^O                                 # [64, 192]
out    = LayerNorm(pooled)                                            # [64, 192]
```

要点：

- **定长**：输出永远 64×192，与 N 无关；
- **置换不变**：softmax 是对那 N 个面做的，面**没有位置编码**，所以打乱面的顺序，注意力权重集合不变 → 输出不变。这正是我们要的（DGL 面编号无语义）；
- **每个查询学一种"提取模式"**：64 个查询各自学会关注几何的不同侧面（某类面、某个区域、某种拓扑），相当于 64 个不同的"加权摘要器"。

这就是 Flamingo 的 **Perceiver Resampler** / BLIP-2 的 **Q-Former** 同款机制。

### 13.3 LoRA 原理（stage-3 用）

对一个被**冻结**的线性层权重 `W0 ∈ R^{d×k}`，LoRA 不动 `W0`，而是旁挂一个**低秩增量**：

```
W = W0 + ΔW,   ΔW = (α/r)·B·A
A ∈ R^{r×k}  (初始化 ~ 高斯)
B ∈ R^{d×r}  (初始化 = 0)        → 训练开始时 ΔW=0，模型与预训练完全一致
前向:  y = W0·x + (α/r)·B·(A·x)
```

- 只训练 `A、B`：参数量从 `d·k` 降到 `r·(d+k)`，`r ≪ min(d,k)`；
- 本项目：`r=16, α=32` → 缩放 `α/r = 2.0`，dropout 0.05，挂在 LLM 的 q/k/v/o/gate/up/down 上；
- **为什么够用**：预训练 LLM 已经"会说话"，我们只需小幅"转向"——教它**怎么解读几何/图像 token**，低秩增量足矣；
- **为什么不易遗忘**：`B=0` 初始 → 起点就是原模型，叠加数据混合，旧能力扰动小（抗遗忘友好）。

> 对比：`brep_resampler / brep_projector` **不用 LoRA**——它们是**随机初始化的新模块**，需要**全量训练**（通过 `--modules_to_save`），低秩不够。"老模块微调用 LoRA，新模块从零全量训"是这套设计的分工。

### 13.4 三者如何串起来（端到端张量流，附维度）

```
.bin 图 ──UV-Net消息传递(13.1)──▶  每面192维  [N, 192]
        ──Resampler交叉注意力(13.2)─▶  定长64token [64, 192]
        ──Projector两层MLP──────────▶  对齐LLM    [64, 2048]
        ──masked_scatter 替换 <|brep_pad|>──▶ 进入 [序列, 2048]
        ──LLM(stage-3 经 LoRA(13.3) 微调)──▶  文字回答
```

---

## 14. 真实环境实测结果（速览）

> 详细版见 [`brep_integration_implementation.md`](./brep_integration_implementation.md) §11。环境：100.70.7.125 / 2×A800 80G。

| 阶段 | 数据 | 用时 | loss | token_acc | 产物 |
|---|---|---|---|---|---|
| Stage-2（只训桥接） | brep 全量 267k，1 epoch | ~1h50m | 3.48→**1.61** | 0.37→**0.63** | `brep_stage2_full/.../checkpoint-8359` |
| Stage-3（LoRA+桥接，三模态混合） | brep40k+CAD图文13110+alpaca8k≈61k | ~1h33m | 1.76→**1.42** | 0.60→**0.64** | `brep_stage3_lora/.../checkpoint-1910` (adapter) |

**三模态评测（stage-3）**：
- **B-Rep 几何**：形状判别正确（矩形块/圆柱体…），几何能力经 LoRA 后保留；
- **CAD 图像**：能看图答工程制图问题（三视图/截交线），视觉未遗忘；
- **纯文本**：通用问答与领域文本均正常，语言未遗忘。

**结论**：`.bin → UV-Net → resampler → projector → 注入 → LLM(LoRA)` 全链路在真机跑通，三模态对齐成功；质量上偶有重复/细节遗漏（2B+1epoch+贪心解码所致），可用 `repetition_penalty`、多 epoch、更大模型、更精标数据改进。
