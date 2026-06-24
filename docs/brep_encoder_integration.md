# Qwen3-VL 三模态改造：集成 B-Rep 几何编码器

> 目标：在 Qwen3-VL（图片理解大模型）基础上，新增对三维 B-Rep 模型文件（STEP/BREP）的理解能力，使模型同时接受「二维工程图纸 + 三维几何模型 + 文本」三种输入，最终服务于工业零件的智能问答与生成任务。

---

## 目录

1. [背景：为什么要做这个改造？](#1-背景为什么要做这个改造)
2. [Qwen3-VL 原始架构解析](#2-qwen3-vl-原始架构解析)
3. [B-Rep 与 UV-Net：三维几何的表示方式](#3-b-rep-与-uv-net三维几何的表示方式)
4. [改造目标架构设计](#4-改造目标架构设计)
5. [核心机制：Token 注入原理](#5-核心机制token-注入原理)
6. [三阶段训练策略详解](#6-三阶段训练策略详解)
7. [完整改造步骤与代码](#7-完整改造步骤与代码)
8. [数据构造详解](#8-数据构造详解)
   - 8.1 [数据总体规划](#81-数据总体规划)
   - 8.2 [阶段二数据构造：Projector 对齐数据](#82-阶段二数据构造projector-对齐数据)
   - 8.3 [阶段三数据构造：三模态指令数据](#83-阶段三数据构造三模态指令数据)
   - 8.4 [LLM 批量扩写管线](#84-llm-批量扩写管线)
   - 8.5 [工程图纸渲染：从 STEP 生成投影视图](#85-工程图纸渲染从-step-生成投影视图)
   - 8.6 [数据混合比例与质量控制](#86-数据混合比例与质量控制)
   - 8.7 [离线预处理 STEP 文件](#87-离线预处理-step-文件)
   - 8.8 [数据集来源建议](#88-数据集来源建议)
9. [文件改动清单](#9-文件改动清单)
10. [常见问题与设计决策](#10-常见问题与设计决策)
11. [方案可行性分析与风险（重要，务必先读）](#11-方案可行性分析与风险重要务必先读)
    - 11.1 [总体结论](#111-总体结论)
    - 11.2 [严重风险：必须修正才能跑通](#112-严重风险必须修正才能跑通)
    - 11.3 [中等风险：会导致训练异常或精度问题](#113-中等风险会导致训练异常或精度问题)
    - 11.4 [低风险：需注意但不阻塞](#114-低风险需注意但不阻塞)
    - 11.5 [推荐的修正架构（_post_encode 方案）](#115-推荐的修正架构_post_encode-方案)
    - 11.6 [修正后的最小验证清单](#116-修正后的最小验证清单)

---

## 1. 背景：为什么要做这个改造？

### 1.1 现有能力的局限

Qwen3-VL 是一个视觉语言大模型，它能理解二维图片（包括工程图纸）并输出文本描述。但在工业制造场景中，仅有二维图纸是不够的：

- **二维图纸**是三维零件的"投影"，存在歧义——同一张图纸可以对应多种三维形态
- **三维 B-Rep 模型**（CAD 软件导出的 STEP/BREP 文件）包含精确的几何拓扑信息：每个面的曲面类型（平面/柱面/锥面）、面与面的连接关系、精确的曲率参数等
- 工程师在实际工作中同时查阅图纸和三维模型，大模型也应该有同等能力

### 1.2 改造的核心思路

多模态大模型的本质，是把不同模态的数据（图片、音频、三维模型）编码成**与文本 token 处于同一语义空间的向量**，然后送入语言模型统一处理。

这个思路的成功案例：
- Qwen-VL / LLaVA：用 ViT 把图片编码为视觉 token → LLM 处理
- Qwen-Audio：用音频编码器把声音编码为 token → LLM 处理

我们的改造沿用完全相同的思路：用 **UV-Net** 把 B-Rep 几何编码为 token，再送入同一个 LLM。

---

## 2. Qwen3-VL 原始架构解析

理解改造前，必须清楚原始架构的每个组件在做什么。

### 2.1 整体数据流

```
原始图片 (H×W×3)
    │
    ▼
┌─────────────────────────────────────────┐
│  ViT (Qwen3VLVisionModel)              │
│                                         │
│  patch_embed: 图片切块 → patch 序列     │
│  blocks × N: Transformer 自注意力      │
│  ──────────────────────────────────     │
│  输出: (num_patches, vit_hidden=1280)  │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│  merger (Qwen3VLVisionPatchMerger)      │
│                                         │
│  作用: 空间合并 + 维度映射              │
│  将 spatial_merge_size²=4 个相邻 patch  │
│  合并为 1 个 token，同时把维度从        │
│  vit_hidden×4 → llm_hidden (如2048)   │
│  结构: LayerNorm → Linear              │
└─────────────────────────────────────────┘
    │  图像 token (num_image_tokens, 2048)
    ▼
┌─────────────────────────────────────────┐
│  Token 序列拼接 & 注入                  │
│                                         │
│  [user_text_token][<image_pad>×N]       │
│  [<image_pad>×N 位置 → 替换为图像向量] │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│  LLM Decoder (Qwen3 语言模型)          │
│  因果注意力，所有 token 统一处理        │
└─────────────────────────────────────────┘
    │
    ▼
  生成文本
```

### 2.2 关键代码路径（ms-swift 中）

**Step 1：模板层（Template）**——负责把原始多媒体输入转换为 token 序列

```
swift/template/templates/qwen.py → Qwen3VLTemplate._encode()
```

- 把图片通过 `processor.image_processor` 转为 `pixel_values` 张量
- 在 token 序列中，图片位置插入 `<|image_pad|>` 占位 token（token id = 151655）
- 占位 token 的数量 = 图片实际的 patch 数量（动态，与分辨率相关）

**Step 2：模型层（Model）**——负责把 pixel_values 转为语义向量并注入

```
swift/model/models/qwen.py → _forward_qwen3_vl_or_qwen3_omni()
```

核心逻辑（已简化）：

```python
# 1. 获取文本 token 的初始嵌入
inputs_embeds = self.get_input_embeddings()(input_ids)

# 2. 图片走 ViT + merger
image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)

# 3. 找到 input_ids 中 <image_pad> 的位置，把那些位置的嵌入替换为图像向量
image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

# 4. 把修改后的 inputs_embeds 送入 LLM（不再传 input_ids）
outputs = self.model(inputs_embeds=inputs_embeds, ...)
```

**关键理解**：`masked_scatter` 是核心操作——它把图像向量"嵌入"进文本序列的指定位置，让 LLM 在自注意力时能同时"看到"文本和图像。

### 2.3 ms-swift 的架构注册机制

ms-swift 使用 `MultiModelKeys` 来声明一个多模态模型的各组件，这决定了训练时的冻结策略：

```python
# swift/model/model_arch.py
register_model_arch(
    MultiModelKeys(
        MLLMModelArch.qwen3_vl,
        language_model=['model.language_model', 'lm_head'],  # LLM 部分
        aligner=['model.visual.merger',                       # 投影器
                 'model.visual.deepstack_merger_list'],
        vision_tower='model.visual',                          # ViT 编码器
    ))
```

训练命令中的 `--freeze_vit true` 就是冻结 `vision_tower` 里的参数；`--freeze_aligner true` 就是冻结 `aligner` 里的参数。

---

## 3. B-Rep 与 UV-Net：三维几何的表示方式

### 3.1 什么是 B-Rep？

B-Rep（Boundary Representation，边界表示法）是工业 CAD 软件（CATIA、Fusion360、NX）最常用的三维模型表示格式。

它用**拓扑 + 几何**两层结构描述一个实体：

```
拓扑层（连接关系）：
  Shell → Face → Edge → Vertex
  一个零件由多个 Face（面）组成
  Face 之间通过 Edge（边）相连

几何层（数学形状）：
  每个 Face 对应一个曲面（平面/柱面/锥面/NURBS面...）
  每条 Edge 对应一条曲线（直线/圆弧/样条...）
```

STEP 文件（.step/.stp）是 B-Rep 的标准交换格式，可以用 OpenCASCADE（OCC）读取。

### 3.2 为什么不能直接用 PointCloud 或 Mesh？

| 表示方式 | 优点 | 缺点 |
|---------|------|------|
| 点云 | 简单 | 丢失面片信息、采样有损 |
| Mesh（三角网格） | 通用 | 丢失精确几何类型（平面变成三角近似） |
| Voxel（体素） | 简单 | 分辨率低，无法精确表示曲面 |
| **B-Rep** | **保留精确几何类型和拓扑** | 面数量不固定，不能直接转张量 |

B-Rep 是工业制造领域的"原生"格式，信息最丰富，应当直接利用，而不是先退化为 Mesh 或点云再处理。

### 3.3 UV-Net 的工作原理

UV-Net（AutodeskAI Lab，2021）专门为 B-Rep 设计，核心思路是：

**把 B-Rep 建模为一个异构图（Heterogeneous Graph），然后用图神经网络（GNN）处理。**

#### 输入特征提取：UV 采样网格

对 B-Rep 中的每个 **Face（面）**：

```
每个 Face 上建立 UV 参数域（u∈[0,1], v∈[0,1]）
在 UV 参数域上均匀采样 10×10 = 100 个点
每个采样点提取 7 维特征：
  - 3维: 点的三维坐标 (x, y, z)
  - 3维: 该点的法向量 (nx, ny, nz)
  - 1维: 掩码（该点是否在面的实际范围内）
最终每个 Face 的特征：(10, 10, 7) 的张量
```

对 B-Rep 中的每条 **Edge（边）**：

```
每条 Edge 上均匀采样 10 个点
每个点提取 6 维特征：
  - 3维: 点的三维坐标 (x, y, z)
  - 3维: 切向量 (tx, ty, tz)
最终每条 Edge 的特征：(10, 6) 的张量
```

#### 图结构

```
节点：Face（面节点）、Edge（边节点）、CoEdge（有向边节点）
边（连接关系）：
  - face_to_edge:     面与边的邻接
  - edge_to_coedge:   边到其两个有向版本
  - coedge_to_next:   有向边的循环关系
  - coedge_to_mate:   有向边的配对关系
```

#### GNN 处理

```
[Face 节点特征] ──┐
[Edge 节点特征] ──┤── 异构图 GNN（消息传递）──► 每个 Face 的更新特征向量
                   │    ↑
              图结构（拓扑连接关系）
```

GNN 通过消息传递让每个 Face 节点不仅知道自己的局部几何形状，还知道与它相连的边、相邻的面的信息，从而学到**带拓扑上下文的几何特征**。

**UV-Net 的最终输出**：每个 Face 一个特征向量，维度通常为 64～512。

---

## 4. 改造目标架构设计

### 4.1 设计目标

```
输入: [工程图纸图片] + [B-Rep 三维文件] + [文本问题]
输出: 文本回答

图片路径:
  图纸图片 → ViT → ViT Merger（投影器）→ 图像 token 序列

B-Rep路径（新增）:
  STEP文件 → UV-Net（编码器）→ BrepProjector（投影器）→ B-Rep token 序列

两路 token 与文本 token 合并 → LLM 统一处理 → 生成文本
```

### 4.2 为什么两路 token 能在 LLM 中一起处理？

这是多模态模型设计的核心洞察：**LLM（Transformer）本质上是一个"序列处理器"，它不关心 token 的来源，只要每个 token 是一个固定维度的向量即可。**

- 文本 token：通过 Embedding 表查出的向量（维度 = llm_hidden_size，如 2048）
- 图像 token：ViT 输出 → merger 投影到 llm_hidden_size
- B-Rep token：UV-Net 输出 → BrepProjector 投影到 llm_hidden_size

三者都投影到**同一个维度**后，LLM 自注意力层的 Q/K/V 就能跨模态计算注意力，实现真正的多模态融合。

### 4.3 BrepProjector 的结构设计

参考 Qwen3-VL 的 `merger`（`Qwen3VLVisionPatchMerger`）的设计：

```
UV-Net 输出 (face_dim=256)
    │
    ▼
LayerNorm(256)          ← 稳定训练，防止特征尺度差异过大
    │
    ▼
Linear(256 → 1024)      ← 升维，增加表达能力
    │
    ▼
GELU()                  ← 非线性激活
    │
    ▼
Linear(1024 → 2048)     ← 映射到 LLM hidden size（Qwen3-VL-2B 的 hidden=2048）
    │
    ▼
B-Rep token (2048)
```

这个结构是标准的两层 MLP，足以学习从几何语义空间到语言语义空间的映射，同时参数量不大（约 3M 参数），训练效率高。

---

## 5. 核心机制：Token 注入原理

这是整个系统最关键的部分，理解了这个机制才能理解为什么三模态融合能工作。

### 5.1 Token 序列的构造

假设输入是：「（图纸图片）（B-Rep 文件）这个零件有几个孔？」

经过 Template 处理后，token 序列变为：

```
[<im_start>][user]
<|vision_start|>
<|image_pad|><|image_pad|> ... <|image_pad|>   (N₁ 个，N₁由图片分辨率决定)
<|vision_end|>
<|vision_start|>
<|brep_pad|><|brep_pad|> ... <|brep_pad|>      (N₂ 个，N₂由B-Rep的面数量决定)
<|vision_end|>
这 个 零 件 有 几 个 孔 ？
[<im_end>]
[<im_start>][assistant]
```

### 5.2 masked_scatter 注入机制

```python
# Step 1: 从 Embedding 表查出所有 token 的初始嵌入
# <|image_pad|> 和 <|brep_pad|> 此时也有嵌入值，但是无意义的占位
inputs_embeds = embedding_table(input_ids)
# shape: (batch, seq_len, hidden=2048)

# Step 2: ViT 处理图片，得到真实的图像语义向量
image_embeds = visual(pixel_values)  # (N₁, 2048)

# Step 3: 找到 <|image_pad|> 的位置，创建布尔掩码
image_mask = (input_ids == image_token_id)  # (batch, seq_len) bool
# 扩展到与 inputs_embeds 同维度
image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds)

# Step 4: 核心操作——把图像向量"散射"到掩码为 True 的位置
inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
# 原来 <|image_pad|> 位置的无意义嵌入，现在被替换为真实图像语义

# Step 5: B-Rep 同理（新增逻辑）
brep_embeds = brep_projector(brep_encoder(graphs))  # (N₂, 2048)
brep_mask = (input_ids == brep_token_id).unsqueeze(-1).expand_as(inputs_embeds)
inputs_embeds = inputs_embeds.masked_scatter(brep_mask, brep_embeds)

# Step 6: 送入 LLM（注意：此时不再传 input_ids，直接传 inputs_embeds）
output = llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, ...)
```

**为什么这个方法有效？**

- LLM 在处理 `inputs_embeds` 时，每个位置的向量都是独立的——它不知道也不关心某个位置的向量是来自文本 Embedding 表，还是来自 ViT，还是来自 UV-Net
- 关键在于：通过大量训练，LLM 的注意力层会学到如何将不同来源的向量"融合"理解
- 图像/B-Rep 位置的向量与相邻文本向量的注意力分数，决定了模型如何"结合"三维信息和文字问题

> **这段是讲原理。** 在 ms-swift 中，上面"取嵌入 → 注入图像 → 注入 brep → 喂 LLM"的逻辑**不写在模型的 `forward` 里**，而是拆在两处：
> - **训练时**：在 `Template._post_encode`（一个 forward-pre-hook）里完成，最终返回 `inputs_embeds`（见 7.7 节）；
> - **推理时**：在模型 forward 的补丁里完成（见 7.8 节）。
>
> 第 4–5 章建立直觉，照着实现请看第 7 章。

### 5.3 B-Rep token 数量的设计

与图像不同，B-Rep 的"分辨率"（面的数量）变化极大：简单零件可能只有 10 个面，复杂零件可能有 500+ 个面。

**策略选择：**

| 策略 | 做法 | 优点 | 缺点 |
|------|------|------|------|
| 动态长度 | 每个面对应一个 token，面数=token数 | 保留全部信息 | 长序列增加 LLM 计算量 |
| 固定截断 | 只取前 K 个面（如 K=64） | 计算量固定 | 丢失信息 |
| 全局池化 | 所有面特征求平均，1 个 token | 计算最省 | 丢失空间分布信息 |
| **分层池化（推荐）** | 按几何类型分组聚合，取 M 个代表性 token | 平衡信息与效率 | 需要设计聚合方式 |

**验证阶段建议**：先用动态长度（保留全部 face token），配合 `max_length` 截断保证显存安全，跑通流程后再考虑优化。

---

## 6. 三阶段训练策略详解

### 6.1 为什么要分三个阶段？

直接端到端训练所有参数会遇到两个问题：

1. **梯度不稳定**：BrepProjector 是随机初始化的，初期输出是噪声，这个噪声梯度会破坏已经收敛好的 LLM 和 ViT 参数
2. **数据效率低**：三模态数据（图+B-Rep+文本）稀缺，用少量数据端到端训练大模型容易过拟合

分阶段训练的逻辑：**先学会"感知"（编码器），再学会"连接"（投影器），最后学会"理解"（LLM 对齐）。**

### 6.2 阶段一：编码器预训练

```
目的: 让 UV-Net 学会提取有意义的几何特征
训练对象: 仅 UV-Net（brep_encoder.*）
冻结: ViT、BrepProjector、LLM 全部冻结
任务: 面分割（判断每个 Face 是平面/柱面/锥面/NURBS面/...）
数据: MFCAD（8000+ 零件）、Fusion360（8000+ 零件）
数量级: ~100 epoch，使 loss 收敛

原理:
  面分割是一个有标签的监督任务，能直接驱动 UV-Net 学习
  区分几何类型意味着网络学到了面的本质几何属性
  这与下游任务（理解零件结构）高度相关
```

**UV-Net 预训练是独立于 ms-swift 框架的**，直接运行 UV-Net 官方代码即可：

```bash
# UV-Net 官方训练命令（在 UV-Net repo 目录下）
python train.py \
  --dataset_path /data/mfcad \
  --task segmentation \
  --epochs 100 \
  --batch_size 32 \
  --lr 0.001 \
  --output_dir checkpoints/uvnet_pretrained
```

训练完成后，保存 `brep_encoder` 的权重，在后续阶段加载。

### 6.3 阶段二：Projector 对齐训练

```
目的: 让 BrepProjector 学会把几何特征向量映射到 LLM 语义空间
训练对象: 仅 BrepProjector（brep_projector.*）
冻结: UV-Net（保持几何特征提取能力）、ViT、LLM 全部冻结
任务: B-Rep ↔ 文本配对描述
数据: B-Rep 文件 + 对应的文本描述（如"这是一个有3个平面孔的轴类零件"）
数量级: 1-2 epoch

原理:
  类似 CLIP 的对比学习思路——强迫投影器输出的向量与文本描述语义一致
  LLM 冻结意味着 LLM 不会遗忘已有知识，只是被动"接收"新的几何向量
  这一阶段相当于给 LLM "装了一个接口"

  本质上是在回答：UV-Net 第 i 维特征，对应 LLM 语义空间里的哪个方向？
```

**阶段二训练配置（ms-swift）：**

```bash
# UV-Net 预训练权重通过环境变量传给 Loader（见 7.6 节代码）
export UVNET_CKPT=checkpoints/uvnet_pretrained/best.pth
# brep 专用占位 token <|brep_pad|> 由 Loader 自动 add_special_tokens 注册，无需手工指定 id
```

```yaml
# stage2_projector_align.yaml
model_type: qwen3_vl_brep
model_id_or_path: Qwen/Qwen3-VL-2B-Instruct

# 冻结策略：只训练 BrepProjector
freeze_vit: true      # 冻结 model.visual.* (含 merger) + brep_encoder.*
freeze_aligner: true  # 默认值，冻结 aligner 组（merger 已被上行覆盖，冗余但必须显式设置）
freeze_llm: true      # 冻结 LLM
# brep_projector 未注册到任何组 → 不受上述三个 flag 影响 → 唯一可训练参数 ✓

dataset: data/brep_text_pairs.jsonl
num_train_epochs: 2
per_device_train_batch_size: 4
learning_rate: 2e-4
lr_scheduler_type: cosine
```

> 训练启动后，**第一件事就是核对可训练参数**（对应 11.6 节第 6 步）：
> ```python
> for n, p in model.named_parameters():
>     if p.requires_grad:
>         print(n)   # 阶段二应当只打印出 brep_projector.* 这一组
> ```

### 6.4 阶段三：三模态联合指令微调

```
目的: 让整个模型学会根据"图+B-Rep+文本指令"生成正确回答
训练对象: BrepProjector + LLM（用 LoRA）
冻结: ViT、UV-Net 冻结（已收敛，不再需要更新）
     ViT Projector（merger）也冻结（保持图像理解能力）
任务: 指令跟随（问答、生成、描述）
数据: 三模态指令数据 = B-Rep + 图纸 + 文本指令 + 回答
     其中混入 30-50% 的原始图文数据，防止遗忘图像理解能力
数量级: 1-2 epoch

原理:
  LoRA 的作用: 用极少参数（0.1%）适应性更新 LLM，在获得新能力的同时
  保留原有文本/图像能力（遗忘灾难的对策）

  混入原始图文数据: 防止模型因为只见三模态数据而"遗忘"如何处理纯图像输入

  BrepProjector 继续更新: 因为阶段二的对齐是粗粒度的（B-Rep→描述），
  阶段三的指令微调数据能进一步细化投影器的映射质量
```

**阶段三训练配置（ms-swift）：**

```bash
export UVNET_CKPT=checkpoints/uvnet_pretrained/best.pth
# 阶段三图+brep 并存。专用 token <|brep_pad|> 与 image_token 各持不同 id，
# 注入互不干扰（见 7.7 节要点1）。token 由 Loader 自动注册，无需手工指定。
```

```yaml
# stage3_trimodal_sft.yaml
model_type: qwen3_vl_brep
model_id_or_path: output/stage2_checkpoint

# 冻结策略
freeze_vit: true      # 冻结 model.visual.* (含 merger) + brep_encoder.*
freeze_aligner: true  # 必须显式设为 true！
                      # 若设为 false，else 分支会把 model.visual.merger 加入
                      # trainable_parameters，覆盖 freeze_vit 的冻结，导致
                      # ViT 投影器意外解冻。
freeze_llm: false     # LLM 不整体冻结，通过 LoRA 局部更新
# brep_projector 未注册到任何组 → 可训练 ✓

# LoRA 配置（只更新 LLM 的 Q/K/V/O 和 FFN 的部分参数）
use_lora: true
lora_rank: 64
lora_alpha: 16
lora_dropout: 0.05
lora_target_modules: all-linear   # 所有线性层都加 LoRA

dataset:
  - data/trimodal_instruction.jsonl    # 三模态指令数据（50%）
  - data/qwen3_vl_original.jsonl      # 原始图文数据（30%）
  - data/text_only.jsonl              # 纯文本数据（20%）

num_train_epochs: 2
per_device_train_batch_size: 2
gradient_accumulation_steps: 8       # 等效 batch=16
learning_rate: 2e-4
max_length: 4096
```

### 6.5 三阶段总结对比

```
阶段一（独立）      阶段二（ms-swift）    阶段三（ms-swift）
─────────────────  ───────────────────  ─────────────────────
UV-Net 预训练       Projector 对齐        联合指令微调
      ↓                   ↓                     ↓
 学会"感知"几何     学会"翻译"到LLM空间    学会"理解"三模态
      ↓                   ↓                     ↓
  ~100 epoch           1-2 epoch             1-2 epoch
  MFCAD数据         B-Rep↔文本配对        三模态指令数据
 仅UV-Net更新       仅Projector更新      Projector+LLM(LoRA)
```

---

## 7. 完整改造步骤与代码

### 7.1 Step 0：环境准备

```bash
# 安装 OpenCASCADE Python 绑定（用于读取 STEP/BREP 文件）
conda install -c conda-forge pythonocc-core

# 安装 occwl（UV-Net 官方使用的 OCC 封装库）
pip install occwl

# 安装 DGL（图神经网络框架，UV-Net 依赖）
# 根据你的 CUDA 版本选择对应链接
pip install dgl -f https://data.dgl.ai/wheels/torch-2.x/cu121/repo.html

# 克隆 UV-Net 仓库，复制核心代码
git clone https://github.com/AutodeskAILab/UV-Net.git
cp -r UV-Net/uvnet swift/model/models/uvnet/
```

### 7.2 Step 1：新增常量定义

**编辑 `swift/model/constant.py`**，在 `MLLMModelType` 中添加：

```python
class MLLMModelType:
    # ... 已有 ...
    qwen3_vl = 'qwen3_vl'
    qwen3_vl_brep = 'qwen3_vl_brep'    # 新增
```

**编辑 `swift/template/constant.py`**，在 `MLLMTemplateType` 中添加：

```python
class MLLMTemplateType:
    # ... 已有 ...
    qwen3_vl = 'qwen3_vl'
    qwen3_vl_brep = 'qwen3_vl_brep'    # 新增
```

### 7.3 Step 2：实现 BrepEncoder 模块

**新建文件 `swift/model/models/brep_encoder.py`**：

```python
"""
BrepEncoder: 将 B-Rep 文件（STEP/BREP）编码为 per-face 特征向量序列。
使用 UV-Net 作为底层 GNN 编码器。

数据流：
  STEP 文件 → (OCC解析) → DGL 异构图 → (UV-Net GNN) → (N_faces, encoder_dim) 特征矩阵
"""
import torch
import torch.nn as nn
from typing import Optional


class UVNetEncoder(nn.Module):
    """
    封装 UV-Net，对外接口：输入 DGL 异构图，输出 per-face 特征。

    参数：
        in_channels: UV-grid 特征维度（面节点默认7，对应3坐标+3法向+1掩码）
        hidden_dim:  GNN 中间层维度
        output_dim:  最终 per-face 特征维度（后接 BrepProjector 映射到 LLM 空间）
    """

    def __init__(self, in_channels: int = 7, hidden_dim: int = 64, output_dim: int = 256):
        super().__init__()
        from .uvnet.networks import UVNetSegmentation

        # UV-Net 原始设计用于分割任务，我们去掉分割头，只保留 encoder 部分
        # 具体调整：把 num_classes 设为 output_dim，让"分割头"变成特征输出层
        self.uvnet = UVNetSegmentation(
            in_channels=in_channels,
            num_classes=output_dim,      # 复用为特征维度
            crv_in_channels=6,           # 边节点的 UV-grid 维度
            crv_emb_dim=hidden_dim,
            graph_emb_dim=hidden_dim,
        )
        self.output_dim = output_dim

    def forward(self, graphs) -> torch.Tensor:
        """
        输入: dgl.DGLHeteroGraph（batch 后的多个零件的图）
        输出: (total_faces, output_dim) — 每个面一行特征

        注意: total_faces 是 batch 内所有零件面数之和，不是固定值
        """
        face_features = self.uvnet(graphs)   # (total_faces, output_dim)
        return face_features


class BrepProjector(nn.Module):
    """
    两层 MLP，把 UV-Net per-face 特征映射到 LLM 的语义空间。

    结构与 Qwen3-VL 的 visual.merger（VisionPatchMerger）保持一致：
    LayerNorm → Linear → GELU → Linear

    参数：
        input_dim:  UV-Net 输出维度（与 UVNetEncoder.output_dim 对应）
        output_dim: LLM hidden_size（Qwen3-VL-2B 为 2048）
        hidden_dim: 中间层维度
    """

    def __init__(self, input_dim: int = 256, output_dim: int = 2048, hidden_dim: int = 1024):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, face_features: torch.Tensor) -> torch.Tensor:
        """
        输入:  (N, input_dim)  — N 个面的特征
        输出:  (N, output_dim) — 映射到 LLM hidden size 的特征
        """
        return self.proj(face_features)
```

### 7.4 Step 3：让框架识别 `brep` 媒体类型（框架级改动，不可省略）

> ms-swift 把支持的媒体类型硬编码为 `images / videos / audios`。`brep` 是新媒体类型，要被框架识别、加载、并最终注入，需要改动三个文件：数据输入解析（`template_inputs.py`）、媒体标签识别（`base.py`）、数据集预处理（`core.py`）。本节一次说清，是后续一切的前提。

**编辑 `swift/template/template_inputs.py`**，对 `StdTemplateInputs` 做三处改动：

```python
@dataclass
class StdTemplateInputs:
    ...
    images: List[Union[str, Image.Image]] = field(default_factory=list)
    videos: List[str] = field(default_factory=list)
    audios: List[str] = field(default_factory=list)
    breps: List[str] = field(default_factory=list)     # 【新增】B-Rep 文件路径列表
    objects: Dict[str, Any] = field(default_factory=dict)
    ...

    def __post_init__(self):
        ...
        # 【新增】保证 breps 是 list
        if self.breps and not isinstance(self.breps, (list, tuple)):
            self.breps = [self.breps]

    @property
    def is_multimodal(self):
        # 【修改】把 breps 纳入多模态判定，否则纯 brep 样本不会触发 _post_encode 钩子
        return bool(self.images or self.audios or self.videos or self.objects or self.breps)

    @staticmethod
    def remove_messages_media(messages: Messages) -> Dict[str, Any]:
        # 【修改】res 初始化时加入 'breps'，否则遇到 brep 类型会 KeyError
        res = {'images': [], 'audios': [], 'videos': [], 'breps': []}
        for message in messages:
            content = message['content']
            if isinstance(content, str):
                continue
            ...
            for item in content:
                key: str = item['type']        # 'brep'
                value = item.get(key)
                if key == 'text':
                    new_content += value
                    continue
                if key.endswith('_url'):
                    key = key[:-len('_url')]
                new_content += f'<{key}>'       # 文本里留下 <brep> 占位标记
                if isinstance(value, dict):
                    value = value['url']
                if value:
                    res[f'{key}s'].append(value)   # 'brep' → res['breps']
            message['content'] = new_content
        return res
```

**原理说明**：
- `remove_messages_media` 把消息里的 `{"type":"brep","brep":"x.step"}` 抽走，在文本中留下一个 `<brep>` 标记，并把路径收集进 `res['breps']`。
- `from_dict` 会把 `res['breps']` 透传给 `StdTemplateInputs.breps`（已有的通用逻辑，无需改动）。
- 文本里的 `<brep>` 标记，会在 Template 的 `replace_tag` 阶段被替换成真正的占位 token 序列（见 7.7 节）。

> **关于 `breps` 字段命名**：必须与 `remove_messages_media` 里 `res[f'{key}s']` 拼出来的 key 一致。`brep` + `s` = `breps`，因此字段名固定为 `breps`。

**编辑 `swift/template/base.py`**：让 `<brep>` 标签被框架识别。

ms-swift 用一个硬编码的特殊标签列表识别媒体占位符并触发 `replace_tag`；`<brep>` 不在其中，必须加入，否则文本里的 `<brep>` 不会被切分、`replace_tag('brep', ...)` 也不会被调用：

```python
class Template:
    # 约 line 56：把 <brep> 加进特殊标签列表
    special_tokens = ['<image>', '<video>', '<audio>', '<bbox>', '<ref-object>',
                      '<cot-process>', '<start-image>', '<brep>']      # 【新增 <brep>】

    # _add_default_tags（约 line 1052）：当 content 缺 <brep> 标签时，按 breps 数量自动补全。
    # 把 'brep' 加进媒体类型循环：
    def _add_default_tags(self, inputs):
        ...
        for media_type in ['image', 'audio', 'video', 'brep']:        # 【新增 'brep'】
            media_key, media_tag = f'{media_type}s', f'<{media_type}>'
            ...
```

**编辑 `swift/dataset/preprocessor/core.py`**：让顶层 `breps` 列不被数据集预处理丢弃。

数据集预处理只保留 `standard_keys` 中登记的列，顶层自定义 `breps` 会被直接丢掉，必须把它登记为标准媒体列：

```python
# 约 line 24：把 'breps' 加入媒体键白名单（standard_keys 会据此自动包含 breps）
_pair_keys = ['messages', 'images', 'videos', 'audios', 'breps', 'tools', 'objects']   # 【新增 'breps'】

class RowPreprocessor:
    @staticmethod
    def _cast_mm_data(row: Dict[str, Any]) -> None:
        ...
        for key in ['videos', 'audios', 'breps']:    # 【新增 'breps'】把单个 str 归一为 list
            mm_data = row.get(key)
            if mm_data is None:
                continue
            elif isinstance(mm_data, str):
                row[key] = [mm_data]
```

> **三处缺一不可**：`template_inputs.py` 让 brep 进入数据结构；`base.py` 让 `<brep>` 标签被识别并触发占位；`core.py` 让顶层 `breps` 列不在数据集层被丢弃。这三处共同构成"brep 成为一等媒体类型"的框架基座。

接着，第 7.3 节的 `UVNetEncoder` 需要补一个 `dtype` 属性，供 `_post_encode` 做精度对齐时使用：

```python
class UVNetEncoder(nn.Module):
    ...
    @property
    def dtype(self):
        # 返回第一个参数的 dtype，供注入时 brep_embeds 与 LLM hidden 对齐
        return next(self.parameters()).dtype
```

### 7.5 Step 4：注册模型架构

> **前提**：下面注册的参数路径（`model.visual`、`brep_encoder` 等）能够生效，依赖于 Step 5 采用"**不包装模型、直接把 `brep_encoder`/`brep_projector` 挂到原模型上**"的做法。这样原模型的 `model.visual.*`、`model.language_model.*` 路径保持不变，新挂的子模块就叫 `brep_encoder.*`、`brep_projector.*`。这是第 11.2 节风险 1 的修正——绝不能用外层 `nn.Module` 包装，否则所有参数名会多一层前缀，导致 `freeze_*` 的 `startswith` 前缀匹配全部失效。

**编辑 [`swift/model/model_arch.py`](swift/model/model_arch.py)**：

在 `MLLMModelArch` 类中添加：

```python
class MLLMModelArch:
    # ... 已有字段 ...
    qwen3_vl = 'qwen3_vl'
    qwen3_vl_brep = 'qwen3_vl_brep'   # 新增
```

在文件末尾追加注册：

```python
register_model_arch(
    MultiModelKeys(
        MLLMModelArch.qwen3_vl_brep,
        language_model=['model.language_model', 'lm_head'],
        aligner=[
            'model.visual.merger',               # ViT Projector（原有）
            'model.visual.deepstack_merger_list', # Deepstack Projector（原有）
            # 注意：brep_projector 故意不在此处注册，原因见下方说明
        ],
        vision_tower=[
            'model.visual',   # ViT 视觉编码器（原有）
            'brep_encoder',   # UV-Net B-Rep 编码器（新增）
        ],
    ))
```

**为什么 `brep_projector` 不能放进 `aligner` 组？**

这是一个关键的设计决策，需要理解 ms-swift 冻结机制的实际逻辑才能看出问题所在。

查看 `swift/arguments/tuner_args.py` 中的实际实现：

```python
if self.freeze_aligner:
    self.freeze_parameters += model_arch.aligner    # 冻结
else:
    self.trainable_parameters += model_arch.aligner  # 主动标记为可训练！
```

两个关键事实：
1. `freeze_aligner` 的**默认值是 `True`**。
2. `else` 分支并非"什么都不做"，而是主动将 aligner 组的参数加入 `trainable_parameters`，这会**覆盖** `freeze_vit` 已经施加的冻结。

这导致两个无法调和的矛盾：

| 阶段 | 需要的状态 | 若 brep_projector 在 aligner 组 |
|------|-----------|-------------------------------|
| 阶段二 | brep_projector **可训练**，merger **冻结** | `freeze_aligner=true`（默认）→ brep_projector 也被冻结 ❌ |
| 阶段三 | brep_projector **可训练**，merger **冻结** | `freeze_aligner=false` → merger 被主动标记为可训练（覆盖 freeze_vit）❌ |

无论 `freeze_aligner` 取何值，都不能同时满足"brep_projector 可训练、merger 冻结"的需求。

**正确做法：`brep_projector` 不注册到任何组。**

不在任何组中注册的参数，既不会被 `freeze_vit/aligner/llm` 冻结，也不会被 `else` 分支主动标记为 trainable——它处于"默认可训练"状态，仅在所有已注册组都被处理完后，作为剩余参数参与训练。

这样三阶段的冻结逻辑就变得简洁而正确：

```
两个阶段均使用：freeze_vit=true, freeze_aligner=true（默认）
─────────────────────────────────────────────────────────────
freeze_vit=true  → 冻结 model.visual.* 和 brep_encoder.*
                   （包含 merger，因为 model.visual.merger ⊂ model.visual）
freeze_aligner=true → 冻结 aligner 组（merger 已被上行冻结，此处为冗余但无害）

brep_projector 不在任何组 → 始终可训练
─────────────────────────────────────────────────────────────
阶段二额外加：freeze_llm=true → 冻结 LLM（brep_projector 是唯一可训练参数）
阶段三不加：  freeze_llm=false + LoRA → LLM 通过 LoRA 训练
```

> **切记**：阶段三不能设 `freeze_aligner: false`，否则 `else` 分支会把 `model.visual.merger` 加入 trainable，覆盖 `freeze_vit` 对整个 `model.visual` 的冻结，导致 ViT 投影器被意外解冻。

### 7.6 Step 5：实现 ModelLoader

> **核心修正**：不再包装模型，而是把 `brep_encoder` / `brep_projector` 作为新属性**直接挂载到原始 Qwen3-VL 模型实例上**。这样：
> - 原模型所有参数路径不变（`model.visual.*`、`model.language_model.*` 照旧），`freeze_*` 的前缀匹配正常工作；
> - 新子模块的参数路径就是 `brep_encoder.*`、`brep_projector.*`，与 Step 4 注册一致；
> - 原模型仍是 `PreTrainedModel`，`save_pretrained` / `generate` / PEFT 注入等全部不受影响。

**在 [`swift/model/models/qwen.py`](swift/model/models/qwen.py) 末尾追加**：

```python
class Qwen3VLBrepLoader(Qwen3VLLoader):
    """
    加载 Qwen3-VL，并把 B-Rep 编码器/投影器挂载上去（不包装、不改变原参数路径）。

    加载流程：
    1. 调用父类 Qwen3VLLoader 加载原始 Qwen3-VL（ViT + LLM）
    2. 新增专用占位 token <|brep_pad|> 并安全 resize embedding
    3. 直接给模型实例挂 brep_encoder / brep_projector 两个子模块
    4. 若提供了预训练 UV-Net 权重，加载进 brep_encoder
    """

    BREP_TOKEN = '<|brep_pad|>'   # 新增的专用占位 token（字面值）

    def get_model(self, model_dir: str, config, processor, model_kwargs):
        import torch
        from .brep_encoder import UVNetEncoder, BrepProjector

        # 1. 加载基础 Qwen3-VL 模型（这就是最终返回的模型，不做任何包装）
        model = super().get_model(model_dir, config, processor, model_kwargs)
        tokenizer = processor.tokenizer

        # 2. 新增专用 brep 占位 token，并安全地 resize embedding（见下方"维度一致性"说明）
        #    - 首训（从原始 Qwen3-VL 加载）：token 不存在 → 新增 → resize → 初始化新行
        #    - 续训（从 stage2/stage3 ckpt 加载）：token 已在 tokenizer 里 → 不新增 →
        #      此时模型 embedding 尺寸已是扩过的，下面的 resize 为 no-op，天然一致
        num_added = tokenizer.add_special_tokens(
            {'additional_special_tokens': [self.BREP_TOKEN]})
        if num_added > 0:
            old_num = model.get_input_embeddings().weight.shape[0]
            model.resize_token_embeddings(len(tokenizer))   # tied weights 会一起 resize
            # 新增行默认随机初始化；改为"已有 embedding 的均值"，数值更稳
            with torch.no_grad():
                emb = model.get_input_embeddings().weight
                emb[old_num:] = emb[:old_num].mean(dim=0, keepdim=True)
            # 同步写回 config.vocab_size，保证 save_pretrained 存出的配置与权重一致
            if hasattr(model.config, 'text_config'):
                model.config.text_config.vocab_size = len(tokenizer)
            model.config.vocab_size = len(tokenizer)
            logger.info(f'[brep] added {self.BREP_TOKEN}, resized vocab {old_num} -> {len(tokenizer)}')

        model.brep_token_id = tokenizer.convert_tokens_to_ids(self.BREP_TOKEN)

        # 3. 直接挂载子模块。注意：要 .to() 到与模型一致的 device / dtype
        brep_cfg = getattr(config, 'brep_encoder_config', {}) or {}
        out_dim = brep_cfg.get('output_dim', 256)
        llm_hidden = model.config.text_config.hidden_size
        device, dtype = model.device, model.dtype

        model.brep_encoder = UVNetEncoder(output_dim=out_dim).to(device)
        model.brep_projector = BrepProjector(
            input_dim=out_dim,
            output_dim=llm_hidden,
            hidden_dim=brep_cfg.get('projector_hidden_dim', 1024),
        ).to(device=device, dtype=dtype)

        # 4. 加载阶段一预训练好的 UV-Net 权重
        uvnet_ckpt = getattr(config, 'uvnet_checkpoint', None) or os.environ.get('UVNET_CKPT')
        if uvnet_ckpt:
            state_dict = torch.load(uvnet_ckpt, map_location='cpu')
            # UV-Net 预训练权重可能带 'uvnet.' 前缀，做一次兼容剥离
            if not any(k.startswith('uvnet.') for k in state_dict):
                state_dict = {f'uvnet.{k}': v for k, v in state_dict.items()}
            missing, unexpected = model.brep_encoder.load_state_dict(state_dict, strict=False)
            logger.info(f'[brep_encoder] loaded UV-Net ckpt, missing={len(missing)}, unexpected={len(unexpected)}')

        return model


register_model(
    ModelMeta(
        MLLMModelType.qwen3_vl_brep,
        [
            ModelGroup([
                Model('your-org/Qwen3-VL-2B-Brep', 'your-org/Qwen3-VL-2B-Brep'),
            ]),
        ],
        TemplateType.qwen3_vl_brep,
        Qwen3VLBrepLoader,
        model_arch=ModelArch.qwen3_vl_brep,
        architectures=['Qwen3VLForConditionalGeneration'],  # 复用原架构名，因为模型类没变
        tags=['vision', 'brep', '3d'],
    ))
```

**占位 token 方案：新增专用 token `<|brep_pad|>`**

brep 与 image 各用各的 token id，`_post_encode` 里图像注入（按 `image_token_id`）和 brep 注入（按 `brep_token_id`）互不干扰——这是阶段三图文 brep 并存时**必须**的（见 7.7 节要点 1）。

新增专用 token 有三个关键正确性处理：

1. **tied weights**：Qwen3-VL 的 `lm_head` 与 `embed_tokens` 权重绑定。`resize_token_embeddings` 会自动把两者一起扩，无需手工同步。
2. **新行初始化**：默认随机初始化的新 embedding 行噪声较大；虽然 brep 位置在前向时会被 `masked_scatter` 覆盖，但用"已有 embedding 均值"初始化更稳妥（万一有样本无 brep）。
3. **存档/重载维度一致性**：
   - 首训从原始 Qwen3-VL 加载 → 新增 + resize + 写回 `config.vocab_size` → 训练 → `save_pretrained` 存出扩过的权重 + 更新后的 config + 带新 token 的 tokenizer；
   - 续训从该 ckpt 加载 → `from_pretrained` 按扩过的 `vocab_size` 正确加载权重 → loader 里 `add_special_tokens` 发现 token 已存在（`num_added==0`）→ 跳过 resize → **维度天然一致**；
   - 关键就是首训时务必把 `config.vocab_size`（含 `text_config.vocab_size`）一并写回，否则存档配置与权重对不上，重载 `from_pretrained` 会维度不匹配报错。

> **注意**：`architectures` 仍写 `Qwen3VLForConditionalGeneration`——因为没有定义新的模型类，只是给原模型挂了子模块，模型类本身不变。

### 7.7 Step 6：实现 Template（核心：注入发生在这里）

> Template 要做四件事，每件都对应 ms-swift 既有机制，不要绕开框架自己实现：
> 1. **`replace_tag`**：把文本里的 `<brep>` 标记换成 1 个占位 token；
> 2. **`_encode`**：用框架的 `_extend_tokens` 把这 1 个占位 token 按"面数"铺开成 N 个，**自动同步 labels / loss_scale**；同时把 DGL 图存进 encoded；
> 3. **`_post_encode`**：训练时计算 `inputs_embeds`，先让父类完成图像注入，再把 brep 特征 masked_scatter 进去；
> 4. **`_data_collator_mm_data`**：用 `dgl.batch` 把一个 batch 的图合并。

**在 [`swift/template/templates/qwen.py`](swift/template/templates/qwen.py) 中添加**：

```python
def _load_brep_as_dgl_graph(brep_path: str):
    """
    B-Rep 文件 → DGL 异构图（UV-Net 标准输入格式）。
    优先加载离线预处理好的 .bin（强烈推荐，见 8.7 节），否则现场用 OCC 解析。
    """
    import os
    import dgl

    bin_path = brep_path.rsplit('.', 1)[0] + '.bin'
    if os.path.exists(bin_path):
        graphs, _ = dgl.load_graphs(bin_path)
        return graphs[0]

    # 现场解析（慢，仅用于调试）。生产务必走离线 .bin
    from occwl.io import load_step
    from occwl.graph import face_adjacency
    solid = next(load_step(brep_path).solids())
    return face_adjacency(solid)   # 需保证返回的图已带 face/edge 的 'x' 特征


class Qwen3VLBrepTemplate(Qwen3VLTemplate):
    """三模态 Template：在 Qwen3VLTemplate 基础上增加对 B-Rep 的支持。"""

    brep_token = '<|brep_pad|>'   # 专用占位 token 字面值，与 Loader 的 BREP_TOKEN 一致

    # 占位 token 的 id：直接查 tokenizer（该 token 已由 Loader 用 add_special_tokens 注册）。
    # _encode 铺开、_post_encode 匹配、Loader 设的 model.brep_token_id 三处必须是同一个 id。
    @property
    def brep_token_id(self):
        return self.processor.tokenizer.convert_tokens_to_ids(self.brep_token)

    # ---- 1. 文本占位：把 <brep> 换成 1 个占位 token ----
    def replace_tag(self, media_type, index, inputs):
        if media_type == 'brep':
            # 先放 1 个占位 token，真正的"按面数铺开"在 _encode 里用 _extend_tokens 完成
            return [self.brep_token]
        return super().replace_tag(media_type, index, inputs)

    # ---- 2. 编码：铺开占位 token + 读图 ----
    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)          # 先完成文本 + 图像的标准编码

        brep_files = inputs.breps
        if not brep_files:
            return encoded

        import dgl
        graphs, face_counts = [], []
        for brep_path in brep_files:
            g = _load_brep_as_dgl_graph(brep_path)
            graphs.append(g)
            face_counts.append(g.num_nodes('face'))

        # 用框架机制把"1 个 brep 占位 token"铺开成"face_count 个"，
        # labels / loss_scale / mm_mask 会被 _extend_tokens 自动同步扩展。
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        mm_mask = [False] * len(input_ids)

        idx_list = findall(input_ids, self.brep_token_id)   # 找到所有 brep 占位 token 的位置
        assert len(idx_list) == len(face_counts), \
            f'brep 占位符数({len(idx_list)}) 与 brep 文件数({len(face_counts)}) 不一致'

        def _get_new_tokens(i):
            # 第 i 个 brep → 用 face_counts[i] 个占位 token 填充
            return [self.brep_token_id] * face_counts[i]

        input_ids, labels, loss_scale, mm_mask = self._extend_tokens(
            input_ids, labels, loss_scale, idx_list, _get_new_tokens, mm_mask=mm_mask)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        # DGL 图先合并成一个，存进 encoded；data_collator 再跨样本合并
        encoded['brep_graphs'] = dgl.batch(graphs)
        return encoded

    # ---- 3. 注入：训练时把 brep 特征写进 inputs_embeds ----
    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training:
            return inputs

        # 3a. 先让父类完成文本 embedding + 图像 masked_scatter，拿到 inputs_embeds
        res = super()._post_encode(model, inputs)
        inputs_embeds = res['inputs_embeds']

        # 3b. B-Rep 注入
        brep_graphs = inputs.get('brep_graphs')
        if brep_graphs is not None:
            base_model = self.get_base_model(model)
            input_ids = inputs['input_ids']

            # DGL 图不是 Tensor，框架的 to_device 不会自动搬运，这里手动上卡
            brep_graphs = brep_graphs.to(inputs_embeds.device)

            face_feat = base_model.brep_encoder(brep_graphs)            # (total_faces, out_dim)
            brep_embeds = base_model.brep_projector(face_feat)          # (total_faces, hidden)
            brep_embeds = brep_embeds.to(inputs_embeds.device, inputs_embeds.dtype)

            brep_mask = (input_ids == base_model.brep_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(brep_mask.to(inputs_embeds.device), brep_embeds)

        return {'inputs_embeds': inputs_embeds}

    # ---- 4. 批处理：跨样本合并 DGL 图 ----
    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)   # 保留 pixel_values / grid_thw 等
        brep_graphs = [b['brep_graphs'] for b in batch if b.get('brep_graphs') is not None]
        if brep_graphs:
            import dgl
            res['brep_graphs'] = dgl.batch(brep_graphs)
        return res


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_vl_brep,
        template_cls=Qwen3VLBrepTemplate,
        default_system=None,
        thinking_prefix='<think>\n',   # 与原 qwen3_vl 注册保持一致
    ))
```

> **所需 import**：`findall`、`get_env_args` 在 `qwen.py` 模板文件中已导入（`from ..utils import ... findall`、`from swift.utils import get_env_args`）；推理补丁里的 `MethodType` 在模型文件 `qwen.py` 中也已使用。直接复用即可，无需新增导入。

**几个必须理解的要点**：

1. **占位 token id 的一致性**：`_encode` 里铺开用的 `self.brep_token_id`、`_post_encode` 里匹配用的 `base_model.brep_token_id`、Loader 里设的 `model.brep_token_id`，三者必须是同一个 id。本方案统一用专用 token `<|brep_pad|>`，三处都从 tokenizer 查这同一个字面值，天然一致。
   > 专用 token 让 brep 与 image 各持不同 id：父类 `_post_encode` 按 `image_token_id` 注入图像、本类按 `brep_token_id` 注入 brep，两者 mask 互不相交，阶段二/阶段三逻辑一致，无需分情况处理。

2. **注入顺序**：先 `super()._post_encode`（图像，按 `image_token_id`），后 brep（按 `brep_token_id`）。两者写的是 `inputs_embeds` 的不同位置（mask 不相交），互不覆盖。

3. **`face_counts` 与占位 token 数严格相等**：`_extend_tokens` 用 `face_counts[i]` 铺开，`_post_encode` 里 `brep_embeds` 行数 = 图的总 face 数。两者来自同一个 `g.num_nodes('face')`，因此天然对齐——前提是预处理 `.bin` 里的面数与 UV-Net 前向输出的面数一致。

### 7.8 Step 7：推理路径的 forward 注入补丁（生成时需要）

`_post_encode` 钩子只在**训练**时生效（`generate_context` 会在生成前移除该钩子）。因此**推理/生成时**，B-Rep 的注入必须由模型的 forward 承担。参考 ms-swift 对 Qwen3-VL 的 `_compat_qwen3_vl_mixed_data` 补丁思路（`swift/model/models/qwen.py:990`），在 Loader 里给模型的内层 `model.model.forward` 打一个补丁：

```python
def _patch_brep_forward(model):
    """让 model.model.forward 在收到 brep_graphs 时，把 brep 特征注入 inputs_embeds。
    仅用于推理路径；训练路径由 Template._post_encode 处理。"""
    inner = model.model            # Qwen3VLModel
    if getattr(inner, '_brep_patched', False):
        return
    origin_forward = inner.forward

    def forward(self, input_ids=None, inputs_embeds=None, brep_graphs=None, **kwargs):
        if brep_graphs is not None:
            if inputs_embeds is None:
                inputs_embeds = self.language_model.embed_tokens(input_ids)
            brep_graphs = brep_graphs.to(inputs_embeds.device)
            feat = model.brep_encoder(brep_graphs)
            brep_embeds = model.brep_projector(feat).to(inputs_embeds.device, inputs_embeds.dtype)
            mask = (input_ids == model.brep_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(mask, brep_embeds)
            input_ids = None   # 已转成 embeds，避免下游重复 embedding
        return origin_forward(input_ids=input_ids, inputs_embeds=inputs_embeds, **kwargs)

    inner.forward = MethodType(forward, inner)
    inner._brep_patched = True
```

在 `Qwen3VLBrepLoader.get_model` 的 `return model` 之前调用 `_patch_brep_forward(model)` 即可。

> **为什么训练不能只靠这个 forward 补丁？** 训练时 ms-swift 的 `pre_forward_hook` 已经在 `_post_encode` 把 `input_ids` 换成 `inputs_embeds` 并 pop 掉 `input_ids`，此时 forward 补丁里 `input_ids is None`、拿不到 brep mask。所以训练走 `_post_encode`、推理走 forward 补丁，两条路各司其职——与 ms-swift 处理 Qwen3-VL 的方式一致。

### 7.9 实施注意事项与最小验证清单

落地前需核实/注意以下工程点（不阻塞主流程，但不处理会在特定场景出问题）：

**A. UV-Net 接口需对照真实仓库核实**。7.3 节的 `UVNetSegmentation(...)` 构造参数、`face_adjacency(solid)` 的返回，是按 UV-Net 论文惯例写的。clone 官方仓库后需核对：类名与构造签名、forward 返回的是 per-face 特征还是 logits、构图函数是否直接产出带 `x` 特征的 DGL 异构图（官方预处理通常是独立脚本产出 `.bin`）。约定：加载的是 UV-Net backbone（GNN 主干，不含分割头），**特征维度契约以 backbone 输出为准**。

**B. 维度契约三处一致**。阶段一预训练 UV-Net 的 backbone 输出维度 = `UVNetEncoder(output_dim=256)` = `BrepProjector(input_dim=256)`。若阶段一用默认分割配置（输出维度=面类型数，如 8），与 256 不符，预训练权重无法加载——统一以 backbone 输出维度为准。

**C. 变长 face 数严格对齐**。`masked_scatter` 要求 `<|brep_pad|>` 占位 token 总数与 `brep_projector` 输出行数严格相等。两者都源于 `g.num_nodes('face')`，天然对齐——前提是**离线预处理 `.bin` 的面数，与训练时 UV-Net 前向输出的面数完全一致**（共用同一套 UV-grid 采样逻辑）。复杂零件（500+ face）会拉长序列，用 `max_brep_faces` 截断时必须同步截断图节点，否则又对不齐。

**D. dtype 混用**。LLM 通常 bf16/fp16，UV-Net（CNN+GNN）一般 fp32。注入前 `brep_embeds.to(inputs_embeds.dtype)`（代码已做）。若 GNN 算子在 bf16 autocast 下数值不稳，用 `torch.cuda.amp.autocast(enabled=False)` 包住 UV-Net 前向。

**E. DeepSpeed ZeRO-3**。`brep_encoder` 含 DGL 稀疏算子，在 ZeRO-3 参数分片下能否正常前向需实测（DGL 算子与 DeepSpeed hook 可能冲突）。**首版验证建议用单卡或 DDP，先不上 ZeRO-3。**

**F. 显存控制**。B-Rep token 数 = 面数，不固定。`attention_mask` 天然支持不等长序列（brep token 处为 1、padding 处为 0），无需特殊处理。显存敏感时在配置加 `max_length` 与 `max_brep_faces` 截断。

**最小验证清单**（按依赖顺序，每步通过再进行下一步）：

```
□ 0. template_inputs.py / base.py / core.py 三处框架改动已完成（否则数据加载即崩，见 7.4）
□ 1. 单个 STEP → DGL 图：图的 face 节点数 == OCC 解析的面数
□ 2. brep_encoder(graph) 在 CPU 上：输出 shape == (num_faces, 256)
□ 3. Template._encode：input_ids 中 <|brep_pad|> 数量 == num_faces，且 labels/loss_scale 等长
□ 4. _data_collator_mm_data：dgl.batch 后 face 总数 == 占位 token 总数
□ 5. _post_encode：brep_graphs 成功 .to(device)，masked_scatter 不报维度错
□ 6. 冻结核对：打印 requires_grad=True 的参数名，阶段二应只有 brep_projector.*
□ 7. 单步 forward：loss 不是 nan
□ 8. 过拟合测试：10 条数据训几十步，loss 能降到接近 0（验证注入链路真的在学）
□ 9. 推理：能根据 brep 输出有意义文本
```

> 第 6 步最容易"看起来在训、实际训错"——务必显式打印 requires_grad 核对，不要凭配置想当然。

---

## 8. 数据构造方法论

本章讲**如何把 STEP 文件批量合成为训练数据**：几何元数据提取 → 文本生成 → LLM 扩写 → 图纸渲染。

> **数据格式规范、目录组织、接入训练命令、数据校验清单**见 [`brep_dataset/README.md`](./brep_dataset/README.md)（含 5 条可运行示例）。本章不重复格式细节，只讲合成方法。

---

### 8.1 数据规划速览

三阶段的数据需求与格式规范见 [`brep_dataset/README.md`](./brep_dataset/README.md) 第 1 节。要点：阶段二只需「B-Rep + 几何描述」（无图纸，目标是让 BrepProjector 学会把 UV-Net 特征翻译进 LLM 语义空间）；阶段三需「图纸 + B-Rep + 多任务指令」并混入防遗忘数据。本章聚焦这些数据**怎么合成**。

---

### 8.2 阶段二数据合成：Projector 对齐数据

#### 8.2.1 合成思路

数据格式（标签风格）见 README 第 4 节。阶段二每条样本 = 1 个 B-Rep + 1 段几何描述；问题用固定通用提示即可，**多样化放在答案上**。下面讲答案怎么从 STEP 程序化合成：先提取结构化几何元数据，再由模板或 LLM 生成自然语言描述。

#### 8.2.2 前置步骤：从 B-Rep 提取几何元数据

数据合成的基础是从 B-Rep 文件中**程序化地提取结构化的几何信息**，这些信息将作为后续文本生成的输入。使用 OpenCASCADE（OCC）可以做到这一点：

```python
# scripts/extract_metadata.py
"""
从 STEP 文件提取几何元数据，输出 JSON 格式。
这是阶段二数据构造的第一步，所有文本生成都基于这个结构化信息。
"""
from collections import Counter
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import (
    GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone,
    GeomAbs_Sphere, GeomAbs_Torus, GeomAbs_BSplineSurface,
)
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTools import breptools
from occwl.io import load_step

SURFACE_TYPE_ZH = {
    GeomAbs_Plane:           "平面",
    GeomAbs_Cylinder:        "圆柱面",
    GeomAbs_Cone:            "圆锥面",
    GeomAbs_Sphere:          "球面",
    GeomAbs_Torus:           "环面",
    GeomAbs_BSplineSurface:  "自由曲面（B样条）",
}


def extract_metadata(step_path: str) -> dict:
    compound = load_step(step_path)
    solid = next(compound.solids())
    topo_shape = solid.topods_shape()

    # 1. 遍历所有面，统计面的类型分布
    face_type_list = []
    for face in solid.faces():
        adaptor = BRepAdaptor_Surface(face.topods_shape())
        zh_name = SURFACE_TYPE_ZH.get(adaptor.GetType(), "其他曲面")
        face_type_list.append(zh_name)
    type_counts = dict(Counter(face_type_list))

    # 2. 包围盒（零件整体尺寸）
    bbox = Bnd_Box()
    brepbndlib.Add(topo_shape, bbox)
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()

    # 3. 体积与表面积（物理量特征）
    vol_props = GProp_GProps()
    brepgprop.VolumeProperties(topo_shape, vol_props)

    surf_props = GProp_GProps()
    brepgprop.SurfaceProperties(topo_shape, surf_props)

    # 4. 统计边和顶点数量（反映拓扑复杂度）
    num_edges    = sum(1 for _ in solid.edges())
    num_vertices = sum(1 for _ in solid.vertices())

    # 5. 判断是否为回转体（所有面类型均为圆柱/锥/平面 → 很可能是轴类零件）
    rotation_types = {"圆柱面", "圆锥面", "球面", "环面", "平面"}
    is_likely_rotational = set(type_counts.keys()).issubset(rotation_types)

    return {
        "total_faces":          len(face_type_list),
        "face_types":           type_counts,
        "num_edges":            num_edges,
        "num_vertices":         num_vertices,
        "bbox_length_mm":       round(xmax - xmin, 2),
        "bbox_width_mm":        round(ymax - ymin, 2),
        "bbox_height_mm":       round(zmax - zmin, 2),
        "volume_mm3":           round(vol_props.Mass(), 1),
        "surface_area_mm2":     round(surf_props.Mass(), 1),
        "is_likely_rotational": is_likely_rotational,
    }
```

提取结果示例（用于后续生成文本）：

```json
{
  "total_faces": 14,
  "face_types": {"圆柱面": 6, "平面": 4, "圆锥面": 4},
  "num_edges": 28,
  "num_vertices": 16,
  "bbox_length_mm": 85.0,
  "bbox_width_mm": 85.0,
  "bbox_height_mm": 60.0,
  "volume_mm3": 182650.3,
  "surface_area_mm2": 28340.6,
  "is_likely_rotational": true
}
```

#### 8.2.3 基于模板的文本生成（低成本基线）

最简单的方式是用规则模板把元数据转成句子，完全不需要 LLM，速度极快：

```python
# scripts/template_generate.py
import random

# 描述模板库，多样化句式防止模型学到模板而非语义
DESCRIPTION_TEMPLATES = [
    (
        "该零件共有 {total_faces} 个面，包括{face_desc}。"
        "零件整体包络尺寸为 {L}mm × {W}mm × {H}mm，"
        "共有 {num_edges} 条棱边和 {num_vertices} 个顶点。"
    ),
    (
        "从几何结构来看，此零件由 {face_desc} 共 {total_faces} 个面围合而成，"
        "轮廓尺寸约 {L}mm × {W}mm × {H}mm。"
    ),
    (
        "零件几何组成：{face_desc}，合计 {total_faces} 个面。"
        "三维轮廓：长 {L}mm，宽 {W}mm，高 {H}mm，"
        "体积约 {volume:.0f} 立方毫米。"
    ),
    (
        "该零件包含 {total_faces} 个曲面，面类型分布为{face_desc}，"
        "属于{'回转体类零件' if rotational else '非回转体零件'}，"
        "外形轮廓 {L}×{W}×{H}mm。"
    ),
]

# 面类型描述模板（用顿号连接各类型）
def format_face_desc(face_types: dict) -> str:
    parts = []
    for name, count in sorted(face_types.items(), key=lambda x: -x[1]):
        parts.append(f"{count} 个{name}")
    return "、".join(parts)


def generate_description(meta: dict) -> str:
    face_desc = format_face_desc(meta["face_types"])
    template = random.choice(DESCRIPTION_TEMPLATES)
    return template.format(
        total_faces=meta["total_faces"],
        face_desc=face_desc,
        L=meta["bbox_length_mm"],
        W=meta["bbox_width_mm"],
        H=meta["bbox_height_mm"],
        num_edges=meta["num_edges"],
        num_vertices=meta["num_vertices"],
        volume=meta["volume_mm3"],
        rotational=meta["is_likely_rotational"],
    )
```

模板生成的优点是**零成本、可批量**，缺点是语言单调、缺乏工程背景知识。建议作为数据基线，再用 LLM 扩写。

#### 8.2.4 面级别的精细描述（可选增强）

仅靠统计信息不足以表达面的空间分布和相互关系。可以进一步提取每个面的具体参数，生成更丰富的描述：

```python
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Plane
import math

def extract_face_details(solid) -> list:
    """提取每个面的具体几何参数（圆柱的半径、圆锥的半角等）"""
    details = []
    for i, face in enumerate(solid.faces()):
        adaptor = BRepAdaptor_Surface(face.topods_shape())
        t = adaptor.GetType()
        info = {"face_id": i}

        if t == GeomAbs_Cylinder:
            cyl = adaptor.Cylinder()
            info["type"]   = "圆柱面"
            info["radius"] = round(cyl.Radius(), 3)   # 半径（mm）
            # 轴向方向（用于判断是水平轴还是竖直轴）
            ax = cyl.Axis().Direction()
            info["axis"]   = (round(ax.X(),2), round(ax.Y(),2), round(ax.Z(),2))

        elif t == GeomAbs_Cone:
            cone = adaptor.Cone()
            info["type"]      = "圆锥面"
            info["half_angle_deg"] = round(math.degrees(cone.SemiAngle()), 2)

        elif t == GeomAbs_Plane:
            pln = adaptor.Plane()
            normal = pln.Axis().Direction()
            info["type"]   = "平面"
            info["normal"] = (round(normal.X(),2), round(normal.Y(),2), round(normal.Z(),2))

        else:
            info["type"] = "其他"

        details.append(info)
    return details
```

基于 `face_details` 可以生成类似：

> 零件共有 3 个圆柱面，半径分别为 15mm、22mm、30mm，均沿 Z 轴方向排列，构成典型的阶梯轴轮廓；两端端面为垂直于 Z 轴的平面，另有 2 个圆锥面连接相邻台阶，半角约 45°。

#### 8.2.5 阶段二数据完整合成管线

```python
# scripts/build_stage2_dataset.py
"""
完整的阶段二数据合成管线：
STEP 文件 → 几何元数据 → 文本描述 → JSONL 数据集
"""
import json
import glob
from pathlib import Path
from tqdm import tqdm

# 问题模板（多样化，但答案是真正重要的部分）
QUESTIONS = [
    "描述这个零件的几何特征。",
    "这个零件由哪些类型的面组成？",
    "请介绍该零件的几何结构。",
    "列出该零件的面类型及其数量。",
    "从几何角度描述这个零件。",
]


def build_stage2_dataset(step_dir: str, output_path: str, use_llm: bool = False):
    records = []
    step_files = glob.glob(f"{step_dir}/**/*.step", recursive=True)

    for step_path in tqdm(step_files):
        try:
            meta = extract_metadata(step_path)     # 见 8.2.2
        except Exception:
            continue

        # 每个零件生成 3–5 条不同问法的数据
        for _ in range(random.randint(3, 5)):
            question = random.choice(QUESTIONS)

            if use_llm:
                answer = llm_rewrite(meta)         # 见 8.4 节
            else:
                answer = generate_description(meta)  # 见 8.2.3

            records.append({
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "brep", "brep": step_path},
                            {"type": "text", "text": question},
                        ],
                    },
                    {"role": "assistant", "content": answer},
                ]
            })

    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"生成 {len(records)} 条数据，保存至 {output_path}")
```

---

### 8.3 阶段三数据构造：三模态指令数据

阶段三的数据比阶段二复杂得多：需要同时包含图纸图片、B-Rep 文件和多种类型的指令问答。核心思路是**围绕一个 (图纸, B-Rep) 零件对，从多个维度提问**，从而用同一份零件数据生成多条训练样本。

#### 8.3.1 任务类型设计

下表列出了 7 种任务类型及其设计逻辑，覆盖从"感知"到"推断"的不同认知难度：

| 任务类型 | 难度 | 输入模态 | 示例问题 | 答案来源 |
|---------|------|---------|---------|---------|
| 几何特征描述 | ★ | B-Rep | 描述该零件的几何构成 | 模板生成 |
| 面统计与分类 | ★ | B-Rep | 有多少个圆柱面？ | 程序化提取 |
| 尺寸测量 | ★★ | B-Rep | 最大圆柱面的直径是多少？ | 程序化提取 |
| 加工特征识别 | ★★ | B-Rep | 有哪些加工特征（孔/槽/倒角）？ | 规则 + LLM |
| 图纸一致性验证 | ★★★ | 图纸+B-Rep | 图纸主视图是否与三维模型匹配？ | LLM 生成 |
| 工艺与材料推断 | ★★★ | 图纸+B-Rep | 推断适合的材料和加工工艺 | LLM 生成 |
| 跨模态对比理解 | ★★★★ | 图纸+B-Rep | 三维模型中有哪些在图纸里被省略的细节？ | LLM 生成 |

**设计原则：从易到难，前三类完全靠程序化生成（无需 LLM），后四类用 LLM 辅助生成。**

#### 8.3.2 各任务类型数据生成方法

**任务类型 1：几何特征描述**

与阶段二数据基本相同，区别是此时加入图纸图片模态：

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "data/drawings/part_042_iso.png"},
        {"type": "brep",  "brep":  "data/models/part_042.step"},
        {"type": "text",  "text":  "结合图纸和三维模型，描述该零件的几何构成。"}
      ]
    },
    {
      "role": "assistant",
      "content": "该零件为阶梯轴类零件，由 14 个面构成：6 个圆柱面（半径分别为 15mm、22mm、30mm）、4 个平面（两端端面及两个键槽侧面）、4 个圆锥面（作为台阶倒角过渡）。从图纸主视图可以看出三个台阶段，与三维模型的圆柱面尺寸一致。零件总长 85mm，最大外径 60mm。"
    }
  ]
}
```

**答案合成方式**：把 8.2.2 中提取的元数据 + 8.2.4 的面级别详细信息组合，再通过 LLM 扩写（见 8.4 节）。

---

**任务类型 2：面统计与分类（完全程序化，无需 LLM）**

这类问题的答案完全可以从元数据中直接计算，是数据合成成本最低的类型：

```python
# 程序化生成问答对
FACE_COUNT_QA_TEMPLATES = [
    {
        "q": "这个零件共有多少个面？",
        "a": "该零件共有 {total_faces} 个面。",
    },
    {
        "q": "零件中有几个圆柱面？",
        "a": lambda m: (
            f"该零件共有 {m['face_types'].get('圆柱面', 0)} 个圆柱面。"
            if m['face_types'].get('圆柱面', 0) > 0
            else "该零件不包含圆柱面。"
        ),
    },
    {
        "q": "请统计各种类型面的数量。",
        "a": lambda m: (
            "各类型面数量如下：" +
            "、".join(f"{t} {c} 个" for t, c in m["face_types"].items()) + "。"
        ),
    },
]
```

---

**任务类型 3：尺寸测量（程序化提取）**

需要提取面级别的精确几何参数（半径、角度、平面位置）：

```python
def generate_dimension_qa(face_details: list) -> list:
    """根据面级别的几何参数，生成尺寸测量问答对"""
    qa_pairs = []

    cylinders = [f for f in face_details if f["type"] == "圆柱面"]
    if cylinders:
        radii = sorted([f["radius"] for f in cylinders])
        max_r = radii[-1]
        min_r = radii[0]
        qa_pairs.append({
            "question": "该零件最大圆柱面的直径是多少？",
            "answer": f"该零件最大圆柱面直径为 {max_r * 2:.1f}mm（半径 {max_r:.1f}mm）。",
        })
        if len(radii) > 1:
            qa_pairs.append({
                "question": "列出所有圆柱面的直径。",
                "answer": (
                    "零件共有 {} 个圆柱面，直径从小到大依次为：{}mm。".format(
                        len(radii),
                        "mm、".join(str(r * 2) for r in radii)
                    )
                ),
            })

    cones = [f for f in face_details if f["type"] == "圆锥面"]
    if cones:
        angles = [f["half_angle_deg"] for f in cones]
        qa_pairs.append({
            "question": "零件上的倒角角度是多少？",
            "answer": f"零件共有 {len(cones)} 个圆锥面（倒角/过渡锥面），半角约 {angles[0]:.1f}°。",
        })

    return qa_pairs
```

---

**任务类型 4：加工特征识别**

加工特征（孔、槽、倒角、凸台）需要在 B-Rep 层面做特征识别，实现较复杂，可以用两种方案：

**方案 A（轻量）**：基于几何统计做启发式判断

```python
def heuristic_feature_recognition(meta: dict, face_details: list) -> list:
    """启发式加工特征识别，不做精确的特征识别，只做统计推断"""
    features = []

    cylinders = [f for f in face_details if f["type"] == "圆柱面"]
    cones     = [f for f in face_details if f["type"] == "圆锥面"]

    # 圆柱面 + 两端平面 → 可能是孔或轴段
    if len(cylinders) >= 1:
        features.append(f"圆柱面 × {len(cylinders)}（可能对应轴段或圆孔）")

    # 圆锥面 → 通常是倒角
    if len(cones) >= 1:
        features.append(f"倒角/过渡锥面 × {len(cones)}")

    # 非回转体中的局部平面 → 可能是键槽、平面凸台
    if not meta["is_likely_rotational"]:
        planes = [f for f in face_details if f["type"] == "平面"]
        if len(planes) >= 4:
            features.append(f"矩形特征（平面 × {len(planes)}，可能含键槽或凸台）")

    return features
```

**方案 B（精确，推荐生产用）**：使用专门的特征识别库，如 `CAD-ML` 或 `SIEMENS NX 特征识别 API`，或训练一个基于 UV-Net 的特征识别头。

---

**任务类型 5–7：图纸一致性、工艺推断、跨模态对比**

这三类任务的答案难以靠纯规则生成，需要 LLM 辅助。具体流程见 8.4 节。这里先给出数据格式：

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "data/drawings/part_042_views.png"},
        {"type": "brep",  "brep":  "data/models/part_042.step"},
        {"type": "text",  "text":  "根据图纸和三维模型，分析该零件适合哪种加工工艺，并说明理由。"}
      ]
    },
    {
      "role": "assistant",
      "content": "该零件为阶梯轴，主体为回转体，适合数控车削（CNC Turning）加工。具体工艺建议：\n1. 粗车：去除大部分余量，留 0.5mm 精加工余量\n2. 精车各圆柱段至尺寸\n3. 切槽：加工退刀槽\n4. 铣键槽（若有）：卧式铣削\n5. 热处理后磨削：提高表面质量\n\n依据：圆柱面半径差异（15-30mm），圆锥面过渡角约 45°，符合普通阶梯轴的典型加工特征。"
    }
  ]
}
```

---

### 8.4 LLM 批量扩写管线

大量使用规则/模板生成的数据语言单调，模型容易学到表面句式而非真正的几何语义。用 LLM（如 Claude、GPT-4o）对模板数据进行扩写是提升数据质量的关键步骤。

#### 8.4.1 扩写 Prompt 设计

```python
# scripts/llm_rewrite.py

STAGE2_REWRITE_PROMPT = """你是一位资深机械工程师，请根据以下零件的精确几何参数，
用专业且自然的语言重新描述该零件。

要求：
1. 语言专业，使用机械工程术语（如"台阶轴"、"配合面"、"倒角过渡"）
2. 不要只堆砌数字，要解释几何特征的工程意义
3. 100-200字，文风自然，不要用列表格式
4. 避免以"该零件"开头，尝试不同的起始方式

零件几何信息（JSON格式）：
{metadata_json}

模板生成的基础描述（仅供参考，请重写，不要直接复制）：
{template_description}

请直接输出重写后的描述，不要加任何前缀："""


STAGE3_INSTRUCTION_GEN_PROMPT = """你是一位工业大模型数据标注专家，请根据以下零件几何信息，
生成 5 条不同类型的指令-回答对，用于训练多模态大模型理解三维零件。

零件几何信息：
{metadata_json}

面级别详细参数：
{face_details_json}

要求：
1. 5 条问答覆盖不同难度：描述类、统计类、测量类、工艺类、综合分析类各 1 条
2. 答案要利用提供的几何参数，不要捏造数字
3. 答案要有工程深度，不只是复述数字
4. 每条格式为 JSON：{{"question": "...", "answer": "..."}}

请输出 JSON 数组，不要加其他内容："""
```

#### 8.4.2 批量调用管线

```python
import anthropic
import json
from tqdm import tqdm

client = anthropic.Anthropic()


def llm_rewrite_description(meta: dict, template_desc: str) -> str:
    """用 Claude 重写模板生成的描述"""
    prompt = STAGE2_REWRITE_PROMPT.format(
        metadata_json=json.dumps(meta, ensure_ascii=False, indent=2),
        template_description=template_desc,
    )
    message = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text.strip()


def llm_generate_instructions(meta: dict, face_details: list) -> list:
    """用 Claude 生成多条指令-回答对"""
    prompt = STAGE3_INSTRUCTION_GEN_PROMPT.format(
        metadata_json=json.dumps(meta, ensure_ascii=False, indent=2),
        face_details_json=json.dumps(face_details, ensure_ascii=False, indent=2),
    )
    message = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        qa_list = json.loads(message.content[0].text.strip())
        return qa_list if isinstance(qa_list, list) else []
    except json.JSONDecodeError:
        return []


def build_stage3_dataset(
    step_dir: str,
    drawing_dir: str,
    output_path: str,
    max_workers: int = 4,
):
    """
    完整的阶段三数据合成管线。
    step_dir 和 drawing_dir 中的文件按 stem 名称一一对应
    （part_042.step ↔ part_042_views.png）。
    """
    import glob, os
    from concurrent.futures import ThreadPoolExecutor

    step_files = glob.glob(f"{step_dir}/**/*.step", recursive=True)
    records = []

    def process_one(step_path):
        stem = Path(step_path).stem
        drawing_path = os.path.join(drawing_dir, f"{stem}_views.png")
        if not os.path.exists(drawing_path):
            return []

        try:
            meta         = extract_metadata(step_path)
            face_details = extract_face_details(next(load_step(step_path).solids()))
        except Exception:
            return []

        sample_records = []

        # 程序化生成的问答（面统计、尺寸测量）
        dim_qas = generate_dimension_qa(face_details)
        for qa in dim_qas:
            sample_records.append(_make_record(drawing_path, step_path, qa["question"], qa["answer"]))

        # LLM 生成的多样化指令问答
        llm_qas = llm_generate_instructions(meta, face_details)
        for qa in llm_qas:
            sample_records.append(_make_record(drawing_path, step_path, qa["question"], qa["answer"]))

        return sample_records

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for result in tqdm(pool.map(process_one, step_files), total=len(step_files)):
            records.extend(result)

    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"生成 {len(records)} 条三模态数据，保存至 {output_path}")


def _make_record(drawing_path, brep_path, question, answer):
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": drawing_path},
                    {"type": "brep",  "brep":  brep_path},
                    {"type": "text",  "text":  question},
                ],
            },
            {"role": "assistant", "content": answer},
        ]
    }
```

---

### 8.5 工程图纸渲染：从 STEP 生成投影视图

如果没有现成的工程图纸，可以用 OpenCASCADE 直接从 STEP 文件渲染标准三视图（主视图/俯视图/右视图）以及等轴测图。这样就能从 B-Rep 数据"凭空"制造出对应的"图纸"，大幅扩充三模态数据规模。

#### 8.5.1 标准三视图渲染

```python
# scripts/render_views.py
"""
使用 OCC 的 HLRBRep（Hidden Line Removal）模块渲染工程视图。
输出为 SVG/PNG，模拟工程图纸中的投影视图效果。
"""
from OCC.Core.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCC.Core.HLRAlgo import HLRAlgo_Projector
from OCC.Core.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCC.Core.BRep import BRep_Builder
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Display.SimpleGui import init_display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# 投影方向定义（符合工程制图第一角投影/第三角投影规范）
VIEW_CONFIGS = {
    "front": gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, -1, 0), gp_Dir(1, 0, 0)),  # 主视图
    "top":   gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1),  gp_Dir(1, 0, 0)),  # 俯视图
    "right": gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0),  gp_Dir(0, 0, 1)),  # 右视图
}


def render_hlr_view(shape, projector_ax: gp_Ax2):
    """
    HLR（隐线消除）投影，返回可见线和隐藏线的 TopoDS_Shape。
    可见线用实线绘制，隐藏线用虚线绘制，符合工程图纸规范。
    """
    hlr = HLRBRep_Algo()
    hlr.Add(shape)
    hlr.Projector(HLRAlgo_Projector(projector_ax))
    hlr.Update()
    hlr.Hide()

    hlr_shapes = HLRBRep_HLRToShape(hlr)
    return {
        "visible": hlr_shapes.VCompound(),   # 可见线（实线）
        "hidden":  hlr_shapes.HCompound(),   # 隐藏线（虚线）
    }


def render_three_views_to_png(step_path: str, output_png: str):
    """
    渲染三视图并拼接为一张 PNG 图片。
    布局：主视图（左上）+ 俯视图（左下）+ 右视图（右上）
    """
    from occwl.io import load_step
    from OCC.Core.BRepTools import breptools
    import numpy as np

    compound = load_step(step_path)
    solid = next(compound.solids())
    shape = solid.topods_shape()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("white")

    for ax, (view_name, proj_ax) in zip(axes, VIEW_CONFIGS.items()):
        result = render_hlr_view(shape, proj_ax)
        # 将 TopoDS_Shape 中的边提取为 2D 线段并绘制
        _draw_edges_on_ax(ax, result["visible"], color="black", linestyle="-")
        _draw_edges_on_ax(ax, result["hidden"],  color="gray",  linestyle="--")
        ax.set_aspect("equal")
        ax.set_title({"front": "主视图", "top": "俯视图", "right": "右视图"}[view_name])
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close()


def _draw_edges_on_ax(ax, compound_shape, color, linestyle):
    """把 OCC compound 中的边投影到 matplotlib 坐标系并绘制"""
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopAbs import TopAbs_EDGE
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.GCPnts import GCPnts_UniformAbscissa

    if compound_shape.IsNull():
        return

    explorer = TopExp_Explorer(compound_shape, TopAbs_EDGE)
    while explorer.More():
        edge = explorer.Current()
        try:
            adaptor = BRepAdaptor_Curve(edge)
            discretizer = GCPnts_UniformAbscissa()
            discretizer.Initialize(adaptor, 20)   # 每条边采 20 个点
            pts = [adaptor.Value(discretizer.Parameter(i))
                   for i in range(1, discretizer.NbPoints() + 1)]
            xs = [p.X() for p in pts]
            ys = [p.Y() for p in pts]
            ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=0.8)
        except Exception:
            pass
        explorer.Next()
```

#### 8.5.2 批量渲染管线

```bash
# 批量渲染所有 STEP 文件为三视图 PNG
python scripts/render_views.py \
  --step_dir data/models/ \
  --output_dir data/drawings/ \
  --workers 8
```

> **渲染质量说明**：OCC 渲染的视图是纯线框图，不含标注尺寸和技术要求，与真实工程图纸有差距。但对于训练模型识别零件几何结构，这种线框图已经足够。若需要更逼真的图纸，可以使用 FreeCAD 的 TechDraw 模块批量生成带标注的图纸。

---

### 8.6 数据质量控制

#### 8.6.1 数据混合比例（防遗忘）

阶段三需混入多模态/纯文本数据以防灾难性遗忘，**具体比例见 README 第 5.2 节**。核心原理：训练集若 100% 是三模态数据，LLM 的参数更新方向会被三模态梯度主导，逐渐遗忘纯图像/纯文本能力；按比例混入原始图文与纯文本数据，可在学会读 B-Rep 的同时保持原有能力。

#### 8.6.2 数据质量过滤规则

合成数据不可避免地存在噪声，需要在使用前过滤：

```python
def is_valid_sample(record: dict) -> bool:
    """质量过滤规则"""
    messages = record.get("messages", [])
    if len(messages) < 2:
        return False

    answer = messages[-1].get("content", "")

    # 规则 1: 答案不能太短（少于 20 字可能是空答案或错误）
    if len(answer) < 20:
        return False

    # 规则 2: 答案不能包含模板中的占位符
    if "{" in answer or "}" in answer:
        return False

    # 规则 3: LLM 生成的答案不能以"好的"、"当然"等无意义前缀开头
    bad_prefixes = ["好的，", "当然，", "以下是", "当然可以", "非常好"]
    if any(answer.startswith(p) for p in bad_prefixes):
        return False

    # 规则 4: B-Rep 文件必须实际存在
    for item in messages[0].get("content", []):
        if item.get("type") == "brep":
            import os
            if not os.path.exists(item["brep"]):
                return False

    # 规则 5: 尺寸数字的合理性检查（答案中出现的数字不能超出 B-Rep 包围盒范围）
    # （此处省略具体实现，可根据实际需求添加）

    return True


def filter_dataset(input_path: str, output_path: str):
    valid, total = 0, 0
    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            total += 1
            record = json.loads(line)
            if is_valid_sample(record):
                fout.write(line)
                valid += 1
    print(f"过滤完成：{valid}/{total} 条通过（{valid/total:.1%}）")
```

#### 8.6.3 去重策略

同一个 STEP 文件生成多条数据时，问题可能相似。用问题文本的哈希去重：

```python
def deduplicate_dataset(input_path: str, output_path: str):
    seen_questions = set()
    kept = 0
    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            record = json.loads(line)
            question = record["messages"][0]["content"][-1]["text"]
            # 对问题文本做 MinHash 或简单 sha256 去重
            q_hash = hashlib.sha256(question.encode()).hexdigest()
            if q_hash not in seen_questions:
                seen_questions.add(q_hash)
                fout.write(line)
                kept += 1
    print(f"去重完成：保留 {kept} 条")
```

---

### 8.7 离线预处理 STEP → DGL 图

STEP 解析较慢（每文件 0.1–1 秒），务必离线批量预处理成 `.bin`，预处理脚本与目录约定见 README 第 7 节。一条铁律：**离线构图与训练时在线加载共用同一套 UV-grid 采样逻辑，保证面数、特征维度完全一致**，否则占位 token 数与 UV-Net 输出对不齐（见 7.9-C）。建议把"STEP → 带 `x` 特征的 DGL 图"的构图函数抽到独立模块（如 `swift/model/models/brep_data.py`），供预处理脚本与 Template 的 `_load_brep_as_dgl_graph` 共用。

---

### 8.8 数据集来源建议

| 数据集 | 用途 | 说明 |
|-------|------|------|
| MFCAD | 阶段一 UV-Net 预训练 | 8482 个零件，含面分割标注，公开数据集 |
| Fusion360 Gallery | 阶段一，补充多样性 | Autodesk 官方发布，约 8000 零件 |
| ABC Dataset | 阶段二对齐 | 含 B-Rep + CSG 程序描述，适合文本配对 |
| DeepCAD | 阶段二补充 | 178238 个 CAD 模型 + 构建序列 |
| 自建工厂数据 | 阶段三微调 | 企业内部 STEP + 真实图纸 + 工程师标注 |
| OCC 渲染合成 | 阶段三扩充 | 用 8.5 节方法从任意 STEP 渲染出图纸 |

---

## 9. 文件改动清单

> 完整的文件改动清单。✦ = 新建文件/目录，△ = 改动既有文件。

```
ms-swift/
├── swift/
│   ├── model/
│   │   ├── constant.py              △ 添加 MLLMModelType.qwen3_vl_brep
│   │   ├── model_arch.py            △ 添加 MLLMModelArch.qwen3_vl_brep + 注册 MultiModelKeys
│   │   │                              （brep_encoder 进 vision_tower；brep_projector 不注册）
│   │   └── models/
│   │       ├── brep_encoder.py      ✦ UVNetEncoder + BrepProjector（含 dtype 属性）
│   │       ├── brep_data.py         ✦ step_to_dgl_graph 构图（预处理与 Template 共用）
│   │       ├── qwen.py              △ Qwen3VLBrepLoader + _patch_brep_forward + register_model
│   │       └── uvnet/               ✦ 从 UV-Net 仓库复制的模型代码
│   │           ├── __init__.py
│   │           ├── networks.py        (UV-Net 主网络架构)
│   │           ├── layers.py          (GNN 层定义)
│   │           └── utils.py           (工具函数)
│   ├── template/
│   │   ├── constant.py              △ 添加 MLLMTemplateType.qwen3_vl_brep
│   │   ├── template_inputs.py       △ StdTemplateInputs 加 breps 字段
│   │   │                              + remove_messages_media / is_multimodal / __post_init__
│   │   ├── base.py                  △ special_tokens 加 <brep> + _add_default_tags 媒体循环加 brep
│   │   └── templates/
│   │       └── qwen.py              △ _load_brep_as_dgl_graph + Qwen3VLBrepTemplate
│   │                                  （replace_tag/_encode/_post_encode/_data_collator_mm_data）
│   └── dataset/
│       └── preprocessor/
│           └── core.py              △ _pair_keys 加 'breps' + _cast_mm_data 归一 breps
├── docs/
│   └── brep_dataset/                ✦ 数据集格式规范 + 5 条示例（README + 两个 jsonl）
└── examples/
    └── train/
        ├── stage1_uvnet_pretrain.sh      ✦ 阶段一训练脚本
        ├── stage2_projector_align.yaml   ✦ 阶段二训练配置
        └── stage3_trimodal_sft.yaml      ✦ 阶段三训练配置
```

---

## 10. 常见问题与设计决策

### Q1：为什么选 UV-Net 而不是 PointNet 或 Transformer？

| 方法 | 对 B-Rep 的适配性 |
|------|-----------------|
| PointNet/PointNet++ | 需要先从 B-Rep 采样点云，丢失拓扑信息 |
| Mesh Transformer | 需要先三角化，丢失精确几何类型 |
| **UV-Net** | 直接操作 B-Rep 原生格式，保留面类型和拓扑关系 |

图中标注"试验阶段先用 UV-Net，后续根据评测结果考虑替换"——这个策略正确，优先跑通流程，再做编码器消融实验。

### Q2：B-Rep token 数量不固定，如何处理 padding？

LLM 的 attention_mask 机制可以处理不等长序列，B-Rep token 这里无需特殊处理：

```python
# 对于 B-Rep token 部分，attention_mask 全为 1（不 mask，参与注意力计算）
# 对于 padding token，attention_mask 为 0
# 与处理不同长度文本序列的机制完全相同
```

对于显存控制，可以在 dataset 配置中加：

```yaml
max_length: 4096          # 超过这个长度的序列截断
max_brep_faces: 128       # 最多保留 128 个 face token（截断大型 B-Rep）
```

### Q3：为什么 ViT Projector 和 BrepProjector 分开，不共享权重？

- ViT 输出的是视觉 patch 特征（RGB 纹理、边缘、形状轮廓）
- UV-Net 输出的是 B-Rep 几何特征（曲面类型、法向量分布、拓扑关联）

两者语义空间差异很大，共享投影权重会相互干扰。分开训练让各自的投影器专注于自己的模态。

### Q4：最小化验证路径是什么？

按照图中描述的验证思路，逐步验证每个组件：

```
STEP 文件
  → load_brep_as_dgl_graph()       验证: 图节点数 == 零件面数？
  → UVNetEncoder.forward()         验证: 输出 shape == (num_faces, 256)？
  → BrepProjector.forward()        验证: 输出 shape == (num_faces, 2048)？
  → masked_scatter 注入             验证: inputs_embeds 对应位置被替换？
  → LLM forward() + loss 计算      验证: loss 不是 nan，能正常下降？
  → 生成文本推理                    验证: 能输出有意义的文本？
```

整串跑通（STEP → 图 → UV-Net → projector → LLM token → 出文本，loss 能降）即为验证成功。

### Q5：推理时如何使用？

```python
from swift import get_model_tokenizer, inference

model, tokenizer = get_model_tokenizer('your-org/Qwen3-VL-2B-Brep')

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": "part.png"},
        {"type": "brep",  "brep":  "part.step"},
        {"type": "text",  "text":  "这个零件有哪些加工特征？"}
    ]
}]

response = inference(model, tokenizer, messages)
print(response)
```

---

## 11. 方案可行性分析与风险（重要，务必先读）

> 本章是对照 ms-swift 真实源码逐项核查后写成的，记录了**为什么**当前第 7 章要这么写。
>
> **✅ 更新说明**：本章最初识别出的 5 个严重风险 + 7 个中低风险，**第 7 章（Step 3–7）已全部按推荐方案修正完毕**。现在第 7 章就是可落地的正确实现，本章保留作为"设计决策的推理过程"——帮你理解每一处为什么这样设计、踩过哪些坑。若你只想动手，照第 7 章做即可；若你想知道为什么，读本章。

### 11.1 总体结论

**战略层面（合理，可行）**

整体技术路线是成熟且正确的，与业界主流多模态接入方式（LLaVA、Qwen-Audio、Qwen2.5-Omni 的音频接入）完全一致：

- ✅ "UV-Net 编码器 → Projector 投影 → 占位 token 注入 → LLM 统一处理" 这条主链路是经过验证的范式
- ✅ 三阶段训练（编码器预训练 → 投影器对齐 → 联合指令微调）符合多模态训练的标准做法
- ✅ 选 UV-Net 作为 B-Rep 编码器、用 masked_scatter 注入 token，原理上都站得住
- ✅ 数据构造方案（程序化提取几何元数据 + LLM 扩写 + OCC 渲染图纸）切实可落地

**实现层面（有严重缺陷，需修正）**

第 7 章的代码与 ms-swift 的实际内部机制有多处不匹配。根本原因是：**示意代码假设"多模态注入在模型的 `forward()` 里做"，但 ms-swift 实际是通过 Template 的 `_post_encode` 钩子做的**（见 `swift/template/base.py:1562` 的 `pre_forward_hook` 与 `:1590` 的 `register_post_encode_hook`）。这个根本假设的偏差，连带引出了下面 5 个严重问题。

下面所有问题都标注了源码位置，可自行核对。

### 11.2 严重风险：必须修正才能跑通

#### 🔴 风险 1：包装模型导致 freeze / LoRA 的参数路径全部失配（冻结静默失效）

**问题**（修正前的旧方案）：曾用 `Qwen3VLBrepForConditionalGeneration(nn.Module)` 把原模型包了一层 `self.model = qwen3vl_model`。但 ms-swift 的冻结是按**参数名前缀字符串匹配**的（`swift/utils/transformers_utils.py:84`）：

```python
if freeze_parameters:
    for n, p in model.named_parameters():
        for freeze_p in freeze_parameters:
            if n.startswith(freeze_p):   # ← 纯字符串前缀匹配
                p.requires_grad = False
```

包装后，原本叫 `model.visual.merger.*` 的参数，实际名字变成了 `model.model.visual.merger.*`（多了一层 `model.` 前缀）。而 `model_arch` 注册的仍写的是 `model.visual.merger`、`model.language_model`：

```
'model.model.visual.merger.weight'.startswith('model.visual.merger')  → False ❌
'model.model.language_model...'.startswith('model.language_model')    → False ❌
'brep_encoder...'.startswith('brep_encoder')                           → True  ✅（只有这个碰巧对）
```

**后果**：`freeze_vit`、`freeze_aligner`、`freeze_llm` 全部**静默失效**——不报错，但该冻的没冻住。阶段二本应只训 brep_projector，结果整个 ViT 和 LLM 都在更新，训练目标完全错乱，且很难察觉。

**修正方向**（二选一）：
- **方案 A（推荐）**：不要包装模型。在 Loader 里直接给原模型挂载子模块：`model.brep_encoder = ...; model.brep_projector = ...`，保持原有所有参数路径不变。`model_arch` 里 vision_tower 加 `brep_encoder`，brep_projector 不注册。
- **方案 B**：保留包装，但把 `model_arch` 的所有路径加上 `model.` 前缀（`model.model.visual.merger`、`model.model.language_model`、`model.lm_head`）。但这会牵连 save/load、generate、PEFT target 解析等一系列问题，不推荐。

#### 🔴 风险 2：`brep` 媒体类型会让数据加载直接崩溃（KeyError）

**问题**：第 6/8 章的数据格式用了 `{"type": "brep", "brep": "xxx.step"}`。但 ms-swift 解析多模态消息的 `remove_messages_media`（`swift/template/template_inputs.py:107`）把支持的类型**硬编码**死了：

```python
res = {'images': [], 'audios': [], 'videos': []}   # ← 没有 breps
...
res[f'{key}s'].append(value)   # key='brep' → res['breps'] → KeyError ❌
```

并且 `StdTemplateInputs`（`:15`）的字段也只有 `images / videos / audios / objects`，根本没有 `breps`。所以第 7.7 节的 `getattr(inputs, 'breps', [])` 永远返回空列表，brep 数据根本进不来。

**修正方向**：必须改 `swift/template/template_inputs.py`：
1. 给 `StdTemplateInputs` 加字段 `breps: List[str] = field(default_factory=list)`
2. `remove_messages_media` 的 `res` 初始化加 `'breps': []`
3. `__post_init__`、`is_multimodal`、`from_dict` 同步把 breps 纳入处理

> 这是第 7 章完全遗漏的一步，也是"brep 作为一等公民媒体类型"必须付出的框架级改动。

#### 🔴 风险 3：注入逻辑放错位置——应在 `_post_encode` 而非 `model.forward`

**问题**（修正前的旧方案）：曾把 masked_scatter 注入写在自定义模型的 `forward()` 里。但 ms-swift 训练时多模态 embedding 的注入是在 Template 的 `_post_encode` 钩子里完成的——参考 `Qwen2VLTemplate._post_encode`（`swift/template/templates/qwen.py:433`）和 `Qwen2_5OmniTemplate._post_encode`（`:896`，音频就是在这里 masked_scatter 注入的）：

```python
def _post_encode(self, model, inputs):
    ...
    inputs_embeds = base_model.model.language_model.embed_tokens(input_ids)
    inputs_embeds = self._get_inputs_embeds_hf(inputs_embeds, inputs, model.visual, ...)
    return {'inputs_embeds': inputs_embeds}   # ← 返回 inputs_embeds，框架据此 pop 掉 input_ids
```

这个钩子通过 `register_forward_pre_hook` 注册（`base.py:1599`）。如果同时在自定义 `forward` 里再注入一遍，会和框架机制打架：要么重复注入，要么 `model.visual` 的图像注入路径被绕过。

**修正方向**：B-Rep 的注入逻辑应写进 `Qwen3VLBrepTemplate._post_encode`，与图像注入合并在一处，最后统一返回 `{'inputs_embeds': ...}`。不要自定义模型的 forward。

#### 🔴 风险 4：DGL 图不会被搬到 GPU，导致设备不匹配崩溃

**问题**：ms-swift 用 `to_device`（`swift/utils/torch_utils.py`）把 batch 搬到 GPU，但它**只认识 `torch.Tensor`**：

```python
elif isinstance(data, torch.Tensor):
    return data.to(device=device, ...)
else:
    return data    # ← DGL 图走这里，原样留在 CPU ❌
```

`pre_forward_hook`（`base.py:1563`）调用的也是 `to_device`。于是 `brep_graphs` 始终在 CPU，而 `brep_encoder` 的权重在 GPU，`self.brep_encoder(brep_graphs)` 时直接设备不匹配报错。

**修正方向**：在 `_post_encode` 内部手动把图搬到 `model.device`：`brep_graphs = brep_graphs.to(model.device)`（DGL 图有自己的 `.to()` 方法，但不被 `to_device` 自动识别）。这也是注入逻辑必须放在 `_post_encode`（能拿到 `model.device`）的又一个理由。

#### 🔴 风险 5：手动扩展 input_ids 会与 labels / loss_scale 错位

**问题**（修正前的旧方案）：`_encode` 里在 `super()._encode()` 之后，单独把占位 token 从 1 个扩展成 N 个，但**只改了 `input_ids`，没同步改 `labels`、`loss_scale`、`mm_mask`**。这三者必须等长，否则后续 data_collator 里 padding 时维度对不齐，直接报错或导致 label 全程错位（loss 计算在错误的位置上）。**现 7.7 节已改用框架 `_extend_tokens` 自动同步，问题消除。**

ms-swift 已经为"一个占位符展开成 N 个 token"提供了官方机制 `_extend_tokens`（`swift/template/base.py:436`），它会同步扩展 labels 和 loss_scale。Qwen2VL 系列实际是在 `_encode` 里把 `<|image_pad|>` 按 `media_grid_thw` 算出的数量，用框架机制一次性铺开的（参考 `qwen.py:374` 的 `Qwen2VLTemplate._encode`）。

**修正方向**：参照 `Qwen2VLTemplate._encode` 的写法，在生成 token 序列时就用 `self._extend_tokens` 或与图像同样的 `_split_special_tokens` 机制铺开 brep token，让 labels / loss_scale 自动同步，而不是事后手工 `torch.cat`。

### 11.3 中等风险：会导致训练异常或精度问题

#### 🟠 风险 6：`data_collator` 覆盖方式与基类流程不符

（修正前的旧方案）曾在顶层 `data_collator` 里 `super().data_collator()` 后 pop `brep_graphs`，但基类 `data_collator`（`base.py:1628`）会分流到 `_data_collator` / `_rlhf_data_collator` 等多条路径，且自定义 mm 数据应在 `_data_collator_mm_data`（`:1997`）里收集。`brep_graphs` 作为非张量、变长对象，正确做法是在 `_data_collator_mm_data` 里用 `dgl.batch` 聚合，而不是在顶层 `data_collator` 里 pop——否则在 packing / padding_free / sequence_parallel 等模式下会丢数据或报错。**现 7.7 节已改为覆盖 `_data_collator_mm_data`，问题消除。**

#### 🟠 风险 7：`resize_token_embeddings` 与权重绑定 / 存档

**决策（已定）**：采用**新增专用 token `<|brep_pad|>`**（而非复用保留 token），原因是阶段三图文 brep 并存时，复用 `image_token_id` 会让真实图像向量错误填进 brep 占位符（见 7.7 节要点 1）。专用 token 让 brep 与 image 各持不同 id、注入互不干扰。

代价是要正确处理 `resize_token_embeddings` 引出的三个问题，**第 7.6 节的 Loader 已全部处理**：
1. **tied weights**：`lm_head` 与 `embed_tokens` 绑定，`resize_token_embeddings` 自动一起扩，无需手工同步。
2. **新行初始化**：默认随机噪声大，已改为用"已有 embedding 均值"初始化（新 token 前向时会被 masked_scatter 覆盖，但万一某样本无 brep，均值初始化更稳）。
3. **存档/重载维度一致性**：首训时把 `config.vocab_size`（含 `text_config.vocab_size`）一并写回；续训时 `add_special_tokens` 检测到 token 已存在则跳过 resize，维度天然一致。若漏写 `config.vocab_size`，重载 `from_pretrained` 会维度不匹配报错。

#### 🟠 风险 8：变长 face 数 → batch 内对齐与显存尖峰

UV-Net 每个零件的 face 数从十几到几百不等，`dgl.batch` 后 `brep_encoder` 输出的总 face 数 = batch 内所有零件 face 之和。masked_scatter 要求 `<|brep_pad|>` 占位 token 总数与 brep_embeds 行数**严格相等**，任何一个零件 face 数提取与占位 token 数不一致都会崩。需要在预处理阶段就把"face 数"固化进 `.bin`，并保证 Template 铺开占位 token 时用的就是这个数。复杂零件（500+ face）还会造成序列长度尖峰，需配合 `max_brep_faces` 截断（第 10 章 Q2 已提到，但截断后要同步截断图节点，否则又对不齐）。

#### 🟠 风险 9：DeepSpeed ZeRO-3 下自定义子模块的兼容性

`brep_encoder`（含 DGL 的 GNN 算子）在 ZeRO-3 参数分片、`is_deepspeed_zero3_enabled()` 路径（`qwen.py:1012` 的 deepspeed 分支、`base.py:1602`）下能否正常前向，需要实测。DGL 的稀疏算子和 DeepSpeed 的 hook 可能冲突。**建议第一版验证用单卡或 DDP，先不上 ZeRO-3。**

### 11.4 低风险：需注意但不阻塞

#### 🟡 风险 10：UV-Net API 假设未经核实

第 7.3 节 `UVNetSegmentation(in_channels=..., num_classes=output_dim, crv_in_channels=6, ...)` 的构造参数是按推测写的，实际 UV-Net 仓库的类名、参数签名、forward 返回值（是否直接返回 per-face 特征、还是返回 logits）需要对照真实代码确认。`face_adjacency(solid)` 是否直接产出带 `x` 特征的 DGL 异构图也要核实——UV-Net 官方预处理通常是独立脚本，产出 `.bin`，不是一个函数调用就完成。

#### 🟡 风险 11：UV-Net 的 dtype 与 LLM 的 bf16 混用

LLM 通常 bf16/fp16 训练，UV-Net（CNN+GNN）一般 fp32。brep_embeds 注入前要 `.to(inputs_embeds.dtype)`（示意代码已做），但 brep_encoder 内部若强制 fp32、而外部 autocast 是 bf16，要注意 GNN 算子在 autocast 下的数值稳定性，必要时用 `torch.cuda.amp.autocast(enabled=False)` 包住 UV-Net 前向。

#### 🟡 风险 12：阶段一与阶段二的特征维度契约

阶段一独立训练 UV-Net 时的输出维度，必须与阶段二 `UVNetEncoder(output_dim=256)` 和 `BrepProjector(input_dim=256)` 完全一致。若阶段一用的是 UV-Net 默认分割配置（输出维度可能是面类型数，如 8），与 256 不符，则预训练权重无法直接加载到 `output_dim=256` 的层。需要明确："加载的是 UV-Net 的 backbone（GNN 主干），不含分割头；特征维度契约以 backbone 输出为准。"

### 11.5 推荐的修正架构（_post_encode 方案）

综合上述问题，**推荐放弃"包装模型 + 自定义 forward"，改为"挂载子模块 + 在 Template._post_encode 注入"**。核心改动示意：

**Loader（不包装，直接挂子模块，保持参数路径不变）**：

```python
# 注意：这是 11.5 节的"骨架示意"，完整可用版本见 7.6 节（含专用 token 的 resize 处理）
class Qwen3VLBrepLoader(Qwen3VLLoader):
    def get_model(self, model_dir, config, processor, model_kwargs):
        model = super().get_model(model_dir, config, processor, model_kwargs)
        # 直接挂载，不包装 → 原有 model.visual / model.model.language_model 路径不变
        llm_hidden = model.config.text_config.hidden_size
        model.brep_encoder = UVNetEncoder(output_dim=256)
        model.brep_projector = BrepProjector(input_dim=256, output_dim=llm_hidden)
        # 新增专用 token <|brep_pad|> + resize（完整处理见 7.6 节）
        model.brep_token_id = processor.tokenizer.convert_tokens_to_ids('<|brep_pad|>')
        return model
```

**model_arch（路径与原 qwen3_vl 完全一致，只在 vision_tower 增列 brep_encoder）**：

```python
register_model_arch(MultiModelKeys(
    MLLMModelArch.qwen3_vl_brep,
    language_model=['model.language_model', 'lm_head'],   # 不变
    aligner=['model.visual.merger', 'model.visual.deepstack_merger_list'],  # 不含 brep_projector
    vision_tower=['model.visual', 'brep_encoder'],         # 挂在顶层，名字就是 brep_encoder
))
# brep_projector 不注册 → 默认可训练（风险 1 的结论依然成立）
```

**Template._post_encode（图像 + B-Rep 注入合并，统一返回 inputs_embeds，并手动搬运 DGL 图）**：

```python
class Qwen3VLBrepTemplate(Qwen3VLTemplate):
    def _post_encode(self, model, inputs):
        # 1. 先用父类逻辑完成图像注入，拿到 inputs_embeds
        res = super()._post_encode(model, inputs)
        inputs_embeds = res['inputs_embeds']

        # 2. B-Rep 注入
        brep_graphs = inputs.get('brep_graphs')
        if brep_graphs is not None:
            brep_graphs = brep_graphs.to(model.device)        # 手动搬运（风险 4）
            face_feat = model.brep_encoder(brep_graphs)
            brep_embeds = model.brep_projector(face_feat).to(inputs_embeds.dtype)
            input_ids = inputs['input_ids']
            mask = (input_ids == model.brep_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(mask.to(inputs_embeds.device), brep_embeds)

        return {'inputs_embeds': inputs_embeds}
```

> 这样：图像走原生路径不被破坏；B-Rep 注入与之并列；参数路径不变 → 冻结/LoRA 正常；DGL 图正确上卡。这是与 ms-swift 现有 Omni 多模态实现风格一致的做法。

### 11.6 修正后的最小验证清单

按依赖顺序逐项验证，每步独立确认通过再进行下一步：

```
□ 0. StdTemplateInputs 加 breps 字段 + remove_messages_media 支持 brep（否则数据加载即崩）
□ 1. 单个 STEP → DGL 图：图的 face 节点数 == OCC 解析的面数
□ 2. brep_encoder(graph) 在 CPU 上：输出 shape == (num_faces, 256)
□ 3. Template._encode：input_ids 中 <|brep_pad|> 数量 == num_faces，且 labels/loss_scale 等长
□ 4. data_collator：dgl.batch 后 brep_graphs 能进入 batch，且 face 总数与占位 token 总数一致
□ 5. _post_encode：brep_graphs 成功 .to(device)，masked_scatter 不报维度错
□ 6. freeze 验证：打印 model.named_parameters() 中 requires_grad=True 的名字，
     确认阶段二只有 brep_projector.* 可训练（这是风险 1 的直接验证）
□ 7. 单步 forward：loss 不是 nan
□ 8. 过拟合测试：用 10 条数据训几十步，loss 能降到接近 0（验证注入链路真的在学）
□ 9. 推理：能根据 brep 输出有意义文本
```

> 第 6 步是整套方案最容易"看起来在训、实际训错"的地方，务必显式打印参数的 requires_grad 核对，不要凭配置想当然。
