# Qwen3-VL B-Rep 集成：实际改造说明

> 本文记录**真正落入当前 ms-swift（4.3.0, commit 2d3694fb1）代码**的 B-Rep 三模态集成。
> 配套使用说明见 [`brep_integration_usage.md`](./brep_integration_usage.md)。
> 设计背景与原始方案见 [`brep_encoder_integration.md`](./brep_encoder_integration.md)；
> 早期一版以"动态 import 外部 UV-Net 类"为主的说明见 [`brep_implementation_notes.md`](./brep_implementation_notes.md)，
> 本次实现在其基础上改为 **vendored UV-Net** 并做了若干正确性改良。

---

## 1. 最终架构与数据流

```text
JSONL 的 breps:["/.../xxx.bin"]  (顶层媒体列, 与 <brep> 占位标签一一对应)
   │  RowPreprocessor 保留 breps 列, StdTemplateInputs.breps 接收
   ▼
Qwen3VLBrepTemplate
   ├─ replace_tag('brep')      : 文本里的 <brep> → 1 个 <|brep_pad|>
   ├─ _encode                  : 用框架 _extend_tokens 把 1 个占位符铺成 num_tokens(=64) 个,
   │                             labels/loss_scale 同步扩展; dgl.load_graphs(.bin) 读图
   └─ _data_collator_mm_data   : dgl.batch 合并一个 batch 的图 → encoded['brep_graphs']
   ▼
Qwen3VLModel.forward (打补丁, 注入发生在 _forward_qwen3_vl_or_qwen3_omni)
   inputs_embeds = embed(input_ids)                    # 文本+图像占位
   image/video 注入 (原生 Qwen3-VL 逻辑, 不变)
   ── 新增 B-Rep 注入 (仅当 input_ids 含 <|brep_pad|>) ──
   face_features = brep_encoder(brep_graphs)           # UV-Net → [总面数, 192]
   brep_features = brep_resampler(face_features, counts)# 学习查询注意力 → [B*64, 192]
   brep_embeds   = brep_projector(brep_features)        # MLP → [B*64, llm_hidden]
   inputs_embeds = inputs_embeds.masked_scatter(<|brep_pad|>位置, brep_embeds)
   ▼
Qwen3 语言模型 (因果注意力, 文本/图像/B-Rep token 统一处理) → 文本输出
```

**UV-Net 编码器内部**（vendored，`swift/model/models/uvnet/`）：

```text
DGL face-adjacency 图 (ndata['x']=[N_faces,10,10,7], edata['x']=[N_edges,10,6])
  → 通道维 permute 到 conv 友好布局 (float64→float32)
  → surf_encoder(2D CNN) → 每面 64 维 ; curv_encoder(1D CNN) → 每边 64 维
  → graph_encoder(GNN, 3 层消息传递) → (node_emb[N,64], graph_emb[B,128])
  → local_global_feat = concat(node_emb, 广播 graph_emb) = [N_faces, 192]
```

### 模态表示（关键设计）

| 设计项 | 取值 | 说明 |
|---|---|---|
| B-Rep 占位 token | `<|brep_pad|>`（`add_special_tokens` 新增专用 id） | 与 image token 各自独立 id，注入互不干扰 |
| 每个 B-Rep 的 token 数 | **固定 64**（`BREP_NUM_TOKENS`） | 由 `BrepTokenResampler` 学习查询注意力池化得到 |
| UV-Net 输出 | 每面 192 维（node 64 + graph 128），保留**逐面局部 token** | 不是只取分类 logits，也不是单一全局向量 |
| projector 结构 | `LayerNorm(192)→Linear(192,1024)→GELU→Linear(1024,llm_hidden)` | 与 Qwen3-VL `merger` 同构的两层 MLP |
| token 排列 | `<|brep_pad|>×64` 连续占位，masked_scatter 按行序回填 | 与文本/图像 token 同维，进同一因果序列 |
| labels | B-Rep 占位位置由 `_extend_tokens` 同步置 `-100`（不计 loss） | 长度始终与 input_ids 对齐 |
| 序列长度 | 每 B-Rep 固定 +64；`max_length` 截断保护 | 与面数解耦，避免复杂零件序列尖峰 |

固定 64 token（而非"每面一个 token"）的原因：DGL 面枚举无稳定语义顺序，逐面 token 会对 STEP 导出顺序敏感；复杂零件还会造成序列长度/显存尖峰。Learned-query 注意力对面集合做置换不变池化，输出顺序由 query 决定。

---

## 2. 原方案审查结论

| 原设计（`brep_encoder_integration.md`）主张 | 结论 | 理由 |
|---|---|---|
| 在线 OCC 解析 STEP → 现场建图 | **改为只吃预处理 `.bin`** | 训练进程不依赖 OpenCASCADE；OCC 解析慢，应离线做 |
| 每个 face 一个 token（动态长度） | **改为固定 64 token + 注意力 resampler** | 面顺序不稳定、长序列显存尖峰 |
| 训练在 `_post_encode`、推理在 forward 补丁双路径 | **统一为单一 forward 注入** | 训练/生成共用一条路径，避免两套逻辑漂移 |
| `brep_projector` 不注册任何冻结组即可训练 | **stage2 用 `--trainable_parameters` 显式声明；stage3 放 `--modules_to_save`** | 纯 LoRA 会先冻结所有非 adapter 参数，"未注册即可训练"不成立 |
| UV-Net 输出 256 维 / 需用户写 adapter | **vendored UV-Net，固定输出 192 维，零外部依赖** | 真实 MFCAD checkpoint 的 per-face 富特征是 192 维；部署不应依赖外部 repo |
| 直接用 `UVNetSegmenter`（返回 16 维 logits） | **剥离分类头，返回 192 维 `local_global_feat`** | 16 维类别 logits 丢失几何信息，不适合真训练 |

实测依据：UV-Net checkpoint（`output/072015/best.ckpt`）为 PyTorch-Lightning，key 在 `state_dict` 下、带 `model.` 前缀，结构 `curv_encoder + surf_encoder + graph_encoder + seg(16类)`，`hparams: num_classes=16, crv_in_channels=6`；`.bin` 为同构 DGL face-adjacency 图（DGL magic `0xDD2E4FF046B4A13F` 已核验）。

---

## 3. 修改与新增的文件

### 3.1 框架入口（让 `brep` 成为一等媒体类型，9 个文件）

| 文件 | 改动 | 目的 |
|---|---|---|
| `swift/model/constant.py` | `MLLMModelType.qwen3_vl_brep` | 新模型类型枚举 |
| `swift/template/constant.py` | `MLLMTemplateType.qwen3_vl_brep` | 新模板类型枚举 |
| `swift/model/model_arch.py` | `MLLMModelArch.qwen3_vl_brep` + `register_model_arch` | 声明冻结分组（见 §6） |
| `swift/template/template_inputs.py` | `StdTemplateInputs.breps` 字段、`brep_idx`、`is_multimodal`、`remove_messages_media` 纳入 breps | 让 brep 进入数据结构、触发多模态钩子 |
| `swift/dataset/preprocessor/core.py` | `_pair_keys`/`columns` 加 breps、`_cast_mm_data` 归一 str→list | 顶层 `breps` 列不被数据集 map 丢弃 |
| `swift/template/base.py` | `special_tokens` 加 `<brep>`、`special_keys` 加 breps、`_pre_tokenize`/`_add_default_tags`/root-dir 路径解析纳入 brep | `<brep>` 被识别并触发 `replace_tag` |
| `swift/infer_engine/protocol.py` | `InferRequest.breps` 字段 | 本地 `TransformersEngine` 可直接传 `breps=[...]` |
| `swift/template/templates/qwen.py` | `Qwen3VLBrepTemplate` + `_load_brep_graph` + `_resolve_brep_path` + 注册模板 | Template 三件事 + `.bin` 读取与路径重映射 |
| `swift/model/models/qwen.py` | `_forward_qwen3_vl_or_qwen3_omni` 注入分支、forward 透传 `brep_graphs`、`Qwen3VLBrepLoader`、`_load_attached_brep_weights`、注册模型 | 编码器/桥接挂载 + B-Rep embedding 注入 |

### 3.2 新增模块

| 文件 | 内容 |
|---|---|
| `swift/model/models/uvnet/encoders.py` | **vendored** UV-Net 网络（curve/surface/graph 编码器，逐字来自 AutodeskAILab/UV-Net） |
| `swift/model/models/uvnet/models.py` | `UVNetBrepBackbone`：复用上述编码器，`forward(graph)→[N,192]`（剥离 seg 头，内部处理 float64→float32 与 permute） |
| `swift/model/models/uvnet/__init__.py` | 包导出（导入即拉 `dgl`，故仅被惰性导入） |
| `swift/model/models/brep_encoder.py` | `BrepEncoderConfig`、`ExternalUVNetEncoder`（默认指向 vendored backbone）、`BrepTokenResampler`、`BrepProjector`、checkpoint 加载工具 |
| `examples/train/multimodal/brep/*` | `env.example.sh` / `stage2_projector_align.sh` / `stage3_instruction_lora.sh` / `infer.py` |
| `tests/models/test_qwen3_vl_brep_static.py` | 静态解析 + mock-tensor 形状/注入/state_dict/BN 锁定单测 |

---

## 4. B-Rep 特征注入 Qwen3-VL 的位置

注入集成进 `swift/model/models/qwen.py:_forward_qwen3_vl_or_qwen3_omni`，**`self` 绑定到内层 `Qwen3VLModel`**（由 `_compat_qwen3_vl_mixed_data(model.model, ...)` 决定），因此：

- 子模块挂载点：`inner = model.model` → `model.model.brep_encoder / brep_resampler / brep_projector`；
- 与 `model_arch` 注册路径 `model.brep_encoder` 完全对齐（路径相对顶层 `Qwen3VLForConditionalGeneration`，`model.` 前缀即 `.model`）；
- 训练与 Transformers 生成共用同一 forward；自回归 decode 阶段 `input_ids` 不含 `<|brep_pad|>` → 跳过 UV-Net，不重复编码。

---

## 5. tensor shape 变化

| 阶段 | 张量 | 形状 |
|---|---|---|
| `.bin` 面特征 | `ndata['x']` | `[N_faces, 10, 10, 7]` (float64) |
| `.bin` 边特征 | `edata['x']` | `[N_edges, 10, 6]` |
| UV-Net 输出 | `face_features` | `[ΣN_faces, 192]` |
| resampler 输出 | `brep_features` | `[B*64, 192]`（B=batch 内 B-Rep 数） |
| projector 输出 | `brep_embeds` | `[B*64, llm_hidden]`（如 2B=2048） |
| 注入后 | `inputs_embeds` | `[batch, seq_len, llm_hidden]`（不变，占位行被回填） |
| `input_ids/labels/inputs_embeds` 长度 | 三者一致 | 每个 B-Rep 使 seq_len += 64 |

`192 % num_heads(8) == 0`、`B*64 == <|brep_pad|> 占位符总数`，二者均有运行时断言保护。

---

## 6. 训练参数与冻结策略

`model_arch.qwen3_vl_brep`：
- `vision_tower = ['model.visual', 'model.brep_encoder']` → `--freeze_vit true` 冻结 ViT + UV-Net；
- `aligner = ['model.visual.merger', 'model.visual.deepstack_merger_list']` → 仅图像投影器；
- `language_model = ['model.language_model', 'lm_head']`；
- `brep_resampler` / `brep_projector` **不在任何组**。

| 训练模式 | 命令要点 | 可训练参数 |
|---|---|---|
| 仅 projector/resampler（冻结 LLM+ViT+UV-Net） | `--tuner_type full --freeze_llm true --freeze_vit true --freeze_aligner true --trainable_parameters model.brep_resampler model.brep_projector` | resampler + projector |
| projector + UV-Net（冻结 LLM） | 同上但 `--freeze_vit false`（或把 `model.brep_encoder` 列入 `--trainable_parameters`） | resampler + projector + UV-Net |
| LLM-LoRA + projector | `--tuner_type lora --target_regex '^model\.language_model\..*\.(q_proj\|k_proj\|v_proj\|o_proj\|gate_proj\|up_proj\|down_proj)$' --modules_to_save brep_resampler brep_projector` | LLM(LoRA) + resampler + projector |
| 全参联合 | `--tuner_type full --freeze_llm false --freeze_vit false --freeze_aligner false` | 全部 |

**改良：BatchNorm 锁定**。`ExternalUVNetEncoder.lock_batchnorm()` 重写 `train()`，使 Trainer 调 `model.train()` 时 UV-Net 的 BatchNorm 仍保持 eval（使用预训练 running stats）。这是冻结/微调预训练编码器的标准做法，避免 batch 统计漂移破坏几何特征。可用 `BREP_FREEZE_BATCHNORM=false` 关闭。

---

## 7. checkpoint 保存与恢复

- **保存**：`brep_encoder/brep_resampler/brep_projector` 是挂在 `model.model` 上的真实 `nn.Module`，自动进入 `state_dict`，随 `save_pretrained` 存入 safetensors（key 形如 `model.brep_resampler.*`）。`BrepEncoderConfig` 写入 `model.config.brep_encoder_config`，随 `config.json` 持久化。
- **新增 token 维度一致性（改良）**：`resize_token_embeddings` 后**回写 `config.vocab_size` 与 `text_config.vocab_size`**，保证存档配置与权重一致，续训 `from_pretrained` 不会维度不匹配。
- **恢复**：`Qwen3VLBrepLoader` 在挂载子模块后调用 `_load_attached_brep_weights`：动态挂载模块在 `from_pretrained` 阶段尚不存在、会被当作 unexpected key，故 loader 二次从 safetensors shard 中按 `model.brep_*` 前缀只读这些张量并 `load_state_dict(strict=False)`。也支持 `BREP_MODULES_CKPT=/path/brep_modules.bin`。这样 stage2 的 resampler/projector 能进入 stage3。
- **UV-Net 首训权重**：若未从 swift checkpoint 恢复且设置了 `BREP_UVNET_CKPT`，按 `state_dict_key='state_dict'` + `strip_prefix='model.'` 加载（`seg.*` 作为预期 unexpected key 记录）。

---

## 8. 与原设计不同之处及原因

1. **vendored UV-Net 而非动态 import**（用户决定）：部署到 `/workspace` 不依赖外部 UV-Net repo，避免 `PYTHONPATH`/版本漂移；submodule 命名与 checkpoint key 对齐，`strict=False` 即可加载。
2. **返回 192 维富特征而非 16 维 logits**：剥离分类头，保留 node+graph 表示。
3. **单 forward 注入而非 `_post_encode` 双路径**：训练/生成一致。
4. **固定 64 token + 注意力 resampler**：稳健、显存可控。
5. **BatchNorm 锁定 + vocab_size 回写**：本次新增的两处正确性改良。
6. 不移植 bak 中 `swift/callbacks/activation_cpu_offload.py` 对 FSDP2 的注释改动——那是与 B-Rep 无关的本机环境 hack。

---

## 9. 已完成测试与未验证风险

### 已完成（静态 + 轻量，见 `tests/models/test_qwen3_vl_brep_static.py`，8/8 通过）
- 全部新增/改动 `.py` 语法 `py_compile` 通过；
- `import swift` 正常，且**无需 dgl** 即可完成 `qwen3_vl_brep` 的**模型/模板/model_arch 注册**（lazy import 验证）；
- mock-tensor 验证 resampler `[Σfaces,192]→[B*64,192]`、projector `→[B*64,llm_hidden]`；
- masked_scatter 注入：占位符数 == brep_embeds 行数，`input_ids/labels/inputs_embeds` 长度一致，按行序回填正确；
- 桥接模块参数进入 `state_dict`；
- `BrepEncoderConfig` vendored 默认值与 `from_env` 回退；
- BatchNorm 锁定在 `train(True)` 下保持 eval；
- 示例脚本 bash 语法与 tuner 旗标正确；
- 模板 `_resolve_brep_path` 可导入并对缺失文件给出可定位报错；
- `.bin` DGL magic（`0xDD2E4FF046B4A13F`）格式核验。

### 未验证 / 待目标机验证（无 dgl、无 GPU、无模型权重，不声称通过）
- UV-Net 在真实 `.bin` 上的实际 forward（需 `dgl`，本机 torch 2.12 无匹配 dgl wheel）；
- 完整 Qwen3-VL 加载 + 挂载 + 端到端 forward / 反向；
- 生成时 `brep_graphs` 跨 decode step 在 `model_kwargs` 中的留存；
- `DGLGraph` 通过 ms-swift collator / `to_device` 的搬运兼容性；
- checkpoint 实际 save→reload 往返（含新 token 维度）；
- 分布式（DDP/ZeRO）、AMP、gradient checkpointing 下的数值与显存；
- 真实三阶段训练收敛性。

> 本机 `transformers` 为 5.9.0（高于 `requires` 的 `>=4.57`），与 ms-swift 4.3.0 的实际兼容性未在训练层面验证；目标机请按 `requirements` 安装匹配版本。

---

## 10. 真实环境联调结果（100.70.7.125, 2×A800 80G, torch 2.6.0+cu124, dgl 2.5.0, transformers 4.57.6）

本节为在目标服务器上的**实际运行验证**（区别于本机静态测试）。

### 10.1 联调中发现并修复的真实问题
1. **UV-Net ckpt 依赖 pytorch_lightning**：`/models/UV-Net-CKPT/best.ckpt` 是 Lightning ckpt，目标机无 `pytorch_lightning`，`torch.load` 反序列化报 `No module named 'pytorch_lightning'`。
   **修复（最佳方案）**：用自定义 `Unpickler`（把 `pytorch_lightning/lightning/torchmetrics` 类替换为 Dummy）只抽取 `state_dict`，转存为纯张量文件 `uvnet_brep_statedict.pt`，此后加载**零 PL 依赖**。加载结果 `missing=0, unexpected=14`（14 = 丢弃的 `seg.*` 分类头）。
2. **`model.generate()` 拒绝自定义 `brep_graphs` kwarg**：transformers 的 `_validate_model_kwargs` 按顶层模型签名校验，`brep_graphs` 不在其中 → `ValueError: model_kwargs are not used`。训练直接调 forward 不走此校验，故仅在推理暴露。
   **修复**：`Qwen3VLBrepLoader` 末尾调用新增的 `_patch_brep_generate(model)`——patch 顶层 `_validate_model_kwargs`（校验前剔除 `brep_graphs`）与 `prepare_inputs_for_generation`（把 `brep_graphs` 注入每步 model_inputs，prefill 生效、decode 因无 `<|brep_pad|>` 自动跳过 UV-Net）。

### 10.2 已在真实环境验证通过（从 §9 "未验证"上移）
- **UV-Net 真实 forward**：dgl 读真实 `.bin`（`ndata[N,10,10,7]/edata[N,10,6]`，与设计一致），混合面数 [3,7,155] → `[165,192]` → resampler `[192,192]` → projector `[192,2048]`，特征非退化。
- **`DGLGraph` 过 collator/`to_device`**：训练与推理均无异常（此前标记的风险不存在）。
- **端到端训练**：4 步冒烟 + 全量 stage-2 DDP 均跑通；`trainable=['model.brep_resampler','model.brep_projector']`，冻结策略与日志一致；loss 由 3.48 稳定下降至 2.3（projector/resampler 真实学习）。
- **checkpoint 保存/恢复往返**：保存含 `model.brep_{encoder,resampler,projector}.*`（共 139 张量）；`config.vocab_size==text_config.vocab_size==embed_tokens 行数==151670`（vocab 回写改良生效）；重载后 `_load_attached_brep_weights` 恢复的 brep 权重与磁盘**逐位一致（max|delta|=0）**。
- **生成路径**：修复后推理产出文本，prefill 注入 + decode 跳过均正常。
- **多卡 DDP**：2×A800 正常，无 unused params 报错。

### 10.3 仍待验证
- 三阶段完整收敛质量与下游指标；stage-3 LoRA + `modules_to_save` 的端到端（已具备代码路径，未跑满）；图+brep 三模态同批；更大 batch / ZeRO / 序列并行。
- 注：目标容器内核 3.10（低于推荐 5.5）有告警，未观察到实际问题。

---

## 11. 两阶段训练实测与三模态评测（真实环境，100.70.7.125 / 2×A800 80G）

> 本节为在目标服务器上完整跑完 stage-2 与 stage-3 的真实指标与推理评测，作为"端到端可用"的证据。

### 11.1 Stage-2（投影器对齐，冻结 LLM/ViT/UV-Net，只训 resampler+projector）

| 项 | 数值 |
|---|---|
| 数据 | `brep_train_existing.jsonl` 全量 267,489 条（brep+文本） |
| 配置 | 2×A800 DDP，bf16，1 epoch，8359 步，per_device_bs=4×accum=4 |
| 用时 | ~1h50m（6610s） |
| loss | 3.48 → **1.61**（train_loss 1.606） |
| token_acc | 0.37 → **0.63** |
| 显存 | ~11–21 GiB/卡 |
| 产物 | `output/brep_stage2_full/v0-20260623-062236/checkpoint-8359` |

Stage-2 推理抽检（LLM 全程冻结）：对 4 个真实零件，形状类型 **4/4 判对**（矩形块 / 带圆角孔的矩形板 / 圆柱体 / 矩形箱体）。

### 11.2 Stage-3（LoRA 指令微调，三模态防遗忘混合）

| 项 | 数值 |
|---|---|
| 组合数据 | brep#40000 + `cad_sft_fixed.jsonl`(13110：460 图文+12650 文本) + `alpaca-gpt4-data-zh#8000` ≈ 61k |
| 配置 | 2×A800 DDP，bf16，1 epoch，1910 步，LoRA(r=16,α=32) on language_model + `modules_to_save brep_resampler brep_projector` |
| 可训练参数 | 19.89M / 2150M（**0.925%**） |
| 用时 | ~1h33m（5600s） |
| loss | 1.76 → **1.42**（train_loss 1.466） |
| token_acc | 0.60 → **0.64** |
| 显存 | 峰值 ~76.7 GiB/卡（图像 batch + max_length 4096） |
| 产物 | `output/brep_stage3_lora/v1-20260623-085059/checkpoint-1910`（LoRA adapter，推理时 base 用 stage-2 的 checkpoint-8359） |

训练曲线平稳（grad_norm 0.3–0.8，无尖峰/NaN，cosine LR 正常退火），无崩溃。

### 11.3 三模态评测（stage-3：base=stage2/ckpt-8359 + adapter=stage3/ckpt-1910）

**TEST A — B-Rep 几何（信息只能来自几何）**

| 问题 | Ground-truth | 预测 | 判定 |
|---|---|---|---|
| 这个模型表示什么 | 矩形块 | 矩形块（顶/底略圆润） | ✅ 形状对 |
| 描述该实体 | 带圆角和中心孔的矩形板 | 矩形块，顶底平整边缘笔直 | ⚠️ 形状对、漏圆角/孔 |
| 定义此模型 | 圆柱体 | 圆柱形对象（中空+圆角边缘） | ✅ 形状对 |

**TEST B — CAD 图像（验证视觉未遗忘）**
- 三视图形成 + 图 → 连贯输出"分面投影/投影面展开/三视图形成"等工程制图内容 ✅；
- 截交线 + 图 → 正确列出截交线性质（共有线、素线/母线投影…）✅，但后段出现重复。

**TEST C — 纯文本（验证语言未遗忘）**
- "什么是机器学习" → 准确的一句话定义 ✅；
- 三视图方位信息 → 准确结构化（主视图长+高 / 俯视图长+宽 / 左视图高+宽）✅。

### 11.4 结论与质量观察

- ✅ **三模态端到端打通**：B-Rep 几何、CAD 图像、纯文本均可用；
- ✅ **无灾难性遗忘**：视觉与语言能力均保留（防遗忘混合数据生效）；
- ✅ 学到 CAD 领域知识（三视图/截交线等回答领域正确）；
- ⚠️ 质量待优化（非能力缺陷）：贪心解码 + 2B 小模型 + 仅 1 epoch 导致**偶有重复**、**几何细节偶有遗漏**。
- 改进优先级：① 推理加 `repetition_penalty`；② 多 epoch / 提高 brep 占比；③ 更大模型（32B + ZeRO-3）；④ 更精确的 B-Rep 几何标注数据。
