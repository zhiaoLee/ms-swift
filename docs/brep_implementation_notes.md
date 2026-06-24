# Qwen3-VL B-Rep 实际改造说明

本文记录本次真正落入代码的改造。原始技术方案中的 STEP 在线解析、按 face 动态展开、训练/推理双路径注入没有采用；实现以已有 UV-Net checkpoint 和预处理 DGL `.bin` 为输入。

## 1. 最终数据链路

```text
JSONL 的 breps 路径
  → dgl.load_graphs(.bin)
  → 用户已有的 MFCAD UV-Net backbone
  → learned-query resampler（每个 CAD 固定 64 token）
  → BrepProjector
  → 替换 prompt 中的 <|brep_pad|>
  → Qwen3-VL language model
```

固定长度 resampler 的原因：DGL face 枚举没有稳定语义顺序，直接将每个 face 作为带位置编码的 LLM token 会对 STEP 导出顺序敏感；复杂零件也会造成序列长度和显存尖峰。Learned queries 对 face 集合做注意力池化，输出顺序由 query 决定而不是由 face 编号决定。

## 2. 框架入口改造

- `swift/template/template_inputs.py`：`StdTemplateInputs` 新增 `breps` 和 `brep_idx`，消息中的 `{"type":"brep"}` 或顶层 `breps` 都能进入模板。
- `swift/template/base.py`：将 `<brep>` 纳入特殊标签、默认标签补齐、预 token 化和路径预处理。特别补了 `_pre_tokenize` 的 `brep` 分支；仅把标签放进 `special_tokens` 并不会调用 `replace_tag`。
- `swift/dataset/preprocessor/core.py`：把 `breps` 加入数据集标准字段，避免 Hugging Face dataset map 阶段静默丢列。
- `swift/infer_engine/protocol.py`：本地 `TransformersEngine` 的 `InferRequest` 可以直接传 `breps=[...]`。

## 3. Template 改造

`Qwen3VLBrepTemplate` 完成三件事：

1. 将 `<brep>` 换成一个 `<|brep_pad|>`；
2. 每个 B-Rep 将占位符扩成固定数量 token，并同步扩展 `labels/loss_scale`；
3. 加载和 batch DGL 图。

模板只接受 `.bin`，故训练进程不依赖 OpenCASCADE。路径支持：

- `BREP_DATA_ROOT=/local/breps`：远端路径不存在时按 basename 查找；
- `BREP_PATH_PREFIX_FROM` + `BREP_PATH_PREFIX_TO`：做精确前缀替换。

这用于处理现有 JSONL 中 `/root/ai/ms-swift/datas/breps/*.bin` 与本机路径不一致的问题。

## 4. UV-Net 接入方式

`swift/model/models/brep_encoder.py` 没有复制 Autodesk UV-Net 源码，而是动态导入训练时使用的真实类：

```bash
export PYTHONPATH=/path/to/UV-Net:$PYTHONPATH
export BREP_ENCODER_CLASS=your_uvnet_adapter:MFCADUVNetBackbone
```

适配器要求最终返回 `[total_faces, encoder_output_dim]`。支持两种调用方式：

- `BREP_FORWARD_MODE=graph`：`encoder(graph)`；
- `BREP_FORWARD_MODE=graph_data`：`encoder(node_features, edge_features, graph)`。

如果原 MFCAD 模型的 `forward` 返回分类 logits，建议在原 UV-Net 项目旁写一个很薄的 backbone wrapper，返回分类头之前的 per-face feature。不要把面类别 logits 当作唯一几何表示，除非只是做链路冒烟验证。

Checkpoint 支持 `state_dict/model_state_dict/model` 常见包装，可用 `BREP_CKPT_STATE_DICT_KEY` 和 `BREP_CKPT_STRIP_PREFIX` 对齐 key。

## 5. 模型与 forward 改造

- 新模型类型：`qwen3_vl_brep`；新模板：`qwen3_vl_brep`。
- 子模块挂在原始 `Qwen3VLModel` 上，参数名为：
  - `model.brep_encoder.*`
  - `model.brep_resampler.*`
  - `model.brep_projector.*`
- B-Rep 注入集成进现有 `_forward_qwen3_vl_or_qwen3_omni`，训练和 Transformers 生成共用一条路径。
- 自回归生成只在 prompt 中存在 `<|brep_pad|>` 时运行 UV-Net；后续 cached token step 不再重复编码 CAD。
- 图片/视频仍走原始 Qwen3-VL visual/deepstack 路径，B-Rep token 作为普通一维序列位置进入语言模型。

目前只承诺 `TransformersEngine`。vLLM、SGLang、LMDeploy 不认识自定义 DGL 输入和 encoder cache，未做适配。

## 6. Checkpoint 恢复

动态挂载模块在基础 Qwen3-VL 执行 `from_pretrained` 时尚不存在。完整训练 checkpoint 中虽然会保存 `model.brep_*`，Transformers 初次加载会把它们视为 unexpected keys。

Loader 在挂载模块后，会按 key 从 checkpoint 的 safetensors shard 中只读取 `model.brep_*` 张量并二次加载。这样 Stage 2 的 resampler/projector 能进入 Stage 3，而不是随机重置。也支持显式 `BREP_MODULES_CKPT=/path/brep_modules.bin`。

## 7. 训练策略

### Stage 2

使用 `tuner_type=full`，冻结 LLM、ViT、视觉 aligner 和 UV-Net，只训练 resampler/projector。原方案漏写 `tuner_type=full` 时，freeze 参数不会按预期生效。

### Stage 3

使用语言模型限定正则的 LoRA，并把 `brep_resampler`、`brep_projector` 放入 `modules_to_save`。普通 LoRA 会先冻结所有非 adapter 参数，因此不能依赖“projector 没注册到 model_arch，所以自然可训练”。

## 8. 已知边界

- 当前只支持一个 `.bin` 中恰好一个 DGL graph。
- heterogeneous graph 必须设置 `BREP_NODE_TYPE`。
- 多卡 batch 中可能有不含 B-Rep 的 rank，示例启用了 `ddp_find_unused_parameters=true`。
- UV-Net/DGL 与 ZeRO-3 未验证，首轮建议单卡或普通 DDP。
- 现有 267,513 行数据可用于 B-Rep 对齐与指令训练，但不是图片+B-Rep 三模态数据；真正三模态 Stage 3 还应混入图纸样本及 image-only/text-only 防遗忘数据。
- 当前输出是文本，不是 STEP/B-Rep 生成器。

