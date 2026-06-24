# Qwen3-VL B-Rep 训练与部署

## 1. 准备环境

除 ms-swift 的 Qwen3-VL 依赖外，安装与你的 PyTorch/CUDA 匹配的 DGL。把真实 UV-Net 项目放入 `PYTHONPATH`。

```bash
cd /Users/yaoyao/Work/_ZS/codes/ms-swift
cp examples/train/multimodal/brep/env.example.sh examples/train/multimodal/brep/env.sh
vim examples/train/multimodal/brep/env.sh
source examples/train/multimodal/brep/env.sh
```

必须确认：

1. `BREP_ENCODER_CLASS` 能 import；
2. 该类输出每个 face 的 backbone 特征，而不是整个零件一个向量；
3. `BREP_ENCODER_OUTPUT_DIM` 与输出最后一维一致；
4. `BREP_UVNET_CKPT` 的 key 能通过 `STATE_DICT_KEY/STRIP_PREFIX` 加载；
5. `BREP_DATA_ROOT` 下存在 JSONL 所引用 basename 对应的 `.bin`。

现有数据文件：

```text
/Users/yaoyao/Work/_ZS/datasets/开源数据集/BrepLLM_data/
  brepdata_traindata_133k_zh_swift.jsonl   267,513 行
  brepdata_test_1k_zh_swift.jsonl
```

虽然文件名写 133k，但实际 JSONL 是 267,513 行，推测同一 CAD 有多条问答。

## 2. Stage 2：训练几何桥接层

```bash
NPROC_PER_NODE=1 \
STAGE2_OUTPUT_DIR=output/qwen3_vl_brep_stage2 \
bash examples/train/multimodal/brep/stage2_projector_align.sh
```

启动日志中应确认可训练参数只来自：

```text
model.brep_resampler.*
model.brep_projector.*
```

不要直接进入大规模训练。首次动态验证时建议先用少量数据检查 UV-Net 输出 shape、占位 token 数和 checkpoint key；本次代码提交没有执行这些动态测试。

## 3. Stage 3：LoRA 指令微调

```bash
STAGE2_MODEL=output/qwen3_vl_brep_stage2/checkpoint-last \
STAGE3_OUTPUT_DIR=output/qwen3_vl_brep_stage3_lora \
bash examples/train/multimodal/brep/stage3_instruction_lora.sh
```

Stage 3 checkpoint 是 LoRA adapter，不是独立完整模型。部署时需要：Stage 2 base checkpoint + Stage 3 adapter。

现有数据没有图片字段，因此这一步先训练 B-Rep 问答。如果后续构造真正三模态数据，可把多个数据集一起传给 `--dataset`，并保留 image-only/text-only 数据。模板允许一条消息同时包含 `<image><brep>`。

## 4. 本地 Transformers 推理

只用 Stage 2：

```bash
source examples/train/multimodal/brep/env.sh
python examples/train/multimodal/brep/infer.py \
  --model output/qwen3_vl_brep_stage2/checkpoint-last \
  --brep /local/path/to/00359148.bin \
  --prompt '这个零件有哪些几何和加工特征？'
```

加载 Stage 3 LoRA：

```bash
python examples/train/multimodal/brep/infer.py \
  --model output/qwen3_vl_brep_stage2/checkpoint-last \
  --adapter output/qwen3_vl_brep_stage3_lora/checkpoint-last \
  --brep /local/path/to/00359148.bin
```

## 5. 部署限制

当前使用本地 `TransformersEngine`。不要直接切换 `--infer_backend vllm/sglang/lmdeploy`：这些后端需要单独注册 B-Rep encoder、输入 mapper、固定 token 数和 encoder cache。若要 HTTP 服务，建议先在 ms-swift Transformers server 路径上扩展请求 schema 的 `breps` 字段；本次只打通了本地 `InferRequest`。

## 6. 常见错误

- `B-Rep graph not found`：设置 `BREP_DATA_ROOT` 或路径前缀映射。
- `UV-Net output dim ... expected ...`：修改 wrapper 或 `BREP_ENCODER_OUTPUT_DIM`。
- `must be set for a heterogeneous DGL graph`：设置 `BREP_NODE_TYPE=face`（以实际图 schema 为准）。
- checkpoint 大量 missing/unexpected：核对 `BREP_CKPT_STATE_DICT_KEY`、`BREP_CKPT_STRIP_PREFIX` 和训练时类定义。
- placeholder 数不一致：检查 `BREP_NUM_TOKENS` 是否与 Stage 2 checkpoint 保存的 `brep_encoder_config` 一致；续训优先使用 checkpoint 内配置，不要随意改变。

