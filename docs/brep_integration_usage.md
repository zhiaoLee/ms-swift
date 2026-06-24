# Qwen3-VL B-Rep：部署、训练与推理说明

> 配套实现说明见 [`brep_integration_implementation.md`](./brep_integration_implementation.md)。
> 全部命令基于 ms-swift 4.3.0 真实 CLI（`swift sft` / `swift infer`）。

---

## 1. 环境与依赖

```bash
# 基础（ms-swift 已声明）
pip install "transformers>=4.57" "qwen_vl_utils>=0.0.14" decord

# B-Rep 专用：DGL（必须与目标机的 torch/CUDA 版本匹配）
# 例：torch 2.4 + cu121
pip install dgl -f https://data.dgl.ai/wheels/torch-2.4/cu121/repo.html

# 安装 ms-swift（仓库根目录）
pip install -e .
```

- UV-Net 网络已 **vendored** 进 `swift/model/models/uvnet/`，**无需**克隆 AutodeskAILab/UV-Net、无需设置 `PYTHONPATH`、无需写 adapter。
- 仅当训练进程**在线**从 STEP 现场建图时才需要 OpenCASCADE/occwl；本实现只吃预处理好的 `.bin`，**训练机不需要 OCC**。
- `dgl` 仅在“加载 `qwen3_vl_brep` 模型 / 编码 B-Rep”时才被导入；纯文本/纯图像功能不受影响。

---

## 2. UV-Net checkpoint 放置

把阶段一（MFCAD）训练好的 UV-Net checkpoint 放到目标机，例如 `/workspace/checkpoints/uvnet_mfcad/best.ckpt`，并通过环境变量指定：

```bash
export BREP_UVNET_CKPT=/workspace/checkpoints/uvnet_mfcad/best.ckpt
```

默认按 PyTorch-Lightning 布局读取（key 在 `state_dict` 下、带 `model.` 前缀）。若你的 checkpoint 布局不同：

```bash
export BREP_CKPT_STATE_DICT_KEY=state_dict   # 或留空: ""
export BREP_CKPT_STRIP_PREFIX=model.         # 剥离前缀使 key 对齐 curv_encoder.* 等
```

加载是 `strict=False`：`seg.*`（分类头）会作为预期 unexpected key 打印，属正常。

---

## 3. 数据格式

每行一个 JSON（JSONL）。媒体用 `<brep>` / `<image>` 占位标签，真实路径放顶层列表，标签顺序 = 列表顺序、标签数量 = 文件数量。

**纯 B-Rep + 文本（阶段二）**，与现有 `brepdata_traindata_133k_zh_swift.jsonl` 一致：

```json
{"messages": [{"role": "user", "content": "<brep>这个 B-rep 文件中的 CAD 模型表示什么？"},
              {"role": "assistant", "content": "一个顶部和底部平整、边缘笔直的矩形块。"}],
 "breps": ["/root/ai/ms-swift/datas/breps/00359148.bin"]}
```

**图纸 + B-Rep + 文本（阶段三三模态）**：

```json
{"messages": [{"role": "user", "content": "<image><brep>结合图纸与三维模型分析加工工艺。"},
              {"role": "assistant", "content": "……"}],
 "images": ["/workspace/datas/drawings/dwg_00305.png"],
 "breps":  ["/workspace/datas/breps/part_00305.bin"]}
```

> 现有 JSONL 里的 `breps` 路径是远端 `/root/ai/ms-swift/datas/breps/*.bin`。本机/目标机路径不同时，用下节的路径重映射，无需改数据。

---

## 4. 路径重映射（数据在另一台机器生成）

```bash
# 方式 A：basename 查找（路径不存在时，去该目录按文件名找）
export BREP_DATA_ROOT=/workspace/datas/breps
# 方式 B：精确前缀替换
export BREP_PATH_PREFIX_FROM=/root/ai/ms-swift/datas/breps
export BREP_PATH_PREFIX_TO=/workspace/datas/breps
```

找不到文件时模板会抛出包含原始路径与重映射提示的 `FileNotFoundError`。

---

## 5. 训练命令

先准备环境变量（推荐用模板）：

```bash
cp examples/train/multimodal/brep/env.example.sh examples/train/multimodal/brep/env.sh
# 编辑 env.sh：BREP_UVNET_CKPT / BREP_DATA_ROOT / BREP_DATASET
source examples/train/multimodal/brep/env.sh
```

### 5.1 阶段二：仅训练 resampler + projector（projector-only）

```bash
bash examples/train/multimodal/brep/stage2_projector_align.sh
```

等价于：

```bash
swift sft \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --model_type qwen3_vl_brep --template qwen3_vl_brep \
  --tuner_type full \
  --dataset "$BREP_DATASET" \
  --freeze_llm true --freeze_vit true --freeze_aligner true \
  --trainable_parameters model.brep_resampler model.brep_projector \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 --per_device_train_batch_size 2 --gradient_accumulation_steps 8 \
  --learning_rate 2e-4 --max_length 2048 \
  --dataset_num_proc 1 --dataloader_num_workers 0 --load_from_cache_file false \
  --ddp_find_unused_parameters true \
  --output_dir output/qwen3_vl_brep_stage2
```

> 启动后第一件事：核对可训练参数应只有 `model.brep_resampler.*` 与 `model.brep_projector.*`。

### 5.2 阶段三：LLM-LoRA + projector（三模态指令微调）

```bash
STAGE2_MODEL=output/qwen3_vl_brep_stage2/checkpoint-xxx \
bash examples/train/multimodal/brep/stage3_instruction_lora.sh
```

等价于：

```bash
swift sft \
  --model output/qwen3_vl_brep_stage2/checkpoint-xxx \
  --model_type qwen3_vl_brep --template qwen3_vl_brep \
  --tuner_type lora \
  --dataset "$BREP_DATASET" \
  --target_regex '^model\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$' \
  --modules_to_save brep_resampler brep_projector \
  --lora_rank 64 --lora_alpha 16 --lora_dropout 0.05 \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 --max_length 2048 \
  --ddp_find_unused_parameters true \
  --output_dir output/qwen3_vl_brep_stage3_lora
```

### 5.3 训练 UV-Net（可选：冻结 LLM，训练 projector + UV-Net）

在阶段二基础上解冻 UV-Net：

```bash
# 把 model.brep_encoder 一并列入可训练参数（并去掉对它的冻结）
swift sft ... --freeze_vit true \
  --trainable_parameters model.brep_resampler model.brep_projector model.brep_encoder
# 注：BatchNorm 默认锁定(eval)以保护预训练统计量；如需更新可设 BREP_FREEZE_BATCHNORM=false
```

### 5.4 全参联合（可选）

```bash
swift sft ... --tuner_type full --freeze_llm false --freeze_vit false --freeze_aligner false
```

---

## 6. 推理

```bash
source examples/train/multimodal/brep/env.sh   # 至少需要 BREP_DATA_ROOT
python examples/train/multimodal/brep/infer.py \
  --model output/qwen3_vl_brep_stage2/checkpoint-xxx \
  --brep /workspace/datas/breps/00000126.bin \
  --prompt "请描述这个CAD零件的几何特征。"
# 叠加 stage3 LoRA：再加 --adapter output/qwen3_vl_brep_stage3_lora/checkpoint-xxx
```

代码内构造请求（仅 `TransformersEngine` 支持）：

```python
from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine
engine = TransformersEngine('output/qwen3_vl_brep_stage2/checkpoint-xxx',
                            model_type='qwen3_vl_brep', template_type='qwen3_vl_brep')
req = InferRequest(messages=[{'role': 'user', 'content': '<brep>这个零件有几种面？'}],
                   breps=['/workspace/datas/breps/00000126.bin'])
print(engine.infer([req], RequestConfig(max_tokens=256, temperature=0))[0].choices[0].message.content)
```

> vLLM / SGLang / LMDeploy 不认识自定义 DGL 输入与 encoder，**未适配**；推理请用 `TransformersEngine`。
> 纯文本 / 纯图像请求仍可正常工作（不传 `breps` 即走原生 Qwen3-VL 路径）。

---

## 7. checkpoint 恢复

- **续训**：直接把上一阶段 `output_dir/checkpoint-xxx` 作为 `--model` 传入。Loader 会从其 safetensors 中二次加载 `model.brep_*`（resampler/projector/UV-Net），并因为 `config.brep_encoder_config` 已持久化而无需任何 `BREP_*` 环境变量；新 token 维度天然一致。
- **显式指定桥接权重**：`export BREP_MODULES_CKPT=/path/brep_modules.bin`。
- **stage3 LoRA 推理**：base 用 stage2 全量目录，`--adapter` 指 stage3 LoRA 目录（`brep_resampler/brep_projector` 在 `modules_to_save` 中随 adapter 保存）。

---

## 8. 常见错误排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: No module named 'dgl'` | 未装 DGL | 按 §1 安装与 torch/CUDA 匹配的 dgl |
| `FileNotFoundError: B-Rep graph not found: ...` | `.bin` 路径与本机不符 | 配 `BREP_DATA_ROOT` 或 `BREP_PATH_PREFIX_*`（§4） |
| `Only preprocessed DGL .bin files are supported` | 传了 `.step/.stp` | 先离线转 `.bin`（UV-Net `process/solid_to_graph.py`） |
| `Each B-Rep .bin must contain exactly one DGL graph` | 一个 `.bin` 存了多图 | 每文件只存一个图 |
| `Found N <brep> placeholders for M B-Rep files` | 占位符数 ≠ breps 数 | 标签数量与 `breps` 列表对齐 |
| `A B-Rep graph contains no face nodes` | 空/退化图 | 检查该 STEP→`.bin` 预处理是否失败 |
| `hidden_size=... must be divisible by num_heads` | resampler 头数不整除特征维 | 改 `BREP_RESAMPLER_HEADS`（192 可用 8/6/4…） |
| `B-Rep encoder returned X tokens, but the prompt contains Y` | token 铺开数与 resampler 输出不一致 | 确认 `BREP_NUM_TOKENS` 与续训配置一致 |
| UV-Net 加载日志 `unexpected=[seg...]` | 剥离了分类头 | 正常，非错误 |
| 多卡某 rank 无 B-Rep 报 unused params | DDP 找不到未用参数 | 已默认 `--ddp_find_unused_parameters true` |

---

## 9. 部署到目标服务器

目标：`100.70.7.125:8022`，用户 `root`，项目路径 `/workspace`。**认证信息请用安全方式获取（SSH key / 交互输入），不要写进脚本、文档或 Git。**

```bash
# 0) 登录（端口 8022）；密码/密钥请安全获取，勿入库
ssh -p 8022 root@100.70.7.125

# 1) 同步代码（在本机执行；排除大文件）
rsync -avz -e "ssh -p 8022" \
  --exclude '.git' --exclude 'output' --exclude '*.ckpt' --exclude '__pycache__' \
  /Users/yaoyao/Work/_ZS/codes/ms-swift/ root@100.70.7.125:/workspace/ms-swift/

# 2) 远端安装依赖（按目标机 torch/CUDA 选 dgl wheel）
ssh -p 8022 root@100.70.7.125 'cd /workspace/ms-swift && pip install -e . && \
  pip install dgl -f https://data.dgl.ai/wheels/torch-<X.Y>/cu<NNN>/repo.html'

# 3) 上传 UV-Net checkpoint 与（部分/全部）.bin
rsync -avz -e "ssh -p 8022" /local/uvnet_mfcad/best.ckpt \
  root@100.70.7.125:/workspace/checkpoints/uvnet_mfcad/best.ckpt
rsync -avz -e "ssh -p 8022" /local/breps/ root@100.70.7.125:/workspace/datas/breps/

# 4) 配置环境并冒烟验证注册（无需 GPU/数据）
ssh -p 8022 root@100.70.7.125 'cd /workspace/ms-swift && \
  python -c "from swift.model import MODEL_MAPPING; \
             from swift.template.register import TEMPLATE_MAPPING; \
             print(\"model\", \"qwen3_vl_brep\" in MODEL_MAPPING); \
             print(\"template\", \"qwen3_vl_brep\" in TEMPLATE_MAPPING)"'

# 5) 起训（见 §5）
ssh -p 8022 root@100.70.7.125 'cd /workspace/ms-swift && \
  source examples/train/multimodal/brep/env.sh && \
  bash examples/train/multimodal/brep/stage2_projector_align.sh'
```

> 部署前务必在目标机用 §5.1 的 stage2 跑几十步小数据冒烟，确认：① 可训练参数列表正确；② UV-Net checkpoint 加载日志的 missing/unexpected 符合预期；③ B-Rep `.bin` 能被读到（路径重映射生效）；④ 不报 dgl/形状错误。再放全量数据。
