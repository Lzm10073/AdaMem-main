# AdaMem 实验手册：8xH100 逐步操作指南

> 本文档是在 8xH100 集群上跑通 AdaMem 全流程的实战手册。
> 按顺序执行，每一步都有具体命令、预期输出、常见问题排查。

---

## 目录

- [Step 0: 环境搭建](#step-0-环境搭建)
- [Step 1: Sanity Check（冒烟测试）](#step-1-sanity-check冒烟测试)
- [Step 2: Pilot Run（快速验证）](#step-2-pilot-run快速验证)
- [Step 3: Phase 1 全量预训练](#step-3-phase-1-全量预训练)
- [Step 4: Phase 2 任务微调](#step-4-phase-2-任务微调)
- [Step 5: 评测](#step-5-评测)
- [Step 6: Ablation Studies](#step-6-ablation-studies)
- [Step 7: 分析与可视化](#step-7-分析与可视化)
- [附录 A: 配置速查](#附录-a-配置速查)
- [附录 B: 资源估算](#附录-b-资源估算)
- [附录 C: 故障排查](#附录-c-故障排查)

---

## Step 0: 环境搭建

### 0.1 创建环境

```bash
# conda 或 venv 均可
conda create -n adamem python=3.11 -y
conda activate adamem

# 安装 PyTorch（H100 需要 CUDA 12.x）
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121

# 安装 AdaMem（开发模式 + 评测依赖）
cd /path/to/AdaMem
pip install -e ".[eval,dev]"
```

### 0.2 验证环境

```bash
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU count: {torch.cuda.device_count()}')
print(f'GPU name: {torch.cuda.get_device_name(0)}')
print(f'bf16 support: {torch.cuda.is_bf16_supported()}')
"
```

**预期输出：**
```
PyTorch: 2.10.0+cu128
CUDA available: True
GPU count: 8
GPU name: NVIDIA H100 80GB HBM3
bf16 support: True
```

### 0.3 安装额外依赖

```bash
# W&B（实验追踪）
pip install wandb
wandb login

# accelerate（多卡训练时使用）
pip install accelerate

# tmux（长时间训练必备，断开 SSH 后进程不会中断）
sudo yum install -y tmux   # Amazon Linux 2
# sudo apt install -y tmux  # Ubuntu/Debian
```

### 0.4 使用 tmux 管理训练会话

全量预训练通常需要数小时甚至数天，SSH 断连会导致进程被杀。**强烈建议在 tmux 中启动所有训练任务。**

```bash
# 创建新会话
tmux new -s adamem

# 在 tmux 里启动训练命令（例如）
accelerate launch --num_processes 8 experiments/step1_pretrain.py \
    --config experiments/configs/pretrain.yaml

# 断开会话（训练继续在后台跑）
# 按 Ctrl+b，然后按 d

# 重新连接（SSH 重连后）
tmux attach -t adamem

# 查看所有会话
tmux ls

# 杀掉会话（训练完成后清理）
tmux kill-session -s pretrain
```

**常用快捷键（在 tmux 会话内）：**

| 操作 | 快捷键 |
|------|--------|
| 断开会话 | `Ctrl+b` 然后 `d` |
| 上下翻滚输出 | `Ctrl+b` 然后 `[`，用方向键翻页，`q` 退出 |
| 新建窗口 | `Ctrl+b` 然后 `c` |
| 切换窗口 | `Ctrl+b` 然后 `n`(下一个) / `p`(上一个) |

### 0.4 验证 AdaMem 包

```bash
python -c "
import adamem
from adamem.config import AdaMemConfig
from adamem.models.adamem import AdaMem

c = AdaMemConfig.from_yaml('configs/default.yaml')
m = AdaMem(c.model)
print(f'AdaMem OK, trainable params (before LLM): {m.num_trainable_params():,}')
"
```

### 0.5 下载模型（提前缓存，避免训练时下载）

```bash
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
model_name = 'Qwen/Qwen2.5-0.5B'
print(f'Downloading {model_name}...')
AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
print('Done.')
"
```

---

## Step 1: Sanity Check（冒烟测试）

**目的：** 在单卡上验证模型能正确构建、前向传播、反向传播、过拟合单样本。

**耗时：** ~5 分钟

```bash
python experiments/step0_sanity_check.py --model_name Qwen/Qwen2.5-0.5B --device cuda
```

**预期输出：** 6 个 check 全部 PASS

```
Check 1: Model Construction              PASS
Check 2: Forward Pass (shape verification) PASS
Check 3: Gradient Flow                    PASS
Check 4: Single-Sample Overfit (200 steps) PASS   # loss reduction > 50%
Check 5: Perplexity Baselines             PASS   # 所有 PPL 有限
Check 6: Coarse Memory Caching            PASS   # max diff < 1e-4

6/6 checks passed.
```

**6 个 check 分别验证什么：**

| Check | 验证内容 | 失败说明什么 |
|-------|---------|-------------|
| 1 | 模型构建 + LLM 冻结 + 可训练参数 | 依赖/配置问题 |
| 2 | 前向传播输出形状 [B, K+Lq, V] | 维度对齐 bug |
| 3 | 梯度只流过 encoder/resampler/projection，LLM 无梯度 | freeze 逻辑有误 |
| 4 | 200 步内能过拟合单样本（loss 降 >50%） | 学习能力有问题 |
| 5 | AdaMem/无记忆/随机记忆三个基线的 PPL 都是有限值 | 数值不稳定 |
| 6 | 同一输入两次 encode_context 输出一致 | 缓存确定性问题 |

**如果 check 4 失败：** 学习率可能太小或模型初始化有问题，检查 `out.loss` 是否 NaN。

---

## Step 2: Pilot Run（快速验证）

**目的：** 用缩减的数据和步数跑通完整的 Phase 1 + Phase 2 流程，验证训练管线无 bug。

**耗时：** ~30-60 分钟（单卡）

### 2.1 Phase 1 Pilot

```bash
python experiments/step1_pretrain.py \
    --config experiments/configs/pilot.yaml \
    --pilot \
    --output_dir outputs/pilot \
    --device cuda
```

**Pilot 模式参数覆盖：**
- `max_steps`: 1000（原 50K）
- `warmup_steps`: 100（原 500）
- `max_tokens`: 10M（原 2B）
- `log_every`: 10
- `eval_every`: 200
- `save_every`: 500

**关注指标：**
```
step=100  loss=8.xxxx  cont=7.xxxx  distill=1.xxxx  lr=3.00e-04  grad_norm=2.xxx
step=200  loss=7.xxxx  cont=6.xxxx  distill=1.xxxx  ...
...
step=1000 loss=5.xxxx  cont=4.xxxx  distill=0.xxxx  ...
```

**验证通过的标准：**
- loss 持续下降（不需要降到很低，下降趋势即可）
- 没有 NaN/Inf
- `val_perplexity` 在 eval 时输出有限值
- `outputs/pilot/final/` 目录生成了 `model.pt`, `config.yaml`, `meta.json`

### 2.2 Phase 2 Pilot

```bash
python experiments/step2_finetune.py \
    --config experiments/configs/finetune_longbench.yaml \
    --checkpoint outputs/pilot/final \
    --output_dir outputs/pilot/phase2 \
    --max_steps 500 \
    --eval_every 100
```

**关注指标：**
```
2026-03-13 20:26:18 [INFO] step2_finetune: Starting Phase 2 training for 500 steps...
2026-03-13 20:26:18 [INFO] step2_finetune: Epoch 1
2026-03-13 20:27:00 [INFO] step2_finetune: Step 50/500 | loss: 4.4587 (ans: 4.0396, ctr: 4.0911, div: 0.9944) | lr: 2.57e-05 | speed: 1.21 steps/s
2026-03-13 20:27:17 [INFO] step2_finetune: Epoch 2
2026-03-13 20:27:40 [INFO] step2_finetune: Step 100/500 | loss: 3.7183 (ans: 3.3026, ctr: 4.0589, div: 0.9816) | lr: 5.05e-05 | speed: 1.23 steps/s
2026-03-13 20:27:40 [INFO] step2_finetune: Running evaluation at step 100...
2026-03-13 20:31:13 [INFO] step2_finetune: Eval step 100: F1=0.0353, EM=0.0200 (n=50)
2026-03-13 20:31:14 [INFO] step2_finetune: Saved checkpoint at step 100 to outputs/pilot/phase2/best
2026-03-13 20:31:14 [INFO] step2_finetune: New best F1: 0.0353
```

**验证通过的标准：**
- 三个损失分量都在下降（answer 下降最明显）
- F1 > 0（即使很低也行，说明模型在学东西）
- `outputs/pilot/phase2/final/` 生成

### 2.3 一键 Pilot（替代方案）

```bash
bash experiments/run_all.sh --pilot --skip-ablations
```

这会自动执行 sanity check → Phase 1 pilot → Phase 2 pilot → 评测 → 分析。

---

## Step 3: Phase 1 全量预训练

**目的：** 在 FineWeb 上训练 ChunkEncoder + Resampler + Projection（LLM 冻结）。

**耗时估算：** ~6-12 小时（单卡，50K steps, batch=8, grad_accum=4）

### 3.1 单卡训练

```bash
python experiments/step1_pretrain.py \
    --config experiments/configs/pretrain.yaml \
    --output_dir outputs/pretrain \
    --device cuda
```

### 3.2 多卡训练（推荐，8xH100）

目前 `step1_pretrain.py` 是自定义训练循环，不直接支持 `accelerate launch`。两个方案：

**方案 A: 用 Trainer（如果你需要多卡 DDP）**

```bash
# 先配置 accelerate
accelerate config
# 选择：multi-GPU, 8 GPUs, bf16

# 用 trainer.py 的 Accelerate 集成
python scripts/train.py --phase 1 --config experiments/configs/pretrain.yaml
```

**方案 B: 单卡加大 batch（简单有效）**

8xH100 每卡 80GB VRAM。Qwen2.5-0.5B 冻住只占 ~1GB，AdaMem 可训练参数 ~20M。
单卡跑 Phase 1 绰绰有余，瓶颈在 I/O 而不是 GPU。

```bash
# 加大 batch size 和 grad_accum 来利用单卡的计算力
python experiments/step1_pretrain.py \
    --config experiments/configs/pretrain.yaml \
    --output_dir outputs/pretrain \
    --device cuda
```

如果你想用多卡加速数据吞吐，可以手动修改 `step1_pretrain.py` 加 `DataParallel` 或用 `accelerate`。

### 3.3 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_steps` | 50,000 | 总训练步数 |
| `batch_size` | 8 | 每步样本数 |
| `grad_accum_steps` | 4 | 梯度累积步数 → 有效 batch = 32 |
| `lr` | 3e-4 | AdamW 学习率 |
| `warmup_steps` | 500 | 线性 warmup |
| `alpha` | 0.5 | 蒸馏损失权重 |
| `max_context_len` | 4096 | 上下文最大 token 数 |

### 3.4 监控要点

```
# 健康的训练日志应该长这样：
step=500   loss=7.2345  cont=6.5432  distill=1.3827  lr=3.00e-04  grad_norm=1.234  tok/s=15000
step=1000  loss=6.8901  cont=6.1234  distill=1.5334  lr=3.00e-04  grad_norm=0.987  tok/s=15200
step=5000  loss=5.4567  cont=4.8901  distill=1.1332  lr=2.85e-04  grad_norm=0.654  tok/s=15100
...
step=50000 loss=3.2345  cont=2.8901  distill=0.6888  lr=3.00e-05  grad_norm=0.234  tok/s=15050
```

**红灯信号：**
- `loss` 突然飙升或 NaN → 学习率太高或数值不稳定
- `grad_norm` 持续很大 (>10) → 需要降低 `max_grad_norm`
- `tok/s` 很低 (<5000) → I/O 瓶颈，增加 `num_workers`
- `distill` 一直是 0 → teacher logits 生成有问题

### 3.5 Checkpoint 结构

```
outputs/pretrain/
├── config.yaml
├── ckpt-1000/
│   ├── model.pt            # 可训练模块 state_dict
│   ├── training_state.pt   # 包含 optimizer + scheduler
│   ├── optimizer.pt
│   ├── scheduler.pt
│   ├── meta.json           # step, phase, metrics, timestamp
│   └── config.yaml
├── ckpt-2000/
│   └── ...
└── final/
    └── ...                 # 最终 checkpoint
```

### 3.6 断点续训

```bash
python experiments/step1_pretrain.py \
    --config experiments/configs/pretrain.yaml \
    --output_dir outputs/pretrain \
    --resume outputs/pretrain/ckpt-25000
```

### 3.7 Checkpoint 上传与跨机器迁移

训练产出的 checkpoint 保存在本地，换机器前需要上传到 HuggingFace Hub 持久化保存。

**上传 checkpoint：**

```bash
# 上传某个中间 checkpoint（例如 ckpt-7000）
python3 -c "
from huggingface_hub import HfApi
HfApi().upload_folder(
    folder_path='outputs/pretrain/ckpt-7000',
    repo_id='xxzhou/adamem-pretrain-ckpt',
    path_in_repo='ckpt-7000',
    repo_type='model',
    create_repo=True,
)
"

# 上传最终 checkpoint
python3 -c "
from huggingface_hub import HfApi
HfApi().upload_folder(
    folder_path='outputs/pretrain/final',
    repo_id='xxzhou/adamem-pretrain-ckpt',
    path_in_repo='final',
    repo_type='model',
    create_repo=True,
)
"
```

**在新机器上下载 checkpoint 并恢复训练：**

```bash
# 1. Clone 代码 + 安装环境
git clone git@github.com:Ivis4ml/AdaMem.git && cd AdaMem
pip install -e ".[eval,dev]"

# 2. 下载 checkpoint
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='xxzhou/adamem-pretrain-ckpt',
    local_dir='outputs/pretrain/ckpt-7000',
    allow_patterns='ckpt-7000/*',
)
"

# 3. 恢复训练
accelerate launch --num_processes 8 experiments/step1_pretrain.py \
    --config experiments/configs/pretrain.yaml \
    --resume outputs/pretrain/ckpt-7000
```

**下载本地训练数据（加速 I/O）：**

```bash
bash scripts/download_fineweb.sh
```

---

## Step 4: Phase 2 任务微调

**目的：** 在 QA 数据集上微调，加入对比损失和多样性损失。

**耗时估算：** ~2-4 小时（单卡）/ ~30-60 分钟（8xH100）

### 4.1 执行

**使用 `finetune_qa.yaml` 配置**（在 HotpotQA train + NarrativeQA train 上训练，LongBench 全部留给评测，避免数据泄露）。

**单卡训练：**

```bash
python experiments/step2_finetune.py \
    --config experiments/configs/finetune_qa.yaml \
    --checkpoint outputs/pretrain/final \
    --output_dir outputs/phase2_qa
```

**多卡训练（推荐，8xH100）：**

```bash
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/finetune_qa.yaml \
    --checkpoint outputs/pretrain/final \
    --output_dir outputs/phase2_qa \
    --grad_accum_steps 1
```

**多卡注意事项：**

| 事项 | 说明 |
|------|------|
| 有效 batch size | 每卡 batch_size × num_processes × grad_accum_steps（8卡默认 = 2×8×1 = 16） |
| DataLoader | 不使用 accelerate 的 batch 分发（variable-size batches），每进程独立采样不同数据 |
| LR Scheduler | 不使用 accelerate 的 scheduler 包装（避免步数被乘以 num_processes） |
| 日志/Checkpoint | 只在主进程（rank 0）执行，W&B run 名自动带 `-8gpu` 后缀 |
| Eval | 只在主进程执行，用 unwrapped model 做 generation |

**断点续训（多卡）：**

```bash
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/finetune_qa.yaml \
    --resume_from outputs/phase2_qa/step_002000 \
    --output_dir outputs/phase2_qa
```

### 4.2 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_steps` | 5,000 (longbench config) | 总训练步数 |
| `batch_size` | 2 | 更小（上下文更长） |
| `grad_accum_steps` | 8 | 有效 batch = 16 |
| `lr` | 1e-4 | 比 Phase 1 低 |
| `beta` | 0.1 | 对比损失权重 |
| `gamma` | 0.01 | 多样性损失权重 |
| `max_context_len` | 8192 | Phase 2 支持更长上下文 |

### 4.3 监控要点

```
Step 100/5000 | loss: 5.1234 (ans: 4.8901, ctr: 1.2345, div: 0.8765) | lr: 5.0e-05
Step 500/5000 | loss: 3.4567 (ans: 3.2345, ctr: 0.6789, div: 0.4321) | lr: 9.5e-05
Eval step 500: F1=0.1234, EM=0.0567 (n=50)
...
Step 5000/5000 | loss: 1.8901 (ans: 1.7654, ctr: 0.3456, div: 0.1234)
Eval step 5000: F1=0.3456, EM=0.1234 (n=50)
```

**关注：**
- `ans` (answer NLL) 应该稳定下降
- `ctr` (contrastive) 应该下降（attention 在学习关注正确的 chunk）
- `div` (diversity) 应该下降（slot 在分化）
- F1 应该逐渐提升，best model 自动保存到 `outputs/phase2_longbench/best/`

### 4.4 Phase 2 数据集说明

**推荐配置 `finetune_qa.yaml`：** 在 HotpotQA + NarrativeQA 的 train split 上训练，LongBench 全部留给评测。

```yaml
task_datasets:
  - "hotpot_qa"       # train split: ~90K examples (multi-hop QA)
  - "narrativeqa"     # train split: ~33K examples (narrative understanding)
```

| 数据集 | 用途 | Split | 数量 |
|--------|------|-------|------|
| HotpotQA | Phase 2 训练 | train | ~90K |
| NarrativeQA | Phase 2 训练 | train | ~33K |
| HotpotQA | 评测 | validation | ~7K |
| LongBench | 评测（纯 OOD） | test | ~1.2K |
| Needle-in-Haystack | 评测 | 合成 | 15 |

> **为什么不用 LongBench 训练？** LongBench 没有 train/test 分割（每个子集只有一个文件），用它训练会导致 test-on-train 数据泄露。

> **旧配置 `finetune_longbench.yaml`** 仍可用于快速实验，但评测时只能信任 HotpotQA（OOD）的结果。

### 4.5 输出结构

```
outputs/phase2_qa/
├── config.yaml
├── best/                   # F1 最高的 checkpoint
│   ├── model.pt
│   ├── optimizer.pt
│   ├── train_state.json
│   └── config.yaml
├── step_001000/
├── step_002000/
└── final/
```

---

## Step 5: 评测

**目的：** 在多个 benchmark 上评测模型表现。

**耗时：** ~1-3 小时（串行）/ ~20-30 分钟（多卡并行）

### 5.1 多卡并行评测（推荐）

用 `phase2_qa` checkpoint（在 HotpotQA/NarrativeQA train 上训练）评测所有 benchmark。**所有评测均无数据泄露。**

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/phase2_qa/best \
    --benchmarks longbench_multidoc --output_dir results/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/phase2_qa/best \
    --benchmarks hotpotqa --output_dir results/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=2 python experiments/step3_evaluate.py \
    --checkpoint outputs/phase2_qa/best \
    --benchmarks longbench_singledoc --output_dir results/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=3 python experiments/step3_evaluate.py \
    --checkpoint outputs/phase2_qa/best \
    --benchmarks needle-in-haystack --output_dir results/ &
wait
python scripts/merge_results.py --results_dir results/
```

**数据泄露状态：**

| Benchmark | 状态 | 说明 |
|-----------|------|------|
| HotpotQA (validation) | ✅ 干净 | 训练用 train split |
| LongBench (全部子集) | ✅ 干净 | 训练未使用 LongBench |
| Needle-in-Haystack | ✅ 干净 | 合成数据 |

结果各自写入 `results/{benchmark}.json`，互不冲突。

### 5.2 单个 benchmark 评测

```bash
# HotpotQA（Group A: 多跳推理，训练用 train，评测用 validation）
python experiments/step3_evaluate.py \
    --checkpoint outputs/phase2_qa/best \
    --benchmarks hotpotqa \
    --output_dir results/ \
    --max_samples 500

# LongBench Multi-doc（Group A: 多文档融合，纯 OOD）
python experiments/step3_evaluate.py \
    --checkpoint outputs/phase2_qa/best \
    --benchmarks longbench_multidoc \
    --output_dir results/

# Needle-in-Haystack（Group B: 精确召回，AdaMem 弱项）
python experiments/step3_evaluate.py \
    --checkpoint outputs/phase2_qa/best \
    --benchmarks needle-in-haystack \
    --output_dir results/
```

### 5.3 Benchmark 分组

| Group | 任务类型 | Benchmark | 预期表现 |
|-------|---------|-----------|---------|
| A | 分布式融合 | longbench_multidoc, hotpotqa, musique | AdaMem 优势 |
| B | 精确局部召回 | needle-in-haystack | AdaMem 弱项 |
| C | 全局理解 | longbench_summarization | 高压缩 OK |
| D | 稀疏查找 | longbench_singledoc | RAG 有竞争力 |

### 5.4 结果格式

```
results/
├── hotpotqa.json
├── longbench_multidoc.json
├── needle-in-haystack.json
└── longbench_summarization.json
```

每个 JSON 包含：
```json
{
  "benchmark": "hotpotqa",
  "split": "validation",
  "n_samples": 200,
  "metrics": {
    "f1": 0.3456,
    "em": 0.1234,
    "n": 200.0
  },
  "per_sample": [...]
}
```

---

## Step 5.5: Baselines（对比实验）

**目的：** 用同一个 Qwen2.5-0.5B 跑不同的 context 处理策略，和 AdaMem 做对比。没有 baseline 的绝对数值没有意义。

**耗时：** ~30-60 分钟（3 个 baseline 并行）

### 5.5.1 Baseline 说明

| Baseline | 做法 | 预期 |
|----------|------|------|
| `full_context` | 全文 + query 直接送 LLM（超出 max_len 则截断） | 质量上限 |
| `truncation` | 只保留最后 N tokens + query | 质量下限 |
| `rag_bm25` | BM25 检索 top-5 chunk + query | Group D 强 |
| `summary` | LLM 先总结全文，再从总结回答 | 慢，2x LLM 调用 |

### 5.5.2 多卡并行跑 baselines

使用 `finetune_qa.yaml` 后所有评测都无泄露，可以在 HotpotQA 和 LongBench 上同时跑 baselines：

```bash
# HotpotQA baselines（3 卡）
CUDA_VISIBLE_DEVICES=0 python experiments/step5_baselines.py \
    --baseline full_context --benchmark hotpotqa \
    --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step5_baselines.py \
    --baseline truncation --benchmark hotpotqa \
    --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=2 python experiments/step5_baselines.py \
    --baseline rag_bm25 --benchmark hotpotqa \
    --output_dir results/baselines/ --max_samples 500 &

# LongBench baselines（3 卡）
CUDA_VISIBLE_DEVICES=3 python experiments/step5_baselines.py \
    --baseline full_context --benchmark longbench_multidoc \
    --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=4 python experiments/step5_baselines.py \
    --baseline truncation --benchmark longbench_multidoc \
    --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=5 python experiments/step5_baselines.py \
    --baseline rag_bm25 --benchmark longbench_multidoc \
    --output_dir results/baselines/ --max_samples 500 &
wait
```

### 5.5.3 结果对比

跑完后，结果在 `results/baselines/` 下，格式为 `{baseline}_{benchmark}.json`。

HotpotQA baselines 已有结果（Qwen2.5-0.5B）：

```
Method              | HotpotQA (F1) | HotpotQA (EM)
----------------------------------------------------
Full-context        | 0.264         | 0.166
Truncation          | 0.264         | 0.166
RAG BM25 (k=5)      | 0.193         | 0.088
AdaMem (K=32)       | (待 phase2_qa 跑完)
```

### 上传
bash scripts/upload_ckpt.sh outputs/phase2_qa/best xxzhou/adamem-phase2-qa-ckpt
bash scripts/upload_ckpt.sh outputs/phase2_qa/final xxzhou/adamem-phase2-qa-ckpt

### 新机器下载
bash scripts/download_ckpt.sh best xxzhou/adamem-phase2-qa-ckpt outputs/phase2_qa
bash scripts/download_ckpt.sh final xxzhou/adamem-phase2-qa-ckpt outputs/phase2_qa
---

## Step 6: Ablation Studies

**目的：** 验证各设计选择的贡献。

**耗时：** 很长，每个 ablation ~2-4 小时，15 个 ablation 共 ~30-60 小时。建议用多卡并行。

### 6.1 生成消融配置

```bash
python experiments/step4_ablation.py --generate_configs
```

生成 15 个配置文件在 `experiments/configs/ablations/` 下。

### 6.2 8 卡全速跑单个 ablation（推荐）

每个 ablation 依次用满 8 卡跑 Phase 1 → Phase 2 → 评测。每个约 1-2 小时。

通用模板（复制后替换 `NAME`）：

```bash
# === ABLATION: NAME ===
# Phase 1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/NAME.yaml \
    --output_dir outputs/ablations/NAME/phase1
# Phase 2
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/NAME.yaml \
    --checkpoint outputs/ablations/NAME/phase1/final \
    --output_dir outputs/ablations/NAME/phase2 \
    --grad_accum_steps 1
# 评测
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/NAME/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/NAME/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/NAME/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/NAME/ --max_samples 500 &
wait
```

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/step4_ablation.py --run default &  

CUDA_VISIBLE_DEVICES=1 python experiments/step4_ablation.py --run no_film &     

CUDA_VISIBLE_DEVICES=2 python experiments/step4_ablation.py --run K_16 &     

CUDA_VISIBLE_DEVICES=3 python experiments/step4_ablation.py --run K_64 &    

CUDA_VISIBLE_DEVICES=4 python experiments/step4_ablation.py --run K_128 & 

CUDA_VISIBLE_DEVICES=5 python experiments/step4_ablation.py --run no_distill &

CUDA_VISIBLE_DEVICES=6 python experiments/step4_ablation.py --run no_contrastive &

CUDA_VISIBLE_DEVICES=7 python experiments/step4_ablation.py --run no_diversity &    
```
After 
```
python experiments/step4_ablation.py --collect  
```

---

**第一批（论文核心，~4-8h）：default + no_film + K_16 + K_64**

```bash
# === 1. default（缩短版 baseline，ablation 对比基准）===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/default.yaml \
    --output_dir outputs/ablations/default/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/default.yaml \
    --checkpoint outputs/ablations/default/phase1/final \
    --output_dir outputs/ablations/default/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/default/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/default/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/default/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/default/ --max_samples 500 &
wait

# === 2. no_film（H1: query-adaptive 的价值）===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/no_film.yaml \
    --output_dir outputs/ablations/no_film/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/no_film.yaml \
    --checkpoint outputs/ablations/no_film/phase1/final \
    --output_dir outputs/ablations/no_film/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/no_film/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/no_film/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/no_film/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/no_film/ --max_samples 500 &
wait

# === 3. K_16（压缩率 tradeoff: 更少 memory tokens）===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/K_16.yaml \
    --output_dir outputs/ablations/K_16/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/K_16.yaml \
    --checkpoint outputs/ablations/K_16/phase1/final \
    --output_dir outputs/ablations/K_16/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/K_16/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/K_16/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/K_16/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/K_16/ --max_samples 500 &
wait

# === 4. K_64（压缩率 tradeoff: 更多 memory tokens）===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/K_64.yaml \
    --output_dir outputs/ablations/K_64/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/K_64.yaml \
    --checkpoint outputs/ablations/K_64/phase1/final \
    --output_dir outputs/ablations/K_64/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/K_64/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/K_64/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/K_64/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/K_64/ --max_samples 500 &
wait
```

---

**第二批（损失函数，~3-6h）：no_distill + no_contrastive + no_diversity**

```bash
# === 5. no_distill（Phase 1 蒸馏损失的贡献）===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/no_distill.yaml \
    --output_dir outputs/ablations/no_distill/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/no_distill.yaml \
    --checkpoint outputs/ablations/no_distill/phase1/final \
    --output_dir outputs/ablations/no_distill/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/no_distill/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/no_distill/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/no_distill/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/no_distill/ --max_samples 500 &
wait

# === 6. no_contrastive（Phase 2 对比损失的贡献）===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/no_contrastive.yaml \
    --output_dir outputs/ablations/no_contrastive/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/no_contrastive.yaml \
    --checkpoint outputs/ablations/no_contrastive/phase1/final \
    --output_dir outputs/ablations/no_contrastive/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/no_contrastive/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/no_contrastive/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/no_contrastive/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/no_contrastive/ --max_samples 500 &
wait

# === 7. no_diversity（Phase 2 多样性损失的贡献）===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/no_diversity.yaml \
    --output_dir outputs/ablations/no_diversity/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/no_diversity.yaml \
    --checkpoint outputs/ablations/no_diversity/phase1/final \
    --output_dir outputs/ablations/no_diversity/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/no_diversity/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/no_diversity/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/no_diversity/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/no_diversity/ --max_samples 500 &
wait
```

---

**第三批（架构细节，按需跑）：S_1, S_4, P_128, P_512, K_128, high_distill, linear_proj, encoder_2L, encoder_6L, resampler_4L**

```bash
# === 8. S_1 ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/S_1.yaml \
    --output_dir outputs/ablations/S_1/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/S_1.yaml \
    --checkpoint outputs/ablations/S_1/phase1/final \
    --output_dir outputs/ablations/S_1/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/S_1/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/S_1/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/S_1/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/S_1/ --max_samples 500 &
wait

# === 9. S_4 ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/S_4.yaml \
    --output_dir outputs/ablations/S_4/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/S_4.yaml \
    --checkpoint outputs/ablations/S_4/phase1/final \
    --output_dir outputs/ablations/S_4/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/S_4/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/S_4/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/S_4/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/S_4/ --max_samples 500 &
wait

# === 10. K_128 ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/K_128.yaml \
    --output_dir outputs/ablations/K_128/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/K_128.yaml \
    --checkpoint outputs/ablations/K_128/phase1/final \
    --output_dir outputs/ablations/K_128/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/K_128/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/K_128/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/K_128/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/K_128/ --max_samples 500 &
wait

# === 11. P_128 ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/P_128.yaml \
    --output_dir outputs/ablations/P_128/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/P_128.yaml \
    --checkpoint outputs/ablations/P_128/phase1/final \
    --output_dir outputs/ablations/P_128/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/P_128/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/P_128/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/P_128/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/P_128/ --max_samples 500 &
wait

# === 12. P_512 ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/P_512.yaml \
    --output_dir outputs/ablations/P_512/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/P_512.yaml \
    --checkpoint outputs/ablations/P_512/phase1/final \
    --output_dir outputs/ablations/P_512/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/P_512/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/P_512/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/P_512/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/P_512/ --max_samples 500 &
wait

# === 13. high_distill ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/high_distill.yaml \
    --output_dir outputs/ablations/high_distill/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/high_distill.yaml \
    --checkpoint outputs/ablations/high_distill/phase1/final \
    --output_dir outputs/ablations/high_distill/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/high_distill/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/high_distill/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/high_distill/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/high_distill/ --max_samples 500 &
wait

# === 14. linear_proj ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/linear_proj.yaml \
    --output_dir outputs/ablations/linear_proj/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/linear_proj.yaml \
    --checkpoint outputs/ablations/linear_proj/phase1/final \
    --output_dir outputs/ablations/linear_proj/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/linear_proj/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/linear_proj/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/linear_proj/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/linear_proj/ --max_samples 500 &
wait

# === 15. encoder_2L ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/encoder_2L.yaml \
    --output_dir outputs/ablations/encoder_2L/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/encoder_2L.yaml \
    --checkpoint outputs/ablations/encoder_2L/phase1/final \
    --output_dir outputs/ablations/encoder_2L/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/encoder_2L/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/encoder_2L/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/encoder_2L/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/encoder_2L/ --max_samples 500 &
wait

# === 16. encoder_6L ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/encoder_6L.yaml \
    --output_dir outputs/ablations/encoder_6L/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/encoder_6L.yaml \
    --checkpoint outputs/ablations/encoder_6L/phase1/final \
    --output_dir outputs/ablations/encoder_6L/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/encoder_6L/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/encoder_6L/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/encoder_6L/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/encoder_6L/ --max_samples 500 &
wait

# === 17. resampler_4L ===
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step1_pretrain.py \
    --config experiments/configs/ablations/resampler_4L.yaml \
    --output_dir outputs/ablations/resampler_4L/phase1
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/ablations/resampler_4L.yaml \
    --checkpoint outputs/ablations/resampler_4L/phase1/final \
    --output_dir outputs/ablations/resampler_4L/phase2 \
    --grad_accum_steps 1
CUDA_VISIBLE_DEVICES=0 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/resampler_4L/phase2/best \
    --benchmarks hotpotqa --output_dir results/ablations/resampler_4L/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step3_evaluate.py \
    --checkpoint outputs/ablations/resampler_4L/phase2/best \
    --benchmarks longbench_multidoc --output_dir results/ablations/resampler_4L/ --max_samples 500 &
wait
```

### 6.3 单卡串行（自动化，适合挂机）

```bash
# 自动跑完 Phase 1 + Phase 2 + 评测
python experiments/step4_ablation.py --run default
python experiments/step4_ablation.py --run no_film
# ...
```

### 6.4 收集结果

```bash
python experiments/step4_ablation.py --collect
# 输出: results/ablations/ablation_comparison.csv
```

### 6.5 关键消融实验

| 消融名 | 改什么 | 验证什么假设 |
|--------|--------|-------------|
| `no_film` | type=cross_attn_only | H1: FiLM 查询自适应的价值 |
| `K_16` / `K_64` / `K_128` | n_latents | 最优记忆 token 预算 |
| `S_1` / `S_4` | summary_per_chunk | 最优 chunk 压缩率 |
| `P_128` / `P_512` | chunk_size | 最优 chunk 粒度 |
| `no_distill` | alpha=0 | 蒸馏损失的贡献 |
| `no_contrastive` | beta=0 | 对比损失的贡献 |
| `no_diversity` | gamma=0 | 多样性损失的贡献 |
| `linear_proj` | type=linear | MLP vs Linear 投影 |
| `encoder_layers_2/6` | n_layers | ChunkEncoder 深度 |

---

## Step 7: 分析与可视化

```bash
# 数据分析（不需要 checkpoint）
python experiments/step6_analysis.py \
    --analysis compression benchmark ablation_table \
    --output_dir results/analysis

# 模型分析（需要 checkpoint）
python experiments/step6_analysis.py \
    --checkpoint outputs/phase2_qa/best/model.pt \
    --analysis heatmap diversity tsne \
    --output_dir results/analysis
```

**输出：**
```
results/analysis/
├── cross_attention_heatmap.png    # K个 slot × M 个 memory 位置的注意力热图
├── slot_diversity.png             # slot 间余弦相似度和熵分析
├── compression_vs_quality.png     # K={8,16,32,64,128} 的 F1 曲线
├── benchmark_breakdown.png        # 各 benchmark 的性能分布
├── ablation_table.tex             # LaTeX 格式的消融表
└── memory_token_tsne.png          # memory token 的 t-SNE 可视化
```

---

## 附录 A: 配置速查

### 三套配置文件

| 配置 | 用途 | Phase 1 步数 | Phase 2 步数 |
|------|------|-------------|-------------|
| `configs/default.yaml` | 完整训练 | 50K | 10K |
| `experiments/configs/pretrain.yaml` | Phase 1 完整 | 50K | — |
| `experiments/configs/finetune_longbench.yaml` | Phase 2 LongBench | — | 5K |
| `experiments/configs/pilot.yaml` | 快速验证 | 1K | (默认 10K) |

### CLI 参数覆盖

`step2_finetune.py` 支持命令行覆盖大部分超参：
```bash
python experiments/step2_finetune.py \
    --config experiments/configs/finetune_longbench.yaml \
    --checkpoint outputs/pretrain/final \
    --lr 5e-5 \
    --max_steps 3000 \
    --batch_size 4 \
    --beta 0.2 \
    --gamma 0.02 \
    --eval_every 200 \
    --save_every 500
```

---

## 附录 B: 资源估算

### 显存估算（单卡）

| 组件 | 显存 |
|------|------|
| Qwen2.5-0.5B (bf16, frozen) | ~1 GB |
| AdaMem 可训练参数 (~20M) | ~0.1 GB |
| 优化器状态 (AdamW) | ~0.2 GB |
| 激活值 (batch=8, ctx=4096) | ~5-10 GB |
| Teacher logits (Phase 1) | ~3-5 GB |
| **Phase 1 总计** | **~10-16 GB** |
| **Phase 2 总计** (ctx=8192, batch=2) | **~10-15 GB** |

**结论：** 单卡 H100 (80GB) 绰绰有余。可以大幅加大 batch size。

### 时间估算

| 阶段 | 步数 | 单卡 H100 时间 |
|------|------|---------------|
| Sanity Check | — | ~5 min |
| Pilot (Phase 1) | 1K | ~15-30 min |
| Pilot (Phase 2) | 500 | ~10-20 min |
| Phase 1 Full | 50K | ~6-12 h |
| Phase 2 Full | 5K-10K | ~2-4 h |
| 评测 (全量) | — | ~1-3 h |
| 每个 Ablation | 5K+2K | ~3-5 h |

### 磁盘估算

| 内容 | 大小 |
|------|------|
| Qwen2.5-0.5B 模型缓存 | ~1 GB |
| 每个 checkpoint | ~100-200 MB |
| FineWeb 流式数据 | 不占磁盘（streaming） |
| HuggingFace 数据集缓存 | ~5-10 GB |
| 结果和图片 | ~50 MB |

---

## 附录 C: 故障排查

### C.1 OOM (Out of Memory)

```
RuntimeError: CUDA out of memory
```

**解决：**
- 减小 `batch_size`（Phase 2 默认已经是 2）
- 减小 `max_context_len`
- 确认 `bf16: true`
- 检查是否有其他进程占用 GPU: `nvidia-smi`

### C.2 数据集下载失败

```
ConnectionError: Couldn't reach HuggingFace Hub
```

**解决：**
```bash
# 提前下载数据集
python experiments/prepare_data.py --output_dir data/

# 或设置镜像
export HF_ENDPOINT=https://hf-mirror.com
```

### C.3 Checkpoint 加载失败

```
FileNotFoundError: No supported checkpoint artifact found
```

**解决：**
```bash
# 检查 checkpoint 目录结构
ls outputs/pretrain/final/
# 应该有: model.pt, training_state.pt, config.yaml, meta.json
```

### C.4 Loss 为 NaN

**排查步骤：**
1. 降低学习率：`--lr 1e-4`
2. 确认 `bf16: true`（不是 fp16，H100 上 bf16 更稳定）
3. 降低 `max_grad_norm`
4. 检查数据是否有空样本

### C.5 W&B 连接问题

```bash
# 离线模式
WANDB_MODE=offline python experiments/step1_pretrain.py ...

# 或完全禁用
python experiments/step1_pretrain.py ... --no_wandb
```

### C.6 多卡训练相关

如果需要用 accelerate 多卡训练，需要包装 `step1_pretrain.py`:

```bash
# 快速配置
accelerate config default --mixed_precision bf16

# 启动
accelerate launch --num_processes 8 scripts/train.py --phase 1 --config configs/default.yaml
```

```bash
python experiments/step1_pretrain.py \
    --config experiments/configs/pretrain.yaml \
    --output_dir outputs/pretrain \
    --device cuda

accelerate launch --num_processes 8 --mixed_precision bf16 \
      experiments/step1_pretrain.py \
      --config experiments/configs/pretrain.yaml \
      --output_dir outputs/pretrain

accelerate launch --num_processes 8 --mixed_precision bf16 \
      experiments/step1_pretrain.py \
      --config experiments/configs/pretrain.yaml \
      --output_dir outputs/pretrain \
      --resume outputs/pretrain/ckpt-40000
```

注意：`step1_pretrain.py` 的自定义训练循环不直接兼容 `accelerate launch`，需要用 `scripts/train.py` 或修改代码加入 `Accelerator` 包装。

---

## 完整流程 Cheat Sheet

```bash
# ===== 一次性搞定 =====
# 0. 环境
pip install -e ".[eval,dev]" && pip install wandb accelerate

# 1. 冒烟测试
python experiments/step0_sanity_check.py --device cuda

# 2. Pilot（快速验证管线）
bash experiments/run_all.sh --pilot --skip-ablations

# 3. 全量 Phase 1
python experiments/step1_pretrain.py \
    --config experiments/configs/pretrain.yaml \
    --output_dir outputs/pretrain

# 4. 全量 Phase 2（多卡，推荐）
accelerate launch --num_processes 8 --mixed_precision bf16 \
    experiments/step2_finetune.py \
    --config experiments/configs/finetune_qa.yaml \
    --checkpoint outputs/pretrain/final \
    --output_dir outputs/phase2_qa \
    --grad_accum_steps 1

# 5. 评测（多卡并行）— 所有 benchmark 均无数据泄露
for bench in longbench_multidoc hotpotqa longbench_singledoc needle-in-haystack; do
    gpu=$((i++))
    CUDA_VISIBLE_DEVICES=$gpu python experiments/step3_evaluate.py \
        --checkpoint outputs/phase2_qa/best \
        --benchmarks $bench --output_dir results/ --max_samples 500 &
done
wait
python scripts/merge_results.py

# 5.5 Baselines（多卡并行）
CUDA_VISIBLE_DEVICES=0 python experiments/step5_baselines.py \
    --baseline full_context --benchmark hotpotqa --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=1 python experiments/step5_baselines.py \
    --baseline truncation --benchmark hotpotqa --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=2 python experiments/step5_baselines.py \
    --baseline rag_bm25 --benchmark hotpotqa --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=3 python experiments/step5_baselines.py \
    --baseline full_context --benchmark longbench_multidoc --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=4 python experiments/step5_baselines.py \
    --baseline truncation --benchmark longbench_multidoc --output_dir results/baselines/ --max_samples 500 &
CUDA_VISIBLE_DEVICES=5 python experiments/step5_baselines.py \
    --baseline rag_bm25 --benchmark longbench_multidoc --output_dir results/baselines/ --max_samples 500 &
wait

# 6. Ablation（后台并行）
for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$i python experiments/step4_ablation.py --run $(sed -n "$((i+1))p" ablation_names.txt) &
done
wait
python experiments/step4_ablation.py --collect

# 7. 分析
python experiments/step6_analysis.py \
    --checkpoint outputs/phase2_qa/best \
    --analysis heatmap diversity tsne compression benchmark ablation_table \
    --output_dir results/analysis
```

---

> 祝实验顺利！
