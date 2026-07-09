# JMAWM — A JEPA-Driven Multi-Agent World Model for Tumor Treatment Planning

> Brain-metastasis SRS/FSRT instantiation. 单卡 RTX 5090 (32GB)，PyTorch 2.8.0+cu128，128³ 分辨率。

[English](#english) · [中文](#中文)

---

<a name="english"></a>
## English

### Overview

JMAWM reframes tumor treatment planning as **rollout-guided, intervention-conditioned
forecasting**. It couples two modules:

1. **Dynamic Model** (动力学模型) — a two-stage JEPA latent world model.
   - *Stage 1*: action-free JEPA pretraining with cross-sequence / cross-temporal /
     double-cross masking → a disease-state latent space optimized for *treatment-relevant
     predictability* (not appearance).
   - *Stage 2*: an action-conditioned (V-JEPA-2-AC) predictor that rolls the frozen
     latent forward under a candidate treatment, with clinical heads for tumor
     volume / RANO-BM and survival.
2. **Policy Model** (治疗决策模块) — a **static layered multi-agent board** that proposes
   plans, has the Dynamic Model roll each one out, and refines over K rounds. The judge
   is the world model, not agent debate.

Three innovations:

| # | Innovation | Where |
|---|---|---|
| 1 | JEPA disease-dynamics pretraining + multi-sequence masking | `models/encoder.py`, `masking/cross_modal_temporal.py` |
| 2 | **SADA** (Spatially-Aligned Dose Adapter): local-windowed dose→latent cross-attention | `models/sada.py`, `models/predictor_ac.py` |
| 2′ | **Dose Predictor**: structured prescription + lesion mask → RTP dose field | `models/dose_predictor.py` |
| 3 | Static 3+3 multi-agent policy with world-model feedback loop | `agents/policy_board.py`, `agents/world_model_loop.py` |

### SADA in one paragraph

A treatment plan is heterogeneous: global factors (RT type τ, systemic class c,
modulation κ, Δt) plus a high-dimensional **spatial dose field** d. The global factors are
embedded into K action tokens and broadcast to all latent tokens via self-attention (as in
V-JEPA-2-AC). The dose field is mapped to a biologically effective dose (BED), partitioned
on the *same patch grid* as the encoder (one dose token per latent token), and injected
through **SADA**: in every predictor block each latent token `n` attends **only** to dose
tokens inside a hard window `W(n) = {m : ‖p_m − p_n‖∞ ≤ r}`, `|W| = (2r+1)³`. This enforces
*local dose → local dynamics*, a decisive inductive bias in the small-cohort regime.
`--dose {none,scalar,spatial_map}` turns SADA off / scalar / on; `--sada_radius r` sets the window.

### Repository layout

```
JMAWM/
├── common/        vit3d, positional/Δt encodings, yaml+ablation config
├── masking/       cross-sequence / cross-temporal / double-cross mask sampler
├── models/        encoder (JEPA) · predictor_aux (+VolumeRANOHead) · action_encoder
│                  · sada · predictor_ac (SADA) · dose_predictor · decoder_fm · survival_head
├── agents/        llm_backend (Echo/Anthropic/OpenAI) · policy_board (3+3) · world_model_loop
├── train/         pretrain_encoder · train_decoder · train_ac_predictor · train_dose_predictor
├── eval/          rollout_drift · dose_eval (DVH/γ) · policy_eval (Table C) · probing · survival_eval · …
├── configs/       *.yaml for every training stage
├── ablation.py    single registry for every CLI/config ablation axis
├── data.py        Pretrain clips · PROTEAS pairs/trajectory/dose datasets (+synthetic smoke)
└── sandbox_smoke.py   one-pass CPU end-to-end smoke (no data/GPU/API key)
```

### Install

```bash
# 1) torch matching your CUDA (cu128 wheel index):
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# 2) the rest:
pip install -r JMAWM/requirements.txt
```

`pymedphys` (γ-index), `lifelines` (C-index), and `anthropic`/`openai` (LLM backend) are
optional — JMAWM falls back to built-in implementations / the offline `EchoBackend` if absent.

### Data

128³ preprocessed data is expected under `../数据集/` (relative to the repo root):

```
../数据集/
├── pretrain_pool/yale_128_f16/              # Stage-1 JEPA pretraining (1299 clips)
├── processed_proteas_patient_128_f16/       # Stage-2 + Dose Predictor (45 episodes)
│   └── PROTEAS-Clinical_and_demographic_data.xlsx   # survival / Δt / RT action
└── PROTEAS_full/                           # raw NIfTI (CT, RTP dose, masks) if re-preprocessing
```

Each patient npz holds `mri[4,128³]` (T1/T1C/T2/FLAIR), `masks[4,128³]`
(necrosis/enhancing/edema/whole), `dose_map[1,128³]` (real RTP, Gy), `brain_mask`, `tumor_mask`.

### Quick start (CPU smoke — no data, no GPU, no API key)

```bash
python -m JMAWM.sandbox_smoke          # whole pipeline in one pass
python -m JMAWM.train.train_ac_predictor --smoke      # SADA stage-2 dual loss
python -m JMAWM.eval.dose_eval                        # DVH / γ-index
python -m JMAWM.eval.policy_eval                       # Table C (outcome quality)
```

### Train (RTX 5090)

```bash
# Stage 1 — JEPA encoder (Yale pool)
python -m JMAWM.train.pretrain_encoder --config JMAWM/configs/pretrain_encoder.yaml

# (optional) Flow-Matching decoder for visualization
python -m JMAWM.train.train_decoder --config JMAWM/configs/train_decoder.yaml \
    --encoder-ckpt outputs/jmawm/encoder/checkpoint-latest.pth

# Dose Predictor — supervised on real PROTEAS RTP dose; DVH/γ eval
python -m JMAWM.train.train_dose_predictor --config JMAWM/configs/train_dose_predictor.yaml

# Stage 2 — action-conditioned predictor + SADA + survival + volume/RANO
python -m JMAWM.train.train_ac_predictor --config JMAWM/configs/train_ac_predictor.yaml \
    --encoder-ckpt outputs/jmawm/encoder/checkpoint-latest.pth
```

### Policy Model with a real LLM

```python
from JMAWM.agents.llm_backend import build_backend
from JMAWM.agents.policy_board import PolicyBoard
from JMAWM.agents.world_model_loop import decision_loop, make_world_model_rollout

board = PolicyBoard(backend=build_backend("anthropic"), agents="full_board")  # ANTHROPIC_API_KEY
rollout_fn = make_world_model_rollout(encoder, dose_predictor, action_encoder,
                                      ac_predictor, survival_head, z_pre, lesion_inputs,
                                      volume_rano_head=vh)   # returns volume/RANO/survival trajectory
result = decision_loop(case, board, rollout_fn=rollout_fn, k_rounds=3)
```

Default backend is offline `EchoBackend`; `build_backend("anthropic")` uses
`claude-opus-4-8` (vision) and `build_backend("openai")` uses `gpt-4o`. Missing key →
automatic Echo fallback.

### Ablations

Every axis is a single CLI flag (`python -m JMAWM.ablation` prints the table):

| Axis | Choices | Backs |
|---|---|---|
| `--mask` | random / cross_modal / cross_temporal / double_cross / cross_modal_temporal | sequence-missing robustness |
| `--teacher` | ema / static | anti-collapse |
| `--dose` | none / scalar / **spatial_map** | **SADA** value |
| `--sada_radius` | int (1) | dose spatial reach |
| `--loss` | tf_only / tf_rollout | rollout drift |
| `--agents` | single / fixed_board / **full_board** | multi-agent value |
| `--feedback_loop` | off / on | world-model grounding |

### Evaluation tables

- **Table A** decision consistency (modality/dose/systemic) — `eval/metrics.py`, `eval/probing.py`
- **Table B** dose-field quality (DVH D95/V100/Dmean, OAR Dmax/V12, γ 3%/3mm) — `eval/dose_eval.py`
- **Table C** outcome quality (recommended-vs-actual survival, ranking consistency,
  guardrail-violation rate) — `eval/policy_eval.py`

### Baselines (referenced, under `../baselines/generation/`)

CLARITY (latent VAE + single-agent policy) and MeWM (diffusion synthesis) are reproduced
as reference baselines and patterns; JMAWM does not modify them.

---

<a name="中文"></a>
## 中文

### 简介

JMAWM 把肿瘤治疗规划重述为**以 rollout 为引导、干预条件化的预测问题**，由两大模块构成：

1. **Dynamic Model（动力学模型）** — 两阶段 JEPA 潜空间世界模型。
   - *阶段一*：action-free JEPA 预训练，配合跨序列 / 跨时间 / Double-Cross 掩码，学到面向
     **治疗相关可预测性**（而非外观）的疾病潜空间。
   - *阶段二*：动作条件（V-JEPA-2-AC）预测器，在冻结潜空间中按候选方案多步滚动预测，并接
     体积 / RANO-BM 与生存临床头。
2. **Policy Model（治疗决策模块）** — **静态分层多智能体**：agent 提议方案，世界模型对每个
   方案多步 rollout，K 轮迭代精化。**裁判是世界模型，不是 agent 辩论**。

三大创新：

| # | 创新点 | 位置 |
|---|---|---|
| 1 | JEPA 疾病动力学预训练 + 多序列掩码 | `models/encoder.py`, `masking/cross_modal_temporal.py` |
| 2 | **SADA**（空间对齐剂量适配器）：局部窗口剂量→潜表征 cross-attention | `models/sada.py`, `models/predictor_ac.py` |
| 2′ | **Dose Predictor**：结构化处方 + 病灶 mask → RTP 剂量场 | `models/dose_predictor.py` |
| 3 | 静态 3+3 多智能体策略 + 世界模型反馈闭环 | `agents/policy_board.py`, `agents/world_model_loop.py` |

> 术语口径：统一用 **Dynamic Model（动力学模型）**；MRI 的 T1/T1C/T2/FLAIR 称 **多序列 /
> 序列**（非"模态"）；多学科 agent 为 3 个（放射肿瘤科 / 放射物理 / 肿瘤内科）。**例外**：
> 治疗模态（SRS/FSRT）仍称 modality；代码标识符（如 `cross_modal_temporal`、`rt_modality`）保持原样。

### SADA 一段话

治疗方案是异质的：全局因素（RT 类型 τ、系统治疗类别 c、调制 κ、Δt）+ 高维**空间剂量场** d。
全局因素编码为 K 个动作 token，经自注意力广播到所有潜表征 token（同 V-JEPA-2-AC）；剂量场先
转为生物等效剂量 BED，按与编码器**同一 patch 网格**切块（每个潜 token 对齐一个剂量 token），
再经 **SADA** 注入：每个 predictor block 中，潜表征 token `n` **只**与硬窗口
`W(n)={m:‖p_m−p_n‖∞≤r}`（`|W|=(2r+1)³`）内的剂量 token 做 cross-attention，强制**局部剂量→局部
动力学**。`--dose {none,scalar,spatial_map}` 切换 SADA 关/标量/开；`--sada_radius r` 设窗口半径。

### 安装

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r JMAWM/requirements.txt
```

`pymedphys`（γ-index）、`lifelines`（C-index）、`anthropic`/`openai`（LLM 后端）为可选，缺失时
自动退回内置实现 / 离线 `EchoBackend`。

### 数据

128³ 数据放在仓库根目录上一层的 `../数据集/`：

```
../数据集/
├── pretrain_pool/yale_128_f16/              # 阶段一 JEPA 预训练（1299 clips）
├── processed_proteas_patient_128_f16/       # 阶段二 + Dose Predictor（45 episodes）
│   └── PROTEAS-Clinical_and_demographic_data.xlsx   # 生存 / Δt / 放疗动作
└── PROTEAS_full/                           # 原始 NIfTI（重新预处理时用）
```

每个患者 npz 含 `mri[4,128³]`、`masks[4,128³]`（坏死/强化/水肿/全肿瘤）、`dose_map[1,128³]`
（真实 RTP，Gy）、`brain_mask`、`tumor_mask`。

### 快速验证（CPU 冒烟，无需数据/GPU/API key）

```bash
python -m JMAWM.sandbox_smoke                       # 全流程一次跑通
python -m JMAWM.train.train_ac_predictor --smoke    # SADA 阶段二双损失
python -m JMAWM.eval.dose_eval                       # DVH / γ-index
python -m JMAWM.eval.policy_eval                      # 表 C（结局质量）
```

### 训练（5090）

```bash
# 阶段一：JEPA 编码器（Yale 池）
python -m JMAWM.train.pretrain_encoder --config JMAWM/configs/pretrain_encoder.yaml

# Dose Predictor：用真实 PROTEAS RTP 剂量监督；DVH/γ 评测
python -m JMAWM.train.train_dose_predictor --config JMAWM/configs/train_dose_predictor.yaml

# 阶段二：动作条件预测器 + SADA + 生存 + 体积/RANO
python -m JMAWM.train.train_ac_predictor --config JMAWM/configs/train_ac_predictor.yaml \
    --encoder-ckpt outputs/jmawm/encoder/checkpoint-latest.pth
```

### 消融

所有轴都是单个 CLI flag（`python -m JMAWM.ablation` 打印表）。关键：`--dose none/scalar/spatial_map`
验证 SADA 价值；`--agents single/fixed_board/full_board` 验证多智能体价值；`--feedback_loop off/on`
验证世界模型 grounding。

### 评测三表

- **表 A** 决策一致性（模态/剂量/系统治疗）— `eval/metrics.py`, `eval/probing.py`
- **表 B** 剂量场质量（DVH D95/V100/Dmean、危及器官 Dmax/V12、γ 3%/3mm）— `eval/dose_eval.py`
- **表 C** 结局质量（推荐 vs 实际生存、排序一致性、护栏违例率）— `eval/policy_eval.py`

### 基线

CLARITY（潜空间 VAE + 单 agent 策略）与 MeWM（扩散合成）作为参考基线复现于
`../baselines/generation/`，JMAWM 不修改它们。
