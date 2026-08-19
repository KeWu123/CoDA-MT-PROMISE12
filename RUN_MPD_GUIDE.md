# SliceEqOcc-OAAC-Strong-MPD 运行指南

本文档说明如何将 `sliceeq_occ_oaac_strong_mpd` 代码部署到另一台电脑并运行训练和测试。

---

## 1. 已完成的代码同步

从 GitHub 仓库 `KeWu123/CoDA-MT-PROMISE12` 的 MPD 分支同步以下文件。

**新增文件（MPD 核心）：**
- `code/train_sliceeq_occ_oaac_strong_mpd.py` — MPD 训练入口
- `code/test_sliceeq_occ_oaac_strong_mpd.py` — MPD 测试入口
- `code/utils/sliceeq_mpd.py` — MPD 核心算法（全局 profile 设计 + 冻结采样器）
- `docs/SLICEEQ_OCC_OAAC_STRONG_MPD_README.md` — 方法说明文档
- `tests/test_sliceeq_mpd.py` — 数值/优化器/RNG 合同测试
- `tests/test_sliceeq_mpd_contract.py` — 父文件 hash/配方/数据防火墙合同测试
- `research/experiments/h7_slice_profile_reacquisition/h7_19_robust_moment_profile_gate_protocol.md` — 协议文件

MPD 复用仓库中已经提交的 OAAC Strong、SliceEqOcc、数据预检和测试评估器，入口会校验关键父文件 SHA-256。数据根目录不锁定绝对路径，可通过 `DATA_ROOT` 配置。

**行尾处理：** 所有 `.py`、`.md`、`.yaml`、`.list`、`.txt`、`.sh` 文件已统一为 LF 行尾。`.gitattributes` 已更新，确保后续 git 操作保持 LF。这是因为训练代码会校验源文件的 SHA-256 哈希，CRLF 会导致哈希不匹配。

**合同测试验证：** 6 项 MPD 合同测试全部通过（含哈希校验）。

---

## 2. 环境准备

### 2.1 Python 依赖

```bash
cd CoDA-MT-PROMISE12
pip install -r requirements.txt
```

核心依赖：`torch`、`numpy`、`scipy`、`h5py`、`torchvision`、`tqdm`、`tensorboardX`、`MedPy`、`SimpleITK`、`scikit-image`、`einops`、`timm`

### 2.2 GPU 要求

- 需要 NVIDIA GPU + CUDA
- 训练使用 `cudnn.deterministic = True`，`cudnn.benchmark = False`
- 默认 GPU 编号 `0`，通过 `CUDA_VISIBLE_DEVICES` 环境变量控制

---

## 3. 数据准备

### 3.1 目录结构

代码期望的数据根目录（`--root_path`）结构如下：

```
PROMISE12_h5_training_source/
├── train.list            # 35 个训练病例名（SHA 固定）
├── train_slices.list     # 940 个训练切片名（SHA 固定）
├── val.list              # 5 个验证病例名（SHA 固定）
├── test.list             # 10 个测试病例名（SHA 固定）
└── data/
    ├── slices/
    │   ├── Case48_slice_0.h5    # 训练切片（含 image + label）
    │   ├── Case48_slice_1.h5
    │   └── ... (共 940 个训练切片，外加验证切片)
    ├── Case31.h5                # 验证/测试整个 volume（含 image + label）
    └── ... (共 15 个 val+test volume)
```

### 3.2 数据划分

| 集合 | 病例数 | 切片数 | 说明 |
|------|--------|--------|------|
| labeled train | 7 (train.list 前7) | 191 (train_slices.list 前191) | 有标签，用于监督预训练 |
| unlabeled train | 28 (train.list 后28) | 749 (train_slices.list 后749) | 无标签，用于半监督自训练 |
| validation | 5 | - | 验证集 |
| test | 10 | - | 测试集 |

### 3.3 数据来源

数据已在 `data_repo_upload` 目录中准备好（`train.list`、`train_slices.list`、`val.list`、`test.list` 哈希均匹配，`data/slices/` 含 1377 个 H5 文件）。

将 `data_repo_upload` 的内容复制到目标机器的 `--root_path` 路径即可。

### 3.4 数据验证

代码启动时会自动调用 `validate_promise12_root()` 验证：
- 四个 list 文件的 SHA-256 哈希
- 病例数和切片数（35/940/5/10）
- 前 191 切片属于前 7 个 labeled 病例
- H5 文件签名（非 Git LFS 指针）
- H5 文件包含 `image` 和 `label` 数据集

---

## 4. 预训练检查点

### 4.1 检查点要求

训练需要一个共享的 Pre10000 检查点文件：

- **文件名：** `unet_best_model.pth`
- **SHA-256：** `49e8883039a5712102dc17c5277009504b55c232a10a0af1de4d26fbb414b9b9`
- **内容：** 包含 `net`（模型权重）和 `opt`（优化器状态）的字典
- **来源：** 用 7 个 labeled 病例监督预训练 10000 步

### 4.2 生成检查点

如果目标机器上没有此检查点，需先用 baseline 代码生成：

```bash
cd PROMISE12-Baseline/code

CUDA_VISIBLE_DEVICES=0 python -u train_baseline.py \
  --root_path /path/to/PROMISE12_h5_training_source \
  --exp UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337 \
  --labelnum 7 --seed 1337 \
  --pre_iterations 10000 --max_iterations 30000
```

检查点输出路径：
```
PROMISE12-Baseline/model/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth
```

生成后验证 SHA-256：
```bash
sha256sum /path/to/unet_best_model.pth
# 应输出: 49e8883039a5712102dc17c5277009504b55c232a10a0af1de4d26fbb414b9b9
```

> **注意：** SHA-256 必须完全匹配。如果使用不同版本的 baseline 代码或不同随机种子的 GPU 驱动，哈希可能不同，导致 MPD 训练拒绝启动。

---

## 5. 运行训练

### 5.1 训练命令

```bash
cd CoDA-MT-PROMISE12/code

CUDA_VISIBLE_DEVICES=0 python -u train_sliceeq_occ_oaac_strong_mpd.py \
  --root_path /path/to/PROMISE12_h5_training_source \
  --pretrained_checkpoint /path/to/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth
```

### 5.2 训练流程

1. **启动校验：** 校验命令行参数、父文件 SHA-256、预训练检查点 SHA-256、数据集完整性
2. **MPD 全局设计：** 读取 7 个 labeled 病例的 191 张切片，求解两阶段 SLSQP 优化，生成冻结的全局 profile 分布 `mpd_profile_design.json`
3. **CUDA smoke test：** 验证采样器凸性、私有 RNG 可复现性
4. **30k 自训练：** 使用冻结的 MPD 采样器替换父级 profile 采样器，其余训练配置（网络、EMA、损失、验证、checkpoint 规则）与 OAAC-Strong 完全一致

### 5.3 训练输出

```
model/SliceEqOccOAACStrongMPD_PROMISE12_7_labeled/self_train/unet/
├── log.txt                      # 训练日志
├── mpd_profile_design.json      # MPD 全局 profile 设计 artifact
├── iter_1000.pth ~ iter_30000.pth  # 每 1000 步周期 checkpoint
└── unet_best_model.pth          # 验证最优 checkpoint
```

### 5.4 关键超参数（锁定，不可更改）

| 参数 | 值 | 说明 |
|------|----|------|
| max_iterations | 30000 | 自训练步数 |
| batch_size | 24 | 总 batch |
| labeled_bs | 12 | labeled batch |
| labelnum | 7 | labeled 病例数 |
| seed | 1337 | 随机种子 |
| base_lr | 0.01 | 学习率 |
| ema_decay | 0.99 | EMA 衰减 |
| consistency | 0.1 | 一致性权重 |
| consistency_rampup | 200.0 | 一致性 ramp-up |
| patch_size | 256×256 | 图像尺寸 |
| sliceeq_sigma | [0.45, 0.85] | profile sigma 范围 |
| sliceeq_phase | [-0.25, 0.25] | profile phase 范围 |

---

## 6. 运行测试

### 6.1 测试指定 iteration 的 checkpoint

```bash
cd CoDA-MT-PROMISE12/code

CUDA_VISIBLE_DEVICES=0 python -u test_sliceeq_occ_oaac_strong_mpd.py \
  --root_path /path/to/PROMISE12_h5_training_source \
  --checkpoint_path ../model/SliceEqOccOAACStrongMPD_PROMISE12_7_labeled/self_train/unet/iter_27000.pth \
  --auto_find_checkpoint False \
  --save_result False
```

### 6.2 测试验证最优 checkpoint

```bash
cd CoDA-MT-PROMISE12/code

CUDA_VISIBLE_DEVICES=0 python -u test_sliceeq_occ_oaac_strong_mpd.py \
  --root_path /path/to/PROMISE12_h5_training_source \
  --checkpoint_path ../model/SliceEqOccOAACStrongMPD_PROMISE12_7_labeled/self_train/unet/unet_best_model.pth \
  --auto_find_checkpoint False \
  --save_result False
```

### 6.3 测试输出

```
================ Final Average Metrics ================
Dice:    0.XXXXXX
Jaccard: 0.XXXXXX
HD95:    XXX.XXXXXX
ASD:     XXX.XXXXXX
```

---

## 7. 合同测试（可选）

训练前建议运行合同测试验证代码完整性：

```bash
cd CoDA-MT-PROMISE12

python -m unittest tests.test_sliceeq_mpd tests.test_sliceeq_mpd_contract -v
```

- `test_sliceeq_mpd`：数值、优化器、RNG 合同测试（需要 numpy、scipy）
- `test_sliceeq_mpd_contract`：父文件哈希、配方锁定、数据防火墙静态合同

---

## 8. 在另一台电脑上的部署清单

```
☐ 1. 复制整个 CoDA-MT-PROMISE12 文件夹到目标机器
☐ 2. 安装 Python 依赖：pip install -r requirements.txt
☐ 3. 准备 PROMISE12 H5 数据（复制 data_repo_upload 内容到 --root_path）
☐ 4. 准备 Pre10000 检查点（SHA-256: 49e888...）
☐ 5. 运行合同测试：python -m unittest tests.test_sliceeq_mpd tests.test_sliceeq_mpd_contract -v
☐ 6. 启动训练：python -u train_sliceeq_occ_oaac_strong_mpd.py --root_path ... --pretrained_checkpoint ...
☐ 7. 训练完成后测试：python -u test_sliceeq_occ_oaac_strong_mpd.py --root_path ... --checkpoint_path ...
```

---

## 9. 常见问题

### Q: 训练报错 "MPD Strong source changed: expected ...; got ..."

**原因：** `train_sliceeq_occ_oaac_strong.py` 文件的 SHA-256 与预期不匹配，通常是行尾（CRLF vs LF）问题。

**解决：** 确保文件使用 LF 行尾。运行：
```bash
# Linux/Mac: 默认就是 LF，无需处理
# Windows: 确认 .gitattributes 包含 *.py text eol=lf，然后 git add --renormalize .
```

### Q: 训练报错 "MPD requires shared Pre10000 SHA-256 ...; got ..."

**原因：** 预训练检查点不匹配。需要用完全相同的 baseline 代码、数据、种子 (1337)、pre_iterations (10000) 重新生成。

### Q: 训练报错 "Locked split entries changed"

**原因：** `train.list` / `train_slices.list` / `val.list` / `test.list` 内容与锁定哈希不匹配。确保使用 `data_repo_upload` 中的原始 list 文件。

### Q: 训练报错 "PROMISE12 contains N Git LFS pointer files"

**原因：** H5 文件是 Git LFS 指针而非真实数据。需要 `git lfs pull` 或手动下载真实 H5 文件。
