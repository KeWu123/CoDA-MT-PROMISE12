# SliceEqOcc 论文级消融设计

## 1. 模块命名

只给具有独立语义作用的组件命名，避免把普通算子包装成技术堆叠：

| 缩写 | 名称 | 作用 |
|---|---|---|
| SRA | Slice-profile Re-Acquisition | 用同一病例的 `z-1/z/z+1` 和随机 slice profile 构造虚拟采集图像 |
| AFO | Acquisition-derived Fractional Occupancy | 用同一 profile 混合 one-hot exact/pseudo masks，保留连续组织占用率 |
| EOA | Exact-Occupancy Anchor | 在 labeled 分支使用真实 GT 构造重采集 occupancy，并保留原始中心 hard anchor |
| OAAC | Ordered Acquisition-Appearance Consistency | 在 SRA/AFO 完成后，只对 U student 图像施加单调、坐标不变的外观扰动 |

`OAAC Strong 1.25x` 不是新模块，只是 OAAC 的固定强度配置。gamma、contrast、
brightness 也不分别命名。

## 2. 主因果链

主表先报告 `B0/MT-24` 作为历史参照，但真正的逐组件因果比较从 36-view 的 C0 开始。
所有 C0--C3 使用相同 Pre10000、seed、30k 更新、student view 数、优化器、EMA、
验证频率和 `unet_best_model.pth` 选择规则。

| ID | 代码 stage | Student views | SRA image | acquisition-aligned target | fractional L | fractional U | 目的 |
|---|---|---:|---:|---:|---:|---:|---|
| B0 | `baseline` | 24 | no | no | no | no | 原始 MT 参照，不参与 36-view 因果差值 |
| C0 | `baseline_36` | 36 | no | no | no | no | 排除额外 forward/BN/view 数收益 |
| C1 | `image_only_36` | 36 | L+U | no，仍用 center hard | no | no | 检验仅重采集图像是否有效 |
| C2 | `hard_targets` | 36 | L+U | yes，重采集后 argmax | no | no | 检验成对 target 对齐，但不保留 fractional magnitude |
| C3 | `full` | 36 | L+U | yes | yes | yes | 完整 SliceEqOcc |
| C4 | OAAC Strong runner | 36 | L+U | yes | yes | yes | C3 后加入 OAAC-S1.25 |

关键差值的解释必须固定：

- `C0 - B0`：只能解释 compute/view/BN 影响；
- `C1 - C0`：SRA image augmentation 的影响；
- `C2 - C1`：将 target 与 acquisition 对齐的影响；
- `C3 - C2`：连续 AFO 相对 hard argmax 的影响；
- `C4 - C3`：OAAC 在完整 SliceEqOcc 上的附加影响。

## 3. AFO 的 2x2 因子消融

四行都使用相同 36-view、SRA、邻层 teacher、hard center anchor 与训练配置，只改变
fractional occupancy 出现在哪条分支：

| L fractional | U fractional | stage | 含义 |
|---:|---:|---|---|
| 0 | 0 | `hard_targets` | hard acquisition-aligned control |
| 1 | 0 | `occ_l_only` | 只启用 EOA/AFO-L |
| 0 | 1 | `occ_u_only` | 只启用 AFO-U |
| 1 | 1 | `full` | 完整 SliceEqOcc |

该表可以估计 L fractional 主效应、U fractional 主效应以及二者交互。不要把 L-only、
U-only 伪装成两个额外创新模块。

## 4. 运行

先运行 36-view 主链：

```bash
PRE7="$HOME/Documents/Updated_code/model/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth"
DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" PRETRAINED_CHECKPOINT="$PRE7" GPU=0 DETACH=1 bash run_sliceeq_occ_paper_ablation_pipeline.sh
```

再运行缺失的 L/U 因子对照：

```bash
DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" PRETRAINED_CHECKPOINT="$PRE7" GPU=0 DETACH=1 bash run_sliceeq_occ_factorial_pipeline.sh
```

最后用同一协议运行 C4：

```bash
DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" PRETRAINED_CHECKPOINT="$PRE7" GPU=0 DETACH=1 bash run_sliceeq_occ_oaac_strong.sh
```

运行结束后自动汇总现有结果：

```bash
cd code
python summarize_sliceeq_ablation.py --model_root ../model
```

输出为 `ablation_results/sliceeq_occ_paper_ablation.csv` 和 `.md`；缺失实验会保留
空单元格并标记为 `missing`，不会用其他 checkpoint 猜测或补值。

若某些 stage 已完成，不要设置 `ALLOW_EXISTING=1` 覆盖；改用
`run_sliceeq_occ_ablation.sh` 单独运行缺失 stage。

## 5. 论文表格模板

| ID | Val-selected Iter | Val Dice | Test Dice | Jaccard | HD95 | ASD | 状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| B0 / MT-24 | | | | | | | historical reference |
| C0 / ViewMatch-36 | | | | | | | pending |
| C1 / SRA-Image-36 | | | | | | | pending |
| C2 / SRA-Hard-36 | | | | | | | development result available |
| C3 / SliceEqOcc | | | | | | | development result available |
| C4 / SliceEqOcc+OAAC-S1.25 | 29400 | 0.836475 | 0.851960 | 0.745347 | 3.228864 | 1.307063 | single-seed development |

距离指标当前仍按 legacy voxel-index 计算，不得写成毫米。所有方法必须由 5-case val
选择 checkpoint；方法和强度冻结后才能在未参与开发的 test/outer fold 上确认。当前
PROMISE12 10-case test 已被多次查询，只能作为 development evidence。

## 6. 最小论文要求

1. 主表至少补齐 C0--C4，不能只给 baseline、full、OAAC。
2. AFO 因子表至少补齐 hard、L-only、U-only、full。
3. 7-label 是主消融；11-label 只验证 label-budget 泛化，不重复整套消融。
4. 主方法与最强对照需要多 seed 或外部/outer-fold 确认。
5. OAAC 1.0/1.25/1.50 属于强度敏感性，不放进组件消融主表。
