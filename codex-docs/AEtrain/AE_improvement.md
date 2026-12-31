# ProNA AE 几何改进方案

## 当前碱基碰撞损失

2026-12-31，`ae-base-loss` 和 `ae-bond-base-loss` 使用 `loss.na_clash.weight=0.25` 开启 Clash Loss，默认权重 0。对 GT 中相距 ≤ 0.5 nm 的跨碱基重原子对，阈值取 GT 距离与两原子半径之和减 0.030 nm 的较小值。只惩罚预测距离低于阈值的部分，按原子对求平方和，再除以有效核苷酸对数。0.25 是梯度校准后的试验初值。

下方第一轮 Base 记录和旧开关 `loss.na_base.weight` 对应单项版 `f4054f0` 及合并版 `47447f0`。

## 第一轮实验记录

2026-12-29 · 单项实验从同一份 Step3 B EMA 开始。权重已校准，尚未微调。历史结果见 [Step3](Step3.md)。

| 分支 | 训练模块 | 单项开关 |
|---|---|---|
| `ae-angle-loss` | `losses/angle.py` | `loss.na_angle.weight` |
| `ae-bond-loss` | `losses/bond.py` | `loss.na_bond.weight` |
| `ae-base-loss` | `losses/base.py` | `loss.na_base.weight` |
| `ae-bond-base-loss` | 三项合并版 | 三项均可独立开启 |

每个单项分支只包含对应的训练损失。所有分支都能在默认权重为 0 时跑原损失对照，并使用同一套评估指标。

## 1. 第一轮先解决 P–O5′–C5′ 键角偏大

从 **Step3 B 第 60 轮 EMA** 出发，冻结 Encoder 和 8 维 latent 的定义，只微调 Decoder。先比较原损失与原损失加键角约束，确认能否让 O5′ 回到合理位置。这样可以沿用现有 FM 使用的编码表示，单独衡量改变解码监督的收益。

| 优先级 | Step3 已观察到的现象 | 拟验证的改进 |
|---|---|---|
| 1 · 连接键角 | 排除输入链首及严重短键后，439/441 个结构平均偏大。可对齐子集平均偏大 9.14°，O5′ 贡献 84.5% | 直接约束 P–O5′–C5′ 键角，检查 O5′ 到 P–C5′ 轴的垂距能否恢复 |
| 2 · 磷酸短键 | 可测链首 518/528 有严重短键。非链首还有 1,130 个，其中 918 个上游连接正常且有 P | 分别约束 P–OP1、P–OP2 键长，同时检查两个氧的朝向和间距 |
| 3 · 碱基间碰撞 | 恢复 GT 碱基形状后仍保留 93.4% 的新增碰撞对。堆叠碰撞伴随局部靠近和倾斜 | 对 GT 近邻碱基间的重原子距离增加监督，同时约束过近和过远 |

依据见 [Step3 第 13–21 节](Step3.md)。坐标 L2 在当前预测方向下有利于磷酸氧收缩。新增损失的对照实验检验其修复效果，三种异常的共同训练成因仍待验证。

## 2. 怎样改损失函数

沿用坐标 L2 和序列交叉熵。沿用 Step3 B 的 KL 配置并记录各类 KL，Encoder 冻结后该项对 Decoder 的梯度为零。新增项权重默认 0。四组沿用已有的序列损失计算方式。

| 新项 | 训练目标 | 设计理由 |
|---|---|---|
| 键角 | 令 u = P − O5′，v = C5′ − O5′。最小化预测与 GT 的 cos θ 之差的平方，cos θ = u·v / (‖u‖‖v‖) | 对每个位点使用自己的 GT 角度。直接约束两条键的夹角，避免仅靠缩放键长降低损失 |
| 键长 | 对同一核苷酸的 P–OP1、P–OP2，分别最小化预测长度与 GT 长度之差的平方 | 有效链首同样参与。监督长度后，原坐标 L2 继续提供方向信息 |
| 碱基对 | 按 GT 选择最近碱基重原子距离 ≤5 Å 的不同核苷酸对，包含跨链和远距对。每对取 GT 中相距 ≤5 Å 的碱基重原子对，最小化同名原子间预测距离与 GT 距离之差的平方 | 多个距离同时约束相对位置和倾斜。保留天然紧密接触，避免统一推开全部碱基 |

**计算口径**

- 使用训练批次的 GT 残基类型、有效残基掩码和原子掩码。按每项所需原子过滤。P 缺失时跳过依赖该 P 的项，保留其余可计算项。链首与缺 P 分开计数。
- 坐标沿用 nm，5 Å 在训练中为 0.5 nm。角度损失用无量纲余弦，验证时报告度。用 FP32 计算几何，先过滤无效 GT，预测向量归一化时给分母设置正下限。
- 每个样本内按有效项取均值。碱基先按每对核苷酸内的有效原子对平均，再对无序核苷酸对平均。空集合贡献零。按 GT 构建稀疏近邻，避免全长全原子距离矩阵。
- **权重初值**用 32 个训练样本校准。对同一次前向，分别计算各新增项与坐标 L2 对 `decoder.struct_linear` 的梯度范数，先逐样本求比值，再取中位数。权重取 0.1 除以该中位数。

## 3. 对照实验

三个单项实验都从相同初始权重开始，共用原损失对照，最后只组合已显示收益的项。

| 组别 | 额外损失 | 首要问题 |
|---|---|---|
| 原损失 | 无 | 单纯继续微调会改变多少？ |
| 仅加键角 | 键角 | 能否同时降低平均偏差和平均绝对误差，并恢复 O5′ 垂距？ |
| 仅加键长 | 键长 | 能否减少严重短键，同时维持 OP1、OP2 的方向精度？ |
| 仅加碱基对 | 碱基对距离 | 能否减少新增碰撞，同时保持正常堆叠间距？ |
| 组合验证 | 有收益的单项 | 联合训练是否保留各项收益？ |

| 共同设置 | 建议值 |
|---|---|
| 初始权重 | node10 的 `~/Prona/store/prona_AE_step3_B_60_20_20_768/checkpoints/last-EMA.ckpt`，对应 Step3 B 第 255,960 步。核实步数并固定同一份权重 |
| 微调范围 | 仅 `decoder.` 参数。Encoder 保持评估模式，沿用原有 latent 采样，核对冻结前后同输入的后验均值与尺度 |
| 数据 | `/mnt/nas2/dangqi/prona_chain_clusters/prona_step23` 的 train 划分，蛋白 / 核酸 / 复合物为 60% / 20% / 20% |
| 训练预算 | 各自新建运行目录和 AdamW 优化器，学习率 1e-5，种子 42。每组 1 轮，4,266 次更新，4 卡 × 单卡 1 × 累积 4，有效批量 16 |
| 可比性 | 同一批次顺序、增强和采样随机种子，保留梯度检查点。用相同步数的 EMA 评估，衰减 0.999。记录样本 ID 顺序供核对 |

## 4. 怎样判断改进有效

使用移除 `9z80_v_rna` 后的 **639 条验证集**。初始权重、原损失微调组和各实验组统一用种子 5 评估。比较同一结构的变化，按来源 PDB 配对重采样 4,000 次，报告差值和 95% 区间。同步列出覆盖数、缺原子数和评分失败数。Step3 的旧 640 条汇总只作历史记录。

| 问题 | 主指标 | 同时核对 |
|---|---|---|
| 键角 | P–O5′–C5′ 平均偏差向 0 靠近，平均绝对误差下降 | 主分析用全部 GT 有效位点，包含链首。第 18 节的 42,924 个历史位点仅供补充分析。检查 O5′ 垂距、P–O5′ 与 O5′–C5′ 键长，防止通过拉长其他边改善角度 |
| 短键 | 任一 P–OP ≤1.16 Å 的位点率、P–OP 键长绝对误差下降 | 固定链首、非链首和上游断点分组。检查 P→OP 方向误差和 OP1–OP2 距离，单列缺 P 位点 |
| 碰撞 | 相对 GT 新增的跨残基碱基碰撞对数、DNA/RNA Clashscore 下降 | 沿用 Reduce2 + Probe，按无序核苷酸对去重。统计消失和新出现的对，检查全体 GT 近邻的中心距离、堆叠间距及夹角 |
| 整体质量 | 五类结构分别比较全原子 RMSD、序列恢复率和 KL | 同时检查蛋白与复合物的 Bond RMSD、Angle RMSD、Clashscore |

**第一批以原损失微调组为对照。** 键角绝对误差下降且配对差值的 95% 区间低于零，平均偏差更接近零，同时关键键长、碰撞和整体重建指标没有明确退化，才纳入组合验证。若偏差下降但绝对误差未改善，检查正负误差是否相互抵消。其余单项沿用相同的配对比较原则。

## 5. 实现与梯度校准

| 文件 | 用途 |
|---|---|
| [losses/geometry.py](../../proteinfoundation/partial_autoencoder/losses/geometry.py) | 共用 GT 原子筛选、有效位点掩码和键角向量 |
| [losses/](../../proteinfoundation/partial_autoencoder/losses/) | 单项分支只导出本项。Base 仅在有效碱基间搜索，少于两个时直接返回零。用 GT 包围球筛选候选对，分块计算 5 Å 内的重原子距离 |
| [na_metrics.py](../../proteinfoundation/partial_autoencoder/na_metrics.py) | 各组统一报告角度偏差、角度 MAE、两条键长和 O5′ 到 GT 轴的垂距 MAE |
| [autoencoder.py](../../proteinfoundation/partial_autoencoder/autoencoder.py)、[train.py](../../proteinfoundation/partial_autoencoder/train.py) | 权重为 0 时跳过新项。`trainable_keys=["decoder."]` 严格加载初始权重，冻结 Encoder 并保持 eval，保留 latent 采样 |
| [training_ae_geometry.yaml](../../configs/training_ae_geometry.yaml) | 四组共用 Step3 B 的采样与特征配置，均在第 4,266 步保存 EMA |
| [tests/](../../tests/) | `test_ae_geometry.py` 检查冻结、加权和配对。各单项分支附对应损失测试 |

node10 CPU 读取 Step3 B 第 255,960 步 EMA，用种子 42 从 train 划分取三项梯度均非零的纯核酸与复合物各 16 个。仅计算梯度，未执行优化器更新。

| 新项 | 候选权重 | 全部 32 个 | 纯核酸 16 个 | 复合物 16 个 |
|---|---:|---:|---:|---:|
| Angle | 0.00870162 | 10.00% | 3.68% | 38.72% |
| Bond | 1.23547 | 10.00% | 3.84% | 35.30% |
| Base | 0.814726 | 10.00% | 3.01% | 33.56% |

百分比为加权后新增项与坐标 L2 的梯度范数比值中位数。三项在复合物上的相对梯度较强，需分组检查重建误差。与首次单独校准 Angle 相比，本次联合校准替换了 1 个复合物样本，Angle 候选权重保持不变。

拆分后，Angle、Bond、Base 和合并版分别通过 9、9、15、19 项本地测试。Base 的分块计算与独立穷举得到的损失和梯度一致。预测等于 GT 时，Base 损失和梯度均为零。

四个分支均在 node10 以 CPU 加载 Step3 B EMA 和训练样本 `4x4v_n000`。开启本分支损失后，Decoder 梯度均有限且相对原损失有变化，Encoder 保持冻结。未执行优化器更新或多卡训练。数据模块已在 PyG 2.6.1 验证，本机 PyG 2.7.0 无法实例化项目已有的 `CoordsToNanometers`。

## 6. 单项对照命令

使用当前分支的代码和配置。单项分支只执行对应命令，合并版可执行全部命令。对照只需训练一次，各组首次运行使用未占用的运行名。

```bash
conda activate proteina
cd ~/Prona
export DATA_PATH=/mnt/nas2/dangqi/prona_chain_clusters
export PYTHONPATH="$PWD:$PWD/script_utils/prona_step2_ab"
export proteina_restype_list='[1,2,3]' WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0,1,2,3
TRAIN=proteinfoundation/partial_autoencoder/train.py
SCRIPTS=script_utils/prona_step2_ab

# 原损失对照
python -u "$TRAIN" --config-name training_ae_geometry \
    run_name_=prona_AE_B_decoder_control

# 仅加键角
python -u "$TRAIN" --config-name training_ae_geometry \
    run_name_=prona_AE_B_decoder_angle loss.na_angle.weight=0.00870162

# 仅加磷酸键长
python -u "$TRAIN" --config-name training_ae_geometry \
    run_name_=prona_AE_B_decoder_bond loss.na_bond.weight=1.23547

# 仅加碱基间距离
python -u "$TRAIN" --config-name training_ae_geometry \
    run_name_=prona_AE_B_decoder_base loss.na_base.weight=0.814726
```

单项分支执行 `python "$SCRIPTS/calibrate_ae_angle.py"` 校准本项，合并版复核三项执行 `python "$SCRIPTS/calibrate_ae_angle.py" --loss angle bond base`。以下命令在各组都完成后使用同一环境，对初始权重和各组末轮 EMA 进行配对重建。核对各微调组的 EMA 为第 4,266 步。下方比较脚本仅统计键角及相邻几何指标，磷酸短键和碱基碰撞按第 4 节单独分析。

```bash
OUT=inference/ae_angle
for RUN in prona_AE_step3_B_60_20_20_768 prona_AE_B_decoder_control prona_AE_B_decoder_angle \
    prona_AE_B_decoder_bond prona_AE_B_decoder_base
do
    python "$SCRIPTS/eval_ae_640.py" --paired-angle \
        --ckpt "store/$RUN/checkpoints/last-EMA.ckpt" --out "$OUT/$RUN"
done
python "$SCRIPTS/compare_ae_angle.py" \
    "$OUT/prona_AE_B_decoder_control/samples.csv" \
    "$OUT/prona_AE_B_decoder_angle/samples.csv"
```

`--paired-angle` 按结构 ID 固定增强和 latent 采样，保留原来的 PDB、`audit.csv`、`samples.csv` 和 `summary.csv`。比较前核对输入、latent 和位点数。差值为键角组减原损失组，以结构为单位取均值，按来源 PDB 配对重采样 4,000 次。MolProbity 另行评分。
