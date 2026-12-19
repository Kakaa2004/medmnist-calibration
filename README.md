# MedMNIST 模型校准与选择性预测（BSCE-GRA 课程复现）

《深度学习》课程期末项目（第 17 组，24 计算机 2 班）：在 MedMNIST 上课程规模
复现 CVPR 2025 论文 *Uncertainty Weighted Gradients for Model Calibration*
（BSCE-GRA，[官方仓库](https://github.com/Jinxu-Lin/BSCE-GRA)）的核心方法，
并建立"低置信度转人工"的风险—覆盖评估。成员信息与分工见课程平台提交材料
（按工程规范，学号等个人信息不出现在公开仓库中）。

## 功能与方法

- **三种损失对比**：交叉熵（CE）、Focal、BSCE-GRA。BSCE-GRA 权重形式对齐
  官方实现 `BSCELossGra`：`w(p, y) = ||y_onehot − p||_p ** γ`。该类的
  构造签名为 `gamma=0, norm=1, size_average=False`；官方训练入口的 argparse
  默认值为 `gamma=1.0, bsce_norm=1`，并由工厂函数显式传入。本项目分别考察
  官方训练入口默认的 L1 权重 `p=1, γ=1`（`configs/*_bsce_gra_g1p1.yaml`）、
  经典 Brier 权重 `p=2, γ=2`（`configs/*_bsce_g2.yaml`，逐样本权重即 Brier 分数）
  与先前迁移自**普通 BSCE** 脚本的高权重 `p=2, γ=4`（Brier 分数的平方；
  `configs/*_bsce_gra.yaml`，仅作敏感性/历史对照，并非 GRA 的官方默认）。
  权重在 `no_grad` 中计算（stop-gradient），梯度等价于
  `stopgrad(w) · ∂L_CE/∂θ`；该等价性有专门的单元测试，并附带与官方权重
  公式的数值等价性测试（float32/float64、多组 norm/γ 组合）。
- **课程变体（预声明、非官方）**：批次均值权重归一化与权重下限（0.05）联合启用。
  官方实现不存在这两个处理，因此默认关闭；该配置只检验联合处理，不能拆分归因
  （`configs/pneumonia_bsce_variant.yaml`）。
- **校准与选择性指标**：Accuracy、AUROC、Macro-F1、NLL、Brier、ECE(15 bins，
  含每 bin 样本数)、可靠性图、Risk–Coverage 曲线、AURC、80%/90%/100% 覆盖率
  下的风险——原始与温度缩放两套指标均完整输出。
- **温度缩放**：在**原始 logits**（float64，不从 softmax 概率重建）上拟合，
  只用验证集，冻结后测试集评估一次；`evaluate` 默认拒绝覆盖已有
  `metrics.json`，重复评估必须显式 `--overwrite`。
- **数据**：PneumoniaMNIST（二分类）/ DermaMNIST（7 分类），官方
  train/val/test 划分，归一化统计只来自训练集，无泄漏；下载来源、日期与
  MD5/SHA256 记录在 `data/download_provenance.json`。

## 项目结构

```
medmnist-calibration/
├── configs/            # 每个实验结果对应唯一 YAML 配置
├── constraints.txt     # 版本锁定（与 CI/验证环境一致）
├── docs/               # 架构说明、实验记录模板
├── scripts/            # 数据下载、实验矩阵、结果汇总
├── src/medcalib/       # 正式业务代码（数据/模型/损失/训练/评估/绘图/CLI）
├── tests/              # 单元测试 + 端到端冒烟测试
├── outputs/            # 逐 run 产物与汇总：results_per_run.csv、results_summary.csv 与图表
```

## 环境要求

- Python 3.10–3.12（RTX 3090 容器的完整重跑使用 Python 3.12.3）
- PyTorch 2.x（CUDA 11.8/12.x 可选，CPU 也能跑完默认配置）；注意需要
  NumPy 1.x（`numpy<2`，与按 1.x 编译的 torch 构建兼容，见 constraints.txt）
- 建议 GPU 显存 ≥ 4GB（ResNet-18 时 ≥ 8GB）

## 安装

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]" -c constraints.txt
```

## 数据准备

```bash
python scripts/download_data.py --all --data-dir data
```

**分辨率说明（如实披露）**：medmnist 包下载的是默认 **28×28** npz 归档；
训练在加载时将其双线性插值上采样到配置的 `image_size: 64` 并四舍五入回
uint8（见 `medcalib/data.py`）。这不等价于 MedMNIST 官方的 64×64 变体；
本项目按课程协议采用上述做法并在报告与实验元数据中如实声明。

数据说明见 [data/README.md](data/README.md)；`.npz` 原始文件不入 Git。

## 快速开始（最小运行）

```bash
# 用 1 个 epoch 冒烟验证环境（几分钟内完成）。
# 冒烟运行写入独立的 outputs_smoke/ 命名空间（实验名带 _smoke 后缀），
# 与正式结果完全隔离，不会被汇总脚本误收。
python scripts/run_experiment_matrix.py --dataset pneumoniamnist --epochs 1 --seeds 42
```

## 训练与评估

```bash
# 单次训练（以官方训练入口默认的 γ=1,p=1 为例）
python -m medcalib.cli train --config configs/pneumoniamnist_bsce_gra_g1p1.yaml --seed 42

# 训练后在测试集上评估一次（温度缩放 + 选择性预测指标 + 图）
python -m medcalib.cli evaluate --config configs/pneumoniamnist_bsce_gra_g1p1.yaml --seed 42

# 初轮矩阵：CE / Focal / 当时使用的 γ=4 迁移臂，3 种子自动汇总
python scripts/run_experiment_matrix.py --dataset pneumoniamnist
python scripts/run_experiment_matrix.py --dataset dermamnist

# 外审后补充的官方默认、Brier 权重与阶数对照（4 配置 × 3 种子）
bash scripts/run_review_extensions.sh
```

## 评估与测试

```bash
ruff check .
ruff format --check .
pytest -q
```

## 主要结果

运行矩阵后执行：

```bash
python scripts/summarize_results.py --output-root outputs
```

汇总脚本会校验种子协议（每个实验必须恰好包含种子 42/7/2026，缺失、重复或
额外种子直接拒绝生成均值表），输出 `outputs/results_per_run.csv`（逐 run 原始指标，
含 raw/temp 两套 ECE/NLL/Brier/AUROC/AURC 与 80%/90%/100% 覆盖率风险）与
`outputs/results_summary.csv`（均值±标准差）。报告写作均以这两份脚本生成
的表格为准，不允许手工抄写均值。汇总表中的协议字段按 `42/7/2026` 的同一种子
顺序配对，不对种子、温度等求均值；报告中的 T* 均值由逐 run 表单独算出。

外审后，除原有 `results_per_run.csv` / `results_summary.csv` 外，还可用以下脚本
从全部固定检查点复算验证/测试诊断及配对测试集 bootstrap（均为确定性随机种子）：

```bash
python scripts/review_diagnostics.py --output-root outputs --save-dir outputs/review_analysis
python scripts/review_bootstrap.py --output-root outputs --save-dir outputs/review_analysis
```

新增的 12 次训练（官方默认 `γ=1,p=1`、`γ=1,p=2` 阶数对照、Brier `γ=2,p=2`）
是在初稿结果之后进行的探索性复核，不属于下方 2026-12-18 的初轮 30 次独立重跑。

本项目已完成的主实验与消融结果（3 种子均值±标准差、运行命令、代码版本、
环境记录）见 `outputs/results_summary.csv`、`outputs/results_per_run.csv`
与提交材料中的"05_运行证据"文件夹（含全部 run_meta.json、metrics.json 与训练日志）。
`docs/experiments.md` 是实验记录模板，不是结果表。`epochs` 是配置的训练上限；
实际训练轮数受早停影响，不等于该字段。

**独立全流程重跑（2026-12-18 至 19）**：修复后的 `scripts/run_rerun.sh` 在
授权课程的 RTX 3090 容器中，从提交源码的干净检出 `4b4a236` 跑完 30 次训练、
30 次主评估和 3 次 `pneumonia_ce_notemp` 重评，15:43:43–17:14:32 UTC
（北京时间 23:43:43–次日 01:14:32，约 90.8 分钟）内无失败结束。重跑生成的
33 行 × 25 列逐 run 表与既有 `outputs/results_per_run.csv` 在统一换行符后
逐字节一致（23 个数值列最大绝对差均为 0）；30 份新 `run_meta.json` 均记录
干净的代码提交 `4b4a236`、scikit-learn 1.6.1 与 RTX 3090 的
25,296,044,032 字节显存，cuBLAS 非确定性警告为 0。原始运行证据不改写，
新证据与核验细节见提交材料的"05_运行证据"及
[docs/rerun_verification.md](docs/rerun_verification.md)。

完整矩阵可按顺序重跑（已存在的受保护评估需要人工处理，脚本不会静默覆盖）：

```bash
bash scripts/run_rerun.sh
```

脚本默认使用项目根目录、`.venv/bin/python`（或 `/root/venv/bin/python`，否则
`python`）；可用 `PROJECT_ROOT`、`PYTHON`、`RERUN_LOG` 等环境变量覆盖。任何一步
失败即非零退出，只有重评（含 `pneumonia_ce_notemp` 的显式 `--overwrite`）与汇总
全部成功后才写 `RERUN_DONE`。`pneumonia_ce_notemp` 复用三个 CE 检查点，是
30 次训练之外的 3 次不独立对照评估，不是额外训练。脚本把 `ROOT/src` 置于
`PYTHONPATH` 最前，避免虚拟环境中指向别的 clone 的 editable 安装被误导入；
并默认设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，消除可避免的 cuBLAS
非确定性警告。

指标口径：测试集只评估一次；温度 T 在验证集上拟合；报告同时给出"原始"
与"温度缩放后"两组指标以区分训练期校准与后处理校准。

## 团队分工（公开仓库仅列角色）

- 组长：项目协调、方法实现与工程搭建
- 组员：数据管线、实验矩阵运行与结果汇总
- 组员：消融实验、图表与报告撰写

成员姓名、学号及具名分工仅放在课程平台的受控提交材料与报告封面，不进入公开
仓库历史。GitHub 提交作者身份不等同于上述分工声明；公开仓库提供清理后的发布
提交与版本标签，不包含早先含个人信息的提交对象。

## 已知限制与偏差声明

- **权重配置**：官方训练入口默认 `γ=1,p=1`；经典 Brier 权重是 `γ=2,p=2`，
  而 `γ=4,p=2` 是迁移配置。早期版本曾把后者误称为“主方法/官方默认”，现保留
  其配置文件名和结果以支持复现，但不再作为官方默认的代表；新版报告已补跑
  前两种权重并与 CE、Focal 按相同种子和模型选择协议比较。
- **Loss reduction**：官方 `BSCELossGra` 对 batch 求和（`size_average=False`），
  本实现取逐样本均值。两者只差整体常数 1/N 的梯度缩放，但该常数进入 AdamW
  自适应更新、梯度裁剪与早停后会改变训练轨迹，不严格等价；这是预声明的复现
  偏离，主结果是对应此实现得到的。
- **输入分辨率**：28×28 官方归档上采样到 64×64 训练（见上）。
- 课程规模设置（SmallCNN/ResNet-18、30-40 epoch）与论文完整设置不同，绝对
  数值不可直接与论文比较，只比较相对趋势。
- 本项目是公开 MedMNIST 基准上的算法实验，不构成临床验证；措辞避免
  "可用于诊断/安全可靠"等超出证据的表述。
- 随机实验至少 3 个种子（主表），报告均值与波动；固定种子不保证跨硬件
  逐位一致，目标是相同流程与统计结论。同一容器、同一软件栈的完整重跑
  在本项目中得到逐指标完全相同的数值（见 `docs/rerun_verification.md`）。

## 数据与第三方代码来源

- 数据：MedMNIST v2（[论文](https://www.nature.com/articles/s41597-023-02166-2)、
  [代码](https://github.com/MedMNIST/MedMNIST)），下载日期与校验和见
  `data/download_provenance.json`（已入库，含 MD5/SHA256 与来源 URL）。
- 主论文：Lin et al., *Uncertainty Weighted Gradients for Model Calibration*,
  CVPR 2025（官方仓库 <https://github.com/Jinxu-Lin/BSCE-GRA>）。本项目为
  课程规模独立实现，未整体复制官方代码；权重公式经单元测试与官方实现对齐。
- 基线：Focal Loss（Lin et al., ICCV 2017）、温度缩放（Guo et al., ICML 2017）。

## 许可证

MIT，见 [LICENSE](LICENSE)。
