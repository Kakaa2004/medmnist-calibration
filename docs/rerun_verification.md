# 独立 GPU 全流程重跑记录

本记录对应 **2026-12-18 23:43:43 至 2026-12-19 01:14:32（北京时间）** 在课程
授权容器中完成的验证，不覆盖、不改写最初提交的原始运行证据。

## 运行对象与环境

- 训练代码：干净提交 `4b4a236a7480e384fb38a7d7c1409184ce2be3da`；实际导入路径为
  本次重跑检出自身的 `src/medcalib`，`git_dirty=False`。
- 环境：Python 3.12.3 / PyTorch 2.8.0a0+5228986c39.nv25.06 / CUDA 12.9 /
  NumPy 1.26.4 / scikit-learn 1.6.1 / MedMNIST 3.0.2 / pandas 2.2.3。
- GPU：NVIDIA GeForce RTX 3090，`gpu_total_memory_bytes=25296044032`；同一台容器
  的同一虚拟化驱动下独立重跑。
- 入口：`bash scripts/run_rerun.sh`，固定种子 42/7/2026；脚本导入本次检出源码，
  并启用 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。

## 完成量与结果

- `rerun_status.txt` 为 `RERUN_DONE`；进度 33 行 = 30 次训练 + 30 次主评估 +
  3 次非独立 notemp 重评。33 个运行目录各有 `metrics.json`，30 个训练目录
  各有 `run_meta.json`；日志 1733 行，0 个 Traceback，0 次失败，0 条 cuBLAS
  非确定性警告（仍有 30 条来自 PyTorch LBFGS `closure()` 的标量转换提醒，
  不影响训练/评估）。
- 30 份运行元数据均为 `git_commit=4b4a236`、`git_dirty=False`，GPU、scikit-learn
  等环境字段均有效。元数据另记录 30 次训练耗时合计 4935.81 秒；墙钟含评估与
  汇总约 90.8 分钟。实际早停轮数为 derma_bsce_gra seed7=28、seed2026=39，
  pneumonia_ce_resnet18 seed42=17、seed7=30、seed2026=15；其余达到配置上限。
- 重跑 `results_per_run.csv` 的 33 键（实验 × 种子）与原有表完全一致；统一
  CRLF/LF 后 CSV 字节完全相同，23 个数值列逐项最大绝对差均为 0（包括温度 T、
  原始/缩放两套指标、AURC 与各覆盖率风险、测试样本数）。`results_summary.csv`
  同样在统一换行后字节一致。原有报告表值无需修改。

## 重跑中暴露并修复的两个实现问题

1. `0c2fa79`：`sklearn` 是导入名，分发名应为 `scikit-learn`；虚拟化 GPU 的
   `get_device_properties(...).total_memory` 可能报 0，而 `mem_get_info(...)[1]`
   返回实际容量。修正采集逻辑并新增 `tests/unit/test_utils.py`；同提交为
   `run_rerun.sh` 默认设置 cuBLAS 确定性工作区。
2. `4b4a236`：容器原有 editable 安装指向另一份旧检出，即使显式解压新源码，
   `import medcalib` 仍可能读到它。脚本现在强制 `PYTHONPATH=$ROOT/src:...`；
   重跑元数据与导入路径已验证来自 `4b4a236` 检出。

正式重跑前的两次试跑已中止、不计入证据：首次暴露上述元数据字段缺陷，第二次
暴露导入路径问题。相关试跑日志保存在课程审查工作区，不进入提交包。

## 原始证据与新增证据

- 原始证据（`05_运行证据/run_metrics_and_meta.tgz`、`rerun.log`）不改写。其
  `git_commit=unknown`、GPU 字节=0、`scikit_learn=not-installed` 以及三次
  notemp `FileExistsError` 是原始容器/旧脚本的真实记录，已在报告与 README
  明确披露；不能把它们说成新重跑的元数据或新日志。
- 新增证据（提交材料 `05_运行证据/rerun_verified_4b4a236.tar.gz`）：完整新日志、
  进度、状态，以及 33 个运行的 metrics、30 个 run_meta、history、配置、预测 CSV
  和本地产图；为控制体积不包含 `best.pt` 权重。该归档在容器生成后原样下载，
  SHA-256 为 `06face432946ab9f008d647b2e83ecb8444544d06a6ca44bc976af7ebbb5f639`。
- 两个可公开复核的仓库文档事实是：同一硬件/软件栈下重跑数值完全一致；这不推出
  跨硬件逐位一致，也不消除官方求和归约与输入上采样两处明示的复现偏离。
