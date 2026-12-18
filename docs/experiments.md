# 实验记录模板

每个实验一条记录，保存到 `docs/experiments.md` 末尾（追加，不改历史）。
所有字段都能从 run 目录里的 `config.yaml` / `run_meta.json` / `metrics.json`
直接复制，不需要手工回忆。

## 模板

```markdown
### P4_<数据集>_<损失>_<目的>_seed<k>

- 研究问题：一句话（如：去掉 BSCE 权重归一化后 ECE 如何变化？）
- 唯一改动：与基准配置相比只改了什么（YAML 字段级说明）
- 配置路径 / commit：configs/xxx.yaml @ <git hash>
- 完整命令：python -m medcalib.cli train --config ... --seed ...
- 环境：GPU / CUDA / PyTorch（摘自 run_meta.json）
- 结果：temp_ece=…±…, temp_nll=…±…, aurc=…±…（来自 results_per_run.csv）
- 判断：支持/不支持哪个假设；异常与失败说明；下一步
```

## 已规划实验清单

| 编号 | 目的 | 关键配置 | 种子 |
|---|---|---|---|
| P4_pneu_matrix | 主表：CE/Focal/BSCE-GRA × 3 种子 | configs/pneumoniamnist_*.yaml | 42/7/2026 |
| P4_derma_matrix | 多分类复核 | configs/dermamnist_*.yaml | 42/7/2026 |
| P4_ablate_gamma | 外层指数 γ 敏感性（γ=2 即经典 Brier 权重；γ=4 为参照官方普通 BSCE 脚本的迁移设置；γ=8 两倍指数） | bsce_gamma ∈ {2,4,8}，norm_order=2 | 42/7/2026 |
| P4_ablate_variant | 课程联合变体消融：官方权重 + 批次归一化 + 0.05 floor（官方实现无此处理，不能拆分归因） | bsce_normalize / bsce_weight_floor | 42/7/2026 |
| P4_resnet18 | 容量影响校准 | model.arch=resnet18 | 42/7/2026 |
| P4_no_temp | 复用三个 CE 检查点、不拟合温度，用于检验评估分支；不是独立训练，也不单独检验互补假设 | eval.temperature_scaling=false | 42/7/2026 |

## 注意

- BSCE-GRA 权重必须与官方 `BSCELossGra` 数值等价（有单元测试把关）；
  normalize/floor 属课程变体，主配置不得开启。
- 主结果至少 3 个随机种子，报告均值±标准差；汇总脚本会校验种子协议。
- 测试集只在 `evaluate` 阶段使用一次（metrics.json 默认拒绝覆盖）；任何
  "看过测试集再改配置"的实验必须在记录中显式声明，且不能作为最终结果。
- 冒烟运行写入 `outputs_smoke/` 独立命名空间，不得与正式结果混用。
