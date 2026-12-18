# 架构说明

## 模块边界

```
configs/*.yaml ──► config.ExperimentConfig（单一事实来源）
                        │
        ┌───────────────┼────────────────┐
        ▼               ▼                ▼
   data.py           model.py        losses.py
 MedMNIST npz     SmallCNN /       CE / Focal /
 官方三划分       ResNet-18        BSCE-GRA( detach )
        │               │                │
        └───────► train.py ◄────────────┘
              训练循环 + 验证集选模型 + checkpoint
                       │
                       ▼
                 evaluate.py
        温度缩放(仅验证集) + 测试集一次评估
     ECE/可靠性图 + Risk-Coverage/AURC
                       │
                       ▼
               outputs/<name>/seed<k>/
   best.pt · history.json · metrics.json · figures
                       │
                       ▼
        scripts/summarize_results.py → CSV 主表
```

## 关键设计决定

1. **BSCE-GRA 实现**：`losses.compute_loss` 先在 `torch.no_grad()` 中计算
   广义 Brier 不确定性 `ugBS`，`detach` 后与逐样本 CE 相乘。单元测试
   `test_losses.py` 同时验证：(a) 梯度等价于 `stopgrad(ugBS)·grad CE`；
   (b) 若去掉 detach，梯度确实不同——对应指导书强调的实现要点。
2. **无泄漏**：归一化统计只来自训练集；早停与选模型只用验证集；温度 T
   只在验证集拟合；测试集在 `evaluate.py` 中只被评估一次。
3. **可复现**：每个 run 目录保存 `config.yaml`、`run_meta.json`
   （git commit、Python/PyTorch/CUDA/GPU、训练时长）、`history.json`
   和按指标保存的 `best.pt`；主表由脚本从 `metrics.json` 汇总生成。
4. **课程规模边界**：默认 SmallCNN + 64×64 + 30-40 epoch，与论文完整
   设置不同；报告写作时必须并列说明两者差异，不做绝对数值等价。

## 实验矩阵（最低完成线）

| 损失 | 数据集 | 种子 | 评估 |
|---|---|---|---|
| CE / Focal / BSCE-GRA | pneumoniamnist | 42 / 7 / 2026 | 温度缩放前后各一次 |
| CE / Focal / BSCE-GRA | dermamnist | 42 / 7 / 2026 | 同上 |

消融入口：`loss.bsce_alpha` ∈ {1, 2, 4}、`loss.bsce_beta`、
`loss.bsce_normalize` / `bsce_weight_floor`（均可通过 YAML 复制新配置实现）。
