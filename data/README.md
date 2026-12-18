# 数据目录

本项目使用 MedMNIST v2 的两个子集（官方 train/val/test 划分）：

| 子集 | 任务 | 类数 | 训练/验证/测试 | 许可 |
|---|---|---|---|---|
| PneumoniaMNIST | 二分类（肺炎 vs 正常） | 2 | 4708 / 1042 / 624 | 仅限研究用途 |
| DermaMNIST | 多分类（皮肤病变） | 7 | 7007 / 1003 / 2005 | 仅限研究用途 |

## 获取

```bash
python scripts/download_data.py --all --data-dir data
```

下载后目录内容（不入 Git，见 .gitignore）：

- `pneumoniamnist.npz`
- `dermamnist.npz`

每个 `.npz` 包含键：`{train,val,test}_images`（uint8，28×28）与
`{train,val,test}_labels`（n×1 整数）。

## 防泄漏约定

- 官方划分原样使用，任何样本不得跨划分移动。
- 归一化均值/方差只在训练集上计算（见 `src/medcalib/data.py`）。
- 测试集只做最终评估，不参与早停、调参、阈值选择与温度拟合。
