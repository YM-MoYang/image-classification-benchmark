# 图像分类模型基准实验报告

生成时间：2026-12-07T14:11:42+08:00

## 实验设置

- 输入：64×64 灰度图像。
- 模型：alexnet, googlenet, lenet5, mlp, resnet18。
- 数据集：fashion_mnist, hwdb1, mnist。
- 每类训练设置均记录在结果 JSON 中；训练与评估使用固定随机种子。
- 训练时间包含 `model.fit` 与在线数据解码，不包含图表生成。
- 每个模型完成固定 epoch 后，按验证集准确率恢复最佳权重，再使用测试集评估一次。

## 汇总结果

| 数据集 | 模型 | Batch | 轮数 | 学习率 | 最佳Epoch | 准确率 | 宏平均 F1 | 参数量 | 训练时间(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | alexnet | 64 | 10 | 0.001 | 10 | 0.9184 | 0.9177 | 2,868,874 | 160.2 |
| fashion_mnist | resnet18 | 64 | 10 | 0.001 | 10 | 0.9177 | 0.9176 | 699,402 | 324.3 |
| fashion_mnist | googlenet | 64 | 10 | 0.001 | 10 | 0.9141 | 0.9143 | 1,432,810 | 597.1 |
| fashion_mnist | lenet5 | 64 | 10 | 0.001 | 7 | 0.8834 | 0.8825 | 390,026 | 131.7 |
| fashion_mnist | mlp | 64 | 10 | 0.001 | 10 | 0.8733 | 0.8741 | 1,083,018 | 127.3 |
| hwdb1 | resnet18 | 64 | 10 | 0.001 | 8 | 0.8685 | 0.8703 | 711,012 | 51.8 |
| hwdb1 | alexnet | 64 | 10 | 0.0001 | 10 | 0.7460 | 0.7434 | 2,915,044 | 35.7 |
| hwdb1 | googlenet | 64 | 10 | 0.001 | 10 | 0.6555 | 0.6499 | 1,461,700 | 74.0 |
| hwdb1 | lenet5 | 64 | 10 | 0.001 | 10 | 0.5905 | 0.5887 | 397,676 | 13.5 |
| hwdb1 | mlp | 64 | 10 | 0.001 | 8 | 0.5590 | 0.5592 | 1,094,628 | 14.6 |
| mnist | alexnet | 64 | 10 | 0.001 | 8 | 0.9917 | 0.9916 | 2,868,874 | 166.8 |
| mnist | googlenet | 64 | 10 | 0.001 | 10 | 0.9899 | 0.9899 | 1,432,810 | 553.8 |
| mnist | resnet18 | 64 | 10 | 0.001 | 5 | 0.9887 | 0.9886 | 699,402 | 306.5 |
| mnist | lenet5 | 64 | 10 | 0.001 | 10 | 0.9817 | 0.9816 | 390,026 | 155.0 |
| mnist | mlp | 64 | 10 | 0.001 | 7 | 0.9782 | 0.9781 | 1,083,018 | 132.4 |

## 自动摘要

- **fashion_mnist**：最高准确率为 **alexnet** 的 0.9184（batch=64）。
- **hwdb1**：最高准确率为 **resnet18** 的 0.8685（batch=64）。
- **mnist**：最高准确率为 **alexnet** 的 0.9917（batch=64）。

## 可视化结果

### fashion_mnist

![参数量与准确率](fashion_mnist/accuracy_vs_parameters.png)

![训练时间](fashion_mnist/training_time.png)

![准确率与训练时间权衡](fashion_mnist/accuracy_vs_training_time.png)

![验证集学习曲线](fashion_mnist/learning_curves.png)

### hwdb1

![参数量与准确率](hwdb1/accuracy_vs_parameters.png)

![训练时间](hwdb1/training_time.png)

![准确率与训练时间权衡](hwdb1/accuracy_vs_training_time.png)

![验证集学习曲线](hwdb1/learning_curves.png)

### mnist

![参数量与准确率](mnist/accuracy_vs_parameters.png)

![训练时间](mnist/training_time.png)

![准确率与训练时间权衡](mnist/accuracy_vs_training_time.png)

![验证集学习曲线](mnist/learning_curves.png)


## 可复现说明

- 成功实验原始记录：15 条。
- 所有指标均由测试集统一计算；图表数值来自 `artifacts/results/**/result.json`。
- HWDB1 若准确率显著低于 1/类别数，应先检查标签映射、数据划分和清单文件。
