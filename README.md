# Image Classification Model Benchmark

一个面向灰度图像分类的可复现实验项目，比较 MLP、LeNet-5、轻量 AlexNet、轻量 GoogLeNet 和轻量 ResNet18 在 MNIST、Fashion-MNIST 与 CASIA-HWDB1.1 上的准确率、逐类指标、模型复杂度和训练效率。

项目提供统一训练入口、YAML 配置、自动评估、逐类指标、混淆矩阵、实验元数据保存和报告生成。训练与测试共享固定的数据划分和标签映射，结果可直接追溯到每次运行的 JSON 记录。

## 实验快照

以下结果使用 `64×64×1` 灰度输入、Batch Size 64、10 个 epoch。测试集只用于最终评估，模型权重根据验证集准确率恢复最佳状态。

| 数据集 | 最佳模型 | Accuracy | Macro-F1 | 参数量 |
|---|---|---:|---:|---:|
| MNIST | AlexNet-light | **99.17%** | 99.16% | 2,868,874 |
| Fashion-MNIST | AlexNet-light | **91.84%** | 91.77% | 2,868,874 |
| HWDB1.1 100 类汉字 | ResNet18-light | **86.85%** | 87.03% | 711,012 |

其他结果：

| 数据集 | 模型 | Accuracy | Macro-F1 |
|---|---|---:|---:|
| MNIST | GoogLeNet-light | 98.99% | 98.99% |
| MNIST | ResNet18-light | 98.87% | 98.86% |
| MNIST | LeNet-5 | 98.17% | 98.16% |
| MNIST | MLP | 97.82% | 97.81% |
| Fashion-MNIST | ResNet18-light | 91.77% | 91.76% |
| Fashion-MNIST | GoogLeNet-light | 91.41% | 91.43% |
| Fashion-MNIST | LeNet-5 | 88.34% | 88.25% |
| Fashion-MNIST | MLP | 87.33% | 87.41% |
| HWDB1.1 | AlexNet-light | 74.60% | 74.34% |
| HWDB1.1 | GoogLeNet-light | 65.55% | 64.99% |
| HWDB1.1 | LeNet-5 | 59.05% | 58.87% |
| HWDB1.1 | MLP | 55.90% | 55.92% |

完整结果与图表见 [reports/report.md](reports/report.md)。Batch Size 消融见 [reports/batch_size/report.md](reports/batch_size/report.md)。

### 主要结论

- 模型参数量与准确率不存在简单正相关。
- ResNet18-light 比 AlexNet-light 少约 75.6% 的参数，在 Fashion-MNIST 上的准确率仅低约 0.07 个百分点。
- GoogLeNet-light 在 MNIST 上接近最优，但训练成本明显更高。
- HWDB1.1 原始图像为白底黑字。统一反色为黑底白字后，MLP/AlexNet 从约 1% 随机水平提升到 55.90%/74.60%。
- 当前主实验使用单随机种子 42。需要方差估计时可运行 `--seeds 42,43,44`。

## 功能

- 统一命令行入口和配置覆盖。
- MNIST、Fashion-MNIST、CASIA-HWDB1.1 数据管线。
- GNT 解析、字符标签共享和可配置类别抽取。
- 动态类别数、数据反色、训练/验证/测试划分。
- Accuracy、Balanced Accuracy、Macro/Weighted F1、逐类 Precision/Recall/F1。
- 混淆矩阵、Top 错误类别、参数量、模型体积、训练耗时与推理吞吐。
- 验证集最佳权重恢复。
- TensorBoard 日志、运行 JSON、CSV 汇总和 Markdown 报告。
- Python `unittest` 自动化测试。

## 项目结构

```text
.
├─ main.py
├─ configs/
│  ├─ default.yaml
│  ├─ quick.yaml
│  ├─ full.yaml
│  ├─ batch.yaml
│  └─ hwdb1.yaml
├─ dlbenchmark/
│  ├─ cli.py
│  ├─ config.py
│  ├─ constants.py
│  ├─ data.py
│  ├─ models.py
│  ├─ metrics.py
│  ├─ gnt.py
│  ├─ experiment.py
│  ├─ reporting.py
│  └─ runtime.py
├─ docs/
│  └─ hwdb1.md
├─ reports/
├─ tests/
├─ requirements.txt
└─ requirements-directml.txt
```

`DATA/`、`artifacts/`、模型权重和 `legacy/` 已加入 `.gitignore`，不会上传到 GitHub。

## 安装

要求 Python 3.10。

标准 TensorFlow 环境：

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Windows TensorFlow DirectML 环境：

```bash
python -m pip install -r requirements-directml.txt
```

在 PyCharm 中打开项目，将 Python Interpreter 指向已安装依赖的解释器。共享运行配置位于 `.idea/runConfigurations/`。

## 快速开始

检查环境与数据：

```bash
python main.py doctor
```

运行端到端自检：

```bash
python main.py smoke
```

运行 MNIST/Fashion-MNIST 完整对比：

```bash
python main.py --config configs/full.yaml matrix
```

运行 HWDB1.1 对比：

```bash
python main.py --config configs/hwdb1.yaml matrix
```

运行 Batch Size 消融：

```bash
python main.py --config configs/batch.yaml batch-size \
  --model resnet18 \
  --dataset mnist \
  --batch-sizes 16,32,64,128
```

重新生成报告：

```bash
python main.py --config configs/full.yaml report
```

运行测试：

```bash
python -m unittest discover -s tests -v
```

## 数据

- MNIST/Fashion-MNIST 首次运行时由 TensorFlow/Keras 自动下载到用户缓存。
- HWDB1.1 原始 GNT 数据不随仓库分发，下载、转换和实验设置见 [docs/hwdb1.md](docs/hwdb1.md)。
- 自定义数据目录可在 YAML 的 `paths` 中配置。相对路径以项目根目录为基准。
- 请遵守各数据集原始许可，不要提交受限制的数据、转换图片或模型权重。

## 实验口径

- 输入统一为 `64×64×1` 灰度图像。
- 训练集按固定种子划分 10% 作为验证集；官方测试集仅用于最终评估。
- 固定 epoch 预算，不启用 Early Stopping。
- 训练结束后恢复验证集准确率最高的权重。
- 训练时间从 `model.fit` 开始，包含在线数据解码和训练回调。
- 测试阶段统一读取模型输出，计算混淆矩阵和逐类指标。
- 学习率、Batch Size、随机种子、设备与环境均保存在每次运行的 `result.json` 中。

## 结果目录

- `artifacts/results/`：每次运行的原始 JSON、逐类指标和混淆矩阵。
- `artifacts/batch_results/`：Batch Size 消融原始结果。
- `artifacts/tensorboard/`：TensorBoard 日志。
- `reports/`：可提交到仓库的汇总 CSV、Markdown 报告和 PNG 图表。

## 上传到 GitHub

仓库只应提交源代码、配置、测试、文档和轻量报告。`DATA/`、`artifacts/`、权重文件、Python 缓存和 `legacy/` 已被 `.gitignore` 排除。

```bash
git init -b main
git add .
git status
git commit -m "Initial commit: image classification benchmark"
git remote add origin <your-repository-url>
git push -u origin main
```

在公开仓库前，请确认所选代码许可证，并核对 CASIA-HWDB1.1 等数据集的原始使用条件。

