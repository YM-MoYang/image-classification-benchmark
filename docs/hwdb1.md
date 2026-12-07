# CASIA-HWDB1.1

## 数据来源

CASIA-HWDB1.1 由中国科学院自动化研究所模式识别国家重点实验室发布：

<https://nlpr.ia.ac.cn/databases/handwriting/Download.html>

本项目使用以下官方文件：

| 文件 | 大小 | GNT 数量 |
|---|---:|---:|
| `Gnt1.1TrainPart1.zip` | 919,543,940 bytes | 120 |
| `Gnt1.1TrainPart2.zip` | 966,309,492 bytes | 120 |
| `Gnt1.1Test.zip` | 479,659,120 bytes | 60 |

HWDB1.1 包含 300 位书写者，训练集和测试集书写者不重叠，字符集合覆盖 3,755 类。

## 本地目录

数据目录不提交到 Git：

```text
DATA/HWDB1/
├─ raw/
│  ├─ Gnt1.1TrainPart1/
│  ├─ Gnt1.1TrainPart2/
│  ├─ Gnt1.1Test/
│  ├─ Gnt1.1TrainPart1.zip
│  ├─ Gnt1.1TrainPart2.zip
│  ├─ Gnt1.1Test.zip
│  └─ SHA256SUMS.txt
├─ images/
├─ train.tsv
├─ test.tsv
├─ labels.json
└─ conversion_stats.json
```

## 转换

HWDB1.1 前 167 类主要包含符号、数字和拉丁/希腊字符。本项目从第 168 类开始抽取 100 个汉字，每类最多 80 个训练样本和 20 个测试样本：

```bash
python main.py convert-hwdb1 \
  --train-gnt DATA/HWDB1/raw/Gnt1.1TrainPart1 DATA/HWDB1/raw/Gnt1.1TrainPart2 \
  --test-gnt DATA/HWDB1/raw/Gnt1.1Test \
  --output-dir DATA/HWDB1 \
  --class-offset 167 \
  --max-classes 100 \
  --max-train-per-class 80 \
  --max-test-per-class 20
```

转换结果：

- 训练样本：8,000
- 测试样本：2,000
- 类别数：100
- 每类训练/测试：80/20

训练集和测试集使用同一标签映射；测试集中的未知字符会被跳过并记录在 `conversion_stats.json`。

## 训练

```bash
python main.py --config configs/hwdb1.yaml matrix
```

`configs/hwdb1.yaml` 为 AlexNet 单独配置 `0.0001` 学习率，其他模型使用 `0.001`。

## 预处理

原始 GNT 图像为白底黑字。数据加载阶段统一反色为黑底白字，再缩放至 `64×64×1`。未反色时，高亮度背景会导致 ReLU 模型训练失衡。

## 使用限制

原始数据和转换图像的再分发可能受数据库许可限制。引用或公开发布结果前，请核对官方使用条件。

