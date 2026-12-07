# Report Snapshot

该目录保存从原始实验 JSON 生成的汇总结果，便于直接查看，不包含数据或模型权重。

- `report.md`：主实验 Markdown 报告。
- `summary.csv`：每个数据集/模型配置的汇总指标。
- `runs.csv`：参与报告的有效运行记录；路径均为项目相对路径。
- `mnist/`、`fashion_mnist/`、`hwdb1/`：各数据集的图表。
- `batch_size/`：Batch Size 消融报告。

重新生成：

```bash
python main.py --config configs/full.yaml report
```

