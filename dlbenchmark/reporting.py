from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_results(results_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result_path in sorted(results_dir.rglob("result.json")):
        try:
            with result_path.open("r", encoding="utf-8") as handle:
                result = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if result.get("status") != "success":
            continue
        config = result["config"]
        evaluation = result["evaluation"]
        rows.append(
            {
                "run_id": result["run_id"],
                "finished_at": result["finished_at"],
                "dataset": config["dataset"],
                "model": config["model"],
                "batch_size": config["batch_size"],
                "epochs": config["epochs"],
                "learning_rate": config["learning_rate"],
                "seed": config["seed"],
                "input_size": config["input_size"],
                "test_accuracy": evaluation["accuracy"],
                "balanced_accuracy": evaluation["balanced_accuracy"],
                "macro_f1": evaluation["macro_f1"],
                "weighted_f1": evaluation["weighted_f1"],
                "loss": evaluation["loss"],
                "parameters": result["model"]["parameters"],
                "model_size_mb": result["model"]["fp32_size_mb"],
                "fit_time_sec": result["training"]["fit_time_sec"],
                "best_epoch": result["training"].get("best_epoch"),
                "best_validation_accuracy": result["training"].get(
                    "best_validation_accuracy"
                ),
                "inference_ms_per_sample": evaluation["inference_ms_per_sample"],
                "train_count": result["dataset"]["train_count"],
                "test_count": result["dataset"]["test_count"],
                "num_classes": result["dataset"]["num_classes"],
                "result_path": result_path.relative_to(results_dir).as_posix(),
            }
        )
    return pd.DataFrame(rows)


def _aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return runs
    runs = runs.copy()
    runs["finished_at_dt"] = pd.to_datetime(runs["finished_at"], errors="coerce")
    latest = (
        runs.sort_values("finished_at_dt")
        .drop_duplicates(
            subset=["dataset", "model", "batch_size", "epochs", "input_size", "seed"],
            keep="last",
        )
    )
    grouped = (
        latest.groupby(
            ["dataset", "model", "batch_size", "epochs", "input_size"],
            as_index=False,
        )
        .agg(
            test_accuracy_mean=("test_accuracy", "mean"),
            test_accuracy_std=("test_accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            weighted_f1_mean=("weighted_f1", "mean"),
            loss_mean=("loss", "mean"),
            learning_rate=("learning_rate", "first"),
            parameters=("parameters", "first"),
            model_size_mb=("model_size_mb", "first"),
            fit_time_sec_mean=("fit_time_sec", "mean"),
            fit_time_sec_std=("fit_time_sec", "std"),
            best_epoch=("best_epoch", "first"),
            best_validation_accuracy=("best_validation_accuracy", "first"),
            inference_ms_per_sample_mean=("inference_ms_per_sample", "mean"),
            train_count=("train_count", "first"),
            test_count=("test_count", "first"),
            num_classes=("num_classes", "first"),
            run_count=("run_id", "count"),
        )
        .fillna({"test_accuracy_std": 0.0, "fit_time_sec_std": 0.0})
    )
    return grouped


def _save_csv(dataframe: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(path, index=False, encoding="utf-8-sig")


def _plot_parameter_tradeoff(dataset_frame: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for row in dataset_frame.itertuples():
        ax.scatter(row.parameters, row.test_accuracy_mean, s=65)
        label = f"{row.model} (bs={row.batch_size})" if dataset_frame["batch_size"].nunique() > 1 else row.model
        ax.annotate(label, (row.parameters, row.test_accuracy_mean), xytext=(5, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Parameter count")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs. model complexity")
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.15, y=0.12)
    fig.tight_layout()
    path = output_dir / "accuracy_vs_parameters.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_time_tradeoff(dataset_frame: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    ordered = dataset_frame.sort_values("fit_time_sec_mean")
    labels = [
        f"{row.model}\nbs={row.batch_size}" if dataset_frame["batch_size"].nunique() > 1 else row.model
        for row in ordered.itertuples()
    ]

    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    ax.bar(labels, ordered["fit_time_sec_mean"])
    ax.set_ylabel("Training time (seconds)")
    ax.set_title("Training time comparison")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    time_path = output_dir / "training_time.png"
    fig.savefig(time_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for row in ordered.itertuples():
        ax.scatter(row.fit_time_sec_mean, row.test_accuracy_mean, s=65)
        ax.annotate(row.model, (row.fit_time_sec_mean, row.test_accuracy_mean), xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("Training time (seconds)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy-time trade-off")
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.12, y=0.10)
    fig.tight_layout()
    tradeoff_path = output_dir / "accuracy_vs_training_time.png"
    fig.savefig(tradeoff_path, dpi=180)
    plt.close(fig)
    return time_path, tradeoff_path


def _plot_learning_curves(
    result_paths: list[Path], dataset_name: str, output_dir: Path
) -> Path | None:
    curves: list[tuple[str, dict[str, Any]]] = []
    for path in result_paths:
        with path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        if result["config"]["dataset"] != dataset_name:
            continue
        label = (
            f"{result['config']['model']} "
            f"(bs={result['config']['batch_size']})"
        )
        curves.append((label, result))
    if not curves:
        return None

    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    for model_name, result in curves:
        history = result["training"]["history"]
        key = "val_accuracy" if "val_accuracy" in history else "accuracy"
        ax.plot(
            np.arange(1, len(history[key]) + 1),
            history[key],
            marker="o",
            linewidth=1.7,
            label=model_name,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title(f"Learning curves on {dataset_name}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "learning_curves.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_batch_size_effects(dataset_frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for model_name, model_frame in dataset_frame.groupby("model"):
        if model_frame["batch_size"].nunique() < 2:
            continue
        ordered = model_frame.sort_values("batch_size")
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
        axes[0].plot(ordered["batch_size"], ordered["test_accuracy_mean"], marker="o")
        axes[0].set(xlabel="Batch size", ylabel="Test accuracy", title="Accuracy")
        axes[1].plot(
            ordered["batch_size"],
            ordered["fit_time_sec_mean"],
            marker="s",
            color="#e67e22",
        )
        axes[1].set(xlabel="Batch size", ylabel="Training time (seconds)", title="Training time")
        for axis in axes:
            axis.grid(True, alpha=0.25)
        fig.suptitle(f"Batch-size effect: {model_name}")
        fig.tight_layout()
        path = output_dir / f"batch_size_effect_{model_name}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths


def _markdown_report(
    aggregate: pd.DataFrame,
    runs: pd.DataFrame,
    output_path: Path,
) -> None:
    model_names = ", ".join(sorted(aggregate["model"].unique())) if not aggregate.empty else "-"
    dataset_names = ", ".join(sorted(aggregate["dataset"].unique())) if not aggregate.empty else "-"
    input_sizes = (
        ", ".join(f"{int(value)}×{int(value)}" for value in sorted(aggregate["input_size"].unique()))
        if "input_size" in aggregate and not aggregate.empty
        else "-"
    )
    lines = [
        "# 图像分类模型基准实验报告",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 实验设置",
        "",
        f"- 输入：{input_sizes} 灰度图像。",
        f"- 模型：{model_names}。",
        f"- 数据集：{dataset_names}。",
        "- 每类训练设置均记录在结果 JSON 中；训练与评估使用固定随机种子。",
        "- 训练时间包含 `model.fit` 与在线数据解码，不包含图表生成。",
        "- 每个模型完成固定 epoch 后，按验证集准确率恢复最佳权重，再使用测试集评估一次。",
        "",
        "## 汇总结果",
        "",
    ]
    if aggregate.empty:
        lines.append("暂无可汇总的成功实验。")
    else:
        lines.extend(
            [
                "| 数据集 | 模型 | Batch | 轮数 | 学习率 | 最佳Epoch | 准确率 | 宏平均 F1 | 参数量 | 训练时间(s) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in aggregate.sort_values(
            ["dataset", "test_accuracy_mean"], ascending=[True, False]
        ).itertuples():
            lines.append(
                f"| {row.dataset} | {row.model} | {row.batch_size} | {row.epochs} | "
                f"{row.learning_rate:.4g} | {int(row.best_epoch)} | "
                f"{row.test_accuracy_mean:.4f} | {row.macro_f1_mean:.4f} | "
                f"{int(row.parameters):,} | {row.fit_time_sec_mean:.1f} |"
            )
        lines.extend(["", "## 自动摘要", ""])
        for dataset_name, frame in aggregate.groupby("dataset"):
            best = frame.loc[frame["test_accuracy_mean"].idxmax()]
            lines.append(
                f"- **{dataset_name}**：最高准确率为 **{best['model']}** 的 "
                f"{best['test_accuracy_mean']:.4f}（batch={int(best['batch_size'])}）。"
            )
        lines.extend(["", "## 可视化结果", ""])
        for dataset_name in sorted(aggregate["dataset"].unique()):
            lines.extend(
                [
                    f"### {dataset_name}",
                    "",
                    f"![参数量与准确率]({dataset_name}/accuracy_vs_parameters.png)",
                    "",
                    f"![训练时间]({dataset_name}/training_time.png)",
                    "",
                    f"![准确率与训练时间权衡]({dataset_name}/accuracy_vs_training_time.png)",
                    "",
                ]
            )
            if (output_path.parent / dataset_name / "learning_curves.png").exists():
                lines.extend(
                    [
                        f"![验证集学习曲线]({dataset_name}/learning_curves.png)",
                        "",
                    ]
                )
            batch_plots = sorted(
                (output_path.parent / dataset_name).glob("batch_size_effect_*.png")
            )
            for batch_plot in batch_plots:
                lines.extend(
                    [
                        f"![Batch Size 消融]({dataset_name}/{batch_plot.name})",
                        "",
                    ]
                )
    lines.extend(
        [
            "",
            "## 可复现说明",
            "",
            f"- 成功实验原始记录：{len(runs)} 条。",
            "- 所有指标均由测试集统一计算；图表数值来自 `artifacts/results/**/result.json`。",
            "- HWDB1 若准确率显著低于 1/类别数，应先检查标签映射、数据划分和清单文件。",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_report(results_dir: Path, output_dir: Path) -> dict[str, Any]:
    runs = _read_results(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_csv(runs, output_dir / "runs.csv")
    aggregate = _aggregate(runs)
    _save_csv(aggregate, output_dir / "summary.csv")
    if runs.empty:
        (output_dir / "report.md").write_text(
            "# 图像分类模型基准实验报告\n\n暂无成功实验结果。\n",
            encoding="utf-8",
        )
        return {"runs": 0, "output_dir": str(output_dir), "plots": []}

    plots: list[str] = []
    for dataset_name, dataset_frame in aggregate.groupby("dataset"):
        dataset_dir = output_dir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        plots.append(str(_plot_parameter_tradeoff(dataset_frame, dataset_dir)))
        time_path, tradeoff_path = _plot_time_tradeoff(dataset_frame, dataset_dir)
        plots.extend([str(time_path), str(tradeoff_path)])
        if len(dataset_frame) > 1:
            latest_runs = (
                runs.assign(
                    finished_at_dt=pd.to_datetime(
                        runs["finished_at"], errors="coerce"
                    )
                )
                .sort_values("finished_at_dt")
                .drop_duplicates(
                    subset=["dataset", "model", "batch_size", "epochs", "seed"],
                    keep="last",
                )
            )
            latest_paths = [
                Path(path) if Path(path).is_absolute() else results_dir / path
                for path in latest_runs["result_path"].tolist()
            ]
            curve = _plot_learning_curves(latest_paths, dataset_name, dataset_dir)
            if curve:
                plots.append(str(curve))
        plots.extend(str(path) for path in _plot_batch_size_effects(dataset_frame, dataset_dir))

    _markdown_report(aggregate, runs, output_dir / "report.md")
    return {
        "runs": int(len(runs)),
        "latest_configurations": int(len(aggregate)),
        "output_dir": str(output_dir),
        "plots": plots,
    }

