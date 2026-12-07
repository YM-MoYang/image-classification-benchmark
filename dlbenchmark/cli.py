from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dlbenchmark.config import load_config
from dlbenchmark.constants import DATASET_NAMES, MODEL_NAMES
from dlbenchmark.runtime import configure_runtime, data_readiness, environment_summary


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _csv_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _apply_common_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = json.loads(json.dumps(config))
    runtime_keys = ["device", "mixed_precision", "deterministic", "verbose_tensorflow"]
    training_keys = [
        "epochs",
        "batch_size",
        "learning_rate",
        "validation_split",
        "input_size",
        "seed",
        "cache",
        "save_model",
        "max_train_samples",
        "max_test_samples",
    ]
    for key in runtime_keys:
        value = getattr(args, key, None)
        if value is not None:
            config["runtime"][key] = value
    for key in training_keys:
        value = getattr(args, key, None)
        if value is not None:
            config["training"][key] = value
    if getattr(args, "learning_rate", None) is not None:
        config["training"].pop("learning_rate_overrides", None)
    return config


def _configure(config: dict[str, Any], seed: int) -> dict[str, Any]:
    runtime_config = config["runtime"]
    return configure_runtime(
        device=runtime_config["device"],
        mixed_precision=runtime_config["mixed_precision"],
        deterministic=runtime_config["deterministic"],
        seed=seed,
        verbose_tensorflow=runtime_config["verbose_tensorflow"],
    )


def _print_runtime(runtime_info: dict[str, Any]) -> None:
    print(environment_summary(runtime_info))


def _run_single(
    config: dict[str, Any],
    runtime_info: dict[str, Any],
    model_name: str,
    dataset_name: str,
) -> dict[str, Any]:
    from dlbenchmark.experiment import run_experiment

    training = dict(config["training"])
    learning_rate_overrides = training.pop("learning_rate_overrides", {}) or {}
    experiment_config = {
        **training,
        **config["paths"],
        "device": config["runtime"]["device"],
        "mixed_precision": config["runtime"]["mixed_precision"],
    }
    experiment_config["learning_rate"] = float(
        learning_rate_overrides.get(
            model_name, training["learning_rate"]
        )
    )
    print(f"\n开始实验: dataset={dataset_name}, model={model_name}")
    result = run_experiment(
        experiment_config,
        PROJECT_ROOT,
        runtime_info,
        model_name,
        dataset_name,
    )
    print(
        f"完成: accuracy={result['evaluation']['accuracy']:.4f}, "
        f"macro_f1={result['evaluation']['macro_f1']:.4f}, "
        f"fit={result['training']['fit_time_sec']:.1f}s"
    )
    return result


def _generate_report(config: dict[str, Any], output_dir: Path | None = None) -> dict[str, Any]:
    from dlbenchmark.config import resolve_path
    from dlbenchmark.reporting import build_report

    results_dir = resolve_path(config["paths"]["results_dir"], PROJECT_ROOT)
    reports_dir = output_dir or resolve_path(config["paths"]["reports_dir"], PROJECT_ROOT)
    report = build_report(results_dir, reports_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def _handle_doctor(args: argparse.Namespace) -> int:
    config = _apply_common_overrides(load_config(args.config), args)
    runtime_info = _configure(config, config["training"]["seed"])
    readiness = data_readiness(config, PROJECT_ROOT)
    print(environment_summary(runtime_info))
    print("\n数据状态:")
    print(json.dumps(readiness, ensure_ascii=False, indent=2))
    return 0


def _handle_smoke(args: argparse.Namespace) -> int:
    config = _apply_common_overrides(load_config(args.config), args)
    config["training"].update(
        {
            "epochs": 1,
            "batch_size": 256,
            "max_train_samples": 4096,
            "max_test_samples": 1024,
            "save_model": False,
        }
    )
    config["paths"].update(
        {
            "results_dir": str(PROJECT_ROOT / "artifacts" / "smoke_results"),
            "reports_dir": str(PROJECT_ROOT / "reports" / "smoke"),
            "tensorboard_dir": str(PROJECT_ROOT / "artifacts" / "smoke_tensorboard"),
        }
    )
    runtime_info = _configure(config, config["training"]["seed"])
    _print_runtime(runtime_info)
    _run_single(config, runtime_info, "mlp", "mnist")
    return 0 if _generate_report(config)["runs"] else 1


def _handle_train(args: argparse.Namespace) -> int:
    config = _apply_common_overrides(load_config(args.config), args)
    runtime_info = _configure(config, config["training"]["seed"])
    _print_runtime(runtime_info)
    _run_single(config, runtime_info, args.model, args.dataset)
    _generate_report(config)
    return 0


def _handle_matrix(args: argparse.Namespace) -> int:
    config = _apply_common_overrides(load_config(args.config), args)
    models = _csv_values(args.models) if args.models else config["models"]
    datasets = _csv_values(args.datasets) if args.datasets else config["datasets"]
    seeds = (
        [int(value) for value in _csv_values(args.seeds)]
        if args.seeds
        else [config["training"]["seed"]]
    )
    invalid_models = sorted(set(models) - set(MODEL_NAMES))
    if invalid_models:
        raise ValueError(f"未知模型: {invalid_models}")
    runtime_info = _configure(config, seeds[0])
    _print_runtime(runtime_info)

    failures: list[str] = []
    for seed in seeds:
        config["training"]["seed"] = seed
        for dataset_name in datasets:
            for model_name in models:
                try:
                    _run_single(config, runtime_info, model_name, dataset_name)
                except Exception as exc:
                    failures.append(f"{dataset_name}/{model_name}/seed={seed}: {exc}")
                    print(
                        f"实验失败: {dataset_name}/{model_name}/seed={seed}: {exc}",
                        file=sys.stderr,
                    )
    _generate_report(config)
    if failures:
        print("\n失败实验:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1
    return 0


def _handle_batch_size(args: argparse.Namespace) -> int:
    config = _apply_common_overrides(load_config(args.config), args)
    sizes = [int(value) for value in _csv_values(args.batch_sizes)]
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("--batch-sizes 必须是正整数列表")
    seeds = (
        [int(value) for value in _csv_values(args.seeds)]
        if args.seeds
        else [config["training"]["seed"]]
    )
    runtime_info = _configure(config, seeds[0])
    _print_runtime(runtime_info)
    failures: list[str] = []
    for seed in seeds:
        config["training"]["seed"] = seed
        for batch_size in sizes:
            config["training"]["batch_size"] = batch_size
            try:
                _run_single(config, runtime_info, args.model, args.dataset)
            except Exception as exc:
                failures.append(f"batch={batch_size}/seed={seed}: {exc}")
                print(f"实验失败: batch={batch_size}/seed={seed}: {exc}", file=sys.stderr)
    _generate_report(config)
    return 1 if failures else 0


def _handle_report(args: argparse.Namespace) -> int:
    config = _apply_common_overrides(load_config(args.config), args)
    output = Path(args.output_dir) if args.output_dir else None
    _generate_report(config, output)
    return 0


def _handle_convert_hwdb1(args: argparse.Namespace) -> int:
    from dlbenchmark.gnt import convert_hwdb1

    stats = convert_hwdb1(
        train_sources=[Path(value) for value in args.train_gnt],
        test_sources=[Path(value) for value in args.test_gnt],
        output_root=Path(args.output_dir),
        class_offset=args.class_offset,
        max_classes=args.max_classes,
        max_train_per_class=args.max_train_per_class,
        max_test_per_class=args.max_test_per_class,
    )
    print(json.dumps(stats.__dict__, ensure_ascii=False, indent=2))
    return 0


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", dest="batch_size", type=int)
    parser.add_argument("--learning-rate", dest="learning_rate", type=float)
    parser.add_argument("--validation-split", dest="validation_split", type=float)
    parser.add_argument("--input-size", dest="input_size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-train-samples", dest="max_train_samples", type=int)
    parser.add_argument("--max-test-samples", dest="max_test_samples", type=int)
    parser.add_argument("--save-model", dest="save_model", action="store_true", default=None)
    parser.add_argument("--no-save-model", dest="save_model", action="store_false")
    parser.add_argument("--cache", dest="cache", action="store_true", default=None)
    parser.add_argument("--no-cache", dest="cache", action="store_false")


def _add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--mixed-precision", dest="mixed_precision", action="store_true", default=None)
    parser.add_argument("--no-mixed-precision", dest="mixed_precision", action="store_false")
    parser.add_argument("--deterministic", dest="deterministic", action="store_true", default=None)
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible image-classification benchmark"
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="YAML configuration path",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="Check runtime and dataset readiness")
    _add_training_arguments(doctor)
    _add_runtime_arguments(doctor)
    doctor.set_defaults(handler=_handle_doctor)

    smoke = subparsers.add_parser("smoke", help="Run a fast end-to-end MNIST smoke test")
    _add_training_arguments(smoke)
    _add_runtime_arguments(smoke)
    smoke.set_defaults(handler=_handle_smoke)

    train = subparsers.add_parser("train", help="Train one model/dataset pair")
    train.add_argument("--model", required=True, choices=MODEL_NAMES)
    train.add_argument("--dataset", required=True, choices=DATASET_NAMES)
    _add_training_arguments(train)
    _add_runtime_arguments(train)
    train.set_defaults(handler=_handle_train)

    matrix = subparsers.add_parser("matrix", help="Run a model x dataset experiment matrix")
    matrix.add_argument("--models", help="Comma-separated models; defaults to config")
    matrix.add_argument("--datasets", help="Comma-separated datasets; defaults to config")
    matrix.add_argument("--seeds", help="Comma-separated random seeds, e.g. 42,43,44")
    _add_training_arguments(matrix)
    _add_runtime_arguments(matrix)
    matrix.set_defaults(handler=_handle_matrix)

    batch_size = subparsers.add_parser("batch-size", help="Run a batch-size ablation")
    batch_size.add_argument("--model", required=True, choices=MODEL_NAMES)
    batch_size.add_argument(
        "--dataset", required=True, choices=DATASET_NAMES
    )
    batch_size.add_argument("--batch-sizes", default="16,32,64,128")
    batch_size.add_argument("--seeds", help="Comma-separated random seeds")
    _add_training_arguments(batch_size)
    _add_runtime_arguments(batch_size)
    batch_size.set_defaults(handler=_handle_batch_size)

    report = subparsers.add_parser("report", help="Regenerate CSV tables and charts")
    report.add_argument("--output-dir")
    _add_training_arguments(report)
    _add_runtime_arguments(report)
    report.set_defaults(handler=_handle_report)

    convert = subparsers.add_parser(
        "convert-hwdb1", help="Convert CASIA-HWDB1 GNT files with one shared label map"
    )
    convert.add_argument("--train-gnt", nargs="+", required=True)
    convert.add_argument("--test-gnt", nargs="+", required=True)
    convert.add_argument("--output-dir", required=True)
    convert.add_argument("--class-offset", type=int, default=0)
    convert.add_argument("--max-classes", type=int, default=0)
    convert.add_argument("--max-train-per-class", type=int, default=0)
    convert.add_argument("--max-test-per-class", type=int, default=0)
    convert.set_defaults(handler=_handle_convert_hwdb1)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1

