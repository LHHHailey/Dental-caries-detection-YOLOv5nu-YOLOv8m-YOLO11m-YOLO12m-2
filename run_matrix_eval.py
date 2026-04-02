"""
Evaluate matrix experiments on TEST split with unified settings.

Examples:
  python run_matrix_eval.py --train-project runs/matrix_full --eval-project runs/matrix_full_test --device 0
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from matrix_config import CONFIGS, MODELS, experiment_name


def metrics_to_dict(box_metrics) -> dict:
    out: dict = {}
    if box_metrics is None:
        return out
    for attr in ("map50", "map", "mp", "mr", "maps"):
        if hasattr(box_metrics, attr):
            value = getattr(box_metrics, attr)
            try:
                if hasattr(value, "tolist"):
                    value = value.tolist()
                out[attr] = float(value) if isinstance(value, (int, float)) else value
            except (TypeError, ValueError):
                out[attr] = str(value)
    return out


def evaluate_one(
    name: str,
    weights: Path,
    data_yaml: Path,
    eval_project: Path,
    device: str,
    batch: int,
    imgsz: int,
    plots: bool,
    log_dir: Path,
) -> dict:
    from ultralytics import YOLO

    row = {
        "name": name,
        "weights": str(weights.resolve()),
        "status": "unknown",
        "split": "test",
        "metrics": None,
        "save_dir": None,
        "seconds": None,
        "error": None,
    }
    if not weights.is_file():
        row["status"] = "skipped"
        row["error"] = "weights not found"
        return row

    t0 = time.perf_counter()
    try:
        model = YOLO(str(weights))
        result = model.val(
            data=str(data_yaml.resolve()),
            split="test",
            imgsz=imgsz,
            batch=batch,
            device=device,
            plots=plots,
            project=str(eval_project.resolve()),
            name=name,
            exist_ok=True,
        )
        row["status"] = "ok"
        row["metrics"] = metrics_to_dict(getattr(result, "box", None))
        save_dir = getattr(result, "save_dir", None)
        row["save_dir"] = str(Path(save_dir).resolve()) if save_dir else None
    except Exception as exc:  # pragma: no cover
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc()

    row["seconds"] = round(time.perf_counter() - t0, 2)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{name}_test.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate full matrix on TEST split.")
    parser.add_argument("--data", default="yolo_dataset/data.yaml")
    parser.add_argument("--train-project", default="runs/matrix_full")
    parser.add_argument("--eval-project", default="runs/matrix_full_test")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--configs", nargs="*", default=None)
    args = parser.parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        print(f"ERROR: data yaml not found: {data_yaml.resolve()}")
        return 2

    models = args.models if args.models else MODELS
    configs = args.configs if args.configs else list(CONFIGS.keys())
    unknown_cfg = [c for c in configs if c not in CONFIGS]
    if unknown_cfg:
        print(f"ERROR: unknown configs: {unknown_cfg}")
        return 2

    train_project = Path(args.train_project).resolve()
    eval_project = Path(args.eval_project).resolve()
    log_dir = eval_project / "_logs"

    experiments = [experiment_name(cfg, model) for cfg in configs for model in models]
    summary = []
    for exp in experiments:
        weights = train_project / exp / "weights" / "best.pt"
        print(f"\n>>> eval {exp}")
        row = evaluate_one(
            name=exp,
            weights=weights,
            data_yaml=data_yaml,
            eval_project=eval_project,
            device=args.device,
            batch=args.batch,
            imgsz=args.imgsz,
            plots=not args.no_plots,
            log_dir=log_dir,
        )
        summary.append(row)
        print(json.dumps({"name": row["name"], "status": row["status"], "metrics": row["metrics"]}, ensure_ascii=False))

    out = log_dir / "summary_matrix_test.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote: {out}")
    failed = [r for r in summary if r["status"] not in ("ok", "skipped")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
