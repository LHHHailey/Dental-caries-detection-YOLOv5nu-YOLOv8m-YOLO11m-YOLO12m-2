"""
Run 4-model x 3-config training matrix.

Examples:
  python run_matrix_train.py --mode smoke --device 0
  python run_matrix_train.py --mode full --device 0 --epochs 100
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from pathlib import Path

from matrix_config import CONFIGS, MODELS, experiment_name


def build_common(args: argparse.Namespace) -> dict:
    workers = args.workers
    if workers is None:
        # Windows + launch from script file is fine; keep conservative default.
        workers = 0
    return {
        "data": str(Path(args.data).resolve()),
        "epochs": args.epochs,
        "device": args.device,
        "project": str(Path(args.project).resolve()),
        "optimizer": "SGD",
        "lr0": args.lr0,
        "lrf": args.lrf,
        "cos_lr": True,
        "momentum": 0.937,
        "weight_decay": 5e-4,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "mosaic": 1.0,
        "fliplr": 0.5,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "close_mosaic": 10,
        "patience": 0,
        "workers": workers,
        "val": True,
        "plots": args.plots,
        "save": True,
        "exist_ok": True,
        "verbose": True,
    }


def run_one(weights: str, params: dict, log_dir: Path) -> dict:
    from ultralytics import YOLO

    name = params["name"]
    row = {
        "name": name,
        "weights": weights,
        "status": "unknown",
        "seconds": None,
        "best": None,
        "save_dir": None,
        "error": None,
    }
    t0 = time.perf_counter()
    model = None
    try:
        model = YOLO(weights)
        model.train(**params)
        row["status"] = "ok"
        save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
        if save_dir:
            save_dir = Path(save_dir)
            row["save_dir"] = str(save_dir.resolve())
            best = save_dir / "weights" / "best.pt"
            if best.is_file():
                row["best"] = str(best.resolve())
    except Exception as exc:  # pragma: no cover
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc()
    finally:
        # Prevent cascading CUDA OOM across sequential runs in one process.
        try:
            import torch

            if model is not None:
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass

    row["seconds"] = round(time.perf_counter() - t0, 2)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{name}.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Train matrix experiments (4 models x 3 configs).")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--data", default="yolo_dataset/data.yaml")
    parser.add_argument("--project", default=None, help="Default: runs/matrix_smoke or runs/matrix_full")
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=None, help="Default: smoke=2, full=100")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset, e.g. --models yolov8m.pt yolo11m.pt",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Optional subset, e.g. --configs cfg1_baseline cfg2_smallobj_bal",
    )
    args = parser.parse_args()

    if args.project is None:
        args.project = "runs/matrix_smoke" if args.mode == "smoke" else "runs/matrix_full"
    if args.epochs is None:
        args.epochs = 2 if args.mode == "smoke" else 100

    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"ERROR: data yaml not found: {data_path.resolve()}")
        return 2

    models = args.models if args.models else MODELS
    configs = args.configs if args.configs else list(CONFIGS.keys())

    unknown_cfg = [c for c in configs if c not in CONFIGS]
    if unknown_cfg:
        print(f"ERROR: unknown configs: {unknown_cfg}")
        print(f"Allowed: {list(CONFIGS.keys())}")
        return 2

    common = build_common(args)
    project = Path(args.project).resolve()
    log_dir = project / "_matrix_logs"
    summary = []

    print(
        f"mode={args.mode} epochs={args.epochs} device={args.device} "
        f"project={project} models={models} configs={configs}"
    )

    for cfg_name in configs:
        for weights in models:
            exp_name = experiment_name(cfg_name, weights)
            params = {**common, **CONFIGS[cfg_name], "name": exp_name}
            print(f"\n>>> training {exp_name}")
            row = run_one(weights, params, log_dir)
            summary.append(row)
            print(json.dumps({"name": row["name"], "status": row["status"], "best": row["best"]}, ensure_ascii=False))

    out = log_dir / f"summary_{args.mode}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote: {out}")
    failed = [x for x in summary if x["status"] != "ok"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
