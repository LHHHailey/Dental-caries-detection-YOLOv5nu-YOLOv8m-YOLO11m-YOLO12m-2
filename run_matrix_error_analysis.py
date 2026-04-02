"""
Run error analysis automatically.

Modes:
  --all          Every experiment in summary_matrix_test.json with status "ok"
                 (full 4x3 matrix → 12 folders under analysis/<exp>/).
  (default)      Best row by --metric, then cfg1_baseline_<same model> if it
                 differs from best (legacy shortcut; skips cfg2/cfg3 when best is cfg1).

Examples:
  python run_matrix_error_analysis.py --summary runs/matrix_full_test/_logs/summary_matrix_test.json --device 0 --all
  python run_matrix_error_analysis.py --summary ... --device 0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_model_from_exp(exp_name: str) -> str:
    # exp name format: cfgX_xxx_<modeltag>
    return exp_name.split("_")[-1]


def baseline_for_model(model_tag: str) -> str:
    return f"cfg1_baseline_{model_tag}"


def pick_best(rows: list[dict], metric: str) -> dict:
    valid = [r for r in rows if r.get("status") == "ok" and isinstance(r.get("metrics"), dict)]
    if not valid:
        raise RuntimeError("No successful rows found in summary.")
    return max(valid, key=lambda r: float(r["metrics"].get(metric, -1.0)))


def find_row(rows: list[dict], name: str) -> dict | None:
    for r in rows:
        if r.get("name") == name:
            return r
    return None


def run_error_analysis(weights: Path, data: Path, device: str, output: Path, max_cases: int) -> None:
    cmd = [
        sys.executable,
        "error_analysis.py",
        "--weights",
        str(weights),
        "--data",
        str(data),
        "--device",
        device,
        "--output",
        str(output),
        "--max-cases",
        str(max_cases),
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run matrix error analysis (all 12 or best+control).")
    parser.add_argument("--summary", default="runs/matrix_full_test/_logs/summary_matrix_test.json")
    parser.add_argument("--data", default="yolo_dataset/data.yaml")
    parser.add_argument("--device", default="0")
    parser.add_argument("--metric", default="map50", choices=["map50", "map", "mp", "mr"])
    parser.add_argument("--output", default="analysis")
    parser.add_argument("--max-cases", type=int, default=20)
    parser.add_argument("--train-project", default="runs/matrix_full")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run error_analysis.py for every experiment with status ok in the summary (12 matrix cells).",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary).resolve()
    if not summary_path.is_file():
        print(f"ERROR: summary not found: {summary_path}")
        return 2

    data_yaml = Path(args.data).resolve()
    if not data_yaml.is_file():
        print(f"ERROR: data yaml not found: {data_yaml}")
        return 2

    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    train_project = Path(args.train_project).resolve()
    out_base = Path(args.output)

    if args.all:
        ok_rows = [r for r in rows if r.get("status") == "ok" and r.get("name")]
        ok_rows.sort(key=lambda r: r["name"])
        if not ok_rows:
            print("ERROR: no rows with status ok in summary")
            return 2
        failed = 0
        for r in ok_rows:
            name = r["name"]
            w = train_project / name / "weights" / "best.pt"
            if not w.is_file():
                print(f"WARN: skip {name}, missing weights: {w}")
                failed += 1
                continue
            print(f"Error analysis: {name}")
            try:
                run_error_analysis(w, data_yaml, args.device, out_base, args.max_cases)
            except subprocess.CalledProcessError:
                failed += 1
        return 1 if failed else 0

    best = pick_best(rows, args.metric)
    best_name = best["name"]
    best_tag = parse_model_from_exp(best_name)
    control_name = baseline_for_model(best_tag)
    control = find_row(rows, control_name)

    best_weights = train_project / best_name / "weights" / "best.pt"
    if not best_weights.is_file():
        print(f"ERROR: best weights not found: {best_weights}")
        return 2

    print(f"Best by {args.metric}: {best_name}")
    run_error_analysis(best_weights, data_yaml, args.device, out_base, args.max_cases)

    if control_name != best_name and control and control.get("status") == "ok":
        control_weights = train_project / control_name / "weights" / "best.pt"
        if control_weights.is_file():
            print(f"Control baseline for same model: {control_name}")
            run_error_analysis(control_weights, data_yaml, args.device, out_base, args.max_cases)
        else:
            print(f"WARN: control weights missing: {control_weights}")
    elif control_name == best_name:
        print("Note: best run is already cfg1 baseline for this model; use --all for all 12 analyses.")
    else:
        print(f"WARN: control baseline row not usable: {control_name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
