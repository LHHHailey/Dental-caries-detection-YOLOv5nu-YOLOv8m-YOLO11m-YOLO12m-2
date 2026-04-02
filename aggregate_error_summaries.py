"""
Read analysis/<experiment>/summary.json for each matrix experiment and print
a LaTeX longtable fragment (or JSON) for the report.

Usage (from project root):
  python aggregate_error_summaries.py --latex
  python aggregate_error_summaries.py --json-out analysis/_aggregate_error.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matrix_config import all_experiment_names


def load_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def row_latex(name: str, s: dict) -> str:
    pc = s.get("per_class") or {}
    order = ["Caries", "Cavity", "Crack", "Tooth"]
    esc = name.replace("_", r"\_")
    parts = [f"\\texttt{{{esc}}}"]
    for cname in order:
        x = pc.get(cname) or {}
        p = float(x.get("precision", 0.0))
        r = float(x.get("recall", 0.0))
        parts.append(f"{p:.3f}")
        parts.append(f"{r:.3f}")
    sz = s.get("size_stats") or {}
    sm = sz.get("small") or {}
    parts.append(str(int(sm.get("fn", 0))))
    parts.append(str(int(s.get("total_pred_boxes", 0))))
    return " & ".join(parts) + r" \\"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-root", default="analysis", type=Path)
    ap.add_argument("--latex", action="store_true", help="print LaTeX body rows to stdout")
    ap.add_argument("--latex-out", type=Path, default=None, help="write LaTeX body rows for \\input{...} in cfg.tex")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    root = args.analysis_root.resolve()
    names = all_experiment_names()
    rows_out: list[dict] = []
    latex_lines: list[str] = []

    for name in names:
        p = root / name / "summary.json"
        s = load_summary(p)
        if s is None:
            rows_out.append({"experiment": name, "missing": True})
            esc = name.replace("_", r"\_")
            latex_lines.append(
                f"\\texttt{{{esc}}} & \\multicolumn{{10}}{{c}}{{\\textit{{run \\texttt{{error\\_analysis.py}} or Stage E with \\texttt{{--all}}}}}} \\\\"
            )
            continue
        pc = s.get("per_class") or {}
        order = ["Caries", "Cavity", "Crack", "Tooth"]
        flat: dict = {"experiment": name, "total_pred_boxes": s.get("total_pred_boxes")}
        for cname in order:
            x = pc.get(cname) or {}
            flat[f"{cname}_P"] = x.get("precision")
            flat[f"{cname}_R"] = x.get("recall")
        sm = (s.get("size_stats") or {}).get("small") or {}
        flat["small_fn"] = sm.get("fn")
        rows_out.append(flat)
        latex_lines.append(row_latex(name, s))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows_out, indent=2), encoding="utf-8")
        print(f"Wrote {args.json_out}")

    body = "\n".join(latex_lines)
    if args.latex:
        print(body)

    if args.latex_out:
        args.latex_out.parent.mkdir(parents=True, exist_ok=True)
        args.latex_out.write_text(body + "\n", encoding="utf-8")
        print(f"Wrote {args.latex_out}")

    missing = sum(1 for r in rows_out if r.get("missing"))
    if missing:
        print(f"WARN: {missing} experiment(s) missing analysis/*/summary.json", file=__import__("sys").stderr)
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
