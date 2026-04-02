"""
Error analysis for YOLO detection on test split.

Outputs:
  - analysis/<run_name>/summary.json
  - analysis/<run_name>/hard_cases/fp_*.jpg
  - analysis/<run_name>/hard_cases/fn_*.jpg

Example:
  python error_analysis.py --weights runs/upgrade/smallobj_a/weights/best.pt --device 0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw


@dataclass
class Box:
    cls: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        w = max(0.0, self.x2 - self.x1)
        h = max(0.0, self.y2 - self.y1)
        return w * h


def load_data_yaml(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    parsed: dict[str, str] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        parsed[key.strip()] = value.strip()
    names_raw = parsed.get("names", "[]")
    try:
        names = json.loads(names_raw.replace("'", '"'))
    except json.JSONDecodeError:
        names = []
    return {"train": parsed.get("train"), "val": parsed.get("val"), "test": parsed.get("test"), "names": names}


def resolve_test_dirs(data_yaml: Path) -> tuple[Path, Path]:
    cfg = load_data_yaml(data_yaml)
    test_ref = cfg.get("test")
    if not test_ref:
        raise FileNotFoundError("No 'test:' entry in data.yaml")
    # Existing project uses "test: ../test/images" relative to yolo_dataset/data.yaml
    test_images = (data_yaml.parent / test_ref).resolve()
    if not test_images.is_dir():
        # fallback to common local path
        fallback = data_yaml.parent / "test" / "images"
        test_images = fallback.resolve()
    if not test_images.is_dir():
        raise FileNotFoundError(f"Test images directory not found: {test_images}")
    test_labels = test_images.parent / "labels"
    if not test_labels.is_dir():
        raise FileNotFoundError(f"Test labels directory not found: {test_labels}")
    return test_images, test_labels


def iou(a: Box, b: Box) -> float:
    xx1 = max(a.x1, b.x1)
    yy1 = max(a.y1, b.y1)
    xx2 = min(a.x2, b.x2)
    yy2 = min(a.y2, b.y2)
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def yolo_label_to_box(line: str, img_w: int, img_h: int) -> Box:
    parts = line.strip().split()
    cls = int(float(parts[0]))
    xc, yc, w, h = map(float, parts[1:5])
    bw = w * img_w
    bh = h * img_h
    x1 = (xc * img_w) - bw / 2
    y1 = (yc * img_h) - bh / 2
    x2 = x1 + bw
    y2 = y1 + bh
    return Box(cls=cls, conf=1.0, x1=x1, y1=y1, x2=x2, y2=y2)


def parse_gt(label_file: Path, img_w: int, img_h: int) -> list[Box]:
    if not label_file.is_file():
        return []
    lines = [x for x in label_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [yolo_label_to_box(line, img_w, img_h) for line in lines]


def collect_predictions(model, image_path: Path, conf_thres: float, device: str) -> list[Box]:
    result = model.predict(str(image_path), conf=conf_thres, device=device, verbose=False)[0]
    preds: list[Box] = []
    if result.boxes is None:
        return preds
    for box in result.boxes:
        xyxy = box.xyxy[0].tolist()
        cls = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        preds.append(Box(cls=cls, conf=conf, x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3]))
    return preds


def match_boxes(gt: list[Box], pred: list[Box], iou_thres: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    # Greedy matching by prediction confidence for same-class pairs.
    pred_indices = sorted(range(len(pred)), key=lambda i: pred[i].conf, reverse=True)
    used_gt = set()
    used_pred = set()
    matches: list[tuple[int, int]] = []
    for pi in pred_indices:
        best_gt = -1
        best_iou = 0.0
        for gi, g in enumerate(gt):
            if gi in used_gt:
                continue
            if g.cls != pred[pi].cls:
                continue
            v = iou(g, pred[pi])
            if v >= iou_thres and v > best_iou:
                best_iou = v
                best_gt = gi
        if best_gt >= 0:
            used_gt.add(best_gt)
            used_pred.add(pi)
            matches.append((best_gt, pi))
    fn = [i for i in range(len(gt)) if i not in used_gt]
    fp = [i for i in range(len(pred)) if i not in used_pred]
    return matches, fn, fp


def size_bucket(area_ratio: float) -> str:
    if area_ratio < 0.01:
        return "small"
    if area_ratio < 0.05:
        return "medium"
    return "large"


def draw_cases(
    image_path: Path,
    gt: list[Box],
    pred: list[Box],
    fn_ids: Iterable[int],
    fp_ids: Iterable[int],
    out_path: Path,
) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    # GT missed -> red
    for gi in fn_ids:
        b = gt[gi]
        draw.rectangle((b.x1, b.y1, b.x2, b.y2), outline=(220, 20, 60), width=3)
        draw.text((b.x1, max(0, b.y1 - 12)), f"FN cls={b.cls}", fill=(220, 20, 60))
    # False positives -> yellow
    for pi in fp_ids:
        b = pred[pi]
        draw.rectangle((b.x1, b.y1, b.x2, b.y2), outline=(255, 191, 0), width=3)
        draw.text((b.x1, max(0, b.y1 - 12)), f"FP cls={b.cls} c={b.conf:.2f}", fill=(255, 191, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute per-class and hard-case error analysis.")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--data", default="yolo_dataset/data.yaml")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-cases", type=int, default=20)
    parser.add_argument("--output", default="analysis")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = Path(args.weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")

    data_yaml = Path(args.data).resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    cfg = load_data_yaml(data_yaml)
    names = cfg.get("names") or []
    if not names:
        names = ["class_0", "class_1", "class_2", "class_3"]
    num_classes = len(names)

    test_images, test_labels = resolve_test_dirs(data_yaml)
    image_files = sorted(test_images.glob("*.jpg"))
    model = YOLO(str(weights))

    per_class = {i: {"tp": 0, "fp": 0, "fn": 0} for i in range(num_classes)}
    size_stats = {
        "small": {"tp": 0, "fp": 0, "fn": 0},
        "medium": {"tp": 0, "fp": 0, "fn": 0},
        "large": {"tp": 0, "fp": 0, "fn": 0},
    }

    fp_cases = []
    fn_cases = []
    total_gt = 0
    total_pred = 0

    for image_path in image_files:
        img = Image.open(image_path)
        w, h = img.size
        label_file = test_labels / f"{image_path.stem}.txt"
        gt = parse_gt(label_file, w, h)
        pred = collect_predictions(model, image_path, args.conf, args.device)
        total_gt += len(gt)
        total_pred += len(pred)

        matches, fn_ids, fp_ids = match_boxes(gt, pred, args.iou)

        for gi, pi in matches:
            g = gt[gi]
            per_class[g.cls]["tp"] += 1
            ratio = g.area / float(w * h)
            size_stats[size_bucket(ratio)]["tp"] += 1
        for gi in fn_ids:
            g = gt[gi]
            per_class[g.cls]["fn"] += 1
            ratio = g.area / float(w * h)
            size_stats[size_bucket(ratio)]["fn"] += 1
        for pi in fp_ids:
            p = pred[pi]
            if p.cls < num_classes:
                per_class[p.cls]["fp"] += 1
            ratio = p.area / float(w * h)
            size_stats[size_bucket(ratio)]["fp"] += 1

        if fn_ids:
            fn_cases.append(
                {
                    "image": str(image_path),
                    "fn_count": len(fn_ids),
                    "fp_count": len(fp_ids),
                    "score": len(fn_ids) * 2 + len(fp_ids),
                    "fn_ids": fn_ids,
                    "fp_ids": fp_ids,
                }
            )
        if fp_ids:
            fp_cases.append(
                {
                    "image": str(image_path),
                    "fp_count": len(fp_ids),
                    "fn_count": len(fn_ids),
                    "score": len(fp_ids) * 2 + len(fn_ids),
                    "fn_ids": fn_ids,
                    "fp_ids": fp_ids,
                }
            )

    # Compute precision/recall per class
    per_class_named = {}
    for i in range(num_classes):
        tp = per_class[i]["tp"]
        fp = per_class[i]["fp"]
        fn = per_class[i]["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class_named[names[i]] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }

    run_name = weights.parent.parent.name
    out_dir = Path(args.output).resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    hard_cases = out_dir / "hard_cases"
    hard_cases.mkdir(parents=True, exist_ok=True)

    # Save top hard cases with overlays
    fn_cases = sorted(fn_cases, key=lambda x: x["score"], reverse=True)[: args.max_cases]
    fp_cases = sorted(fp_cases, key=lambda x: x["score"], reverse=True)[: args.max_cases]

    # Need quick lookup of parsed boxes for drawing.
    for idx, case in enumerate(fn_cases):
        p = Path(case["image"])
        img = Image.open(p)
        w, h = img.size
        gt = parse_gt(test_labels / f"{p.stem}.txt", w, h)
        pred = collect_predictions(model, p, args.conf, args.device)
        draw_cases(p, gt, pred, case["fn_ids"], case["fp_ids"], hard_cases / f"fn_{idx:02d}_{p.name}")

    for idx, case in enumerate(fp_cases):
        p = Path(case["image"])
        img = Image.open(p)
        w, h = img.size
        gt = parse_gt(test_labels / f"{p.stem}.txt", w, h)
        pred = collect_predictions(model, p, args.conf, args.device)
        draw_cases(p, gt, pred, case["fn_ids"], case["fp_ids"], hard_cases / f"fp_{idx:02d}_{p.name}")

    summary = {
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "test_images_dir": str(test_images),
        "test_labels_dir": str(test_labels),
        "images_evaluated": len(image_files),
        "total_gt_boxes": total_gt,
        "total_pred_boxes": total_pred,
        "iou_threshold": args.iou,
        "conf_threshold": args.conf,
        "per_class": per_class_named,
        "size_stats": size_stats,
        "top_fn_cases": fn_cases,
        "top_fp_cases": fp_cases,
    }

    out_file = out_dir / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_file}")
    print(f"Hard cases saved under {hard_cases}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
