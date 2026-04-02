"""
Shared configuration for 4-model x 3-config matrix experiments.
"""

from __future__ import annotations

MODELS = [
    "yolo12m.pt",
    "yolo11m.pt",
    "yolov8m.pt",
    "yolov5nu.pt",
]

# Keep these fixed across all models for fairness.
CONFIGS = {
    "cfg1_baseline": {
        "imgsz": 640,
        "batch": 4,
        "mixup": 0.00,
        "copy_paste": 0.00,
        "scale": 0.50,
        "translate": 0.10,
    },
    "cfg2_smallobj_bal": {
        "imgsz": 768,
        "batch": 2,
        "mixup": 0.05,
        "copy_paste": 0.05,
        "scale": 0.35,
        "translate": 0.08,
    },
    "cfg3_smallobj_strong": {
        "imgsz": 768,
        "batch": 1,
        "mixup": 0.10,
        "copy_paste": 0.10,
        "scale": 0.30,
        "translate": 0.08,
    },
}


def model_tag(weights: str) -> str:
    return weights.replace(".pt", "")


def experiment_name(cfg_name: str, weights: str) -> str:
    return f"{cfg_name}_{model_tag(weights)}"


def all_experiment_names() -> list[str]:
    return [experiment_name(cfg_name, weights) for cfg_name in CONFIGS for weights in MODELS]
