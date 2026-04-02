# Dental caries detection (YOLO)

Object detection for **Caries, Cavity, Crack, and Tooth** in intraoral-style images. This repo adds a reproducible **4×3 experiment matrix** (four Ultralytics backbones × three training configs), unified test evaluation, and per-run error analysis. Based on [AndreyGermanov/yolov8_caries_detector](https://github.com/AndreyGermanov/yolov8_caries_detector).

## What this repository contains (and does not)

- **Usually committed:** scripts, `matrix_config.py`, `yolo_dataset/data.yaml` (keep this path; do not move `data.yaml` to repo root only), small JSON summaries under `runs/matrix_full_test/_logs/` or `analysis/*/summary.json` if you choose to version them.
- **Not committed (see `.gitignore`):** `yolo_dataset/**/images` and `labels`, raw `dataset/`, large `.tar` archives, **`.pt` weights**, **`runs/matrix_full/`** training trees, virtualenvs, `logs/`.

**You cannot train immediately after clone** until you build a full `yolo_dataset/` from DentalAI-style raw data (see **Data preparation** below).

---

## Matrix experiments (4 models × 3 configs) — main workflow

| Block | Script / entry | Purpose |
|-------|----------------|---------|
| **A** | `matrix_config.py` | Defines `MODELS` and `CONFIGS` (`cfg1_baseline`, `cfg2_smallobj_bal`, `cfg3_smallobj_strong`). |
| **B** | `python run_matrix_train.py --mode smoke --device 0` | Short sanity run (default 2 epochs per cell). |
| **C** | `python run_matrix_train.py --mode full --device 0 --epochs 100` | Full training → `runs/matrix_full/<experiment>/weights/best.pt` and `runs/matrix_full/_matrix_logs/summary_full.json`. |
| **D** | `python run_matrix_eval.py` (defaults: `split=test`, `imgsz=896`, `batch=4`) | Unified test metrics → `runs/matrix_full_test/_logs/summary_matrix_test.json`. |
| **E** | `python run_matrix_error_analysis.py --all ...` | Error analysis for **all 12** cells → `analysis/<experiment>/summary.json` and `hard_cases/`. |

**PowerShell orchestration** (same blocks):

```powershell
cd <REPO_ROOT>
.\run_matrix_blocks.ps1 -Stage B  -Device 0
.\run_matrix_blocks.ps1 -Stage C  -Device 0 -Epochs 100
.\run_matrix_blocks.ps1 -Stage D  -Device 0
.\run_matrix_blocks.ps1 -Stage E  -Device 0   # runs error analysis with --all
```

**Manual Block E (equivalent):**

```powershell
python run_matrix_error_analysis.py --all `
  --summary runs/matrix_full_test/_logs/summary_matrix_test.json `
  --data yolo_dataset/data.yaml `
  --device 0 `
  --train-project runs/matrix_full
```

**LaTeX report / Overleaf:** `cfg.tex` documents protocol, hyperparameter table, test metrics, and 12-run error summary. Regenerate table rows with:

```powershell
python aggregate_error_summaries.py --latex-out error_analysis_matrix_rows.tex
```

**Training hyperparameters by config** (see `matrix_config.py`):

| Config | `imgsz` | `batch` | `mixup` | `copy_paste` | `scale` | `translate` |
|--------|---------|---------|---------|--------------|---------|-------------|
| `cfg1_baseline` | 640 | 4 | 0.00 | 0.00 | 0.50 | 0.10 |
| `cfg2_smallobj_bal` | 768 | 2 | 0.05 | 0.05 | 0.35 | 0.08 |
| `cfg3_smallobj_strong` | 768 | 1 | 0.10 | 0.10 | 0.30 | 0.08 |

Shared training defaults (all cells): `run_matrix_train.py` → SGD, cosine LR, mosaic, HSV, etc.

**Stop stuck jobs (Windows):**

```powershell
.\stop_matrix_jobs.ps1
```

---

## Data preparation

1. Obtain DentalAI-style data: [datasetninja.com/dentalai](https://datasetninja.com/dentalai).  
2. You should have `dataset/train|valid|test/{img,ann}` and `dataset/meta.json` under the project root (or use `run_all.ps1` with a `.tar`).  
3. Install deps, then: `python run_convert.py` — recreates `yolo_dataset/` with `images/`, `labels/`, and `data.yaml`.  
4. Run the **matrix** commands above (or legacy compare / single-train below).

If you use `run_all.ps1` with a `.tar`, it can extract → `dataset/` → `run_convert.py` automatically.

---

## Repository layout

| Path | Description |
|------|-------------|
| `matrix_config.py` | Model list + per-config `imgsz`, `batch`, `mixup`, `copy_paste`, `scale`, `translate`. |
| `run_matrix_train.py` | Matrix training (smoke / full). |
| `run_matrix_eval.py` | Unified **test** evaluation for every `runs/matrix_full/*/weights/best.pt`. |
| `run_matrix_error_analysis.py` | Best+control **or** `--all` (12 analyses). |
| `error_analysis.py` | TP/FP/FN, size buckets, `hard_cases` for one checkpoint. |
| `aggregate_error_summaries.py` | Merge `analysis/*/summary.json` → LaTeX / JSON for reports. |
| `run_matrix_blocks.ps1` / `stop_matrix_jobs.ps1` | Stage runner and cleanup on Windows. |
| `cfg.tex` | Overleaf-ready protocol + results tables. |
| `error_analysis_matrix_rows.tex` | Optional LaTeX fragment from aggregate script. |
| `dataset/` | Raw Supervisely-style data — **local only** for minimal clones. |
| `yolo_dataset/` | YOLO layout after conversion; **minimal repo may only ship `data.yaml`**. |
| `run_convert.py` | JSON → YOLO labels (script counterpart of upstream `convert.ipynb`). |
| `run_all.ps1` | One-shot: tar → convert → optional train / predict / web. |
| `train_yolo_compare.py` / `run_yolo_compare.ps1` | **Legacy** multi-model compare (non-matrix). |
| `object_detector.py` + `index.html` | Local web UI at `http://127.0.0.1:8080`. |

---

## Requirements

- Python **3.10+** (match your PyTorch/CUDA build).  
- Ultralytics will download `yolo12m.pt`, `yolo11m.pt`, `yolov8m.pt`, `yolov5nu.pt` on first use unless you place them locally (ignored by git).

```powershell
cd <REPO_ROOT>
python -m pip install -r requirements.txt
```

Windows **tar** is only needed if you use `run_all.ps1` with `.tar` archives.

---

## One-click pipeline (data + optional demo)

```powershell
cd <REPO_ROOT>
.\run_all.ps1 -TarPath "C:\data\dentalai_sample.tar"
```

If `dataset/` already exists: `.\run_all.ps1 -SkipExtract`  
Flags: `-SkipTrain`, `-SkipPredict`, `-SkipWeb`, `-Device 0`. Logs: `logs\run_all_*.log`

---

## Minimal single-model train (tutorial-style)

After `yolo_dataset/` exists:

```python
from ultralytics import YOLO
import os
model = YOLO("yolov8m.pt")
model.train(
    data=os.path.join(os.getcwd(), "yolo_dataset", "data.yaml"),
    epochs=30,
    imgsz=640,
    batch=16,
    device="0",  # or "cpu"
)
```

Weights typically under `runs/detect/<run>/weights/best.pt`. For the web demo you can copy to repo-root `best.pt` (not tracked if listed in `.gitignore`).

---

## Web service

```powershell
cd <REPO_ROOT>
python object_detector.py
```

Open `http://127.0.0.1:8080`. Custom weights:

```powershell
$env:YOLO_MODEL_PATH = "runs\matrix_full\cfg1_baseline_yolo12m\weights\best.pt"
python object_detector.py
```

**API:** `POST /detect`, form field **`image_file`**. The sample server may filter to **Caries** for the demo.

---

## Legacy: multi-model comparison (non-matrix)

```powershell
.\run_yolo_compare.ps1 -Device 0 -Epochs 100 -Batch 16
```

Summary: `runs\compare\_compare_logs\summary_all.json`.

---

## GitHub: `.gitignore` and large files

If the web UI hides dotfiles when uploading, create `.gitignore` via **Add file → Create new file** on GitHub, or use `git add .gitignore` from a terminal.

Default `.gitignore` ignores `runs/`, `logs/`, and `*.pt`. To publish **metrics only**, you can `git add -f runs/matrix_full_test/_logs/summary_matrix_test.json` and `analysis/*/summary.json` while keeping weights out of git. Prefer **Releases** or cloud storage for `.pt` files.

---

## Data source

DentalAI: [datasetninja.com/dentalai](https://datasetninja.com/dentalai) (see upstream [yolov8_caries_detector](https://github.com/AndreyGermanov/yolov8_caries_detector) README).

## License

See `LICENSE` / `LICENSE.md` in this repository.
