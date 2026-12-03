# Bird–Drone Multimodal Recognition via Lightweight Visual–Kinematic Late Fusion

[![Tests](https://github.com/AmmarOkla12772/bird-drone-multimodal-fusion/actions/workflows/tests.yml/badge.svg)](https://github.com/AmmarOkla12772/bird-drone-multimodal-fusion/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

Distinguishing micro-UAVs from birds in real-world RGB and thermal infrared (IR) surveillance imagery becomes unreliable when targets appear at standoff distances as tiny (`<20×20` px), blurred, or low-contrast silhouettes.

This repository implements an end-to-end, leakage-audited multimodal pattern recognition pipeline that pairs **frozen foundation visual embeddings (`DINOv2 ViT-S/14`) + lightweight classification heads (`MLP` / calibrated `SVM`)** with **21 FOV-normalized 2D trajectory physics features (`Random Forest`)** via **validation-locked late decision fusion**.

![Pipeline Architecture](reports/figures/fig1_pipeline_architecture.png)

---

## Methodology & Engineering Safeguards

1. **Unified Multi-Spectral Adapters & 18-Point Data Audit (`src/bird_drone/datasets/`, `src/bird_drone/audit/`):**
   * Unifies **Svanström** (`401` binary RGB+IR clips decoded from MATLAB MCOS `.mat` via `mcos-decoder`, excluding `249` airplane/helicopter distractors) and **LAT-BirdDrone** (`75` thermal IR clips across COCO JSON and per-frame YOLO `.txt`, automatically fixing inverted `bird=1 / drone=0` class IDs and upstream `BIDR` folder typos) into canonical `bird=0, drone=1`.
   * Automated validator checks bounds, NaNs, monotonic frame indices, temporal gaps, and coordinate teleports.
2. **Zero-Leakage Stem- & Session-Grouped Splits (`src/bird_drone/preprocessing/splits.py`):**
   * Partitions all `476` binary clips `70 / 15 / 15` (`Train = 333`, `Val = 72`, `Test = 71`; seed `42`).
   * Ties matching Svanström RGB/IR sequence stems (`0 / 236` cross splits) and groups LAT's `15` drone clips by their `7` timestamped recording sessions (`YYYYMMDD_HHMMSS`).
3. **Causal Sampling & Spatial Appearance Branch (`src/bird_drone/visual/`):**
   * Extracts `4,550` uniform `128×128` crops (`3,207` Train / `675` Val / `668` Test) strictly at `t >= 10` so every visual sample has a valid past `W=10` trajectory window (zero future lookahead).
   * Compares a Majority baseline, classical **Dalal–Triggs HOG + 5-fold Platt-calibrated Linear SVM** (`C=0.1`), and **frozen Meta DINOv2 ViT-S/14** (`facebook/dinov2-small`, `22M` frozen parameters $\rightarrow$ `384-D` $L_2$-normalized `[CLS]` tokens) paired with Cosine Prototypes, Calibrated Linear SVM (`C=5.0`), and a trained **2-layer ReLU MLP** (`128 -> 64`, Adam, `alpha` tuned on Val).
4. **Resolution-Invariant Kinematic Branch (`src/bird_drone/motion/`):**
   * Splits tracks on `frame_gap > 2` or teleport jumps `> 0.35` image diagonals, normalizes `(cx, cy)` by FOV diagonal $D = \sqrt{W^2 + H^2}$ (removing static box-area shortcuts), and extracts **21 physics features** (normalized speed/accel/jerk, speed CV, hover fraction, speed-gated turn rate, straightness, heading entropy, wingbeat aspect-ratio CV, relative area-change rate) over `W=10`-frame windows (`64,339` Train / `29,385` Val / `39,575` Test windows).
   * Classified with a 150-tree **Random Forest** (`max_depth=16` tuned on Val).
5. **Validation-Locked Late Decision Fusion (`src/bird_drone/fusion/`):**
   * Aligns $P_{\text{vis}}$ and $P_{\text{mot}}$ on exact `(source_video_id, track_id, frame_index)` keys and computes $P_{\text{fused}} = w \cdot P_{\text{vis}} + (1 - w) \cdot P_{\text{mot}}$ ($\ge 0.5 \rightarrow \text{drone}$).
   * Fusion weight **$w^* = 0.7$** is locked strictly via minimum Validation log-loss (`N = 675`) prior to a single untouched Test evaluation (`N = 668`).

---

## Experimental Results

### 1. Held-Out Test Benchmark
Evaluated once on the **untouched held-out Test partition** (`N = 668` causally synchronized crops from `71` unseen clips: `282` birds, `386` drones; `N = 39,575` continuous trajectory windows for full kinematic evaluation):

| Model | Modality | Test Acc | Macro-F1 | Drone Recall | ROC-AUC | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Majority Baseline** | — | 57.78% | 0.3662 | 100.00% | 0.500 | Predicts modal training class |
| **HOG + Calibrated SVM** | Visual (`128×128`) | 78.44% | 0.7793 | 81.09% | 0.869 | Classical edge-gradient baseline (`C=0.1`) |
| **DINOv2 + Cosine Prototype** | Visual (`384-D`) | 85.63% | 0.8497 | 92.23% | 0.922 | Zero-parameter centroid probe |
| **DINOv2 + Calibrated SVM** | Visual (`384-D`) | 91.77% | 0.9142 | 96.89% | 0.980 | Frozen ViT-S/14 + linear head (`C=5.0`) |
| **DINOv2 + 2-Layer MLP** | Visual (`384-D`) | 94.16% | 0.9396 | 97.15% | 0.987 | Best standalone visual model (`128 -> 64`) |
| **Kinematic Random Forest** | 2D Track (`W=10`) | 92.89% *(full)* / 87.43% *(paired)* | 0.9219 / 0.8676 | 94.39% / 95.08% | 0.971 / 0.932 | 21 FOV-normalized physics features (`max_depth=16`) |
| **Late Fusion ($w^* = 0.7$)** | **Visual + Motion** | **94.61%** | **0.9443** | **97.41%** | **0.991** | Val-locked primary model (`CM = [[256, 26], [10, 376]]`; equal $w=0.5$: `95.21%`) |
| **Svanström-Only Retrained Ablation** | **Visual + Motion (`N=558`, 0% LAT)** | **94.80%** | **0.9413** | **97.54%** | — | Rules out LAT `1080p`-bird vs. `512p`-drone resolution bias |

### 2. Controlled Optical Degradation vs. Real Standoff Range Bins

![Controlled Experiments](reports/figures/fig5_controlled_experiments.png)

* **Controlled Experiment 1 — Simulated Optical Degradation (Left):** Applies synthetic downsampling, Gaussian blur, and additive pixel noise to the same `668` held-out test crops while holding trajectories fixed to isolate visual collapse. Under **Moderate degradation (`16px, blur=2.0`)**, DINOv2-MLP falls from `94.16%` to `76.80%` while Motion remains at `87.43%`, allowing Late Fusion to reach **`80.09%` (`+3.29%` over vision alone)** (`54.19%`, `+1.65%` at severe `8px, blur=2.5, noise=12`).
* **Controlled Experiment 2 — Real Svanström Standoff Distance Bins (Right):** Evaluates unmodified real footage across Svanström's Johnson DRI bins (`N = 558` total):
  * `CLOSE (N=80, 8 clips)`: HOG `77.50%` | DINO-MLP `85.00%` | Motion `85.00%` | Fused `85.00%` *(6/8 clips at `100%`; all 12 errors occur in 2 low-res `320×256` IR gliding-bird clips)*
  * `MEDIUM (N=300, 31 clips)`: HOG `84.00%` | DINO-MLP `96.00%` | Motion `93.00%` | **Fused `96.33%`**
  * `DISTANT (N=178, 18 clips)`: HOG `67.98%` | DINO-MLP `92.70%` | Motion `73.60%` | **Fused `93.26%`**

### 3. Qualitative Error Analysis & Rescues

![Error Analysis Panel](reports/figures/fig6_error_analysis_panel.png)

Across the `668` paired test frames (`reports/experiments/error_analysis.md`), Late Fusion produces `36` errors (`26` FP, `10` FN), with **`4` visual errors rescued by kinematics** (including `15.6×12.0 px` thermal drone `IR_DRONE_015` frame `110`, where $P_{\text{vis}}=0.399$ missed the drone but $P_{\text{mot}}=0.995$ pulled $P_{\text{fused}}=0.578$ back to drone) and **`71` kinematic errors rescued by vision**.

---

## Honest Limitations & Next Steps

* **Simulated vs. real degradation:** Experiment 1 holds ground-truth trajectories fixed while degrading crops; in a live detector, severe optical blur would also introduce bounding-box jitter.
* **Static fusion weight ($w^* = 0.7$):** On tiny distant drones where vision fails completely ($P_{\text{vis}} = 0.000$ in Cases 2 & 7 while $P_{\text{mot}} > 0.81$), fixed $w^* = 0.7$ lets the blind visual branch override motion. Replacing static $w^*$ with **SNR/blur-adaptive gating** is the primary next improvement.
* **Static-camera kinematic assumption:** The 21 trajectory features do not yet compensate for active gimbal pan/tilt; moving-camera deployment requires subtracting gimbal telemetry or background optical flow.
* **Offline tracks:** Classification and fusion are evaluated on ground-truth dataset bounding boxes; live deployment requires pairing with a real-time detector + tracker (e.g., YOLO + ByteTrack).

---

## Quickstart & Reproducibility

Tested on **Python 3.11** with global seed `42` (`configs/experiments.yaml`):

```bash
# 1. Create virtual environment and install package
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"

# 2. Run unit, synthetic-adapter, and end-to-end pipeline tests (no raw datasets required)
pytest -m "not integration" -v

# 3. Inspect CLI subcommands
python -m bird_drone --help
```

### Full End-to-End Reproduction (With Downloaded Datasets)
Download Svanström and LAT-BirdDrone per [`DATASETS.md`](DATASETS.md) and place them according to `configs/datasets.yaml`, then run:

```bash
pytest -v  # Runs full suite including real-dataset integration tests

python -m bird_drone audit --dataset all
python -m bird_drone validate --dataset all
python -m bird_drone preprocess --crops-only --stride 5 --max-crops-per-video 10 --window 10
python -m bird_drone motion --window 10 --stride 2
python -m bird_drone embed --method all --batch-size 64 --recompute
python -m bird_drone fusion --batch-size 64
python -m bird_drone errors
python -m bird_drone figures
```

Pre-trained model checkpoints (`*.joblib`) and their SHA-1/SHA-256 checksums are documented in [`DATASETS.md`](DATASETS.md) and hosted under [GitHub Releases (`v1.0.0`)](https://github.com/AmmarOkla12772/bird-drone-multimodal-fusion/releases/tag/v1.0.0).

---

## Repository Structure

```text
bird-drone-multimodal-fusion/
├── .github/workflows/tests.yml    # GitHub Actions CI (unit + synthetic adapter + E2E tests)
├── configs/                       # Dataset roots, split/crop settings, experiment hyperparameters
├── data/manifests/                # Leakage-safe stem/session split_manifest.{csv,json}
├── reports/
│   ├── audits/                    # Sanitized dataset inventory & audit summary
│   ├── experiments/               # Benchmark JSONs, error_analysis.md, error_cases.json & cards
│   ├── figures/                   # Evaluation figures (fig1..fig6)
│   └── samples/                   # Visual QA contact sheets & manifest
├── src/bird_drone/
│   ├── common/                    # Canonical types, BBox geometry, config loader
│   ├── datasets/                  # Svanström MCOS .mat & LAT-BirdDrone COCO/YOLO adapters
│   ├── audit/                     # Inventory scanner, 18-point validator, diagnostic sheets
│   ├── preprocessing/             # Stem/session-grouped splitter, YOLO exporter, causal cropper
│   ├── visual/                    # Majority, HOG+SVM, Frozen DINOv2 ViT-S/14, MLP/SVM heads
│   ├── motion/                    # 21 FOV-normalized kinematic features & tuned Random Forest
│   ├── fusion/                    # Exact causal key alignment & validation-locked late fusion
│   ├── analysis/                  # Error inspector (errors.py) & figure generator (figures.py)
│   ├── cli.py                     # Unified CLI entrypoint (`python -m bird_drone`)
│   └── __main__.py
├── tests/                         # Unit, synthetic adapter, E2E pipeline & integration tests
├── CITATION.cff
├── DATASETS.md                    # Dataset retrieval, third-party licenses & release checksums
├── LICENSE                        # MIT license for original source code
├── pyproject.toml
└── requirements.txt
```

---

## Authors

* **Ammar Okla** ([@AmmarOkla12772](https://github.com/AmmarOkla12772))
* **Ali Eissa** ([@alieissa-commits](https://github.com/alieissa-commits))

## Licensing & Third-Party Assets

* **Original Code (`src/`, `tests/`, `configs/`):** Released under the [MIT License](LICENSE).
* **Datasets & Pretrained Models:** Not covered by this repository's MIT license. Svanström is **CC0 1.0** (*Data in Brief* article **CC BY 4.0**), LAT-BirdDrone is **CC BY 4.0**, and `facebook/dinov2-small` is **Apache-2.0**. See [`DATASETS.md`](DATASETS.md) for full attribution and retrieval instructions.

## Key References

* Breiman, L. (2001). *Random Forests*, Machine Learning, 45(1), 5–32. [`doi:10.1023/A:1010933404324`](https://doi.org/10.1023/A:1010933404324)
* Coluccia, A. et al. (2021). *Drone vs. Bird Detection: Deep Learning Algorithms and Results from a Grand Challenge*, Sensors, 21(8), 2824. [`doi:10.3390/s21082824`](https://doi.org/10.3390/s21082824)
* Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*, IEEE CVPR. [`inria-00548512`](https://inria.hal.science/inria-00548512)
* Ke, M. et al. (2026). *LAT-BirdDrone*, Data in Brief, 64, 112333. [`doi:10.1016/j.dib.2025.112333`](https://doi.org/10.1016/j.dib.2025.112333)
* Kittler, J. et al. (1998). *On Combining Classifiers*, IEEE TPAMI, 20(3), 226–239. [`PDF`](https://people.sabanciuniv.edu/berrin/cs512/reading/kittler-combining.pdf)
* Oquab, M. et al. (2024). *DINOv2: Learning Robust Visual Features without Supervision*, TMLR. [`arXiv:2304.07193`](https://arxiv.org/abs/2304.07193)
* Rozantsev, A., Lepetit, V., & Fua, P. (2017). *Detecting Flying Objects using a Single Moving Camera*, IEEE TPAMI, 39(5), 879–892. [`arXiv:1506.02640`](https://arxiv.org/abs/1506.02640)
* Svanström, F. et al. (2021a/2021b). *Multi-Sensor Drone Detection Dataset*, Data in Brief 39 & IEEE ICPR. [`doi:10.1016/j.dib.2021.107521`](https://doi.org/10.1016/j.dib.2021.107521) · [`arXiv:2007.07396`](https://arxiv.org/abs/2007.07396)
