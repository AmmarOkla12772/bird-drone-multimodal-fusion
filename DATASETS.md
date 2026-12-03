# Datasets, Third-Party Licenses & Model Checkpoints

Because the raw multi-spectral video archives total **~12.35 GB** (299,574 files), raw media and intermediate crops are excluded from Git. Exact leakage-safe split manifests (`data/manifests/split_manifest.{csv,json}`) are versioned in this repository so all partitions can be reproduced deterministically.

---

## 1. External Datasets

### A. Svanström Multi-Sensor Drone Detection Dataset (v2021)
* **Citation:** Svanström, F., Alonso-Fernandez, F., & Englund, C. (2021a). *A dataset for multi-sensor drone detection*, *Data in Brief*, 39, 107521 (`https://doi.org/10.1016/j.dib.2021.107521`); associated ICPR paper (`https://arxiv.org/abs/2007.07396`).
* **Source:** Official GitHub repository (`https://github.com/DroneDetectionThesis/Drone-detection-dataset`).
* **License:** Repository carries an explicit **CC0 1.0 Universal (Public Domain Dedication)** `LICENSE`; accompanying *Data in Brief* article is **CC BY 4.0**.
* **Raw Contents (`357 MB`, `1,396` files):** `652` MP4 clips (`365` IR @ `320×256`, `285` RGB @ `640×512`, `30 FPS`, plus `2` demo clips) with MATLAB MCOS `groundTruth` `.mat` annotations decoded via `mcos-decoder`.
* **Pipeline Preparation:** Excludes `249` distractor clips (`133` `AIRPLANE`, `116` `HELICOPTER`) to retain **`401` binary clips** (`130` bird, `271` drone). Matching RGB/IR sequence stems (`IR_*_NNN` and `V_*_NNN`) are tied into the same split group (`0 / 236` stems cross partitions).
* **Expected Path (`configs/datasets.yaml`):**
  ```text
  ../Drone-detection-dataset-master/Drone-detection-dataset-master/
  └── Data/
      ├── Video_IR/
      ├── Video_V/
      └── Video_dataset_description.xlsx
  ```

### B. LAT-BirdDrone Benchmark (v2026)
* **Citation:** Ke, M., Kang, X., Zhang, Z., Wang, L., & Wang, G. (2026). *LAT-BirdDrone: A dedicated dataset for high-precision classification of low-altitude small target trajectories enhanced by hybrid neural networks*, *Data in Brief*, 64, 112333 (`https://doi.org/10.1016/j.dib.2025.112333`).
* **Source:** Linked open-access archive in the *Data in Brief* article (`https://doi.org/10.1016/j.dib.2025.112333`).
* **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
* **Raw Contents (`~12 GB`, `298,178` files):** **`75` monochrome thermal IR clips** (`60` bird @ `1920×1080` with COCO JSON annotations; `15` drone clips from `7` timestamped recording sessions @ `640×512` with per-frame YOLO `.txt` labels, `25 FPS`).
* **Pipeline Preparation:**
  * Raw inverted class IDs (`bird=1`, `drone=0`) are remapped to canonical **`bird=0`, `drone=1`**.
  * Upstream folder typos (e.g., `BIDR-*-COCO`) are normalized automatically by `LATBirdDroneDatasetAdapter`.
  * All `15` drone clips are grouped by their `7` `YYYYMMDD_HHMMSS` flight sessions prior to train/val/test splitting.
  * Because bird (`1080p`) and drone (`512p`) clips have different native resolutions, static box-area features are dropped from the motion branch, coordinates are normalized by frame diagonal $D = \sqrt{W^2 + H^2}$, and a **Svanström-only retrained ablation (`0%` LAT data)** is reported alongside the main benchmark.
* **Expected Path (`configs/datasets.yaml`):**
  ```text
  ../LAT-BirdDrone/
  ├── bird2025/
  │   └── birdvideo/
  └── drone2025/
      └── dronevideo/
  ```

*(You can override either location by editing `configs/datasets.yaml` or passing `--config <path>` to `python -m bird_drone`.)*

---

## 2. Pretrained Backbone Licensing

* **Meta DINOv2 ViT-S/14 (`facebook/dinov2-small`):**
  * **Hugging Face Revision:** `ed25f3a31f01632728cabb09d1542f84ab7b0056`
  * **License:** **Apache-2.0**
  * **Usage:** Kept 100% frozen (`22M` parameters) strictly as a fixed `384-D` `[CLS]` visual embedding extractor.

---

## 3. Reproducing the Split Manifest

The exact `70 / 15 / 15` stratified stem- and session-grouped split (`476` clips $\rightarrow$ `333` Train / `72` Val / `71` Test, global seed `42`) is stored in:
* `data/manifests/split_manifest.csv`
* `data/manifests/split_manifest.json`

Once both datasets are placed per `configs/datasets.yaml`, regenerate splits and causal crops (`4,550` crops sampled at `t >= 10`) with:
```bash
python -m bird_drone preprocess --crops-only --stride 5 --max-crops-per-video 10 --window 10
```

---

## 4. Pre-Trained Classification Checkpoints (`v1.0.0` Release Assets)

Trained checkpoints (`models/*.joblib`) are excluded from Git history and distributed via [GitHub Releases (`v1.0.0`)](https://github.com/AmmarOkla12772/bird-drone-multimodal-fusion/releases/tag/v1.0.0). Place downloaded files under `models/` and verify checksums:

| File | Size (bytes) | SHA-1 | SHA-256 |
| :--- | ---: | :--- | :--- |
| `dinov2_mlp.joblib` | `933,460` | `38766cce1b3e3a8320597745d750ee1008485176` | `55f923fab662ae3543c143ca23f15b92ecbf0fe12c4862c62fa08ee6da7a4b8b` |
| `dinov2_svm.joblib` | `18,325` | `e704f6d94dc81339ce8e9c8b384c7233a9b0bfbf` | `add875b0e32523a94be55b6ead15e72e0b8db1e9132af1799c4160665e9af071` |
| `hog_svm.joblib` | `326,965` | `27abb3c0b7a553244a68735b7056e1b0f40028db` | `b7c5a3a7d0e5431c7f25f3727d5fa7a5e7e588ce6916383678541f1000775707` |
| `kinematic_rf.joblib` | `32,479,855` | `1dc44bfa10c2465c8b33676ef3b0415e3cadc85d` | `b1847c8fbcc41360e3361074f01b57847c8528b14ea470` |
