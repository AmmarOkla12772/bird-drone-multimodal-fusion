"""Visual feature embedding extractors, physical degradation, and classifiers."""

from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

DEFAULT_DINO_MODEL = "facebook/dinov2-small"  # 384-d ViT-S/14 frozen backbone


def load_dinov2_backbone(model_name: str = DEFAULT_DINO_MODEL) -> Tuple[Any, Any, torch.device]:
    """Load pretrained DINOv2 vision transformer backbone and freeze weights."""
    from transformers import AutoImageProcessor, AutoModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return processor, model, device


def degrade_crop_array(
    img_bgr: np.ndarray,
    downscale_size: Optional[int] = None,
    blur_sigma: float = 0.0,
    noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply realistic optical & sensor degradation directly to a BGR crop image:
    1) Downsample resolution to simulate increased target standoff range, then upsample back.
    2) Apply Gaussian optical defocus / atmospheric blur.
    3) Add zero-mean Gaussian sensor readout noise.
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]

    if downscale_size is not None and downscale_size < min(h, w):
        small = cv2.resize(out, (downscale_size, downscale_size), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    if blur_sigma > 0.0:
        k = int(2 * round(3 * blur_sigma) + 1)
        out = cv2.GaussianBlur(out, (k, k), sigmaX=blur_sigma, sigmaY=blur_sigma)

    if noise_std > 0.0:
        generator = rng if rng is not None else np.random.default_rng(42)
        noise = generator.normal(0.0, noise_std, size=out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def extract_dinov2_embeddings_batch(
    img_paths: List[str | Path],
    processor: Any,
    model: Any,
    device: torch.device,
    batch_size: int = 64,
    downscale_size: Optional[int] = None,
    blur_sigma: float = 0.0,
    noise_std: float = 0.0,
    seed: int = 42,
    verbose: bool = True,
) -> np.ndarray:
    """Extract L2-normalized DINOv2 [CLS] embeddings in batches, optionally after optical degradation."""
    all_embeddings = []
    rng = np.random.default_rng(seed)
    n_total = len(img_paths)
    use_degrade = (downscale_size is not None) or (blur_sigma > 0.0) or (noise_std > 0.0)

    with torch.inference_mode():
        for i in range(0, n_total, batch_size):
            batch_paths = img_paths[i:i + batch_size]
            images = []
            for p in batch_paths:
                if use_degrade:
                    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError(f"Failed to read image: {p}")
                    bgr = degrade_crop_array(
                        bgr,
                        downscale_size=downscale_size,
                        blur_sigma=blur_sigma,
                        noise_std=noise_std,
                        rng=rng,
                    )
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    images.append(Image.fromarray(rgb))
                else:
                    with Image.open(str(p)) as im:
                        images.append(im.convert("RGB"))

            inputs = processor(images=images, return_tensors="pt").to(device)
            outputs = model(**inputs)
            cls_tokens = outputs.last_hidden_state[:, 0, :].cpu().numpy()

            norms = np.linalg.norm(cls_tokens, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            normalized = (cls_tokens / norms).astype(np.float32)
            all_embeddings.append(normalized)

            if verbose and ((i // batch_size) % 10 == 0 or i + batch_size >= n_total):
                print(f"    DINOv2 progress: {min(i + batch_size, n_total)}/{n_total}", flush=True)

    if all_embeddings:
        return np.vstack(all_embeddings)
    return np.empty((0, model.config.hidden_size), dtype=np.float32)


def extract_hog_embedding_single(
    img_path: str | Path,
    target_size: Tuple[int, int] = (128, 128),
    downscale_size: Optional[int] = None,
    blur_sigma: float = 0.0,
    noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Extract Dalal-Triggs HOG descriptor, optionally after physical optical degradation."""
    from skimage.feature import hog

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Failed to read image at: {img_path}")

    if downscale_size is not None or blur_sigma > 0.0 or noise_std > 0.0:
        img_bgr = degrade_crop_array(
            img_bgr,
            downscale_size=downscale_size,
            blur_sigma=blur_sigma,
            noise_std=noise_std,
            rng=rng,
        )

    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if img.shape[:2] != (target_size[1], target_size[0]):
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)

    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
    )
    features = np.asarray(features, dtype=np.float32).flatten()
    norm = np.linalg.norm(features)
    if norm > 0:
        features = features / norm
    return features


def compute_class_prototypes(
    embeddings: np.ndarray,
    labels: np.ndarray
) -> Dict[int, Dict[str, Any]]:
    """Compute average and median L2-normalized class prototype vectors strictly on training data."""
    prototypes: Dict[int, Dict[str, Any]] = {}
    unique_classes = np.unique(labels)

    for c in unique_classes:
        c_mask = (labels == c)
        c_embeddings = embeddings[c_mask]
        if len(c_embeddings) == 0:
            continue

        avg_vec = np.mean(c_embeddings, axis=0)
        norm_avg = np.linalg.norm(avg_vec)
        if norm_avg > 0:
            avg_vec /= norm_avg

        med_vec = np.median(c_embeddings, axis=0)
        norm_med = np.linalg.norm(med_vec)
        if norm_med > 0:
            med_vec /= norm_med

        prototypes[int(c)] = {
            "average": avg_vec,
            "median": med_vec,
            "sample_count": int(len(c_embeddings)),
        }

    return prototypes


def _compute_metrics_dict(
    y_true: np.ndarray,
    preds: np.ndarray,
    probas: np.ndarray,
    train_count: int = 0,
) -> Dict[str, Any]:
    """Compute uniform classification evaluation metrics."""
    acc = float(accuracy_score(y_true, preds))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, preds, average="macro", zero_division=0
    )
    per_prec, per_rec, per_f1, _ = precision_recall_fscore_support(
        y_true, preds, labels=[0, 1], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    try:
        auc = float(roc_auc_score(y_true, probas))
    except Exception:
        auc = 0.5

    return {
        "accuracy": acc,
        "macro_f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "roc_auc": auc,
        "bird_precision": float(per_prec[0]),
        "bird_recall": float(per_rec[0]),
        "bird_f1": float(per_f1[0]),
        "drone_precision": float(per_prec[1]),
        "drone_recall": float(per_rec[1]),
        "drone_f1": float(per_f1[1]),
        "confusion_matrix": cm,
        "sample_count_train": int(train_count),
        "sample_count_test": int(len(y_true)),
    }


def evaluate_majority_baseline(
    train_y: np.ndarray,
    test_y: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate trivial majority-class reference baseline learned strictly from training split."""
    vals, counts = np.unique(train_y, return_counts=True)
    maj_class = int(vals[np.argmax(counts)])
    preds = np.full(len(test_y), maj_class, dtype=int)
    maj_prob = float(np.mean(train_y == 1))
    probas = np.full(len(test_y), maj_prob, dtype=float)
    metrics = _compute_metrics_dict(test_y, preds, probas, train_count=len(train_y))
    metrics["majority_class"] = maj_class
    metrics["predictions"] = preds
    metrics["probabilities"] = probas
    return metrics


def evaluate_prototype_classifier(
    train_X: np.ndarray,
    train_y: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate zero-parameter cosine prototype classifier fitted on training centroids."""
    prototypes = compute_class_prototypes(train_X, train_y)
    p0 = prototypes[0]["average"]
    p1 = prototypes[1]["average"]
    sim0 = test_X @ p0
    sim1 = test_X @ p1
    margin = sim1 - sim0
    preds = (margin >= 0.0).astype(int)
    probas = 1.0 / (1.0 + np.exp(-np.clip(margin * 10.0, -15, 15)))
    metrics = _compute_metrics_dict(test_y, preds, probas, train_count=len(train_X))
    metrics["predictions"] = preds
    metrics["probabilities"] = probas
    return metrics


def evaluate_embedding_classifier(
    train_X: np.ndarray,
    train_y: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    val_X: Optional[np.ndarray] = None,
    val_y: Optional[np.ndarray] = None,
    c_grid: Optional[List[float]] = None,
    c_param: float = 1.0,
) -> Dict[str, Any]:
    """
    Train a 5-fold Platt-calibrated Linear SVM strictly on train_X.
    If val_X/val_y are supplied, tunes regularization C strictly on validation Macro-F1
    before final evaluation on untouched test_X.
    """
    best_c = c_param
    if val_X is not None and val_y is not None:
        grid = c_grid or [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
        best_val_f1 = -1.0
        for c in grid:
            cand = LinearSVC(C=c, class_weight="balanced", random_state=42, max_iter=5000)
            cand.fit(train_X, train_y)
            val_preds = cand.predict(val_X)
            _, _, f1, _ = precision_recall_fscore_support(
                val_y, val_preds, average="macro", zero_division=0
            )
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_c = c

    base_svc = LinearSVC(C=best_c, class_weight="balanced", random_state=42, max_iter=5000)
    clf = CalibratedClassifierCV(base_svc, cv=5, method="sigmoid")
    clf.fit(train_X, train_y)

    preds = clf.predict(test_X)
    probas = clf.predict_proba(test_X)[:, 1]
    metrics = _compute_metrics_dict(test_y, preds, probas, train_count=len(train_X))
    metrics["selected_c"] = best_c
    metrics["probabilities"] = probas
    metrics["predictions"] = preds
    metrics["classifier"] = clf
    return metrics


def evaluate_mlp_classifier(
    train_X: np.ndarray,
    train_y: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    val_X: Optional[np.ndarray] = None,
    val_y: Optional[np.ndarray] = None,
    alpha_grid: Optional[List[float]] = None,
    hidden_layer_sizes: Tuple[int, ...] = (128, 64),
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train a Multilayer Perceptron (MLP) head strictly on train_X.
    Tunes L2 weight decay `alpha` strictly on val_X/val_y when supplied.
    """
    best_alpha = 1e-4
    if val_X is not None and val_y is not None:
        grid = alpha_grid or [1e-4, 1e-3, 1e-2, 1e-1]
        best_val_f1 = -1.0
        for alpha in grid:
            cand = MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                activation="relu",
                solver="adam",
                alpha=alpha,
                max_iter=300,
                random_state=random_state,
            )
            cand.fit(train_X, train_y)
            val_preds = cand.predict(val_X)
            _, _, f1, _ = precision_recall_fscore_support(
                val_y, val_preds, average="macro", zero_division=0
            )
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_alpha = alpha

    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=best_alpha,
        max_iter=300,
        random_state=random_state,
    )
    clf.fit(train_X, train_y)

    preds = clf.predict(test_X)
    probas = clf.predict_proba(test_X)[:, 1]
    metrics = _compute_metrics_dict(test_y, preds, probas, train_count=len(train_X))
    metrics["selected_alpha"] = best_alpha
    metrics["probabilities"] = probas
    metrics["predictions"] = preds
    metrics["classifier"] = clf
    return metrics
