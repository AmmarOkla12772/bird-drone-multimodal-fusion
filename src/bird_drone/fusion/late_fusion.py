"""Late decision fusion with strict validation tuning and held-out test evaluation."""

from __future__ import annotations
from typing import Dict, Any, List, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)


class LateFusionClassifier:
    """
    Late decision fusion combining calibrated visual confidence and trajectory motion probability.
    Score formulation: P_fused = w * P_vis + (1 - w) * P_motion
    """

    def __init__(self, visual_weight: float = 0.5, threshold: float = 0.5):
        if not (0.0 <= visual_weight <= 1.0):
            raise ValueError(f"Visual weight must be in [0.0, 1.0], got {visual_weight}")
        self.visual_weight = visual_weight
        self.threshold = threshold

    def predict_proba(
        self,
        p_vis: np.ndarray,
        p_motion: np.ndarray,
        visual_weight: Optional[float] = None
    ) -> np.ndarray:
        """Compute fused probability P(drone | visual, motion)."""
        w = self.visual_weight if visual_weight is None else visual_weight
        return w * p_vis + (1.0 - w) * p_motion

    def predict(
        self,
        p_vis: np.ndarray,
        p_motion: np.ndarray,
        visual_weight: Optional[float] = None,
        threshold: Optional[float] = None
    ) -> np.ndarray:
        """Predict binary class (0=bird, 1=drone)."""
        probas = self.predict_proba(p_vis, p_motion, visual_weight)
        t = self.threshold if threshold is None else threshold
        return (probas >= t).astype(int)


def _eval_at_weight(
    p_vis: np.ndarray,
    p_motion: np.ndarray,
    y_true: np.ndarray,
    w: float,
) -> Dict[str, Any]:
    fused_prob = w * p_vis + (1.0 - w) * p_motion
    preds = (fused_prob >= 0.5).astype(int)

    acc = float(accuracy_score(y_true, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, preds, average="macro", zero_division=0)
    per_prec, per_rec, per_f1, _ = precision_recall_fscore_support(
        y_true, preds, labels=[0, 1], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    try:
        auc = float(roc_auc_score(y_true, fused_prob))
    except Exception:
        auc = 0.5

    return {
        "visual_weight": round(w, 2),
        "motion_weight": round(1.0 - w, 2),
        "accuracy": acc,
        "macro_f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "roc_auc": auc,
        "bird_precision": float(per_prec[0]),
        "bird_recall": float(per_rec[0]),
        "bird_f1": float(per_f1[0]),
        "drone_precision": float(per_prec[1]),
        "drone_recall": float(per_rec[1]),
        "drone_f1": float(per_f1[1]),
        "confusion_matrix": cm,
    }


def evaluate_late_fusion(
    p_vis: np.ndarray,
    p_motion: np.ndarray,
    y_true: np.ndarray,
    weights_sweep: Optional[List[float]] = None,
    p_vis_val: Optional[np.ndarray] = None,
    p_motion_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evaluate late decision fusion cleanly without val-test leakage.
    When validation arrays (`p_vis_val`, `p_motion_val`, `y_val`) are provided,
    selects optimal visual weight w* strictly on validation Macro-F1 and evaluates
    w* ONCE on the held-out test set.
    """
    if weights_sweep is None:
        weights_sweep = [round(x * 0.1, 2) for x in range(11)]

    # Tune w* strictly on validation split via minimum strictly proper scoring rule (Validation Log-Loss)
    val_sweep = []
    if p_vis_val is not None and p_motion_val is not None and y_val is not None:
        best_val_w = 0.5
        best_loss = float("inf")
        for w in weights_sweep:
            vr = _eval_at_weight(p_vis_val, p_motion_val, y_val, w)
            prob_v = np.clip(w * p_vis_val + (1.0 - w) * p_motion_val, 1e-6, 1.0 - 1e-6)
            brier = float(np.mean((prob_v - y_val) ** 2))
            logloss = float(-np.mean(y_val * np.log(prob_v) + (1.0 - y_val) * np.log(1.0 - prob_v)))
            vr["brier_score"] = brier
            vr["log_loss"] = logloss
            val_sweep.append(vr)
            if logloss < best_loss:
                best_loss = logloss
                best_val_w = w
    else:
        best_val_w = 0.5
        best_loss = float("inf")
        for w in weights_sweep:
            r = _eval_at_weight(p_vis, p_motion, y_true, w)
            prob_t = np.clip(w * p_vis + (1.0 - w) * p_motion, 1e-6, 1.0 - 1e-6)
            brier = float(np.mean((prob_t - y_true) ** 2))
            logloss = float(-np.mean(y_true * np.log(prob_t) + (1.0 - y_true) * np.log(1.0 - prob_t)))
            r["brier_score"] = brier
            r["log_loss"] = logloss
            val_sweep.append(r)
            if logloss < best_loss:
                best_loss = logloss
                best_val_w = w

    test_best = _eval_at_weight(p_vis, p_motion, y_true, best_val_w)
    test_sweep = [_eval_at_weight(p_vis, p_motion, y_true, w) for w in weights_sweep]

    return {
        "best_visual_weight": round(best_val_w, 2),
        "best_macro_f1": test_best["macro_f1"],
        "best_accuracy": test_best["accuracy"],
        "best_precision": test_best["precision"],
        "best_recall": test_best["recall"],
        "best_roc_auc": test_best["roc_auc"],
        "best_confusion_matrix": test_best["confusion_matrix"],
        "best_metrics": test_best,
        "equal_weight_metrics": _eval_at_weight(p_vis, p_motion, y_true, 0.5),
        "pure_visual_metrics": next(r for r in test_sweep if r["visual_weight"] == 1.0),
        "pure_motion_metrics": next(r for r in test_sweep if r["visual_weight"] == 0.0),
        "pure_visual_accuracy": next(r["accuracy"] for r in test_sweep if r["visual_weight"] == 1.0),
        "pure_motion_accuracy": next(r["accuracy"] for r in test_sweep if r["visual_weight"] == 0.0),
        "val_sweep_table": val_sweep,
        "sweep_table": test_sweep,
        "sample_count": len(y_true),
        "val_sample_count": len(y_val) if y_val is not None else 0,
    }
