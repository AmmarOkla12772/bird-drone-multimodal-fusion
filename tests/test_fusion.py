"""Unit tests for Late Fusion classifier and evaluation."""

import pytest
import numpy as np
from bird_drone.fusion.late_fusion import LateFusionClassifier, evaluate_late_fusion


def test_late_fusion_classifier():
    clf = LateFusionClassifier(visual_weight=0.6, threshold=0.5)

    p_vis = np.array([0.9, 0.2, 0.8, 0.1])
    p_mot = np.array([0.8, 0.1, 0.4, 0.7])

    # Fused: 0.6 * p_vis + 0.4 * p_mot
    # idx 0: 0.6*0.9 + 0.4*0.8 = 0.54 + 0.32 = 0.86
    # idx 1: 0.6*0.2 + 0.4*0.1 = 0.12 + 0.04 = 0.16
    # idx 2: 0.6*0.8 + 0.4*0.4 = 0.48 + 0.16 = 0.64
    # idx 3: 0.6*0.1 + 0.4*0.7 = 0.06 + 0.28 = 0.34
    probas = clf.predict_proba(p_vis, p_mot)
    np.testing.assert_allclose(probas, [0.86, 0.16, 0.64, 0.34])

    preds = clf.predict(p_vis, p_mot)
    np.testing.assert_array_equal(preds, [1, 0, 1, 0])


def test_evaluate_late_fusion():
    y_true = np.array([1, 0, 1, 0, 1, 0])
    p_vis = np.array([0.6, 0.4, 0.7, 0.3, 0.8, 0.2])
    p_mot = np.array([0.9, 0.1, 0.85, 0.15, 0.95, 0.05])

    res = evaluate_late_fusion(p_vis, p_mot, y_true)

    assert "best_visual_weight" in res
    assert "best_macro_f1" in res
    assert "best_accuracy" in res
    assert "sweep_table" in res
    assert len(res["sweep_table"]) == 11
    assert res["best_accuracy"] == 1.0

    # Test strict Val-tuned weight selection transferred to independent Test set
    y_val = np.array([1, 0, 1, 0])
    pv_val = np.array([0.9, 0.1, 0.8, 0.2])
    pm_val = np.array([0.4, 0.6, 0.3, 0.7])  # val favors visual (w=1.0)
    res_sep = evaluate_late_fusion(
        p_vis, p_mot, y_true, p_vis_val=pv_val, p_motion_val=pm_val, y_val=y_val
    )
    assert res_sep["best_visual_weight"] >= 0.6
    assert res_sep["val_sample_count"] == 4
