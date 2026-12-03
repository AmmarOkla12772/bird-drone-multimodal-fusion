"""Kinematic trajectory Random Forest classifier and feature importance analysis."""

from __future__ import annotations
from typing import Dict, Any, List, Optional
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from bird_drone.motion.features import FEATURE_NAMES


class KinematicRandomForestClassifier:
    """Random Forest classifier operating on resolution-invariant 2D trajectory dynamics."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: Optional[int] = 12,
        min_samples_split: int = 5,
        random_state: int = 42,
        feature_names: Optional[List[str]] = None,
    ):
        self.feature_names = list(feature_names) if feature_names is not None else list(FEATURE_NAMES)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced",
        )
        self.is_fitted = False

    def _prepare_X(self, df: pd.DataFrame) -> np.ndarray:
        """Extract writable float64 feature matrix with NaN/Inf sanitization."""
        X = np.array(df[self.feature_names].values, dtype=np.float64, copy=True)
        return np.nan_to_num(X, nan=0.0, posinf=1e4, neginf=-1e4)

    def fit(self, train_df: pd.DataFrame) -> "KinematicRandomForestClassifier":
        """Fit Random Forest strictly on training trajectory features."""
        X_train = self._prepare_X(train_df)
        y_train = np.array(train_df["canonical_class_id"].values, dtype=int)
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def tune_and_fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        depth_grid: Optional[List[Optional[int]]] = None,
    ) -> int:
        """Select optimal max_depth strictly on validation Macro-F1, then retain best fitted model."""
        grid = depth_grid or [8, 10, 12, 16]
        X_train = self._prepare_X(train_df)
        y_train = np.array(train_df["canonical_class_id"].values, dtype=int)
        X_val = self._prepare_X(val_df)
        y_val = np.array(val_df["canonical_class_id"].values, dtype=int)

        best_f1 = -1.0
        best_model = None
        best_depth = self.max_depth

        for d in grid:
            cand = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=d,
                min_samples_split=self.min_samples_split,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight="balanced",
            )
            cand.fit(X_train, y_train)
            val_preds = cand.predict(X_val)
            _, _, f1, _ = precision_recall_fscore_support(
                y_val, val_preds, average="macro", zero_division=0
            )
            if f1 > best_f1:
                best_f1 = f1
                best_model = cand
                best_depth = d

        self.model = best_model
        self.max_depth = best_depth
        self.is_fitted = True
        return best_depth

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict binary class labels (0=bird, 1=drone)."""
        return self.model.predict(self._prepare_X(df))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities [P(bird), P(drone)]."""
        return self.model.predict_proba(self._prepare_X(df))

    def evaluate(self, test_df: pd.DataFrame) -> Dict[str, Any]:
        """Comprehensive evaluation on an independent validation or test partition."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before evaluation.")

        X_test = self._prepare_X(test_df)
        y_test = np.array(test_df["canonical_class_id"].values, dtype=int)

        preds = self.model.predict(X_test)
        probas = self.model.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, preds))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="macro", zero_division=0
        )
        per_prec, per_rec, per_f1, _ = precision_recall_fscore_support(
            y_test, preds, labels=[0, 1], average=None, zero_division=0
        )
        cm = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()
        try:
            auc = float(roc_auc_score(y_test, probas))
        except Exception:
            auc = 0.5

        importances = self.model.feature_importances_
        feature_importance_list = sorted(
            [
                {"feature": name, "importance": float(imp)}
                for name, imp in zip(self.feature_names, importances)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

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
            "sample_count_test": int(len(test_df)),
            "max_depth": self.max_depth,
            "feature_importances": feature_importance_list,
            "classification_report": classification_report(
                y_test, preds, labels=[0, 1], target_names=["bird", "drone"], output_dict=True, zero_division=0
            ),
        }

    def save(self, filepath: Path | str) -> None:
        """Serialize model weights and feature names to disk."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names, "max_depth": self.max_depth}, str(path))

    @classmethod
    def load(cls, filepath: Path | str) -> "KinematicRandomForestClassifier":
        """Load trained model from disk."""
        obj = joblib.load(str(filepath))
        if isinstance(obj, dict) and "model" in obj:
            clf = cls(feature_names=obj.get("feature_names"), max_depth=obj.get("max_depth"))
            clf.model = obj["model"]
        else:
            clf = cls()
            clf.model = obj
        clf.is_fitted = True
        return clf
