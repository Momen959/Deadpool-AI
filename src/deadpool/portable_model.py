"""Version-independent evaluator and exporter for Stage A's calibrated Random Forest pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deadpool_features import add_features


class PortableChampionPipeline:
    """Exact NumPy evaluator matching the Stage A CalibratedClassifierCV(Pipeline) output."""

    def __init__(self, metadata: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        self.metadata = metadata
        self.num_features: list[str] = list(metadata["num_features"])
        self.cat_features: list[str] = list(metadata["cat_features"])
        self.categories: dict[str, list[str]] = {
            col: list(cats) for col, cats in metadata["categories"].items()
        }
        self.ohe_feature_names: list[str] = list(metadata["ohe_feature_names"])
        self.n_folds: int = int(metadata["n_folds"])
        self.n_trees_per_fold: int = int(metadata["n_trees_per_fold"])
        self.max_depth: int = int(metadata["max_depth"])
        self.feature_importances_: np.ndarray = arrays["feature_importances"]

        self.num_medians = arrays["num_medians"]
        self.num_caps = arrays["num_caps"]
        self.num_mean = arrays["num_mean"]
        self.num_scale = arrays["num_scale"]
        self.tree_roots = arrays["tree_roots"]
        self.children_left = arrays["children_left"]
        self.children_right = arrays["children_right"]
        self.tree_feature = arrays["tree_feature"]
        self.tree_threshold = arrays["tree_threshold"]
        self.leaf_prob = arrays["leaf_prob"]
        self.iso_x = arrays["iso_x"]
        self.iso_y = arrays["iso_y"]
        self.iso_lens = arrays["iso_lens"]

        self._cat_index = {
            col: {val: idx for idx, val in enumerate(cats)}
            for col, cats in self.categories.items()
        }
        self._ohe_width = sum(len(cats) for cats in self.categories.values())

    @classmethod
    def load(cls, npz_path: Path, json_path: Path) -> PortableChampionPipeline:
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as data:
            arrays = {key: data[key] for key in data.files}
        return cls(metadata=metadata, arrays=arrays)

    def _encode_categoricals(self, df: pd.DataFrame) -> np.ndarray:
        n_rows = len(df)
        ohe = np.zeros((n_rows, self._ohe_width), dtype=np.float64)
        offset = 0
        for col in self.cat_features:
            cats = self.categories[col]
            mapping = self._cat_index[col]
            if col in df.columns:
                series = df[col].fillna("Unknown")
                for row_idx, val in enumerate(series):
                    cat_idx = mapping.get(str(val))
                    if cat_idx is not None:
                        ohe[row_idx, offset + cat_idx] = 1.0
            offset += len(cats)
        return ohe

    def _predict_forest(self, X_f32: np.ndarray, fold: int) -> np.ndarray:
        n_rows = X_f32.shape[0]
        nodes = np.broadcast_to(self.tree_roots[fold], (n_rows, self.n_trees_per_fold)).copy()
        row_ids = np.arange(n_rows)[:, None]

        for _ in range(self.max_depth):
            feat = self.tree_feature[nodes]
            internal = feat >= 0
            if not internal.any():
                break
            r_idx, t_idx = np.nonzero(internal)
            cur_nodes = nodes[r_idx, t_idx]
            cur_feats = feat[r_idx, t_idx]
            go_left = X_f32[r_idx, cur_feats] <= self.tree_threshold[cur_nodes]
            nodes[r_idx, t_idx] = np.where(
                go_left,
                self.children_left[cur_nodes],
                self.children_right[cur_nodes],
            )

        _ = row_ids
        return self.leaf_prob[nodes].mean(axis=1)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        featured = add_features(df)
        X_num_raw = featured[self.num_features].to_numpy(dtype=np.float64)
        X_cat = self._encode_categoricals(featured)

        fold_probs = np.zeros((self.n_folds, len(featured)), dtype=np.float64)
        for fold in range(self.n_folds):
            X_num = X_num_raw.copy()
            nan_mask = np.isnan(X_num)
            if nan_mask.any():
                _, col_idx = np.nonzero(nan_mask)
                X_num[nan_mask] = self.num_medians[fold, col_idx]
            X_num = np.minimum(X_num, self.num_caps[fold])
            X_num = (X_num - self.num_mean[fold]) / self.num_scale[fold]

            X_full = np.hstack([X_num, X_cat]).astype(np.float32)
            raw_rf_p = self._predict_forest(X_full, fold)
            iso_len = int(self.iso_lens[fold])
            fold_probs[fold] = np.interp(
                raw_rf_p,
                self.iso_x[fold, :iso_len],
                self.iso_y[fold, :iso_len],
            )

        p1 = fold_probs.mean(axis=0)
        return np.column_stack([1.0 - p1, p1])
