"""Export Stage A champion_pipeline.joblib into a version-independent NumPy/JSON bundle."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deadpool.config import get_settings  # noqa: E402


def export_portable_champion() -> tuple[Path, Path]:
    settings = get_settings()
    cfg = joblib.load(settings.champion_config_path)
    pipe = joblib.load(settings.champion_pipeline_path)

    num_features = list(cfg["num_features"])
    cat_features = list(cfg["cat_features"])
    folds = pipe.calibrated_classifiers_
    n_folds = len(folds)
    n_trees = len(folds[0].estimator.named_steps["model"].estimators_)

    num_medians = np.zeros((n_folds, len(num_features)), dtype=np.float64)
    num_caps = np.zeros((n_folds, len(num_features)), dtype=np.float64)
    num_mean = np.zeros((n_folds, len(num_features)), dtype=np.float64)
    num_scale = np.zeros((n_folds, len(num_features)), dtype=np.float64)
    feature_importances = []

    tree_roots = np.zeros((n_folds, n_trees), dtype=np.int32)
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    feat_parts: list[np.ndarray] = []
    thresh_parts: list[np.ndarray] = []
    leaf_parts: list[np.ndarray] = []
    iso_x_list: list[np.ndarray] = []
    iso_y_list: list[np.ndarray] = []

    categories: dict[str, list[str]] = {}
    ohe_feature_names: list[str] = []
    max_depth = 0
    node_offset = 0

    for f_idx, cc in enumerate(folds):
        prep = cc.estimator.named_steps["prep"]
        num_pipe = prep.named_transformers_["num"]
        cat_pipe = prep.named_transformers_["cat"]
        rf = cc.estimator.named_steps["model"]
        iso = cc.calibrators[0]

        num_medians[f_idx] = np.asarray(num_pipe.named_steps["fill"].statistics_, dtype=np.float64)
        num_caps[f_idx] = np.asarray(num_pipe.named_steps["cap"].caps_, dtype=np.float64)
        num_mean[f_idx] = np.asarray(num_pipe.named_steps["scale"].mean_, dtype=np.float64)
        num_scale[f_idx] = np.asarray(num_pipe.named_steps["scale"].scale_, dtype=np.float64)
        feature_importances.append(np.asarray(rf.feature_importances_, dtype=np.float64))

        if f_idx == 0:
            ohe = cat_pipe.named_steps["onehot"]
            ohe_feature_names = [str(x) for x in ohe.get_feature_names_out(cat_features)]
            categories = {col: [str(v) for v in cats] for col, cats in zip(cat_features, ohe.categories_)}

        iso_x_list.append(np.asarray(iso.X_thresholds_, dtype=np.float64))
        iso_y_list.append(np.asarray(iso.y_thresholds_, dtype=np.float64))

        for t_idx, est in enumerate(rf.estimators_):
            tr = est.tree_
            max_depth = max(max_depth, int(tr.max_depth))
            tree_roots[f_idx, t_idx] = node_offset

            c_left = tr.children_left.astype(np.int32)
            c_right = tr.children_right.astype(np.int32)
            left_parts.append(np.where(c_left >= 0, c_left + node_offset, -1))
            right_parts.append(np.where(c_right >= 0, c_right + node_offset, -1))
            feat_parts.append(tr.feature.astype(np.int16))
            thresh_parts.append(tr.threshold.astype(np.float64))

            # Binary class 1 probability per node
            counts = tr.value[:, 0, :]
            totals = np.maximum(counts.sum(axis=1), 1e-12)
            leaf_parts.append((counts[:, 1] / totals).astype(np.float64))

            node_offset += int(tr.node_count)

    max_iso_len = max(len(arr) for arr in iso_x_list)
    iso_x = np.zeros((n_folds, max_iso_len), dtype=np.float64)
    iso_y = np.zeros((n_folds, max_iso_len), dtype=np.float64)
    iso_lens = np.zeros(n_folds, dtype=np.int32)
    for f_idx, (ix, iy) in enumerate(zip(iso_x_list, iso_y_list)):
        iso_lens[f_idx] = len(ix)
        iso_x[f_idx, : len(ix)] = ix
        iso_y[f_idx, : len(iy)] = iy

    npz_path = settings.models_dir / "champion_portable.npz"
    json_path = settings.models_dir / "champion_portable.json"

    np.savez_compressed(
        npz_path,
        num_medians=num_medians,
        num_caps=num_caps,
        num_mean=num_mean,
        num_scale=num_scale,
        feature_importances=np.mean(feature_importances, axis=0),
        tree_roots=tree_roots,
        children_left=np.concatenate(left_parts),
        children_right=np.concatenate(right_parts),
        tree_feature=np.concatenate(feat_parts),
        tree_threshold=np.concatenate(thresh_parts),
        leaf_prob=np.concatenate(leaf_parts),
        iso_x=iso_x,
        iso_y=iso_y,
        iso_lens=iso_lens,
    )

    meta = {
        "champion": str(cfg["champion"]),
        "calibration": str(cfg["calibration"]),
        "threshold": float(cfg["threshold"]),
        "precision_floor": float(cfg["precision_floor"]),
        "num_features": num_features,
        "cat_features": cat_features,
        "categories": categories,
        "ohe_feature_names": ohe_feature_names,
        "n_folds": n_folds,
        "n_trees_per_fold": n_trees,
        "max_depth": max_depth,
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {npz_path} ({npz_path.stat().st_size / 1_048_576:.2f} MB) and {json_path}")
    return npz_path, json_path


if __name__ == "__main__":
    export_portable_champion()
