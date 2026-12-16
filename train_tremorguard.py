"""Train TremorGuard from the Jie Hu Parkinson's Disease Tremor Dataset.

Uses the repository's per-raw-segment ``*-X.npy`` / ``*-Y.npy`` files, never
Dataset.csv. Source windows are already 128 by 3 and are not windowed again.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate

from tremorguard_features import AXES, SAMPLING_RATE_HZ, WINDOW_SIZE, extract_feature_matrix, feature_names

TEST_SIZE = 0.20
RANDOM_STATE = 42
DECISION_THRESHOLD = 0.50
SCRIPT_DIR = Path(__file__).resolve().parent
FEATURE_CACHE_PATH = SCRIPT_DIR / "tremorguard_feature_cache.npz"
IGNORED_DIRECTORY_NAMES = {".git", ".venv", "tremor_env", "__pycache__"}


def is_dataset_file(path: Path) -> bool:
    return not any(part in IGNORED_DIRECTORY_NAMES for part in path.parts)


def find_dataset_root(user_path: Path | None) -> Path:
    """Find the extracted dataset without relying on one folder spelling."""
    if user_path is not None:
        candidate = user_path.expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {candidate}")
        return candidate
    for name in ("Parkinson Disease", "Parkinson-s-Disease-Tremor-Dataset-main"):
        candidate = SCRIPT_DIR / name
        if candidate.is_dir():
            return candidate
    candidates = [path.parent for path in SCRIPT_DIR.rglob("*-X.npy") if is_dataset_file(path)]
    if not candidates:
        raise FileNotFoundError("Could not find Jie Hu dataset files. Pass --dataset-dir.")
    return Path(os.path.commonpath([str(path) for path in candidates]))


def matching_y_path(x_path: Path) -> Path | None:
    if x_path.name == "X.npy":
        return x_path.with_name("Y.npy")
    if x_path.name.endswith("-X.npy"):
        return x_path.with_name(x_path.name[:-6] + "-Y.npy")
    return None


def iter_x_paths(dataset_root: Path) -> Iterator[Path]:
    files = list(dataset_root.rglob("*-X.npy")) + list(dataset_root.rglob("X.npy"))
    yield from sorted({path for path in files if is_dataset_file(path)})


def read_pair(x_path: Path) -> tuple[Path, Path | None, np.ndarray | None, np.ndarray | None, str | None]:
    """Read one pair. Threads speed up the thousands of small OneDrive files."""
    y_path = matching_y_path(x_path)
    if y_path is None or not y_path.is_file():
        return x_path, y_path, None, None, f"Missing matching Y file for {x_path}"
    try:
        return x_path, y_path, np.load(x_path), np.load(y_path), None
    except Exception as exc:
        return x_path, y_path, None, None, f"Could not load {x_path}: {exc}"


def load_and_validate_dataset(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load all segments and stop if there are corrupted/missing/invalid files."""
    x_paths = list(iter_x_paths(dataset_root))
    if not x_paths:
        raise FileNotFoundError(f"No X.npy or *-X.npy files found under {dataset_root}")
    print(f"Found {len(x_paths)} candidate X/Y raw-segment pairs.")

    segments: list[np.ndarray] = []
    original_labels: list[np.ndarray] = []
    groups: list[str] = []
    source_stats: dict[str, Counter] = defaultdict(Counter)
    issues: list[str] = []
    # Do not mutate source files. Reading in a small thread pool cuts the cost
    # of opening 7,708 tiny .npy files from a synced Windows directory.
    with ThreadPoolExecutor(max_workers=12) as executor:
        loaded_pairs = executor.map(read_pair, x_paths)
        for number, (x_path, y_path, x_segment, y_segment, read_error) in enumerate(loaded_pairs, start=1):
            if read_error:
                issues.append(read_error)
                continue
            assert x_segment is not None and y_segment is not None and y_path is not None
            if x_segment.ndim != 3 or x_segment.shape[1:] != (WINDOW_SIZE, len(AXES)):
                issues.append(f"Unexpected X shape {x_segment.shape} in {x_path}")
                continue
            if y_segment.ndim != 1 or len(x_segment) != len(y_segment):
                issues.append(f"Mismatched X/Y lengths in {x_path}: {len(x_segment)} versus {y_segment.shape}")
                continue
            if not np.issubdtype(x_segment.dtype, np.number) or not np.isfinite(x_segment).all():
                issues.append(f"Non-numeric, NaN, or infinite sensor values in {x_path}")
                continue
            if not np.issubdtype(y_segment.dtype, np.number) or not np.isfinite(y_segment).all():
                issues.append(f"Non-numeric, NaN, or infinite labels in {y_path}")
                continue
            if not np.all(np.equal(y_segment, np.floor(y_segment))):
                issues.append(f"Non-integer labels in {y_path}")
                continue
            y_segment = y_segment.astype(np.int8, copy=False)
            invalid = np.unique(y_segment[~np.isin(y_segment, [0, 1, 2, 3])])
            if invalid.size:
                issues.append(f"Invalid labels {invalid.tolist()} in {y_path}")
                continue

            segments.append(x_segment.astype(np.float32, copy=False))
            original_labels.append(y_segment)
            group_id = str(x_path.relative_to(dataset_root).with_suffix(""))
            groups.extend([group_id] * len(y_segment))
            source = x_path.parent.name
            source_stats[source]["raw_segments"] += 1
            source_stats[source]["windows"] += len(y_segment)
            for label, count in Counter(y_segment.tolist()).items():
                source_stats[source][f"severity_{label}"] += count
            if number % 500 == 0 or number == len(x_paths):
                print(f"  validated {number}/{len(x_paths)} raw segments")

    if issues:
        raise ValueError(f"Dataset integrity check failed ({len(issues)} issue(s)). First issue(s):\n  " + "\n  ".join(issues[:10]))
    if not segments:
        raise ValueError("No valid raw segments were loaded.")
    x = np.concatenate(segments, axis=0)
    severity = np.concatenate(original_labels, axis=0)
    y = (severity > 0).astype(np.int8)
    group_array = np.asarray(groups, dtype=str)
    if len(x) != len(y) or len(y) != len(group_array):
        raise RuntimeError("Internal X/Y/group length mismatch after loading.")
    if len(np.unique(y)) != 2:
        raise ValueError(f"Binary labels need both classes; found {np.unique(y).tolist()}")
    report = {
        "dataset_root": str(dataset_root),
        "raw_segments": int(len(segments)),
        "windows": int(len(x)),
        "window_shape": list(x.shape[1:]),
        "original_label_counts": {str(k): int(v) for k, v in sorted(Counter(severity.tolist()).items())},
        "binary_label_counts": {str(k): int(v) for k, v in sorted(Counter(y.tolist()).items())},
        "source_statistics": {source: dict(values) for source, values in sorted(source_stats.items())},
        "integrity_issues": 0,
    }
    return x, y, group_array, report


def choose_group_holdout(y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A stable raw-segment holdout that contains both classes."""
    expected_positive_rate = float(np.mean(y))
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    splitter = GroupShuffleSplit(n_splits=50, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    for train_index, test_index in splitter.split(np.zeros(len(y)), y, groups):
        if len(np.unique(y[train_index])) != 2 or len(np.unique(y[test_index])) != 2:
            continue
        score = abs(len(test_index) / len(y) - TEST_SIZE) + abs(float(np.mean(y[test_index])) - expected_positive_rate)
        if best is None or score < best[0]:
            best = (score, train_index, test_index)
    if best is None:
        raise ValueError("Could not make a raw-segment test split containing both classes.")
    return best[1], best[2]


def make_model(n_estimators: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TremorGuard from the Jie Hu tremor dataset.")
    parser.add_argument("--dataset-dir", type=Path, help="Dataset root; default auto-discovers it beside this script")
    parser.add_argument("--reuse-feature-cache", action="store_true", help="Reuse a cache created by a prior full integrity check")
    args = parser.parse_args()
    print("=== TremorGuard training ===")
    if args.reuse_feature_cache:
        if not FEATURE_CACHE_PATH.is_file():
            raise FileNotFoundError(f"Feature cache not found: {FEATURE_CACHE_PATH}. Run without --reuse-feature-cache first.")
        print(f"Loading validated feature cache: {FEATURE_CACHE_PATH}")
        with np.load(FEATURE_CACHE_PATH, allow_pickle=False) as cache:
            features = cache["features"]
            labels = cache["labels"]
            groups = cache["groups"]
            dataset_report = json.loads(str(cache["dataset_report_json"].item()))
        if features.ndim != 2 or features.shape[1] != len(feature_names()) or len(features) != len(labels) or len(labels) != len(groups):
            raise ValueError("Feature cache has an unexpected shape; delete it and run without --reuse-feature-cache.")
        print(f"Cache contains {len(features)} validated windows from {len(np.unique(groups))} raw segments.")
    else:
        dataset_root = find_dataset_root(args.dataset_dir)
        print(f"Dataset root: {dataset_root}")
        print("Checking source arrays (already-windowed 128 x 3 data; no re-windowing)...")
        windows, labels, groups, dataset_report = load_and_validate_dataset(dataset_root)
        print(f"Validated {len(windows)} windows from {len(np.unique(groups))} raw segments.")
        print(f"Window shape: {windows.shape[1:]}; sampling rate: {SAMPLING_RATE_HZ} Hz")
        print(f"Binary class counts: {dict(sorted(Counter(labels.tolist()).items()))}")
        print("Extracting deterministic time/frequency features, including 4-7 Hz tremor-band power...")
        features = extract_feature_matrix(windows, SAMPLING_RATE_HZ)
        if not np.isfinite(features).all():
            raise ValueError("Feature extraction produced NaN or infinity.")
        np.savez(FEATURE_CACHE_PATH, features=features, labels=labels, groups=groups, dataset_report_json=json.dumps(dataset_report))
        print(f"Feature matrix: {features.shape}; saved validated cache: {FEATURE_CACHE_PATH}")

    train_index, test_index = choose_group_holdout(labels, groups)
    x_train, x_test = features[train_index], features[test_index]
    y_train, y_test = labels[train_index], labels[test_index]
    print(f"Using a raw-segment holdout: {len(x_train)} train / {len(x_test)} test windows; "
          f"{len(np.unique(groups[train_index]))} / {len(np.unique(groups[test_index]))} raw segments.")
    print("Training evaluation Random Forest (class_weight='balanced')...")
    evaluation_model = make_model(125)
    evaluation_model.fit(x_train, y_train)
    probabilities = evaluation_model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= DECISION_THRESHOLD).astype(np.int8)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_tremor": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_tremor": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_tremor": float(f1_score(y_test, predictions, zero_division=0)),
        "false_positives": int(fp),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negatives": int(fn), "true_positives": int(tp), "true_negatives": int(tn),
        "confusion_matrix": matrix.tolist(),
    }
    print("\n=== Genuine held-out raw-segment evaluation ===")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Tremor precision:  {metrics['precision_tremor']:.4f}")
    print(f"Tremor recall:     {metrics['recall_tremor']:.4f}")
    print(f"Tremor F1:         {metrics['f1_tremor']:.4f}")
    print(f"False positives:   {fp} (rate {metrics['false_positive_rate']:.4f})")
    print("Confusion matrix [true rows 0/1, predicted columns 0/1]:")
    print(matrix)
    report_text = classification_report(y_test, predictions, labels=[0, 1], target_names=["No tremor", "Tremor"], zero_division=0)
    print("Classification report:\n" + report_text)

    distinct_groups = len(np.unique(groups[train_index]))
    folds = min(3, distinct_groups)
    cv_results: dict[str, object] = {"folds": 0}
    if folds >= 2:
        print(f"Running {folds}-fold grouped cross-validation on the training partition...")
        scores = cross_validate(
            make_model(60), x_train, y_train, groups=groups[train_index], cv=GroupKFold(n_splits=folds),
            scoring={"accuracy": "accuracy", "precision_tremor": "precision", "recall_tremor": "recall", "f1_tremor": "f1"},
            n_jobs=1, error_score="raise",
        )
        cv_results = {"folds": folds}
        for name in ("accuracy", "precision_tremor", "recall_tremor", "f1_tremor"):
            values = scores[f"test_{name}"]
            cv_results[name] = [float(value) for value in values]
            print(f"CV {name}: {np.mean(values):.4f} +/- {np.std(values):.4f}")

    print("Refitting the final deployment model on all validated windows...")
    final_model = make_model(200)
    final_model.fit(features, labels)
    model_path = SCRIPT_DIR / "tremorguard_model.pkl"
    evaluation_path = SCRIPT_DIR / "tremorguard_evaluation.json"
    bundle = {
        "model": final_model, "sampling_rate_hz": SAMPLING_RATE_HZ, "window_size": WINDOW_SIZE,
        "axes": list(AXES), "feature_names": feature_names(), "feature_count": int(features.shape[1]),
        "decision_threshold": DECISION_THRESHOLD, "classes": {"0": "No tremor", "1": "Tremor"},
        "training_dataset": "Jie Hu Parkinson's Disease Tremor Dataset",
        "split_strategy": "raw-segment GroupShuffleSplit; a raw segment never appears in both partitions",
    }
    joblib.dump(bundle, model_path)
    evaluation = {
        "dataset": dataset_report,
        "holdout": {"strategy": bundle["split_strategy"], "train_windows": int(len(train_index)),
                    "test_windows": int(len(test_index)), "train_raw_segments": int(len(np.unique(groups[train_index])),),
                    "test_raw_segments": int(len(np.unique(groups[test_index]))), "metrics": metrics,
                    "classification_report": classification_report(y_test, predictions, labels=[0, 1], target_names=["No tremor", "Tremor"], output_dict=True, zero_division=0)},
        "cross_validation_training_partition": cv_results,
        "deployment_model": "Refit on all validated windows after held-out evaluation.",
        "limitation": "Published files identify raw segments but do not expose a participant identifier. This prevents within-raw-segment leakage, but is not participant-held-out evaluation.",
    }
    evaluation_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(f"Saved final deployment model: {model_path}")
    print(f"Saved reproducible evaluation report: {evaluation_path}")
    print("Use infer_tremorguard.py for 128-row AccX/AccY/AccZ MPU6050 CSV windows; it performs no motor action.")


if __name__ == "__main__":
    main()
