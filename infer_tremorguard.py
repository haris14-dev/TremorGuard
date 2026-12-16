"""Run TremorGuard inference on one ESP32/MPU6050 128-reading window.

Input CSV must have AccX, AccY, AccZ columns (case-insensitive).  It prints a
binary decision and tremor probability; it never controls a vibration motor.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from tremorguard_features import AXES, SAMPLING_RATE_HZ, WINDOW_SIZE, extract_features


def load_mpu6050_csv(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV must include a header with AccX, AccY, AccZ columns.")
        lookup = {name.strip().lower(): name for name in reader.fieldnames}
        missing = [axis for axis in AXES if axis.lower() not in lookup]
        if missing:
            raise ValueError(f"Missing required MPU6050 columns: {', '.join(missing)}")
        rows = [[float(row[lookup[axis.lower()]]) for axis in AXES] for row in reader]
    window = np.asarray(rows, dtype=np.float64)
    if window.shape != (WINDOW_SIZE, 3):
        raise ValueError(f"Expected exactly {WINDOW_SIZE} readings; got {window.shape}.")
    return window


def predict_window(window: np.ndarray, model_path: Path) -> dict[str, float | int | str]:
    bundle = joblib.load(model_path)
    if bundle.get("sampling_rate_hz") != SAMPLING_RATE_HZ or bundle.get("window_size") != WINDOW_SIZE:
        raise ValueError("Model configuration does not match this inference script.")
    feature_vector = extract_features(window, SAMPLING_RATE_HZ).reshape(1, -1)
    if feature_vector.shape[1] != bundle["feature_count"]:
        raise ValueError("Feature count mismatch; use the matching training/inference scripts.")
    probability = float(bundle["model"].predict_proba(feature_vector)[0, 1])
    prediction = int(probability >= bundle.get("decision_threshold", 0.5))
    return {
        "prediction": prediction,
        "label": "Tremor" if prediction else "No tremor",
        "tremor_probability": probability,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer tremor from a 128-reading MPU6050 CSV window.")
    parser.add_argument("csv_window", type=Path, help="CSV with AccX, AccY, AccZ columns")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("tremorguard_model.pkl"))
    args = parser.parse_args()
    result = predict_window(load_mpu6050_csv(args.csv_window), args.model)
    print(f"Prediction: {result['label']} ({result['prediction']})")
    print(f"Tremor probability: {result['tremor_probability']:.4f}")
    print("No motor action is performed by this script.")


if __name__ == "__main__":
    main()
