
print("TREMORGUARD RELAXED TEST", flush=True)

import pandas as pd
import numpy as np
import joblib
import traceback

try:
    # Load recording
    print("\n1. Loading relaxed recording...")
    df = pd.read_csv("relaxed.csv")

    # Load saved model package
    print("2. Loading trained model...")
    package = joblib.load("tremorguard_model.pkl")

    model = package["model"]
    threshold = package["decision_threshold"]
    window_size = package["window_size"]

    print("Window size:", window_size)
    print("Decision threshold:", threshold)
    print("Expected features:", package["feature_count"])

    # Verify sampling rate
    timestamps = df["Time_us"].to_numpy()
    intervals = np.diff(timestamps) / 1_000_000
    measured_rate = 1 / np.mean(intervals)

    print("Measured sampling rate:", round(measured_rate, 2), "Hz")

    if abs(measured_rate - package["sampling_rate_hz"]) > 1:
        raise ValueError("Sampling rate does not match model!")

    from tremorguard_features import extract_features

    predictions = []
    probabilities = []

    print("\n3. Testing recording...")

    for start in range(0, len(df) - window_size + 1, 100):

        window = df.iloc[start:start + window_size]

        acc = window[package["axes"]].to_numpy()

        features = extract_features(acc)

        features = np.asarray(features)

        if features.ndim == 1:
            features = features.reshape(1, -1)

        if features.shape[1] != package["feature_count"]:
            raise ValueError(
                f"Feature mismatch: got {features.shape[1]}, "
                f"expected {package['feature_count']}"
            )

        # Get probability of tremor (class 1)
        class_index = list(model.classes_).index(1)

        probability = model.predict_proba(features)[0][class_index]

        prediction = int(probability >= threshold)

        predictions.append(prediction)
        probabilities.append(probability)

    # Results
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)

    print("\n========== RESULTS ==========")
    print("Windows tested:", len(predictions))
    print("No tremor:", np.sum(predictions == 0))
    print("Tremor:", np.sum(predictions == 1))

    print(
        "Stationary false-positive rate:",
        round(np.mean(predictions == 1) * 100, 2),
        "%"
    )

    print(
        "Average tremor probability:",
        round(np.mean(probabilities) * 100, 2),
        "%"
    )

    print("\nTEST COMPLETED")

except Exception:
    traceback.print_exc()
