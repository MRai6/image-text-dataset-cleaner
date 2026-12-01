
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


from text_anomaly_detection import analyze_caption


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "filtered_captions.csv"
OUTPUT_PATH = ROOT / "results" / "text_anomaly_results.csv"


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    required = [
        "original_caption",
        "noisy_caption",
        "corruption_type",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Evaluate only corruption types this detector targets.
    # Caption swaps are excluded because this detector is not
    # designed to identify semantic image-caption mismatches.
    evaluation_df = df[
        df["corruption_type"].isin(
            ["clean", "junk_insertion", "truncation"]
        )
    ].copy()

    print(f"Total evaluated pairs: {len(evaluation_df)}")

    predictions = []
    anomaly_types = []

    for _, row in evaluation_df.iterrows():

        result = analyze_caption(
            row["noisy_caption"],
            row["original_caption"],
        )

        predictions.append(int(result["has_anomaly"]))
        anomaly_types.append(
            ", ".join(result["anomaly_types"])
            if result["anomaly_types"]
            else "none"
        )

    evaluation_df["predicted_anomaly"] = predictions
    evaluation_df["detected_anomalies"] = anomaly_types

    # Ground truth: clean = 0; targeted corruptions = 1.
    evaluation_df["actual_anomaly"] = (
        evaluation_df["corruption_type"] != "clean"
    ).astype(int)

    y_true = evaluation_df["actual_anomaly"]
    y_pred = evaluation_df["predicted_anomaly"]

    print("\n========== TEXT ANOMALY EVALUATION ==========")

    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(
        f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}"
    )
    print(
        f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}"
    )
    print(f"F1 Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Clean", "Corrupted"],
            zero_division=0,
        )
    )

    print("\nDetection by corruption type:")

    print(
        evaluation_df.groupby("corruption_type")[
            "predicted_anomaly"
        ].agg(["count", "sum", "mean"])
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    evaluation_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nDetailed results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
