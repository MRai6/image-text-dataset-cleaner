
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve
)


ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "data" / "processed" / "filtered_captions.csv"

OUTPUT_PATH = ROOT / "results" / "swap_detection_results.csv"


# ==================================================
# 1. LOAD DATA
# ==================================================

def main():

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "noisy_clip_score",
        "corruption_type",
        "split"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["noisy_clip_score"] = pd.to_numeric(
        df["noisy_clip_score"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["noisy_clip_score", "corruption_type", "split"]
    )

    # Swap = positive class (1).
    df["is_swap"] = (
        df["corruption_type"] == "swap"
    ).astype(int)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()

    print("Dataset loaded.")
    print("Total examples:", len(df))
    print("Training examples:", len(train_df))
    print("Validation examples:", len(val_df))
    print("Test examples:", len(test_df))

    print("\nSwap distribution:")
    print(df.groupby(
        ["split", "corruption_type"]
    ).size().to_string())

    if val_df["is_swap"].nunique() < 2:
        raise ValueError("Validation split must contain both classes.")

    if test_df["is_swap"].nunique() < 2:
        raise ValueError("Test split must contain both classes.")


    # ==================================================
    # 2. CALIBRATE THRESHOLD ON VALIDATION DATA
    # ==================================================

    y_val = val_df["is_swap"].to_numpy()

    # Lower CLIP scores indicate greater mismatch likelihood.
    # Negating scores makes larger values indicate greater
    # likelihood of belonging to the positive (swap) class.

    val_scores = -val_df["noisy_clip_score"].to_numpy()

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        val_scores
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))

    # Convert the threshold back to the original CLIP scale.
    threshold = -thresholds[best_index]

    print("\n========== VALIDATION THRESHOLD ==========")
    print(f"Selected CLIP threshold: {threshold:.6f}")
    print(f"Validation F1: {f1_values[best_index]:.4f}")


    # ==================================================
    # 3. EVALUATE ON UNTOUCHED TEST DATA
    # ==================================================

    y_test = test_df["is_swap"].to_numpy()

    test_scores = test_df["noisy_clip_score"].to_numpy()

    # A score at or below the threshold is predicted as a swap.
    y_pred = (test_scores <= threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)

    precision_test = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall_test = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1_test = f1_score(
        y_test, y_pred, zero_division=0
    )

    cm = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    auc = roc_auc_score(
        y_test,
        -test_scores
    )


    # ==================================================
    # 4. DISPLAY RESULTS
    # ==================================================

    print("\n========== SWAP DETECTION TEST RESULTS ==========")

    print(f"Threshold: {threshold:.6f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision_test:.4f}")
    print(f"Recall: {recall_test:.4f}")
    print(f"F1 Score: {f1_test:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nInterpretation:")
    print("True Negatives:", cm[0, 0])
    print("False Positives:", cm[0, 1])
    print("False Negatives:", cm[1, 0])
    print("True Positives:", cm[1, 1])


    # ==================================================
    # 5. SAVE PREDICTIONS
    # ==================================================

    test_df["predicted_swap"] = y_pred

    test_df["swap_detection_status"] = np.where(
        test_df["predicted_swap"] == 1,
        "POTENTIAL_SWAP",
        "NO_SWAP_DETECTED"
    )

    test_df["swap_threshold"] = threshold

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    test_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nSaved test predictions:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
