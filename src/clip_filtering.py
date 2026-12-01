
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    roc_auc_score
)

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

INPUT_PATH = "data/processed/clip_scores.csv"
OUTPUT_PATH = "data/processed/filtered_captions.csv"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_STATE = 42

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading CLIP scores...")

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "noisy_clip_score",
    "split",
    "is_corrupted",
    "corruption_type"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df = df.dropna(subset=["noisy_clip_score"]).copy()

df["noisy_clip_score"] = pd.to_numeric(
    df["noisy_clip_score"], errors="coerce"
)

df = df.dropna(subset=["noisy_clip_score"]).copy()

print(f"Total usable pairs: {len(df)}")
print("\nSplit distribution:")
print(df["split"].value_counts())

# --------------------------------------------------
# 3. FIT GMM ON TRAINING DATA ONLY
# --------------------------------------------------

print("\nFitting 3-component Gaussian Mixture Model...")

train = df[df["split"] == "train"].copy()

X_train = train[["noisy_clip_score"]].values

gmm = GaussianMixture(
    n_components=3,
    covariance_type="full",
    random_state=RANDOM_STATE,
    n_init=5
)

gmm.fit(X_train)

# Sort components by their mean CLIP score.
# Lowest = DISCARD, middle = REPAIR, highest = KEEP.

component_order = np.argsort(gmm.means_.flatten())

component_labels = {
    component_order[0]: "DISCARD",
    component_order[1]: "REPAIR",
    component_order[2]: "KEEP"
}

print("\nLearned GMM components:")

for component in component_order:
    print(
        f"{component_labels[component]}: "
        f"mean score = {gmm.means_[component][0]:.4f}"
    )

# --------------------------------------------------
# 4. CLASSIFY ALL SPLITS
# --------------------------------------------------

print("\nClassifying captions...")

X_all = df[["noisy_clip_score"]].values

predicted_components = gmm.predict(X_all)

df["gmm_component"] = predicted_components

df["filter_decision"] = [
    component_labels[c] for c in predicted_components
]

# --------------------------------------------------
# 5. EVALUATE ON VALIDATION AND TEST DATA
# --------------------------------------------------

# Our synthetic ground truth:
# 0 = clean
# 1 = deliberately corrupted

df["true_corrupted"] = (
    df["is_corrupted"].astype(int)
)

# KEEP means predicted clean.
# REPAIR and DISCARD mean predicted corrupted.

df["predicted_corrupted"] = (
    df["filter_decision"] != "KEEP"
).astype(int)

for split_name in ["validation", "test"]:

    subset = df[df["split"] == split_name]

    y_true = subset["true_corrupted"]
    y_pred = subset["predicted_corrupted"]

    print(f"\n{'=' * 50}")
    print(f"{split_name.upper()} EVALUATION")
    print(f"{'=' * 50}")

    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Clean", "Corrupted"],
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    if y_true.nunique() == 2:
        probabilities = 1 - gmm.predict_proba(
            subset[["noisy_clip_score"]].values
        )[:, component_order[2]]

        print(
            "ROC-AUC:",
            round(roc_auc_score(y_true, probabilities), 4)
        )

# --------------------------------------------------
# 6. DECISION COUNTS
# --------------------------------------------------

print(f"\n{'=' * 50}")
print("FILTERING DECISION COUNTS")
print(f"{'=' * 50}")

print(
    pd.crosstab(
        df["split"],
        df["filter_decision"]
    )
)

# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print(f"\nSaved filtered dataset to: {OUTPUT_PATH}")

# --------------------------------------------------
# 8. VISUALIZE SCORE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for split_name in ["train", "validation", "test"]:
    subset = df[df["split"] == split_name]

    plt.hist(
        subset["noisy_clip_score"],
        bins=40,
        alpha=0.4,
        label=split_name
    )

plt.xlabel("Noisy CLIP Similarity Score")
plt.ylabel("Number of Caption Pairs")
plt.title("CLIP Score Distribution Across Dataset Splits")
plt.legend()
plt.tight_layout()

plot_path = os.path.join(
    RESULTS_DIR,
    "clip_score_distribution.png"
)

plt.savefig(plot_path, dpi=300)
plt.close()

print(f"Saved score distribution plot to: {plot_path}")

print("\nCLIP FILTERING COMPLETED!")
