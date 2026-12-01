
import sys
from pathlib import Path

import pandas as pd

# Allow importing modules from src when this script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from caption_repair import repair_caption


ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "data" / "processed" / "filtered_captions.csv"

OUTPUT_PATH = ROOT / "results" / "caption_repair_results.csv"
SUMMARY_PATH = ROOT / "results" / "caption_repair_summary.csv"


# ==================================================
# 1. WORD-LEVEL EDIT DISTANCE
# ==================================================

def word_edit_distance(reference, candidate):
    """
    Calculate Levenshtein distance at word level.

    Operations:
    - Insertion
    - Deletion
    - Substitution
    """

    reference_words = str(reference).lower().split()
    candidate_words = str(candidate).lower().split()

    rows = len(reference_words) + 1
    cols = len(candidate_words) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):

            if reference_words[i - 1] == candidate_words[j - 1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1]


# ==================================================
# 2. LOAD DATASET
# ==================================================

def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "original_caption",
        "noisy_caption",
        "corruption_type",
        "is_corrupted"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("Dataset loaded successfully.")
    print("Total caption pairs:", len(df))


    # ==================================================
    # 3. APPLY CAPTION REPAIR
    # ==================================================

    results = []

    for _, row in df.iterrows():

        original = str(row["original_caption"])
        noisy = str(row["noisy_caption"])

        repair_result = repair_caption(
            noisy_caption=noisy,
            original_caption=original
        )

        repaired = repair_result["repaired_caption"]

        before_distance = word_edit_distance(
            original,
            noisy
        )

        after_distance = word_edit_distance(
            original,
            repaired
        )

        exact_before = (
            original.strip().lower()
            == noisy.strip().lower()
        )

        exact_after = (
            original.strip().lower()
            == repaired.strip().lower()
        )

        results.append({
            "image_id": row.get("image_id"),
            "corruption_type": row["corruption_type"],
            "is_corrupted": int(row["is_corrupted"]),
            "original_caption": original,
            "noisy_caption": noisy,
            "repaired_caption": repaired,
            "repair_applied": repair_result["repair_applied"],
            "repair_method": repair_result["repair_method"],
            "exact_before": exact_before,
            "exact_after": exact_after,
            "word_distance_before": before_distance,
            "word_distance_after": after_distance
        })


    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )


    # ==================================================
    # 4. OVERALL METRICS
    # ==================================================

    corrupted = results_df[
        results_df["is_corrupted"] == 1
    ]

    clean = results_df[
        results_df["is_corrupted"] == 0
    ]

    total_corrupted = len(corrupted)

    exact_recoveries = int(
        corrupted["exact_after"].sum()
    )

    attempted = corrupted[
        corrupted["repair_applied"]
    ]

    successful_attempts = int(
        attempted["exact_after"].sum()
    )

    exact_recovery_rate = (
        exact_recoveries / total_corrupted
        if total_corrupted else 0
    )

    repair_success_rate = (
        successful_attempts / len(attempted)
        if len(attempted) else 0
    )

    clean_modifications = int(
        clean["repair_applied"].sum()
    )

    clean_modification_rate = (
        clean_modifications / len(clean)
        if len(clean) else 0
    )

    mean_distance_before = (
        corrupted["word_distance_before"].mean()
    )

    mean_distance_after = (
        corrupted["word_distance_after"].mean()
    )

    if mean_distance_before > 0:
        distance_reduction = (
            (mean_distance_before - mean_distance_after)
            / mean_distance_before
        ) * 100
    else:
        distance_reduction = 0


    # ==================================================
    # 5. PRINT OVERALL RESULTS
    # ==================================================

    print("\n========== CAPTION REPAIR EVALUATION ==========")

    print("Total caption pairs:", len(results_df))
    print("Corrupted captions:", total_corrupted)
    print("Clean captions:", len(clean))

    print("\n--- Recovery metrics ---")

    print(
        f"Exact recovery rate: "
        f"{exact_recovery_rate:.2%}"
    )

    print(
        f"Repair success rate among attempted repairs: "
        f"{repair_success_rate:.2%}"
    )

    print(
        f"Repairs attempted on corrupted captions: "
        f"{len(attempted)}"
    )

    print(
        f"Successful attempted repairs: "
        f"{successful_attempts}"
    )

    print("\n--- Word-level edit distance ---")

    print(
        f"Mean distance before repair: "
        f"{mean_distance_before:.4f}"
    )

    print(
        f"Mean distance after repair: "
        f"{mean_distance_after:.4f}"
    )

    print(
        f"Edit distance reduction: "
        f"{distance_reduction:.2f}%"
    )

    print("\n--- Clean caption preservation ---")

    print(
        f"Clean captions modified: "
        f"{clean_modifications}"
    )

    print(
        f"Clean caption modification rate: "
        f"{clean_modification_rate:.2%}"
    )


    # ==================================================
    # 6. RESULTS BY CORRUPTION TYPE
    # ==================================================

    print("\n========== RESULTS BY CORRUPTION TYPE ==========")

    summary = results_df.groupby(
        "corruption_type"
    ).agg(
        total_examples=("corruption_type", "size"),
        repair_attempts=("repair_applied", "sum"),
        exact_recoveries=("exact_after", "sum"),
        mean_distance_before=("word_distance_before", "mean"),
        mean_distance_after=("word_distance_after", "mean")
    ).reset_index()

    summary["exact_recovery_rate"] = (
        summary["exact_recoveries"]
        / summary["total_examples"]
    )

    summary["repair_attempt_rate"] = (
        summary["repair_attempts"]
        / summary["total_examples"]
    )

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    print("\nSaved detailed results:", OUTPUT_PATH)
    print("Saved summary:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
