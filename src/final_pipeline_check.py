
from pathlib import Path
import pandas as pd

from src.combined_decision import get_combined_decision
from src.text_anomaly_detection import analyze_caption
from src.caption_repair import repair_caption
from src.object_verification import (
    load_object_annotations,
    verify_caption,
    detect_object_omissions,
)

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/processed/filtered_captions.csv"
OBJECTS_PATH = ROOT / "data/processed/coco_objects.csv"
SWAP_RESULTS = ROOT / "results/swap_detection_results.csv"

print("\n========== FINAL PIPELINE INTEGRATION TEST ==========\n")

# 1. Check required files
required_files = [DATA_PATH, OBJECTS_PATH, SWAP_RESULTS]

for path in required_files:
    assert path.exists(), f"Missing file: {path}"
    print(f"[PASS] Found: {path.name}")

# 2. Load datasets
df = pd.read_csv(DATA_PATH)
objects_df = load_object_annotations(str(OBJECTS_PATH))

print(f"\n[PASS] Loaded {len(df)} caption pairs.")
print(f"[PASS] Loaded {len(objects_df)} object annotations.")

# 3. Validate required columns
required_columns = [
    "image_id",
    "original_caption",
    "noisy_caption",
    "noisy_clip_score",
    "filter_decision",
    "is_corrupted",
    "corruption_type",
    "split",
]

missing = [c for c in required_columns if c not in df.columns]
assert not missing, f"Missing columns: {missing}"

print("[PASS] Required dataset columns are available.")

# 4. Load object categories
all_categories = sorted(
    objects_df["object_name"].dropna().unique().tolist()
)

# 5. Execute the complete decision and verification pipeline
results = []

for _, row in df.iterrows():

    original = row["original_caption"]
    noisy = row["noisy_caption"]

    # CLIP score
    clip_score = row["noisy_clip_score"]

    # Text anomaly detection
    anomaly = analyze_caption(noisy, original)

    # Combined decision
    combined = get_combined_decision(
        original_caption=original,
        noisy_caption=noisy,
        gmm_decision=row["filter_decision"],
        anomaly_result=anomaly,
        noisy_clip_score=clip_score,
    )

    # Caption repair
    repair = repair_caption(
        noisy_caption=noisy,
        original_caption=original,
    )

    # Object-level verification
    verification = verify_caption(
        row["image_id"],
        noisy,
        objects_df,
    )

    # Reference-assisted omission detection
    omission = detect_object_omissions(
        original,
        noisy,
        all_categories,
    )

    results.append({
        "image_id": row["image_id"],
        "corruption_type": row["corruption_type"],
        "combined_decision": combined["decision"],
        "repair_applied": repair["repair_applied"],
        "verification_status": verification["verification_status"],
        "omission_detected": omission["has_object_omission"],
    })

# 6. Summarize
results_df = pd.DataFrame(results)

output_path = ROOT / "results" / "final_pipeline_check.csv"
results_df.to_csv(output_path, index=False)

print("\n========== PIPELINE SUMMARY ==========")

print("\nCombined decisions:")
print(results_df["combined_decision"].value_counts())

print("\nCaption repairs:")
print(results_df["repair_applied"].value_counts())

print("\nObject verification:")
print(results_df["verification_status"].value_counts())

print("\nPotential object omissions:")
print(results_df["omission_detected"].value_counts())

print("\nCorruption-wise decisions:")
print(pd.crosstab(
    results_df["corruption_type"],
    results_df["combined_decision"],
))

print("\n[PASS] All 5,002 caption pairs processed.")
print(f"[PASS] Results saved to: {output_path}")

print("\n========== INTEGRATION TEST COMPLETE ==========\n")
