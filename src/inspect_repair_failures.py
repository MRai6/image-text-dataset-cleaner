
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "results" / "caption_repair_results.csv"

df = pd.read_csv(INPUT_PATH)

# 1. Clean captions that were unnecessarily modified
clean_failures = df[
    (df["is_corrupted"] == 0)
    & (df["repair_applied"] == True)
]

# 2. Junk insertions that were not recovered exactly
junk_failures = df[
    (df["corruption_type"] == "junk_insertion")
    & (df["exact_after"] == False)
]

# 3. Corrupted captions where repair made no improvement
no_improvement = df[
    (df["is_corrupted"] == 1)
    & (
        df["word_distance_after"]
        >= df["word_distance_before"]
    )
]

print("\n========== CLEAN CAPTIONS MODIFIED ==========")
print("Count:", len(clean_failures))

print(
    clean_failures[
        ["original_caption", "noisy_caption", "repaired_caption",
         "repair_method"]
    ].head(20).to_string(index=False)
)

print("\n========== FAILED JUNK REPAIRS ==========")
print("Count:", len(junk_failures))

print(
    junk_failures[
        ["original_caption", "noisy_caption", "repaired_caption",
         "repair_method"]
    ].head(20).to_string(index=False)
)

print("\n========== REPAIRS WITH NO DISTANCE IMPROVEMENT ==========")
print("Count:", len(no_improvement))

print(
    no_improvement[
        ["corruption_type", "original_caption", "noisy_caption",
         "repaired_caption", "word_distance_before",
         "word_distance_after"]
    ].head(20).to_string(index=False)
)
