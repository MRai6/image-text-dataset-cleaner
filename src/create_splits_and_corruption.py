
import random
from pathlib import Path

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/processed/coco_captions.csv"
OUTPUT_DIR = BASE_DIR / "data/processed"

SEED = 42

random.seed(SEED)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD ORIGINAL DATASET
# ==========================================

print("Loading original COCO dataset...")

df = pd.read_csv(INPUT_FILE)

print("Total image-caption pairs:", len(df))
print("Unique images:", df["image_id"].nunique())


# ==========================================
# 3. SPLIT BY IMAGE ID
# ==========================================

print("\nCreating train/validation/test splits...")

unique_ids = df["image_id"].unique().tolist()

random.shuffle(unique_ids)

total_images = len(unique_ids)

train_end = int(total_images * 0.70)
val_end = int(total_images * 0.85)

train_ids = set(unique_ids[:train_end])
val_ids = set(unique_ids[train_end:val_end])
test_ids = set(unique_ids[val_end:])


def assign_split(image_id):

    if image_id in train_ids:
        return "train"

    elif image_id in val_ids:
        return "validation"

    return "test"


df["split"] = df["image_id"].apply(assign_split)


# Save image split mapping
split_df = pd.DataFrame({
    "image_id": unique_ids
})

split_df["split"] = split_df["image_id"].apply(assign_split)

split_df.to_csv(
    OUTPUT_DIR / "image_splits.csv",
    index=False
)


# ==========================================
# 4. INITIALIZE EXPERIMENTAL DATASET
# ==========================================

df["original_caption"] = df["caption"]
df["noisy_caption"] = df["caption"]

df["corruption_type"] = "clean"
df["is_corrupted"] = 0

df["donor_image_id"] = None


# ==========================================
# 5. DETERMINE CORRUPTION COUNTS
# ==========================================

total_pairs = len(df)

swap_count = round(total_pairs * 0.15)
truncate_count = round(total_pairs * 0.075)
junk_count = round(total_pairs * 0.075)

indices = list(df.index)

random.shuffle(indices)

swap_indices = indices[:swap_count]

truncate_indices = indices[
    swap_count:swap_count + truncate_count
]

junk_indices = indices[
    swap_count + truncate_count:
    swap_count + truncate_count + junk_count
]

print("\nPlanned corruption:")
print("Caption swapping:", swap_count)
print("Truncation:", truncate_count)
print("Junk insertion:", junk_count)


# ==========================================
# 6. CAPTION SWAPPING
# ==========================================

print("\nApplying caption swapping...")

# Build candidate donor pools within each split
donor_pools = {
    split: df[df["split"] == split].to_dict("records")
    for split in ["train", "validation", "test"]
}

for idx in swap_indices:

    target = df.loc[idx]

    candidates = [
        row for row in donor_pools[target["split"]]
        if row["image_id"] != target["image_id"]
    ]

    donor = random.choice(candidates)

    df.at[idx, "noisy_caption"] = donor["caption"]

    df.at[idx, "corruption_type"] = "swap"
    df.at[idx, "is_corrupted"] = 1
    df.at[idx, "donor_image_id"] = donor["image_id"]


# ==========================================
# 7. CAPTION TRUNCATION
# ==========================================

print("Applying caption truncation...")

for idx in truncate_indices:

    caption = df.at[idx, "original_caption"]

    words = caption.split()

    # Retain approximately 60% of the original words
    keep_count = max(2, int(len(words) * 0.60))

    truncated = " ".join(words[:keep_count])

    df.at[idx, "noisy_caption"] = truncated

    df.at[idx, "corruption_type"] = "truncation"
    df.at[idx, "is_corrupted"] = 1


# ==========================================
# 8. JUNK TEXT INSERTION
# ==========================================

print("Applying junk text insertion...")

junk_phrases = [
    "click here to subscribe now",
    "limited offer buy now",
    "visit our website for more information",
    "follow us for more updates",
    "best deals available today"
]

for idx in junk_indices:

    caption = df.at[idx, "original_caption"]

    junk = random.choice(junk_phrases)

    corrupted = caption.rstrip(" .!?") + " " + junk

    df.at[idx, "noisy_caption"] = corrupted

    df.at[idx, "corruption_type"] = "junk_insertion"
    df.at[idx, "is_corrupted"] = 1


# ==========================================
# 9. SAVE EXPERIMENTAL DATASET
# ==========================================

OUTPUT_FILE = OUTPUT_DIR / "corrupted_captions.csv"

df.to_csv(OUTPUT_FILE, index=False)


# ==========================================
# 10. VALIDATE THE EXPERIMENT
# ==========================================

print("\n" + "=" * 50)
print("CAPTION CORRUPTION SUMMARY")
print("=" * 50)

print("\nTotal caption pairs:", len(df))

print("\nCorruption distribution:")

print(
    df["corruption_type"]
    .value_counts()
)

print("\nSplit distribution:")

print(
    split_df["split"]
    .value_counts()
)

print("\nCorruption percentage:")

print(
    df["is_corrupted"].mean() * 100,
    "%"
)

print("\nMissing captions:", df["noisy_caption"].isna().sum())

# Verify image IDs do not cross splits
split_counts = df.groupby("image_id")["split"].nunique()

assert split_counts.max() == 1

# Verify corruption counts
assert (df["corruption_type"] == "swap").sum() == swap_count
assert (df["corruption_type"] == "truncation").sum() == truncate_count
assert (df["corruption_type"] == "junk_insertion").sum() == junk_count

print("\nSample corrupted captions:")

print(
    df[df["is_corrupted"] == 1][
        ["original_caption", "noisy_caption", "corruption_type"]
    ].head(10).to_string(index=False)
)

print("\nEXPERIMENTAL DATASET CREATED SUCCESSFULLY!")
print("Saved to:", OUTPUT_FILE)
