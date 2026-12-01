
import json
import random
from pathlib import Path

import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = BASE_DIR / "data" / "raw" / "val2017"
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

SAMPLE_SIZE = 1000
RANDOM_SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOCATE ANNOTATION FILES
# ==========================================

def find_annotation(filename):

    matches = list(RAW_DIR.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} inside {RAW_DIR}"
        )

    return matches[0]


CAPTION_FILE = find_annotation("captions_val2017.json")
INSTANCE_FILE = find_annotation("instances_val2017.json")


# ==========================================
# 3. LOAD CAPTION DATA
# ==========================================

print("Loading COCO captions...")

with open(CAPTION_FILE, "r", encoding="utf-8") as f:
    caption_data = json.load(f)

image_metadata = {
    image["id"]: image["file_name"]
    for image in caption_data["images"]
}

print("Total caption annotations:", len(caption_data["annotations"]))


# ==========================================
# 4. SELECT REPRODUCIBLE IMAGE SUBSET
# ==========================================

all_image_ids = list(image_metadata.keys())

rng = random.Random(RANDOM_SEED)
rng.shuffle(all_image_ids)

selected_ids = set(all_image_ids[:SAMPLE_SIZE])

print("Selected unique images:", len(selected_ids))


# ==========================================
# 5. EXTRACT IMAGE-CAPTION PAIRS
# ==========================================

caption_records = []

for annotation in caption_data["annotations"]:

    image_id = annotation["image_id"]

    if image_id not in selected_ids:
        continue

    filename = image_metadata[image_id]
    image_path = IMAGE_DIR / filename

    caption_records.append({
        "image_id": image_id,
        "image_filename": filename,
        "image_path": str(image_path),
        "caption_id": annotation["id"],
        "caption": annotation["caption"],
        "image_exists": image_path.exists()
    })


captions_df = pd.DataFrame(caption_records)


# ==========================================
# 6. LOAD OBJECT ANNOTATIONS
# ==========================================

print("Loading COCO object annotations...")

with open(INSTANCE_FILE, "r", encoding="utf-8") as f:
    instance_data = json.load(f)

category_map = {
    category["id"]: category["name"]
    for category in instance_data["categories"]
}

object_records = []

for annotation in instance_data["annotations"]:

    image_id = annotation["image_id"]

    if image_id not in selected_ids:
        continue

    object_records.append({
        "image_id": image_id,
        "category_id": annotation["category_id"],
        "object_name": category_map[annotation["category_id"]],
        "annotation_id": annotation["id"]
    })


objects_df = pd.DataFrame(object_records)


# ==========================================
# 7. SAVE PROCESSED DATASETS
# ==========================================

captions_output = OUTPUT_DIR / "coco_captions.csv"
objects_output = OUTPUT_DIR / "coco_objects.csv"

captions_df.to_csv(captions_output, index=False)
objects_df.to_csv(objects_output, index=False)


# ==========================================
# 8. DATASET VALIDATION
# ==========================================

print("\n" + "=" * 45)
print("COCO PREPROCESSING SUMMARY")
print("=" * 45)

print("Unique images:", captions_df["image_id"].nunique())
print("Image-caption pairs:", len(captions_df))
print("Object annotations:", len(objects_df))

print(
    "Missing images:",
    (~captions_df["image_exists"]).sum()
)

print(
    "Images with object annotations:",
    objects_df["image_id"].nunique()
)

print("\nCaption dataset saved:", captions_output)
print("Object dataset saved:", objects_output)

print("\nSample captions:")
print(captions_df[["image_id", "caption"]].head())

print("\nSample objects:")
print(objects_df[["image_id", "object_name"]].head())

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
