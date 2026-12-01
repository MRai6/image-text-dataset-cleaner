
import torch
import pandas as pd
import numpy as np

from PIL import Image
from pathlib import Path
from transformers import CLIPModel, CLIPProcessor
from torch.nn.functional import normalize
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/processed/corrupted_captions.csv"
OUTPUT_FILE = BASE_DIR / "data/processed/clip_scores.csv"

MODEL_NAME = "openai/clip-vit-base-patch32"

IMAGE_BATCH_SIZE = 2
TEXT_BATCH_SIZE = 4

torch.set_num_threads(4)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading experimental dataset...")

df = pd.read_csv(INPUT_FILE)

print("Total caption pairs:", len(df))
print("Unique images:", df["image_id"].nunique())


# ==========================================
# 3. LOAD CLIP MODEL
# ==========================================

print("\nLoading CLIP ViT-B/32...")

processor = CLIPProcessor.from_pretrained(MODEL_NAME)

model = CLIPModel.from_pretrained(MODEL_NAME)

model.eval()

print("CLIP loaded successfully!")


# ==========================================
# 4. EXTRACT IMAGE EMBEDDINGS
# ==========================================

image_features = {}

image_table = (
    df[["image_id", "image_path"]]
    .drop_duplicates("image_id")
    .reset_index(drop=True)
)

print("\nExtracting image embeddings...")

for start in tqdm(
    range(0, len(image_table), IMAGE_BATCH_SIZE)
):

    batch = image_table.iloc[
        start:start + IMAGE_BATCH_SIZE
    ]

    images = []
    valid_ids = []

    for _, row in batch.iterrows():

        try:
            image = Image.open(
                row["image_path"]
            ).convert("RGB")

            images.append(image)
            valid_ids.append(row["image_id"])

        except Exception as error:

            print(
                f"Image error {row['image_id']}: {error}"
            )

    if not images:
        continue

    inputs = processor(
        images=images,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = model.get_image_features(
            pixel_values=inputs["pixel_values"]
        )
        features = outputs.pooler_output
        features = normalize(features, dim=-1)

    for image_id, feature in zip(valid_ids, features):

        image_features[image_id] = feature.cpu().numpy()

    for image in images:
        image.close()


# ==========================================
# 5. EXTRACT TEXT EMBEDDINGS IN BATCHES
# ==========================================

def encode_texts(texts):

    all_features = []

    for start in tqdm(
        range(0, len(texts), TEXT_BATCH_SIZE)
    ):

        batch = texts[
            start:start + TEXT_BATCH_SIZE
        ]

        inputs = processor(
            text=batch,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt"
        )

        with torch.inference_mode():

            outputs = model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )

            features = outputs.pooler_output
            features = normalize(features, dim=-1)

        all_features.append(
            features.cpu().numpy()
        )

    return np.concatenate(all_features, axis=0)


print("\nEncoding original captions...")

original_features = encode_texts(
    df["original_caption"].fillna("").tolist()
)

print("\nEncoding noisy captions...")

noisy_features = encode_texts(
    df["noisy_caption"].fillna("").tolist()
)


# ==========================================
# 6. CALCULATE COSINE SIMILARITY
# ==========================================

print("\nCalculating CLIP similarity scores...")

original_scores = []
noisy_scores = []

for idx, row in tqdm(
    df.iterrows(),
    total=len(df)
):

    image_id = row["image_id"]

    if image_id not in image_features:

        original_scores.append(np.nan)
        noisy_scores.append(np.nan)

        continue

    image_vector = image_features[image_id]

    original_score = np.dot(
        image_vector,
        original_features[idx]
    )

    noisy_score = np.dot(
        image_vector,
        noisy_features[idx]
    )

    original_scores.append(float(original_score))
    noisy_scores.append(float(noisy_score))


# ==========================================
# 7. SAVE RESULTS
# ==========================================

df["original_clip_score"] = original_scores
df["noisy_clip_score"] = noisy_scores

df.to_csv(OUTPUT_FILE, index=False)


# ==========================================
# 8. SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("CLIP SCORING SUMMARY")
print("=" * 50)

print("Total pairs:", len(df))

print(
    "Successful scores:",
    df["noisy_clip_score"].notna().sum()
)

print(
    "\nAverage original CLIP score:",
    round(df["original_clip_score"].mean(), 4)
)

print(
    "Average noisy CLIP score:",
    round(df["noisy_clip_score"].mean(), 4)
)

print("\nMean scores by corruption type:")

print(
    df.groupby("corruption_type")[
        ["original_clip_score", "noisy_clip_score"]
    ].mean().round(4)
)

print("\nSaved to:", OUTPUT_FILE)

print("\nCLIP SCORING COMPLETED!")
