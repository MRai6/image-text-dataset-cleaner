
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"

print("Loading CLIP...")

processor = CLIPProcessor.from_pretrained(MODEL_NAME)
model = CLIPModel.from_pretrained(MODEL_NAME)

model.eval()

# Select one COCO image
image_path = "data/raw/val2017/000000000139.jpg"

image = Image.open(image_path).convert("RGB")

captions = [
    "A photograph of a dog playing outside.",
    "A person cooking food in a kitchen.",
    "A cat sitting between two parked cars."
]

inputs = processor(
    text=captions,
    images=image,
    return_tensors="pt",
    padding=True
)

with torch.inference_mode():
    outputs = model(**inputs)

scores = outputs.logits_per_image.softmax(dim=1)

print("\nCLIP similarity probabilities:")

for caption, score in zip(captions, scores[0]):
    print(f"{caption}: {score.item():.4f}")

print("\nInference successful!")
