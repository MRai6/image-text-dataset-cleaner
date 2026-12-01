
import re
import pandas as pd


OBJECTS_PATH = "data/processed/coco_objects.csv"


# Map common alternative names to COCO category names.
OBJECT_ALIASES = {
    "plane": "airplane",
    "aeroplane": "airplane",
    "bike": "bicycle",
    "motorbike": "motorcycle",
    "people": "person",
    "tv": "tv",
    "cellphone": "cell phone",
    "mobile phone": "cell phone",
}


def normalize_text(text):
    """Normalize text for object-name matching."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def contains_object(caption, object_name):
    """Check whether an object or its known aliases occur in a caption."""

    caption = normalize_text(caption)
    object_name = normalize_text(object_name)

    aliases = [
        alias
        for alias, canonical in OBJECT_ALIASES.items()
        if canonical == object_name
    ]

    terms = [object_name] + aliases

    for term in terms:
        pattern = r"\b" + re.escape(term) + r"(?:s|es)?\b"

        if re.search(pattern, caption):
            return True

    return False


def extract_object_mentions(caption, all_categories):
    """Extract recognized COCO object categories from a caption."""

    return [
        obj for obj in all_categories
        if contains_object(caption, obj)
    ]


def load_object_annotations(path=OBJECTS_PATH):
    """Load COCO object annotations."""

    objects = pd.read_csv(path)

    required = {"image_id", "object_name"}

    if not required.issubset(objects.columns):
        raise ValueError(
            f"Object annotation file must contain {required}"
        )

    objects["image_id"] = pd.to_numeric(
        objects["image_id"], errors="coerce"
    )

    objects = objects.dropna(
        subset=["image_id", "object_name"]
    )

    objects["image_id"] = objects["image_id"].astype(int)

    objects["object_name"] = (
        objects["object_name"].astype(str).str.lower()
    )

    return objects


def verify_caption(image_id, caption, objects_df):
    """
    Compare COCO object categories mentioned in a caption
    with categories annotated for the selected image.

    Unsupported mentions are not confirmed hallucinations.
    COCO annotations may be incomplete.
    """

    image_id = int(image_id)

    image_objects = objects_df[
        objects_df["image_id"] == image_id
    ]["object_name"].unique().tolist()

    all_categories = sorted(
        objects_df["object_name"].dropna().unique().tolist()
    )

    mentioned_objects = extract_object_mentions(
        caption, all_categories
    )

    supported = [
        obj for obj in mentioned_objects
        if obj in image_objects
    ]

    unsupported = [
        obj for obj in mentioned_objects
        if obj not in image_objects
    ]

    if len(image_objects) == 0:
        status = "NOT_ASSESSABLE"
    elif len(mentioned_objects) == 0:
        status = "NOT_ASSESSABLE"
    elif len(unsupported) > 0:
        status = "POTENTIALLY_UNSUPPORTED"
    else:
        status = "SUPPORTED"

    return {
        "image_id": image_id,
        "caption": caption,
        "annotated_objects": image_objects,
        "mentioned_objects": mentioned_objects,
        "supported_objects": supported,
        "unsupported_objects": unsupported,
        "has_potential_hallucination": len(unsupported) > 0,
        "annotation_available": len(image_objects) > 0,
        "verification_status": status
    }


def detect_object_omissions(
    original_caption,
    noisy_caption,
    all_categories
):
    """
    Detect recognized object categories present in the
    original caption but missing from the noisy caption.

    This is reference-assisted detection.
    It does not independently establish visual omissions.
    """

    original_objects = extract_object_mentions(
        original_caption, all_categories
    )

    noisy_objects = extract_object_mentions(
        noisy_caption, all_categories
    )

    omitted_objects = [
        obj for obj in original_objects
        if obj not in noisy_objects
    ]

    return {
        "original_objects": original_objects,
        "noisy_objects": noisy_objects,
        "omitted_objects": omitted_objects,
        "has_object_omission": len(omitted_objects) > 0,
        "omission_status": (
            "POTENTIAL_OBJECT_OMISSION"
            if omitted_objects
            else "NO_RECOGNIZED_OBJECT_OMISSION"
        )
    }


# ==================================================
# TEST THE MODULE
# ==================================================

if __name__ == "__main__":

    objects_df = load_object_annotations()

    print("COCO object annotations loaded.")
    print("Unique images:", objects_df["image_id"].nunique())
    print("Object categories:", objects_df["object_name"].nunique())

    all_categories = sorted(
        objects_df["object_name"].dropna().unique().tolist()
    )

    example_id = int(objects_df.iloc[0]["image_id"])

    example_caption = "A person riding a bicycle beside a dog."

    result = verify_caption(
        example_id,
        example_caption,
        objects_df
    )

    print("\nExample verification:")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nTesting airplane alias:")

    print(
        "Does 'plane' match 'airplane'?",
        contains_object(
            "A plane is sitting on a runway.",
            "airplane"
        )
    )

    print("\nTesting object omission:")

    omission_result = detect_object_omissions(
        "A cat standing between two parked cars.",
        "A cat standing.",
        all_categories
    )

    for key, value in omission_result.items():
        print(f"{key}: {value}")
