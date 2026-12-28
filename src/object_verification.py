
import re
import pandas as pd


OBJECTS_PATH = "data/processed/coco_objects.csv"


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


def get_object_terms(object_name):
    """Return canonical name and aliases for a COCO category."""
    object_name = normalize_text(object_name)

    aliases = [
        alias
        for alias, canonical in OBJECT_ALIASES.items()
        if normalize_text(canonical) == object_name
    ]

    return [object_name] + aliases


def contains_object(caption, object_name):
    """Check whether an object or its known aliases occur in a caption."""
    caption = normalize_text(caption)

    for term in get_object_terms(object_name):
        pattern = r"\b" + re.escape(term) + r"(?:s|es)?\b"

        if re.search(pattern, caption):
            return True

    return False


def extract_object_mentions(caption, all_categories):
    """Extract unique recognized COCO object categories."""
    return [
        obj for obj in all_categories
        if contains_object(caption, obj)
    ]


def extract_object_mentions_with_spans(caption, all_categories):
    """
    Extract object mentions with their original character positions.

    Returns one entry per occurrence, allowing the dashboard to highlight
    the exact phrase in the caption.
    """
    caption = str(caption or "")
    candidates = []

    for category in all_categories:
        for term in get_object_terms(category):
            pattern = (
                r"(?<![a-zA-Z0-9])"
                + re.escape(term)
                + r"(?:s|es)?"
                + r"(?![a-zA-Z0-9])"
            )

            for match in re.finditer(pattern, caption, flags=re.IGNORECASE):
                candidates.append({
                    "object_name": category,
                    "matched_text": match.group(0),
                    "start": match.start(),
                    "end": match.end(),
                })

    # Prefer longer matches where phrases overlap.
    candidates.sort(
        key=lambda item: (
            -(item["end"] - item["start"]),
            item["start"]
        )
    )

    selected = []

    for candidate in candidates:
        overlaps = any(
            candidate["start"] < existing["end"]
            and candidate["end"] > existing["start"]
            for existing in selected
        )

        if not overlaps:
            selected.append(candidate)

    selected.sort(key=lambda item: item["start"])

    return selected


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
        objects["object_name"]
        .astype(str)
        .map(normalize_text)
    )

    return objects


def verify_caption(image_id, caption, objects_df):
    """
    Compare caption object mentions with available COCO annotations.

    Annotation-supported mentions are not guaranteed to be visually correct.
    Missing annotations do not prove that an object is absent.
    """

    image_id = int(image_id)
    caption = str(caption or "")

    image_rows = objects_df[
        objects_df["image_id"] == image_id
    ]

    image_objects = sorted(
        image_rows["object_name"].dropna().unique().tolist()
    )

    all_categories = sorted(
        objects_df["object_name"].dropna().unique().tolist()
    )

    mention_details = extract_object_mentions_with_spans(
        caption, all_categories
    )

    mentioned_objects = list(dict.fromkeys(
        item["object_name"] for item in mention_details
    ))

    supported = [
        obj for obj in mentioned_objects
        if obj in image_objects
    ]

    unsupported = [
        obj for obj in mentioned_objects
        if obj not in image_objects
    ]

    supported_mentions = [
        item for item in mention_details
        if item["object_name"] in image_objects
    ]

    unsupported_mentions = [
        item for item in mention_details
        if item["object_name"] not in image_objects
    ]

    annotation_available = len(image_objects) > 0
    total_mentions = len(mention_details)
    unsupported_count = len(unsupported_mentions)

    if not annotation_available or total_mentions == 0:
        status = "NOT_ASSESSABLE"
        unsupported_rate = None
    elif unsupported_count > 0:
        status = "POTENTIALLY_UNSUPPORTED"
        unsupported_rate = unsupported_count / total_mentions
    else:
        status = "SUPPORTED"
        unsupported_rate = 0.0

    return {
        "image_id": image_id,
        "caption": caption,

        "annotated_objects": image_objects,

        "mentioned_objects": mentioned_objects,
        "supported_objects": supported,
        "unsupported_objects": unsupported,

        "mention_details": mention_details,
        "supported_mentions": supported_mentions,
        "unsupported_mentions": unsupported_mentions,

        "total_object_mentions": total_mentions,
        "unsupported_object_mentions": unsupported_count,

        "unsupported_mention_rate": unsupported_rate,

        "has_potential_hallucination": unsupported_count > 0,
        "annotation_available": annotation_available,
        "verification_status": status,

        "interpretation": (
            "Object mentions absent from COCO annotations are potentially "
            "unsupported, not confirmed hallucinations. COCO annotations "
            "may be incomplete and cover only a limited category set."
        )
    }


def detect_object_omissions(
    original_caption,
    noisy_caption,
    all_categories
):
    """
    Detect recognized object categories present in the original caption
    but missing from the noisy caption.

    This is reference-assisted detection, not independent visual verification.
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
