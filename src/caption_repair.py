
import re


# ==================================================
# 1. KNOWN JUNK PHRASES
# ==================================================

JUNK_PHRASES = [
    "best deals available today",
    "limited time offer",
    "free shipping",
    "subscribe now",
    "visit our website",
    "check out our",
    "click here",
    "buy now",
    "shop now",
    "order today",

    "follow us for more updates",
    "stay tuned for more",
    "share and subscribe",
    "don't forget to subscribe",
    "do not forget to subscribe",
    "like and follow",
    "follow for updates",
    "more information visit",
    "subscribe for more",
    "thanks for watching",
]


# ==================================================
# 2. REMOVE JUNK TEXT
# ==================================================

def remove_junk(text):
    """
    Remove recognized irrelevant phrases from a caption.
    """

    if not isinstance(text, str):
        return ""

    repaired = text

    for phrase in JUNK_PHRASES:
        pattern = re.compile(
            r"\s*" + re.escape(phrase) + r"\s*",
            flags=re.IGNORECASE,
        )
        repaired = pattern.sub(" ", repaired)

    repaired = re.sub(r"\s+", " ", repaired).strip()

    return repaired


# ==================================================
# 3. DETECT PREFIX TRUNCATION
# ==================================================

def is_prefix_truncation(noisy_caption, original_caption):
    """
    Check whether noisy caption is a shorter prefix
    of the original caption.
    """

    if not isinstance(noisy_caption, str):
        return False

    if not isinstance(original_caption, str):
        return False

    noisy_words = noisy_caption.lower().split()
    original_words = original_caption.lower().split()

    return (
        len(noisy_words) > 0
        and len(noisy_words) < len(original_words)
        and original_words[:len(noisy_words)] == noisy_words
    )


# ==================================================
# 4. RESTORE TRUNCATED CAPTION
# ==================================================

def restore_truncated_caption(noisy_caption, original_caption):
    """
    Restore a synthetically truncated caption using
    its known original reference.
    """

    if is_prefix_truncation(noisy_caption, original_caption):
        return original_caption.strip()

    return noisy_caption.strip()


# ==================================================
# 5. COMPLETE CAPTION REPAIR
# ==================================================

def repair_caption(noisy_caption, original_caption=None):
    """
    Repair a caption using available methods.

    Priority:
    1. Restore known prefix truncation when the original
       reference is available.
    2. Remove recognized junk phrases.
    3. Preserve the caption if no repair is required.

    Returns a dictionary containing the repaired caption
    and the method used.
    """

    if not isinstance(noisy_caption, str):
        return {
            "repaired_caption": "",
            "repair_applied": False,
            "repair_method": "invalid_input",
        }

    # First, check for synthetic prefix truncation.
    if (
        isinstance(original_caption, str)
        and is_prefix_truncation(noisy_caption, original_caption)
    ):
        return {
            "repaired_caption": original_caption.strip(),
            "repair_applied": True,
            "repair_method": "reference_based_truncation_recovery",
        }

    # Next, remove known irrelevant phrases.
    cleaned_caption = remove_junk(noisy_caption)

    if cleaned_caption != noisy_caption.strip():
        return {
            "repaired_caption": cleaned_caption,
            "repair_applied": True,
            "repair_method": "rule_based_junk_removal",
        }

    # No recognized repair needed.
    return {
        "repaired_caption": noisy_caption.strip(),
        "repair_applied": False,
        "repair_method": "no_repair_needed",
    }


# ==================================================
# 6. TESTING
# ==================================================

if __name__ == "__main__":

    test_cases = [
        {
            "original": (
                "A cat in between two cars in a parking lot."
            ),
            "noisy": (
                "A cat in between two cars in a parking lot "
                "best deals available today"
            ),
        },
        {
            "original": (
                "A cat at attention between two parked cars."
            ),
            "noisy": "A cat at attention",
        },
        {
            "original": (
                "A dog running across a grassy field."
            ),
            "noisy": (
                "A dog running across a grassy field."
            ),
        },
        {
            "original": None,
            "noisy": (
                "A bicycle parked near a road buy now"
            ),
        },
    ]

    for case in test_cases:

        result = repair_caption(
            case["noisy"],
            case["original"],
        )

        print("\nOriginal:", case["original"])
        print("Noisy:", case["noisy"])
        print("Repaired:", result["repaired_caption"])
        print("Repair applied:", result["repair_applied"])
        print("Method:", result["repair_method"])
