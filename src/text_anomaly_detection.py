
import re


# ==================================================
# 1. JUNK PHRASE PATTERNS
# ==================================================

JUNK_PATTERNS = {
    "promotional_text": [
        r"\bbest deals available today\b",
        r"\bbuy now\b",
        r"\blimited time offer\b",
        r"\bclick here\b",
        r"\bshop now\b",
        r"\bfree shipping\b",
        r"\bsubscribe now\b",
        r"\bvisit our website\b",
        r"\border today\b",
        r"\bcheck out our\b",
    ],
    "irrelevant_metadata": [
        r"\bimage id\s*[:#]?\s*\d+\b",
        r"\bphoto by\b",
        r"\bdownload now\b",
        r"\bwww\.[a-z0-9.-]+\b",
        r"\bhttps?://\S+",
    ],
}


# ==================================================
# 2. TEXT NORMALIZATION
# ==================================================

def normalize_text(text):
    """Normalize text for comparison."""

    if not isinstance(text, str):
        return []

    text = text.lower()
    return re.findall(r"\b[\w']+\b", text)


# ==================================================
# 3. JUNK INSERTION DETECTION
# ==================================================

def detect_junk(text):
    """Detect known promotional or irrelevant phrases."""

    if not isinstance(text, str):
        return []

    anomalies = []

    for category, patterns in JUNK_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text, flags=re.IGNORECASE):
                anomalies.append(category)
                break

    return anomalies


# ==================================================
# 4. TRUNCATION DETECTION
# ==================================================

def detect_truncation(text, original_text=None):
    """
    Detect truncation by comparing the noisy caption
    with its original caption.

    If the noisy caption is a shorter prefix of the
    original caption, it is flagged as truncated.

    Without the original caption, only obvious
    incomplete endings are detected.
    """

    if not isinstance(text, str):
        return False

    noisy_words = normalize_text(text)

    if not noisy_words:
        return True

    # Preferred method: compare with original caption.
    if isinstance(original_text, str) and original_text.strip():

        original_words = normalize_text(original_text)

        if (
            len(noisy_words) < len(original_words)
            and original_words[:len(noisy_words)] == noisy_words
        ):
            return True

    # Fallback: detect obvious incomplete endings.
    incomplete_endings = {
        "a", "an", "the", "and", "or", "but",
        "with", "in", "on", "at", "of", "to",
        "from", "by", "for", "near", "beside",
        "between", "under", "over", "while",
        "because", "that", "which", "who",
    }

    last_word = noisy_words[-1]

    if last_word in incomplete_endings:
        return True

    if text.strip().endswith(("...", "—", "-", ",")):
        return True

    return False


# ==================================================
# 5. COMBINED TEXT ANOMALY DETECTION
# ==================================================

def analyze_caption(text, original_text=None):
    """
    Analyze a caption for textual anomalies.

    Returns:
        has_anomaly
        anomaly_types
        status
    """

    junk_anomalies = detect_junk(text)

    is_truncated = detect_truncation(
        text,
        original_text
    )

    anomaly_types = []

    if junk_anomalies:
        anomaly_types.extend(junk_anomalies)

    if is_truncated:
        anomaly_types.append("possible_truncation")

    return {
        "has_anomaly": bool(anomaly_types),
        "anomaly_types": anomaly_types,
        "status": (
            "ANOMALY_DETECTED"
            if anomaly_types
            else "NO_KNOWN_ANOMALY"
        ),
    }


# ==================================================
# 6. TESTING
# ==================================================

if __name__ == "__main__":

    test_cases = [
        {
            "original": "A cat in between two cars in a parking lot.",
            "noisy": "A cat in between two cars in a parking lot.",
        },
        {
            "original": "A cat in between two cars in a parking lot.",
            "noisy": (
                "A cat in between two cars in a parking lot "
                "best deals available today"
            ),
        },
        {
            "original": "A cat at attention between two parked cars.",
            "noisy": "A cat at attention",
        },
        {
            "original": "A dog running across a grassy field.",
            "noisy": "A dog running across a grassy field.",
        },
        {
            "original": "A man sitting on a bench with his dog.",
            "noisy": "A man sitting on a bench with",
        },
    ]

    for case in test_cases:

        result = analyze_caption(
            case["noisy"],
            case["original"]
        )

        print("\nOriginal:", case["original"])
        print("Noisy:", case["noisy"])
        print("Status:", result["status"])
        print("Anomalies:", result["anomaly_types"])
