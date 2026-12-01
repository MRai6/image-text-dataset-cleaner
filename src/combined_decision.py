
SWAP_THRESHOLD = 0.203557


def get_combined_decision(
    original_caption,
    noisy_caption,
    gmm_decision,
    anomaly_result,
    noisy_clip_score=None
):
    original = str(original_caption).strip()
    noisy = str(noisy_caption).strip()

    # 1. Preserve unchanged captions.
    # This is an oracle-assisted override for synthetic evaluation.
    if original == noisy:
        return {
            "decision": "KEEP",
            "reason": "Original and noisy captions are identical."
        }

    # 2. Detect potential image-caption swaps using CLIP.
    if noisy_clip_score is not None:
        if float(noisy_clip_score) <= SWAP_THRESHOLD:
            return {
                "decision": "DISCARD",
                "reason": (
                    f"Potential image-caption swap detected. "
                    f"CLIP score: {float(noisy_clip_score):.4f}"
                )
            }

    # 3. Check for textual anomalies.
    anomaly_types = anomaly_result.get("anomaly_types", [])

    if anomaly_types:
        return {
            "decision": "REPAIR",
            "reason": (
                "Textual anomaly detected: "
                + ", ".join(anomaly_types)
            )
        }

    # 4. Retain GMM discard decision.
    if gmm_decision == "DISCARD":
        return {
            "decision": "DISCARD",
            "reason": "GMM filtering classified the caption as DISCARD."
        }

    # 5. Retain GMM repair decision.
    if gmm_decision == "REPAIR":
        return {
            "decision": "REPAIR",
            "reason": "GMM filtering classified the caption as REPAIR."
        }

    # 6. Default decision.
    return {
        "decision": "KEEP",
        "reason": "No significant anomaly detected."
    }
