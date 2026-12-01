
from combined_decision import get_combined_decision


def run_test(original, noisy, gmm, anomaly, clip_score=None):
    result = get_combined_decision(
        original,
        noisy,
        gmm,
        anomaly,
        noisy_clip_score=clip_score
    )

    print(f"\nOriginal: {original}")
    print(f"Noisy: {noisy}")
    print(f"GMM: {gmm}")
    print(f"CLIP score: {clip_score}")
    print(f"Combined: {result['decision']}")
    print(f"Reason: {result['reason']}")

    return result


# Test 1: Identical captions should be KEEP.
result = run_test(
    "A cat sitting on a bench.",
    "A cat sitting on a bench.",
    "REPAIR",
    {"anomaly_types": ["truncation"]},
    0.15
)
assert result["decision"] == "KEEP"


# Test 2: Promotional text should be REPAIR.
result = run_test(
    "A cat sitting on a bench.",
    "A cat sitting on a bench best deals available today",
    "KEEP",
    {"anomaly_types": ["promotional_text"]},
    0.30
)
assert result["decision"] == "REPAIR"


# Test 3: GMM DISCARD should remain DISCARD.
result = run_test(
    "A cat sitting on a bench.",
    "A dog running across a road.",
    "DISCARD",
    {"anomaly_types": []},
    0.25
)
assert result["decision"] == "DISCARD"


# Test 4: Low CLIP score should detect a potential swap.
# This should override a GMM KEEP decision.
result = run_test(
    "A cat sitting on a bench.",
    "A dog running across a road.",
    "KEEP",
    {"anomaly_types": []},
    0.15
)
assert result["decision"] == "DISCARD"


# Test 5: CLIP score above threshold should not trigger swap detection.
result = run_test(
    "A cat sitting on a bench.",
    "A cat sitting on a bench with a promotional message",
    "KEEP",
    {"anomaly_types": ["promotional_text"]},
    0.30
)
assert result["decision"] == "REPAIR"


print("\nAll combined decision tests passed!")
