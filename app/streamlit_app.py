import os
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.combined_decision import get_combined_decision

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

from src.object_verification import (
    load_object_annotations,
    verify_caption,
    detect_object_omissions

)

from src.text_anomaly_detection import analyze_caption

from src.caption_repair import repair_caption

# ==================================================
# 1. CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Image-Text Dataset Cleaner",
    page_icon="🔬",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "filtered_captions.csv"

st.title("🔬 Automated Image-Text Dataset Cleaner")
st.caption(
    "Vision-Language Models | CLIP Scoring | GMM-based Dataset Filtering"
)

# ==================================================
# 2. LOAD DATA
# ==================================================

@st.cache_data
def load_data(path):
    return pd.read_csv(path)


if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

df = load_data(str(DATA_PATH))


@st.cache_data
def load_objects():
    path = ROOT / "data" / "processed" / "coco_objects.csv"
    return load_object_annotations(str(path))


# ==================================================
# 3. VALIDATE COLUMNS
# ==================================================

required_columns = [
    "image_id",
    "image_filename",
    "original_caption",
    "noisy_caption",
    "original_clip_score",
    "noisy_clip_score",
    "filter_decision",
    "split",
    "is_corrupted",
    "corruption_type",
]

missing = [column for column in required_columns if column not in df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.write("Available columns:", list(df.columns))
    st.stop()

df["is_corrupted"] = (
    df["is_corrupted"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
    .astype(int)
)

df["original_clip_score"] = pd.to_numeric(
    df["original_clip_score"], errors="coerce"
)
df["noisy_clip_score"] = pd.to_numeric(
    df["noisy_clip_score"], errors="coerce"
)

# ==================================================
# 4. SIDEBAR FILTERS
# ==================================================

st.sidebar.header("Dataset Filters")

split_options = ["All"] + sorted(df["split"].dropna().unique().tolist())
selected_split = st.sidebar.selectbox("Dataset split", split_options)

decision_options = ["All"] + sorted(
    df["filter_decision"].dropna().unique().tolist()
)
selected_decision = st.sidebar.selectbox("GMM decision", decision_options)

corruption_options = ["All"] + sorted(
    df["corruption_type"].dropna().unique().tolist()
)
selected_corruption = st.sidebar.selectbox(
    "Corruption type", corruption_options
)

filtered = df.copy()

if selected_split != "All":
    filtered = filtered[filtered["split"] == selected_split]

if selected_decision != "All":
    filtered = filtered[filtered["filter_decision"] == selected_decision]

if selected_corruption != "All":
    filtered = filtered[filtered["corruption_type"] == selected_corruption]

# ==================================================
# 5. OVERVIEW
# ==================================================

st.header("1. Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total caption pairs", f"{len(df):,}")
c2.metric("Unique images", f"{df['image_id'].nunique():,}")
c3.metric("Clean pairs", f"{(df['is_corrupted'] == 0).sum():,}")
c4.metric("Corrupted pairs", f"{(df['is_corrupted'] == 1).sum():,}")

st.write("### Dataset distribution")

left, right = st.columns(2)

with left:
    st.write("**Corruption distribution**")
    st.bar_chart(df["corruption_type"].value_counts())

with right:
    st.write("**Train / Validation / Test split**")
    st.bar_chart(df["split"].value_counts())

# ==================================================
# 6. CLIP SCORE ANALYSIS
# ==================================================

st.header("2. CLIP Similarity Analysis")

score1, score2 = st.columns(2)

with score1:
    st.metric(
        "Average original CLIP score",
        f"{df['original_clip_score'].mean():.4f}",
    )

with score2:
    st.metric(
        "Average noisy CLIP score",
        f"{df['noisy_clip_score'].mean():.4f}",
    )

st.write("### Original vs Noisy caption scores")

score_comparison = df.groupby("corruption_type")[
    ["original_clip_score", "noisy_clip_score"]
].mean()

st.bar_chart(score_comparison)

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(
    df["noisy_clip_score"].dropna(),
    bins=35,
    alpha=0.75,
)
ax.set_title("Distribution of Noisy CLIP Scores")
ax.set_xlabel("CLIP Similarity Score")
ax.set_ylabel("Number of Caption Pairs")
st.pyplot(fig)
plt.close(fig)

# ==================================================
# 7. GMM FILTERING
# ==================================================

st.header("3. GMM-based Filtering")

decision_counts = df["filter_decision"].value_counts()

st.write("### Filtering decisions")
st.bar_chart(decision_counts)

decision_table = pd.crosstab(
    filtered["filter_decision"],
    filtered["is_corrupted"].map({0: "Clean", 1: "Corrupted"}),
)

st.write("### Decision vs actual corruption")
st.dataframe(decision_table, use_container_width=True)

# ==================================================
# 8. MODEL EVALUATION
# ==================================================

st.header("4. Evaluation Results")

test_df = filtered[filtered["split"] == "test"].copy()

if len(test_df) > 0:
    y_true = test_df["is_corrupted"]
    y_pred = (test_df["filter_decision"] != "KEEP").astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy:.2%}")
    m2.metric("Precision", f"{precision:.2%}")
    m3.metric("Recall", f"{recall:.2%}")
    m4.metric("F1 Score", f"{f1:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)
    ax.set_title("Test Set Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Clean", "Corrupted"])
    ax.set_yticklabels(["Clean", "Corrupted"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="black",
            )

    st.pyplot(fig)
    plt.close(fig)

    # This is an ordinal score derived from the three GMM decisions,
    # not a calibrated probability.
    if "gmm_component" in test_df.columns:
        component_means = df.groupby("gmm_component")[
            "noisy_clip_score"
        ].mean()

        if len(component_means) >= 3:
            discard_component = component_means.idxmin()
            keep_component = component_means.idxmax()
            remaining_components = component_means.drop(
                [discard_component, keep_component]
            )

            if len(remaining_components) > 0:
                repair_component = remaining_components.idxmin()

                component_scores = {
                    keep_component: 0.0,
                    repair_component: 0.5,
                    discard_component: 1.0,
                }

                gmm_scores = test_df["gmm_component"].map(component_scores)

                if gmm_scores.notna().all() and y_true.nunique() == 2:
                    auc = roc_auc_score(y_true, gmm_scores)
                    st.metric("Ordinal GMM decision ROC-AUC", f"{auc:.4f}")
                    st.caption(
                        "This AUC uses ordinal scores (KEEP=0, REPAIR=0.5, "
                        "DISCARD=1); it is not a calibrated probability."
                    )
else:
    st.info(
        "No test-set rows match the current filters. Select 'All' for "
        "Dataset split to view test-set evaluation."
    )

# ==================================================
# 9. CLIP-BASED SWAP DETECTION EVALUATION
# ==================================================

st.header("5. CLIP-based Swap Detection")
st.write(
    "A validation-selected CLIP similarity threshold is used to flag potential "
    "image-caption swaps. Lower noisy-caption similarity scores indicate a possible mismatch."
)
SWAP_THRESHOLD = 0.203557
st.metric("Validation-selected CLIP threshold", f"{SWAP_THRESHOLD:.6f}")
st.caption(
    "Prediction rule: noisy CLIP score <= threshold means POTENTIAL_SWAP. "
    "The threshold was selected on validation data and evaluated on the held-out test set."
)

swap_results_path = ROOT / "results" / "swap_detection_results.csv"
if swap_results_path.exists():
    swap_results = pd.read_csv(swap_results_path)
    st.write("### Saved swap-detection predictions")
    swap_test = (
        swap_results[swap_results["split"] == "test"].copy()
        if "split" in swap_results.columns else swap_results.copy()
    )

    true_candidates = ["is_swap", "actual_swap", "y_true", "true_label"]
    pred_candidates = ["predicted_swap", "prediction", "y_pred", "predicted_label"]
    true_col = next((c for c in true_candidates if c in swap_test.columns), None)
    pred_col = next((c for c in pred_candidates if c in swap_test.columns), None)

    if true_col and pred_col and len(swap_test):
        y_true_swap = pd.to_numeric(swap_test[true_col], errors="coerce")
        y_pred_swap = pd.to_numeric(swap_test[pred_col], errors="coerce")
        valid = y_true_swap.notna() & y_pred_swap.notna()
        y_true_swap = y_true_swap[valid].astype(int)
        y_pred_swap = y_pred_swap[valid].astype(int)

        if len(y_true_swap):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{accuracy_score(y_true_swap, y_pred_swap):.2%}")
            m2.metric("Precision", f"{precision_score(y_true_swap, y_pred_swap, zero_division=0):.2%}")
            m3.metric("Recall", f"{recall_score(y_true_swap, y_pred_swap, zero_division=0):.2%}")
            m4.metric("F1 score", f"{f1_score(y_true_swap, y_pred_swap, zero_division=0):.4f}")

            cm_swap = confusion_matrix(y_true_swap, y_pred_swap, labels=[0, 1])
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(cm_swap)
            ax.set_title("Swap Detection Test Confusion Matrix")
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("Actual label")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Non-swap", "Swap"])
            ax.set_yticklabels(["Non-swap", "Swap"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm_swap[i, j]), ha="center", va="center", color="black")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("No valid binary labels found in the saved predictions.")
    else:
        st.info(
            "The prediction CSV exists, but its label columns were not recognized. "
            "The threshold-based per-caption indicator is still available."
        )
        st.write("Available columns:", list(swap_test.columns))
else:
    st.info(
        "Run src/evaluate_swap_detection.py to generate "
        "results/swap_detection_results.csv and display the held-out test evaluation."
    )

st.caption(
    "These results come from a controlled synthetic COCO experiment and do not "
    "guarantee performance on naturally noisy datasets."
)


# ==================================================
# 10. IMAGE AND CAPTION INSPECTOR
# ==================================================

st.header("6. Image and Caption Inspector")
st.write(
    "Inspect individual images, their original captions, "
    "synthetic corruptions and GMM decisions."
)

if len(filtered) == 0:
    st.warning("No examples match the selected filters.")
    st.stop()

if "image_id" not in filtered.columns:
    st.error("Image ID column unavailable.")
    st.stop()

image_ids = filtered["image_id"].drop_duplicates().tolist()

selected_image = st.selectbox("Select an image", image_ids)

image_rows = filtered[filtered["image_id"] == selected_image]
image_filename = image_rows.iloc[0]["image_filename"]
image_path = ROOT / "data" / "raw" / "val2017" / image_filename

if image_path.exists():
    st.image(
        str(image_path),
        caption=f"COCO Image ID: {selected_image}",
        width=500,
    )
else:
    st.warning(f"Image not found: {image_path}")

st.write("### Caption comparisons")

for _, row in image_rows.iterrows():
    with st.container(border=True):
        st.write(f"**Caption ID:** {row.get('caption_id', 'N/A')}")
        st.write(f"**Corruption type:** {row['corruption_type']}")
        st.write(f"**GMM decision:** {row['filter_decision']}")

        st.write("**Original caption**")
        st.write(row["original_caption"])

        st.write("**Noisy caption**")
        st.write(row["noisy_caption"])

        a, b = st.columns(2)
        a.metric(
            "Original CLIP score",
            f"{row['original_clip_score']:.4f}",
        )
        b.metric(
            "Noisy CLIP score",
            f"{row['noisy_clip_score']:.4f}",
        )
        # Textual anomaly detection
        anomaly_result = analyze_caption(
            row["noisy_caption"],
            row["original_caption"],
        )

        st.write("**Textual Anomaly Detection**")

        if anomaly_result["has_anomaly"]:
            st.warning(
                "Anomaly detected: "
                + ", ".join(anomaly_result["anomaly_types"])
            )
        else:
            st.success("No known textual anomaly detected.")

        # CLIP-based potential swap indicator.
        swap_threshold = 0.203557
        st.write("**CLIP-based Swap Detection**")
        if pd.notna(row["noisy_clip_score"]) and row["noisy_clip_score"] <= swap_threshold:
            st.warning(
                f"POTENTIAL SWAP: Noisy CLIP score ({row['noisy_clip_score']:.4f}) "
                f"is at or below the validation-selected threshold ({swap_threshold:.6f})."
            )
        else:
            st.info(
                f"No potential swap flagged by the threshold ({swap_threshold:.6f}). "
                "This does not guarantee the caption is correct."
            )

        # Combined quality assessment
        combined_result = get_combined_decision(
            original_caption=row["original_caption"],
            noisy_caption=row["noisy_caption"],
            gmm_decision=row["filter_decision"],
            anomaly_result=anomaly_result,
            noisy_clip_score=row["noisy_clip_score"],
        )

        repair_result = repair_caption(
            noisy_caption=row["noisy_caption"],
            original_caption=row["original_caption"]
        )

        st.write("**Combined Quality Assessment**")
        st.metric(
            "Combined Decision",
            combined_result["decision"],
        )
        st.caption(f"Reason: {combined_result['reason']}")

        st.markdown("#### Caption Repair")

        st.write("**Original caption:**")
        st.write(row["original_caption"])

        st.write("**Noisy caption:**")
        st.write(row["noisy_caption"])

        st.write("**Repaired caption:**")
        st.write(repair_result["repaired_caption"])

        st.write(
            "**Repair applied:**",
            "Yes" if repair_result["repair_applied"] else "No"
        )

        st.write(
            "**Repair method:**",
            repair_result["repair_method"].replace("_", " ").title()
        )

# ==================================================
# 10. OBJECT-LEVEL HALLUCINATION VERIFICATION
# ==================================================

st.header("7. Object-Level Hallucination Verification")
st.write(
    "Compare objects mentioned in captions against "
    "the available COCO object annotations."
)
st.caption(
    "This is a preliminary object-mention check. COCO contains a limited "
    "set of object categories, so an unrecognized or unannotated object "
    "is not automatically a hallucination."
)

objects_df = load_objects()
all_categories = sorted(
    objects_df["object_name"].dropna().unique().tolist()
)

for _, row in image_rows.iterrows():
    st.subheader(f"Caption ID: {row.get('caption_id', 'N/A')}")

    captions_to_check = [
        ("Original Caption", row["original_caption"]),
        ("Noisy Caption", row["noisy_caption"]),
    ]

    for caption_type, caption in captions_to_check:
        result = verify_caption(
            row["image_id"],
            caption,
            objects_df,
        )

        st.write(f"**{caption_type}**")
        st.write(caption)

        if not result.get("annotation_available", False):
            st.warning(
                "NOT ASSESSABLE: No COCO object annotations are available "
                "for this image."
            )
            with st.expander("View COCO annotations"):
                st.write(result.get("annotated_objects", []))
            continue

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Supported object mentions**")
            supported = result.get("supported_objects", [])
            st.write(supported if supported else "None recognized")

        with col2:
            st.write("**Potentially unsupported mentions**")
            unsupported = result.get("unsupported_objects", [])
            st.write(unsupported if unsupported else "None recognized")

        status = result.get("verification_status", "NOT_ASSESSABLE")

        if status == "POTENTIALLY_UNSUPPORTED":
            st.warning(
                "POTENTIALLY UNSUPPORTED: At least one recognized object "
                "mention is absent from the available COCO annotations. "
                "This may indicate a mismatch, but is not proof of hallucination."
            )
        elif status == "SUPPORTED":
            st.success(
                "SUPPORTED: All recognized object mentions are present "
                "in the available COCO annotations."
            )
        else:
            st.info(
                "NOT ASSESSABLE: No recognized COCO object mentions were "
                "found in this caption, so this check cannot determine "
                "whether its objects are supported."
            )

        with st.expander("View COCO annotations"):
            st.write(result.get("annotated_objects", []))

    # Reference-assisted object omission detection.
    st.markdown("#### Object Omission Detection")

    omission_result = detect_object_omissions(
        row["original_caption"],
        row["noisy_caption"],
        all_categories
    )

    st.write(
        "**Objects in original caption:**",
        omission_result["original_objects"]
    )
    st.write(
        "**Objects in noisy caption:**",
        omission_result["noisy_objects"]
    )
    st.write(
        "**Potentially omitted objects:**",
        omission_result["omitted_objects"]
        if omission_result["omitted_objects"]
        else "None detected"
    )

    if omission_result["has_object_omission"]:
        st.warning(
            "POTENTIAL OBJECT OMISSION: Recognized object mentions in the "
            "original caption are absent from the noisy caption. This is "
            "reference-assisted and does not prove the noisy caption is incorrect."
        )
    else:
        st.info(
            "NO RECOGNIZED OBJECT OMISSION: No recognized COCO object "
            "mentions from the original caption are missing in the noisy caption."
        )

    st.divider()

# ==================================================
# 11. PROJECT INFORMATION
# ==================================================

st.header("8. About This Project")

st.markdown(
    """
This project investigates automated cleaning of noisy
image-text datasets using vision-language models.

**Current implemented components:**

- COCO dataset preprocessing
- Synthetic caption corruption
- CLIP image-text similarity scoring
- Gaussian Mixture Model-based filtering
- KEEP / REPAIR / DISCARD categorization
- Rule-based textual anomaly detection
- CLIP-threshold-based potential image-caption swap detection\n- Combined CLIP, GMM and textual-anomaly decision layer
- Preliminary COCO object-mention verification
- Reference-assisted object omission detection
- Rule-based junk removal and reference-based truncation recovery
- Quantitative evaluation and dashboard visualization

**Research objective:**

To investigate whether combining CLIP-based filtering,
caption repair and hallucination verification can improve
the reliability of image-text datasets.

**Current limitations:**

- Caption repair currently uses rule-based junk removal and reference-based truncation recovery. An independently generated caption repair model is not yet implemented.
- Reference-based truncation recovery requires access to the original caption and is intended only for controlled synthetic evaluation.
- Object-level verification performs preliminary object-mention matching against COCO annotations. Missing annotations do not prove hallucinations.
- Object omission detection compares original and noisy captions, so it is reference-assisted and intended for controlled synthetic evaluation; it does not independently establish visual omissions.
- The swap detector uses a validation-selected CLIP-score threshold; it is not a separately trained swap classifier.\n- The identical-caption override in the combined decision layer uses the original caption and is oracle-assisted, so it is intended only for controlled synthetic evaluation.\n- A separately trained hallucination verification classifier is not yet implemented.
- The synthetic corruption dataset may not represent the full range of noise found in real-world image-text datasets.
"""
)

st.success("Dashboard loaded successfully.")
