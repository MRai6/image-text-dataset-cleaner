# Automated Cleaning of Noisy Image-Text Datasets

A modular prototype for identifying and handling noisy image-caption pairs using CLIP similarity scoring, Gaussian Mixture Model (GMM) filtering, rule-based text anomaly detection, caption repair, and COCO annotation-based object checks.

## Overview

Image-text datasets can contain incorrect, irrelevant, truncated, or mismatched captions. This project explores a modular pipeline for analysing synthetic noise in image-caption pairs using a selected subset of the Microsoft COCO 2017 validation dataset.

Three controlled corruption types are used:
- **Caption swaps:** a caption is replaced with one belonging to another image.
- **Junk insertion:** irrelevant promotional text is added.
- **Truncation:** part of the original caption is removed.

The prototype produces a combined `KEEP`, `REPAIR`, or `DISCARD` decision and provides a Streamlit dashboard for inspecting examples and evaluation results.

> **Research scope:** This is an applied prototype evaluated on controlled synthetic corruption. Results should not be interpreted as guaranteed performance on naturally noisy datasets.

## Features

- COCO caption and object-annotation preprocessing
- Image-level train, validation, and test splitting
- Synthetic caption corruption
- CLIP image-text similarity scoring (`openai/clip-vit-base-patch32`)
- GMM-based `KEEP` / `REPAIR` / `DISCARD` filtering
- Rule-based textual anomaly detection
- Promotional-text removal and reference-assisted truncation recovery
- CLIP-threshold-based potential swap detection
- COCO object-mention verification
- Reference-assisted object-omission detection
- Combined decision layer
- Streamlit dashboard

## Pipeline Architecture

```mermaid
flowchart TD
    A[COCO images and captions] --> B[Preprocessing]
    B --> C[Image-level train / validation / test split]
    C --> D[Synthetic caption corruption]
    D --> E[CLIP image-text similarity scoring]
    E --> F[GMM filtering]
    D --> G[Rule-based text anomaly detection]
    E --> H[CLIP threshold-based swap detection]
    F --> I[Combined decision layer]
    G --> I
    H --> I
    I --> J[KEEP / REPAIR / DISCARD]
    J --> K[Caption repair]
    J --> L[COCO object verification]
    J --> M[Reference-assisted omission detection]
    K --> N[Streamlit dashboard]
    L --> N
    M --> N
```

The combined decision layer applies this priority:
1. Identical original and noisy captions are assigned `KEEP`. This is an oracle-assisted override for the controlled synthetic experiment.
2. A noisy CLIP score at or below `0.203557` is flagged as a potential swap and assigned `DISCARD`.
3. Detected textual anomalies are assigned `REPAIR`.
4. Otherwise, the GMM decision is retained.

The original-caption equality check is not suitable for deployment settings where the original caption is unavailable.

## Dataset and Experimental Setup

The experiment uses a selected subset of the **COCO 2017 validation dataset**.

| Property | Count |
|---|---:|
| Selected images | 1,000 |
| Image-caption pairs | 5,002 |
| Clean captions | 3,502 |
| Corrupted captions | 1,500 |
| Swap corruptions | 750 |
| Junk insertions | 375 |
| Truncations | 375 |
| COCO object annotations | 7,713 |
| Object categories | 80 |

Images were split before corruption, and captions belonging to the same image were kept in the same split.

| Split | Images |
|---|---:|
| Training | 700 |
| Validation | 150 |
| Test | 150 |

Synthetic swap donors were restricted to the same split.

## Methods

### CLIP similarity scoring
`openai/clip-vit-base-patch32` calculates image-text similarity scores for original and noisy captions. Scores are used for analysis, GMM filtering, and potential swap detection.

### GMM-based filtering
A Gaussian Mixture Model is fitted on training-split CLIP scores. Components are ordered by their mean score and mapped to `DISCARD` (lowest), `REPAIR` (middle), and `KEEP` (highest). The fitted model is then applied to the other splits.

### Text anomaly detection
A rule-based detector identifies known promotional phrases and potential truncations. Truncation detection compares the noisy caption with the original caption and is therefore reference-assisted.

### Caption repair
The repair module removes known promotional phrases and restores a truncated caption from the original when the noisy text matches its prefix. It does not use an independently trained generative caption-repair model.

### CLIP-based swap detection
A threshold is selected using the validation split. The selected threshold is `0.203557`; noisy-caption scores at or below this value are flagged as `POTENTIAL_SWAP`. It is a threshold-based detector, not a separately trained swap classifier.

### Object verification and omission detection
Recognized object mentions are compared with available COCO object annotations. Mentions absent from annotations are labelled potentially unsupported, not confirmed hallucinations. Omission detection compares object mentions in original and noisy captions; it is reference-assisted and does not independently verify objects visually.

## Evaluation Results

Results below come from the controlled synthetic COCO experiment.

### Module-wise metrics

| Module | Evaluation subset | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| GMM filtering | Held-out test | 65.33% | 45%* | 83%* | 58%* |
| Text anomaly detection | Clean, junk, truncation | 97.62% | 95.64% | 90.67% | 93.09% |
| CLIP swap detection | Held-out test (750 pairs) | 98.67% | 97.12% | 93.52% | 0.9528 |

*GMM precision, recall, and F1 refer to the corrupted class and are rounded.*

### CLIP swap detection confusion matrix

Rows are actual labels; columns are predictions.

| Actual / Predicted | Non-swap | Swap |
|---|---:|---:|
| Non-swap | 639 | 3 |
| Swap | 7 | 101 |

### Text anomaly detection confusion matrix

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 3,471 | 31 |
| Anomaly | 70 | 680 |

### GMM filtering confusion matrix

| Actual / Predicted | Clean | Corrupted |
|---|---:|---:|
| Clean | 308 | 222 |
| Corrupted | 38 | 182 |

### Caption repair

| Metric | Result |
|---|---:|
| Captions evaluated | 5,002 |
| Corrupted captions | 1,500 |
| Repair attempts on corrupted captions | 758 |
| Exact recovery across all captions | 27.07% |
| Successful attempts | 406 |
| Success rate among attempts | 53.56% |
| Reduction in average word-level edit distance | 26.61% |
| Clean captions modified | 44 |
| Clean modification rate | 1.26% |

Truncation recovery achieved 100% exact recovery because it uses the original caption as a reference. This is not independent generative recovery.

### Final integration output

The final integration test processed all 5,002 caption pairs.

| Combined decision | Count |
|---|---:|
| KEEP | 3,533 |
| REPAIR | 731 |
| DISCARD | 738 |

These are integration counts, not an independently measured overall classification accuracy. The identical-caption override is oracle-assisted.

## Project Structure

```text
image-text-dataset-cleaner/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   │   └── annotations/
│   └── processed/
├── results/
├── src/
│   ├── caption_repair.py
│   ├── clip_filtering.py
│   ├── clip_scoring.py
│   ├── combined_decision.py
│   ├── create_splits_and_corruption.py
│   ├── data_preprocessing.py
│   ├── evaluate_caption_repair.py
│   ├── evaluate_swap_detection.py
│   ├── evaluate_text_anomalies.py
│   ├── final_pipeline_check.py
│   ├── inspect_repair_failures.py
│   ├── object_verification.py
│   ├── test_combined_decision.py
│   └── text_anomaly_detection.py
├── .gitignore
└── README.md
```

## Installation and Usage

### Prerequisites
- Python
- Git
- COCO 2017 validation images and required annotations
- Sufficient storage and memory for model dependencies and inference

### 1. Clone

```bash
git clone https://github.com/MRai6/image-text-dataset-cleaner.git
cd image-text-dataset-cleaner
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install pandas numpy matplotlib scikit-learn streamlit transformers torch pillow
```

The Transformers library downloads the CLIP model when the scoring script first runs. Model download and inference require suitable network access and local resources.

### 4. Prepare the data

Place COCO 2017 validation images in:

```text
data/raw/val2017/
```

Place the required COCO annotation JSON files in:

```text
data/raw/annotations/annotations/
```

Run scripts from the repository root, in pipeline order:

```powershell
python src/data_preprocessing.py
python src/create_splits_and_corruption.py
python src/clip_scoring.py
python src/clip_filtering.py
```

Then run evaluations:

```powershell
python src/evaluate_text_anomalies.py
python src/evaluate_caption_repair.py
python src/evaluate_swap_detection.py
```

Some scripts depend on outputs from earlier stages.

### 5. Launch the dashboard

```powershell
python -m streamlit run app/streamlit_app.py
```

### 6. Run tests and integration check

```powershell
python src/test_combined_decision.py
python -m src.final_pipeline_check
```

The integration check writes `results/final_pipeline_check.csv`.

> The repository excludes raw COCO images and selected unused annotation downloads. Obtain the required COCO source files separately when reproducing the experiment from scratch.

## Limitations

- Synthetic corruption may not represent naturally occurring image-text noise.
- GMM filtering has false positives and assigns many clean captions to `REPAIR`.
- Text anomaly detection is rule-based and depends on predefined patterns.
- Caption repair is rule-based; truncation recovery uses the original caption.
- Swap detection uses a validation-selected CLIP threshold, not a separately trained classifier.
- Object verification depends on COCO annotation coverage.
- Omission detection compares original and noisy captions rather than independently verifying visual omissions.
- The combined identical-caption override uses the original caption and is intended only for controlled synthetic evaluation.

## Future Work

- Evaluate on naturally noisy image-text datasets.
- Explore image-grounded generative caption repair.
- Improve object-level verification using visual grounding or detection models.
- Develop omission detection that does not require the original caption.
- Evaluate threshold robustness across datasets and corruption types.
- Investigate calibration and alternatives to GMM filtering.
- Add automated tests for dashboard and data-processing edge cases.

## Acknowledgements

The experimental dataset is based on [Microsoft COCO](https://cocodataset.org/). The image-text model used is [CLIP](https://github.com/openai/CLIP).

## Repository

[MRai6/image-text-dataset-cleaner](https://github.com/MRai6/image-text-dataset-cleaner)
