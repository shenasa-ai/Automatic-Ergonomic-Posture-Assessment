# Automated Ergonomic Posture Assessment in Office Environments

An RGB-only, training-free framework that maps **ROSA (Rapid Office Strain Assessment)** criteria onto 2D anatomical joint angles extracted from pre-trained pose estimation models (**OpenPifPaf**, **OpenPose**, and **MediaPipe**).

## Repository Structure

```text
.
├── src/
│   ├── main.py                      # End-to-end runner (side + front views + Table I & II generation)
│   ├── rule_provider.py             # ROSA-derived posture rules and angle computations
│   ├── pose_detector.py             # Abstract pose detector interface
│   ├── openpifpaf_pose_detector.py  # OpenPifPaf (tshufflenetv2k30) detector
│   ├── openpose_detector.py         # OpenPose (COCO / MPI / BODY_25) detector
│   ├── mediapipe_pose_detector.py   # MediaPipe Pose detector
│   ├── face_blurring.py             # Privacy-preserving face blurring
│   ├── heatmap_generator.py         # Per-segment ergonomic risk heatmap overlay
│   ├── generate_paper_images.py     # High-resolution paper figure generator
│   └── paper_rosi_panels.py         # Synthetic ROSA method diagrams
├── utils/
│   ├── Evaluation.py                # Classification metrics and Table I / II generator
│   ├── Plot.py                      # Angle distribution & skeleton plotting helpers
│   ├── fleiss_kapa.py               # Inter-rater reliability (Fleiss' kappa)
│   ├── final_label_images.py        # Multi-rater label aggregation
│   ├── clear_labels.py              # Label cleanup utility
│   └── run.py                       # Label-processing helper script
├── tests/
│   └── test_rule_provider.py        # Unit tests for RuleProvider rules & edge cases
├── labels/                          # Expert annotations & majority-vote ground truth
├── input/                           # Dataset images (side & front viewpoints)
├── models/                          # Pose model prototxts / weights
├── PaperImages/                     # Camera-placement & method figures
├── report.md                        # Detailed rule audit (Code vs. Paper vs. ROSA vs. Table I)
└── requirements.txt                 # Python dependencies
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Assessment & Generating Table I

Run **all three models** (`MediaPipe`, `OpenPifPaf`, `OpenPose`) on **all side and front images** in `input/main_input/`, save per-image predictions (`output/pred_<model>_side.csv` and `output/pred_<model>_front.csv`), and generate **Table I** (`output/table1.csv`, `output/table1.md`) and **Table II** (`output/table2.csv`, `output/table2.md`):

```bash
python src/main.py
```

Useful options:
- Fast batch evaluation (skip saving per-image overlay JPGs and heatmaps):
  ```bash
  python src/main.py --no_plots
  ```
- Run specific pose model(s) only:
  ```bash
  python src/main.py --models Openpifpaf --no_plots
  ```
- Regenerate Table I & Table II immediately from existing prediction CSVs in `output/`:
  ```bash
  python src/main.py --eval_only
  ```
- Report metrics with neutral posture (`1`) as the positive class instead of improper posture (`2`):
  ```bash
  python src/main.py --eval_only --pos_label 1
  ```

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```
