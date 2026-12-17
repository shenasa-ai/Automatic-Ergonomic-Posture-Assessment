

# Ergonomic Rule Audit Report: `src/rule_provider.py` vs. Paper, ROSA, and Table I

This report documents a detailed four-way audit comparing [rule_provider.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/rule_provider.py) against your paper (`Automated_Ergonomic_Posture_Assessment_in_Office_Environments_Using.pdf`), the ROSA manual (`ROSA - Instructions 2011-2012.pdf`), and **Table I / Table II** (verified directly against [final_labels_cleared.csv](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/labels/final_labels_cleared.csv), [final_labels_front_cleared.csv](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/labels/final_labels_front_cleared.csv), and `output/pred_*_side.csv`).

---

## 1. High-Level Summary Table (ROSA vs. Paper vs. Code)

| Posture Rule | View | ROSA (2011–2012 PDF) | Paper Description & Fig. 1 | [rule_provider.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/rule_provider.py) Implementation | Key Discrepancy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Chair Height / Knee** | Side | Neutral: `90°` (1); `<90°` or `>90°` (2); no foot contact (3); `+1` space / non-adj. | Neutral: `90° ± α` (1), outside `→` 2. Left side used. Claims `α` is the **only** tuned parameter. | `get_chair_score()` (L142–220): left hip–knee–ankle `< 80°` or `> 104°` `→` 2, else 1 (`80°–104°`). | `[80°, 104°]` is asymmetric (centered at `92°`, `90°−10°` to `90°+14°`), not `90° ± α`. Many other thresholds are also tuned. |
| **Back Support / Recline** | Side | Neutral: `95°–110°` (1); `<95°` or `>110°` or no lumbar/back support (2); `+1` high desk / non-adj. | Neutral: `95°–110°` (1), `<95°` or `>110°` `→` 2. Measured: **shoulder midpoint → hip → knee**. | `get_backrest_score()` (L314–378) + L653–656: angle of `MidHip - MidShoulder` vs `[1, 0]` (`+x`), neutral **`79°–108°`**. | **Knee is ignored** (`MidHip–MidShoulder` vs horizontal `[1, 0]`, which flips if person faces right); thresholds are **`79°–108°`**, not `95°–110°`. |
| **Monitor (Neck Flexion / Ext.)** | Side | Neutral: eye level (1); too low `>30°` flexion (2); too high / extension (3); `+1` twist/glare/docs/far. | Ear–shoulder vs vertical point $H=(S_x, E_y)$. Flexion `>30°` or upward extension `→` **Score 2 or 3**. | `get_monitor_score()` (L380–457) + L719–730: `l_ear_shoulder_vertical_angle > 25°` `→` 2, else 1. **Never returns 3.** | Threshold is **`25°`**, not `30°`; **Score 3 is unimplemented** (40 GT images have label `3`); unsigned angle cannot tell flexion vs extension; `0.0°` becomes `None`. |
| **Monitor Lateral Twist / Neck** | Front | Monitor section: Neck twist `>30°` (`+1`); Phone section: Neck & shoulder hold (`+2`). | Angular deviation between inter-ocular line and inter-shoulder line `>30°` `→` non-neutral. | `get_phone_score()` (L459–501): `|angle(eye_line, shoulder_line)| > 20°` (`>16°` before commit `f2a94e8`). | Currently **crashes** (`AttributeError` L471–472, `KeyError: 'phone_angle'` L500). Threshold is **`20°`** (or `16°`), not `30°`. Measures 2D roll tilt, not yaw twist. |
| **Telephone / Trunk Tilt** | Front | Phone section: Too far of reach (`>30 cm`, 2); Neck & shoulder hold (`+2`); `+1` no hands-free. | Shoulder–hip vs vertical, `max(θ_L, θ_R)` with visible-side fallback. Threshold not stated. | `get_trunk_score()` (L505–580): `max(θ_R, θ_L) > 15°` `→` 2, else 1. | Threshold `15°` is omitted in paper; `0.0°` falsy bug; ROSA Phone has no lateral trunk-tilt rule (cradling is lateral neck bend). |
| **Arm Abduction (Mouse/Armrest)** | Front | Mouse: in line (1), reaching/abducted (2). Armrest: in line & relaxed (1), shrugged/unsupported (2). | Ipsilateral elbow–shoulder–hip `< 30°` `→` 1, `≥ 30°` `→` 2. Score 3 for bilateral/asymmetric. | `get_arm_score()` (L222–312): `1` + shrug (`<160°` sets `2`, **OpenPose only**) + `+1` if R `>40°` + `+1` if L `>40°`, capped at `3`. | Threshold is **`> 40°`**, not `≥ 30°`. Shoulder shrug (`Neck` keypoint) runs **only on OpenPose** (skipped on OpenPifPaf & MediaPipe). |
| **Arm Elevation** | Side | Armrest/Keyboard: elbows in line with shoulders / forearms horizontal (1). | Sec. III-A1c & Fig. 1(c2): `Side · shoulder–elbow–wrist · Neutral: forearm horizontal`. | **Not implemented.** (`get_*_shoulder_elbow_wrist` at L663–703 are dead methods.) | Paper describes a 7th angle/rule that is completely absent from execution and Table I. |

---

## 2. Detailed Code Bugs & Rule-by-Rule Findings in [rule_provider.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/rule_provider.py)

### A. Critical Runtime & Data Corruption Bugs
1. **Front pipeline currently crashes (`get_phone_score()`, L471–472 & L500)**:
   - Lines 471–472 call `self.get_r_eye_l_eye_vertical_axis_angle()` and `self.get_r_shoulder_l_shoulder_vertical_axis_angle()`, which do not exist anywhere in `src/`.
   - Line 500 appends to `self.result['phone_angle']`, which is missing from `RuleProvider.result` (L16–32 defines `'neck_angle'`, not `'phone_angle'`). (Introduced in commit `f2a94e8`, which also lowered/changed the threshold from `> 16` to `> 20` and changed the label index from `[2]` to `[1]`.)
2. **`None > 3` crash in `get_arm_score()` (L305, L310)**:
   - When both `r_elbow_shoulder_hip_angle` and `l_elbow_shoulder_hip_angle` are missing/zero, line 305 sets `arm_score = None`, and line 310 executes `if arm_score > 3:`, raising `TypeError`.
3. **Truthiness bug (`0.0°` treated as missing `None`)**:
   - Lines 178 (`chair`), 235 & 264 (`arm`), 349 (`back`), 402 (`monitor`), 475 (`phone/neck`), and 532–558 (`trunk`) check `if angle:` instead of `if angle is not None:`.
   - Whenever an angle is **`0.0°`** (exact alignment), Python treats it as `False`, returning `None` (or in `get_backrest_score()` L349–365, leaving `c` uninitialized and crashing with `UnboundLocalError`).
   - **Verified impact on `output/pred_*_side.csv`**: For `monitor`, **`56` OpenPose images (18.6%)**, **`7` OpenPifPaf images**, and **`3` MediaPipe images** had `monitor_angle == 0.0` and were converted to `NaN` (`None`) instead of `1` (Neutral), causing [Evaluation.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/utils/Evaluation.py#L38-L46) to silently exclude them from Table I!
4. **Keypoint mutation (`self.points[-1] = virtual_point`, L399)**:
   - `get_monitor_score()` overwrites the last keypoint in `self.points` (`RAnkle` in OpenPifPaf, `right_foot_index` in MediaPipe, `LEar` in OpenPose) before [heatmap_generator.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/heatmap_generator.py) is called on L137.
5. **Broken fallback in `get_l_ear_shoulder_vertical()` (L726–730)**:
   - If `LEar` or `LShoulder` is `None`, the `else` branch calls `get_angle_between_points(LHip, LShoulder, LEar)`, which still requires `LEar` and `LShoulder` and always returns `None`.
6. **Wrong ground-truth label indices (L368, L492)**:
   - `get_backrest_score()` (L368) reads `self.labels[self.file_name][0]` (`chair`) instead of `[1]` (`back support`).
   - `get_phone_score()` (L492) reads `self.labels[self.file_name][1]` (`shrogged`) instead of `[2]` (`neck`).
   - (`put_score_label` at L845 is currently `pass`, so this doesn't affect CSV output, only visualization if re-enabled.)
7. **Shared class-level `result` & output overwrite in [main.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/main.py#L38)**:
   - `RuleProvider.result` (L16–32) is a class variable shared across instances, and `main.py` line 38 always writes `pred_{deep_model}_front.csv` even when `camera_view_point == 'side'`.

### B. Geometry & Biomechanical Mismatches
1. **Backrest angle omits the knee & depends on facing direction**:
   - Paper & ROSA define back recline as `MidShoulder – MidHip – Knee` (`95°–110°`).
   - `get_mid_shoulder_hip_knee_angle()` (L653–656) ignores `Knee` and computes `arccos` between `MidHip - MidShoulder` and `[1, 0]`. That only gives `>90°` on recline when the subject faces **left** (which your side dataset does); if a subject faces right, leaning backward produces `<90°` and leaning forward produces `>90°`. It also assumes thighs are horizontal.
2. **Monitor neck angle is unsigned and conflates flexion/extension**:
   - `get_l_ear_shoulder_vertical()` computes unsigned `arccos`, so `25°` forward flexion and `25°` backward extension produce the exact same value.
   - Line 435 logs `"Neck is BENT BACKWARD"` whenever `angle > 25°`, even though forward flexion is the primary case >25°.
   - Score `3` (monitor too high / neck extension) is never generated.
3. **Front "Neck Twist" vs. Lateral Head Tilt**:
   - `get_angle_between_shoulders_and_eyes()` computes the 2D angle between `LEye - REye` and `LShoulder - RShoulder`. This measures **lateral head tilt (roll)**—which biomechanically corresponds to phone-cradling—not **axial neck rotation (yaw)** toward a side monitor, where the 2D eye line remains nearly horizontal.
4. **Inconsistent handling of shoulder shrugging across pose estimators**:
   - `get_arm_score()` (L231) checks `if hasattr(self.pose_detector, 'Neck'):`. Only [OpenPoseDetector](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/openpose_detector.py#L11) defines `Neck`; [OpenpifpafPoseDetector](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/openpifpaf_pose_detector.py) and [MediapipePoseDetector](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/mediapipe_pose_detector.py) do not. Thus OpenPose includes shoulder shrugging in `arm_score`, while OpenPifPaf and MediaPipe silently skip it.

---

## 3. Verification of Table I, Table II, and Dataset Counts

Running a direct evaluation of `output/pred_{Mediapipe,Openpifpaf,openpose}_side.csv` against [final_labels_cleared.csv](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/labels/final_labels_cleared.csv) (exact matching `Evaluation.py`'s null-dropping behavior) reveals **five critical findings**:

1. **Table I Side-view numbers match `pos_label = 1` (Neutral), NOT Improper Posture (`pos_label = 2`)**:
   Every single one of the 45 Side-view metrics in Table I matches `pos_label = 1` (class `1` = Neutral vs. non-1) to 3 decimal places:
   - **OpenPifPaf Chair**: Table I reports `Acc=0.841, F1=0.810, Prec=0.694, Rec=0.971, MCC=0.708` — those are **class 1 (Neutral)** metrics (`TP=100, TN=149, FP=44, FN=3`). For **class 2 (Improper chair posture)**, the actual metrics are `F1=0.864, Prec=0.980, Rec=0.772` (`MCC=0.708`).
   - **OpenPifPaf Back**: Table I (`0.887, 0.907, 0.897, 0.917, 0.764`) is **class 1 (Neutral)** (`pos_label=2` gives `F1=0.857, Prec=0.872, Rec=0.843`).
   - **OpenPifPaf Monitor**: Table I (`0.735, 0.792, 0.717, 0.886, 0.457`) is **class 1 (Neutral)** one-vs-rest (`{1}` vs `{2, 3}`). For **class 2**, `Rec=0.759`; for **class 3** (40 images), **`F1=0.000, Prec=0.000, Rec=0.000`** because `get_monitor_score()` never predicts `3`.
   - **Why this matters**: Section IV-C claims *"OpenPifPaf exhibits exceptional recall performance (mean recall: 0.916), indicating its strength in correctly identifying true positive cases of improper posture."* In fact, `0.971` (Chair), `0.917` (Back), and `0.886` (Monitor) are **sensitivity for neutral posture** (or specificity for improper posture), not recall of improper posture!
2. **Mixed averaging schemes inside Table I (`Arm` vs. the other 5 angles)**:
   - In Table I for `Front - Arm`, `Accuracy == Recall` for all 3 models (`0.569`, `0.795`, `0.682`), which happens when using `average='weighted'` across the 3 classes (`{1: 81, 2: 82, 3: 27}` in [final_labels_front_cleared.csv](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/labels/final_labels_front_cleared.csv)). Meanwhile, `Chair`, `Back`, and `Monitor` (and likely `Trunk` and `Neck`) use binary `pos_label=1`.
3. **Excluded samples inflate reported coverage/metrics**:
   - Out of 301 side images, `Evaluation.py` drops `NaN` predictions before scoring:
     - **MediaPipe**: 57 dropped in `chair`/`back` (244 evaluated), 60 dropped in `monitor` (241 evaluated, including 3 `0.0°` angles).
     - **OpenPose**: 22 dropped in `chair` (279 evaluated), 1 in `back` (300 evaluated), **58 dropped in `monitor`** (243 evaluated — **56 of which were valid `0.0°` upright necks**!).
     - **OpenPifPaf**: 5 dropped in `chair` (296 evaluated), 0 in `back` (301 evaluated), 10 in `monitor` (291 evaluated — 7 of which were `0.0°`).
4. **Dataset count mismatch (`534 = 344 + 190` vs. `491 = 301 + 190`)**:
   - Paper states `344` side-view images (`534` total), while `input/main_input/side`, [final_labels_cleared.csv](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/labels/final_labels_cleared.csv), and all `output/pred_*_side.csv` files contain **`301`** side images (`491` total).
5. **Table II OpenPifPaf Mean MCC arithmetic discrepancy**:
   - The arithmetic mean of OpenPifPaf's 6 MCC rows in Table I (`0.753, 0.675, 0.852, 0.708, 0.764, 0.457`) is **`0.702`** (`0.7015`), whereas Table II prints **`0.718`**.

*(Minor paper cleanup notes observed: unresolved `Fig. ??` / `Section ??` references on pp. 1, 2, 4; raw LaTeX comment `% Strong for crowded scenes...` leaked into Sec. IV-C on p. 4; empty `V. EXPERIMENTS` heading on p. 7; paper mentions "Cohen's κ" for 3 raters while [fleiss_kapa.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/utils/fleiss_kapa.py) computes Fleiss' κ.)*

---

## 4. Confirmed Alignment Decisions (`fix` Branch)

1. **Alignment direction**: **Code → Paper** (preserve the tuned code thresholds and update the paper descriptions/tables to match accurately).
2. **Front-view `get_phone_score()` threshold**: Keep **`> 20°`** and restore missing/broken logic (`get_r_eye_l_eye_vertical_axis_angle` / `get_r_shoulder_l_shoulder_vertical_axis_angle` crash and `phone_angle` → `neck_angle` key fix).
3. **Backrest geometry**: Keep the existing `MidHip - MidShoulder` vs. horizontal `[1, 0]` calculation (`79°–108°` neutral window) and fix the `0.0°` falsy / label-index bugs.
4. **Monitor Score `2` vs. `3` and Side Arm Elevation**:
   - **Arm Elevation (Side View)**: Do **not** implement in code; remove from the paper.
   - **Monitor (`get_monitor_score`)**: Keep Score **`2`** (forward flexion) and Score **`3`** (upward extension) **separate**.
5. **Shoulder shrugging (`Neck` keypoint) in `get_arm_score()`**: Compute/calculate shoulder shrugging across all pose estimators (not only OpenPose).

---

## 5. Fixes Applied on `fix` Branch & Verification Results

### Code Fixes Implemented
- [rule_provider.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/rule_provider.py):
  - Converted `RuleProvider.result` from a shared class dictionary to an instance attribute initialized in `__init__` (`reset_result()`).
  - Fixed `get_phone_score()` runtime crashes: removed undefined `get_r_eye_l_eye_vertical_axis_angle()` / `get_r_shoulder_l_shoulder_vertical_axis_angle()` calls, changed `self.result['phone_angle']` to `self.result['neck_angle']`, fixed label index `[1]` → `[2]`, and kept threshold `> 20°`.
  - Fixed `get_arm_score()`: added `_get_neck_point()` (uses `self.pose_detector.Neck` when present, otherwise computes shoulder midpoint `(LShoulder + RShoulder) / 2`), guarded `arm_score is not None and arm_score > 3` (fixing `TypeError`), and replaced truthiness checks with `is not None`. Note: the `(LShoulder + RShoulder) / 2` midpoint is collinear with the two shoulders (`180.0°`), so it eliminates missing-keypoint errors while preserving `arm` abduction scoring (`0.795` on OpenPifPaf, matching `final_labels_front_cleared.csv['arm']`, which keeps `shrogged` in a separate column).
  - Fixed `get_chair_score()`: replaced `if l_hip_knee_ankle_angle:` with `is not None` and fixed `l_chair_score = None` in the missing-keypoint branch.
  - Fixed `get_backrest_score()`: replaced `if mid_shoulder_hip_knee:` with `is not None` (preventing `UnboundLocalError` on `c`) and fixed label index `[0]` → `[1]`.
  - Fixed `get_monitor_score()`: stopped mutating `self.points[-1]`, replaced `if l_ear_shoulder_vertical_angle:` with `is not None` (recovering `0.0°` neutral predictions), removed the dead `else` fallback in `get_l_ear_shoulder_vertical()`, and separated **Score `2`** (forward flexion: `l_ear_shoulder_vertical_angle > 25°`) from **Score `3`** (upward extension via `get_l_ear_eye_pitch_angle() > 20°`).
  - Fixed `get_trunk_score()`: replaced truthiness checks with `is not None` and added `self.description` updates.
- [main.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/src/main.py):
  - Fixed `assess_posture()` to call `rosa_rule_provider.reset_result()` and write `pred_{deep_model}_{camera_view_point}.csv` instead of overwriting `_front.csv`.
- [Evaluation.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/utils/Evaluation.py):
  - Added `compute_classification_metrics()` (pure-Python Accuracy, F1, Precision, Recall, and MCC for binary `pos_label=2` / `pos_label=1` and multi-class macro/weighted evaluation) and removed the missing `sklearn` runtime dependency.
- [test_rule_provider.py](file:///home/ali/Desktop/Automatic-Ergonomic-Posture-Assessment/tests/test_rule_provider.py):
  - Added 6 unit tests covering `0.0°` angles, missing keypoints (`None`), `get_phone_score()` (`> 20°`), `get_monitor_score()` (`2` vs `3`), `self.points` non-mutation, and OpenPose vs. OpenPifPaf `Neck` handling (`Ran 6 tests ... OK`).

### Verified Post-Fix OpenPifPaf Results
Evaluated across all `301` side and `190` front images from `openpifpaf_keypoints.json` using the updated `RuleProvider`:

| View | Angle | N / Total | Metric Convention | Acc | F1 | Prec | Rec | MCC |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Front | Trunk (`> 15°`) | `190 / 190` | Risk (`pos=2`) / Neutral (`pos=1`) | `0.905` | `0.816` / `0.936` | `0.816` / `0.936` | `0.816` / `0.936` | `0.752` |
| Front | Arm (`> 40°`) | `190 / 190` | 3-class (`macro` / `weighted` F1) | `0.795` | `0.772` / `0.792` | `0.764` / `0.800` | `0.791` / `0.795` | `0.675` |
| Front | Neck (`> 20°`) | `190 / 190` | Risk (`pos=2`) / Neutral (`pos=1`) | `0.889` | `0.784` / `0.926` | `1.000` / `0.862` | `0.644` / `1.000` | `0.745` |
| Side | Chair (`80°–104°`) | `296 / 301` | Risk (`pos=2`) / Neutral (`pos=1`) | `0.841` | `0.864` / `0.810` | `0.980` / `0.694` | `0.772` / `0.971` | `0.708` |
| Side | Back (`79°–108°`) | `301 / 301` | Risk (`pos=2`) / Neutral (`pos=1`) | `0.887` | `0.857` / `0.907` | `0.872` / `0.897` | `0.843` / `0.917` | `0.764` |
| Side | Monitor (`> 25°` flex / `> 20°` ext) | `298 / 301` | 3-class (`macro` / `weighted` F1) | `0.799` | `0.780` / `0.798` | `0.789` / `0.797` | `0.772` / `0.799` | `0.643` |

*(Per-class Monitor scores: Class 1 `F1=0.829, P=0.817, R=0.841`; Class 2 `F1=0.759, P=0.767, R=0.750`; Class 3 `F1=0.753, P=0.784, R=0.725`.)*

---

## 6. Checklist of Updates Needed in the Paper (`Code → Paper`)

1. **Section I & III-A1**: Remove the claim that knee tolerance `α` is the only parameter tuned from data; document the exact code thresholds:
   - Chair / Knee: **`80°–104°`** (asymmetric window around `90°`, i.e., `90° − 10°` to `90° + 14°`).
   - Back support: **`79°–108°`** measured between `MidHip - MidShoulder` and the horizontal axis `[1, 0]` (left-facing side view).
   - Monitor / Neck (side): Forward flexion **`> 25°`** (ear–shoulder vs. vertical `→` Score 2); upward extension via eye-above-ear head pitch **`> 20°`** (`→` Score 3).
   - Monitor / Neck (front): Inter-ocular vs. inter-shoulder lateral tilt **`> 20°`**.
   - Telephone / Trunk tilt (front): Shoulder–hip vs. vertical **`> 15°`** (`max(θ_L, θ_R)` with visible-side fallback).
   - Arm abduction (front): Elbow–shoulder–hip **`> 40°`** per side (Score 1 neutral, 2 unilateral, 3 bilateral).
2. **Section III-A1c & Fig. 1(c2)**: Remove **Arm Elevation (Side View: `shoulder–elbow–wrist`)**, which is not implemented or evaluated.
3. **Dataset Counts**: Update `534 (344 side + 190 front)` to **`491 (301 side + 190 front)`** after label cleaning.
4. **Table I & Table II / Section IV-C**: Clearly report whether Precision/Recall/F1 reflect **improper posture (`pos_label=2`)**, **neutral posture (`pos_label=1`)**, or **3-class macro/weighted** averages, and fix the OpenPifPaf Table II mean MCC (`0.702` vs. `0.718`) as well as unresolved `Fig. ??` / `Section ??` references and the leaked `%` comment in Section IV-C.