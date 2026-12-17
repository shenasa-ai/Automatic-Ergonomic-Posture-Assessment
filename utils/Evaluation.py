import math
import os
import pandas as pd
from typing import Dict, List, Optional, Tuple


def _accuracy_score(y_true, y_pred) -> float:
    total = len(y_true)
    if total == 0:
        return 0.0
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / total


def compute_classification_metrics(y_true, y_pred, pos_label: int = 2) -> Dict[str, float]:
    """Compute Accuracy, F1, Precision, Recall, and MCC (binary or multi-class)."""
    labels = sorted(set(y_true) | set(y_pred))
    acc = _accuracy_score(y_true, y_pred)

    def _binary(lbl: int):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        tn = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b != lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
        return {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec, 'mcc': mcc}

    if len(labels) <= 2:
        return _binary(pos_label)

    # Multi-class: compute macro, weighted, and per-class MCC (Gorodkin generalization)
    per_cls = {lbl: _binary(lbl) for lbl in labels}
    supports = {lbl: sum(1 for a in y_true if a == lbl) for lbl in labels}
    total = len(y_true)
    # Multi-class MCC
    c = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    s = total
    pk = {lbl: sum(1 for b in y_pred if b == lbl) for lbl in labels}
    tk = supports
    sum_pk_tk = sum(pk[k] * tk[k] for k in labels)
    sum_pk2 = sum(pk[k] ** 2 for k in labels)
    sum_tk2 = sum(tk[k] ** 2 for k in labels)
    mcc_den = math.sqrt(max(0.0, (s ** 2 - sum_pk2) * (s ** 2 - sum_tk2)))
    mc_mcc = (c * s - sum_pk_tk) / mcc_den if mcc_den else 0.0

    macro_f1 = sum(per_cls[k]['f1'] for k in labels) / len(labels)
    macro_p = sum(per_cls[k]['precision'] for k in labels) / len(labels)
    macro_r = sum(per_cls[k]['recall'] for k in labels) / len(labels)
    weighted_f1 = sum(per_cls[k]['f1'] * supports[k] for k in labels) / total
    weighted_p = sum(per_cls[k]['precision'] * supports[k] for k in labels) / total
    weighted_r = sum(per_cls[k]['recall'] * supports[k] for k in labels) / total

    return {
        'accuracy': acc,
        'f1': macro_f1,
        'precision': macro_p,
        'recall': macro_r,
        'mcc': mc_mcc,
        'weighted_f1': weighted_f1,
        'weighted_precision': weighted_p,
        'weighted_recall': weighted_r,
        'per_class': per_cls,
    }


def calculate_accuracy(
    pred_path: str,
    actual_path: str,
    pred_part: Optional[str] = None,
    actual_part: Optional[str] = None,
    exclude_images=None,
    error_analys=True
) -> float:
    """
    Calculate the accuracy between predicted and actual labels.
    """
    if exclude_images is None:
        exclude_images = []
    else:
        exclude_images = list(exclude_images)

    pred_df = pd.read_csv(pred_path).sort_values('image_number')
    actual_df = pd.read_csv(actual_path).sort_values('image_number')

    if pred_df.shape[0] != actual_df.shape[0]:
        raise ValueError("The 'image_number' columns in predicted and actual data do not match.")

    null_indices = pred_df[pred_df[pred_part].isnull().values.tolist()]['image_number'].values
    if null_indices is not None:
        exclude_images.extend(null_indices)

    if exclude_images:
        pred_df = pred_df[~pred_df['image_number'].isin(exclude_images)]
        actual_df = actual_df[~actual_df['image_number'].isin(exclude_images)]
        print(f'{exclude_images} Did not consider in result calculations')

    if error_analys:
        pred_series = pred_df[pred_part].reset_index(drop=True)
        actual_series = actual_df[actual_part].reset_index(drop=True)
        mismatches = actual_series[actual_series != pred_series].index.tolist()
        failures = [actual_df['image_number'].iloc[img] for img in mismatches]
        print(failures)

    if pred_part is None and actual_part is None:
        return _accuracy_score(actual_df.to_numpy().tolist(), pred_df.to_numpy().tolist())
    if pred_part is None or actual_part is None:
        raise ValueError("Both 'pred_part' and 'actual_part' must be provided if one is specified.")
    return _accuracy_score(actual_df[actual_part].astype(int).tolist(), pred_df[pred_part].astype(int).tolist())


def _format_markdown_table(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generate_table_1_and_2(
    output_dir: str,
    side_labels_path: str,
    front_labels_path: str,
    models: Optional[List[str]] = None,
    pos_label: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate side and front prediction CSVs in `output_dir` against ground-truth
    labels and write Table I (`table1.csv`, `table1.md`) and Table II
    (`table2.csv`, `table2.md`).
    """
    if models is None:
        models = ["Mediapipe", "Openpifpaf", "openpose"]

    display_names = {
        "mediapipe": "MediaPipe",
        "openpifpaf": "OpenPifPaf",
        "openpose": "OpenPose",
    }
    view_specs = [
        ("Front", "front", front_labels_path, [("Trunk", "trunck", "trunck"), ("Arm", "arm", "arm"), ("Neck", "neck", "neck")]),
        ("Side", "side", side_labels_path, [("Chair", "chair", "chair"), ("Back", "back", "back"), ("Monitor", "monitor", "monitor")]),
    ]

    rows = []
    for model_key in models:
        model_label = display_names.get(model_key.lower(), model_key)
        for view_label, view_slug, gt_path, angle_specs in view_specs:
            pred_path = os.path.join(output_dir, f"pred_{model_key}_{view_slug}.csv")
            if not os.path.exists(pred_path) or not os.path.exists(gt_path):
                continue
            pred_df = pd.read_csv(pred_path)
            if pred_df.empty or "image_number" not in pred_df.columns:
                continue
            pred_df["image_number"] = pd.to_numeric(pred_df["image_number"], errors="coerce")
            pred_df = pred_df.dropna(subset=["image_number"]).copy()
            pred_df["image_number"] = pred_df["image_number"].astype(int)
            gt_df = pd.read_csv(gt_path)

            for angle_label, pred_col, gt_col in angle_specs:
                if pred_col not in pred_df.columns or gt_col not in gt_df.columns:
                    continue
                merged = gt_df[["image_number", gt_col]].merge(
                    pred_df[["image_number", pred_col]],
                    on="image_number",
                    suffixes=("_act", "_pred"),
                ).dropna()
                if merged.empty:
                    continue
                yt = merged[f"{gt_col}_act"].astype(int).tolist()
                yp = merged[f"{pred_col}_pred"].astype(int).tolist()
                m = compute_classification_metrics(yt, yp, pos_label=pos_label)
                rows.append({
                    "Model": model_label,
                    "Viewpoint": view_label,
                    "Angle": angle_label,
                    "Evaluated": f"{len(yt)}/{len(gt_df)}",
                    "Accuracy": round(m["accuracy"], 3),
                    "F1-Score": round(m["f1"], 3),
                    "Precision": round(m["precision"], 3),
                    "Recall": round(m["recall"], 3),
                    "MCC": round(m["mcc"], 3),
                })

    table1_df = pd.DataFrame(rows)
    if not table1_df.empty:
        table2_df = (
            table1_df.groupby("Model", sort=False)[["Accuracy", "F1-Score", "Precision", "Recall", "MCC"]]
            .mean()
            .round(3)
            .reset_index()
        )
    else:
        table2_df = pd.DataFrame(columns=["Model", "Accuracy", "F1-Score", "Precision", "Recall", "MCC"])

    os.makedirs(output_dir, exist_ok=True)
    table1_df.to_csv(os.path.join(output_dir, "table1.csv"), index=False)
    table2_df.to_csv(os.path.join(output_dir, "table2.csv"), index=False)

    md1 = _format_markdown_table(table1_df) if not table1_df.empty else "No predictions evaluated."
    md2 = _format_markdown_table(table2_df) if not table2_df.empty else "No predictions evaluated."
    with open(os.path.join(output_dir, "table1.md"), "w") as f:
        f.write(md1 + "\n")
    with open(os.path.join(output_dir, "table2.md"), "w") as f:
        f.write(md2 + "\n")

    print("\n=== TABLE I: Performance Across Viewpoints and Body Angles ===")
    print(md1)
    print("\n=== TABLE II: Overall Performance Summary by Model ===")
    print(md2)

    return table1_df, table2_df