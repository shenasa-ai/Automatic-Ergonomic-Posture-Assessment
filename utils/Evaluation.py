import math
import pandas as pd
from typing import Dict, Optional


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