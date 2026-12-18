"""Lazy exports for the utils package so optional dependencies are not required on submodule import."""

__all__ = [
    "FleissKappa",
    "finalize_image_labels",
    "calculate_accuracy",
    "clean_labels",
    "draw_skeleton",
]


def __getattr__(name: str):
    if name == "FleissKappa":
        from .fleiss_kapa import FleissKappa
        return FleissKappa
    if name == "finalize_image_labels":
        from .final_label_images import finalize_image_labels
        return finalize_image_labels
    if name == "calculate_accuracy":
        from .Evaluation import calculate_accuracy
        return calculate_accuracy
    if name == "clean_labels":
        from .clear_labels import clean_labels
        return clean_labels
    if name == "draw_skeleton":
        from .Plot import draw_skeleton
        return draw_skeleton
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
