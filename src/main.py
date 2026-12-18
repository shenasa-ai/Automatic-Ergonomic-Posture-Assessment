import argparse
import os
import sys
import cv2
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
UTILS_DIR = os.path.join(REPO_ROOT, "utils")
for p in (SRC_DIR, REPO_ROOT, UTILS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from openpose_detector import OpenPoseDetector
from mediapipe_pose_detector import MediapipePoseDetector
from openpifpaf_pose_detector import OpenpifpafPoseDetector
from rule_provider import RuleProvider
from utils.Evaluation import generate_table_1_and_2


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def build_pose_detector(model_name: str):
    key = model_name.strip().lower()
    if key == "openpifpaf":
        return OpenpifpafPoseDetector(), "Openpifpaf"
    if key == "openpose":
        return OpenPoseDetector(), "openpose"
    if key == "mediapipe":
        return MediapipePoseDetector(), "Mediapipe"
    raise ValueError(f"Unsupported pose model: {model_name}")


def assess_posture(root_dir, camera_view_point, model_key, pose_detector, rosa_rule_provider, args):
    rosa_rule_provider.reset_result()
    view_output_dir = os.path.join(args.output_path, f"{model_key}_{camera_view_point}")
    os.makedirs(view_output_dir, exist_ok=True)
    log_path = os.path.join(view_output_dir, "log.txt")
    if os.path.exists(log_path):
        os.remove(log_path)

    files = sorted(
        f for f in os.listdir(root_dir)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    )
    for file_name in files:
        image = cv2.imread(os.path.join(root_dir, file_name))
        if image is None:
            continue
        resized_image = pose_detector.preprocess_image(image)
        points = pose_detector.get_joint_points()
        rosa_rule_provider.get_posture_status(
            resized_image,
            points,
            file_name,
            camera_view_point,
            view_output_dir,
            args.front_labels_path,
            args.side_labels_path,
            draw_joint_points=not args.no_plots,
            save_plots=not args.no_plots,
        )
        print("*******************************************************************************************")

    os.makedirs(args.output_path, exist_ok=True)
    out_csv = os.path.join(args.output_path, f"pred_{model_key}_{camera_view_point}.csv")
    pd.DataFrame({k: pd.Series(v) for k, v in rosa_rule_provider.result.items()}).to_csv(out_csv, index=False)
    print(f"Saved {camera_view_point} predictions to {out_csv}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run ROSA ergonomic posture assessment on side and front images and generate Table I & II."
    )
    parser.add_argument(
        "--input_path",
        default=os.path.join(REPO_ROOT, "input", "main_input"),
        help="Path to input directory containing 'side' and 'front' subdirectories.",
    )
    parser.add_argument(
        "--output_path",
        default=os.path.join(REPO_ROOT, "output"),
        help="Path to output directory for prediction CSVs, visuals, and Table I/II.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Pose models to execute (Openpifpaf, Mediapipe, openpose, or 'all' [default]).",
    )
    parser.add_argument(
        "--front_labels_path",
        default=os.path.join(SRC_DIR, "front_labels.csv"),
        help="Front per-image labels CSV used for visualization.",
    )
    parser.add_argument(
        "--side_labels_path",
        default=os.path.join(SRC_DIR, "side_labels.csv"),
        help="Side per-image labels CSV used for visualization.",
    )
    parser.add_argument(
        "--gt_front_path",
        default=os.path.join(REPO_ROOT, "labels", "final_labels_front_cleared.csv"),
        help="Ground-truth front labels CSV for Table I/II evaluation.",
    )
    parser.add_argument(
        "--gt_side_path",
        default=os.path.join(REPO_ROOT, "labels", "final_labels_cleared.csv"),
        help="Ground-truth side labels CSV for Table I/II evaluation.",
    )
    parser.add_argument(
        "--pos_label",
        type=int,
        default=2,
        choices=[1, 2],
        help="Positive class for binary metrics (2 = improper posture [default], 1 = neutral).",
    )
    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Skip saving per-image overlay JPGs and heatmaps (faster batch CSV + Table I generation).",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip pose inference and generate Table I & II from existing prediction CSVs in output_path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_path, exist_ok=True)

    if len(args.models) == 1 and args.models[0].lower() == "all":
        requested_models = ["Mediapipe", "Openpifpaf", "openpose"]
    else:
        requested_models = args.models

    if not args.eval_only:
        side_dir = os.path.join(args.input_path, "side")
        front_dir = os.path.join(args.input_path, "front")
        for model_name in requested_models:
            try:
                pose_detector, model_key = build_pose_detector(model_name)
            except Exception as exc:
                print(f"[Warning] Skipping {model_name}: {exc}")
                continue
            rosa_rule_provider = RuleProvider(pose_detector)
            if os.path.isdir(side_dir):
                assess_posture(side_dir, "side", model_key, pose_detector, rosa_rule_provider, args)
            if os.path.isdir(front_dir):
                assess_posture(front_dir, "front", model_key, pose_detector, rosa_rule_provider, args)

    generate_table_1_and_2(
        output_dir=args.output_path,
        side_labels_path=args.gt_side_path,
        front_labels_path=args.gt_front_path,
        models=["Mediapipe", "Openpifpaf", "openpose"],
        pos_label=args.pos_label,
    )


if __name__ == "__main__":
    main()
