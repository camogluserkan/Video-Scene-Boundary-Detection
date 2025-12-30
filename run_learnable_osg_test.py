"""
Convenience script:
- Loads the Learnable OSG model (train first via train_learnable_osg.py).
- Runs shot detection + learnable OSG scene detection on the 11th BBC video.
"""

import os
from pathlib import Path

from src.shot_detection import ShotDetector
from src.scene_detection import SceneDetector
from benchmark_bbc import (
    load_ground_truth_shots,
    load_ground_truth_scenes,
    evaluate_shots,
    evaluate_scenes,
    GT_SHOTS_DIR,
)


VIDEO_NAME = "11_Deserts"
VIDEO_PATH = os.path.join("data", "bbc_data", "videos", f"{VIDEO_NAME}.mp4")
OUTPUT_DIR = os.path.join("data", "results", "bbc_learnable_osg", VIDEO_NAME)


def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found at {VIDEO_PATH}")

    detector = ShotDetector(method="transnet")
    shot_boundaries = detector.detect(VIDEO_PATH)
    detector.save_results(OUTPUT_DIR, VIDEO_PATH)

    keyframes_dir = os.path.join(OUTPUT_DIR, f"{VIDEO_NAME}_keyframes")
    scene_detector = SceneDetector()
    scenes = scene_detector.detect_scenes(
        VIDEO_PATH, shot_boundaries, keyframes_dir, method="learnable_osg"
    )

    scene_json = os.path.join(OUTPUT_DIR, f"{VIDEO_NAME}_learnable_scenes.json")
    scene_detector.save_results(scenes, scene_json)
    print(f"✓ Learnable OSG scenes saved to {scene_json}")

    # --- Simple evaluation on this single video (using annotator ground truth) ---
    try:
        # Shot F1
        gt_shots = load_ground_truth_shots(os.path.join(GT_SHOTS_DIR, f"{VIDEO_NAME}.txt"))
        shot_f1 = evaluate_shots(shot_boundaries, gt_shots)["f1"] if gt_shots else None

        # Scene F1 (learnable)
        gt_scene_indices = load_ground_truth_scenes(VIDEO_NAME)
        scene_f1 = evaluate_scenes(scenes, gt_scene_indices) if gt_scene_indices else None

        print("\n=== Single-Video Evaluation (11_Deserts) ===")
        if shot_f1 is not None:
            print(f"Shot F1: {shot_f1:.4f}")
        else:
            print("Shot F1: GT not found")
        if scene_f1 is not None:
            print(f"Learnable OSG Scene F1: {scene_f1:.4f}")
        else:
            print("Learnable OSG Scene F1: GT not found")
        print("===========================================")
    except Exception as e:
        print(f"Evaluation skipped due to error: {e}")


if __name__ == "__main__":
    os.makedirs(Path(OUTPUT_DIR).parent, exist_ok=True)
    main()

