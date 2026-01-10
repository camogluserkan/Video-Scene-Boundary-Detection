"""
BBC Dataset Benchmark - Multi-Algorithm Comparison

Evaluates scene detection algorithms on BBC Planet Earth dataset:

Raw Features (Inception-v3 + Cosine Distance):
  1. OSG_DP - Classic dynamic programming
  2. Spectral - Graph-based clustering

Learned Features (Trained Embedding Network):
  3. Learnable_OSG - Original learnable model
  4. Learnable_OSG_DP - DP algorithm with learned embeddings
  5. Learnable_Spectral - Spectral clustering with learned embeddings

Also evaluates TransNet shot detection accuracy.
"""

import os
import glob
import json
import numpy as np
from src.scene_detection import SceneDetector
from src.shot_detection import ShotDetector
from src.feature_extraction import FeatureExtractor

# Configuration
BBC_DATA_DIR = os.path.join("data", "bbc_data")
VIDEOS_DIR = os.path.join(BBC_DATA_DIR, "videos")
SCENES_DIR = os.path.join(BBC_DATA_DIR, "annotations", "scenes", "annotator_0")
SHOTS_DIR = os.path.join(BBC_DATA_DIR, "annotations", "shots")
RESULTS_DIR = os.path.join("data", "results", "bbc_benchmark")

TOLERANCE_FRAMES = 50  # ~2 seconds at 25fps


def parse_bbc_shots(file_path):
    """Parses BBC shot annotation file."""
    shots = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                shots.append((int(parts[0]), int(parts[1])))
    return shots


def parse_scene_file(file_path):
    """Parses BBC scene annotation file."""
    with open(file_path, 'r') as f:
        content = f.read().strip()
        if not content:
            return []
        return [int(x) for x in content.split(',')]


def calculate_f1(pred_frames, gt_frames, tolerance):
    """Calculates F1-score with frame tolerance."""
    if not gt_frames:
        return 0.0
    
    tp = 0
    gt_matched = [False] * len(gt_frames)

    for pred in pred_frames:
        for i, gt in enumerate(gt_frames):
            if abs(pred - gt) <= tolerance and not gt_matched[i]:
                tp += 1
                gt_matched[i] = True
                break

    precision = tp / len(pred_frames) if pred_frames else 0
    recall = tp / len(gt_frames) if gt_frames else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return f1


def calculate_shot_f1(detected_boundaries, gt_shots, tolerance=5):
    """Calculates F1-score for shot detection."""
    gt_boundaries = [shot[0] for shot in gt_shots[1:]]
    pred_boundaries = detected_boundaries
    
    if not gt_boundaries:
        return 1.0 if not pred_boundaries else 0.0
    
    tp = 0
    gt_matched = [False] * len(gt_boundaries)
    
    for pred in pred_boundaries:
        for i, gt in enumerate(gt_boundaries):
            if abs(pred - gt) <= tolerance and not gt_matched[i]:
                tp += 1
                gt_matched[i] = True
                break
    
    precision = tp / len(pred_boundaries) if pred_boundaries else 0
    recall = tp / len(gt_boundaries) if gt_boundaries else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return f1


def compute_raw_distance_matrix(features):
    """Computes cosine distance matrix from raw features."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features_norm = features / (norms + 1e-8)
    similarity = np.dot(features_norm, features_norm.T)
    distance = 1.0 - np.clip(similarity, 0, 1)
    np.fill_diagonal(distance, 0)
    return distance


def boundaries_to_frames(boundaries, shots_data):
    """Converts shot boundary indices to frame numbers."""
    frames = []
    for idx in boundaries:
        idx = int(idx)
        if 0 <= idx < len(shots_data):
            if isinstance(shots_data[idx], dict):
                frames.append(shots_data[idx].get('end_frame', 0))
            elif isinstance(shots_data[idx], (list, tuple)):
                frames.append(shots_data[idx][1])
    return frames


def evaluate_video(video_name, scene_detector, shot_detector, feature_extractor):
    """Runs all algorithms on a video and returns F1 scores."""
    print(f"\n{'='*60}")
    print(f"Processing: {video_name}")
    print('='*60)

    # Paths
    video_path = os.path.join(VIDEOS_DIR, f"{video_name}.mp4")
    gt_shot_file = os.path.join(SHOTS_DIR, f"{video_name}.txt")
    gt_scene_file = os.path.join(SCENES_DIR, f"{video_name}.txt")

    video_results_dir = os.path.join(RESULTS_DIR, video_name)
    os.makedirs(video_results_dir, exist_ok=True)

    # Step 1: Shot Detection
    print("\n[1] Shot Detection (TransNet)...")
    shot_detector.shot_boundaries = []
    shot_detector.detect(video_path)
    shot_detector.save_results(video_results_dir, video_path)

    detected_shots_data = shot_detector._calculate_shot_durations()
    num_shots = len(detected_shots_data)
    print(f"    Detected {num_shots} shots")

    # Calculate Shot Detection F1
    gt_shots = parse_bbc_shots(gt_shot_file)
    shot_f1 = calculate_shot_f1(shot_detector.shot_boundaries, gt_shots, tolerance=5)
    print(f"    Shot Detection F1: {shot_f1:.4f}")

    # Step 2: Load/Extract Raw Features
    print("\n[2] Loading features...")
    keyframes_dir = os.path.join(video_results_dir, f"{video_name}_keyframes")
    features_path = os.path.join(RESULTS_DIR, "features", f"{video_name}_features.npy")
    
    if os.path.exists(features_path):
        raw_features = np.load(features_path)
    else:
        all_keyframes = sorted([
            os.path.join(keyframes_dir, f) 
            for f in os.listdir(keyframes_dir) 
            if f.endswith('.jpg') or f.endswith('.png')
        ])
        raw_features = feature_extractor.extract_features(all_keyframes)
        os.makedirs(os.path.dirname(features_path), exist_ok=True)
        np.save(features_path, raw_features)
    
    print(f"    Features shape: {raw_features.shape}")

    # Step 3: Compute Distance Matrices
    print("\n[3] Computing distance matrices...")
    
    # RAW distance matrix (Inception-v3 + Cosine)
    raw_dist_matrix = compute_raw_distance_matrix(raw_features)
    print(f"    Raw distance matrix: min={raw_dist_matrix.min():.4f}, max={raw_dist_matrix.max():.4f}")
    
    # LEARNED distance matrix (from trained model)
    scenes_learnable, learned_dist_matrix = scene_detector.detect_scenes(
        video_name,
        detected_shots_data,
        keyframes_dir,
        video_results_dir,
        return_dist_matrix=True
    )
    print(f"    Learned distance matrix: min={learned_dist_matrix.min():.4f}, max={learned_dist_matrix.max():.4f}")

    # Ground Truth Scene Boundaries (in frames)
    gt_scene_indices = parse_scene_file(gt_scene_file)
    gt_boundaries_frames = []
    for shot_idx in gt_scene_indices:
        if 0 < shot_idx < len(gt_shots):
            gt_boundaries_frames.append(gt_shots[shot_idx][0])

    # Estimate K
    K = scene_detector.osg_algo.estimate_num_scenes_geometric(learned_dist_matrix)
    K = max(2, min(K, num_shots - 1))
    print(f"    Estimated K: {K}")

    # Step 4: Run All Algorithms
    print("\n[4] Running scene detection algorithms...")
    results = {}

    # ===== RAW FEATURES =====
    print("    --- Raw Features ---")
    
    # OSG_DP (raw)
    try:
        boundaries = scene_detector.osg_algo.get_optimal_sequence_add(raw_dist_matrix, K)
        pred_frames = boundaries_to_frames(boundaries[:-1], detected_shots_data)
        results['OSG_DP'] = calculate_f1(pred_frames, gt_boundaries_frames, TOLERANCE_FRAMES)
    except Exception as e:
        results['OSG_DP'] = 0.0
    print(f"    OSG_DP:             F1 = {results['OSG_DP']:.4f}")

    # Spectral (raw)
    try:
        boundaries = scene_detector.osg_algo.spectral_clustering_temporal(raw_dist_matrix, K)
        pred_frames = boundaries_to_frames(boundaries[:-1], detected_shots_data)
        results['Spectral'] = calculate_f1(pred_frames, gt_boundaries_frames, TOLERANCE_FRAMES)
    except Exception as e:
        results['Spectral'] = 0.0
    print(f"    Spectral:           F1 = {results['Spectral']:.4f}")

    # ===== LEARNED FEATURES =====
    print("    --- Learned Features ---")
    
    # Learnable_OSG (original - already computed)
    pred_frames = [s['start_frame'] for s in scenes_learnable[1:]]
    results['Learnable_OSG'] = calculate_f1(pred_frames, gt_boundaries_frames, TOLERANCE_FRAMES)
    print(f"    Learnable_OSG:      F1 = {results['Learnable_OSG']:.4f}")

    # Learnable_OSG_DP (DP algorithm with learned distance matrix)
    try:
        boundaries = scene_detector.osg_algo.get_optimal_sequence_add(learned_dist_matrix, K)
        pred_frames = boundaries_to_frames(boundaries[:-1], detected_shots_data)
        results['Learnable_OSG_DP'] = calculate_f1(pred_frames, gt_boundaries_frames, TOLERANCE_FRAMES)
    except Exception as e:
        results['Learnable_OSG_DP'] = 0.0
    print(f"    Learnable_OSG_DP:   F1 = {results['Learnable_OSG_DP']:.4f}")

    # Learnable_Spectral (Spectral with learned distance matrix)
    try:
        boundaries = scene_detector.osg_algo.spectral_clustering_temporal(learned_dist_matrix, K)
        pred_frames = boundaries_to_frames(boundaries[:-1], detected_shots_data)
        results['Learnable_Spectral'] = calculate_f1(pred_frames, gt_boundaries_frames, TOLERANCE_FRAMES)
    except Exception as e:
        results['Learnable_Spectral'] = 0.0
    print(f"    Learnable_Spectral: F1 = {results['Learnable_Spectral']:.4f}")

    # Add shot detection F1
    results['Shot_Detection'] = shot_f1

    # Save results
    eval_result = {
        "video": video_name,
        "num_shots": num_shots,
        "estimated_K": K,
        "gt_scenes": len(gt_scene_indices),
        "f1_scores": results
    }

    with open(os.path.join(video_results_dir, f"{video_name}_evaluation.json"), 'w') as f:
        json.dump(eval_result, f, indent=4)

    return results


def main():
    """Main benchmark entry point."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Initialize detectors
    print("Initializing detectors...")
    scene_detector = SceneDetector()
    if scene_detector.model is None:
        print("Failed to load scene model")
        return

    feature_extractor = FeatureExtractor()

    try:
        shot_detector = ShotDetector(method='transnet')
    except:
        print("TransNet unavailable, using histogram")
        shot_detector = ShotDetector(method='histogram')

    # Find videos
    video_files = sorted(glob.glob(os.path.join(VIDEOS_DIR, "*.mp4")))
    if not video_files:
        print("No videos found")
        return

    # Run benchmark
    all_results = {
        'Shot_Detection': [],
        'OSG_DP': [],
        'Spectral': [],
        'Learnable_OSG': [],
        'Learnable_OSG_DP': [],
        'Learnable_Spectral': []
    }

    for video_path in video_files:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        try:
            results = evaluate_video(video_name, scene_detector, shot_detector, feature_extractor)
            for key in all_results:
                if key in results:
                    all_results[key].append(results[key])
        except Exception as e:
            print(f"Error processing {video_name}: {e}")
            import traceback
            traceback.print_exc()

    # Print Summary
    print("\n")
    print("=" * 70)
    print("BENCHMARK RESULTS - F1 SCORES")
    print("=" * 70)
    print(f"{'Algorithm':<20} {'Average F1':>12} {'Min':>8} {'Max':>8}")
    print("-" * 70)
    
    print("--- Shot Detection ---")
    scores = all_results['Shot_Detection']
    if scores:
        print(f"{'Shot_Detection':<20} {np.mean(scores):>12.4f} {np.min(scores):>8.4f} {np.max(scores):>8.4f}")
    
    print("\n--- Raw Features ---")
    for algo in ['OSG_DP', 'Spectral']:
        scores = all_results[algo]
        if scores:
            print(f"{algo:<20} {np.mean(scores):>12.4f} {np.min(scores):>8.4f} {np.max(scores):>8.4f}")
    
    print("\n--- Learned Features ---")
    for algo in ['Learnable_OSG', 'Learnable_OSG_DP', 'Learnable_Spectral']:
        scores = all_results[algo]
        if scores:
            print(f"{algo:<20} {np.mean(scores):>12.4f} {np.min(scores):>8.4f} {np.max(scores):>8.4f}")

    print("=" * 70)
    
    # Save summary
    summary = {
        'algorithm_f1_averages': {
            algo: float(np.mean(all_results[algo])) if all_results[algo] else 0
            for algo in all_results
        },
        'per_video_results': all_results
    }
    
    with open(os.path.join(RESULTS_DIR, "benchmark_summary.json"), 'w') as f:
        json.dump(summary, f, indent=4)
    
    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
