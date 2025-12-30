"""
BBC Planet Earth Dataset Benchmark Script

This script evaluates the performance of the Shot Detection and Scene Detection
pipeline against the ground truth data provided in the BBC Planet Earth dataset.

It calculates:
1. Shot Detection Metrics: Precision, Recall, F1-Score.
2. Scene Detection Metrics: F1-Score (based on scene boundary cuts) for both OSG and Spectral Clustering.

Usage:
    Ensure videos are in 'data/bbc_data/videos/'
    Run: python benchmark_bbc.py
"""

import os
import sys
import glob
import gc
from tqdm import tqdm
from typing import List, Dict, Tuple

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from src.shot_detection import ShotDetector
from src.scene_detection import SceneDetector

# --- Configuration ---
BBC_DATA_ROOT = "data/bbc_data"
VIDEOS_DIR = os.path.join(BBC_DATA_ROOT, "videos")
GT_SHOTS_DIR = os.path.join(BBC_DATA_ROOT, "annotations", "shots")
GT_SCENES_DIR = os.path.join(BBC_DATA_ROOT, "annotations", "scenes")
RESULTS_DIR = "data/results/bbc_benchmark"

def load_ground_truth_shots(txt_path: str) -> List[Tuple[int, int]]:
    """Loads shot start/end frames from BBC format txt file."""
    shots = []
    if not os.path.exists(txt_path):
        return []
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                shots.append((int(parts[0]), int(parts[1])))
    return shots

def load_ground_truth_scenes(video_name: str) -> List[List[int]]:
    """
    Loads scene annotations from all annotators.
    Returns a list of lists, where each inner list contains shot indices that start a new scene.
    """
    scene_ground_truths = []
    annotator_dirs = glob.glob(os.path.join(GT_SCENES_DIR, "annotator_*"))
    
    for ann_dir in annotator_dirs:
        txt_path = os.path.join(ann_dir, f"{video_name}.txt")
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                content = f.read().strip()
                if content:
                    # Indices are comma-separated
                    indices = [int(x) for x in content.split(',')]
                    scene_ground_truths.append(indices)
    
    return scene_ground_truths

def evaluate_shots(detected_boundaries: List[int], gt_shots: List[Tuple[int, int]], tolerance: int = 5):
    """Evaluates shot boundary detection."""
    gt_cuts = [end for start, end in gt_shots[:-1]] 
    
    tp = 0
    gt_matched = [False] * len(gt_cuts)
    det_matched = [False] * len(detected_boundaries)
    
    for i, gt_cut in enumerate(gt_cuts):
        for j, det_cut in enumerate(detected_boundaries):
            if abs(gt_cut - det_cut) <= tolerance:
                if not gt_matched[i] and not det_matched[j]:
                    tp += 1
                    gt_matched[i] = True
                    det_matched[j] = True
                    break
    
    fp = len(detected_boundaries) - tp
    fn = len(gt_cuts) - tp
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {"precision": precision, "recall": recall, "f1": f1}

def evaluate_scenes(detected_scenes: List[Dict], gt_scene_indices_list: List[List[int]]):
    """Evaluates scene detection against multiple annotators."""
    det_scene_cuts = []
    for scene in detected_scenes:
        if scene['shot_indices']:
            det_scene_cuts.append(scene['shot_indices'][0])
    
    scores = []
    for gt_indices in gt_scene_indices_list:
        gt_set = set(gt_indices)
        det_set = set(det_scene_cuts)
        
        gt_cuts = {x for x in gt_set if x > 0}
        det_cuts = {x for x in det_set if x > 0}
        
        tp = len(gt_cuts.intersection(det_cuts))
        fp = len(det_cuts - gt_cuts)
        fn = len(gt_cuts - det_cuts)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        scores.append(f1)
    
    avg_f1 = sum(scores) / len(scores) if scores else 0
    return avg_f1

def run_benchmark():
    if not os.path.exists(VIDEOS_DIR):
        print(f"Error: Videos directory not found at {VIDEOS_DIR}")
        return

    video_files = glob.glob(os.path.join(VIDEOS_DIR, "*.mp4")) + \
                  glob.glob(os.path.join(VIDEOS_DIR, "*.avi")) + \
                  glob.glob(os.path.join(VIDEOS_DIR, "*.mkv"))
    
    if not video_files:
        print(f"No video files found in {VIDEOS_DIR}")
        return

    print(f"Found {len(video_files)} videos. Starting benchmark...")
    
    shot_detector = ShotDetector(method='transnet')
    scene_detector = SceneDetector()
    
    results = []

    print(f"{'VIDEO':<30} | {'SHOT F1':<8} | {'OSG F1':<8} | {'LEARN F1':<9} | {'SPECTRAL F1':<11}")
    print("-" * 95)

    for video_path in video_files: # tqdm removed to not interfere with internal progress bars
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        gc.collect() # Clean up memory
        
        # 1. Shot Detection
        try:
            detected_boundaries = shot_detector.detect(video_path)
            temp_shot_dir = os.path.join(RESULTS_DIR, video_name)
            shot_detector.save_results(temp_shot_dir, video_path)
            keyframes_dir = os.path.join(temp_shot_dir, f"{video_name}_keyframes")
        except Exception as e:
            print(f"Shot detection error {video_name}: {e}")
            continue

        # Evaluate Shot
        gt_shots = load_ground_truth_shots(os.path.join(GT_SHOTS_DIR, f"{video_name}.txt"))
        shot_f1 = evaluate_shots(detected_boundaries, gt_shots)['f1'] if gt_shots else 0.0

        # Load Scene GT
        gt_scene_indices = load_ground_truth_scenes(video_name)

        # 2. Scene Detection (OSG)
        try:
            scenes_osg = scene_detector.detect_scenes(video_path, detected_boundaries, keyframes_dir, method='osg')
            osg_f1 = evaluate_scenes(scenes_osg, gt_scene_indices) if gt_scene_indices else 0.0
        except Exception as e:
            print(f"OSG Error: {e}")
            osg_f1 = 0.0
        
        # 2b. Scene Detection (Learnable OSG)
        try:
            scenes_learn = scene_detector.detect_scenes(video_path, detected_boundaries, keyframes_dir, method='learnable_osg')
            learn_f1 = evaluate_scenes(scenes_learn, gt_scene_indices) if gt_scene_indices else 0.0
        except Exception as e:
            print(f"Learnable OSG Error: {e}")
            learn_f1 = 0.0
            
        gc.collect() 

        # 3. Scene Detection (Spectral)
        try:
            scenes_spec = scene_detector.detect_scenes(video_path, detected_boundaries, keyframes_dir, method='spectral')
            spec_f1 = evaluate_scenes(scenes_spec, gt_scene_indices) if gt_scene_indices else 0.0
        except Exception as e:
            print(f"Spectral Error: {e}")
            spec_f1 = 0.0

        print(f"{video_name[:28]:<30} | {shot_f1:.4f}   | {osg_f1:.4f}   | {learn_f1:.4f}   | {spec_f1:.4f}")
        results.append((shot_f1, osg_f1, learn_f1, spec_f1))

    print("-" * 75)
    if results:
        avg_shot = sum(r[0] for r in results) / len(results)
        avg_osg = sum(r[1] for r in results) / len(results)
        avg_learn = sum(r[2] for r in results) / len(results)
        avg_spec = sum(r[3] for r in results) / len(results)
        print(f"AVERAGE                        | {avg_shot:.4f}   | {avg_osg:.4f}   | {avg_learn:.4f}   | {avg_spec:.4f}")

if __name__ == "__main__":
    run_benchmark()
