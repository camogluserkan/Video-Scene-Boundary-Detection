"""
Scene Detection Module

This module orchestrates Phase 2 of the project: grouping shots into semantic scenes.
It implements the "Optimal Sequential Grouping" (OSG) algorithm using the H_nrm cost function,
optimized with a pre-merging step to handle large videos efficiently.
It also supports Spectral Clustering with temporal constraints.

Process:
1. Extract features from shot keyframes (using CLIP).
2. Calculate a pairwise cosine distance matrix.
3. Estimate the optimal number of scenes (K).
4. Group shots into scenes using the H_nrm algorithm (with pre-merging) or Spectral Clustering.
5. Map results back to timecodes and generate a report.
"""

import os
import sys
import json
import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity

from src.feature_extraction import FeatureExtractor
from src.utils.visualization import save_shot_keyframes
from src.utils.video_utils import get_video_info
from src.utils.osg_algorithm import OptimalSequentialGrouping
from src.models.learnable_osg import LearnableOSG


class SceneDetector:
    """
    Main class for Scene Detection.
    """

    def __init__(
        self,
        feature_extractor: Optional[FeatureExtractor] = None,
        learnable_model_path: str = "data/models/learnable_osg_bbc.pth",
        device: Optional[str] = None,
    ):
        """
        Initialize the SceneDetector.

        Args:
            feature_extractor: An instance of FeatureExtractor. If None, creates a new one.
        """
        self.feature_extractor = feature_extractor if feature_extractor else FeatureExtractor()
        self.osg = OptimalSequentialGrouping()
        self.learnable_model_path = learnable_model_path
        self.learnable_model = None
        self.device = device

    def detect_scenes(self, video_path: str, shot_boundaries: List[int], keyframes_dir: str, method: str = 'osg') -> List[Dict]:
        """
        Execute the scene detection pipeline.

        Args:
            video_path: Path to the input video.
            shot_boundaries: List of frame indices where shots end (from Phase 1).
            keyframes_dir: Directory where keyframes for each shot are stored.
            method: 'osg', 'learnable_osg', or 'spectral'. Defaults to 'osg'.

        Returns:
            List[Dict]: A list of detected scenes with metadata.
        """
        print(f"\nStarting Scene Detection for: {video_path}")
        print(f"Method: {method.upper()}")
        
        # 1. Keyframe Verification
        # We need one image per shot.
        expected_shots = len(shot_boundaries) + 1
        
        # Check if keyframes exist
        existing_files = sorted([f for f in os.listdir(keyframes_dir) if f.endswith('.jpg')]) if os.path.exists(keyframes_dir) else []
        
        if len(existing_files) != expected_shots:
            print(f"Keyframes missing or count mismatch ({len(existing_files)} found, {expected_shots} expected).")
            print("Extracting keyframes from video...")
            save_shot_keyframes(video_path, shot_boundaries, keyframes_dir)
            existing_files = sorted([f for f in os.listdir(keyframes_dir) if f.endswith('.jpg')])
        else:
            print(f"✓ Found {len(existing_files)} existing keyframes.")

        keyframe_paths = [os.path.join(keyframes_dir, f) for f in existing_files]

        if not keyframe_paths:
            print("No keyframes found. Skipping scene detection.")
            return []

        # 2. Feature Extraction
        print("Extracting semantic features with CLIP...")
        features = self.feature_extractor.extract_features(keyframe_paths)
        
        # Save features for caching/debugging
        features_path = os.path.join(os.path.dirname(keyframes_dir), "..", "features", 
                                   f"{os.path.basename(video_path).split('.')[0]}_features.npy")
        self.feature_extractor.save_features(features, features_path)

        scene_boundaries_indices = []
        
        if method.lower() == 'spectral':
            scene_boundaries_indices = self._detect_with_spectral(features)
        elif method.lower() == 'learnable_osg':
            scene_boundaries_indices = self._detect_with_learnable_osg(features)
        else:
            # Default to OSG with Pre-Merging
            # Using conservative threshold to avoid over-merging
            scene_boundaries_indices = self._detect_with_osg_pre_merge(features, merge_threshold=0.90)

        # 5. Construct Output
        scenes = self._construct_scene_objects(video_path, shot_boundaries, scene_boundaries_indices, keyframe_paths)
        
        return scenes

    def _detect_with_spectral(self, features: np.ndarray) -> List[int]:
        """
        Applies Spectral Clustering.
        """
        print("Calculating similarity matrix...")
        
        # 1. Visual Similarity (Cosine)
        # features are already normalized, so dot product is cosine similarity
        visual_sim = np.dot(features, features.T)
        visual_sim = np.clip(visual_sim, 0, 1)
        
        # 2. Estimate K using the visual distance
        visual_dist = 1.0 - visual_sim
        np.fill_diagonal(visual_dist, 0)
        
        n_shots = features.shape[0]
        
        print("Estimating optimal scene count (K)...")
        try:
            estimated_k = self.osg.estimate_num_scenes(visual_dist, None)
            estimated_k = max(1, min(estimated_k, n_shots))
            print(f"Estimated Scene Count: {estimated_k}")
        except Exception as e:
            print(f"Error estimating K: {e}. Defaulting to N/10.")
            estimated_k = max(1, n_shots // 10)

        print(f"Applying Spectral Clustering (K={estimated_k})...")
        try:
            from sklearn.cluster import SpectralClustering
            # We use only visual similarity here to keep it simple and stable
            sc = SpectralClustering(n_clusters=estimated_k, affinity='precomputed', random_state=42)
            labels = sc.fit_predict(visual_sim)
            
            # Convert labels to boundaries
            return self._labels_to_boundaries(labels, n_shots)
            
        except ImportError:
            print("scikit-learn not installed.")
            return []
        except Exception as e:
            print(f"Spectral Clustering failed: {e}")
            return [n_shots - 1]

    def _detect_with_osg_pre_merge(self, features: np.ndarray, merge_threshold: float = 0.90) -> List[int]:
        """
        Applies OSG Algorithm with a Pre-Merging step to reduce dimensionality.
        
        1. Greedily merges adjacent shots if their similarity > merge_threshold.
        2. Runs OSG on the reduced set of 'super-shots'.
        3. Maps the boundaries back to original indices.
        """
        n_shots = len(features)
        print(f"Running OSG with Pre-Merging (Original shots: {n_shots})...")
        
        # --- Step 1: Pre-Merging ---
        # Map from super_shot_index -> list of original_shot_indices
        super_shots_indices = []
        current_super_shot = [0]
        
        for i in range(1, n_shots):
            # Calculate similarity with previous shot
            # optimized: dot product of two vectors
            sim = np.dot(features[i], features[i-1])
            
            if sim >= merge_threshold:
                # Merge into current super shot
                current_super_shot.append(i)
            else:
                # Start new super shot
                super_shots_indices.append(current_super_shot)
                current_super_shot = [i]
        
        # Append the last one
        super_shots_indices.append(current_super_shot)
        
        n_super_shots = len(super_shots_indices)
        print(f"Compressed {n_shots} shots into {n_super_shots} super-shots ({(1 - n_super_shots/n_shots)*100:.1f}% reduction).")
        
        # Compute features for super-shots (average of constituent shots)
        super_features = []
        for indices in super_shots_indices:
            # Mean of vectors
            vec_sum = np.sum(features[indices], axis=0)
            # Re-normalize
            norm = np.linalg.norm(vec_sum)
            if norm > 0:
                vec = vec_sum / norm
            else:
                vec = vec_sum
            super_features.append(vec)
        
        super_features = np.array(super_features)
        
        # --- Step 2: Distance Matrix on Super Shots ---
        sim_matrix = np.dot(super_features, super_features.T)
        sim_matrix = np.clip(sim_matrix, 0, 1)
        dist_matrix = 1.0 - sim_matrix
        np.fill_diagonal(dist_matrix, 0)
        
        # --- Step 3: Estimate K ---
        print("Estimating optimal scene count (K)...")
        try:
            estimated_k = self.osg.estimate_num_scenes(dist_matrix, None)
            estimated_k = max(1, min(estimated_k, n_super_shots))
            print(f"Estimated Scene Count: {estimated_k}")
        except Exception:
            estimated_k = max(1, n_super_shots // 5)
            
        # --- Step 4: Run OSG ---
        print(f"Applying OSG Algorithm on {n_super_shots} units...")
        try:
            # Returns indices of the LAST super-shot in each scene (0-based relative to super_features)
            super_boundaries = self.osg.blockDivideDSum(dist_matrix, estimated_k)
        except Exception as e:
            print(f"OSG failed: {e}. Returning default.")
            return [n_shots - 1]
            
        # --- Step 5: Map back to original indices ---
        original_boundaries = []
        for sb_idx in super_boundaries:
            # sb_idx is the index of the super-shot that ENDS the scene.
            # We need the index of the LAST original shot in that super-shot.
            sb_idx_int = int(sb_idx)
            if sb_idx_int >= n_super_shots: # Safety check
                sb_idx_int = n_super_shots - 1
                
            last_original_shot = super_shots_indices[sb_idx_int][-1]
            original_boundaries.append(last_original_shot)
            
        # Ensure last shot is included if not already
        if not original_boundaries or original_boundaries[-1] != n_shots - 1:
            original_boundaries.append(n_shots - 1)
            
        return sorted(list(set(original_boundaries)))

    def _detect_with_learnable_osg(self, features: np.ndarray) -> List[int]:
        """
        Uses the learnable OSG distance network trained on BBC data.
        """
        if not os.path.exists(self.learnable_model_path):
            raise FileNotFoundError(
                f"Learnable OSG weights not found at {self.learnable_model_path}. "
                "Run train_learnable_osg.py first."
            )

        if self.learnable_model is None:
            print(f"Loading Learnable OSG model from {self.learnable_model_path}...")
            self.learnable_model, _ = LearnableOSG.load(
                self.learnable_model_path, device=self.device
            )

        print("Computing learned distance matrix...")
        dist_matrix = self.learnable_model.compute_distance(features)
        np.fill_diagonal(dist_matrix, 0)

        print("Estimating optimal scene count (K) with learned distances...")
        try:
            estimated_k = self.osg.estimate_num_scenes(dist_matrix, None)
            estimated_k = max(1, min(estimated_k, features.shape[0]))
            print(f"Estimated Scene Count: {estimated_k}")
        except Exception as e:
            print(f"Learnable OSG K-estimation failed: {e}. Defaulting to N/5.")
            estimated_k = max(1, features.shape[0] // 5)

        try:
            boundaries = self.osg.blockDivideDSum(dist_matrix, estimated_k)
        except Exception as e:
            print(f"Learnable OSG segmentation failed: {e}. Falling back to single block.")
            boundaries = [features.shape[0] - 1]

        return sorted(list(set(int(b) for b in boundaries)))

    def _labels_to_boundaries(self, labels: np.ndarray, n_shots: int) -> List[int]:
        """Converts cluster labels to temporal boundaries."""
        boundaries = []
        for i in range(len(labels) - 1):
            if labels[i] != labels[i+1]:
                boundaries.append(i)
        
        # Always add the end of video
        boundaries.append(n_shots - 1)
        return sorted(list(set(boundaries)))

    def _construct_scene_objects(self, video_path: str, 
                                shot_boundaries: List[int], 
                                scene_split_indices: List[int],
                                keyframe_paths: List[str]) -> List[Dict]:
        """
        Helper to format the raw algorithm output into a structured list of scenes.
        """
        video_info = get_video_info(video_path)
        fps = video_info['fps']
        
        # Reconstruct shot start/end frames
        shot_starts = [0] + shot_boundaries
        shot_ends = shot_boundaries + [video_info['frame_count']]
        
        scenes = []
        current_shot_idx = 0
        
        for i, split_idx in enumerate(scene_split_indices):
            last_shot_idx = int(split_idx)
            
            # Safety check
            if last_shot_idx >= len(shot_starts):
                last_shot_idx = len(shot_starts) - 1
            
            scene_shots_indices = list(range(current_shot_idx, last_shot_idx + 1))
            
            if not scene_shots_indices:
                continue

            # Get time range
            try:
                scene_start_frame = shot_starts[scene_shots_indices[0]]
                scene_end_frame = shot_ends[scene_shots_indices[-1]]
            except IndexError:
                continue
            
            # Middle keyframe
            mid_idx = scene_shots_indices[len(scene_shots_indices)//2]
            keyframe_path = keyframe_paths[mid_idx] if mid_idx < len(keyframe_paths) else keyframe_paths[0]

            scene_obj = {
                "scene_id": i + 1,
                "start_frame": int(scene_start_frame),
                "end_frame": int(scene_end_frame),
                "start_time": self._format_time(scene_start_frame / fps),
                "end_time": self._format_time(scene_end_frame / fps),
                "shot_indices": scene_shots_indices, 
                "keyframe": keyframe_path
            }
            scenes.append(scene_obj)
            
            current_shot_idx = last_shot_idx + 1
            
        return scenes

    def _format_time(self, seconds: float) -> str:
        """Formats seconds into HH:MM:SS."""
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d}"

    def save_results(self, scenes: List[Dict], output_path: str):
        """Save the scenes list to a JSON file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(scenes, f, indent=2, ensure_ascii=False)
        print(f"Scene detection results saved to: {output_path}")
