"""
Scene Detection Module

Detects semantic scenes in videos using the Learnable OSG approach.
Uses a trained embedding network to compute shot similarities,
then applies dynamic programming to find optimal scene boundaries.
"""

import json
import os
import torch
import numpy as np
from src.feature_extraction import FeatureExtractor
from src.models.osg_model import OSG_C
from src.utils.osg_algorithm import OptimalSequentialGrouping


class SceneDetector:
    """
    Detects scenes by grouping semantically similar shots together.
    Uses a trained neural network to learn shot embeddings.
    """

    def __init__(self, model_path=None):
        """
        Initializes the scene detector with the trained OSG model.
        
        Args:
            model_path: Path to the trained model weights. If None, uses default paths.
        """
        if model_path is None:
            if os.path.exists("osg_model_checkpoint.pth"):
                model_path = "osg_model_checkpoint.pth"
            elif os.path.exists("osg_model_final.pth"):
                model_path = "osg_model_final.pth"
            else:
                model_path = "osg_model_final.pth"

        self.feature_extractor = FeatureExtractor()
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Loading OSG model from {model_path}...")
        
        try:
            d = 2048  # Inception-v3 feature dimension
            feature_sizes = [d, 3000, 3000, 1000, 100]

            self.model = OSG_C(
                feature_sizes,
                K_max=30,
                BN=True,
                DO=0.0,
                dist_type="EMBEDDING",
                dist_metric="cosine",
                device=self.device
            )

            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint)
                print("Model loaded successfully.")
            else:
                print(f"Warning: Model file {model_path} not found.")

            self.model.eval()
            self.model.to(self.device)

        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None

        self.osg_algo = OptimalSequentialGrouping()

    def detect_scenes(self, video_name, shots_data, keyframes_dir, output_dir, return_dist_matrix=False):
        """
        Detects scenes in a video using the trained OSG model.
        
        Args:
            video_name: Name identifier for the video
            shots_data: List of shot dictionaries with timing info
            keyframes_dir: Directory containing shot keyframe images
            output_dir: Directory to save results
            return_dist_matrix: If True, also returns the distance matrix
            
        Returns:
            List of scene dictionaries, optionally with distance matrix
        """
        print(f"Detecting scenes for {video_name}...")

        # Load or extract features
        features_path = os.path.join(output_dir, "..", "features", f"{video_name}_features.npy")

        if os.path.exists(features_path):
            print(f"Loading features from {features_path}")
            features = self.feature_extractor.load_features(features_path)
        else:
            print("Extracting features from keyframes...")
            all_keyframes = sorted([
                f for f in os.listdir(keyframes_dir)
                if f.endswith('.jpg') or f.endswith('.png')
            ])
            full_paths = [os.path.join(keyframes_dir, f) for f in all_keyframes]

            if len(full_paths) != len(shots_data):
                print(f"Note: {len(full_paths)} keyframes for {len(shots_data)} shots")

            features = self.feature_extractor.extract_features(full_paths)
            self.feature_extractor.save_features(features, features_path)

        if features.shape[1] != 2048:
            print(f"Error: Expected 2048-dim features, got {features.shape[1]}")
            return []

        # Compute distance matrix using trained model
        if self.model is not None:
            print("Computing distance matrix...")
            features_tensor = torch.tensor(features, dtype=torch.float32).to(self.device)
            features_tensor = features_tensor.unsqueeze(0)

            with torch.no_grad():
                dist_matrix_tensor = self.model.DIST_FUNC(features_tensor)
                dist_matrix = dist_matrix_tensor.squeeze(0).cpu().numpy()
        else:
            print("Using raw feature distances (model not loaded)")
            features_norm = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
            similarity = np.dot(features_norm, features_norm.T)
            dist_matrix = np.clip(1.0 - similarity, 0, None)

        # Save debug visualization
        self._save_debug_plots(dist_matrix, video_name, output_dir)

        # Estimate number of scenes
        K = self.osg_algo.estimate_num_scenes_geometric(dist_matrix)
        print(f"Estimated {K} scenes")

        # Find optimal scene boundaries
        scene_boundaries = self.osg_algo.blockDivideDSum(dist_matrix, K)

        # Build scene objects
        scenes = self._build_scenes(scene_boundaries, shots_data)

        # Save results
        output_path = os.path.join(output_dir, f"{video_name}_scenes.json")
        with open(output_path, 'w') as f:
            json.dump(scenes, f, indent=4)

        print(f"Found {len(scenes)} scenes. Saved to {output_path}")

        if return_dist_matrix:
            return scenes, dist_matrix
        return scenes

    def _build_scenes(self, boundaries, shots_data):
        """Constructs scene objects from boundary indices."""
        scenes = []
        shot_start_idx = 0

        for i, boundary_idx in enumerate(boundaries):
            shot_end_idx = int(boundary_idx)

            try:
                if isinstance(shots_data[0], (list, tuple)):
                    start_frame = shots_data[shot_start_idx][0]
                    end_frame = shots_data[shot_end_idx][1]
                elif isinstance(shots_data[0], dict):
                    s_key = 'start_frame' if 'start_frame' in shots_data[0] else 'start'
                    e_key = 'end_frame' if 'end_frame' in shots_data[0] else 'end'
                    start_frame = shots_data[shot_start_idx][s_key]
                    end_frame = shots_data[shot_end_idx][e_key]
                else:
                    start_frame, end_frame = 0, 0
            except IndexError:
                continue

            scene_shots = list(range(shot_start_idx, shot_end_idx + 1))
            mid_shot = scene_shots[len(scene_shots) // 2]

            scenes.append({
                "scene_id": i + 1,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "shots": scene_shots,
                "keyframe_shot_index": mid_shot
            })

            shot_start_idx = shot_end_idx + 1

        return scenes

    def _save_debug_plots(self, dist_matrix, video_name, output_dir):
        """Saves heatmap and SVD plots for debugging."""
        try:
            import matplotlib.pyplot as plt

            debug_dir = os.path.join(output_dir, "debug_plots")
            os.makedirs(debug_dir, exist_ok=True)

            # Distance matrix heatmap
            plt.figure(figsize=(10, 8))
            plt.imshow(dist_matrix, cmap='viridis', aspect='equal')
            plt.colorbar()
            plt.title(f"Distance Matrix - {video_name}")
            plt.savefig(os.path.join(debug_dir, f"{video_name}_heatmap.png"))
            plt.close()

            # SVD plot
            D_norm = dist_matrix / (dist_matrix.max() + 1e-8)
            S = np.linalg.svd(D_norm, compute_uv=False)
            log_S = np.log(S + 1e-10)

            plt.figure(figsize=(10, 6))
            plt.plot(log_S, 'b-', linewidth=2)
            plt.grid(True, alpha=0.5)
            plt.title(f"SVD Log-Plot - {video_name}")
            plt.savefig(os.path.join(debug_dir, f"{video_name}_svd.png"))
            plt.close()

        except Exception as e:
            print(f"Could not save debug plots: {e}")
