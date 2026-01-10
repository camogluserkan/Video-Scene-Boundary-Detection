"""
Feature Extraction Module

Extracts visual features from video keyframes using Inception-v3.
These features are used by the scene detection model to compute shot similarities.
"""

import os
import torch
import numpy as np
from PIL import Image
from typing import List, Optional
from tqdm import tqdm
from torchvision import transforms
from torchvision.models import inception_v3, Inception_V3_Weights


class FeatureExtractor:
    """
    Extracts 2048-dimensional feature vectors from images using Inception-v3.
    """

    def __init__(self, device: Optional[str] = None):
        """
        Initializes the Inception-v3 model for feature extraction.
        
        Args:
            device: 'cuda' or 'cpu'. Auto-detects if None.
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Initializing Inception-v3 model on {self.device}...")

        try:
            weights = Inception_V3_Weights.DEFAULT
            self.model = inception_v3(weights=weights)
            self.model.fc = torch.nn.Identity()  # Remove classifier, keep features
            self.model.to(self.device)
            self.model.eval()
            self.preprocess = weights.transforms()

        except Exception as e:
            raise RuntimeError(f"Failed to load Inception-v3: {e}")

        print("Inception-v3 model loaded successfully.")

    def extract_features(self, image_paths: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Extracts features from a list of images.
        
        Args:
            image_paths: List of paths to image files
            batch_size: Number of images to process at once
            
        Returns:
            Feature matrix of shape (N, 2048)
        """
        features_list = []
        valid_paths = [p for p in image_paths if os.path.exists(p)]

        if len(valid_paths) != len(image_paths):
            print(f"Warning: {len(image_paths) - len(valid_paths)} invalid paths skipped")

        if not valid_paths:
            return np.empty((0, 2048))

        for i in tqdm(range(0, len(valid_paths), batch_size), desc="Extracting features"):
            batch_paths = valid_paths[i:i + batch_size]

            try:
                images = []
                for p in batch_paths:
                    try:
                        img = Image.open(p).convert("RGB")
                        images.append(self.preprocess(img))
                    except Exception as e:
                        print(f"Error reading {p}: {e}")

                if not images:
                    continue

                inputs = torch.stack(images).to(self.device)

                with torch.no_grad():
                    image_features = self.model(inputs)

                # Raw features without normalization (matches training data)
                features_list.append(image_features.cpu().numpy())

            except Exception as e:
                print(f"Error processing batch at index {i}: {e}")

        if features_list:
            return np.concatenate(features_list, axis=0)
        return np.empty((0, 2048))

    def save_features(self, features: np.ndarray, output_path: str):
        """Saves extracted features to a .npy file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.save(output_path, features)
        print(f"Features saved to {output_path}")

    def load_features(self, input_path: str) -> np.ndarray:
        """Loads features from a .npy file."""
        return np.load(input_path)
