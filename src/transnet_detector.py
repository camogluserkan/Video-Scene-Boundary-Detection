"""
TransNet V2 Detector Wrapper

Provides an interface to the TransNet V2 deep learning model
for shot boundary detection.
"""

import os
import numpy as np
from typing import List, Tuple

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    from transnetv2 import TransNetV2
    TRANSNET_AVAILABLE = True
except ImportError:
    TRANSNET_AVAILABLE = False


class TransNetDetector:
    """
    Wrapper for the TransNet V2 shot detection model.
    Handles model loading and inference.
    """

    def __init__(self, threshold: float = 0.5):
        """
        Initializes the TransNet detector.
        
        Args:
            threshold: Confidence threshold for boundary detection (0.0-1.0)
        """
        if not TRANSNET_AVAILABLE:
            raise ImportError("TransNet V2 not installed. Install: pip install transnetv2")

        self.threshold = threshold
        self.model = None
        self.predictions = None
        self.shot_boundaries = []

    def _load_model(self):
        """Loads the TransNet V2 model (lazy initialization)."""
        if self.model is None:
            print("Loading TransNet V2 model...")
            self.model = TransNetV2()
            print("Model loaded.")

    def detect(self, video_path: str) -> Tuple[List[int], np.ndarray]:
        """
        Runs shot boundary detection on a video.
        
        Args:
            video_path: Path to the input video file
            
        Returns:
            Tuple of (boundary indices, prediction scores)
        """
        self._load_model()

        print(f"Processing: {video_path}")
        result = self.model.predict_video(video_path)

        # Parse output format
        if isinstance(result, tuple) and len(result) >= 2:
            if hasattr(result[0], 'ndim') and result[0].ndim == 4:
                predictions = result[1]
            else:
                predictions = result[0]
        else:
            predictions = result

        if hasattr(predictions, 'ndim') and predictions.ndim == 2:
            predictions = predictions[:, 0]

        boundaries = self._find_boundaries(predictions)
        self.predictions = predictions
        self.shot_boundaries = boundaries

        print(f"Found {len(boundaries)} boundaries")
        return boundaries, predictions

    def _find_boundaries(self, predictions: np.ndarray) -> List[int]:
        """Converts prediction scores to boundary indices."""
        boundaries = []

        if hasattr(predictions, 'ndim') and predictions.ndim > 1:
            predictions = predictions.flatten()

        for i, score in enumerate(predictions):
            if isinstance(score, np.ndarray):
                score = float(score[0])
            else:
                score = float(score)

            if score >= self.threshold:
                if not boundaries or (i - boundaries[-1] > 10):
                    boundaries.append(i)

        return boundaries
