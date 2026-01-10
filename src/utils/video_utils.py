"""
Video Processing Utilities

Low-level functions for reading videos and computing frame metrics.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List


def get_video_info(video_path: str) -> dict:
    """
    Retrieves metadata from a video file.
    
    Returns dict with: fps, frame_count, width, height, duration
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    }

    cap.release()
    return info


def read_video_frames(video_path: str, resize: Optional[Tuple[int, int]] = None,
                      max_frames: Optional[int] = None) -> np.ndarray:
    """
    Reads video frames into a numpy array.
    Warning: Can consume significant memory for long videos.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frames = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if resize:
            frame = cv2.resize(frame, resize)

        frames.append(frame)
        frame_count += 1

        if max_frames and frame_count >= max_frames:
            break

    cap.release()
    return np.array(frames)


def extract_frames_at_indices(video_path: str, frame_indices: List[int],
                              resize: Optional[Tuple[int, int]] = None) -> List[Optional[np.ndarray]]:
    """Extracts specific frames from a video by their indices."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frames = []
    for target_idx in sorted(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ret, frame = cap.read()

        if ret:
            if resize:
                frame = cv2.resize(frame, resize)
            frames.append(frame)
        else:
            frames.append(None)

    cap.release()
    return frames


def calculate_histogram(frame: np.ndarray, bins: int = 256) -> np.ndarray:
    """Calculates normalized BGR color histogram for a frame."""
    histograms = []
    for i in range(3):
        hist = cv2.calcHist([frame], [i], None, [bins], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        histograms.append(hist)
    return np.concatenate(histograms)


def frame_difference(frame1: np.ndarray, frame2: np.ndarray) -> float:
    """Calculates normalized mean absolute difference between frames."""
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray1, gray2)
    return np.mean(diff) / 255.0


def histogram_difference(hist1: np.ndarray, hist2: np.ndarray,
                         method: str = 'chi-square') -> float:
    """Calculates difference between two histograms."""
    if method == 'chi-square':
        return cv2.compareHist(hist1.astype(np.float32),
                               hist2.astype(np.float32),
                               cv2.HISTCMP_CHISQR)
    elif method == 'correlation':
        return 1 - cv2.compareHist(hist1.astype(np.float32),
                                   hist2.astype(np.float32),
                                   cv2.HISTCMP_CORREL)
    elif method == 'intersection':
        return 1 - cv2.compareHist(hist1.astype(np.float32),
                                   hist2.astype(np.float32),
                                   cv2.HISTCMP_INTERSECT)
    else:
        raise ValueError(f"Unknown method: {method}")
