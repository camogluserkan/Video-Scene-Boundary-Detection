"""
Shot Boundary Detection Module

Identifies shot boundaries in videos using multiple detection methods.
TransNet V2 (deep learning) is recommended for best accuracy.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from tqdm import tqdm
import os
import json
import argparse

from src.utils.video_utils import (
    get_video_info,
    calculate_histogram,
    frame_difference,
    histogram_difference
)
from src.utils.visualization import (
    plot_shot_boundaries,
    create_shot_summary,
    save_shot_keyframes
)

try:
    from src.transnet_detector import TransNetDetector
    TRANSNET_AVAILABLE = True
except ImportError:
    TRANSNET_AVAILABLE = False


class ShotDetector:
    """
    Detects shot boundaries in videos.
    Supports TransNet V2, histogram, frame difference, and adaptive methods.
    """

    def __init__(self, method: str = 'transnet', threshold: Optional[float] = None):
        """
        Initializes the shot detector.
        
        Args:
            method: Detection algorithm ('transnet', 'histogram', 'frame_diff', 'adaptive')
            threshold: Manual threshold value. If None, uses automatic thresholding.
        """
        self.method = method
        self.threshold = threshold if threshold is not None else (0.5 if method == 'transnet' else None)
        self.video_info = None
        self.differences = None
        self.shot_boundaries = []
        self.transnet_detector = None

    def detect(self, video_path: str, resize: Optional[Tuple[int, int]] = None) -> List[int]:
        """
        Runs shot detection on a video file.
        
        Args:
            video_path: Path to the input video
            resize: Optional (width, height) for faster processing
            
        Returns:
            List of frame indices where shots change
        """
        print(f"Retrieving video info: {video_path}")
        self.video_info = get_video_info(video_path)
        print(f"FPS: {self.video_info['fps']:.2f}, Frames: {self.video_info['frame_count']}")

        print(f"Starting {self.method.upper()} detection...")

        if self.method == 'transnet':
            self.differences, self.shot_boundaries = self._detect_transnet(video_path)
        elif self.method == 'histogram':
            self.differences, self.shot_boundaries = self._detect_histogram(video_path, resize)
        elif self.method == 'frame_diff':
            self.differences, self.shot_boundaries = self._detect_frame_diff(video_path, resize)
        elif self.method == 'adaptive':
            self.differences, self.shot_boundaries = self._detect_adaptive(video_path, resize)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        print(f"Detected {len(self.shot_boundaries)} shot boundaries")
        return self.shot_boundaries

    def _detect_transnet(self, video_path: str) -> Tuple[np.ndarray, List[int]]:
        """Uses TransNet V2 deep learning model for detection."""
        if not TRANSNET_AVAILABLE:
            raise ImportError("TransNet V2 not available. Install: pip install transnetv2")

        self.transnet_detector = TransNetDetector(threshold=self.threshold)
        boundaries, predictions = self.transnet_detector.detect(video_path)
        return predictions, boundaries

    def _detect_histogram(self, video_path: str, resize: Optional[Tuple[int, int]]) -> Tuple[np.ndarray, List[int]]:
        """Uses color histogram comparison for detection."""
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        differences = []

        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError("Could not read video")

        if resize:
            prev_frame = cv2.resize(prev_frame, resize)

        prev_hist = calculate_histogram(prev_frame)

        for _ in tqdm(range(frame_count - 1), desc="Processing"):
            ret, curr_frame = cap.read()
            if not ret:
                break

            if resize:
                curr_frame = cv2.resize(curr_frame, resize)

            curr_hist = calculate_histogram(curr_frame)
            diff = histogram_difference(prev_hist, curr_hist, method='chi-square')
            differences.append(diff)
            prev_hist = curr_hist

        cap.release()
        differences = np.array(differences)

        if self.threshold is None:
            self.threshold = np.mean(differences) + 2 * np.std(differences)

        return differences, self._find_boundaries(differences, self.threshold)

    def _detect_frame_diff(self, video_path: str, resize: Optional[Tuple[int, int]]) -> Tuple[np.ndarray, List[int]]:
        """Uses pixel-wise frame difference for detection."""
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        differences = []

        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError("Could not read video")

        if resize:
            prev_frame = cv2.resize(prev_frame, resize)

        for _ in tqdm(range(frame_count - 1), desc="Processing"):
            ret, curr_frame = cap.read()
            if not ret:
                break

            if resize:
                curr_frame = cv2.resize(curr_frame, resize)

            diff = frame_difference(prev_frame, curr_frame)
            differences.append(diff)
            prev_frame = curr_frame

        cap.release()
        differences = np.array(differences)

        if self.threshold is None:
            self.threshold = np.mean(differences) + 3 * np.std(differences)

        return differences, self._find_boundaries(differences, self.threshold)

    def _detect_adaptive(self, video_path: str, resize: Optional[Tuple[int, int]]) -> Tuple[np.ndarray, List[int]]:
        """Uses adaptive local thresholding for detection."""
        differences, _ = self._detect_histogram(video_path, resize)
        window_size = 50
        boundaries = []

        for i in range(len(differences)):
            start = max(0, i - window_size // 2)
            end = min(len(differences), i + window_size // 2)
            window = differences[start:end]
            local_threshold = np.mean(window) + 2 * np.std(window)

            if differences[i] > local_threshold:
                if not boundaries or (i - boundaries[-1] > 10):
                    boundaries.append(i)

        self.threshold = np.mean(differences) + 2 * np.std(differences)
        return differences, boundaries

    def _find_boundaries(self, differences: np.ndarray, threshold: float, min_shot_length: int = 10) -> List[int]:
        """Identifies boundary frames from difference signal."""
        boundaries = []
        for i, diff in enumerate(differences):
            if diff > threshold:
                if not boundaries or (i - boundaries[-1] > min_shot_length):
                    boundaries.append(i)
        return boundaries

    def save_results(self, output_dir: str, video_path: str):
        """Saves detection results including plots, keyframes, and JSON report."""
        os.makedirs(output_dir, exist_ok=True)
        video_name = os.path.splitext(os.path.basename(video_path))[0]

        # Plot
        plot_path = os.path.join(output_dir, f"{video_name}_shot_detection.png")
        plot_shot_boundaries(self.differences, self.shot_boundaries, self.threshold, save_path=plot_path)

        # Summary
        summary_path = os.path.join(output_dir, f"{video_name}_shots_summary.jpg")
        create_shot_summary(video_path, self.shot_boundaries, summary_path)

        # Keyframes
        keyframes_dir = os.path.join(output_dir, f"{video_name}_keyframes")
        save_shot_keyframes(video_path, self.shot_boundaries, keyframes_dir)

        # JSON report
        report = {
            'video_info': self.video_info,
            'method': self.method,
            'threshold': float(self.threshold),
            'total_shots': len(self.shot_boundaries) + 1,
            'shot_boundaries': [int(b) for b in self.shot_boundaries],
            'shot_durations': self._calculate_shot_durations()
        }

        json_path = os.path.join(output_dir, f"{video_name}_shot_report.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"Results saved to: {output_dir}")

    def _calculate_shot_durations(self) -> List[dict]:
        """Calculates timing information for each shot."""
        if not self.video_info or not self.shot_boundaries:
            return []

        fps = self.video_info['fps']
        shot_starts = [0] + self.shot_boundaries
        shot_ends = self.shot_boundaries + [self.video_info['frame_count']]

        durations = []
        for idx, (start, end) in enumerate(zip(shot_starts, shot_ends)):
            durations.append({
                'shot_id': idx + 1,
                'start_frame': int(start),
                'end_frame': int(end),
                'duration_frames': int(end - start),
                'duration_seconds': float((end - start) / fps),
                'start_time': float(start / fps),
                'end_time': float(end / fps)
            })

        return durations


def main():
    """Command-line interface for shot detection."""
    parser = argparse.ArgumentParser(description='Video Shot Boundary Detection')
    parser.add_argument('--input', '-i', required=True, help='Input video path')
    parser.add_argument('--output', '-o', default='data/results', help='Output directory')
    parser.add_argument('--method', '-m', default='transnet',
                        choices=['transnet', 'histogram', 'frame_diff', 'adaptive'])
    parser.add_argument('--threshold', '-t', type=float, default=None)
    parser.add_argument('--resize', '-r', type=int, nargs=2, default=None)

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Video not found: {args.input}")
        return

    detector = ShotDetector(method=args.method, threshold=args.threshold)
    resize = tuple(args.resize) if args.resize else None

    detector.detect(args.input, resize=resize)
    detector.save_results(args.output, args.input)

    print(f"Detection complete. Shots: {len(detector.shot_boundaries) + 1}")


if __name__ == '__main__':
    main()
