"""
Visualization Utilities

Functions for generating visual outputs from shot detection results.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional
import os


def plot_shot_boundaries(differences: np.ndarray, shot_boundaries: List[int],
                         threshold: float, title: str = "Shot Boundary Detection",
                         save_path: Optional[str] = None):
    """
    Creates a time-series plot of frame differences with detected boundaries.
    """
    plt.figure(figsize=(15, 6))

    plt.plot(differences, label='Frame Differences', linewidth=1)
    plt.axhline(y=threshold, color='r', linestyle='--',
                label=f'Threshold ({threshold:.4f})', linewidth=2)

    for boundary in shot_boundaries:
        plt.axvline(x=boundary, color='g', linestyle='-', alpha=0.3, linewidth=1)

    plt.xlabel('Frame Number')
    plt.ylabel('Difference Value')
    plt.title(f'{title}\nDetected Shots: {len(shot_boundaries)}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved: {save_path}")

    plt.close()


def create_shot_summary(video_path: str, shot_boundaries: List[int],
                        output_path: str, grid_cols: int = 4):
    """
    Creates a grid image showing keyframes from each detected shot.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    keyframes = []
    shot_starts = [0] + shot_boundaries
    shot_ends = shot_boundaries + [int(cap.get(cv2.CAP_PROP_FRAME_COUNT))]

    for start, end in zip(shot_starts, shot_ends):
        middle_frame = (start + end) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
        ret, frame = cap.read()

        if ret:
            frame = cv2.resize(frame, (320, 180))
            cv2.putText(frame, f"Shot {len(keyframes)+1}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame: {middle_frame}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            keyframes.append(frame)

    cap.release()

    if not keyframes:
        print("No keyframes extracted")
        return

    # Create grid
    n_shots = len(keyframes)
    grid_rows = (n_shots + grid_cols - 1) // grid_cols
    h, w = 180, 320
    grid = np.zeros((grid_rows * h, grid_cols * w, 3), dtype=np.uint8)

    for idx, frame in enumerate(keyframes):
        row = idx // grid_cols
        col = idx % grid_cols
        grid[row*h:(row+1)*h, col*w:(col+1)*w] = frame

    cv2.imwrite(output_path, grid)
    print(f"Summary saved: {output_path}")


def save_shot_keyframes(video_path: str, shot_boundaries: List[int], output_dir: str):
    """
    Saves the middle frame of each shot as a separate image file.
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    shot_starts = [0] + shot_boundaries
    shot_ends = shot_boundaries + [int(cap.get(cv2.CAP_PROP_FRAME_COUNT))]

    saved_count = 0
    for shot_idx, (start, end) in enumerate(zip(shot_starts, shot_ends)):
        middle_frame = (start + end) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
        ret, frame = cap.read()

        if ret:
            output_path = os.path.join(output_dir, f"shot_{shot_idx+1:03d}_frame_{middle_frame}.jpg")
            cv2.imwrite(output_path, frame)
            saved_count += 1

    cap.release()
    print(f"{saved_count} keyframes saved to: {output_dir}")


def compare_methods(results_dict: dict, save_path: Optional[str] = None):
    """
    Creates a comparison plot for multiple detection methods.
    """
    n_methods = len(results_dict)
    fig, axes = plt.subplots(n_methods, 1, figsize=(15, 4*n_methods))

    if n_methods == 1:
        axes = [axes]

    for idx, (method_name, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        differences = results['differences']
        boundaries = results['boundaries']
        threshold = results.get('threshold', 0)

        ax.plot(differences, label='Frame Differences', linewidth=1)
        if threshold:
            ax.axhline(y=threshold, color='r', linestyle='--',
                       label=f'Threshold ({threshold:.4f})', linewidth=2)

        for boundary in boundaries:
            ax.axvline(x=boundary, color='g', linestyle='-', alpha=0.3, linewidth=1)

        ax.set_xlabel('Frame Number')
        ax.set_ylabel('Difference Value')
        ax.set_title(f'{method_name} - Detected Shots: {len(boundaries)}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison saved: {save_path}")

    plt.close()
