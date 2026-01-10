# Video Scene Boundary Detection

**Student:** Serkan Efe Camoğlu  
**Course:** CSE495 - Graduation Project

## Project Overview

This project implements a video scene detection system using deep learning. The system follows a two-phase pipeline:

1. **Shot Detection** - Identifies individual camera shots using TransNet V2
2. **Scene Detection** - Groups semantically similar shots using Learnable Optimal Sequential Grouping (OSG)

## Features

- TransNet V2 for accurate shot boundary detection (>95% accuracy)
- Inception-v3 features for visual representation
- Learnable OSG model for scene segmentation
- Automatic scene count estimation using geometric elbow method
- BBC Planet Earth dataset benchmark support

## Project Structure

```
├── benchmark_bbc.py          # BBC dataset benchmark script
├── osg_model_checkpoint.pth  # Trained OSG model weights
├── requirements.txt          # Python dependencies
├── src/
│   ├── feature_extraction.py # Inception-v3 feature extractor
│   ├── scene_detection.py    # Scene detection module
│   ├── shot_detection.py     # Shot detection module
│   ├── transnet_detector.py  # TransNet V2 wrapper
│   ├── models/
│   │   └── osg_model.py      # OSG neural network
│   └── utils/
│       ├── osg_algorithm.py  # OSG dynamic programming
│       ├── video_utils.py    # Video processing utilities
│       └── visualization.py  # Plotting functions
├── LearnableOSG/             # Training code and data
│   └── h5_visual/            # OVSD training features
└── data/
    ├── bbc_data/             # BBC benchmark dataset
    └── videos/               # Sample videos
```

## Installation

### Requirements
- Python 3.8+
- CUDA-capable GPU (recommended)
- FFmpeg

### Setup
```bash
pip install -r requirements.txt
pip install transnetv2
```

## Usage

### Scene Detection on a Video
```python
from src.shot_detection import ShotDetector
from src.scene_detection import SceneDetector

# Detect shots
shot_detector = ShotDetector(method='transnet')
shot_detector.detect("video.mp4")
shot_detector.save_results("output/", "video.mp4")

# Detect scenes
scene_detector = SceneDetector()
shots_data = shot_detector._calculate_shot_durations()
scenes = scene_detector.detect_scenes(
    "video",
    shots_data,
    "output/video_keyframes",
    "output/"
)
```

### Run BBC Benchmark
```bash
python benchmark_bbc.py
```

### Command Line Shot Detection
```bash
python -m src.shot_detection --input video.mp4 --output results/ --method transnet
```

## Methods

| Component | Method | Description |
|-----------|--------|-------------|
| Shot Detection | TransNet V2 | Deep learning (3D CNN) for shot boundaries |
| Feature Extraction | Inception-v3 | 2048-dim visual features |
| Scene Grouping | Learnable OSG | Trained embedding + dynamic programming |
| K Estimation | Geometric Elbow | SVD-based scene count estimation |

## References

- [TransNet V2](https://github.com/soCzech/TransNetV2) - Shot boundary detection
- [Learnable OSG](https://github.com/kaanakan/LearnableOSG) - Scene segmentation

---
**Last Updated:** January 2026
