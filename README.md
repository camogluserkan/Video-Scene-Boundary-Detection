# Video Scene Boundary Detection

**Author:** Serkan Efe Camoglu  
**Institution:** Gebze Technical University  
**Course:** CSE495 - Graduation Project  
**Date:** January 2026

---

## Abstract

This project implements a comprehensive video scene boundary detection system that combines deep learning-based shot detection with multiple scene segmentation algorithms. The system processes video content through a two-stage pipeline: first detecting individual camera shots using TransNet V2, then grouping semantically related shots into coherent scenes using various clustering and optimization approaches.

The implementation includes three distinct scene detection algorithms for comparative analysis:
1. OSG-DP (Optimal Sequential Grouping with Dynamic Programming)
2. Spectral Clustering with Temporal Constraints
3. Learnable OSG (Neural Network-based Embedding with OSG)

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Algorithms](#algorithms)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Benchmark Results](#benchmark-results)
6. [Project Structure](#project-structure)
7. [Technical Details](#technical-details)
8. [References](#references)

---

## System Architecture

The video scene detection pipeline consists of two main phases:

### Phase 1: Shot Detection

Shot boundaries are detected using TransNet V2, a deep learning model based on 3D convolutional neural networks. The model analyzes video frames to identify abrupt transitions (cuts) and gradual transitions (fades, dissolves) between shots.

- **Input:** Raw video file (MP4, AVI, MKV)
- **Output:** List of frame indices marking shot boundaries
- **Accuracy:** 95.58% average F1-score on BBC Planet Earth dataset (range: 88.53% - 99.01%)

### Phase 2: Scene Detection

After shot detection, keyframes are extracted from each shot and processed through Inception-v3 to obtain 2048-dimensional visual feature vectors. These features are then used by scene detection algorithms to group shots into semantically coherent scenes.

The number of scenes (K) is automatically estimated using a geometric elbow method applied to the singular value decomposition of the distance matrix.

---

## Algorithms

### 1. OSG-DP (Optimal Sequential Grouping with Dynamic Programming)

This algorithm uses dynamic programming to find the optimal partitioning of shots into K scenes. It operates on raw Inception-v3 features with cosine distance.

**Objective Function:**
The algorithm minimizes the total intra-scene distance by finding optimal boundary positions through a bottom-up dynamic programming approach.

**Characteristics:**
- Uses raw visual features directly
- Guarantees globally optimal solution for the given K
- Computational complexity: O(N^2 * K) where N is the number of shots

### 2. Spectral Clustering with Temporal Constraints

This algorithm combines graph-based spectral clustering with temporal proximity constraints to encourage temporally adjacent shots to be grouped together.

**Process:**
1. Construct similarity matrix from cosine distances
2. Apply Gaussian kernel for affinity computation
3. Add temporal constraint matrix based on shot adjacency
4. Compute graph Laplacian and extract eigenvectors
5. Apply K-Means clustering on the spectral embedding

**Characteristics:**
- Uses raw visual features
- Incorporates temporal structure of video
- Robust to outliers due to spectral decomposition

### 3. Learnable OSG

This algorithm extends the OSG framework by learning an embedding function that transforms raw features into a space optimized for scene segmentation.

**Architecture:**
- Input: 2048-dim Inception-v3 features
- Embedding Network: Fully connected layers (2048 -> 1024 -> 512)
- Distance Computation: Pairwise L2 distances in learned space
- Segmentation: Standard OSG dynamic programming algorithm

**Training:**
- Dataset: OVSD (Open Video Scene Detection) dataset
- Loss Function: Based on scene boundary matching
- The model learns to produce distance matrices with clear block-diagonal structure

**Characteristics:**
- Requires pre-trained model weights
- Features are optimized specifically for scene detection
- May generalize differently across video domains

---

## Installation

### System Requirements

- Python 3.8 or higher
- CUDA-capable GPU (recommended for faster inference)
- FFmpeg (for video processing)
- Minimum 8GB RAM

### Dependencies Installation

```bash
# Clone the repository
git clone https://github.com/camogluserkan/Video-Scene-Boundary-Detection.git
cd Video-Scene-Boundary-Detection

# Install Python dependencies
pip install -r requirements.txt

# Install TransNet V2
pip install transnetv2
```

### Required Packages

The main dependencies include:
- PyTorch (1.10+)
- TensorFlow (2.10+, for TransNet)
- NumPy, SciPy
- OpenCV
- scikit-learn
- Pillow
- h5py

---

## Usage

### Basic Scene Detection

```python
from src.shot_detection import ShotDetector
from src.scene_detection import SceneDetector

# Initialize detectors
shot_detector = ShotDetector(method='transnet')
scene_detector = SceneDetector()

# Step 1: Detect shots
shot_detector.detect("input_video.mp4")
shot_detector.save_results("output_directory/", "input_video.mp4")

# Step 2: Get shot data
shots_data = shot_detector._calculate_shot_durations()

# Step 3: Detect scenes
scenes = scene_detector.detect_scenes(
    video_name="input_video",
    shots_data=shots_data,
    keyframes_dir="output_directory/input_video_keyframes",
    output_dir="output_directory/"
)

# Print detected scenes
for i, scene in enumerate(scenes):
    print(f"Scene {i+1}: Frames {scene['start_frame']} - {scene['end_frame']}")
```

### Running the BBC Benchmark

```bash
python benchmark_bbc.py
```

This script evaluates all three scene detection algorithms on the BBC Planet Earth dataset and outputs comparative F1-scores.

### Command Line Interface

```bash
# Shot detection only
python -m src.shot_detection --input video.mp4 --output results/ --method transnet

# Full pipeline with visualization
python -m src.scene_detection --video video.mp4 --output results/ --visualize
```

---

## Benchmark Results

### Dataset: BBC Planet Earth

The BBC Planet Earth dataset consists of 11 documentary episodes with manual scene annotations from 5 different annotators. The benchmark uses annotator_0 as the ground truth reference.

### Evaluation Metric

F1-Score is computed using a tolerance-based matching approach:
- A predicted boundary is considered correct if it falls within 50 frames (approximately 2 seconds at 25fps) of a ground truth boundary
- Precision: Ratio of correct predictions to total predictions
- Recall: Ratio of detected ground truth boundaries to total ground truth boundaries
- F1-Score: Harmonic mean of precision and recall

### Results Summary

| Algorithm | Feature Type | Average F1-Score | Min F1-Score | Max F1-Score | Description |
|-----------|--------------|------------------|--------------|--------------|-------------|
| Shot Detection (TransNet) | - | 0.9558 | 0.8853 | 0.9901 | Baseline shot boundary detection |
| OSG-DP | Raw (Inception-v3) | 0.2900 | 0.1931 | 0.4204 | Dynamic programming on raw features |
| Spectral Clustering | Raw (Inception-v3) | 0.2646 | 0.1948 | 0.3588 | Graph-based clustering with temporal constraints |
| Learnable OSG | Learned Embedding | 0.2623 | 0.1722 | 0.3636 | Trained neural network embedding |

### Analysis

The benchmark results reveal several important observations:

1. **Shot Detection Accuracy:** TransNet V2 achieves high accuracy (95.58% average F1-score) in detecting shot boundaries, providing a reliable foundation for scene detection.

2. **Scene Detection Challenge:** All scene detection algorithms achieve relatively low F1-scores on the BBC dataset. This is attributed to:
   - Domain gap between training data (OVSD films) and test data (BBC documentaries)
   - Subjectivity in scene boundary definitions
   - Complex visual transitions in documentary content

3. **Algorithm Comparison:** OSG-DP achieves the highest average F1-score (0.2900) among the scene detection algorithms, followed by Spectral Clustering (0.2646) and Learnable OSG (0.2623). The performance gap between algorithms is relatively small, suggesting that the choice of algorithm has less impact than the domain gap challenge.

4. **Feature Type Impact:** The learned embedding from Learnable OSG, while trained specifically for scene detection, performs similarly to raw features on the BBC dataset (0.2623 vs 0.2900 for OSG-DP and 0.2646 for Spectral). This suggests that the domain gap between the training data (OVSD films) and test data (BBC documentaries) limits the generalization of learned features.

---

## Project Structure

```
Video-Scene-Boundary-Detection/
├── benchmark_bbc.py              # BBC dataset benchmark script
├── osg_model_checkpoint.pth      # Trained Learnable OSG model weights
├── requirements.txt              # Python dependencies
├── README.md                     # This documentation file
├── .gitignore                    # Git ignore configuration
│
├── src/                          # Source code
│   ├── __init__.py
│   ├── feature_extraction.py     # Inception-v3 feature extraction
│   ├── scene_detection.py        # Main scene detection module
│   ├── shot_detection.py         # Shot detection interface
│   ├── transnet_detector.py      # TransNet V2 wrapper
│   │
│   ├── models/                   # Neural network models
│   │   └── osg_model.py          # Learnable OSG architecture
│   │
│   └── utils/                    # Utility modules
│       ├── osg_algorithm.py      # OSG, Spectral clustering algorithms
│       ├── video_utils.py        # Video processing utilities
│       └── visualization.py      # Plotting and visualization
│
├── LearnableOSG/                 # Original training code
│   ├── OSG_VSD.py                # Training script
│   ├── osg_vsd_dataset.py        # Dataset loader
│   ├── osg_vsd_train.py          # Training loop
│   └── h5_visual/                # OVSD training features (HDF5)
│
└── data/                         # Data directory
    ├── bbc_data/                 # BBC benchmark dataset
    │   ├── videos/               # Video files
    │   └── annotations/          # Ground truth annotations
    │       ├── scenes/           # Scene boundaries (5 annotators)
    │       └── shots/            # Shot boundaries
    │
    ├── results/                  # Output directory
    └── videos/                   # User video files
```

---

## Technical Details

### Feature Extraction

Visual features are extracted using Inception-v3 pretrained on ImageNet:
- Input: 299x299 RGB images
- Output: 2048-dimensional feature vectors from the final pooling layer
- Normalization: Features are NOT L2-normalized to preserve magnitude information

### Distance Matrix Computation

For raw features:
```
D(i,j) = 1 - cos(f_i, f_j)
```
where cos denotes cosine similarity.

For learned features:
```
D(i,j) = ||E(f_i) - E(f_j)||_2
```
where E is the learned embedding network.

### Scene Count Estimation

The number of scenes K is estimated using a geometric elbow method:
1. Compute SVD of the distance matrix
2. Take logarithm of singular values
3. Find the point of maximum perpendicular distance from the line connecting first and last points
4. Return this index + 1 as the estimated K

---

## References

1. **TransNet V2:** Soucek, T., and Lokoc, J. "TransNet V2: An effective deep network architecture for fast shot transition detection." arXiv preprint arXiv:2008.04838 (2020).
   - GitHub: https://github.com/soCzech/TransNetV2

2. **Learnable OSG:** Akan, K., and Tekin, B. "Learnable Optimal Sequential Grouping for Video Scene Detection." ICPR 2020.
   - GitHub: https://github.com/kaanakan/LearnableOSG

3. **Optimal Sequential Grouping:** Rotman, D., et al. "Optimal sequential grouping for robust video scene detection using multiple modalities." IJMIR 2018.

4. **Spectral Clustering:** Ng, A., Jordan, M., and Weiss, Y. "On spectral clustering: Analysis and an algorithm." NIPS 2001.

5. **BBC Planet Earth Dataset:** Baraldi, L., et al. "A deep siamese network for scene detection in broadcast videos." ACM MM 2015.

---

## License

This project is developed for academic purposes as part of the CSE495 Graduation Project course at Gebze Technical University.

---

## Contact

For questions or issues regarding this project, please contact:
- Email: serkancamoglu@outlook.com
- GitHub: https://github.com/camogluserkan
