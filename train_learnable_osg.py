"""
Train the Learnable OSG distance network on the BBC Planet Earth dataset.

Setup:
- Uses the first 10 BBC videos for training.
- Uses CLIP features stored under `data/training_features/*_features.npy`.
- Scene annotations are read from `data/bbc_data/annotations/scenes/annotator_0`.

Output:
- Saves weights to `data/models/learnable_osg_bbc.pth`.
"""

import argparse
import os
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.models.learnable_osg import LearnableOSG


BBC_VIDEO_ORDER = [
    "01_From_Pole_to_Pole",
    "02_Mountains",
    "03_Ice Worlds",
    "04_Great Plains",
    "05_Jungles",
    "06_Seasonal_Forests",
    "07_Fresh_Water",
    "08_Ocean_Deep",
    "09_Shallow_Seas",
    "10_Caves",
    "11_Deserts",
]

FEATURE_DIR = os.path.join("data", "training_features")
SCENE_ANN_DIR = os.path.join("data", "bbc_data", "annotations", "scenes")
MODEL_OUT = os.path.join("data", "models", "learnable_osg_bbc.pth")

# Default training recipe (adjust centrally here)
DEFAULT_TRAIN_COUNT = 10             # use first N BBC videos
DEFAULT_FEATURE_SIZES_TAIL = [512, 512, 256, 64]  # appended after feature_dim
DEFAULT_K_MAX = 20
DEFAULT_BATCH_NORM = True
DEFAULT_DROPOUT = 0.1
DEFAULT_EPOCHS = 15
DEFAULT_LR = 5e-3
DEFAULT_WEIGHT_DECAY = 1e-4


def load_scene_starts(video_name: str, annotator: int = 0) -> List[int]:
    txt_path = os.path.join(SCENE_ANN_DIR, f"annotator_{annotator}", f"{video_name}.txt")
    with open(txt_path, "r", encoding="utf-8") as f:
        return [int(x) for x in f.read().strip().split(",") if x.strip()]


def starts_to_scene_ends(starts: Sequence[int], num_shots: int) -> List[int]:
    """
    Convert start-of-scene indices (with final sentinel) into end-of-scene indices.
    """
    ordered = sorted(set(starts))
    if ordered[-1] > num_shots:
        # Sentinel is often num_shots; clamp to valid range
        ordered[-1] = num_shots

    ends = []
    for idx in range(len(ordered) - 1):
        ends.append(max(0, ordered[idx + 1] - 1))

    if not ends or ends[-1] != num_shots - 1:
        ends.append(num_shots - 1)

    return ends


class FeatureSceneDataset(Dataset):
    def __init__(self, video_names: Sequence[str], annotator: int = 0):
        """Small in-memory dataset of CLIP shot features and scene end labels."""
        self.samples: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for name in video_names:
            feature_path = os.path.join(FEATURE_DIR, f"{name}_features.npy")
            if not os.path.exists(feature_path):
                raise FileNotFoundError(
                    f"Missing features for {name}. Expected at {feature_path}"
                )

            feats = np.load(feature_path).astype(np.float32)
            starts = load_scene_starts(name, annotator=annotator)
            ends = starts_to_scene_ends(starts, feats.shape[0])

            self.samples.append(
                (
                    torch.from_numpy(feats),
                    torch.tensor(ends, dtype=torch.float32),
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def t_loss(pred_stack: torch.Tensor, gt_stack: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Negative log likelihood of predicted boundaries at ground-truth cut positions.
    Mirrors the loss in the original LearnableOSG code.
    """
    total_loss = torch.tensor(0.0, device=device)
    pred_list = pred_stack.unbind()
    gt_list = gt_stack.unbind()

    for pred, gt in zip(pred_list, gt_list):
        pred = torch.masked_select(pred, ~torch.isnan(pred))
        gt = torch.masked_select(gt, ~torch.isnan(gt))
        if gt.numel() == 0 or pred.numel() == 0:
            continue

        num_shots = int(gt[-1].item()) + 1
        target_vec = torch.zeros(num_shots, device=device)
        for scene_end in gt[:-1]:
            target_vec[int(scene_end.item())] = 1.0

        max_len = min(pred.shape[0], target_vec.shape[0])
        target_vec = target_vec[:max_len]
        pred = pred[:max_len]

        total_loss = total_loss + torch.masked_select(pred, target_vec.ge(1)).clamp(
            min=1e-3
        ).log().neg().sum()

    return total_loss


def resolve_device(cli_device: str) -> torch.device:
    if cli_device.lower() == "cpu":
        return torch.device("cpu")
    if cli_device.lower() == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA selected but torch.cuda.is_available() is False.")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(epochs: int, lr: float, weight_decay: float, annotator: int, device_str: str) -> None:
    device = resolve_device(device_str)

    train_videos = BBC_VIDEO_ORDER[:DEFAULT_TRAIN_COUNT]
    dataset = FeatureSceneDataset(train_videos, annotator=annotator)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    feature_dim = dataset[0][0].shape[1]
    model = LearnableOSG(
        feature_sizes=[feature_dim, *DEFAULT_FEATURE_SIZES_TAIL],
        k_max=DEFAULT_K_MAX,
        batch_norm=DEFAULT_BATCH_NORM,
        dropout=DEFAULT_DROPOUT,
        device=str(device),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

    print(f"Training on {len(dataset)} videos (annotator {annotator}) using {device}")
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch_idx, (x, t) in enumerate(dataloader, start=1):
            x = x.to(device)
            t = t.to(device)

            optimizer.zero_grad()
            pred = model(x)
            loss = t_loss(pred, t, device=device)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            print(f"[Epoch {epoch:02d}][{batch_idx}/{len(dataloader)}] loss={loss.item():.4f}")

        avg_loss = epoch_loss / max(1, len(dataloader))
        print(f"[Epoch {epoch:02d}] avg_loss={avg_loss:.4f}")

    model.save(MODEL_OUT, extra={"epochs": epochs, "lr": lr, "annotator": annotator})
    print(f"✓ Saved Learnable OSG weights to {MODEL_OUT}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Learnable OSG on BBC data")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY, help="Weight decay")
    parser.add_argument(
        "--annotator",
        type=int,
        default=0,
        help="Annotator id to use for scene labels (default: 0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device selection (auto tries CUDA if available)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        annotator=args.annotator,
        device_str=args.device,
    )

