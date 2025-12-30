"""
Lightweight wrapper around the Learnable OSG distance network from
`LearnableOSG/OSG_VSD.py`.

Responsibilities:
- Build the distance network (fully connected embedding head + distance calc)
- Provide easy load/save helpers
- Expose a `compute_distance` method that turns shot-level features into a
  distance matrix suitable for the existing OSG dynamic-programming solver.
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch


def _default_device(explicit: Optional[str] = None) -> torch.device:
    """
    Resolve the device the model should live on.
    """
    if explicit:
        return torch.device(explicit)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DistanceHead(torch.nn.Module):
    """
    MLP that maps input features to an embedding space and then returns a
    distance matrix. This mirrors the DIST class in the original paper code,
    but with slightly clearer naming.
    """

    def __init__(
        self,
        feature_sizes: Sequence[int],
        batch_norm: bool = False,
        dropout: float = 0.0,
        dist_metric: str = "cosine",
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.device = device or _default_device()
        self.dist_metric = dist_metric

        layers = []
        for layer_idx in range(len(feature_sizes) - 1):
            in_dim, out_dim = feature_sizes[layer_idx], feature_sizes[layer_idx + 1]
            layers.append(torch.nn.Linear(in_dim, out_dim))
            if batch_norm and layer_idx < len(feature_sizes) - 2:
                layers.append(torch.nn.BatchNorm1d(out_dim))
            if layer_idx < len(feature_sizes) - 2:
                layers.append(torch.nn.ReLU())
                if dropout > 0.0:
                    layers.append(torch.nn.Dropout(dropout))

        self.network = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (1, N, D) or (N, D) with shot-level features.
        Returns:
            Distance matrix of shape (1, N, N)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)

        if x.shape[0] > 1:
            # We expect batch size 1; warn but continue
            print("Warning: expected batch size 1, got", x.shape[0])

        x = x.to(self.device)
        embeddings = self.network(x.squeeze(0))

        if self.dist_metric == "cosine":
            corr = embeddings.matmul(embeddings.t())
            diag = torch.diag(corr)
            denom = (diag[:, None] * diag[None, :]).clamp(min=1e-8).sqrt()
            dist = (1.0 - corr / denom) / 2.0
        else:
            # Fallback to Euclidean
            dist = torch.norm(embeddings[:, None] - embeddings, dim=2, p=2)

        dist = dist.unsqueeze(0)
        return dist


class LearnableOSG(torch.nn.Module):
    """
    Thin wrapper around the learnable distance head. The original code also
    exposes dynamic-programming internals; for this project we only need the
    distance computation to plug into the existing OSG solver, but we keep the
    forward pass and training utilities so the model can be fine-tuned.
    """

    def __init__(
        self,
        feature_sizes: Sequence[int],
        k_max: int = 30,
        batch_norm: bool = False,
        dropout: float = 0.0,
        dist_metric: str = "cosine",
        device: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.device = _default_device(device)
        self.k_max = k_max
        self.feature_sizes = list(feature_sizes)
        self.dist_metric = dist_metric
        self.batch_norm = batch_norm
        self.dropout = dropout

        self.distance_head = DistanceHead(
            feature_sizes=self.feature_sizes,
            batch_norm=batch_norm,
            dropout=dropout,
            dist_metric=dist_metric,
            device=self.device,
        ).to(self.device)

        self.d_sum_calc = DSumCalc(self.device)
        self.c_table_all = CTableAll(k_max, self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward used for training. Produces a per-shot boundary confidence
        vector (T_pred) similar to the original OSG_C implementation.
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)

        outputs = []
        for x_input in x.unbind():
            # Remove NaN padding if present
            if torch.isnan(x_input).any():
                x_input = torch.masked_select(
                    x_input, ~torch.isnan(x_input)
                ).view(-1, x_input.shape[1])

            x_input = x_input.unsqueeze(0).to(self.device)

            D = self.distance_head(x_input)
            D_sum = self.d_sum_calc(D)
            _, C_all = self.c_table_all(D_sum)

            T_pred_all = torch.zeros(C_all.shape[3], device=self.device)
            for ind in range(C_all.shape[3]):
                T_pred_all[ind] = torch.masked_select(
                    C_all[0, :, :, ind], C_all[0, :, :, ind].ge(0)
                ).mean()

            padding = torch.nn.ConstantPad1d(
                (0, x_input.shape[1] - T_pred_all.shape[0]), float("nan")
            )
            outputs.append(padding(T_pred_all))

        return torch.stack(outputs)

    @torch.no_grad()
    def compute_distance(self, features: np.ndarray) -> np.ndarray:
        """
        Convert a numpy feature matrix (shots x dim) into a distance matrix.
        """
        if features.ndim != 2:
            raise ValueError(f"Expected 2D features array, got shape {features.shape}")

        x = torch.tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.eval()
        dist = self.distance_head(x).squeeze(0).detach().cpu().numpy()
        return dist

    def save(self, path: str, extra: Optional[Dict] = None) -> None:
        """
        Persist weights and minimal config for later loading.
        """
        payload = {
            "state_dict": self.state_dict(),
            "config": {
                "feature_sizes": self.feature_sizes,
                "k_max": self.k_max,
                "batch_norm": self.batch_norm,
                "dropout": self.dropout,
                "dist_metric": self.dist_metric,
            },
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> Tuple["LearnableOSG", Dict]:
        """
        Load a saved model from disk.
        """
        checkpoint = torch.load(path, map_location=_default_device(device))
        config = checkpoint["config"]
        model = cls(device=device, **config)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(_default_device(device))
        model.eval()
        return model, checkpoint.get("extra", {})


class DSumCalc(torch.nn.Module):
    """
    Torch port of the cumulative distance table used by OSG dynamic programming.
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device

    def forward(self, input_D: torch.Tensor) -> torch.Tensor:
        if input_D.dim() == 3:
            D = input_D.squeeze(0)
        else:
            D = input_D

        N = D.shape[0]
        D_sum = torch.zeros((N, N), device=self.device)

        # Diagonal
        for ii in range(N):
            D_sum[ii, ii] = D[ii, ii]

        # Second diagonal
        for ii in range(0, N - 1):
            D_sum[ii, ii + 1] = D[ii : ii + 2, ii : ii + 2].sum()
            D_sum[ii + 1, ii] = D[ii, ii + 1]

        # Rest
        for offset in range(2, N):
            for ii in range(0, N - offset):
                D_sum[ii, ii + offset] = (
                    D[ii, ii + offset]
                    + D[ii + offset, ii]
                    + D_sum[ii, ii + offset - 1]
                    + D_sum[ii + 1, ii + offset]
                    - D_sum[ii + 1, ii + offset - 1]
                )
                D_sum[ii + offset, ii] = D_sum[ii, ii + offset]

        return D_sum.unsqueeze(0)


class CTableAll(torch.nn.Module):
    """
    Soft dynamic-programming table, matches C_TABLE_ALL in the original code.
    """

    def __init__(self, k_max: int, device: torch.device) -> None:
        super().__init__()
        self.k_max = k_max
        self.device = device
        self.softmin = torch.nn.Softmin(dim=0)

    def forward(self, input_D_sum: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if input_D_sum.dim() == 3:
            D_sum = input_D_sum.squeeze(0)
        else:
            D_sum = input_D_sum

        N = D_sum.shape[0]
        K = self.k_max

        C = torch.zeros((N, K), device=self.device)
        C_all = -1 * torch.ones((N, K, N), device=self.device)

        # Initialize last column
        for nn in range(N):
            C[nn, 0] = D_sum[nn, N - 1]
            C_all[nn, 0, N - 1] = 1.0

        for kk in range(1, K):
            for nn in range(0, N - kk):
                candidates = torch.empty(N - kk - nn, device=self.device)
                for ii in range(nn, N - kk):
                    candidates[ii - nn] = D_sum[nn, ii] + C[ii + 1, kk - 1]
                C_all[nn, kk, nn : N - kk] = self.softmin(candidates)
                C[nn, kk] = torch.min(candidates)

        return C.unsqueeze(0), C_all.unsqueeze(0)

