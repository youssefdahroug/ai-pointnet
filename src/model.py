import torch, torch.nn as nn, torch.nn.functional as F

class PointNet(nn.Module):
    """PointNet (Qi et al. 2017) without the input/feature transforms:
    shared per-point MLPs, a global max pool, then an MLP classifier."""
    def __init__(self, n_classes=10, dropout=0.3):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU())
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_classes))

    def features(self, x):
        x = x.transpose(1, 2)              # (B, 3, N)
        x = self.mlp2(self.mlp1(x))        # (B, 1024, N)
        return x.max(dim=2).values         # (B, 1024)

    def forward(self, x):
        return self.head(self.features(x))
