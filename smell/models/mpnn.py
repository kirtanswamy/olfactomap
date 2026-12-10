"""NNConv-GRU-Set2Set multi-label odor prediction model."""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import NNConv, Set2Set

from smell.data.featurize import ATOM_DIM, BOND_DIM, GLOBAL_DIM


class MPNNOdor(nn.Module):
    def __init__(
        self, n_labels: int, hidden: int = 192, message_steps: int = 4,
        set2set_steps: int = 3, dropout: float = 0.15, projection_dim: int = 256,
        use_global_features: bool = True,
    ) -> None:
        super().__init__()
        if n_labels < 1 or projection_dim < 1:
            raise ValueError("n_labels and projection_dim must be positive.")
        self.n_labels = int(n_labels)
        self.hidden = int(hidden)
        self.message_steps = int(message_steps)
        self.projection_dim = int(projection_dim)
        self.use_global_features = bool(use_global_features)
        self.atom_encoder = nn.Sequential(nn.Linear(ATOM_DIM, hidden), nn.ReLU())
        edge_network = nn.Sequential(nn.Linear(BOND_DIM, 64), nn.ReLU(), nn.Linear(64, hidden * hidden))
        self.convolution = NNConv(hidden, hidden, edge_network, aggr="mean")
        self.update = nn.GRU(hidden, hidden)
        self.readout = Set2Set(hidden, processing_steps=set2set_steps)
        readout_dim = hidden * 2 + (GLOBAL_DIM if use_global_features else 0)
        self.proj = nn.Sequential(
            nn.Linear(readout_dim, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, projection_dim), nn.ReLU(),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(projection_dim, n_labels))
        self.model_config = {
            "hidden": hidden, "message_steps": message_steps, "set2set_steps": set2set_steps,
            "dropout": dropout, "projection_dim": projection_dim,
            "use_global_features": use_global_features,
        }

    def encode(self, data) -> torch.Tensor:
        hidden = self.atom_encoder(data.x)
        recurrent = hidden.unsqueeze(0)
        for _ in range(self.message_steps):
            message = torch.relu(self.convolution(hidden, data.edge_index, data.edge_attr))
            hidden, recurrent = self.update(message.unsqueeze(0), recurrent)
            hidden = hidden.squeeze(0)
        pooled = self.readout(hidden, data.batch)
        if self.use_global_features:
            if not hasattr(data, "u") or data.u.ndim != 2 or data.u.shape[1] != GLOBAL_DIM:
                raise ValueError(f"Expected graph-level global features [batch_size, {GLOBAL_DIM}].")
            if data.u.shape[0] != pooled.shape[0]:
                raise ValueError("Global feature batch dimension does not match graph readout.")
            pooled = torch.cat((pooled, data.u), dim=1)
        embedding = self.proj(pooled)
        if embedding.ndim != 2 or embedding.shape[-1] != self.projection_dim:
            raise RuntimeError("Projection layer returned an unexpected embedding dimension.")
        return embedding

    def forward(self, data) -> torch.Tensor:
        return self.classifier(self.encode(data))
