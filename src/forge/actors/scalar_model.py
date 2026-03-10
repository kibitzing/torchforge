# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch
from forge.controller import ForgeActor
from monarch.actor import endpoint
from torch import nn


class _TokenScalarRegressor(nn.Module):
    """Lightweight regressor from token IDs to a scalar value."""

    def __init__(self, num_buckets: int = 8192, hidden_dim: int = 128):
        super().__init__()
        self.num_buckets = num_buckets
        self.embed = nn.EmbeddingBag(
            num_embeddings=num_buckets,
            embedding_dim=hidden_dim,
            mode="mean",
            include_last_offset=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Hash token IDs into a fixed vocabulary.
        ids = torch.remainder(input_ids.long(), self.num_buckets).reshape(-1)
        batch = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        offsets = torch.arange(
            0, (batch + 1) * seq_len, step=seq_len, device=input_ids.device
        )
        features = self.embed(ids, offsets)
        out = self.head(features).squeeze(-1)
        return out


@dataclass
class ScalarModelActor(ForgeActor):
    """Trainable scalar predictor used as critic/reward model baseline."""

    num_buckets: int = 8192
    hidden_dim: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.0
    device: str = "auto"  # auto|cpu|cuda

    @endpoint
    async def setup(self):
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(self.device)
        self.model = _TokenScalarRegressor(self.num_buckets, self.hidden_dim).to(
            self._device
        )
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.loss_fn = nn.MSELoss()

    @endpoint
    async def predict(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.inference_mode():
            preds = self.model(input_ids.to(self._device))
        return preds.detach().cpu()

    @endpoint
    async def update(self, input_ids: torch.Tensor, targets: torch.Tensor) -> dict:
        self.model.train()
        x = input_ids.to(self._device)
        y = targets.to(self._device).float()

        self.opt.zero_grad(set_to_none=True)
        preds = self.model(x)
        loss = self.loss_fn(preds, y)
        loss.backward()
        self.opt.step()

        return {
            "loss": float(loss.detach().cpu().item()),
            "pred_mean": float(preds.detach().mean().cpu().item()),
            "target_mean": float(y.detach().mean().cpu().item()),
        }
