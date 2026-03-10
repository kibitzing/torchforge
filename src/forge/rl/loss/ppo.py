# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Annotated

import torch
from forge.observability.metrics import Metric, Reduce
from forge.rl.loss.ops import (
    aggregate,
    compute_entropy,
    compute_kl,
    compute_logprobs,
    masked_mean,
    pg_ppo_clip,
)
from forge.rl.loss.types import AggType, BaseLossConfig, LossOutput
from pydantic import Field


class PPOLoss(BaseLossConfig):
    """Vanilla PPO clipped objective for token-level policy optimization.

    Reference:
      - Schulman et al., "Proximal Policy Optimization Algorithms" (2017).
      - Verl PPO implementation (vanilla objective with log-ratio clamping).

    Per-token:
      L_t = max(-r*A, -clip(r, 1-ε_low, 1+ε_high)*A) + β*KL
      r = exp(clamp(log π_θ - log π_old, -20, 20))

    Aggregated:
      L = aggregate(L_t, mask, agg_type)

    Args:
      clip_low: Lower clip offset for ratio (default 0.2).
      clip_high: Upper clip offset for ratio (default 0.2).
      beta: KL penalty coefficient vs reference model (default 0.0).
      agg_type: Aggregation strategy (default "token_mean").
    """

    clip_low: Annotated[float, Field(ge=0, le=1)] = 0.2
    clip_high: Annotated[float, Field(ge=0, le=1)] = 0.2
    beta: Annotated[float, Field(ge=0)] = 0.0
    agg_type: AggType = "token_mean"

    def __call__(
        self,
        logits: torch.Tensor,  # (B, S, V)
        target_ids: torch.Tensor,  # (B, S)
        advantages: torch.Tensor,  # (B, S)
        generator_logprobs: torch.Tensor,  # (B, S)
        loss_mask: torch.Tensor,  # (B, S)
        ref_logprobs: torch.Tensor | None = None,  # (B, S) or None
        loss_scale: torch.Tensor | None = None,
    ) -> LossOutput:
        logprobs, lp_m = compute_logprobs(logits, target_ids)
        entropy, ent_m = compute_entropy(logits, loss_mask)  # logging only

        # Match verl PPO stability behavior: clamp log-ratio before exp.
        log_ratio = logprobs - generator_logprobs.detach()
        log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
        ratio = torch.exp(log_ratio)

        with torch.no_grad():
            ratio_m = [
                Metric(
                    key="loss/ratio/mean",
                    value=masked_mean(ratio, loss_mask),
                    reduction=Reduce.MEAN,
                ),
                Metric(
                    key="loss/kl_policy/mean",
                    value=masked_mean(-log_ratio, loss_mask),
                    reduction=Reduce.MEAN,
                ),
            ]

        pg_loss, clip_m = pg_ppo_clip(
            ratio, advantages, loss_mask, self.clip_low, self.clip_high
        )

        kl_m: list[Metric] = []
        if self.beta > 0:
            if ref_logprobs is None:
                raise ValueError("ref_logprobs required when beta > 0")
            kl, kl_m = compute_kl(logprobs, ref_logprobs, loss_mask)
            pg_loss = pg_loss + self.beta * kl

        loss, agg_m = aggregate(pg_loss, loss_mask, self.agg_type, loss_scale)

        return LossOutput(loss, lp_m + ent_m + ratio_m + clip_m + kl_m + agg_m)
