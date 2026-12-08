"""Calibration-aware multi-rater segmentation losses tailored to CURVAS-PDACVI metrics."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiRaterCurvasLoss(nn.Module):
    """Combines vessel-weighted soft BCE, multi-threshold soft Dice, and volume uncertainty loss."""

    def __init__(
        self,
        w_soft_bce: float = 1.0,
        w_multi_dice: float = 1.0,
        w_volume_crps: float = 0.25,
        w_deep_sup: float = 0.4,
        thresholds: Sequence[float] = (0.15, 0.35, 0.5, 0.7),
    ) -> None:
        super().__init__()
        self.w_soft_bce = w_soft_bce
        self.w_multi_dice = w_multi_dice
        self.w_volume_crps = w_volume_crps
        self.w_deep_sup = w_deep_sup
        self.thresholds = tuple(thresholds)

    @staticmethod
    def _soft_dice(pred_prob: torch.Tensor, target_prob: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
        pred_f = pred_prob.flatten(1)
        targ_f = target_prob.flatten(1)
        inter = (pred_f * targ_f).sum(dim=1)
        denom = pred_f.sum(dim=1) + targ_f.sum(dim=1)
        dice = (2.0 * inter + smooth) / (denom + smooth)
        return 1.0 - dice.mean()

    def _multi_threshold_dice(self, pred_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        losses = [self._soft_dice(pred_prob, target_prob)]
        # Differentiable sigmoid-steepened threshold comparison aligned with thresh-DSC
        sharpness = 12.0
        for thr in self.thresholds:
            p_soft = torch.sigmoid(sharpness * (pred_prob - thr))
            t_bin = (target_prob >= thr).float()
            losses.append(self._soft_dice(p_soft, t_bin))
        return torch.stack(losses).mean()

    def _core_loss(
        self,
        logits: torch.Tensor,
        target_prob: torch.Tensor,
        vessel_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Vessel-boundary weighted BCE against 5-rater soft probability target
        bce_map = F.binary_cross_entropy_with_logits(logits, target_prob, reduction="none")
        weighted_bce = (bce_map * vessel_weights).mean()

        probs = torch.sigmoid(logits)
        dice_loss = self._multi_threshold_dice(probs, target_prob)

        # Volume consistency loss (normalized smooth L1 between predicted probabilistic volume & rater mean volume)
        pred_vol = probs.flatten(1).sum(dim=1)
        targ_vol = target_prob.flatten(1).sum(dim=1)
        norm_denom = torch.clamp(targ_vol + 100.0, min=100.0)
        vol_loss = F.smooth_l1_loss(pred_vol / norm_denom, targ_vol / norm_denom)

        return (
            self.w_soft_bce * weighted_bce
            + self.w_multi_dice * dice_loss
            + self.w_volume_crps * vol_loss
        )

    def forward(
        self,
        main_logits: torch.Tensor,
        ds_logits: List[torch.Tensor],
        target_prob: torch.Tensor,
        vessel_weights: torch.Tensor,
    ) -> torch.Tensor:
        loss = self._core_loss(main_logits, target_prob, vessel_weights)
        if ds_logits and self.w_deep_sup > 0:
            ds_losses = [
                self._core_loss(aux, target_prob, vessel_weights) * (0.5 ** (i + 1))
                for i, aux in enumerate(ds_logits)
            ]
            loss = loss + self.w_deep_sup * torch.stack(ds_losses).sum()
        return loss
