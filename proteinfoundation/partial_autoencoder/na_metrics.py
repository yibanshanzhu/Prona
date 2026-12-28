"""Validation metrics shared by all AE geometry experiments."""

import torch
from torch.nn import functional as F

from proteinfoundation.partial_autoencoder.losses.geometry import EPS_NM, angle_vectors


@torch.no_grad()
def na_angle_metrics(output, batch):
    """One validation structure, including bond errors and height above the GT P–C5′ axis."""
    pred, truth, valid, sites = angle_vectors(output, batch)
    counts = {"angle_n": int(valid.sum()), "angle_excluded": int((sites & ~valid).sum()), "height_n": 0}
    if not counts["angle_n"]:
        return counts
    pred, truth = pred[valid], truth[valid]
    if not pred.isfinite().all() or (pred.norm(dim=-1) <= EPS_NM).any():
        raise ValueError("Undefined predicted P–O5′–C5′ angle on a valid GT site")

    def degrees(bonds):
        u, v = bonds.unbind(-2)
        return torch.rad2deg(torch.atan2(torch.linalg.cross(u, v).norm(dim=-1), (u * v).sum(-1)))

    delta = degrees(pred) - degrees(truth)
    length_mae = (pred.norm(dim=-1) - truth.norm(dim=-1)).abs().mean(0)
    # P is the fixed decoder anchor. Use the same axis for GT and prediction.
    axis = truth[:, 1] - truth[:, 0]
    axis_valid = axis.norm(dim=-1) > EPS_NM
    unit = F.normalize(axis[axis_valid], dim=-1)

    def height(bonds):
        return torch.linalg.cross(bonds[axis_valid, 0], unit).norm(dim=-1)

    return dict(
        counts,
        angle_bias_deg=delta.mean().item(),
        angle_mae_deg=delta.abs().mean().item(),
        p_o5_mae_A=10 * length_mae[0].item(),
        o5_c5_mae_A=10 * length_mae[1].item(),
        height_n=int(axis_valid.sum()),
        o5_height_mae_A=10 * (height(pred) - height(truth)).abs().mean().item(),
    )
