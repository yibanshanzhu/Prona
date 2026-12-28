"""Phosphate bond lengths in nm."""

from openfold.np import residue_constants as rc
from .geometry import EPS_NM, select_atoms, zero_loss


def na_bond_loss(output, batch):
    """Average squared P–OP length errors over individual observed bonds per sample."""
    if "P" not in rc.atom_order:
        return zero_loss(output)
    pred, gt, present, _ = select_atoms(output, batch, ("P", "OP1", "OP2"))

    target = (gt[..., 1:, :] - gt[..., :1, :]).norm(dim=-1)
    valid = present[..., :1] & present[..., 1:] & (target > EPS_NM)
    vectors = (pred[..., 1:, :] - pred[..., :1, :]).masked_fill(~valid[..., None], 0)
    errors = (vectors.norm(dim=-1) - target.masked_fill(~valid, 0)).square()
    return errors.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
