"""P–O5′–C5′ angle supervision."""

from torch.nn import functional as F

from openfold.np import residue_constants as rc
from .geometry import EPS_NM, angle_vectors, zero_loss


def na_angle_loss(output, batch):
    """Per-sample cosine MSE. All-protein and fully masked samples contribute zero."""
    if "P" not in rc.atom_order:
        return zero_loss(output)
    pred, truth, valid, _ = angle_vectors(output, batch)

    def cosine(bonds):
        u, v = F.normalize(bonds, dim=-1, eps=EPS_NM).unbind(-2)
        return (u * v).sum(-1)

    error = (cosine(pred) - cosine(truth)).square()
    return error.sum(-1) / valid.sum(-1).clamp_min(1)
