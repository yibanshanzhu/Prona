"""One-sided inter-base clash penalty, using distances in nm."""

import torch

from openfold.np import residue_constants as rc
from .geometry import EPS_NM, select_atoms, zero_loss


BASE_CUTOFF_NM = 0.5
PAIR_BLOCK_SIZE = 2048
RADII_NM = {"C": 0.170, "N": 0.155, "O": 0.152}
OVERLAP_NM = 0.030
BASE_NAMES = (
    "N9",
    "C8",
    "N7",
    "C5",
    "C6",
    "N1",
    "C2",
    "N3",
    "C4",
    "C7",
    "N6",
    "O6",
    "N2",
    "N4",
    "O2",
    "O4",
)


def _distances(left, right):
    # Direct differences avoid cancellation near the 5 Å cutoff.
    return torch.cdist(left, right, compute_mode="donot_use_mm_for_euclid_dist")


def _candidate_pairs(gt, present):
    """Bounding spheres retain all possible contacts, including partial bases."""
    centers = gt.sum(dim=1) / present.sum(dim=1, keepdim=True)
    offsets = (gt - centers[:, None]).norm(dim=-1)
    radii = offsets.masked_fill(~present, 0).amax(dim=1)
    limit = radii[:, None] + radii[None, :] + BASE_CUTOFF_NM
    nearby = _distances(centers, centers) <= limit + EPS_NM
    return nearby.triu(diagonal=1).nonzero()


def _clash_penalty(pred, gt, present, pairs, limits):
    """Sum atom penalties and count GT near pairs, including those with no clashes."""
    left, right = pairs.unbind(dim=1)
    nearby = _distances(gt[left], gt[right]) <= BASE_CUTOFF_NM
    contacts = nearby & present[left, :, None] & present[right, None, :]
    pair, atom_i, atom_j = contacts.nonzero(as_tuple=True)
    i, j = left[pair], right[pair]

    # Only observed contacts enter the gradient graph. Use the same distance
    # calculation on both sides so a perfect reconstruction has zero gradient.
    def lengths(coords):
        return (coords[i, atom_i] - coords[j, atom_j]).norm(dim=-1)

    # Preserve naturally short contacts. Only further shortening incurs a penalty.
    threshold = torch.minimum(lengths(gt), limits[atom_i, atom_j])
    penalty = (threshold - lengths(pred)).relu().square()
    return penalty.sum(), contacts.any(dim=(1, 2)).sum()


def _clash_loss_per_sample(pred, gt, present, limits):
    """Normalize by the number of unordered GT near pairs in this structure."""
    total = pred[:0].sum()  # Differentiable zero for samples without contacts.
    (residues,) = present.any(dim=1).nonzero(as_tuple=True)
    if residues.numel() < 2:
        return total

    pred, gt, present = pred[residues], gt[residues], present[residues]
    pairs = _candidate_pairs(gt, present)
    if not len(pairs):
        return total
    pair_count = gt.new_zeros(())
    for block in pairs.split(PAIR_BLOCK_SIZE):
        penalty, count = _clash_penalty(pred, gt, present, block, limits)
        total = total + penalty
        pair_count += count
    return total / pair_count.clamp_min(1)


def na_clash_loss(output, batch):
    """Mean squared overlap penalty per GT base pair with heavy atoms within 5 Å."""
    if "N9" not in rc.atom_order:
        return zero_loss(output)
    pred, gt, present, _ = select_atoms(output, batch, BASE_NAMES)
    radii = gt.new_tensor([RADII_NM[name[0]] for name in BASE_NAMES])
    limits = radii[:, None] + radii[None, :] - OVERLAP_NM
    return torch.stack([_clash_loss_per_sample(p, g, mask, limits) for p, g, mask in zip(pred, gt, present)])
