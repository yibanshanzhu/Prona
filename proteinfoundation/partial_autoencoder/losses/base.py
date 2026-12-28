"""Inter-base heavy atom distances in nm."""

import torch

from openfold.np import residue_constants as rc
from .geometry import EPS_NM, select_atoms, zero_loss


BASE_CUTOFF_NM = 0.5
PAIR_BLOCK_SIZE = 2048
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


def _contact_errors(pred, gt, present, pairs):
    """Return one MSE per candidate pair and exclude pairs without contacts."""
    left, right = pairs.unbind(dim=1)
    nearby = _distances(gt[left], gt[right]) <= BASE_CUTOFF_NM
    contacts = nearby & present[left, :, None] & present[right, None, :]
    pair, atom_i, atom_j = contacts.nonzero(as_tuple=True)
    i, j = left[pair], right[pair]

    # Only observed contacts enter the gradient graph. Use the same distance
    # calculation on both sides so a perfect reconstruction has zero gradient.
    def lengths(coords):
        return (coords[i, atom_i] - coords[j, atom_j]).norm(dim=-1)

    error = (lengths(pred) - lengths(gt)).square()
    counts = contacts.sum(dim=(1, 2))
    sums = error.new_zeros(len(pairs)).index_add(0, pair, error)
    return sums / counts.clamp_min(1), counts > 0


def _base_loss_per_sample(pred, gt, present):
    """Average over contacts within each unordered pair, then over pairs."""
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
        errors, valid = _contact_errors(pred, gt, present, block)
        total = total + errors.sum()
        pair_count += valid.sum()
    return total / pair_count.clamp_min(1)


def na_base_loss(output, batch):
    """Per-sample distance MSE for inter-base heavy atoms within 5 Å in GT."""
    if "N9" not in rc.atom_order:
        return zero_loss(output)
    pred, gt, present, _ = select_atoms(output, batch, BASE_NAMES)
    return torch.stack([_base_loss_per_sample(p, g, mask) for p, g, mask in zip(pred, gt, present)])
