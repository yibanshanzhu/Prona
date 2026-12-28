"""Common GT masks and coordinates for nucleotide reconstruction (nm)."""

import torch

from openfold.np import residue_constants as rc

EPS_NM = 1e-6


def select_atoms(output, batch, names):
    """Return predicted and GT coordinates, valid atoms and nucleotide sites."""
    indices = [rc.atom_order[name] for name in names]
    types = batch["residue_type"]
    na = ((types >= rc.dna_from_idx) & (types <= rc.dna_to_idx)) | (
        (types >= rc.rna_from_idx) & (types <= rc.rna_to_idx)
    )
    sites = na & (types >= 0) & output["residue_mask"].bool()
    gt = batch["coords_nm"][..., indices, :].float()
    pred = output["coors_nm"][..., indices, :].float()
    present = batch["coord_mask"][..., indices].bool() & gt.isfinite().all(-1)
    # Padding and gap tokens can lie outside the standard atom table.
    standard = torch.as_tensor(rc.RESTYPE_ATOM37_MASK, dtype=torch.bool, device=types.device)
    allowed = standard[:, indices][types.masked_fill(~sites, 0).long()]
    valid = sites[..., None] & present & allowed
    invalid = ~valid[..., None]
    return pred.masked_fill(invalid, 0), gt.masked_fill(invalid, 0), valid, sites


def zero_loss(output):
    """Keep the zero loss connected to predictions, even when padded values are NaN."""
    return output["coors_nm"][:, :0].float().sum(dim=(1, 2, 3))


def angle_vectors(output, batch):
    """P and C5′ relative to O5′, with one mask for training and evaluation."""
    pred, gt, present, sites = select_atoms(output, batch, ("P", "O5'", "C5'"))

    def vectors(coords):
        return coords[..., ::2, :] - coords[..., 1:2, :]

    target = vectors(gt)
    valid = present.all(-1) & (target.norm(dim=-1) > EPS_NM).all(-1)
    invalid = ~valid[..., None, None]
    return vectors(pred).masked_fill(invalid, 0), target.masked_fill(invalid, 0), valid, sites
