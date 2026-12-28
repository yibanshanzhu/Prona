"""Nucleotide geometry terms shared by training and gradient calibration."""

from .bond import na_bond_loss

NA_LOSSES = {
    "bond": na_bond_loss,
}
