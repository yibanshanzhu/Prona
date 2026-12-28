"""Nucleotide geometry terms shared by training and gradient calibration."""

from .angle import na_angle_loss
from .bond import na_bond_loss

NA_LOSSES = {
    "angle": na_angle_loss,
    "bond": na_bond_loss,
}
