"""Nucleotide geometry terms shared by training and gradient calibration."""

from .angle import na_angle_loss
from .bond import na_bond_loss
from .base import na_clash_loss

NA_LOSSES = {
    "angle": na_angle_loss,
    "bond": na_bond_loss,
    "clash": na_clash_loss,
}
