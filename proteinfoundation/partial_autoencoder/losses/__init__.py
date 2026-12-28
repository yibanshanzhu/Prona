"""Nucleotide geometry terms shared by training and gradient calibration."""

from .angle import na_angle_loss

NA_LOSSES = {
    "angle": na_angle_loss,
}
