"""Nucleotide geometry terms shared by training and gradient calibration."""

from .base import na_base_loss

NA_LOSSES = {
    "base": na_base_loss,
}
