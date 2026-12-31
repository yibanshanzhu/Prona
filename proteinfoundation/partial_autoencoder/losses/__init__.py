"""Nucleotide geometry terms shared by training and gradient calibration."""

from .base import na_clash_loss

NA_LOSSES = {
    "clash": na_clash_loss,
}
