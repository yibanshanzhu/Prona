import os
import unittest

os.environ["proteina_restype_list"] = "[1,2,3]"

import torch

from openfold.np import residue_constants as rc
from proteinfoundation.partial_autoencoder.losses.angle import na_angle_loss


class AngleTest(unittest.TestCase):
    def setUp(self):
        self.p, self.o, self.c = [rc.atom_order[name] for name in ("P", "O5'", "C5'")]
        truth = torch.zeros(2, 5, rc.atom_type_num, 3)
        truth[..., self.p, 0] = 0.1
        truth[..., self.c, 1] = 0.1
        pred = truth.clone()
        pred[..., self.c, :2] = torch.tensor([0.05, 0.05 * 3**0.5])
        self.batch = {
            "residue_type": torch.tensor(
                [
                    [
                        rc.dna_from_idx,
                        rc.rna_from_idx,
                        rc.dna_from_idx,
                        rc.rna_from_idx,
                        rc.dna_from_idx,
                    ],
                    [rc.prot_from_idx] * 5,
                ]
            ),
            "coords_nm": truth,
            "coord_mask": torch.ones_like(truth[..., 0], dtype=torch.bool),
        }
        self.output = {"coors_nm": pred, "residue_mask": torch.ones(2, 5, dtype=torch.bool)}

    def test_mask_and_gradient(self):
        self.batch["coord_mask"][0, 1, self.p] = False
        self.batch["coords_nm"][0, 2, self.o] = torch.nan
        self.batch["coords_nm"][0, 3, self.c] = 0
        self.output["residue_mask"][0, 4] = False
        pred = self.output["coors_nm"]
        pred[0, 1:, self.o] = torch.nan
        pred.requires_grad_()
        loss = na_angle_loss(self.output, self.batch)
        torch.testing.assert_close(loss, torch.tensor([0.25, 0.0]))
        loss.sum().backward()
        self.assertTrue(pred.grad.isfinite().all())
        self.assertGreater(pred.grad[0, 0, self.o].norm(), 0)
        self.assertEqual(pred.grad[0, 1:].count_nonzero(), 0)
        self.assertEqual(pred.grad[1].count_nonzero(), 0)

    def test_identity_and_sample_average(self):
        pred = self.output["coors_nm"]
        pred[0, 1:] = self.batch["coords_nm"][0, 1:]
        torch.testing.assert_close(na_angle_loss(self.output, self.batch), torch.tensor([0.05, 0.0]))
        pred.copy_(self.batch["coords_nm"])
        self.assertEqual(na_angle_loss(self.output, self.batch).sum(), 0)
