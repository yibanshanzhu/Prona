import os
import unittest

os.environ["proteina_restype_list"] = "[1,2,3]"

import torch

from openfold.np import residue_constants as rc


class DistanceCase(unittest.TestCase):
    def setUp(self):
        # A mixed DNA/RNA sample and a protein-only sample, both with padding.
        types = torch.tensor(
            [[rc.dna_from_idx, rc.rna_from_idx, rc.dna_from_idx, -1], [rc.prot_from_idx] * 3 + [-1]]
        )
        gt = torch.full((2, 4, rc.atom_type_num, 3), torch.nan)
        self.batch = dict(
            residue_type=types, coords_nm=gt, coord_mask=torch.zeros_like(gt[..., 0], dtype=torch.bool)
        )
        self.output = dict(coors_nm=gt.clone(), residue_mask=types >= 0)

    def atom(self, position, name, gt_x, pred_x):
        index = rc.atom_order[name]
        self.batch["coords_nm"][:, position, index] = torch.tensor([gt_x, 0.0, 0.0])
        self.batch["coord_mask"][:, position, index] = True
        self.output["coors_nm"][:, position, index] = torch.tensor([pred_x, 0.0, 0.0])

    def check_loss(self, fn, expected):
        pred = self.output["coors_nm"].requires_grad_()
        loss = fn(self.output, self.batch)
        torch.testing.assert_close(loss, torch.tensor([expected, 0.0]))
        (gradient,) = torch.autograd.grad(loss.sum(), pred)
        self.assertTrue(gradient.isfinite().all())
        self.assertEqual(gradient[1].count_nonzero(), 0)
        self.assertEqual(gradient[0, 3].count_nonzero(), 0)
        if expected:
            self.assertGreater(gradient[0].norm(), 0)
        else:
            self.assertEqual(gradient.count_nonzero(), 0)
        return gradient
