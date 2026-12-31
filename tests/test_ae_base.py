from unittest.mock import patch

import torch

from openfold.np import residue_constants as rc
from proteinfoundation.partial_autoencoder.losses.base import na_clash_loss
from tests.ae_distance_case import DistanceCase


class ClashTest(DistanceCase):
    def test_gt_cutoff_inclusive_and_pair_weighting(self):
        # Two contacts for pair 0-1, one for pair 1-2, none for 0-2 in GT.
        # Only 0-1 clashes. Both atom penalties contribute and both GT pairs enter the denominator.
        self.atom(0, "N1", 0.0, 0.3)
        self.atom(1, "N1", 0.4, 0.4)
        self.atom(1, "C2", 0.5, 0.5)
        self.atom(2, "N1", 1.0, 0.8)
        self.atom(3, "N1", 0.1, 3.0)
        self.atom(1, "C1'", 0.1, 3.0)  # Sugar
        self.atom(1, "C7", 0.1, 3.0)  # Invalid for adenine
        grad = self.check_loss(na_clash_loss, ((0.280 - 0.1)**2 + (0.295 - 0.2)**2) / 2)
        for name in ("C1'", "C7"):
            self.assertEqual(grad[..., rc.atom_order[name], :].count_nonzero(), 0)

    def test_distant_residues_across_chains_and_missing_atoms(self):
        self.batch["chain_idx"] = torch.tensor([[0, 0, 1, -1]] * 2)
        self.atom(0, "N9", 0.0, 0.0)
        self.atom(2, "N9", 0.4, 0.2)
        self.atom(2, "C8", 0.2, 0.1)
        self.batch["coord_mask"][0, 2, rc.atom_order["C8"]] = False
        self.check_loss(na_clash_loss, (0.28 - 0.2)**2)

    def test_protect_short_gt_and_ignore_expansion(self):
        self.atom(0, "N1", 0.0, 0.0)
        self.atom(1, "N1", 0.24, 0.22)
        self.atom(1, "C2", 0.25, 0.27)
        grad = self.check_loss(na_clash_loss, 0.02**2)
        self.assertLess(grad[0, 1, rc.atom_order["N1"], 0], 0)
        self.assertEqual(grad[0, 1, rc.atom_order["C2"]].count_nonzero(), 0)

    def test_empty_and_identity(self):
        self.check_loss(na_clash_loss, 0.0)
        self.output["coors_nm"] = self.output["coors_nm"].detach()
        for i in range(3):
            self.atom(i, "P", 0.0, 0.0)
            self.atom(i, "OP2", 0.15, 0.15)
            self.atom(i, "N1", i * 0.3, i * 0.3)
        self.check_loss(na_clash_loss, 0.0)

    def test_skip_distance_search_for_fewer_than_two_bases(self):
        self.atom(0, "N1", 0.0, 0.1)
        with patch("torch.cdist", side_effect=AssertionError):
            self.check_loss(na_clash_loss, 0.0)

    def test_far_apart_gt_bases_do_not_contribute(self):
        self.atom(0, "N1", 0.0, 0.1)
        self.atom(1, "N1", 3.0, 0.2)
        self.check_loss(na_clash_loss, 0.0)

    def test_no_contact_inside_overlapping_bounding_spheres(self):
        # Both centroids are at the origin but all inter-base distances exceed 5 Å.
        self.atom(0, "N1", -0.3, -0.1)
        self.atom(0, "C2", 0.3, 0.1)
        self.atom(1, "N1", -0.9, -0.2)
        self.atom(1, "C2", 0.9, 0.2)
        self.check_loss(na_clash_loss, 0.0)

    def test_multiple_blocks_and_mixed_precision(self):
        # 2,415 contacts cross the block boundary. Each distance halves below the GT-protected threshold.
        n = 70
        atom = rc.atom_order["N1"]
        gt = torch.zeros(1, n, rc.atom_type_num, 3)
        gt[0, :, atom, 0] = torch.arange(n) / 256
        mask = torch.zeros_like(gt[..., 0], dtype=torch.bool)
        mask[:, :, atom] = True
        batch = dict(coords_nm=gt, residue_type=torch.full((1, n), rc.rna_from_idx), coord_mask=mask)
        pred = (0.5 * gt).bfloat16().requires_grad_()
        output = dict(coors_nm=pred, residue_mask=mask.any(-1))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = na_clash_loss(output, batch)
        self.assertEqual(loss.dtype, torch.float32)
        torch.testing.assert_close(loss[0], torch.pdist(gt[0, :, atom]).square().mean() / 4)
        loss.sum().backward()
        self.assertTrue(pred.grad.isfinite().all())

    def test_sparse_matches_brute_force(self):
        rng = torch.Generator().manual_seed(7)
        types = torch.tensor(
            [[rc.dna_from_idx + k % 4 for k in range(12)], [rc.rna_from_idx + k % 4 for k in range(12)]]
        )
        gt = torch.rand(2, 12, rc.atom_type_num, 3, generator=rng)
        pred = (gt + 0.04 * torch.randn(gt.shape, generator=rng)).requires_grad_()
        mask = torch.tensor(rc.RESTYPE_ATOM37_MASK, dtype=torch.bool)[types]
        mask &= torch.rand(mask.shape, generator=rng) > 0.2
        batch = dict(coords_nm=gt, residue_type=types, coord_mask=mask)
        output = dict(coors_nm=pred, residue_mask=types >= 0)
        sparse = na_clash_loss(output, batch)
        # Derive the reference independently of the loss's base atom list.
        base = torch.tensor(
            [not name.endswith("'") and name not in {"P", "OP1", "OP2"} for name in rc.atom_types]
        )
        radii = torch.tensor([{"C": 0.170, "N": 0.155, "O": 0.152}.get(name[0], 0) for name in rc.atom_types])
        reference = []
        for b in range(2):
            errors = []
            for i in range(12):
                for j in range(i):
                    a, c = mask[b, i] & base, mask[b, j] & base
                    target = torch.cdist(gt[b, i, a], gt[b, j, c])
                    model = torch.cdist(pred[b, i, a], pred[b, j, c])
                    if (target <= 0.5).any():
                        limit = radii[a][:, None] + radii[c][None, :] - 0.030
                        gap = torch.minimum(limit, target) - model
                        errors.append(gap[target <= 0.5].clamp_min(0).square().sum())
            reference.append(torch.stack(errors).mean())
        reference = torch.stack(reference)
        torch.testing.assert_close(sparse, reference)
        torch.testing.assert_close(
            torch.autograd.grad(sparse.sum(), pred)[0],
            torch.autograd.grad(reference.sum(), pred)[0],
            rtol=1e-4,
            atol=1e-8,
        )
        identity = gt.clone().requires_grad_()
        zero = na_clash_loss(dict(output, coors_nm=identity), batch)
        self.assertEqual(zero.count_nonzero(), 0)
        self.assertEqual(torch.autograd.grad(zero.sum(), identity)[0].count_nonzero(), 0)
