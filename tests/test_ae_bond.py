import torch

from openfold.np import residue_constants as rc
from proteinfoundation.partial_autoencoder.losses.bond import na_bond_loss
from tests.ae_distance_case import DistanceCase


class BondTest(DistanceCase):
    def test_independent_bonds_chain_start_missing_p_and_padding(self):
        self.atom(0, "P", 0.0, 0.0)
        self.atom(0, "OP1", 0.15, 0.11)
        self.atom(0, "OP2", -0.15, -0.15)
        self.atom(1, "P", 0.0, 0.0)
        self.atom(1, "OP2", 0.16, 0.19)
        self.atom(2, "OP1", 0.15, torch.nan)  # No P
        self.atom(3, "P", 0.0, 0.0)
        self.atom(3, "OP2", 0.15, 9.0)
        grad = self.check_loss(na_bond_loss, (0.04**2 + 0.03**2) / 3)
        self.assertLess(grad[0, 0, rc.atom_order["OP1"], 0], 0)
        self.assertGreater(grad[0, 1, rc.atom_order["OP2"], 0], 0)
        self.assertEqual(grad[0, 2].count_nonzero(), 0)

    def test_empty_and_identity(self):
        self.check_loss(na_bond_loss, 0.0)
        self.output["coors_nm"] = self.output["coors_nm"].detach()
        for i in range(3):
            self.atom(i, "P", 0.0, 0.0)
            self.atom(i, "OP2", 0.15, 0.15)
            self.atom(i, "N1", i * 0.3, i * 0.3)
        self.check_loss(na_bond_loss, 0.0)
