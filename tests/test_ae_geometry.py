import os
import unittest
from unittest.mock import patch

os.environ["proteina_restype_list"] = "[1,2,3]"

import torch
from omegaconf import OmegaConf

from openfold.np import residue_constants as rc
from proteinfoundation.partial_autoencoder.autoencoder import AutoEncoder
from proteinfoundation.partial_autoencoder.losses import NA_LOSSES
from proteinfoundation.partial_autoencoder.na_metrics import na_angle_metrics
from proteinfoundation.partial_autoencoder.train import apply_trainable_keys


class GeometryTest(unittest.TestCase):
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

    def test_degree_and_length_units(self):
        metrics = na_angle_metrics(self.output, self.batch)
        self.assertEqual(metrics["angle_n"], 5)
        self.assertAlmostEqual(metrics["angle_bias_deg"], -30, places=4)
        self.assertAlmostEqual(metrics["angle_mae_deg"], 30, places=4)
        self.assertAlmostEqual(metrics["o5_c5_mae_A"], 0, places=5)
        self.output["coors_nm"][0, 0, self.c] = 0
        with self.assertRaises(ValueError):
            na_angle_metrics(self.output, self.batch)

    def test_decoder_only_and_loss_switch(self):
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(self, batch):
                z = batch["coords_nm"][:, :, 0] * self.scale
                return dict(mean=z, log_scale=z, z_latent=z)

        class Decoder(torch.nn.Module):
            def __init__(self, coords):
                super().__init__()
                self.coords = torch.nn.Parameter(coords)

            def forward(self, inputs):
                return dict(
                    coors_nm=self.coords,
                    residue_mask=inputs["mask"],
                    aatype_max=inputs["residue_type"],
                    seq_logits=self.coords[..., 0, 0, None].expand(-1, -1, rc.restype_num),
                )

        cfg = OmegaConf.create(
            dict(
                nn_ae=dict(decoder={}, latent_z_dim=3),
                opt=dict(lr=1e-5),
                loss=dict(
                    kl=dict(anneal=False, weight=0.1),
                    struct=dict(type="l2", weight=1.0),
                    seq=dict(weight=1.0),
                    na_bond_geometry_metrics=False,
                ),
            )
        )
        module = "proteinfoundation.partial_autoencoder.autoencoder"
        with patch(module + ".EncoderTransformer", return_value=Encoder()), patch(
            module + ".DecoderTransformer", return_value=Decoder(self.output["coors_nm"])
        ), patch(module + ".create_dir"):
            model = AutoEncoder(cfg)
        apply_trainable_keys(model, ["decoder."])
        model.eval().train()
        self.assertFalse(model.encoder.training)
        self.assertFalse(model.encoder.scale.requires_grad)
        self.assertTrue(model.decoder.training)
        self.assertEqual(model.configure_optimizers().param_groups[0]["params"], [model.decoder.coords])
        # Exercise all terms using real coordinates and a frozen encoder.
        with torch.no_grad():
            for atom in ("OP1", "OP2", "N1"):
                idx = rc.atom_order[atom]
                self.batch["coords_nm"][0, :, idx, 0] = torch.arange(5) * 0.15
                model.decoder.coords[0, :, idx, 0] = torch.arange(5) * 0.10
        self.batch["mask_dict"] = {"coords": self.output["residue_mask"][..., None, None]}
        for name in (
            "log",
            "log_losses",
            "log_tensor_statistics",
            "log_pca",
            "log_pca_per_residue_type",
        ):
            setattr(model, name, lambda *args, **kwargs: None)

        def run():
            loss, _ = model.training_step(self.batch, -1)
            return loss, torch.autograd.grad(loss, model.decoder.coords)[0]

        before, grad = run()
        for key in NA_LOSSES:
            cfg.loss[f"na_{key}"] = {"weight": 0.0}
        with patch.dict(NA_LOSSES, {key: self.fail for key in NA_LOSSES}):
            off, off_grad = run()
        self.assertTrue(torch.equal(before, off) and torch.equal(grad, off_grad))

        expected = before.detach()
        for key, compute in NA_LOSSES.items():
            with self.subTest(term=key):
                cfg.loss[f"na_{key}"].weight = 0.2
                value, gradients = run()
                cfg.loss[f"na_{key}"].weight = 0.0
                extra = 0.2 * compute(self.output, self.batch).mean().detach()
                self.assertGreater(extra, 0)
                torch.testing.assert_close(value, before + extra)
                self.assertTrue(gradients.isfinite().all())
                self.assertGreater((gradients - grad).norm(), 0)
                expected = expected + extra
        for key in NA_LOSSES:
            cfg.loss[f"na_{key}"].weight = 0.2
        torch.testing.assert_close(run()[0], expected)

    def test_paired_comparison(self):
        import pandas as pd
        from script_utils.prona_step2_ab.compare_ae_angle import paired_deltas

        control = pd.DataFrame(
            dict(
                id=["a", "b", "c"],
                source_pdb_id=["1", "1", "2"],
                category=["dna", "dna", "protein"],
                pair_digest=["aa", "bb", "cc"],
                angle_n=[1, 2, 0],
                angle_excluded=0,
                height_n=[1, 2, 0],
                angle_bias_deg=[1, 5, None],
                angle_mae_deg=[1, 5, None],
                o5_height_mae_A=0,
                p_o5_mae_A=0,
                o5_c5_mae_A=0,
            )
        )
        experiment = control.iloc[::-1].copy()
        experiment["angle_mae_deg"] -= 1
        stats = paired_deltas(control, experiment)
        self.assertEqual(stats.loc["angle_mae_deg", "delta"], -1)
        self.assertEqual(stats.loc["angle_mae_deg", "high"], -1)
        experiment.loc[0, "pair_digest"] = "different"
        with self.assertRaises(ValueError):
            paired_deltas(control, experiment)
