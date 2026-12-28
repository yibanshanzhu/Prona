"""Calibrate NA geometry weights on 16 NA and 16 complex samples without optimizer steps."""
import argparse
import math
from pathlib import Path

import hydra
import lightning as L
import pandas as pd
import torch

from proteinfoundation.partial_autoencoder.autoencoder import AutoEncoder
from proteinfoundation.partial_autoencoder.losses import NA_LOSSES
from proteinfoundation.utils.dense_padding_data_loader import DensePaddingDataLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss", nargs="+", choices=NA_LOSSES, default=list(NA_LOSSES)[:1])
    names = parser.parse_args().loss
    with hydra.initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = hydra.compose(config_name="training_ae_geometry")
    dm = hydra.utils.instantiate(cfg.dataset.datamodule)
    data = Path(cfg.dataset.datamodule.data_dir)
    table = pd.read_csv(data / "prona_step23.csv", usecols=["split", "id", "data_source"])
    train = table.loc[table.split == "train"]
    model = AutoEncoder(cfg).eval().requires_grad_(False)
    ckpt = torch.load(cfg.pretrain_ckpt_path, map_location="cpu", weights_only=False)
    if ckpt["global_step"] != 255960:
        raise ValueError("Expected Step3 B EMA at step 255960")
    model.load_state_dict(ckpt["state_dict"])
    del ckpt
    model.decoder.struct_linear.requires_grad_(True)
    params = list(model.decoder.struct_linear.parameters())

    def grad_norm(loss, retain_graph=False):
        gradients = torch.autograd.grad(loss.mean(), params, retain_graph=retain_graph)
        return torch.stack([g.norm() for g in gradients]).norm().item()

    L.seed_everything(cfg.seed)
    ratios = []
    for source in ("na", "complex"):
        rows = train.loc[train.data_source == source].sample(frac=1, random_state=cfg.seed)
        group = []
        for sample_id in rows.id:
            graph = torch.load(
                data / "processed" / f"{sample_id}.pt", map_location="cpu", weights_only=False
            )
            batch = next(iter(DensePaddingDataLoader([dm.transform(graph)], batch_size=1)))
            x, y = model.predict_step(batch, 0)
            norms = {key: grad_norm(NA_LOSSES[key](y, x), retain_graph=True) for key in names}
            l2 = grad_norm(model.compute_struct_rec_loss(y, x)["struct_l2"])
            if not all(math.isfinite(value) for value in (l2, *norms.values())):
                raise ValueError(f"Nonfinite gradient for {sample_id}")
            if l2 == 0 or not all(norms.values()):
                continue
            group.append({key: value / l2 for key, value in norms.items()})
            print(source, sample_id, l2, norms, flush=True)
            if len(group) == 16:
                break
        if len(group) != 16:
            raise RuntimeError(f"Too few valid {source} samples")
        ratios.extend(group)
    ratios = pd.DataFrame(ratios)
    for key in names:
        weight = 0.1 / ratios[key].median()
        print(f"loss.na_{key}.weight={weight:.6g}")
        for source, group in zip(("na", "complex"), (ratios[key][:16], ratios[key][16:])):
            print(source, "median weighted gradient ratio", weight * group.median())


if __name__ == "__main__":
    main()
