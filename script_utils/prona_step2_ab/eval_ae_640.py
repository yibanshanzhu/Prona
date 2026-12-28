"""Evaluate the fixed ProNA validation set. Run from ~/Prona in the proteina env."""
import argparse
import hashlib
import os
import random
from pathlib import Path

os.environ["proteina_restype_list"] = "[1,2,3]"
os.environ["DATA_PATH"] = "/mnt/nas2/dangqi/prona_chain_clusters"

import hydra
import lightning as L
import numpy as np
import pandas as pd
import torch

from openfold.np import residue_constants as rc
from proteinfoundation.partial_autoencoder.autoencoder import AutoEncoder
from proteinfoundation.partial_autoencoder.na_metrics import na_angle_metrics
from proteinfoundation.utils.coors_utils import nm_to_ang
from proteinfoundation.utils.pdb_utils import create_full_prot, to_pdb
from repair_ae_pdb import render

DATA = Path(os.environ["DATA_PATH"]) / "prona_step23"
STEP1 = Path("store/prona_pre2024_step1_ae_768/checkpoints/last.ckpt")
CATEGORIES = ("protein", "dna", "rna", "protein_dna", "protein_rna")


def validation():
    table = pd.read_csv(DATA / "prona_step23.csv", dtype=str,
                        usecols=["id", "pdb", "category", "split", "source_pdb_id", "n_chains"])
    val = table.loc[table.split == "val"].reset_index(drop=True)
    if (len(val) != 639 or val.id.eq("9z80_v_rna").any() or not val.id.is_unique or not val.id.equals(val.pdb)
            or val.category.value_counts().to_dict() != dict(dict.fromkeys(CATEGORIES, 128), rna=127)):
        raise ValueError("Expected 639 distinct validation IDs, 127 RNA and 128 per other category")
    with hydra.initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = hydra.compose(config_name="inference_ae", overrides=["+dataset=pdb/pdb_train_motif_aa"])
    dm = hydra.utils.instantiate(cfg.dataset.datamodule,
                                _target_="proteinfoundation.datasets.prona_data.ProNADataModule",
                                data_dir=str(DATA), dataselector=None, datasplitter=None,
                                batch_size=1, num_workers=2)
    dm.dfs_splits = {"val": val}
    return val, dm.val_dataloader()


def export_prediction(dest, meta, x, y):
    """Write by original PT chain and residue, independent of inter-chain numbering."""
    ids = x["residue_id"][0]
    keep = y["residue_mask"][0].bool()
    atoms = y["atom_mask"][0].bool() & keep[:, None]
    # First format in memory with one unique ordinal per residue. Missing
    # atoms must never shift subsequent coordinates onto another residue.
    prot = create_full_prot(nm_to_ang(y["coors_nm"][0]).cpu().numpy(),
                            atoms.cpu().numpy(), aatype=y["aatype_max"][0].cpu().numpy())
    groups = {}
    for line in to_pdb(prot).splitlines():
        if line.startswith("ATOM  "):
            groups.setdefault(int(line[22:26]) - 1, []).append(line)
    if not groups:
        raise ValueError(f"No predicted atoms for {meta.id}")
    pdb, count = render(list(groups.values()), [ids[i] for i in groups])
    name = meta.id + "_0_0.pdb"
    folder = dest / "pdb" / meta.category
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(pdb)
    error = ""
    n = int(keep.sum())
    if len(groups) != n or count != int(meta.n_chains):
        error = f"Observed {len(groups)}/{n} residues, {count}/{meta.n_chains} chains"
    return dict(category=meta.category, pdb_name=name, n_chains=count, error=error)


def paired_batches(val, loader):
    """Seed transforms and posterior sampling separately for each structure."""
    for i, sample_id in enumerate(val.id):
        seed = int.from_bytes(hashlib.sha256(f"5:{sample_id}".encode()).digest()[:4], "big")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        batch = loader.collate_fn([loader.dataset[i]])
        torch.manual_seed(seed + 1)
        yield batch


def pair_digest(x, y):
    digest = hashlib.sha256()
    for tensor in (x["residue_type"], x["coord_mask"], x["coords_nm"], y["residue_mask"], y["z_latent"]):
        digest.update(tensor.contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(ckpt, dest, paired_angle=False):
    L.seed_everything(5)
    val, loader = validation()
    model = AutoEncoder.load_from_checkpoint(str(ckpt), map_location="cpu").eval().cuda()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint: {ckpt.resolve()} | validation: {len(loader)}", flush=True)
    rows, audit = [], []
    batches = paired_batches(val, loader) if paired_angle else loader
    for i, batch in enumerate(batches):
        meta = val.iloc[i]
        batch = model.transfer_batch_to_device(batch, model.device, 0)
        x, y = model.predict_step(batch, i)
        ids = x["residue_type"]
        mask = y["residue_mask"].bool()
        row = dict(id=meta.id, category=meta.category, source_pdb_id=meta.source_pdb_id)
        if paired_angle:
            row["pair_digest"] = pair_digest(x, y)
            row.update(na_angle_metrics(y, x))
        # Input residue types define each side, even when the decoder misclassifies a residue.
        for key, keep in {
            "all": mask, "protein": mask & (ids >= rc.prot_from_idx) & (ids <= rc.prot_to_idx),
            "dna": mask & (ids >= rc.dna_from_idx) & (ids <= rc.dna_to_idx),
            "rna": mask & (ids >= rc.rna_from_idx) & (ids <= rc.rna_to_idx),
        }.items():
            if not keep.any():
                continue
            row["n_" + key] = int(keep.sum())
            row["kl_" + key] = model.compute_kl_penalty(
                y["mean"], y["log_scale"], keep, w=1.0)["kl_now_justlog"].item()
        if any("kl_" + k not in row for k in meta.category.split("_")):
            raise ValueError(f"Missing expected residue type in {meta.id}")
        row["rmsd_A"] = model.compute_struct_rec_loss(y, x)["rmsd_no_align_a37_ang_justlog"].item()
        row["seq_recovery"] = model.compute_seq_rec_loss(y, x)["seq_rec_rate_justlog"].item()
        rows.append(row)
        audit.append(export_prediction(dest, meta, x, y))
        if (i + 1) % 64 == 0 or i + 1 == len(val):
            print(f"{i+1}/{len(val)}", flush=True)
    pd.DataFrame(audit).to_csv(dest / "audit.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(dest / "samples.csv", index=False)
    summary = result.groupby("category", sort=False).agg(
        n=("id", "size"), kl_all=("kl_all", "mean"), kl_protein=("kl_protein", "mean"),
        kl_dna=("kl_dna", "mean"), kl_rna=("kl_rna", "mean"),
        rmsd_A=("rmsd_A", "mean"), seq_recovery=("seq_recovery", "mean"))
    if paired_angle:
        groups = result.groupby("category", sort=False)
        for key in ("angle_n", "angle_excluded", "height_n"):
            summary[key] = groups[key].sum()
        for key in ("angle_bias_deg", "angle_mae_deg", "p_o5_mae_A", "o5_c5_mae_A", "o5_height_mae_A"):
            summary[key] = groups[key].mean()
    summary.to_csv(dest / "summary.csv")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=STEP1)
    parser.add_argument("--out", type=Path, default=Path("inference/step2_epoch0"))
    parser.add_argument("--paired-angle", action="store_true", help="Fix per-ID inputs and report P–O5′–C5′ geometry")
    args = parser.parse_args()
    evaluate(args.ckpt, args.out, args.paired_angle)
