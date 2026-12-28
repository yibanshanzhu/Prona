"""Pair two --paired-angle samples.csv files. Report experimental minus control differences."""
import argparse

import numpy as np
import pandas as pd


def paired_deltas(control, experiment):
    a, b = [df.set_index("id", verify_integrity=True).sort_index() for df in (control, experiment)]
    keys = ["source_pdb_id", "category", "pair_digest", "angle_n", "angle_excluded", "height_n"]
    if a[keys[:3]].isna().any().any() or not a[keys].equals(b[keys]):
        raise ValueError("Mismatched IDs, sources, inputs, latent samples or site counts")
    cols = ["angle_mae_deg", "angle_bias_deg", "o5_height_mae_A", "p_o5_mae_A", "o5_c5_mae_A"]
    valid = a.angle_n > 0
    if (
        not valid.any()
        or not np.isfinite(a.loc[valid, cols]).all().all()
        or not np.isfinite(b.loc[valid, cols]).all().all()
    ):
        raise ValueError("Missing or non-finite geometry on valid structures")
    delta = b.loc[valid, cols] - a.loc[valid, cols]
    groups = delta.groupby(a.source_pdb_id)
    sums, counts = groups.sum().to_numpy(), groups.size().to_numpy()
    # Resample source PDBs together, retaining the per-structure mean.
    draws = np.random.default_rng(5).integers(len(counts), size=(4000, len(counts)))
    means = sums[draws].sum(1) / counts[draws].sum(1)[:, None]
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        dict(
            control=a.loc[valid, cols].mean(),
            experiment=b.loc[valid, cols].mean(),
            delta=delta.mean(),
            low=low,
            high=high,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("experiment")
    args = parser.parse_args()
    control, experiment = [
        pd.read_csv(path, dtype={"id": str, "source_pdb_id": str})
        for path in (args.control, args.experiment)
    ]
    if len(control) != 639 or "9z80_v_rna" in set(control.id):
        parser.error("Expected the current 639 validation structures")
    print(paired_deltas(control, experiment).round(6).to_string())
