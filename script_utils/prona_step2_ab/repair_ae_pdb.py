"""Restore PT residue identities in legacy eval_ae_640 PDBs, without changing XYZ."""
import argparse
import csv
from pathlib import Path


def repair(lines, residue_ids, present):
    # Reproduce only the old writer's labels to verify the correspondence.
    # A missing residue cannot safely be assigned by ordinal position.
    groups, numbers, names = [], [], set()
    for line in lines:
        if not line.startswith("ATOM  "):
            continue
        # A negative five-character resseq shifted the downstream columns.
        number = int(line[22:27])
        if line[26] != " ":
            if not (line[22] == "-" and line[23:27].isdigit()):
                raise ValueError("Unexpected insertion code")
            line = line[:22] + "   0" + line[27:]
        if (not groups or numbers[-1] != number or
                groups[-1][0][17:22] != line[17:22] or line[12:16] in names):
            numbers.append(number)
            groups.append([])
            names = set()
        names.add(line[12:16])
        groups[-1].append(line)
    expected = []
    offset, last = 0, None
    for i, rid in enumerate(residue_ids):
        number = int(rid.split(":")[2])
        if last is not None and number - last >= 128:
            offset = number + 1
        last = number
        if present[i]:
            expected.append((number + 1 - offset, rid))

    # Missing atoms can hide entire residues. Accept only unique order-preserving
    # alignments: earliest and latest possible matches must coincide.
    def match(candidates, observed):
        it = iter(candidates)
        return [next((rid for n, rid in it if n == old), None) for old in observed]

    ids = match(expected, numbers)
    if not ids or None in ids or ids != match(reversed(expected), reversed(numbers))[::-1]:
        raise ValueError("Ambiguous legacy residue mapping")
    return render(groups, ids)


def render(groups, residue_ids):
    """Keep the predicted residue names and all coordinate columns unchanged."""
    if not groups or len(groups) != len(residue_ids):
        raise ValueError("Invalid residue count")
    output = ["MODEL     1"]
    seen = set()
    chains = set()
    previous = None
    serial = 1
    for atoms, rid in zip(groups, residue_ids):
        chain, _, number, insertion = rid.split(":")
        key = chain, int(number)
        if len(chain) != 1 or insertion or not -999 <= key[1] <= 9999 or key in seen:
            raise ValueError(f"Invalid residue ID {rid}")
        seen.add(key)
        if previous != chain:
            if chain in chains:
                raise ValueError(f"Discontinuous chain {chain}")
            chains.add(chain)
            if previous is not None:
                output.append(f"TER   {serial:5d}      {output[-1][17:27]}")
                serial += 1
            previous = chain
        for line in atoms:
            output.append(f"ATOM  {serial:5d}{line[11:21]}{chain}{key[1]:4d}{line[26:]}")
            serial += 1
    output.extend([f"TER   {serial:5d}      {output[-1][17:27]}", "ENDMDL", "END"])
    return "\n".join(output) + "\n", len(chains)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("/mnt/nas2/dangqi/prona_chain_clusters/prona_step23"))
    args = parser.parse_args()
    with (args.data / "prona_step23.csv").open() as f:
        val = {r["id"]: r for r in csv.DictReader(f) if r["split"] == "val"}
    with (args.source / "samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    if len(samples) != len(val) or set(val) != {r["id"] for r in samples} or len(val) != 639:
        raise ValueError("Wrong validation IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "audit.csv").open("w") as f:
        audit = csv.writer(f)
        audit.writerow(["category", "pdb_name", "n_chains", "error"])
        for row in samples:
            key, cat = row["id"], row["category"]
            if cat != val[key]["category"]:
                raise ValueError(key)
            graph = torch.load(args.data / "processed" / (key + ".pt"), map_location="cpu", weights_only=False)
            if graph.id != key or len(graph.residue_id) != int(row["n_all"]):
                raise ValueError(key)
            name = key + "_0_0.pdb"
            rel = Path("pdb") / cat / name
            try:
                pdb, count = repair((args.source / rel).read_text().splitlines(), graph.residue_id,
                                    graph.coord_mask.any(dim=-1).tolist())
            except ValueError as exc:
                audit.writerow([cat, name, "", str(exc)])
                continue
            dest = args.out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(pdb)
            complete = len({l[21:27] for l in pdb.splitlines() if l.startswith("ATOM  ")})
            error = "" if complete == len(graph.residue_id) and count == int(val[key]["n_chains"]) else (
                f"Observed {complete}/{len(graph.residue_id)} residues, {count}/{val[key]['n_chains']} chains")
            audit.writerow([cat, name, count, error])


if __name__ == "__main__":
    main()
