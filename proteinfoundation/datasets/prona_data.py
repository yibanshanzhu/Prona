"""Load fixed ProNA splits and precomputed Training clusters."""

from torch_geometric.loader import DataLoader

from proteinfoundation.datasets.pdb_data import PDBDataSplitter, PDBLightningDataModule
from proteinfoundation.utils.dense_padding_data_loader import DensePaddingDataLoader


class ProNASplitter(PDBDataSplitter):
    def split_data(self, df_data, file_identifier):
        if not {"id", "pdb", "split", "cluster_id"}.issubset(df_data.columns):
            raise ValueError("ProNA CSV requires id, pdb, split and cluster_id")
        if not df_data["split"].isin(self.splits).all():
            raise ValueError("Invalid ProNA split label")
        if df_data["id"].isna().any() or df_data["id"].duplicated().any():
            raise ValueError("Missing or duplicate ProNA sample ID")
        if not df_data["id"].equals(df_data["pdb"]):
            raise ValueError("ProNA id and pdb must match the PT filename")

        self.dfs_splits = {
            name: df_data.loc[df_data["split"] == name].copy()
            for name in self.splits
        }
        train = self.dfs_splits["train"]
        if train.empty or self.dfs_splits["val"].empty:
            raise ValueError("ProNA requires Training and Validation records")
        if train["cluster_id"].isna().any() or train["cluster_id"].eq("").any():
            raise ValueError("Training records need cluster_id")
        self.clusterid_to_seqid_mappings = {
            "train": train.groupby("cluster_id", sort=False)["id"].agg(list).to_dict()
        }
        return self.dfs_splits, self.clusterid_to_seqid_mappings


class ProNADataModule(PDBLightningDataModule):
    def _full_dataloader(self, dataset):
        loader = DensePaddingDataLoader if self.batch_padding else DataLoader
        return loader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
        )

    def val_dataloader(self):
        if self.val_ds is None:
            self.val_ds = self.val_dataset()
        return self._full_dataloader(self.val_ds)

    def test_dataloader(self):
        if self.test_ds is None:
            self.test_ds = self.test_dataset()
        return self._full_dataloader(self.test_ds)
