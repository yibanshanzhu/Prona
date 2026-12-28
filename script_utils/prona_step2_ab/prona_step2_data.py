"""Cluster sampling with configurable protein, nucleic-acid and complex ratios."""
import math
import random
from collections.abc import Sequence
from fractions import Fraction
from itertools import islice

from torch.utils.data import DistributedSampler

from proteinfoundation.datasets.prona_data import ProNADataModule
from proteinfoundation.utils.dense_padding_data_loader import DensePaddingDataLoader


QUOTAS = {
    "A": {"protein": 54397, "na": 6300, "complex": 7557},
    "B": {"protein": 40952, "na": 13651, "complex": 13651},
}
SOURCES = ("protein", "na", "complex")
EPOCH_SIZE = sum(QUOTAS["A"].values())


def resolve_quotas(arm=None, ratios=None):
    """Keep the original epoch length and distribute rounding by largest remainder."""
    if ratios is None:
        if arm not in QUOTAS:
            raise ValueError("Specify ratios=[protein,na,complex] or arm=A/B")
        return QUOTAS[arm].copy()
    if arm is not None:
        raise ValueError("Specify either ratios or arm, not both")
    if not isinstance(ratios, Sequence) or len(ratios) != 3 or any(
        type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in ratios
    ):
        raise ValueError("ratios must contain three finite nonnegative numbers [protein,na,complex]")
    weights = [Fraction(str(x)) for x in ratios]
    total = sum(weights)
    if not total:
        raise ValueError("At least one sampling ratio must be positive")
    exact = [EPOCH_SIZE * w / total for w in weights]
    counts = [int(x) for x in exact]
    order = sorted(range(3), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in order[:EPOCH_SIZE - sum(counts)]:
        counts[i] += 1
    return dict(zip(SOURCES, counts))


class QuotaSampler(DistributedSampler):
    def __init__(self, dataset, train, arm=None, seed=42, ratios=None, **kwargs):
        super().__init__(dataset, seed=seed, **kwargs)
        self.quotas = resolve_quotas(arm, ratios)
        self.pools = {source: [] for source in self.quotas}
        for (source, _), members in train.groupby(["data_source", "cluster_id"]).indices.items():
            self.pools[source].append(members)
        for source, quota in self.quotas.items():
            if quota and not self.pools[source]:
                raise ValueError(f"No training clusters for {source} (quota={quota})")
        self.num_samples = math.ceil(sum(self.quotas.values()) / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def _cycles(self, source, cycle):
        while True:
            order = self.pools[source].copy()
            random.Random(f"{self.seed}:{source}:order:{cycle}").shuffle(order)
            rng = random.Random(f"{self.seed}:{source}:member:{cycle}")
            yield from (int(rng.choice(members)) for members in order)
            cycle += 1

    def __iter__(self):
        draws = []
        for source, quota in self.quotas.items():
            if not quota:
                continue
            cycle, offset = divmod(self.epoch * quota, len(self.pools[source]))
            draws.extend(islice(self._cycles(source, cycle), offset, offset + quota))
        random.Random(f"{self.seed}:merge:{self.epoch}").shuffle(draws)
        padding = self.total_size - len(draws)
        if self.rank == 0:
            print(f"Step2 epoch={self.epoch} quotas={self.quotas} padding={padding} per_rank={self.num_samples}", flush=True)
        draws.extend(draws[:padding])
        return iter(draws[self.rank::self.num_replicas])


class Step2DataModule(ProNADataModule):
    def __init__(self, arm=None, ratios=None, **kwargs):
        super().__init__(**kwargs)
        self.arm = arm
        self.ratios = ratios

    def train_dataloader(self):
        sampler = QuotaSampler(self.train_ds, self.dfs_splits["train"], self.arm, ratios=self.ratios)
        return DensePaddingDataLoader(
            self.train_ds, batch_size=self.batch_size, sampler=sampler,
            num_workers=self.num_workers, pin_memory=self.pin_memory, drop_last=True,
        )
