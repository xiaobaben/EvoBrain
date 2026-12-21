"""Read the six prepared datasets without changing their sample order or scale."""

import pickle
from pathlib import Path

import lmdb
import numpy as np
from torch.utils.data import DataLoader, Dataset

from datasets.isruc_processing import isruc_splits
from utils.util import channel_info, to_tensor


def channel_locations(name, batch_size):
    from utils.coordinates import get_channel_locations

    locations = np.stack(get_channel_locations(channel_info[name]))
    return to_tensor(locations).repeat(batch_size, 1, 1)


class PreparedDataset(Dataset):
    def __init__(self, name, backbone, keys, db):
        self.name = name
        self.backbone = backbone
        self.keys = keys
        self.db = db

    def __len__(self):
        return len(self.keys)

    def read(self, index):
        key = self.keys[index]
        if self.db is None:
            return np.load(key[0]), np.load(key[1])
        with self.db.begin() as txn:
            pair = pickle.loads(txn.get(key.encode()))
        sample = pair["sample"]
        if self.name != "ISRUC":
            sample = sample / 100
        return sample, pair["label"]

    def __getitem__(self, index):
        sample, label = self.read(index)
        # Replay reads the full FACED record before CSBrain's region selection.
        if self.name == "FACED" and self.backbone == "csbrain":
            sample = sample[:30, :, :]
        return sample, label

    def collate(self, batch):
        x, y = zip(*batch)
        values = to_tensor(np.array(x)), to_tensor(np.array(y)).long()
        if self.backbone == "deeperbrain":
            return (*values, channel_locations(self.name, len(batch)))
        return values


def make_loaders(params):
    name = params.dataset
    root = Path(params.data_dir) / name
    db = None
    if name == "ISRUC" and not (root / "data.mdb").is_file():
        splits = isruc_splits(root)
    else:
        # All splits and replay share one read-only LMDB handle per task.
        db = lmdb.open(str(root), readonly=True, lock=False, readahead=True, meminit=False)
        with db.begin() as txn:
            splits = pickle.loads(txn.get(b"__keys__"))
        train, val, test = (set(splits[k]) for k in ("train", "val", "test"))
        if train & val or train & test or val & test:
            raise ValueError(f"Overlapping split keys in {name}")

    loaders = {}
    for split in ("train", "val", "test"):
        dataset = PreparedDataset(name, params.foundation_model, splits[split], db)
        train = split == "train"
        loaders[split] = DataLoader(
            dataset,
            batch_size=1 if name == "ISRUC" and not train else params.batch_size,
            collate_fn=dataset.collate,
            shuffle=train or name == "Mumtaz",
            drop_last=train,
        )
    return loaders
