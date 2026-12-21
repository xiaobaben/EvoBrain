"""Write prepared records into one LMDB per dataset."""

import argparse
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import lmdb
import numpy as np


def prepare(name, records, shape, classes):
    parser = argparse.ArgumentParser(description=f"Prepare {name} for EvoBrain.")
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    target = args.data_dir / name
    if target.exists():
        parser.error(f"{target} already exists. Choose a fresh --data-dir.")
    target.parent.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "val": [], "test": []}
    label_shape = (20,) if name == "ISRUC" else ()
    # Build outside the final path so an interrupted run never looks complete.
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / name
        size_gib = 32 if name == "ISRUC" else 8
        with lmdb.open(str(output), map_size=size_gib * 1024**3, sync=False) as db:
            for split, sample, label in records(args.raw_dir):
                key = f"{split}-{len(splits[split]):06d}"
                if sample.shape != shape or not np.isfinite(sample).all():
                    raise ValueError(f"Invalid {name} signal at {key}, shape {sample.shape}")
                y = np.asarray(label)
                if y.shape != label_shape or not np.isin(y, range(classes)).all():
                    raise ValueError(f"Invalid {name} label at {key}: {label}")
                pair = {"sample": sample, "label": label}
                with db.begin(write=True) as txn:
                    txn.put(key.encode(), pickle.dumps(pair, protocol=pickle.HIGHEST_PROTOCOL))
                splits[split].append(key)
            if not all(splits.values()):
                raise ValueError(f"Missing train, val or test records in {args.raw_dir}")
            with db.begin(write=True) as txn:
                txn.put(b"__keys__", pickle.dumps(splits))
            db.sync(True)
        output.rename(target)
    print(target, {split: len(keys) for split, keys in splits.items()})
