"""Prepare ISRUC Subgroup I from EDF recordings or existing sequence pairs."""

import os
import shutil
from tempfile import TemporaryDirectory

import numpy as np


def subject_split(subject):
    return "train" if subject <= 80 else "val" if subject <= 90 else "test"


def isruc_splits(root):
    splits = {"train": [], "val": [], "test": []}
    for i in range(1, 101):
        subject = f"ISRUC-group1-{i}"
        seq = root / "seq" / subject
        labels = root / "labels" / subject
        names = [name for name in os.listdir(seq) if name.endswith(".npy")]
        if set(names) != {p.name for p in labels.glob("*.npy")}:
            raise ValueError(f"Unpaired ISRUC files for {subject}")
        split = subject_split(i)
        splits[split].extend((seq / name, labels / name) for name in names)
    return splits


def read_eeg(folder, subject):
    import mne

    edf = folder / f"{subject}.edf"
    # MNE checks the filename extension. Keep the original .rec file untouched.
    with TemporaryDirectory() as tmp:
        if not edf.is_file():
            edf = shutil.copyfile(folder / f"{subject}.rec", os.path.join(tmp, "record.edf"))
        with mne.io.read_raw_edf(edf, preload=False, verbose=False) as raw:
            if raw.info["sfreq"] != 200:
                raise ValueError(f"Expected 200 Hz for ISRUC subject {subject}")
            # The reference preprocessing selects channels by position, including subjects 8 and 40.
            raw.pick(raw.ch_names[2:8]).load_data(verbose=False)
            raw.filter(0.3, 35, fir_design="firwin", verbose=False)
            raw.notch_filter(50, verbose=False)
            return raw.get_data(units="uV")


def records(root):
    if (root / "seq").is_dir():
        for split, pairs in isruc_splits(root).items():
            for signal, labels in pairs:
                yield split, np.load(signal), np.load(labels)
        return

    stages = {"0": 0, "1": 1, "2": 2, "3": 3, "5": 4}
    for subject in range(1, 101):
        folder = root / str(subject)
        eeg = read_eeg(folder, subject)
        scores = (folder / f"{subject}_1.txt").read_text(encoding="utf-8-sig").split()
        labels = np.array([stages[s] for s in scores], dtype=np.int64)
        # One sequence is 20 consecutive 30-second epochs.
        count = eeg.shape[1] // 120000
        if count != len(labels) // 20:
            raise ValueError(f"Signal and label sequence counts differ for subject {subject}")
        for i in range(count):
            x = eeg[:, i * 120000:(i + 1) * 120000].reshape(6, 20, 6000)
            yield subject_split(subject), x.transpose(1, 0, 2), labels[i * 20:(i + 1) * 20]


if __name__ == "__main__":
    if __package__:
        from .processing import prepare
    else:
        from processing import prepare

    prepare("ISRUC", records, (20, 6, 6000), 5)
