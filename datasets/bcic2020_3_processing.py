"""Prepare BCI Competition 2020 Track 3 imagined speech."""

import h5py
import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat
from scipy.signal import resample


def trials(eeg, labels):
    samples = resample(eeg[:, :, -768:], 600, axis=2).reshape(-1, 64, 3, 200)
    return zip(samples, labels, strict=True)


def records(root):
    for split, folder, field in (
        ("train", "Training set", "epo_train"),
        ("val", "Validation set", "epo_validation"),
    ):
        for i in range(1, 16):
            epoch = loadmat(root / folder / f"Data_Sample{i:02d}.mat")[field][0, 0]
            eeg = epoch["x"].transpose(2, 1, 0)
            for sample, label in trials(eeg, epoch["y"].argmax(axis=0)):
                yield split, sample, int(label)

    # Rows 4-53 contain 50 trials. Each subject occupies a trial/label column pair.
    book = load_workbook(root / "Track3_Answer Sheet_Test.xlsx", read_only=True, data_only=True)
    rows = book.active.iter_rows(min_row=4, max_row=53, max_col=31, values_only=True)
    labels = np.array([row[2::2] for row in rows], dtype=np.int64).T - 1
    book.close()
    for i, answers in enumerate(labels, start=1):
        with h5py.File(root / "Test set" / f"Data_Sample{i:02d}.mat", "r") as file:
            eeg = file["epo_test/x"][:]
        for sample, label in trials(eeg, answers):
            yield "test", sample, int(label)


if __name__ == "__main__":
    if __package__:
        from .processing import prepare
    else:
        from processing import prepare

    prepare("BCIC2020-3", records, (64, 3, 200), 5)
