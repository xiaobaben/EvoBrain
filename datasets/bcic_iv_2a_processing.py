"""Prepare BCI Competition IV dataset 2a from the MATLAB sessions."""

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, lfilter, resample


def records(root):
    b, a = butter(5, [0.3, 50], btype="band", fs=250)
    for subject in range(1, 10):
        split = "train" if subject <= 5 else "val" if subject <= 7 else "test"
        for session in ("E", "T"):
            runs = loadmat(root / f"A{subject:02d}{session}.mat")["data"][0]
            for item in runs[3:]:
                run = item[0, 0]
                eeg = run["X"][:, :22]
                starts = run["trial"].ravel()
                ends = np.append(starts[1:], len(eeg))
                for start, end, label in zip(starts, ends, run["y"].ravel(), strict=True):
                    trial = eeg[start:end].T
                    trial = trial - np.mean(trial, axis=0, keepdims=True)
                    trial = lfilter(b, a, trial, axis=-1)[:, 500:1500]
                    sample = resample(trial, 800, axis=-1).reshape(22, 4, 200)
                    yield split, sample, int(label) - 1


if __name__ == "__main__":
    if __package__:
        from .processing import prepare
    else:
        from processing import prepare

    prepare("BCIC-IV-2a", records, (22, 4, 200), 4)
