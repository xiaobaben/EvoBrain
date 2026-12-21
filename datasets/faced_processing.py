"""Prepare FACED from the provider's Processed_data pickle files."""

import pickle

from scipy.signal import resample


LABELS = (0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8)


def records(root):
    for subject in range(123):
        split = "train" if subject < 80 else "val" if subject < 100 else "test"
        with (root / f"sub{subject:03d}.pkl").open("rb") as file:
            videos = pickle.load(file)
        eeg = resample(videos, 6000, axis=2).reshape(28, 32, 30, 200)
        for video, label in zip(eeg, LABELS, strict=True):
            for start in (0, 10, 20):
                yield split, video[:, start:start + 10], label


if __name__ == "__main__":
    if __package__:
        from .processing import prepare
    else:
        from processing import prepare

    prepare("FACED", records, (32, 10, 200), 9)
