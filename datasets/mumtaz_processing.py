"""Prepare the resting-state recordings from Mumtaz2016."""

import mne


CHANNELS = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz".split()


def recording_name(path):
    # Some archives prefix the second H S15 EO recording with its download ID.
    return " ".join(path.stem.removeprefix("6921959_").split())


def records(root):
    files = sorted(
        (p for p in root.glob("*.edf") if "TASK" not in p.name.upper()),
        key=recording_name,
    )
    healthy = [p for p in files if "MDD" not in p.name]
    mdd = [p for p in files if "MDD" in p.name]
    groups = {
        "train": healthy[:40] + mdd[:42],
        "val": healthy[40:48] + mdd[42:52],
        "test": healthy[48:] + mdd[52:],
    }
    for split, paths in groups.items():
        for path in paths:
            with mne.io.read_raw_edf(path, preload=True, verbose=False) as raw:
                raw.pick([f"EEG {ch}-LE" for ch in CHANNELS])
                raw.resample(200, verbose=False)
                raw.filter(0.3, 75, verbose=False)
                raw.notch_filter(50, verbose=False)
                eeg = raw.get_data(units="uV")
            for start in range(0, eeg.shape[1] - 999, 1000):
                sample = eeg[:, start:start + 1000].reshape(19, 5, 200)
                yield split, sample, int("MDD" in path.name)


if __name__ == "__main__":
    if __package__:
        from .processing import prepare
    else:
        from processing import prepare

    prepare("Mumtaz", records, (19, 5, 200), 2)
