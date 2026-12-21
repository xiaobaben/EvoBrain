"""Prepare the six motor imagery runs per subject from PhysioNet EEGMMIDB."""

import mne


CHANNELS = (
    "Fc5. Fc3. Fc1. Fcz. Fc2. Fc4. Fc6. C5.. C3.. C1.. Cz.. C2.. C4.. C6.. "
    "Cp5. Cp3. Cp1. Cpz. Cp2. Cp4. Cp6. Fp1. Fpz. Fp2. Af7. Af3. Afz. Af4. Af8. "
    "F7.. F5.. F3.. F1.. Fz.. F2.. F4.. F6.. F8.. Ft7. Ft8. T7.. T8.. T9.. T10. "
    "Tp7. Tp8. P7.. P5.. P3.. P1.. Pz.. P2.. P4.. P6.. P8.. Po7. Po3. Poz. Po4. "
    "Po8. O1.. Oz.. O2.. Iz.."
).split()


def records(root):
    for subject in range(1, 110):
        split = "train" if subject <= 70 else "val" if subject <= 89 else "test"
        name = f"S{subject:03d}"
        for run in (4, 6, 8, 10, 12, 14):
            path = root / name / f"{name}R{run:02d}.edf"
            with mne.io.read_raw_edf(path, preload=True, verbose=False) as raw:
                raw.pick(CHANNELS)
                if raw.info["bads"]:
                    raw.interpolate_bads(verbose=False)
                raw.set_eeg_reference("average", verbose=False)
                raw.filter(0.3, None, verbose=False)
                raw.notch_filter(60, verbose=False)
                raw.resample(200, verbose=False)
                events, ids = mne.events_from_annotations(raw, verbose=False)
                epochs = mne.Epochs(
                    raw, events, ids, tmin=0, tmax=4 - 1 / 200,
                    baseline=None, preload=True, verbose=False,
                )
                eeg = epochs.get_data(units="uV")
            # T1/T2 correspond to left/right fists or both fists/both feet.
            offset = 0 if run in (4, 8, 12) else 2
            labels = {ids["T1"]: offset, ids["T2"]: offset + 1}
            for sample, event in zip(eeg, epochs.events[:, 2], strict=True):
                if event in labels:
                    yield split, sample.reshape(64, 4, 200), labels[event]


if __name__ == "__main__":
    if __package__:
        from .processing import prepare
    else:
        from processing import prepare

    prepare("Physionet-MI", records, (64, 4, 200), 4)
