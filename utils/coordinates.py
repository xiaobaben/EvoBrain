# Copyright (C) 2025 ETH Zurich, Switzerland.
# Authors: Berkay Döner, Thorir Mar Ingolfsson
# SPDX-License-Identifier: Apache-2.0
# Adapted from LUNA channel_embeddings.py for standard-montage coordinate lookup only.

import mne


def get_channel_locations(channel_names):
    info = mne.create_info(list(channel_names), sfreq=256, ch_types=["eeg"] * len(channel_names))
    info.set_montage(
        mne.channels.make_standard_montage("standard_1005"),
        match_case=False,
        match_alias={"cb1": "POO7", "cb2": "POO8"},
    )
    positions = info.get_montage().get_positions()["ch_pos"]
    return [positions[name] for name in channel_names]
