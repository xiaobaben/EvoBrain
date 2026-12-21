def get_faced_regions():
    FACED_brain_regions = [
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        4,
        4,
        4,
        2,
        2,
        4,
        4,
        4,
        4,
        1,
        1,
        1,
        1,
        1,
        3,
        3,
        3,
        3,
        3,
    ]
    FACED_electrode_labels = [
        "Fp1",
        "Fp2",
        "Fz",
        "F3",
        "F4",
        "F7",
        "F8",
        "FC1",
        "FC2",
        "FC5",
        "FC6",
        "Cz",
        "C3",
        "C4",
        "T7",
        "T8",
        "CP1",
        "CP2",
        "CP5",
        "CP6",
        "Pz",
        "P3",
        "P4",
        "P7",
        "P8",
        "PO3",
        "PO4",
        "Oz",
        "O1",
        "O2",
    ]
    FACED_topology = {
        0: ["Fp1", "FC5", "FC1", "F7", "F3", "Fz", "F4", "F8", "FC2", "FC6", "Fp2"],
        4: ["CP5", "CP1", "C3", "Cz", "C4", "CP2", "CP6"],
        1: ["P7", "P3", "Pz", "P4", "P8"],
        2: ["T7", "T8"],
        3: ["PO3", "O1", "Oz", "O2", "PO4"],
    }
    FACED_region_groups = {}
    for (i, region) in enumerate(FACED_brain_regions):
        if region not in FACED_region_groups:
            FACED_region_groups[region] = []
        FACED_region_groups[region].append((i, FACED_electrode_labels[i]))
    FACED_sorted_indices = []
    for region in sorted(FACED_region_groups.keys()):
        region_electrodes = FACED_region_groups[region]
        sorted_electrodes = sorted(
            region_electrodes, key=lambda x: FACED_topology[region].index(x[1])
        )
        FACED_sorted_indices.extend([e[0] for e in sorted_electrodes])
    return (FACED_brain_regions, FACED_sorted_indices)


def get_isruc_regions():
    brain_regions = [0, 4, 3, 0, 4, 3]
    electrode_labels = ["F3", "C3", "O1", "F4", "C4", "O2"]
    topology = {0: ["F3", "F4"], 4: ["C3", "C4"], 3: ["O1", "O2"]}
    region_groups = {}
    for (i, region) in enumerate(brain_regions):
        if region not in region_groups:
            region_groups[region] = []
        region_groups[region].append((i, electrode_labels[i]))
    sorted_indices = []
    for region in sorted(region_groups.keys()):
        region_electrodes = region_groups[region]
        sorted_electrodes = sorted(region_electrodes, key=lambda x: topology[region].index(x[1]))
        sorted_indices.extend([e[0] for e in sorted_electrodes])
    return (brain_regions, sorted_indices)


def get_physionet_regions():
    selected_channels = [
        "FC5",
        "FC3",
        "FC1",
        "FCZ",
        "FC2",
        "FC4",
        "FC6",
        "C5",
        "C3",
        "C1",
        "CZ",
        "C2",
        "C4",
        "C6",
        "CP5",
        "CP3",
        "CP1",
        "CPZ",
        "CP2",
        "CP4",
        "CP6",
        "FP1",
        "FPZ",
        "FP2",
        "AF7",
        "AF3",
        "AFZ",
        "AF4",
        "AF8",
        "F7",
        "F5",
        "F3",
        "F1",
        "FZ",
        "F2",
        "F4",
        "F6",
        "F8",
        "FT7",
        "FT8",
        "T7",
        "T8",
        "T9",
        "T10",
        "TP7",
        "TP8",
        "P7",
        "P5",
        "P3",
        "P1",
        "PZ",
        "P2",
        "P4",
        "P6",
        "P8",
        "PO7",
        "PO3",
        "POZ",
        "PO4",
        "PO8",
        "O1",
        "OZ",
        "O2",
        "IZ",
    ]
    brain_regions = [
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
    ]
    topology = {
        0: [
            "AF7",
            "AF3",
            "AFZ",
            "AF4",
            "AF8",
            "FP1",
            "FPZ",
            "FP2",
            "F7",
            "F5",
            "F3",
            "F1",
            "FZ",
            "F2",
            "F4",
            "F6",
            "F8",
            "FC5",
            "FC3",
            "FC1",
            "FCZ",
            "FC2",
            "FC4",
            "FC6",
        ],
        4: [
            "C5",
            "C3",
            "C1",
            "CZ",
            "C2",
            "C4",
            "C6",
            "CP5",
            "CP3",
            "CP1",
            "CPZ",
            "CP2",
            "CP4",
            "CP6",
        ],
        2: ["FT7", "FT8", "T7", "T8", "T9", "T10", "TP7", "TP8"],
        1: ["P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8"],
        3: ["PO7", "PO3", "POZ", "PO4", "PO8", "O1", "OZ", "O2", "IZ"],
    }
    region_groups = {}
    for (i, region) in enumerate(brain_regions):
        if region not in region_groups:
            region_groups[region] = []
        region_groups[region].append((i, selected_channels[i]))
    sorted_indices = []
    for region in sorted(region_groups.keys()):
        region_electrodes = region_groups[region]
        sorted_electrodes = sorted(region_electrodes, key=lambda x: topology[region].index(x[1]))
        sorted_indices.extend([e[0] for e in sorted_electrodes])
    return (brain_regions, sorted_indices)


def get_bcic2000_3_regions():
    brain_regions = [
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        2,
        4,
        4,
        4,
        2,
        2,
        4,
        4,
        4,
        4,
        2,
        1,
        1,
        1,
        1,
        1,
        3,
        3,
        3,
        3,
        3,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        4,
        4,
        4,
        4,
        2,
        4,
        4,
        4,
        2,
        1,
        1,
        1,
        1,
        3,
        3,
        3,
        3,
        3,
    ]
    electrode_labels = [
        "Fp1",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "FC5",
        "FC1",
        "FC2",
        "FC6",
        "T7",
        "C3",
        "Cz",
        "C4",
        "T8",
        "TP9",
        "CP5",
        "CP1",
        "CP2",
        "CP6",
        "TP10",
        "P7",
        "P3",
        "Pz",
        "P4",
        "P8",
        "PO9",
        "O1",
        "Oz",
        "O2",
        "PO10",
        "AF7",
        "AF3",
        "AF4",
        "AF8",
        "F5",
        "F1",
        "F2",
        "F6",
        "FT9",
        "FT7",
        "FC3",
        "FC4",
        "FT8",
        "FT10",
        "C5",
        "C1",
        "C2",
        "C6",
        "TP7",
        "CP3",
        "CPz",
        "CP4",
        "TP8",
        "P5",
        "P1",
        "P2",
        "P6",
        "PO7",
        "PO3",
        "POz",
        "PO4",
        "PO8",
    ]
    topology = {
        0: [
            "FT9",
            "FT7",
            "Fp1",
            "AF7",
            "AF3",
            "F7",
            "F5",
            "F3",
            "FC5",
            "FC3",
            "FC1",
            "F1",
            "Fz",
            "F2",
            "FC2",
            "FC4",
            "FC6",
            "F4",
            "F6",
            "F8",
            "AF4",
            "AF8",
            "Fp2",
            "FT8",
            "FT10",
        ],
        4: [
            "C5",
            "C3",
            "C1",
            "CP5",
            "CP3",
            "CP1",
            "Cz",
            "CPz",
            "CP2",
            "CP4",
            "CP6",
            "C2",
            "C4",
            "C6",
        ],
        1: ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8"],
        2: ["TP9", "TP7", "T7", "T8", "TP8", "TP10"],
        3: ["PO9", "PO7", "PO3", "O1", "Oz", "POz", "O2", "PO4", "PO8", "PO10"],
    }
    region_groups = {}
    for (i, region) in enumerate(brain_regions):
        if region not in region_groups:
            region_groups[region] = []
        region_groups[region].append((i, electrode_labels[i]))
    sorted_indices = []
    for region in sorted(region_groups.keys()):
        region_electrodes = region_groups[region]
        sorted_electrodes = sorted(region_electrodes, key=lambda x: topology[region].index(x[1]))
        sorted_indices.extend([e[0] for e in sorted_electrodes])
    return (brain_regions, sorted_indices)


def get_mumtaz_regions():
    electrode_labels = [
        "Fp1",
        "Fp2",
        "F3",
        "F4",
        "C3",
        "C4",
        "P3",
        "P4",
        "O1",
        "O2",
        "F7",
        "F8",
        "T3",
        "T4",
        "T5",
        "T6",
        "Fz",
        "Cz",
        "Pz",
    ]
    brain_regions = [0, 0, 0, 0, 4, 4, 1, 1, 3, 3, 0, 0, 2, 2, 2, 2, 0, 4, 1]
    topology = {
        0: ["Fp1", "F7", "F3", "Fz", "F4", "F8", "Fp2"],
        1: ["P3", "Pz", "P4"],
        2: ["T5", "T3", "T4", "T6"],
        3: ["O1", "O2"],
        4: ["C3", "Cz", "C4"],
    }
    region_groups = {}
    for (i, region) in enumerate(brain_regions):
        if region not in region_groups:
            region_groups[region] = []
        region_groups[region].append((i, electrode_labels[i]))
    sorted_indices = []
    for region in sorted(region_groups.keys()):
        region_electrodes = region_groups[region]
        sorted_electrodes = sorted(region_electrodes, key=lambda x: topology[region].index(x[1]))
        sorted_indices.extend([e[0] for e in sorted_electrodes])
    return (brain_regions, sorted_indices)


def get_bciciv2a_regions():
    bci42a_brain_regions = [0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1, 1, 1]
    bci42a_electrode_labels = [
        "Fz",
        "FC3",
        "FC1",
        "FCZ",
        "FC2",
        "FC4",
        "C5",
        "C3",
        "C1",
        "CZ",
        "C2",
        "C4",
        "C6",
        "CP3",
        "CP1",
        "CPZ",
        "CP2",
        "CP4",
        "P1",
        "PZ",
        "P2",
        "POZ",
    ]
    bci42a_topology = {
        0: ["Fz"],
        4: [
            "FC3",
            "FC1",
            "FCZ",
            "FC2",
            "FC4",
            "C5",
            "C3",
            "C1",
            "CZ",
            "C2",
            "C4",
            "C6",
            "CP3",
            "CP1",
            "CPZ",
            "CP2",
            "CP4",
        ],
        1: ["P1", "PZ", "P2", "POZ"],
    }
    bci42a_region_groups = {}
    for (i, region) in enumerate(bci42a_brain_regions):
        if region not in bci42a_region_groups:
            bci42a_region_groups[region] = []
        bci42a_region_groups[region].append((i, bci42a_electrode_labels[i]))
    bci42a_sorted_indices = []
    for region in sorted(bci42a_region_groups.keys()):
        region_electrodes = bci42a_region_groups[region]
        sorted_electrodes = sorted(
            region_electrodes, key=lambda x: bci42a_topology[region].index(x[1])
        )
        bci42a_sorted_indices.extend([e[0] for e in sorted_electrodes])
    return (bci42a_brain_regions, bci42a_sorted_indices)


def get_regions(dataset):
    if dataset == "Mumtaz":
        return get_mumtaz_regions()
    if dataset == "BCIC-IV-2a":
        return get_bciciv2a_regions()
    if dataset == "ISRUC":
        return get_isruc_regions()
    if dataset == "FACED":
        return get_faced_regions()
    if dataset == "Physionet-MI":
        return get_physionet_regions()
    if dataset == "BCIC2020-3":
        return get_bcic2000_3_regions()
