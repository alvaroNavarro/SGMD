import os


DEFAULT_PHASE_SCHEDULE = [
    {"phase": 1, "name": "fusion", "start_epoch": 0, "end_epoch": 30},
    {"phase": 2, "name": "refinement", "start_epoch": 30, "end_epoch": 60},
    {"phase": 3, "name": "segmentation_joint", "start_epoch": 60, "end_epoch": 65},
    {"phase": 4, "name": "descriptor", "start_epoch": 65, "end_epoch": 80},
    {"phase": 5, "name": "full_joint", "start_epoch": 80, "end_epoch": 115},
]


def phase_directory_name(phase_info):
    phase = int(phase_info["phase"])
    name = str(phase_info.get("name", "phase")).strip().lower()
    safe_name = "".join(
        char if char.isalnum() else "_" for char in name
    ).strip("_")
    return "phase_{:02d}_{}".format(phase, safe_name or "phase")


def infer_run_path_from_checkpoint(checkpoint_path):
    checkpoint_path = os.path.abspath(checkpoint_path)
    checkpoint_dir = os.path.dirname(checkpoint_path)
    phase_dir = os.path.dirname(checkpoint_dir)
    phases_dir = os.path.dirname(phase_dir)

    if os.path.basename(phases_dir).lower() == "phases":
        return os.path.dirname(phases_dir)

    # Legacy layout: <run>/checkpoint/<checkpoint>.pth
    return phase_dir


def validate_phase_schedule(schedule, n_epochs):
    if not schedule:
        raise ValueError("phase_schedule must contain at least one phase")

    expected_start = 0
    seen = set()
    normalized = []

    for item in schedule:
        phase = int(item["phase"])
        start = int(item["start_epoch"])
        end = int(item["end_epoch"])
        name = str(item.get("name", "phase_{}".format(phase)))

        if phase in seen:
            raise ValueError("Duplicate phase id: {}".format(phase))
        if start != expected_start:
            raise ValueError(
                "Phase {} must start at epoch {}, got {}".format(
                    phase, expected_start, start
                )
            )
        if end <= start:
            raise ValueError("Phase {} has an invalid epoch range".format(phase))

        normalized.append(
            {
                "phase": phase,
                "name": name,
                "start_epoch": start,
                "end_epoch": end,
            }
        )
        expected_start = end
        seen.add(phase)

    if expected_start != int(n_epochs):
        raise ValueError(
            "phase_schedule ends at epoch {}, but n_epochs is {}".format(
                expected_start, n_epochs
            )
        )

    return normalized


def phase_for_epoch(epoch, schedule):
    epoch = int(epoch)
    for item in schedule:
        if item["start_epoch"] <= epoch < item["end_epoch"]:
            return item
    raise ValueError("Epoch {} is outside the configured phase schedule".format(epoch))
