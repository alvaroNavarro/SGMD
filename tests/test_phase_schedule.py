import os

import pytest

from pc_processor.utils.phases import (
    DEFAULT_PHASE_SCHEDULE,
    infer_run_path_from_checkpoint,
    phase_directory_name,
    phase_for_epoch,
    validate_phase_schedule,
)


def test_reference_schedule_covers_all_five_phases():
    schedule = validate_phase_schedule(DEFAULT_PHASE_SCHEDULE, 115)
    assert phase_for_epoch(0, schedule)["phase"] == 1
    assert phase_for_epoch(30, schedule)["phase"] == 2
    assert phase_for_epoch(60, schedule)["phase"] == 3
    assert phase_for_epoch(65, schedule)["phase"] == 4
    assert phase_for_epoch(80, schedule)["phase"] == 5
    assert phase_for_epoch(114, schedule)["phase"] == 5


def test_schedule_must_end_at_n_epochs():
    with pytest.raises(ValueError):
        validate_phase_schedule(DEFAULT_PHASE_SCHEDULE, 75)


def test_phase_directory_names_are_stable():
    assert phase_directory_name(DEFAULT_PHASE_SCHEDULE[0]) == (
        "phase_01_fusion"
    )
    assert phase_directory_name(DEFAULT_PHASE_SCHEDULE[4]) == (
        "phase_05_full_joint"
    )


def test_run_path_is_inferred_from_phase_checkpoint(tmp_path):
    checkpoint = (
        tmp_path
        / "run"
        / "phases"
        / "phase_03_segmentation_joint"
        / "checkpoint"
        / "checkpoint_latest.pth"
    )
    assert infer_run_path_from_checkpoint(str(checkpoint)) == os.path.abspath(
        str(tmp_path / "run")
    )


def test_legacy_run_path_is_inferred_from_checkpoint(tmp_path):
    checkpoint = tmp_path / "legacy_run" / "checkpoint" / "checkpoint.pth"
    assert infer_run_path_from_checkpoint(str(checkpoint)) == os.path.abspath(
        str(tmp_path / "legacy_run")
    )
