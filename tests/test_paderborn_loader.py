
from pathlib import Path

import pytest

from ml.preprocessing.paderborn_loader import load_paderborn_recording


PROJECT_ROOT = Path(__file__).resolve().parents[1]

K001_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
    / "K001"
    / "K001"
    / "N09_M07_F10_K001_1.mat"
)

KA04_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
    / "KA04"
    / "KA04"
    / "N15_M07_F04_KA04_1.mat"
)


@pytest.mark.parametrize(
    ("mat_file", "bearing_id", "measurement_id"),
    [
        (K001_FILE, "K001", 22),
        (KA04_FILE, "KA04", 50),
    ],
)
def test_load_recording_metadata(
    mat_file: Path,
    bearing_id: str,
    measurement_id: int,
) -> None:
    if not mat_file.is_file():
        pytest.skip(f"Dataset recording unavailable: {mat_file}")

    recording = load_paderborn_recording(mat_file)

    assert recording.metadata.bearing_id == bearing_id
    assert recording.metadata.filename == mat_file.name
    assert recording.metadata.measurement_id == measurement_id


@pytest.mark.parametrize("mat_file", [K001_FILE, KA04_FILE])
def test_recording_contains_expected_time_axes(
    mat_file: Path,
) -> None:
    if not mat_file.is_file():
        pytest.skip(f"Dataset recording unavailable: {mat_file}")

    recording = load_paderborn_recording(mat_file)

    assert len(recording.time_axes) == 3

    assert [axis.raster for axis in recording.time_axes] == [
        "Mech_4kHz",
        "HostService",
        "Temp_1Hz",
    ]


@pytest.mark.parametrize("mat_file", [K001_FILE, KA04_FILE])
def test_recording_contains_expected_channels(
    mat_file: Path,
) -> None:
    if not mat_file.is_file():
        pytest.skip(f"Dataset recording unavailable: {mat_file}")

    recording = load_paderborn_recording(mat_file)

    expected_mappings = {
        "force": 1,
        "phase_current_1": 2,
        "phase_current_2": 2,
        "speed": 1,
        "temp_2_bearing_module": 3,
        "torque": 1,
        "vibration_1": 2,
    }

    actual_mappings = {
        channel.name: channel.time_axis_index
        for channel in recording.channels
    }

    assert actual_mappings == expected_mappings


@pytest.mark.parametrize("mat_file", [K001_FILE, KA04_FILE])
def test_channel_samples_match_timestamps(
    mat_file: Path,
) -> None:
    if not mat_file.is_file():
        pytest.skip(f"Dataset recording unavailable: {mat_file}")

    recording = load_paderborn_recording(mat_file)

    for channel in recording.channels:
        assert channel.data.ndim == 1
        assert channel.timestamps.ndim == 1
        assert channel.data.size == channel.timestamps.size


def test_missing_mat_file_raises_error() -> None:
    missing_file = PROJECT_ROOT / "data" / "missing_recording.mat"

    with pytest.raises(FileNotFoundError):
        load_paderborn_recording(missing_file)
