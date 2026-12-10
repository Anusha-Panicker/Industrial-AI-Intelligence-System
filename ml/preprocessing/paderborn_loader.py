
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TimeAxis:
    """Timestamp information for one MATLAB time axis."""

    index: int
    raster: str
    timestamps: FloatArray


@dataclass(frozen=True)
class MeasurementChannel:
    """A measurement signal linked to its corresponding time axis."""

    name: str
    raster: str
    data: FloatArray
    time_axis_index: int
    timestamps: FloatArray


@dataclass(frozen=True)
class RecordingMetadata:
    """Metadata extracted from a Paderborn recording."""

    filename: str
    bearing_id: str
    matlab_variable: str
    measurement_id: int
    revision_major: int
    revision_minor: int
    date_time: str
    recording_length_seconds: float
    start_timestamp: float
    stop_timestamp: float


@dataclass(frozen=True)
class BearingRecording:
    """Complete, loaded representation of one bearing recording."""

    metadata: RecordingMetadata
    time_axes: tuple[TimeAxis, ...]
    channels: tuple[MeasurementChannel, ...]


def _extract_text(value: np.ndarray) -> str:
    """Convert a MATLAB character array into a Python string."""

    array = np.asarray(value)

    if array.size == 0:
        return ""

    item = array.squeeze().item()

    if isinstance(item, bytes):
        return item.decode("utf-8").strip()

    return str(item).strip()


def _extract_scalar(value: np.ndarray) -> float:
    """Extract a numeric scalar from a MATLAB array."""

    array = np.asarray(value)

    if array.size != 1:
        raise ValueError(
            f"Expected a scalar value, received shape {array.shape}"
        )

    return float(array.item())


def _extract_integer(value: np.ndarray) -> int:
    """Extract an integer value from a MATLAB array."""

    scalar = _extract_scalar(value)

    if not scalar.is_integer():
        raise ValueError(f"Expected an integer value, received {scalar}")

    return int(scalar)


def _extract_recording_structure(mat_file: Path) -> tuple[str, np.void]:
    """Load and extract the MATLAB recording structure."""

    if not mat_file.is_file():
        raise FileNotFoundError(f"MAT file not found: {mat_file}")

    mat = loadmat(mat_file, squeeze_me=False)

    variable_names = [
        name for name in mat if not name.startswith("__")
    ]

    if len(variable_names) != 1:
        raise ValueError(
            "Expected exactly one MATLAB data variable, "
            f"found {len(variable_names)}."
        )

    variable_name = variable_names[0]
    variable = mat[variable_name]

    if variable.size != 1 or variable.dtype.names is None:
        raise ValueError(
            f"Unexpected MATLAB structure for variable '{variable_name}'."
        )

    return variable_name, variable[0, 0]


def _extract_time_axes(record: np.void) -> tuple[TimeAxis, ...]:
    """Extract all timestamp arrays from the MATLAB recording."""

    axes = []

    for index, axis in enumerate(record["X"].flat, start=1):
        raster = _extract_text(axis["Raster"])
        timestamps = np.asarray(
            axis["Data"], dtype=np.float64
        ).reshape(-1)

        axes.append(
            TimeAxis(
                index=index,
                raster=raster,
                timestamps=timestamps,
            )
        )

    if not axes:
        raise ValueError("Recording contains no time axes.")

    return tuple(axes)


def _extract_channels(
    record: np.void,
    time_axes: tuple[TimeAxis, ...],
) -> tuple[MeasurementChannel, ...]:
    """Extract measurement channels and map them using MATLAB XIndex."""

    channels = []

    for channel in record["Y"].flat:
        name = _extract_text(channel["Name"])
        raster = _extract_text(channel["Raster"])

        signal = np.asarray(
            channel["Data"], dtype=np.float64
        ).reshape(-1)

        # MATLAB XIndex is 1-based.
        time_axis_index = _extract_integer(channel["XIndex"])

        if not 1 <= time_axis_index <= len(time_axes):
            raise ValueError(
                f"Channel '{name}' references invalid XIndex "
                f"{time_axis_index}."
            )

        time_axis = time_axes[time_axis_index - 1]

        if signal.size != time_axis.timestamps.size:
            raise ValueError(
                f"Sample count mismatch for channel '{name}': "
                f"{signal.size} signal samples versus "
                f"{time_axis.timestamps.size} timestamps."
            )

        if raster != time_axis.raster:
            raise ValueError(
                f"Raster mismatch for channel '{name}': "
                f"channel raster '{raster}' versus "
                f"time-axis raster '{time_axis.raster}'."
            )

        channels.append(
            MeasurementChannel(
                name=name,
                raster=raster,
                data=signal,
                time_axis_index=time_axis_index,
                timestamps=time_axis.timestamps,
            )
        )

    if not channels:
        raise ValueError("Recording contains no measurement channels.")

    return tuple(channels)


def _extract_metadata(
    record: np.void,
    mat_file: Path,
    bearing_id: str,
    variable_name: str,
) -> RecordingMetadata:
    """Extract recording and measurement metadata."""

    info = record["Info"][0, 0]
    description = record["Description"][0, 0]
    general = description["General"][0, 0]
    measurement = description["Measurement"][0, 0]

    return RecordingMetadata(
        filename=mat_file.name,
        bearing_id=bearing_id,
        matlab_variable=variable_name,
        measurement_id=_extract_integer(info["MeasurementID"]),
        revision_major=_extract_integer(info["RevisionMajor"]),
        revision_minor=_extract_integer(info["RevisionMinor"]),
        date_time=_extract_text(general["DateTime"]),
        recording_length_seconds=_extract_scalar(measurement["Length"]),
        start_timestamp=_extract_scalar(
            measurement["StartTimestamp"]
        ),
        stop_timestamp=_extract_scalar(
            measurement["StopTimestamp"]
        ),
    )


def load_paderborn_recording(mat_file: str | Path) -> BearingRecording:
    """Load one Paderborn MAT file into a structured recording object."""

    mat_file = Path(mat_file)

    variable_name, record = _extract_recording_structure(mat_file)

    time_axes = _extract_time_axes(record)
    channels = _extract_channels(record, time_axes)

    # The bearing ID is the parent folder of the nested MAT directory.
    bearing_id = mat_file.parent.parent.name

    metadata = _extract_metadata(
        record=record,
        mat_file=mat_file,
        bearing_id=bearing_id,
        variable_name=variable_name,
    )

    return BearingRecording(
        metadata=metadata,
        time_axes=time_axes,
        channels=channels,
    )
