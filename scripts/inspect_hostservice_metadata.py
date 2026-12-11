
from pathlib import Path

from scipy.io import loadmat


DATA_ROOT = Path("data/raw/paderborn/extracted")

TARGETS = [
    ("KI16", "N15_M07_F04"),
    ("KI16", "N15_M01_F10"),
    ("KI18", "N15_M07_F04"),
    ("KA07", "N15_M07_F04"),
]

MAX_DEPTH = 5


def find_recording(bearing_id, condition):
    filename = f"{condition}_{bearing_id}_1.mat"
    matches = list(DATA_ROOT.rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one file named {filename}; found {len(matches)}."
        )

    return matches[0]


def inspect_value(name, value, depth=0):
    indent = "  " * depth

    if depth > MAX_DEPTH:
        print(f"{indent}{name}: maximum inspection depth reached")
        return

    if isinstance(value, dict):
        print(f"{indent}{name}: structure")

        for key, item in value.items():
            inspect_value(str(key), item, depth + 1)

    elif hasattr(value, "_fieldnames"):
        print(f"{indent}{name}: MATLAB structure")

        for field in value._fieldnames:
            inspect_value(
                field,
                getattr(value, field),
                depth + 1,
            )

    elif hasattr(value, "shape") and hasattr(value, "dtype"):
        print(
            f"{indent}{name}: array "
            f"shape={value.shape}, dtype={value.dtype}"
        )

        if value.size <= 10:
            print(f"{indent}  Values: {value}")

    elif isinstance(value, (list, tuple)):
        print(f"{indent}{name}: {type(value).__name__}")

        for index, item in enumerate(value[:10]):
            inspect_value(f"[{index}]", item, depth + 1)

    else:
        print(f"{indent}{name}: {value}")


def inspect_recording(bearing_id, condition):
    path = find_recording(bearing_id, condition)

    print("\n" + "=" * 85)
    print(f"{bearing_id} | {condition}")
    print(f"File: {path.name}")
    print("=" * 85)

    mat = loadmat(path, simplify_cells=True)

    recording_variables = [
        key for key in mat if not key.startswith("__")
    ]

    if len(recording_variables) != 1:
        raise ValueError(
            f"Expected one recording variable; found "
            f"{len(recording_variables)}."
        )

    variable_name = recording_variables[0]
    recording = mat[variable_name]

    print(f"\nRecording variable: {variable_name}")
    print("\nNESTED RECORDING STRUCTURE")
    print("-" * 65)

    inspect_value(variable_name, recording)

    if not isinstance(recording, dict):
        print("\nWARNING: Recording was not converted to a dictionary.")
        return

    print("\nTOP-LEVEL FIELDS INSIDE RECORDING")
    print("-" * 65)

    for key, value in recording.items():
        if hasattr(value, "shape"):
            print(
                f"{key}: shape={value.shape}, dtype={value.dtype}"
            )
        else:
            print(f"{key}: {type(value).__name__}")

    for field in ("Info", "Description"):
        print(f"\n{field.upper()} DETAILS")
        print("-" * 65)

        if field in recording:
            inspect_value(field, recording[field])
        else:
            print(f"{field} field not found inside recording.")


def main():
    for bearing_id, condition in TARGETS:
        try:
            inspect_recording(bearing_id, condition)
        except Exception as exc:
            print(f"ERROR: {bearing_id} / {condition}: {exc}")


if __name__ == "__main__":
    main()
