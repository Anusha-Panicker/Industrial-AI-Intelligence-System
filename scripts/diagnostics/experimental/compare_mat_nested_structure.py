
import struct
from pathlib import Path

FAILED_FILE = Path(
    "data/raw/paderborn/extracted/KA08/KA08/"
    "N15_M01_F10_KA08_2.mat"
)

REFERENCE_FILE = Path(
    "data/raw/paderborn/extracted/KA08/KA08/"
    "N15_M01_F10_KA08_1.mat"
)

MI_TYPES = {
    1: "miINT8",
    2: "miUINT8",
    3: "miINT16",
    4: "miUINT16",
    5: "miINT32",
    6: "miUINT32",
    7: "miSINGLE",
    9: "miDOUBLE",
    12: "miINT64",
    13: "miUINT64",
    14: "miMATRIX",
    15: "miCOMPRESSED",
    16: "miUTF8",
    17: "miUTF16",
    18: "miUTF32",
}


def read_element(data, offset, endian):
    """Read one MATLAB v5 data-element tag."""

    if offset + 8 > len(data):
        raise ValueError(
            f"Incomplete element tag at offset {offset}"
        )

    first_word = struct.unpack_from(
        endian + "I", data, offset
    )[0]

    data_type = first_word & 0xFFFF
    small_size = first_word >> 16

    if small_size:
        size = small_size
        payload_start = offset + 4
        next_offset = offset + 8
        small = True
    else:
        size = struct.unpack_from(
            endian + "I", data, offset + 4
        )[0]

        payload_start = offset + 8
        next_offset = payload_start + size
        next_offset += (-size) % 8
        small = False

    payload_end = payload_start + size

    if payload_end > len(data):
        raise ValueError(
            f"Element at {offset} exceeds file boundary: "
            f"end={payload_end}, file_size={len(data)}"
        )

    if next_offset > len(data):
        raise ValueError(
            f"Element padding at {offset} exceeds file boundary"
        )

    return {
        "offset": offset,
        "type": data_type,
        "size": size,
        "payload_start": payload_start,
        "payload_end": payload_end,
        "next_offset": next_offset,
        "small": small,
    }


def inspect_matrix(data, element, endian, depth=0, max_depth=4):
    """Inspect matrix sub-elements without decoding their values."""

    indent = "  " * depth

    print(
        f"{indent}MATRIX at {element['offset']}, "
        f"payload={element['size']} bytes"
    )

    if depth >= max_depth:
        print(f"{indent}Maximum inspection depth reached")
        return

    offset = element["payload_start"]
    end = element["payload_end"]

    child_number = 0

    while offset < end:
        child_number += 1

        try:
            child = read_element(data, offset, endian)
        except ValueError as exc:
            print(f"{indent}ERROR: {exc}")
            return

        type_name = MI_TYPES.get(
            child["type"], f"UNKNOWN({child['type']})"
        )

        print(
            f"{indent}  Child {child_number}: "
            f"offset={child['offset']}, "
            f"type={type_name}, "
            f"size={child['size']}, "
            f"small={child['small']}"
        )

        if child["type"] == 14:
            inspect_matrix(
                data,
                child,
                endian,
                depth + 1,
                max_depth,
            )

        if child["next_offset"] <= offset:
            print(f"{indent}ERROR: Non-advancing offset")
            return

        offset = child["next_offset"]

    if offset != end:
        print(
            f"{indent}WARNING: Child elements end at {offset}, "
            f"matrix ends at {end}"
        )


def inspect_file(path):
    data = path.read_bytes()

    print("\n" + "=" * 75)
    print(f"FILE: {path.name}")
    print(f"SIZE: {len(data):,} bytes")

    if len(data) < 128:
        print("ERROR: File is shorter than MATLAB v5 header")
        return

    endian_marker = data[126:128]

    if endian_marker == b"IM":
        endian = "<"
    elif endian_marker == b"MI":
        endian = ">"
    else:
        print(f"ERROR: Unknown endian marker {endian_marker!r}")
        return

    print(
        "ENDIAN:",
        "little" if endian == "<" else "big"
    )

    try:
        outer = read_element(data, 128, endian)

        print(
            "OUTER ELEMENT:",
            MI_TYPES.get(
                outer["type"],
                f"UNKNOWN({outer['type']})"
            ),
        )

        if outer["type"] != 14:
            print("ERROR: Expected top-level miMATRIX")
            return

        if outer["next_offset"] != len(data):
            print(
                "WARNING: Outer element does not end "
                "at the file boundary"
            )

        inspect_matrix(
            data,
            outer,
            endian,
            depth=0,
            max_depth=4,
        )

    except (ValueError, struct.error) as exc:
        print(f"INSPECTION ERROR: {exc}")


def main():
    inspect_file(REFERENCE_FILE)
    inspect_file(FAILED_FILE)


if __name__ == "__main__":
    main()
