
import struct
from pathlib import Path

FILES = {
    "failed": Path(
        "data/raw/paderborn/extracted/KA08/KA08/"
        "N15_M01_F10_KA08_2.mat"
    ),
    "reference": Path(
        "data/raw/paderborn/extracted/KA08/KA08/"
        "N15_M01_F10_KA08_1.mat"
    ),
}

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


def inspect(path):
    data = path.read_bytes()

    print(f"\nFILE: {path.name}")
    print(f"SIZE: {len(data):,} bytes")
    print("HEADER:", data[:116].decode("latin-1", errors="replace"))

    endian_marker = data[126:128]

    if endian_marker == b"IM":
        endian = "<"
    elif endian_marker == b"MI":
        endian = ">"
    else:
        print("Unknown endian marker:", endian_marker)
        return

    print("ENDIAN:", "little" if endian == "<" else "big")

    offset = 128
    element_number = 0

    while offset + 8 <= len(data):
        element_number += 1

        first_word = struct.unpack_from(
            endian + "I", data, offset
        )[0]

        data_type = first_word & 0xFFFF
        small_size = first_word >> 16

        if small_size:
            size = small_size
            element_start = offset + 4
            next_offset = offset + 8
            small_element = True
        else:
            size = struct.unpack_from(
                endian + "I", data, offset + 4
            )[0]
            element_start = offset + 8
            next_offset = element_start + size
            next_offset += (-size) % 8
            small_element = False

        print(
            f"Element {element_number}: "
            f"offset={offset}, "
            f"type={MI_TYPES.get(data_type, data_type)}, "
            f"size={size}, "
            f"small={small_element}, "
            f"next={next_offset}"
        )

        if size < 0 or next_offset <= offset:
            print("Invalid element size or offset.")
            break

        if next_offset > len(data):
            print("Element extends beyond file boundary.")
            break

        offset = next_offset

    print("Final offset:", offset)
    print("File boundary:", len(data))


for label, path in FILES.items():
    print(f"\n========== {label.upper()} ==========")
    inspect(path)
