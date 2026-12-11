
from pathlib import Path

from ml.preprocessing.paderborn_loader import load_paderborn_recording


path = Path(
    "data/raw/paderborn/extracted/"
    "KI16/KI16/N15_M07_F04_KI16_1.mat"
)

recording = load_paderborn_recording(path)

print("RECORDING TYPE:")
print(type(recording))

print("\nRECORDING ATTRIBUTES:")
print(recording)

print("\nCHANNELS TYPE:")
print(type(recording.channels))

print("\nCHANNELS CONTENT:")
print(recording.channels)

print("\nTIME AXES TYPE:")
print(type(recording.time_axes))

print("\nFIRST CHANNEL STRUCTURE:")
if isinstance(recording.channels, dict):
    first_channel = next(iter(recording.channels.values()))
else:
    first_channel = recording.channels[0]

print(type(first_channel))
print(first_channel)

print("\nCHANNEL ATTRIBUTES:")
print(getattr(first_channel, "__dict__", "No __dict__ available"))
