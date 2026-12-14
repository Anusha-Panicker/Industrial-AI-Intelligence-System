
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_ROOT = PROJECT_ROOT / "data" / "interim"
FEATURE_FILE = INTERIM_ROOT / "paderborn_features.csv"
OUTPUT_DIR = INTERIM_ROOT / "feature_eda" / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "rms",
    "crest_factor",
    "kurtosis",
    "skewness",
    "shape_factor",
    "impulse_factor",
]

CHANNELS = [
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
]


def save_channel_boxplot(
    data: pd.DataFrame,
    feature: str,
    channel: str,
) -> None:
    channel_data = data.loc[
        data["channel_name"] == channel,
        ["bearing_id", "operating_condition", "recording_filename", feature],
    ].copy()

    if channel_data.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    conditions = sorted(channel_data["operating_condition"].unique())

    values = [
        channel_data.loc[
            channel_data["operating_condition"] == condition,
            feature,
        ].dropna().to_numpy()
        for condition in conditions
    ]

    ax.boxplot(values, tick_labels=conditions, showfliers=True)
    ax.set_title(f"{feature.replace('_', ' ').title()} — {channel}")
    ax.set_xlabel("Operating condition")
    ax.set_ylabel(feature.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"{channel}_{feature}_by_condition.png",
        dpi=150,
    )
    plt.close(fig)


def save_channel_correlation(
    data: pd.DataFrame,
    channel: str,
) -> None:
    channel_data = data.loc[
        data["channel_name"] == channel,
        FEATURE_COLUMNS,
    ]

    correlation = channel_data.corr()

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        correlation.to_numpy(),
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(range(len(FEATURE_COLUMNS)))
    ax.set_yticks(range(len(FEATURE_COLUMNS)))
    ax.set_xticklabels(FEATURE_COLUMNS, rotation=45, ha="right")
    ax.set_yticklabels(FEATURE_COLUMNS)

    for row in range(len(FEATURE_COLUMNS)):
        for column in range(len(FEATURE_COLUMNS)):
            value = correlation.iloc[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center")

    ax.set_title(f"Feature Correlations — {channel}")
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{channel}_correlation_matrix.png",
        dpi=150,
    )
    plt.close(fig)


def save_bearing_level_vibration_rms(data: pd.DataFrame) -> None:
    vibration = data.loc[
        data["channel_name"] == "vibration_1",
        ["bearing_id", "operating_condition", "rms"],
    ]

    bearing_medians = (
        vibration.groupby(
            ["bearing_id", "operating_condition"],
            as_index=False,
        )["rms"]
        .median()
    )

    conditions = sorted(bearing_medians["operating_condition"].unique())

    values = [
        bearing_medians.loc[
            bearing_medians["operating_condition"] == condition,
            "rms",
        ].to_numpy()
        for condition in conditions
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(values, tick_labels=conditions, showfliers=True)

    ax.set_title("Bearing-Level Median Vibration RMS by Condition")
    ax.set_xlabel("Operating condition")
    ax.set_ylabel("Median vibration RMS per bearing")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "bearing_level_vibration_rms_by_condition.png",
        dpi=150,
    )
    plt.close(fig)


def main() -> None:
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_FILE}"
        )

    data = pd.read_csv(FEATURE_FILE)

    required_columns = {
        "bearing_id",
        "operating_condition",
        "recording_filename",
        "channel_name",
        *FEATURE_COLUMNS,
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Feature dataset is missing columns: {sorted(missing_columns)}"
        )

    print(f"Loaded {len(data)} feature records.")

    plot_count = 0

    for channel in CHANNELS:
        channel_data = data.loc[data["channel_name"] == channel]

        if channel_data.empty:
            print(f"Skipping missing channel: {channel}")
            continue

        for feature in FEATURE_COLUMNS:
            save_channel_boxplot(data, feature, channel)
            plot_count += 1

        save_channel_correlation(data, channel)
        plot_count += 1

    save_bearing_level_vibration_rms(data)
    plot_count += 1

    print(f"\nGenerated {plot_count} plots.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
