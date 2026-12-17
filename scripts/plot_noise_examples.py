"""Plot four held-out pixel histograms from the C4 or C5 paper acquisition."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


# Rounded for print from the paper inventory in codes/modular/noise_inputs.py.
ACQUISITIONS = {
    "c4": ("20240328_152543", "0.01", "−9.885 to −9.883", "−10"),
    "c5": ("20241223_034059", "5", "−20.024 to −19.955", "−20"),
}
INK, MUTED, GRID = "#162e40", "#435d70", "#dae3ea"
STYLES = (
    dict(color="#0064a0", linestyle="-", linewidth=2.2),
    dict(color="#c24508", linestyle=(0, (4, 2)), linewidth=1.8),
    dict(color="#007457", linestyle=(0, (1, 1.3)), linewidth=1.9),
)


def plot_pixel(fig, slot, letter, pixel):
    models = pixel["models"]
    if len(models) not in (2, 3):
        raise ValueError("Each example needs two or three models")
    x = np.asarray(pixel["x"], dtype=float)
    observed = np.asarray(pixel["observed"], dtype=float)
    rows = slot.subgridspec(3, 1, height_ratios=(1.1, 2.55, 1.5), hspace=.1)
    key = fig.add_subplot(rows[0])
    counts = fig.add_subplot(rows[1])
    residuals = fig.add_subplot(rows[2], sharex=counts)
    key.set_axis_off()
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.text(0, .74, f'{letter}    Row {pixel["row"]}, column {pixel["col"]}',
             fontsize=13, weight="bold", color=INK)

    for ax in (counts, residuals):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.75)
        ax.set_xlim(x[0] - .5, x[-1] + .5)
    counts.tick_params(labelbottom=False)
    counts.set_ylabel("Test counts", color=INK, fontsize=11)
    counts.set_yscale("symlog", linthresh=1, linscale=.65)
    counts.bar(x, observed, width=.94, color="#a6b8c5")
    residuals.axhline(0, color=MUTED, linewidth=.9)
    residuals.set_ylabel("Residual", color=INK, fontsize=11)
    residuals.set_xlabel("Signal relative to training median (ADU)", color=INK, fontsize=11)
    residuals.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))

    peak, error = observed.max(), 0
    for i, (model, style) in enumerate(zip(models, STYLES)):
        left = i / len(models)
        key.text(left, .40, model["label"], color=INK, fontsize=10.5, va="center")
        key.plot([left, left + .06], [.10, .10], **style)
        key.text(left + .075, .10, f'TV {model["tv"]:.2%}', color=MUTED, fontsize=10, va="center")
        expected = np.asarray(model["expected"], dtype=float)
        delta = observed - expected
        peak = max(peak, expected.max())
        error = max(error, np.abs(delta).max())
        counts.plot(x, expected, **style)
        residuals.plot(x, delta, **style)

    top = max(2, 1.6 * peak)
    counts.set_ylim(0, top)
    ticks = [0] + [10**i for i in range(1 + int(np.log10(top)))]
    if top >= 2 * ticks[-1]:
        ticks.append(ticks[-1] * (5 if top >= 5 * ticks[-1] else 2))
    counts.set_yticks(ticks, [f"{t:,}" for t in ticks])
    limit = MaxNLocator(nbins=5).tick_values(0, max(1, error))[-1]
    residuals.set_yticks([-limit, 0, limit])
    residuals.set_ylim(-1.1 * limit, 1.1 * limit)


def render(data, out_dir):
    camera = data["camera"]
    folder, exposure, measured, setpoint = ACQUISITIONS[camera]
    if len(data["examples"]) != 4:
        raise ValueError("Expected four example pixels")
    fig = Figure(figsize=(15, 11.6), facecolor="white")
    fig.text(.028, .951, f"{camera.upper()}    Held-out counts and residuals",
             fontsize=21, weight="bold", color=INK)
    fig.text(.028, .916, "Bars show test counts. Lines show predictions. The count scale is logarithmic above 1."
             "    Residual = observed − predicted.    TV = total variation distance.",
             color=MUTED, fontsize=11)
    panels = fig.add_gridspec(2, 2, left=.08, right=.977, bottom=.102, top=.88,
                              hspace=.235, wspace=.23)
    for i, pixel in enumerate(data["examples"]):
        plot_pixel(fig, panels[i], "ABCD"[i], pixel)

    fig.text(.028, .025, f"Folder {folder}    ·    Exposure {exposure} s    ·    "
             f"Measured sensor {measured} °C    ·    Cooler setpoint {setpoint} °C    ·    "
             "Temperatures sampled from first and last frames.",
             color=MUTED, fontsize=10)
    metadata = {k: data[k] for k in ("experiment_id", "job_id", "run_id")}
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{camera}-examples.png", dpi=180, metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples_json", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    render(json.loads(args.examples_json.read_text()), args.out_dir)


if __name__ == "__main__":
    main()
