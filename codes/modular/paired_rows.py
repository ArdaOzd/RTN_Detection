"""Compare both vertical neighbors of the same screened pixel on the C5 paper tile."""

import json
from pathlib import Path

import numpy as np

from .residual_atlas import STUDY, density, digest, final, get_model


def neighbor_counts(sensor, q):
    """Count qualifying centers once per parity, retaining only complete vertical triples."""
    image = np.full((256, 256), np.nan)
    image[tuple((sensor - 256).T)] = q
    before, center, after = image[:-2], image[1:-1], image[2:]
    complete = np.isfinite(before) & np.isfinite(center) & np.isfinite(after)
    rows = np.arange(257, 511)[:, None]
    for parity in (0, 1):
        keep = complete & (rows % 2 == parity) & (center >= 2)
        yield ("odd" if parity else "even", keep.sum(),
               (before[keep] >= 2).sum(), (after[keep] >= 2).sum())


def plot_example(fits, hist, dest):
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(3, 2, figsize=(11.6, 6), sharex=True, sharey="col")
    fig.subplots_adjust(left=.086, right=.985, bottom=.155, top=.80, hspace=.38, wspace=.12)
    ink, teal = "#162e40", "#00635f"
    fig.text(.028, .925, "C5   /   Three adjacent pixels in column 501", fontsize=18,
             fontweight="bold", color=ink)
    fig.text(.028, .872, "10,000 frames per pixel. Gray shading marks signal values outside the scored histogram.", color=ink, fontsize=11)
    grid[0, 0].set_title("Observed counts and fitted curve", color=ink, loc="left", fontsize=12, weight="bold")
    grid[0, 1].set_title("Signed residuals by signal bin", color=ink, loc="left", fontsize=12, weight="bold")
    indices = fits["sensor_coords"]
    for row, (left, right) in zip((261, 262, 263), grid):
        index, = np.flatnonzero((indices == [row, 501]).all(axis=1))
        counts = hist["counts"][slice(*hist["offsets"][index:index+2])]
        x = hist["left_center"][index] + np.arange(len(counts))
        model = get_model(fits, index, x, counts)
        expected = counts.sum() * density(model, x)
        residual = (counts - expected) / np.sqrt(counts + 1.)
        print(row, "Q", round(model["q"], 3))
        if row != 263:
            for center in (-32, 32, 61):
                mask = abs(x - center) <= 4
                print("9 bins around", center, counts[mask].sum(), round(expected[mask].sum(), 2))
        for ax in (left, right):
            ax.set_xlim(-75, 75)
            ax.set_xticks(np.arange(-60, 61, 20))
            ax.axvspan(-75, x[0] - .5, color="#e9eef2", lw=0)
            ax.axvspan(x[-1] + .5, 75, color="#e9eef2", lw=0)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=4, colors="#465e70", labelsize=9)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce4eb", linewidth=.65)
        left.set_ylabel(f"Row {row}", color=ink, weight="bold", fontsize=11, labelpad=8)
        left.set_yscale("symlog", linthresh=1)
        left.set_ylim(0, 1400)
        left.set_yticks([0, 1, 10, 100, 1000], ["0", "1", "10", "100", "1,000"])
        left.bar(x, counts, width=.97, color="#9abdd5")
        dense = np.linspace(x.min(), x.max(), 700)
        left.plot(dense, counts.sum() * density(model, dense), lw=1.8, color=teal)
        left.text(.028, .88, f'{model["family"]}G   Q = {model["q"]:.2f}', color=ink,
                  transform=left.transAxes, fontsize=9.5, weight="bold",
                  bbox=dict(facecolor="white", alpha=.92, edgecolor="none", pad=2))
        right.set_ylim(-8, 8)
        right.set_yticks([-6, -3, 0, 3, 6])
        right.axhline(0, lw=.7, color=ink)
        right.bar(x, residual, width=.96, color=np.where(residual > 0, "#c05222", "#2a639c"))
    for ax in grid[-1]:
        ax.set_xlabel("Median-centered signal (ADU)", color=ink, fontsize=10)
    fig.text(.028, .026, "Count scale is logarithmic above 1.", color=ink, fontsize=10)
    fig.text(.56, .026, "Orange = more than fitted", color="#ae461a", fontsize=10, weight="bold")
    fig.text(.785, .026, "Blue = fewer than fitted", color="#2a639c", fontsize=10, weight="bold")
    fig.savefig(dest, dpi=155)
    plt.close(fig)


def main():
    out = Path("results/singular/reports")
    meta = json.loads((out / "residual-data.json").read_text())["cameras"]["C5"]
    root = Path("results/singular")
    run = root / STUDY / "refined/c5/trf/full/fits.npz"
    prep = root / "prepared/c5"
    hist = prep / "hist.npz"
    if (digest(run) != meta["fits"]["trf"] or digest(prep / "metadata.json") != meta["preparation"]
            or digest(hist) != json.loads((prep / "metadata.json").read_text())["artifact_sha256"]["hist.npz"]):
        raise ValueError("Inputs differ from the C5 atlas")
    with np.load(run) as fits, np.load(hist) as bins:
        print("Center parity, high-Q centers with both neighbors screened, high-Q above, high-Q below")
        for record in neighbor_counts(fits["sensor_coords"], final(fits, "reduced_chi2")):
            print(*record)
        plot_example(fits, bins, out / "c5-paired-rows.png")


if __name__ == "__main__":
    main()
