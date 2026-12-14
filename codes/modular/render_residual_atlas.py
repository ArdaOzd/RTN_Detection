"""Draw the December RTN residual atlas from the small, verified sample export."""

import argparse
import json
from math import ceil, floor, log10, pi, sqrt
from pathlib import Path
from statistics import median

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

W, H = landscape(A4)
M = 30
CW = W / 2 - M - 10
RIGHT = W / 2 + 10
INK, MUTED, RULE = "#132E3B", "#435E6B", "#CCDADF"
TEAL, BARS, DASH = "#00665B", "#B3CEDF", "#84659D"
POS, NEG, OFF = "#C45423", "#28629D", "#F8E8CF"
SHADES = {"Large mismatch": "#AE3E24", "Inspect": "#895B0C", "Close overlay": TEAL}
REG, BOLD, SERIF = "Helvetica", "Helvetica-Bold", "Times-Roman"


def ticks(a, b, goal=7):
    gap = (b - a) / goal
    power = 10 ** floor(log10(gap))
    step = next(s * power for s in (1, 2, 2.5, 5, 10) if s * power >= gap)
    return np.arange(ceil(a / step), floor(b / step) + 1) * step


def curves(row):
    model = row["models"]["trf"]
    mu, sigma, weight = np.array(model["centers"]), model["sigma"], np.array(model["weights"])
    counts = np.asarray(row["counts"])
    x = np.arange(len(counts)) + row["left"]
    lo, hi = x[0] - .5, x[-1] + .5
    scale = counts.sum() * weight / (sqrt(2 * pi) * sigma)
    if row["outside_pct"] >= 1:
        visible = mu[scale > .5]
        lo = min(lo, visible.min() - 3 * sigma)
        hi = max(hi, visible.max() + 3 * sigma)

    def evaluate(grid):
        return scale * np.exp(-.5 * ((grid[:, None] - mu) / sigma) ** 2)

    smooth = np.linspace(lo, hi, max(360, int((hi - lo) * 4)))
    res = (counts - evaluate(x).sum(axis=1)) / np.sqrt(counts + 1.)
    np.testing.assert_allclose(res @ res, model["sse"], rtol=2e-10, atol=1e-8)
    return x, counts, res, smooth, evaluate(smooth)


class Atlas:
    def __init__(self, path, data):
        self.c = Canvas(str(path), pagesize=(W, H), pageCompression=1, invariant=True)
        self.c.setTitle("RTN residual atlas | C4 and C5")
        self.c.setAuthor("RTN project")
        self.rows = {r["id"]: r for r in data["rows"]}
        self.cameras = data["cameras"]
        ids = [f"{cam}-{n:03}" for cam in ("C4", "C5") for n in range(1, 101)]
        if list(self.rows) != ids or len(data["rows"]) != 200:
            raise ValueError("Expected the two ranked 100-pixel samples")
        for r in self.rows.values():
            if len(set(m["family"] for m in r["models"].values())) != 1:
                raise ValueError("Family agreement has changed, review the commentary")

    def text(self, x, y, msg, size=10, color=INK, font=REG, align="left", limit=None):
        msg = str(msg)
        width = self.c.stringWidth(msg, font, size)
        if limit and width > limit + .1:
            raise ValueError(f"{msg!r} is {width:.1f} pts for {limit:.1f} pts")
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x - {"left": 0, "right": width, "center": width / 2}[align], H - y, msg)

    def paragraph(self, x, y, text, width=CW, size=10.6, leading=14, lines=4):
        parts = simpleSplit(text, REG, size, width)
        if len(parts) > lines:
            raise ValueError(f"Text needs {len(parts)} lines, only {lines} available. {text}")
        for i, line in enumerate(parts):
            self.text(x, y + i * leading, line, size, limit=width)

    def line(self, x1, y1, x2, y2, color=RULE, width=.6, dash=()):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.setDash(list(dash))
        self.c.line(x1, H - y1, x2, H - y2)

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def trace(self, x, y, color, width, dash=()):
        path = self.c.beginPath()
        path.moveTo(x[0], H - y[0])
        for a, b in zip(x[1:], y[1:]):
            path.lineTo(a, H - b)
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.setDash(list(dash))
        self.c.drawPath(path)

    def header(self, section, bookmark=None):
        page = self.c.getPageNumber()
        if bookmark:
            self.c.bookmarkPage(str(page))
            self.c.addOutlineEntry(bookmark, str(page))
        self.text(M, 25, "RTN    /    RESIDUAL ATLAS", 9, TEAL, BOLD)
        self.text(M + 148, 25, section, 9, MUTED, BOLD)
        self.text(W - M, 25, "12 DEC 2026     /     C4 + C5", 8.5, MUTED, BOLD, "right")
        self.line(M, 34, W - M, 34, INK, .8)
        self.line(M, H - 31, W - M, H - 31)
        self.text(M, H - 15, "REFINED GPU TRUST REGION     /     PAPER BLOCKS     /     ZERO-BASED SENSOR COORDINATES", 8, MUTED, BOLD)
        self.text(W - M, H - 15, f"{page:02}    /    54", 9, TEAL, BOLD, "right")

    def key(self, y):
        self.rect(M, y - 7, 11, 7, BARS)
        self.text(M + 16, y, "Observed counts", 8.6)
        for start, label, color, dash in [(108, "Total fit", TEAL, ()), (182, "Components", DASH, (3, 2))]:
            self.line(M + start, y - 3, M + start + 16, y - 3, color, 1.4, dash)
            self.text(M + start + 21, y, label, 8.6)
        for start, label, color in [(278, "More than fit", POS), (366, "Fewer than fit", NEG),
                                    (461, "Outside scored bins", OFF)]:
            self.rect(M + start, y - 7, 9, 7, color)
            self.text(M + start + 14, y, label, 8.6)
        self.line(M + 575, y - 8, M + 575, y, INK, 1.4)
        self.text(M + 582, y, "Shared peak", 8.6)
        self.text(W - M, y, "x = median-centered signal (ADU)", 8.6, MUTED, BOLD, "right")

    def chart(self, row, x0, top):
        fit = row["models"]["trf"]
        bx, by, res, smooth, parts = curves(row)
        total = parts.sum(axis=1)
        lo, hi = smooth[0], smooth[-1]
        a, b = x0 + 34, x0 + CW - 6
        step = (b - a) / (hi - lo)
        sx = lambda v: a + (v - lo) * step
        ymax = max(max(by), max(total)) * 1.07
        rmax = max(3, ceil(max(abs(res)) * 1.04))
        base = top + 134
        mid = top + 166
        cy = lambda v: base - 86 * v / ymax
        ry = lambda v: mid - 24 * v / rmax
        self.line(x0, top, x0 + CW, top, RULE, .8)
        self.text(x0, top + 15, row["id"], 12, INK, BOLD)
        self.text(x0 + 53, top + 15, f'({row["row"]}, {row["col"]})    /    {fit["family"]}G', 10, MUTED, BOLD)
        self.text(x0 + CW, top + 15, row["verdict"], 10, SHADES[row["verdict"]], BOLD, "right")
        metrics = (f'Q  {fit["q"]:.3f}      SSE  {fit["sse"]:.1f}      TV  {row["tv_pct"]:.1f}%'
                   f'      Lag  {row["lag_r"]:+.2f}      Max r  {row["max_residual"]:+.2f}')
        self.text(x0, top + 30, metrics, 9.2, MUTED, limit=CW)
        for start, stop in ((lo, bx[0] - .5), (bx[-1] + .5, hi)):
            if stop > start:
                self.rect(sx(start), top + 45, step * (stop - start), 145, OFF)
        for tick in ticks(0, ymax, 3.8):
            self.line(a, cy(tick), b, cy(tick), RULE, .36)
            self.text(a - 5, cy(tick) + 2.6, f"{tick:g}", 7.8, MUTED, align="right")
        for tick in (-2, 0, 2):
            self.line(a, ry(tick), b, ry(tick), MUTED if tick == 0 else "#93ACBB",
                      .45, (2, 2) if tick else ())
        for tick in (-rmax, 0, rmax):
            self.text(a - 5, ry(tick) + 2.3, str(tick), 7.6, MUTED, align="right")
        self.text(x0, top + 43, "Counts", 7.8, MUTED, BOLD)
        self.text(x0 + 1, mid + 2.3, "r", 9, MUTED, BOLD)
        for u, count, residual in zip(bx, by, res):
            xx = sx(u) - step * .47
            self.rect(xx, cy(count), .94 * step, base - cy(count), BARS)
            self.rect(xx, min(mid, ry(residual)), .94 * step, abs(ry(residual) - mid), POS if residual > 0 else NEG)
        if len(parts.T) > 1:
            for part in parts.T:
                if max(part) >= .003 * ymax:
                    self.trace(sx(smooth), cy(part), DASH, .8, (2.5, 2.2))
        self.trace(sx(smooth), cy(total), TEAL, 1.6)
        for peak in row["repeatable"]:
            self.line(sx(peak), top + 39, sx(peak), top + 46, INK, 1.25)
        for tick in ticks(lo, hi):
            self.line(sx(tick), top + 191, sx(tick), top + 194, MUTED)
            self.text(sx(tick), top + 203, f"{tick:g}", 8, MUTED, align="center")
        flags = []
        if row["outside_pct"] >= 1:
            flags.append(f'{row["outside_pct"]:.1f}% outside')
        if fit["relative_warning"]:
            flags.append("uncertain")
        if fit["bound"]:
            flags.append("bound")
        at = f'{row["max_x"]:+g} ADU'
        n_modes, n_peaks = len(row["modes"]), len(row["repeatable"])
        mode_label = "mode" if n_modes == 1 else "modes"
        peak_label = "peak" if n_peaks == 1 else "peaks"
        detail = (f'{at}    {row["max_count"]} seen vs {row["max_expected"]:.1f} fit     /     '
                  f'{n_modes} {mode_label}, {n_peaks} shared {peak_label}')
        self.text(x0, top + 221, detail, 8.55, INK, limit=CW - (10 + self.c.stringWidth(" + ".join(flags), BOLD, 8.3) if flags else 0))
        if flags:
            self.text(x0 + CW, top + 221, " + ".join(flags), 8.3, "#895B0C", BOLD, "right")

    def plates(self):
        for cam in self.cameras:
            for i in range(1, 101, 4):
                first, last = f"{cam}-{i:03}", f"{cam}-{i+3:03}"
                section = "Highest Q" if i <= 5 else "Highest Q and total SSE" if i == 9 else (
                    "Highest remaining SSE" if i <= 20 else "Across the remaining Q ranks")
                self.header(f"{first}   TO   {last}     /     {section}",
                            f"{cam}  |  {section}" if i in (1, 13, 21) else None)
                self.key(52)
                for j in range(4):
                    self.chart(self.rows[f"{cam}-{i+j:03}"], (M, RIGHT)[j % 2], 64 + 245 * (j // 2))
                self.text(M, 553, "The lower bars show signed residuals. Dotted lines mark +2 and -2. The count comparison uses the bin with the largest absolute residual.", 8.7, MUTED)
                self.c.showPage()

    def feature(self, section, title, lead, examples):
        self.header(section, title)
        self.text(M, 71, title, 30, INK, SERIF, limit=W - 2 * M)
        self.paragraph(M, 94, lead, W - 2 * M, 12, 16, 2)
        self.key(139)
        for x, (label, heading, body) in zip((M, RIGHT), examples):
            self.chart(self.rows[label], x, 151)
            self.text(x, 399, heading, 12, TEAL, BOLD, limit=CW)
            self.paragraph(x, 416, body, lines=4)
        self.line(M, 472, W - M, 472)

    def insight(self, x, heading, body):
        self.text(x, 491, heading, 11, INK, BOLD, limit=CW)
        self.paragraph(x, 508, body, lines=4)

    def overview(self):
        self.feature("OVERVIEW     /     200 PIXELS", "Where Gaussian fits work and where they fail",
                     "Most of the rank-spaced examples track the data closely. The largest errors on C5 form repeated patterns across many bins. Two five-component fits from the same C5 block show why the curve and the residuals both matter.", [
                         ("C5-048", "The three main peaks line up",
                          "Both frame subsets show peaks near -24, 0 and +23 ADU. The five Gaussian components combine into three clear maxima in those locations. The signed errors fluctuate around zero, with little correlation between adjacent bins."),
                         ("C5-001", "The central peak is too broad",
                          "The model predicts 266 counts at zero, where the histogram has 328. At -8 ADU it predicts 157 counts, more than double the observed 77. The same alternating bands of excess and deficit continue into the outer peaks.")])
        close = sum(r["max_solver_gap"] < .1 for r in self.rows.values())
        self.insight(M, "All six solvers agree on the family for these 200 pixels",
                     f"For {close} of 200 pixels, every solver stays within 0.1 count of GPU trust region at every bin center. The largest exception is C5-090 at 5.0 counts. The offline explorer lets you compare the six fitted curves.")
        self.insight(RIGHT, "Read the sample in three groups per camera",
                     "IDs 001-010 have the highest normalized errors. IDs 011-020 have the largest remaining total errors. IDs 021-100 span the other ranks. See page 4 for the scoring rules, pages 5-29 for C4 and 30-54 for C5.")
        self.c.showPage()

    def c4(self):
        self.feature("C4     /     999 FRAMES PER PIXEL", "The score can miss a peak outside the histogram",
                     "The highest normalized C4 error comes from a compact, single-peaked histogram. The largest total error belongs to a much wider histogram. Its fitted curve predicts additional signal outside the range used for scoring.", [
                         ("C4-001", "One low bin has a large effect",
                          "At -7 ADU, 3 counts were recorded where the single Gaussian predicts 13.9. This one bin contributes 29.9 of 66.2 weighted error units, or 45%. Both frame subsets show one peak. There is little evidence here for an extra resolved state."),
                         ("C4-011", "The outer components lack direct support",
                          "The observed bin centers run from -38 to +37 ADU. The outer Gaussians sit at -45.5 and +47.0 ADU. Their extrapolation puts almost 99 of 999 expected observations outside the scored bins. Only one peak repeats in both frame subsets.")])
        self.insight(M, "Check the unscored probability before accepting the fit",
                     "Four of 100 C4 fits put at least 1% of their probability beyond the scored grid. C4-011 has Q of only 1.455, yet its total variation is 17.7%. A wider scoring grid or a penalty for unobserved mass merits testing.")
        self.insight(RIGHT, "A component count alone cannot identify RTN states",
                     "Only one substantial fitted maximum is visible for 50 of the 58 C4 three-component fits and 37 of the 43 C5 ones. Multiple components can describe asymmetry. Physical interpretation needs time-ordered switching evidence.")
        self.c.showPage()

    def c5(self):
        self.feature("C5     /     10,000 FRAMES PER PIXEL", "Neighboring rows share the same missing shoulders",
                     "Eight same-column pairs account for 16 of the 20 high-error C5 examples. All eight start on an odd sensor row. At column 501 the two fits miss counts between the main peaks and beyond both outer peaks.", [
                         ("C5-002", "Row 261 has an excess near -32 ADU",
                          "The bin at -32 ADU has 52 counts against 0.53 predicted. There are five fitted maxima and five peaks shared across frame subsets, yet only three pair within 4 ADU. The fit puts peaks near +/-16 ADU and misses the ones near +/-62 ADU."),
                         ("C5-003", "Row 262 repeats the pattern",
                          "At +61 ADU the fit predicts 0.26 counts and the histogram has 39. The excess at the outer edges and the two inner shoulders recur. After aligning the fitted centers, the two residual profiles have Pearson correlation 0.935.")])
        spatial = self.cameras["C5"]["spatial"]
        a, b = spatial["odd_even"], spatial["even_odd"]
        self.insight(M, "The same row pairing appears across the screened C5 block",
                     f"For neighboring pixels in one column, log Q correlates at {a['r']:.3f} across {a['n']:,} odd-to-even pairs and {b['r']:.3f} across {b['n']:,} even-to-odd pairs. Both pixels had to pass screening. The corresponding C4 values are -0.014 and 0.002.")
        self.insight(RIGHT, "Changing the solver alone is unlikely to fix the shoulders",
                     "Across all six solvers and all saved families, the biggest decrease in any of these 20 pixels' total errors was 2.11%. The pattern warrants checking paired time traces and the common-width assumption. Its physical origin remains open.")
        self.c.showPage()

    def methods(self):
        self.header("METHODS     /     READING THE PLOTS", "Sampling and diagnostics")
        self.text(M, 70, "How to read the 200 histograms", 30, INK, SERIF)
        self.paragraph(M, 93, "Each block spans 256 by 256 pixels. The first table uses every screened pixel on those blocks. The sample below it deliberately includes difficult cases. C5 has about ten times as many frames per pixel, so smaller departures can be visible in its residuals.", W - 2 * M, 11.6, 16, 2)
        columns = [M, 167, 274, 369, 465, 557, 676, W - M]
        def table(y, headings, values):
            self.rect(M - 4, y - 13, W - 2 * M + 8, 19, "#E4EFF0")
            for j, cells in enumerate([headings, *values]):
                for i, label in enumerate(cells):
                    self.text(columns[i], y + j * 20, label, 9.5 if j == 0 else 10.4,
                              TEAL if j == 0 else INK, BOLD if j == 0 or i == 0 else REG,
                              "left" if i == 0 else "right")
                if j:
                    self.line(M, y + j * 20 + 6, W - M, y + j * 20 + 6)
        full, subsets = [], []
        for cam, summary in self.cameras.items():
            n, ge2, q = summary["population"], summary["q_ge_2"], summary["q_quantiles"]
            full.append([cam, "0-255" if cam == "C4" else "256-511", f"{n:,}", f"{summary['frames']:,}",
                         f"{q[2]:.3f}", f"{q[6]:.3f}", f"{ge2:,} ({100 * ge2 / n:.3f}%)", f"{q[-1]:.3f}"])
            rows = [r for r in self.rows.values() if r["camera"] == cam]
            for group, name in [(rows[:20], "targeted"), (rows[20:], "rank-spaced")]:
                subsets.append([cam + " " + name, len(group), f'{median(r["models"]["trf"]["q"] for r in group):.3f}',
                                f'{median(r["tv_pct"] for r in group):.2f}%', f'{median(r["lag_r"] for r in group):+.3f}',
                                *[sum(r["verdict"] == flag for r in group) for flag in reversed(SHADES)]])
        table(142, ["Block", "Rows & cols", "Screened", "Frames", "Median Q", "99th pct Q", "Q at least 2", "Maximum Q"], full)
        table(218, ["Sample", "Pixels", "Median Q", "Median TV", "Median lag", "Close", "Inspect", "Large mismatch"], subsets)
        for x, descriptions in [(M, [
                ("What the curves show",
                 "Bars count samples in 1 ADU bins after median centering and clipping. The line gives the frame count times the fitted density. The model uses a common width, symmetric offsets and separate side weights. The second fitting pass retries selected cases with new starting values."),
                ("How the bins contribute",
                 "r = (observed - fitted) / sqrt(observed + 1). Weighted SSE sums r squared. Q divides SSE by the number of bins minus 2, 5 or 8 parameters for 1G, 3G or 5G. Observed weights, clipping and model selection make Q descriptive. A formal chi-square test would need calibration."),
                ("How to read a residual pattern",
                 "Lag correlates consecutive residual bins. Long runs of the same sign suggest a shape mismatch. Total variation (TV) is half the sum of absolute differences between observed and fitted probabilities, integrating over bins and including probability beyond either end.")]),
                (RIGHT, [
                ("How the sample was selected",
                 "Per camera, take the highest 10 Q values, then the 10 highest remaining SSE values. From the rest, take 80 evenly spaced Q ranks, including both ends. The plots use the refined GPU trust-region fit. The companion CSV gives both ranks and all six solver results."),
                ("How to interpret the flags",
                 "Large mismatch means Q reaches 2 or absolute r reaches 5. Inspect starts at Q of 1.5, absolute r of 4 or 1% outside the grid. Other curves get Close overlay. These are review thresholds. Uncertain flags relative error above 20% for a non-center parameter. Bound flags an active limit."),
                ("How to interpret peaks",
                 "Modes count distinct maxima of the summed fit inside the grid. Shared peaks match within 4 ADU in the 80% and 20% frame subsets after smoothing. The full fit uses both subsets. Consistency helps assess shape, but it cannot establish a physical switching process.")])]:
            for y, (heading, text) in zip((331, 411, 491), descriptions):
                self.text(x, y, heading, 11.5, TEAL, BOLD)
                self.paragraph(x, y + 16, text, size=10.1, leading=12.8, lines=4)
        self.c.showPage()

    def preview(self):
        self.text(M, 31, "RTN    /    C4 AND C5", 12, TEAL, BOLD)
        self.text(W - M, 31, "Refined GPU trust region     /     Sensor coordinates (row, column)", 10, INK, BOLD, "right")
        self.key(56)
        for i, key in enumerate(("C4-020", "C4-011", "C5-048", "C5-001")):
            self.chart(self.rows[key], (M, RIGHT)[i % 2], 70 + 246 * (i // 2))
        self.line(M, 553, W - M, 553)
        self.text(M, 572, "Signed residuals appear below each fit. Dotted lines mark +2 and -2. Short ticks above each histogram mark peaks shared by both frame subsets.", 9.5, MUTED)
        self.c.showPage()
        self.c.save()

    def render(self):
        self.overview()
        self.c4()
        self.c5()
        self.methods()
        self.plates()
        self.c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/singular/reports"))
    parser.add_argument("--preview", type=Path, help="Optional one-page PDF for the four-plot thumbnail")
    args = parser.parse_args()
    out = args.out
    data = json.loads((out / "residual-data.json").read_text())
    Atlas(out / "RTN-residual-atlas.pdf", data).render()
    if args.preview:
        Atlas(args.preview, data).preview()


if __name__ == "__main__":
    main()
