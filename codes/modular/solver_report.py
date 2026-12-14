"""Generate a self-contained, offline comparison of the verified paper-tile solvers."""

import argparse
from html import escape
from pathlib import Path

from .compare_data import read_json


NAMES = {
    "cpu": "CPU trust region",
    "adam": "Adaptive Adam",
    "fused": "Fused Adam",
    "trf": "GPU trust region",
    "lm": "GPU LM",
    "varpro": "Variable projection",
}

STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#142d37;background:#f5f6f1;font:16px/1.53 -apple-system,BlinkMacSystemFont,Arial,sans-serif}
main{width:min(1140px,94%);margin:38px auto 80px}
header{border-top:5px solid #143d44;padding:22px 0 14px}
h1{font:500 clamp(32px,5vw,56px)/1.07 Georgia,serif;letter-spacing:-.03em;margin:12px 0}
h2{font-size:23px;margin:29px 0 10px;letter-spacing:-.02em}
h3{margin:18px 0 8px}p{margin:8px 0 16px;max-width:85ch}
a{color:#006651;text-underline-offset:3px}small,.note{font-size:14px;color:#425d63}
.kicker{font-size:13px;font-weight:700;letter-spacing:.13em;color:#006651}
label{cursor:pointer;display:inline-block;border:1px solid #98acaa;padding:9px 14px;margin:0 6px 6px 0}
input{position:absolute;opacity:0}
input:checked+label{background:#143d44;color:white;border-color:#143d44}
input:focus-visible+label{outline:3px solid #be5419;outline-offset:3px}
section{display:none}
.frame{overflow-x:auto;background:white;border-bottom:1px solid #afbfbd}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:15px;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-top:1px solid #dfe7e4;padding:10px 12px}
th:first-child,td:first-child{text-align:left}
thead th{background:#e5ebe8;color:#284749;font-size:13px}
tbody tr:hover{background:#f0f9f4}
table[aria-label="Fit time"] td:nth-child(2){width:31%;min-width:132px}
.bar{background:#13765f;height:13px;border-radius:1px;min-width:2px}
.cpu{background:#6f7d83}.trf{background:#006ca1}.lm{background:#995027}
details{border-top:1px solid #aebdbb;padding:12px 0;margin-top:24px}
summary{font-weight:bold;cursor:pointer}
footer{margin-top:24px;padding-top:12px;border-top:2px solid #143d44}
@media print{body{background:white}section{display:block;break-before:page}label,input{display:none}
table{font-size:11px}th,td{padding:5px}main{width:100%}.frame{overflow:visible}}
"""


def table(head, rows, title):
    cells = "".join(f'<th scope="col">{escape(item)}</th>' for item in head)
    body = []
    for name, *values in rows:
        rest = "".join(f"<td>{value}</td>" for value in values)
        body.append(f'<tr><th scope="row">{name}</th>{rest}</tr>')
    return (f'<div class="frame"><table aria-label="{escape(title)}"><thead><tr>{cells}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def pct(value):
    if not value:
        return "0"
    if abs(value) < .0001:
        return f"{value:+.2g}"
    return f"{value:+.4f}"


def panel(summary, camera, number):
    runs = [r for r in summary["runs"] if r["camera"] == camera and r["round"] == number]
    if {r["method"] for r in runs} != set(NAMES):
        raise ValueError("Incomplete report panel")
    cpu = next(r for r in runs if r["method"] == "cpu")
    slowest = max(r["total_seconds"] for r in runs)
    times, labels, validation, resources, controls = [], [], [], [], []
    details = summary["details"][f"{camera}_r{number}"]
    for row in sorted(runs, key=lambda r: r["total_seconds"]):
        method = row["method"]
        name = NAMES[method]
        seconds = row["total_seconds"]
        bar = f'<div class="bar {method}" style="width:{100 * seconds / slowest:.3f}%"></div>'
        times.append([name, bar, f"{seconds:.2f}", f'{cpu["total_seconds"]/seconds:.2f}×',
                      f'{row["n"]/seconds:,.0f}', f'{row["seconds"]:.2f}'])
        labels.append([name, *(f'{row[k]:,}' for k in ("g1", "g3", "g5", "label_changes", "binary_changes")),
                       f'{details[method]["family_sse"]["5"]["rank_deficient"]:,}'])
        interval = f'{pct(row["lower_pct"])} to {pct(row["upper_pct"])}' if method != "cpu" else "Reference"
        validation.append([name, f'{row["heldout_sse"]:,.3f}', pct(row["delta_pct"]), interval])
        controls.append([name, f'{row["exact_family"]} / {row["family_n"]}', row["tp"], row["fp"], row["tn"], row["fn"]])
        resources.append([name, row["host_cpus"], f'{row["cpu_pct"]:.1f}%', f'{row["peak_pss_mib"]:,.0f}',
                          *(["—"] * 3 if row["gpu_pct"] is None else [
                              f'{row["gpu_pct"]:.1f}%', f'{row["gpu_peak_pct"]:.0f}%', f'{row["gpu_peak_mib"]:,.0f}'])])
    old = summary["previous"][camera]
    oldcpu, oldadam = [sum(old[key][f"r{i}"]["seconds"] for i in range(1, number+1))
                       for key in ("cpu", "gpu_codes")]
    stage = "initial fit" if number == 1 else "initial fit plus frozen refinement"
    region = "999 frames · rows and columns 0–255" if camera == "c4" else "10,000 frames · rows and columns 256–511"
    pieces = [
        f'<section id="{camera}r{number}"><h2>{camera.upper()} · {stage}</h2>',
        f'<p>{region} · {cpu["n"]:,} screened candidates</p>',
        table(["Full block", "Elapsed time", "Total s", "Speed vs CPU", "Pixels/s", "Stage s"], times, "Fit time"),
        f'<p class="note">The original CPU took {oldcpu:.2f} s and original implicit Adam took {oldadam:.2f} s. '
        'Total includes process startup, fits, scoring and writes. Stage time covers just the selected round. '
        'All runs reuse the same screen and histograms.</p>',
        '<h2>Which pixels changed?</h2>',
        table(["Solver", "1G", "3G", "5G", "Family changes", "RTN changes", "5G rank loss"], labels, "Detection"),
        '<p class="note">Changes compare individual pixels to CPU in this round. The RTN decision groups 3G and 5G '
        'together. Rank loss counts all 5G fits with unavailable covariance, including unselected fits.</p>',
        f'<h2>Withheld frames · {cpu["heldout_n"]:,} pixels</h2>',
        table(["Solver", "Weighted SSE", "Change (%)", "Paired 95% interval (%)"], validation, "Prediction"),
        '<p class="note">Lower error is better. Each solver selects the family on training frames. We score that '
        'fit on withheld frames, conditional on full-acquisition screening, clipping and binning. The interval '
        'resamples 16 × 16 spatial patches 5,000 times within this block.</p>',
        '<h2>Known states · 216 controls</h2>',
        table(["Solver", "Exact family", "True +", "False +", "True −", "False −"], controls, "Controls"),
        '<p class="note">The family score uses controls with a defined 1G, 3G or 5G target. Positive and negative '
        'counts apply the shared Anderson–Darling screen to all controls.</p>',
        '<h2>Resource use in this stage</h2>',
        table(["Solver", "CPUs", "CPU use", "PSS MiB", "GPU mean", "GPU peak", "GPU MiB"], resources, "Resources"),
        '<p class="note">CPU use divides process-tree CPU seconds by assigned CPUs × elapsed seconds. Memory columns '
        'show sampled peaks. GPU activity samples include startup and CPU diagnostics. Short kernels can fall '
        'between samples. These percentages do not measure theoretical GPU throughput.</p>',
    ]
    differences = details["trf"]["trf_differences"]
    if differences:
        entries = []
        for difference in differences:
            cpu_fit, gpu_fit = difference["cpu"], difference["trf"]
            entries.append([", ".join(map(str, difference["sensor_coords"])),
                            f'{cpu_fit["label"]}G', f'{gpu_fit["label"]}G',
                            f'{cpu_fit["bic3"]:.3f}', f'{cpu_fit["bic5"]:.3f}', f'{gpu_fit["bic5"]:.3f}',
                            "yes" if gpu_fit["pass5"] else "no"])
        pieces.extend(['<details><summary>Trust-region disagreements by zero-based sensor coordinate</summary>',
                       table(["Row, column", "CPU", "GPU", "CPU 3G BIC", "CPU 5G BIC", "GPU 5G BIC", "GPU 5G passed"],
                             entries, "Trust-region discrepancies"), '</details>'])
    return "".join(pieces) + "</section>"


def render(root):
    summary = read_json(root / "summary.json")
    sweep = read_json(root / "sweep.json")["measurements"]
    caps = (512, 1024, 2048, 4096)
    widths = []
    for camera in ("c4", "c5"):
        for method in ("trf", "fused", "adam"):
            times = {row["cap"]: row["wall_seconds"] for row in sweep
                     if row["sensor"] == camera and row["method"] == method}
            widths.append([camera.upper(), NAMES[method], *(f"{times[cap]:.3f}" for cap in caps)])
    sweep_table = table(["Block", "Solver", *(f"{cap:,}" for cap in caps)], widths, "5G batch timings")
    versions = (("c4", 1), ("c5", 1), ("c4", 2), ("c5", 2))
    styles, tabs, panels = [], [], []
    for camera, number in versions:
        key = f"{camera}r{number}"
        styles.append(f"#show{key}:checked~#{key}{{display:block}}")
        checked = "checked" if key == "c5r2" else ""
        stage = "initial" if number == 1 else "refined"
        tabs.append(f'<input type="radio" name="view" id="show{key}" {checked}>'
                    f'<label for="show{key}">{camera.upper()} · {stage}</label>')
        panels.append(panel(summary, camera, number))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>RTN solver comparison</title>
<style>{STYLE}{''.join(styles)}</style><main><header><div class="kicker">RTN / PHOEBE · 12 DEC 2026</div>
<h1>Gaussian fits on the paper blocks</h1>
<p>Six solvers, two 256 × 256 regions and the same measured pixel histograms. Select a camera and fitting round.</p>
</header>{''.join(tabs)}{''.join(panels)}
<details><summary>5G batch-size sweep · seconds per full block</summary>
<p>Each column caps the number of pixels per batch. Within a batch the longest histogram is at most 20% wider
than the shortest. Each timing includes packing, device transfers and fitting after warm-up. It excludes CPU
covariance calculation. Adaptive Adam here uses a 256-update timing probe. GPU trust region and fused Adam
use their full budgets. Compare caps within each row.</p>{sweep_table}</details>
<footer><a href="summary.csv">Download measurements</a> · <a href="summary.json">Fit diagnostics</a> ·
<a href="checks/study.json">Initial checks</a> · <a href="checks/refined.json">Refinement checks</a> ·
<a href="sweep.json">Batch timings</a></footer></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    folder = parser.parse_args().root
    (folder / "report.html").write_text(render(folder), encoding="utf-8")
