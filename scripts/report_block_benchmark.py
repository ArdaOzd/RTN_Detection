"""Render the 14 December FEL study from the archived timing and quality records."""

import argparse
import csv
import json
from pathlib import Path

from scripts.benchmark_blocks import BLOCKS, METHODS, gpu_summary
from rtn.processing import LEDGER, public_ids, read as ledger_rows


NAMES = {"cpu": "CPU trust region", "trf": "GPU trust region", "lm": "GPU LM",
         "varpro": "Variable projection", "adam": "Adaptive Adam", "fused": "Fused Adam"}


def read(path):
    return json.loads(path.read_text())


def peak_mib(result, field):
    observed = (result[phase]["resources"].get(field) for phase in ("initial", "refined"))
    return max((value / 2**20 for value in observed if value is not None), default=None)


def collect(root, *, historical_ids=False):
    history = {}
    if historical_ids:
        if root.resolve() != (LEDGER.parent / "modular/fel-blocks-20261214").resolve():
            raise ValueError("Only the frozen December benchmark can use its historical IDs")
        history = {r["key"]: r for r in ledger_rows() if "key" in r}
    evidence = read(root / "comparison.json")["cameras"]
    comparison = read(root / "cross-site.json")
    rows = []
    for camera in BLOCKS:
        ref = evidence[camera]["prepared"]
        screen = read(root / camera / "screening.json")
        parity = read(root / camera / "parity.json")
        if (not parity["raw_match"] or any(set(item["differences"]) - {"ad"} or
                item["missing"] or item["extra"] for item in parity["archives"].values())):
            raise ValueError("Reconstructed screening inputs differ")
        if screen["raw_sha256"] != ref["raw_sha256"] or screen["candidate_count"] != ref["candidate_count"]:
            raise ValueError("Screening input mismatch")
        start = screen["fits_seconds"] + screen["preparation_seconds"]
        cpu = read(root / camera / "cpu/timing.json")["seconds"]
        for method in METHODS:
            result = evidence[camera]["runs"][method]
            timing = read(root / camera / method / "timing.json")
            ids = public_ids(timing) or public_ids(result)
            if history:
                ids = public_ids(history[f"fel-blocks-20261214-{camera}-{method}"])
            if public_ids(result) and public_ids(result) != ids:
                raise ValueError("Benchmark and timing UUIDs disagree")
            if result["status"] != "verified" or timing["exit_code"] or result["vs_cpu"]["status"] != "compared":
                raise ValueError("Missing or inconsistent comparison")
            gpu = timing.get("gpu", {})
            if method != "cpu" and gpu_summary(root / camera / method / "gpu.csv") != gpu:
                raise ValueError("Stored GPU summary differs from samples")
            seconds = timing["seconds"]
            metric = result["vs_cpu"]["refined"]
            labels = metric["decisions"]["final"]
            count = result["refined"]["class_counts"]["final"]
            rows.append(dict(
                camera=camera, method=method, frames=ref["frame_count"], candidates=ref["candidate_count"],
                read_s=screen["fits_seconds"], prepare_s=screen["preparation_seconds"],
                initial_s=result["stages"]["fit"]["seconds"], refine_s=result["stages"]["refine"]["seconds"],
                process_s=seconds, fit_speedup=cpu / seconds,
                estimated_total_s=start + seconds, total_speedup=(start + cpu) / (start + seconds),
                host_cpus=timing["cpus"], cpu_s=timing["cpu_seconds"],
                cpu_grant_pct=100 * timing["cpu_seconds"] / (seconds * timing["cpus"]),
                peak_pss_mib=peak_mib(result, "process_tree_peak_pss_bytes"),
                root_peak_pss_mib=peak_mib(result, "root_process_peak_pss_bytes"),
                root_peak_rss_mib=peak_mib(result, "root_process_peak_rss_bytes"),
                gpu_mean_pct=gpu.get("mean_pct"), gpu_peak_pct=gpu.get("peak_pct"),
                gpu_peak_mib=gpu.get("peak_memory_mib"), samples=gpu.get("samples"),
                single=count["1"], three=count["3"], five=count["5"], unavailable=count["0"],
                vs_cpu_family=labels["family_changes"], vs_cpu_binary=labels["binary_changes"],
                vs_cpu_weighted_sse_pct=metric["scores"]["weighted_sse"]["selected"]["percent_change"],
                vs_prior_family=comparison[camera][method]["refined"]["changed_family"], **ids))
    # Keep the frozen CSV schema when there are no root-only measurements.
    if all(r["root_peak_pss_mib"] is None and r["root_peak_rss_mib"] is None for r in rows):
        for row in rows:
            del row["root_peak_pss_mib"], row["root_peak_rss_mib"]
    return rows


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#142d34;font:16px/1.5 system-ui,sans-serif}
main{max-width:1170px;margin:auto;padding:3rem 4%}header{border-top:5px solid #12353a;padding-top:1rem}
h1,h2,h3{line-height:1.2;letter-spacing:-.03em}h1{font-size:clamp(2rem,4vw,3rem);margin:.65rem 0}
h2{font-size:1.45rem;margin-top:2rem}h3{margin:0 0 .4rem}p{max-width:88ch;margin:.7rem 0}
.kicker,small{color:#385963;font-weight:600}.kicker{letter-spacing:.1em;font-size:.8rem}
label{cursor:pointer;display:inline-block;padding:.55rem .95rem;border:1px solid #6b898a;border-radius:6px;margin:.3rem .1rem .5rem 0}
input{position:absolute;opacity:0}input:checked+label{background:#12353a;color:white}
input:focus-visible+label{outline:3px solid #d88a29}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,395px),1fr));gap:1rem}
article,.scroll{background:white;border:1px solid #d5dfdd;border-radius:10px;padding:1.2rem}
.row{margin-top:1rem}.nums{font-variant-numeric:tabular-nums;float:right;font-weight:600}
.bar{height:9px;display:block;background:#e6eeed;margin-top:.25rem;border-radius:3px}
.bar i{display:block;height:100%;background:#16746c;border-radius:3px}.bar i.base{background:#647b89}
#fit:checked~.cards .total,#total:checked~.cards .fit{display:none}
.scroll{overflow-x:auto;padding:.45rem}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:.86rem;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:.55rem .65rem;border-bottom:1px solid #dce5e4}
th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:white}
th{color:#40616a}tr:nth-child(6) td{border-bottom:2px solid #82999b}
.note{font-size:.92rem;color:#3c5960}footer{margin-top:2rem;border-top:1px solid #aebfbd;padding-top:1rem}
@media(max-width:520px){main{padding-top:1.5rem}.row,label{font-size:.83rem}article{padding:.95rem}}
"""


def chart(camera, rows):
    data = [r for r in rows if r["camera"] == camera]
    info = data[0]
    content = [f'<article><h3>{camera.upper()}</h3>',
               f'<small>{info["frames"]:,} frames · {info["candidates"]:,} candidates</small>',
               f'<p>Read {info["read_s"]:.2f} s · Prepare {info["prepare_s"]:.2f} s</p>']
    for mode, seconds in (("fit", "process_s"), ("total", "estimated_total_s")):
        fastest = max(row[mode + "_speedup"] for row in data)
        content.append(f'<div class="{mode}">')
        for row in sorted(data, key=lambda x: x[seconds]):
            speed = row[mode + "_speedup"]
            kind = "base" if row["method"] == "cpu" else ""
            content.append(f'<div class="row"><span class="nums">{row[seconds]:.2f} s · {speed:.2f}×</span>'
                           f'{NAMES[row["method"]]}<span class="bar"><i class="{kind}" '
                           f'style="width:{100 * speed / fastest:.3f}%"></i></span></div>')
        content.append("</div>")
    return "".join(content) + "</article>"


def table(rows, columns):
    head = "".join(f"<th>{name}</th>" for name, _, _ in columns)
    body = []
    for row in rows:
        cells = "".join(f'<td>{format(row[k], fmt) if row[k] is not None else "—"}</td>' for _, k, fmt in columns)
        body.append(f'<tr><td>{row["camera"].upper()} · {NAMES[row["method"]]}</td>{cells}</tr>')
    return f'<div class="scroll"><table><thead><tr><th>Solver</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def render(rows):
    references = ""
    if any("run_id" in row for row in rows):
        references = "<h2>Processing records</h2>" + table([dict({"job_id": None}, **r) for r in rows], [
            ("Experiment UUID", "experiment_id", ""), ("Job UUID", "job_id", ""),
            ("Run UUID", "run_id", "")])
    memory = [("RAM (MiB)", "peak_pss_mib", ".0f")]
    memory_note = "RAM is the sampled process-tree\npeak proportional set size."
    if "root_peak_rss_mib" in rows[0]:
        memory = [("Tree PSS (MiB)", "peak_pss_mib", ".0f"), ("Root PSS (MiB)", "root_peak_pss_mib", ".0f"),
                  ("Root RSS (MiB)", "root_peak_rss_mib", ".0f")]
        memory_note = ("Tree PSS is the peak proportional set size across the observed process tree. "
                       "Root peaks cover only the analyzer when its children could not be enumerated.")
    if "root_peak_rss_mib" in rows[0] or any(row["peak_pss_mib"] is None for row in rows):
        memory_note += " A dash marks an unavailable measurement."
    times = table(rows, [("Fit (s)", "initial_s", ".2f"), ("Refine (s)", "refine_s", ".2f"),
                         ("Process (s)", "process_s", ".2f"), ("CPU grant %", "cpu_grant_pct", ".1f"),
                         *memory, ("GPU mean %", "gpu_mean_pct", ".1f"),
                         ("GPU peak %", "gpu_peak_pct", ".0f"), ("VRAM (MiB)", "gpu_peak_mib", ".0f")])
    labels = table(rows, [("1G", "single", ","), ("3G", "three", ","), ("5G", "five", ","),
                          ("Family Δ", "vs_cpu_family", ","), ("Binary Δ", "vs_cpu_binary", ","),
                          ("Weighted SSE Δ %", "vs_cpu_weighted_sse_pct", "+.5f"),
                          ("Prior family Δ", "vs_prior_family", ",")])
    fastest = [min((r for r in rows if r["camera"] == c), key=lambda r: r["process_s"]) for c in BLOCKS]
    changed = sum(row["vs_cpu_family"] for row in fastest)
    binary = sum(row["vs_cpu_binary"] for row in fastest)
    prior = sum(row["vs_prior_family"] for row in rows)
    if fastest[0]["method"] == fastest[1]["method"]:
        headline = f'{NAMES[fastest[0]["method"]]} finished fastest on both camera blocks.'
    else:
        headline = " ".join(f'{NAMES[r["method"]]} finished fastest on {r["camera"].upper()}.' for r in fastest)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTN · FEL camera benchmarks</title><style>{STYLE}</style><main>
<header><div class="kicker">FEL / 14 DEC 2026 / 256 × 256 PIXELS PER CAMERA</div>
<h1>RTN fitting on the RTX 4090</h1>
<p>{headline}
Across the two fastest runs, {changed} family decisions and {binary} binary decisions differed from CPU.
Across all solvers, {prior} final family decisions differed from the corresponding Phoebe runs.</p></header>
<h2>Speed relative to the CPU</h2>
<p class="note">Select the measured solver process or add the shared FITS, screening and histogram times.
Bars show speedup within each camera. A longer bar is faster.</p>
<input id="fit" type="radio" name="mode" checked><label for="fit">Fit + refine</label>
<input id="total" type="radio" name="mode"><label for="total">Including input · estimate</label>
<div class="cards">{chart('c4', rows)}{chart('c5', rows)}</div>
<h2>Where the time went</h2>
{times}
<p class="note">CPU grant is the percentage of assigned CPU time used. {memory_note} GPU activity and device memory were sampled every 250 ms throughout the
process, including startup. Fit and refinement exclude process startup and other overhead.</p>
<h2>Pixel decisions after refinement</h2>
{labels}
<p class="note">Family Δ counts differences from the FEL CPU choice of 1G, 3G or 5G.
Binary Δ counts moves between 1G and either multi-component family. Prior family Δ compares each
solver to its own earlier Phoebe result. Lower weighted squared error means a closer fit to the
same training counts. This comparison does not measure held-out accuracy or physical RTN states.</p>
{references}<footer><strong>Measurement scope</strong><p>One full run per method on each fixed block.
C4 covers rows and columns 0–255. C5 covers 256–511. All runs used the original ordered frames and
the same frozen histograms. CPU runs used eight logical CPUs. GPU runs used one RTX 4090 and four
host CPUs. The input estimate adds separately measured serial preparation once per method.
Run-to-run variability and queue time are excluded.</p></footer></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--output", type=Path, help="New directory for an ID-linked copy of the archived report")
    args = parser.parse_args()
    folder = args.output or args.evidence
    rows = collect(args.evidence, historical_ids=bool(args.output) and
                   args.evidence.resolve() == (LEDGER.parent / "modular/fel-blocks-20261214").resolve())
    if args.output:
        folder.mkdir(parents=True, exist_ok=False)
    with (folder / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "report.html").write_text(render(rows), encoding="utf-8")
