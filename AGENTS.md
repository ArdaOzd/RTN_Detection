# Repository instructions

At task start, run `python3 scripts/check_project_memory.py`, then read [MEMORY.md](MEMORY.md) in-process. Return only non-sensitive facts needed for the task. Recheck changeable details against the relevant host, code, or official documentation when they affect the task.

For MetaCentrum login, data transfer, storage, PBS jobs, and software or services, start with the [local MetaCentrum guide](docs/metacentrum/README.md). Verify current queue limits, service availability, and policies using its official links when they affect the task.

Before finishing work that changes or discovers a durable fact, result, decision, or preference that future agents need, update the relevant memory entry. Replace superseded facts in place. Date the change and link to evidence or name the check and its scope. Record explicit user preferences with their scope and label inferences as such. Keep routine logs and transient job status out of the file.

## Branches and integration

- Use `dev` for integration. Start each feature from current `dev` in `feature/<topic>`. Make its bug fixes, tests and follow-up changes on the related feature branch. If it has already merged, start a fresh `feature/<topic>-<fix>` from current `dev`.
- Use `experiment/<topic>` for trials. Bring validated changes and compact evidence into the corresponding feature branch. Leave discarded prototypes on their experiment branches.
- Verify each meaningful change and commit only the files for that change. Merge tested feature branches into `dev`. Preserve existing results and unrelated work. Push only when explicitly requested.

## Code and result layout

- Keep the procedural implementation in `codes/singular/` and the composable analyzer in `codes/modular/`. Put shared CPU code in `rtn/`, notebooks in `notebooks/`, utilities in `scripts/` and tests in `tests/`.
- Prefer FEL for new runs. Keep machine-specific paths, interpreters, queues and resource profiles in the checkout's ignored `.config`. Document portable settings in [.config.example](.config.example).
- Use a new directory under `RESULTS_ROOT` for each run. Keep raw FITS images, private manifests, arrays, large reports and scratch files outside Git. Store reviewed, compact evidence under `results/{singular,modular}/<study>/`. Follow the [retention and replay guide](results/README.md). Preserve ordered inputs outside Git, the code revision, settings, seeds, environment, checksums and replay instructions.
- Enable the repository hook with `git config --local core.hooksPath .githooks` on new clones without custom hooks. Run `python3 scripts/check_git_artifacts.py` on staged changes. The hook rejects FITS, generated archives, private configuration and individual results over 10 MiB. Keep previous result manifests and reports intact.

## Heavy processing on Phoebe and FEL

Run every heavy task inside a scheduler allocation on the system doing the work. Use Slurm on Phoebe and OpenPBS on FEL (`cpuq` for CPU-only work, `workq` for GPU work). This includes large scans, preprocessing, benchmarks and analysis. Keep unscheduled login sessions for lightweight checks and submission.

**Reserve at most six logical CPUs per job or array task unless the user explicitly requests more for that run.** This includes host CPUs for GPU jobs. Request fewer when sufficient. Check the effective request before submission, including settings inherited from old profiles. Do not split work across jobs to bypass the limit.

1. **Size each job.** For estimates read **only the latest 5–10 physical lines** of [the processing ledger](results/processing.jsonl). Use `python3 -m scripts.processing_stats stats fel fit-refine --last 10` with the actual site and stage. Check workload, hardware, commit, concurrency, failures and timeouts. If there is no comparable measurement, run a small scheduled pilot. Budget for setup, I/O, saving results and a reasonable margin.
2. **Leave capacity for others.** Before submitting or scaling up, check live limits, contention and all of the user's running and queued jobs on that system. Include interactive sessions and array tasks across queues. Check each job and the combined peak demand of jobs that could overlap. Throttle arrays, stagger jobs or reduce concurrency to avoid monopolizing CPUs, memory, GPUs or shared I/O. On FEL, reserve the sole GPU only for stages that need it and avoid tying it up with back-to-back jobs.
3. **Stay within the grant.** Cap workers and nested library threads to the allocation. Monitor elapsed time, memory and CPU/GPU utilization, release idle resources promptly and adjust subsequent requests using those measurements.

### Processing ledger and provenance

Follow the [processing guide](docs/processing.md) on **every server** for every experiment, allocation, array task, attempt, replay and verification, including failed, cancelled and timed-out work.

- Before submission, mint one UUIDv7 with `python3 -m scripts.processing_stats id` and set `RTN_EXPERIMENT_ID` to that value for the whole experiment on all sites. Give each job and process its own fresh UUIDv7. Use automatic analyzer tracking or register and wrap other workloads as described in the guide.
- Run committed code. Record the **actual execution checkout's full Git SHA** and source changes at startup. Check for drift from submission. Keep exact source evidence for dirty runs. Never infer a revision from a later checkout or an identical result.
- Carry the IDs through scheduler logs, manifests, receipts, output directories, plots, CSV exports and reports. Use `processing_stats link` for additional artifacts. Use `lookup` for an exact UUID. The tail limit is for sizing only.
- Collect final scheduler accounting promptly on the execution host. Review the public export, merge it into [results/processing.jsonl](results/processing.jsonl), validate and commit it with the study. Keep one current line per experiment, job and run. Preserve earlier UUIDs. Include workload counts, status, reason, usage, limits and a brief sizing note. Count reservations once per job. Never commit private indexes, scheduler handles, raw logs or host paths.

### Image acquisition reporting

Every benchmark, analysis and verification report using images must include the source image folder and exposure time (s) for each camera and acquisition. **Always report measured sensor temperature (°C) and cooler setpoint (°C) together**, with separate labels in the same row or sentence. Include all four fields in the chat summary even when linking a report. Use the shareable acquisition folder name without a private host path. For prepared arrays or histograms, trace the inputs back to the original image folder.

Verify values against the FITS headers or a matching acquisition inventory. Report each distinct exposure time. For each cooler setpoint, give the measured sensor temperature or its range if readings vary. State which frames were sampled if coverage is partial. Keep both temperature labels and mark any missing value as unavailable. Never infer values from folder names or substitute the setpoint for a measurement.

### Resource reporting

Always include resource statistics in progress updates about runs and in the final report for each benchmark, analysis or scheduled workload. Summarize them in chat even when a detailed report is linked.

- Give the process and worker counts, native threads per worker, peak observed threads if available, reserved logical CPUs, CPU time, average CPUs used and utilization as a percentage of the grant. Distinguish a configured limit from an observed count.
- Give GPUs requested and used, model, mean and peak utilization, reserved RAM and peak usage, and available or reserved VRAM and peak usage. Identify the memory metric and sampling interval. For CPU-only jobs mark GPU metrics as inapplicable.
- Report the requested walltime limit and actual elapsed walltime per job or stage and in total. Separate solver time from setup, input, verification, replay and failed attempts. Identify overlap, queue time and end-to-end elapsed time where available. Keep CPU-hours and GPU-hours separate from walltime.
- Retain sanitized scheduler accounting and process measurements with the study. Mark missing figures as unavailable. Never substitute a request or a limit for measured usage.

### Shared compute capacity

The [2026-12-14 inventory and queue limits](MEMORY.md#hosts-and-schedulers) describe shared capacity. Recheck availability and account limits before sizing a job.

| System | Physical CPU cores and scheduler slots | Scheduler RAM per node | GPUs |
| --- | --- | --- | --- |
| Phoebe CPU nodes | 20 nodes × 64 cores (128 Slurm CPUs each). The `cpu` batch partition covers 17 of them, or 1,088 cores and 2,176 slots. | 503 GiB | None |
| Phoebe GPU nodes | 2 nodes × 64 cores (64 Slurm CPUs each) | 2,015 GiB | 8 × A100 80 GB per node, 16 total |
| FEL | 1 shared node with 8 cores (16 PBS CPUs) | 60.4 GiB | 1 × RTX 4090 24 GB |

## Sensitive data

Never print or display sensitive data, including in terminal output, tool calls and results, logs, chat, or reports. Never write sensitive data to project memory or any other agent memory. Use presence checks, status checks, or redacted placeholders when they suffice.

When editing project memory, use placeholders for accounts, private hosts, and machine-specific paths. Run `python3 scripts/check_project_memory.py --staged` before committing a memory edit. The check reports line numbers and finding types. Review the content in-process for sensitive values outside the configured patterns.
