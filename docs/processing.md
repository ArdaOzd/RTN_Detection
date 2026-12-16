# Processing statistics

[results/processing.jsonl](../results/processing.jsonl) is the shared record for FEL and Phoebe. Each physical line is one JSON object. The three row types separate the scientific question, the reservation and the work done inside it.

| Kind | Identity | What to count |
| --- | --- | --- |
| `experiment` | `experiment_id` | One study across sites and retries. Its status summarizes its attempts. |
| `job` | `run_id` | One allocation or array element. Sum reservations and scheduler usage here. |
| `run` | `run_id`, optional parent `job_id` | One measured process, replay or explicitly named submeasurement. Compare process times here. |

All IDs are UUIDv7. A child's `job_id` is the parent job's `run_id`. `replay_of` identifies an earlier recorded run. A new attempt always gets a new ID. Keep the same experiment ID for the entire study, including runs on a second server. Never reuse a scheduler number as a public identifier.

## Estimate walltime

**Read only the last 5–10 physical lines for estimates**, before filtering. The command defaults to 10. It seeks from the end without parsing the older rows.

```sh
python3 -m scripts.processing_stats stats fel replay --last 5
python3 -m scripts.processing_stats stats fel fit-refine --kind run --camera c5 --method adam
python3 -m scripts.processing_stats stats phoebe fit --kind run --cpus 4
```

Match site, stage, method, input type, camera, scale, candidate count and hardware. Check commits for changes to the measured code. Use the measured range and sample count. A single time is a pilot. Exclude failures from successful timings and treat a timeout as a lower bound. If the window has no suitable example, size a small scheduled pilot. Keep the [six-CPU limit and shared capacity rules](../AGENTS.md#heavy-processing-on-phoebe-and-fel) even for an older measurement with more workers.

Use job elapsed time to size a similar reservation. If building a new job from process times, add sequential phases, account for overlap, then include setup, input, verification, output and a margin. Queue wait is separate. Avoid adding stage timings to a process that already includes those stages. For total reserved CPU-hours use the sum of `cpus * reserved_s / 3600` across jobs. Compute GPU-hours separately using `gpus`. Actual walltime across overlapping jobs requires their time intervals.

## Start and identify work

Run from the repository root. Set site-specific values in the ignored [checkout configuration](../.config.example). Commit the implementation before scheduling. Confirm the execution checkout uses that commit. Keep a private code snapshot if any source changed.

```sh
export RTN_EXPERIMENT_ID="$(python3 -m scripts.processing_stats id)"
export RTN_SUBMITTED_COMMIT="$(git rev-parse HEAD)"
```

Set that same value on the other server. Carry it into the batch environment explicitly. The [analyzer](../codes/modular/analyzer.md) passes it to both schedulers with `--submit`, registers the job and names its stdout and stderr with the job UUID. Without an explicit ID, an independent submission starts a new experiment. Use an explicit ID to group submissions.

- The analyzer writes IDs to `run.json` and a single-run `processing.jsonl` beside it. Replaying a receipt with IDs creates a separate run. Keep both receipts.
- The block benchmarks, paired analyzer driver and RTN stages launched through `codes.modular.cluster exec --allocated` record their own measurements. Repeated commands inside a reservation share its job UUID. A benchmark process includes startup when the external process timer is available.
- For other submissions, register **each** job number or array element immediately after the scheduler accepts it, including jobs that may never start. Use the same experiment ID inside the allocation. Wrap any uninstrumented command there. Do not wrap an already instrumented process a second time.

```sh
# On the submission host, using the number returned by PBS or Slurm
python3 -m scripts.processing_stats register "$NUMBER" --stage verify \
    --note "Allow time to read and compare both archives."

# Inside the CPU allocation, for an otherwise untracked verification
python3 -m scripts.processing_stats run --stage verify --workload "Artifact verification" \
    --note "Measure archive reads separately from solver time." -- python3 -m codes.singular.verify_results --report "$REPORT_FILE"
```

Replace the example payload with the actual verification command. Supply known `--camera`, `--method`, `--frames`, `--images-read`, `--blocks`, `--pixels` and `--candidates` where applicable. Use `--gpu` for a GPU command in a GPU allocation. For a new Python workflow, use `with rtn.tracking.track(stage, note, gpu=...) as row`, add measured counts to the row and include `rtn.processing.public_ids(row)` in its outputs. The context records failures without exception text.

### Recheck an optimization study

Export `RTN_SUBMITTED_COMMIT` from the submitting checkout and pass it to the allocation. If two arms use different revisions, pin each arm separately and keep the experiment UUID the same. The pipeline, screening benchmarks, study seal and optimization verifiers check their own execution revision. The cold block benchmark requires the variable before launch. The analyzer checks the submitted revision when starting a pinned scheduled fit. Once tracking starts, a dirty or mismatched checkout leaves a failed receipt. For the pipeline, also export `RTN_JOB_ID` with the registered job UUID. Choose a fresh destination under `RESULTS_ROOT` for each output.

Use the tracked [study seal](../scripts/seal_study.py) for large inventories and exact comparisons in a registered CPU allocation. It uses the same [integrity checks](../scripts/analysis_integrity.py) as the standalone diagnostic. Give the inputs absolute paths. The full inventories contain private filenames and stay on the data volume.

```sh
python3 -m codes.modular.cluster exec --allocated cpu scripts.seal_study \
    "checks/$RTN_EXPERIMENT_ID/$RTN_JOB_ID" --include inputs "$INPUT_TREE" \
    --pair matched "$BEFORE_TREE" "$AFTER_TREE"
```

For a standalone `analysis_integrity` diagnostic on a large tree, use the `processing_stats run` wrapper above inside a CPU allocation. Put the report outside the inspected trees under `RESULTS_ROOT`, then link it to the printed run UUID with `processing_stats link`. A seal comparison requires matching archive bytes. For comparisons with historical data, use the site-specific verifier.

- [FEL](../scripts/verify_fel_optimization.py) checks both C4 and C5 across six fitters. Both measured arms must match the historical initial, refined and trial archive SHA-256 values for each pair.
- [Phoebe](../scripts/verify_phoebe_optimization.py) compares arrays with the same site's history. Decisions, fitted parameters and trial outcomes must agree. The two roundoff exceptions are the AD statistic within eight spacings at the frame count and six CPU trial seed-score fields within the [historically observed bounds](../results/modular/phoebe-optimization-20261215/README.md#what-is-identical) of 1.71 × 10⁻¹³ for C4 and 1.82 × 10⁻¹² for C5. Both exceptions require finite differences. Archive hashes and bitwise differences remain visible. These limits apply only to verification of this study.

Both verifiers check the recorded recipe against the effective fit and refinement settings. FEL also checks that paired runtime versions agree. The tracked Phoebe comparison requires the historical hashes in the [solver manifest](../results/singular/solver-study-20261212/manifest.json) and independent screening receipts tied to the measured inputs. To repeat a particular fit, use its [original run receipt](../results/README.md#replay-an-optimization-fit).

For a timing comparison, keep the same ordered inputs, fitter, environment and grant. Change one setting or revision per comparison. For example, compare `RTN_GPU_LOOKAHEAD=0` and `RTN_GPU_LOOKAHEAD=1` using the same launch command. To isolate process reuse, compare the sum of two single-input pipeline calls with one two-input call using `pipeline.json`'s `elapsed_s` in both arms. Verify each matching acquisition's numerical outputs before interpreting the times. The [December measurements](../results/modular/fel-optimization-20261215/README.md#matched-fits) bundle several changes and include different interpreter startup costs. They cannot establish an individual speedup for each change.

## Find logs and results

Use the experiment, job or run UUID anywhere an artifact needs to refer to its origin. Name standalone files with the UUID or include it in their metadata, captions or companion manifest. For multi-run reports, give each row its own IDs. Keep the commit in the report or link to its matching ledger row.

```sh
python3 -m scripts.processing_stats lookup "$RUN_UUID"
python3 -m scripts.processing_stats link "$RUN_UUID" report "$REPORT_FILE"
python3 -m scripts.processing_stats link "$RTN_EXPERIMENT_ID" comparison "$COMPARISON_FILE"
```

Lookup searches exact IDs across the ledger, independent of the estimate window. On the execution host, `RESULTS_ROOT/.processing/by-id/<uuid>/` contains private relative links to the corresponding results, receipt, job logs and children where available. Use a short public role such as `plot-c5` for each additional file or directory. Existing roles cannot silently point to a different file. Retain the index with the private results and preserve relative layout when moving them. Use a new role when a new report supersedes an old one.

## Collect and commit

Collect on each server while job accounting remains available. The private spool under `RESULTS_ROOT/.processing/` holds local scheduler handles and one current receipt per attempt. It stays outside Git. Only the public JSONL export travels between checkouts. Use fresh export names.

```sh
python3 -m scripts.processing_stats collect runs/processing-export.jsonl
# In the integrating checkout, after transferring and reviewing the exports
python3 -m scripts.processing_stats merge runs/processing-export.jsonl
python3 -m scripts.processing_stats validate
git add -- results/processing.jsonl
python3 -m scripts.processing_stats validate --staged
python3 scripts/check_git_artifacts.py
```

Merge multiple exports in one command when runs refer to one another. A standalone local analyzer receipt can be merged directly. Merge synthesizes experiment rows and updates each UUID in place. Stale active receipts cannot replace terminal results. Investigate conflicting terminal values and keep the original evidence. Check failed and unfinished attempts for the actual reason. Use a short instructional note without paths, account names, raw errors or private identifiers. Add reviewed, compact evidence paths relative to the repository. Commit the ledger with the study. Never commit the spool, machine configuration, FITS inputs, private manifests, arrays or large results.

## Reading a row

| Fields | Meaning |
| --- | --- |
| `site`, `scheduler`, `date`, `started_utc`, `finished_utc` | Public site label, scheduler and observed dates or timestamps. The UUID timestamp records ID creation. |
| `commit`, `source_dirty`, `submitted_commit` | Execution checkout and changes under codes, rtn or scripts. Submission can differ. The analyzer also stores file hashes. A legacy `component_commit` identifies only the named implementation. |
| `stage`, `workload`, `camera`, `method`, `cohort` | Scope for comparison, including prepared, raw, held-out and synthetic work. |
| `frames`, `images_read`, `blocks`, `pixels`, `candidates` | Input frame count, actual FITS frames read, spatial regions, spatial pixels or synthetic traces, and selected pixels. Prepared fits read zero FITS images. A 256 × 256 block has 65,536 spatial pixels regardless of frame count. |
| `status`, `end_reason`, `exit_code`, `note` | Outcome and a brief sizing or replay lesson. A failed job can contain successful measurements. Live experiment status reflects the most severe recorded attempt once all attempts finish. |
| `reserved_s`, `queue_s`, `elapsed_s`, `input_s`, `prepare_s`, `fit_s`, `refine_s` | Wall limit, queue delay, elapsed time and measured phases in seconds. |
| `cpus`, `cpu_s`, `avg_cpus`, `cpu_pct` | Logical grant, CPU-seconds, average busy CPUs and percentage of the grant. Child rows can repeat the grant for context. |
| `workers`, `threads_per_worker`, `processes`, `peak_threads` | Worker configuration and native thread limit, then sampled concurrent process and thread peaks for new Linux runs. Historical process counts may describe sequential invocations as specified in the note. |
| `ram_mib`, `peak_ram_mib`, `ram_metric`, `ram_sample_ms` | Requested memory, measured peak, metric and sampling interval. Linux tree RSS at nominal 1 s includes shared pages more than once. PBS memory, Slurm maximum task RSS and historical PSS have different scopes. |
| `gpus`, `gpus_used`, `gpu_model`, `gpu_avg_pct`, `gpu_peak_pct`, `gpu_sample_ms`, `vram_mib`, `peak_vram_mib` | GPU grant, observed use, device model, device utilization, interval and capacity or peak device memory. Block benchmarks sample at 250 ms. General monitoring samples at nominal 1 s when a single allocated device can be identified. |
| `key`, `evidence` | Stable legacy name and retained repository evidence. |

An omitted field means unavailable or inapplicable. CPU-only runs have no GPU utilization or VRAM. Prefer scheduler accounting for total charges and process measurements for comparisons. Short peaks can fall between samples. Terminated runs can have a job duration without a process duration.

## Historical evidence

The initial import covers six studies on FEL and Phoebe. The [importer](../scripts/import_processing_history.py) verifies optional archived metadata against tracked manifests. `backfill` only adds previously unknown keys. Existing UUIDs remain unchanged. Preserve archived data and checksums. Historical entries use study dates and the best available ordering within each study. Same-day cross-site completion order is unknown. The latest FEL records use PBS finish offsets and analyzer times.

Use `key` with `evidence` to locate the original study, camera, solver, arm or allocation. The original reports predate UUIDs. To generate a linked copy of the FEL report and CSV without changing the frozen evidence, run the following command.

```sh
python3 -m scripts.report_block_benchmark results/modular/fel-blocks-20261214 --output runs/linked-report
```

## FEL verification on 14 December 2026

Experiment `01a274cc-e38f-763c-944a-baaa2314dbed` verified the PBS submission, output links, numerical artifact checks and scheduler readback on clean commit `e973b4d601c3e3e1d080f2e24d47abbba1195168`. Job `01a274cd-1f2c-70c7-9de6-6394dd6348cd` ran process `01a274cd-2204-7748-a08e-20c60df1697d`. The six-pixel fixture is useful for checking the workflow. Exclude it from camera performance estimates.

To repeat, use a fresh experiment ID and output directory, configure `CPU_MEMORY=1G` in the private configuration and generate a temporary frame-first NPY with NumPy. Keep it outside Git.

```python
import numpy as np

stack = np.random.default_rng(42).normal(200, 4, (200, 2, 3)).round()
stack[::3] += 30
np.save("synthetic.npy", stack)
```

Pass the absolute fixture path as `$INPUT` to `python3 -m codes.modular.main "$INPUT" "$OUTPUT" --sensor c4 --method cpu --submit --cpus 1 --time 00:01:00`. Collect after exit. Verify the run directory with `RunLogger.verify` and check its IDs against the exported receipts and scheduler logs. The original process fit six candidates. PBS rounded CPU time to zero whole seconds while the process measured 0.110 CPU-seconds.
