# Reproducing RTN results

Git carries the portable evidence for each study. A complete reconstruction also requires the ordered acquisition or the frozen prepared inputs. Keep those data and full output archives on approved storage. A digest identifies a file and cannot recover missing bytes.

| Study | Evidence in this checkout | Required external material |
| --- | --- | --- |
| Paper tiles and two fitting rounds | [Results](paper_tile_results.md), [manifest](singular/result-manifest.json), [report configuration](singular/report-config.json) | The matching C4 and C5 tile archives, frame manifests, frozen metadata and prepared or fitted files for rendering |
| Six-solver comparison | [Methods and replay](../codes/modular/solver_benchmark.md), [summary](singular/solver-study-20261212/summary.csv), [manifest](singular/solver-study-20261212/manifest.json) | The same frozen paper preparation, controls and reference runs |
| Residual study | [Atlas](singular/reports/RTN-residual-atlas.pdf), [explorer](singular/reports/explorer.html), [derivation](../codes/modular/residual_findings.md) | The archived fit and histogram arrays to extract the scores again |
| Procedural versus modular timing | [Method](../codes/modular/analyzer_performance.md), [CPU](modular/analyzer-20261214/cpu-check.json), [GPU](modular/analyzer-20261214/trf-check.json) | The original raw tiles for CPU and the frozen prepared histograms for GPU |
| FEL camera benchmarks | [Timing and scientific checks](modular/fel-blocks-20261214/README.md), [offline comparison](modular/fel-blocks-20261214/report.html), [resource accounting](modular/fel-blocks-20261214/resources.md), [measurements](modular/fel-blocks-20261214/summary.csv) | Frozen preparations for fitting, matching input manifests and first-quadrant FITS for reading and screening |
| FEL first-block arrays | [Conversion, checks and accounting](modular/sequence-stacks-20261214/README.md) · [Reader and replay](../docs/sequence-stacks.md) | Individual first-quadrant frames and private ordered conversion manifests |
| FEL optimization | [Measured changes and replay](modular/fel-optimization-20261215/README.md), [reservation sweep](modular/fel-optimization-20261215/README.md#changing-the-reservation), [PBS accounting](modular/fel-optimization-20261215/resources.md) | Ordered paper tiles, original top-left stacks and conversion receipts, frozen preparations and private run inventories |
| Phoebe verification | [Timing and numerical checks](modular/phoebe-optimization-20261215/README.md), [cross-site comparisons](modular/phoebe-optimization-20261215/cross-site.csv), [Slurm accounting](modular/phoebe-optimization-20261215/resources.md) | Original paper and solver archives, matched preparations and private inventories from both sites |
| Final FEL and Phoebe benchmark | [All six fitters](modular/final-benchmark-20261216/README.md), [offline comparison](modular/final-benchmark-20261216/report.html), [timing and replay IDs](modular/final-benchmark-20261216/runs.csv), [jobs](modular/final-benchmark-20261216/jobs.csv) | Same ordered paper preparations and metadata, same-site environment and hardware for exact numerical replay |
| Individual pixel noise fits | [Findings and residuals](modular/noise-distributions-20261217/README.md), [checks and replay](modular/noise-distributions-20261217/replay.md) | Ordered paper tiles, full prepared counts and archived FEL CPU labels. The offline viewers use the private all-exposure fit bundles |

## Replay an optimization fit

The [FEL receipts](modular/fel-optimization-20261215/receipts/) cover 62 completed fits and the [Phoebe receipts](modular/phoebe-optimization-20261215/receipts/) cover 25. Each directory has a separate `checksums.sha256`. The original December 15 manifests remain frozen. The interrupted FEL attempt remains in the processing ledger and has no completed fit to replay.

Choose a completed `run_id` in the site's `profiles.json`. Its `receipts/<run_id>/run.json` records the source commit under `revision.commit`, the preparation under `input`, the recipe and the expected archive digests. Restore the exact prepared directory, including its original metadata. Set `PREPARED` to its absolute path and `RUN_UUID` to the chosen ID. From the repository root, use a fresh destination and follow the [submission and accounting guide](../docs/processing.md). For example, for FEL use

```sh
STUDY="$PWD/results/modular/fel-optimization-20261215"
python3 -m codes.modular.main "$PREPARED" "replays/$RUN_UUID" \
    --replay "$STUDY/receipts/$RUN_UUID" --submit
```

For Phoebe, set `STUDY` to the Phoebe study directory. When checking the original implementation, submit from a separate checkout of the recorded revision and keep `STUDY` pointing to the checkout containing the receipts. Replay checks all three numerical archive hashes. It does not recreate pipeline scheduling or measure the original throughput.

## Check a clone or restored archive

The [FEL study](modular/fel-blocks-20261214/) has its own [checksums](modular/fel-blocks-20261214/checksums.sha256). From the repository root, `python3 scripts/verify_results_archive.py --compact` checks the versioned evidence against [archive-index.json](archive-index.json). Run `python3 scripts/verify_results_archive.py` with the full archives restored under `results/singular/`. It verifies sizes and SHA-256 digests for both historical inventories and reports missing or altered files. A Git-only checkout is expected to fail this second check.

The [original replay notes](paper_tile_replay.md) and [paper results](paper_tile_results.md) are preserved byte for byte because the manifest hashes them. They describe the original cluster layout. In this checkout use `codes.singular` for the older Python modules, `results/singular/` for the former `NEW_CODES/results/` and `results/singular/reports/` for the former `output/pdf/`. The singular baseline comes from `ab8ec48` with package, report-path and scheduler changes. Check out the recorded historical revisions in a separate workspace for an exact source comparison.

Keep the frozen reference on Phoebe or restore a verified copy on the target server. Set `REFERENCE` to that workspace in the private configuration. The original paper tiles have their own recorded ordering. A different crop directory or a newly sorted list cannot substitute for them.

To reconstruct the offline paper report from a complete archive, run these commands inside a CPU allocation. The destination is separate from the preserved copy.

```sh
mkdir -p runs/paper-report
python -m codes.singular.render_report --config results/singular/report-config.json --output runs/paper-report/report.html
python -m codes.singular.verify_results --report runs/paper-report/report.html
```

## Retain a new study

Use the [processing guide](../docs/processing.md) from the first submission. Keep experiment, job and run UUIDs and the as-run commit with each result, log and report. Merge sanitized receipts into [processing.jsonl](processing.jsonl) and include it in the study commit.

1. Use a clean, committed source revision. Freeze input order with a private manifest using relative names. Keep the original frames or verified lossless stack, the exact manifest bytes and any reused preparation on durable storage. Keep custom classifier and selector source with the experiment.
2. Run the [analyzer](../codes/modular/analyzer.md) into a fresh `RESULTS_ROOT` subdirectory. Save the environment versions and retain the whole directory outside Git. Call `RunLogger.verify(out)` before archiving. Include `prepared=source` for reused inputs.
3. For each published run, copy the verified `run.json` into `results/modular/<study>/<run>/`. Review it for private fields, especially custom settings. Add a short replay command, input identifier and source revision. List only these reviewed files in [the allowlist](.gitignore). Keep existing study checksums frozen. Preserve full outputs when replay is stochastic or depends on unavailable hardware.
4. To replay from the receipt alone, supply the original source and pass the absolute receipt directory to `--replay`. Relative replay paths use `RESULTS_ROOT`. The analyzer checks input identity and the SHA-256 of every numerical archive. Timing and other runtime metadata naturally change. A different software environment, compression implementation or GPU can also change numerical bytes.
