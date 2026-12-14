# RTN detection in sCMOS sensors

RTN detects and characterizes random telegraph noise in camera acquisitions. The [modular analyzer](codes/modular/analyzer.md) reads ordered images, screens pixels with dithered Anderson–Darling, fits candidate histograms, selects pixels for refinement and records the run for replay.

## Repository layout

| Directory | Contents |
| --- | --- |
| [codes/modular](codes/modular/) | Current analyzer, interchangeable components, fitters and batch jobs |
| [codes/singular](codes/singular/) | Earlier procedural implementation for reproducing and comparing results |
| [rtn](rtn/) | Shared CPU library and [headless CPU workflow](docs/rtn-cpu-analysis.md) |
| [notebooks](notebooks/) | Historical C4 and C5 analyses with their saved outputs |
| [results](results/) | [Reproduction guide](results/README.md), reports, checksums and small comparison records |
| [scripts](scripts/), [tests](tests/), [docs](docs/) | Utilities, regression checks and project documentation |

## Run the analyzer

Start in the checkout root with Python 3.11 or newer. In a new checkout, create an isolated CPU environment and a private copy of the configuration. Skip existing setup steps on a configured server. On a shared cluster, set up dependencies and run analyses inside the appropriate allocation.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
(umask 077 && cp -n .config.example .config)
git config --local core.hooksPath .githooks
python3 scripts/verify_results_archive.py --compact
```

Set `PYTHON=.venv/bin/python` and choose the input and result roots in `.config`. Use `SCHEDULER=pbs` on FEL or `SCHEDULER=slurm` on Phoebe. Set the site's queue names, limits and optional GPU environment there. The CPU requirements do not install CUDA or PyTorch. The configured analyzer selects the resource profile from the fitter.

For example, with a private ordered FITS manifest called `c4.json` under `DATA_ROOT`, submit a CPU run. After it completes, replay it into a fresh directory.

```sh
.venv/bin/python -m codes.modular.main c4.json c4-first --sensor c4 --submit
.venv/bin/python -m codes.modular.main c4.json c4-check --replay c4-first --submit
```

Omit `--submit` inside an existing grant or for a small local CPU check with `SCHEDULER=local`. The [main script](codes/modular/main.py) also accepts a frame-first NPY stack, a paper tile or a prepared directory. Use [the analyzer guide](codes/modular/analyzer.md) for composition, plots and GPU runs.

For FEL pixel traces, see [first-block sequence arrays](docs/sequence-stacks.md). Each `*_1q1b.npy` holds the top-left 256 × 256 block with frames on the last axis. The guide covers memory mapping and conversion to the analyzer's frame-first layout.

## Evidence and development

The [processing ledger](results/processing.jsonl) links experiments, reservations and individual run timings across FEL and Phoebe. Follow the [UUID and accounting guide](docs/processing.md) to estimate a job from the latest 5–10 lines, find a result or record a new experiment.

The [FEL block benchmark](results/modular/fel-blocks-20261214/README.md) measures FITS reading, AD and all six fitters on the same 256 × 256 camera regions. Open the [interactive comparison](results/modular/fel-blocks-20261214/report.html) to include or exclude the shared input cost.

The [solver study](codes/modular/solver_benchmark.md) compares six methods on C4 and C5. The [modularity study](codes/modular/analyzer_performance.md) checks the direct and composed pipelines. Full acquisitions and large numerical results live outside Git. A clone contains the compact evidence needed to check a restored archive.

Work on `feature/<topic>` or `experiment/<topic>` following [AGENTS.md](AGENTS.md). Use `python -m unittest discover -s tests` for the CPU regression suite in a test environment. CUDA-specific checks require the matching runtime and allocation.
