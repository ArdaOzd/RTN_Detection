# RTN_Detection
Automatic detection and characterization of random telegraph noise in sCMOS sensors

- The notebooks retain historical results for the published datasets.
- Set the input directories or ordered manifest to analyze your own acquisition.
- Datasets might be uploaded later.


The notebooks and `python -m rtn` share a bounded CPU pipeline for FITS input,
normality screening, and mixture fitting. See the [CPU analysis guide](docs/rtn-cpu-analysis.md)
for input ordering, dither replay, local verification, and FEL batch invocation.

Use the [modular RTN analyzer](NEW_CODES/analyzer.md) to compose a reader, initial
classifier, fitter, refit selectors, visualizer and run logger. The
[main script](NEW_CODES/main.py) also selects the Phoebe resources and can
replay an experiment from its saved settings and numerical checksums.

The [paper-block solver comparison](NEW_CODES/solver_benchmark.md) covers allocation-aware CPU fitting, GPU trust region, Adam, Levenberg–Marquardt and variable projection on C4 and C5.
