# RTN_Detection
Automatic detection and characterization of random telegraph noise in sCMOS sensors

- .ipynb files are saved together with the results for our datasets.
- Please adjust the base image folder paths to try it on your datasets.
- Datasets might be uploaded later.


The notebooks and `python -m rtn` share a bounded CPU pipeline for FITS input,
normality screening, and mixture fitting. See the [CPU analysis guide](docs/rtn-cpu-analysis.md)
for input ordering, dither replay, local verification, and FEL batch invocation.
