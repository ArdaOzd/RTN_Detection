# What the three RTN fitters can tell us

12 December 2026

The corrected fitters represent **the same set of histogram shapes**. The solver changes how efficiently they find a good fit. The weight coordinates change which adjustments are easy to make. Physical interpretation depends on how the sensor samples the signal.

This comparison uses the matched 1G, 3G and 5G experiments. They share a width across components, symmetric positions around a central level, independent side weights, and the same weighted residuals and bounds. The archived notebooks also differed in binning, objectives and review rules. Those historical outputs cannot isolate a solver effect. [Shared model](../codes/modular/common_fit.py#L56) · [Historical comparison](phoebe-gpu-migration-report.md#the-cpu-result-to-reproduce)

## What each solver exploits

**CPU.** The bounded trust-region solver uses analytical derivatives to estimate how each histogram bin responds to each parameter. It can account for correlations, such as a broader center mimicking extra weight in nearby peaks. This is a useful property for a small fit with two to eight unknowns. Overlapping components can still leave parameters poorly determined. [CPU fit](../codes/modular/cpu_fit.py#L31) · [Coleman and Li, SIAM Journal on Optimization](https://doi.org/10.1137/0806023) · [Transtrum et al., Physical Review E](https://doi.org/10.1103/PhysRevE.83.036701)

**Both GPU variants.** Adam adapts each parameter's step using the history of gradients and squared gradients. Here every update uses the whole histogram for a pixel, and independent fits run in parallel. In stellar spectroscopy, Liang et al. found that Adam required more iterations, yet GPU batching cut the time for ten million spectra from 48 hours for CPU curve fitting to 7 hours. The Gpufit study separately demonstrated GPU acceleration with the same Levenberg–Marquardt solver on both devices. These results establish two routes to higher throughput. The reported speedups are specific to those experiments. [GPU fit](../codes/modular/gpu_fit.py#L86) · [Liang et al., The Astrophysical Journal](https://doi.org/10.3847/1538-4357/ae1446) · [Przybylski et al., Scientific Reports](https://doi.org/10.1038/s41598-017-15313-9)

## Does estimating the central weight add information?

Consider a 3G fit with 2% left, 95% center, and 3% right.

| Coordinates | Quantities the optimizer adjusts | How the same curve is recovered |
|---|---|---|
| CPU and implicit GPU | Left 0.02 and right 0.03 | Center equals 1 − 0.02 − 0.03 |
| Explicit GPU, w₀ | Center 0.95 and relative side shares 0.40 and 0.60 | Split the remaining 0.05 into 0.02 and 0.03 |

For any nonzero total side weight $s$, set $w_0=1-s$ and $r_i=w_i/s$. The inverse is $w_i=(1-w_0)r_i$. The fractions sum to one, giving the same number of independent weights in both representations. Both can attain the same minimum under the shared bounds. This follows directly from the [two weight transformations](../codes/modular/gpu_fit.py#L22). A related use of products of group and conditional weights appears in [Malsiner-Walli et al., Eq. 4](https://doi.org/10.1080/10618600.2016.1200472).

**The tradeoff is sensitivity.** Explicit w₀ lets an optimizer change the total side probability while preserving the left/right split. When the center contains 99.9% of the probability, moving the left share from 40% to 60% changes its absolute weight by only 0.02 percentage points. At zero side weight the split is indeterminate. Reparameterization can therefore change convergence, even though the possible predictions agree. The two GPU runs also used different learning rates, 0.017 and 0.015, so their differences cannot be attributed to the weight choice alone. [GPU settings](../codes/modular/gpu_fit.py#L15) · [Transtrum et al.](https://doi.org/10.1103/PhysRevE.83.036701)

**Direct weights have a mathematical advantage for a different solver.** With centers and width fixed, the predicted density is $\phi_0+\sum_i w_i(\phi_i-\phi_0)$, where each $\phi$ is a Gaussian evaluated at the bin centers. The best feasible weights can be found by a convex bounded linear least-squares solve. Repeating that inner solve while searching only over positions and width is called variable projection. It reduces the 5G nonlinear search from eight variables to four. It has been studied in spectroscopy. Its speed and accuracy for these RTN tiles remain untested. [Sima and Van Huffel, Journal of Computational and Applied Mathematics](https://doi.org/10.1016/j.cam.2006.03.025)

## What the central weight means in a CMOS sensor

One trap can produce three readout levels. In correlated double sampling, a binary trap can occupy the same state at both reads or change in either direction. Subtraction gives 0, −Δ or +Δ. In that ideal case, the central weight measures the probability that the two sampled states match. Both empty–empty and occupied–occupied contribute to it. Chao et al. observed unequal side peaks and cases with one side peak missing. Their later model predicts five possible levels from one trap under a particular four-sample readout. Applying either interpretation to C4 or C5 requires knowing the readout timing. [Chao et al., Sensors 2017, Figs. 7–9](https://doi.org/10.3390/s17122704) · [Chao et al., Sensors 2019, Fig. 17](https://doi.org/10.3390/s19245447)

**The central weight w₀ alone cannot identify dwell times.** Shuffling the frames preserves every bin while changing how long a signal stays at each level. To estimate an RTN time constant, Chao et al. varied the interval between reads in a CMOS sensor. Puglisi and Pavan used a factorial hidden Markov model to estimate trap amplitudes and dwell times from ordered traces in resistive memory. Adapting that method to these cameras would require modelling how each recorded pixel value combines samples and checking whether the cadence resolves the transitions. [Chao et al., Sensors 2017, §5](https://doi.org/10.3390/s17122704) · [Puglisi and Pavan, ECTI Transactions 2014](https://doi.org/10.37936/ecti-eec.2014121.170814)

The paper lists correlated double sampling for C4 and advanced error correction for C5. This makes the single-trap example particularly relevant to C4. The C5 readout description alone leaves the mechanism producing its peaks unresolved. [Camera comparison, Table 1](https://arxiv.org/pdf/2505.24540#page=3)

## How much did the choice matter here?

On C5, explicit w₀ gave 1.68% lower total held-out weighted squared error than implicit weights before refinement and 0.24% higher error afterward. After refinement all three recovered the correct mixture order on 109 of 132 known-order C5 controls and 84 of 132 C4 controls. CPU finished first on C4, implicit GPU on C5. The comparison supports a workload-dependent speed advantage and shows why a single ranking of physical RTN accuracy would be misleading. [Measured results](../results/paper_tile_results.md) · [Control and pixel comparisons](../results/singular/report.html)

For C5, refined implicit GPU error was 0.035% below CPU. A paired spatial bootstrap gave a 95% percentile interval for GPU relative to CPU from −0.097% to +0.021%. I matched all 2,853 held-out coordinates, used each method's selected family's held-out weighted error and resampled 256 nonoverlapping 16 × 16 spatial blocks with replacement, in pairs across methods. I seeded the NumPy default random generator once at 20261212. For each of 10,000 draws I calculated the ratio of summed errors minus one. Using 32 × 32 blocks gave a similar range. This measures sensitivity to the sampled region within one tile. Screening and binning used the entire acquisition. Independent camera acquisitions would be needed to assess generalization. [Held-out data and checksums](../results/singular/result-manifest.json)
