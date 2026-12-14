"""One independent, bounded FP64 Adam optimization per CUDA warp.

Lanes evaluate histogram bins in parallel. The first P lanes each own one
parameter, both Adam moments and the best physical parameter seen so far.
The entire update and stopping loop stays on device. No batch-wide barriers
or gradient tapes are required.
"""

from dataclasses import dataclass
import ctypes
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from .fitting import Adam
from .common_fit import score_fit
from .gpu_fit import DEFAULT_MAX_STEPS, DEFAULT_PATIENCE, DEFAULT_STOP_REL, LEARNING_RATES


_SOURCE = r"""
constexpr int S = FAMILY - 1;
constexpr int P = S + S / 2 + 2;
constexpr double BIG = 1.7976931348623157e308;
#ifndef LANES
#define LANES 32
#endif
constexpr int K = (P + LANES - 1) / LANES;

// An XOR reduction leaves the same scalar on every lane. In particular,
// all lanes take the same patience/termination branch.
__device__ double all_sum(double v) {
    #pragma unroll
    for (int delta = LANES / 2; delta > 0; delta >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, delta);
    return v;
}

__device__ double evaluate(const double *x, const double *y, const double *w,
                           int bins, const double *a, double *gradient) {
    double mass = 1, total = 0, partial[P] = {};
    for (int j = 0; j < S; ++j) mass -= a[j];
    double sigma = a[P - 1];
    double scale = 1 / (2.5066282746310002 * sigma);
    for (int k = threadIdx.x; k < bins; k += LANES) {
        double row[P] = {};
        double density = 0, central = 0;
        #pragma unroll
        for (int j = 0; j < FAMILY; ++j) {
            double offset = 0, amplitude = mass;
            int shift = S + 1 + (j - 1) / 2;
            double sign = j % 2 ? -1 : 1;
            if (j) {
                offset = sign * a[shift];
                amplitude = a[j - 1];
            }
            double z = ((x[k] - a[S]) - offset) / sigma;
            double profile = exp(-0.5 * z * z) * scale;
            double component = amplitude * profile;
            double dc = component * z / sigma;
            density += component;
            row[S] += dc;
            row[P - 1] += component * (z * z - 1) / sigma;
            if (j) {
                // A side mass also removes that mass from the central lobe.
                row[j - 1] = profile - central;
                row[shift] += sign * dc;
            } else central = profile;
        }
        double residual = (density - y[k]) * w[k];
        total += residual * residual;
        #pragma unroll
        for (int i = 0; i < P; ++i)
            partial[i] += (2 * residual * w[k]) * row[i];
    }
    #pragma unroll
    for (int i = 0; i < P; ++i) {
        double g = all_sum(partial[i]);
        if (threadIdx.x == i % LANES) gradient[i / LANES] = g;
    }
    return all_sum(total);
}

extern "C" __global__ void fit(const double *grid, const double *target, const double *weights,
                               const double *starts, const double *lower, const double *upper,
                               double *out, int bins, int nstarts, int max_steps, int patience,
                               double stop_rel, double lr) {
    int id = blockIdx.x, row = id / nstarts, base = row * bins, lane = threadIdx.x;
    double lo[K], span[K], u[K], first[K] = {}, second[K] = {}, best[K] = {};
    __shared__ double a[P];
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        int i = j * LANES + lane;
        if (i < P) {
            lo[j] = lower[row * P + i];
            span[j] = upper[row * P + i] - lo[j];
            double v = (starts[id * P + i] - lo[j]) / span[j];
            u[j] = v < 0 ? 0 : v > 1 ? 1 : v;
        }
    }

    int wait = 0;
    double best_loss = BIG, reference = BIG, beta1 = 1, beta2 = 1;
    for (int step = 0; step <= max_steps; ++step) {
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            int i = j * LANES + lane;
            if (i < P) a[i] = lo[j] + span[j] * u[j];
        }
        __syncwarp();
        double gradient[K] = {};
        double loss = evaluate(grid + base, target + base, weights + base, bins, a, gradient);
        bool finite = isfinite(loss);
        if (finite && loss < best_loss) {
            best_loss = loss;
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                int i = j * LANES + lane;
                if (i < P) best[j] = a[i];
            }
        }
        if (finite && (step == 0 || reference - loss > stop_rel * fmax(1., reference))) {
            wait = 0;
            reference = loss;
        } else ++wait;

        if (!finite || wait >= patience || step == max_steps) {
            double *result = out + id * (P + 3);
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                int i = j * LANES + lane;
                if (i < P) result[i] = best[j];
            }
            if (lane == 0) {
                result[P] = best_loss;
                result[P + 1] = !finite ? -1 : wait >= patience ? 1 : 0;
                result[P + 2] = step + 1;
            }
            return;
        }

        beta1 *= 0.9;
        beta2 *= 0.999;
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            int i = j * LANES + lane;
            if (i < P) {
                double g = gradient[j] * span[j];
                first[j] += (1. - 0.9) * (g - first[j]);
                second[j] = 0.999 * second[j] + (1. - 0.999) * g * g;
                double denom = sqrt(second[j]) / sqrt(1 - beta2) + 1e-8;
                double v = u[j] - lr / (1 - beta1) * first[j] / denom;
                u[j] = v < 0 ? 0 : v > 1 ? 1 : v;
            }
        }
        __syncwarp();
    }
}
"""


def _check(code, action):
    if code:
        raise RuntimeError(f"CUDA {action} failed with code {code}")


@lru_cache(maxsize=None)
def _kernel(device_index, family):
    """Compile once per CUDA device/family, targeting Torch's active device."""
    import torch

    driver = ctypes.CDLL("libcuda.so.1")
    version = torch.version.cuda.split(".")[0]
    soname = f"libnvrtc.so.{version}"
    try:
        rtc = ctypes.CDLL(soname)
    except OSError:
        site = Path(torch.__file__).resolve().parent.parent
        rtc = ctypes.CDLL(str(site / "nvidia" / "cuda_nvrtc" / "lib" / soname))

    major, minor = torch.cuda.get_device_capability(device_index)
    options = (ctypes.c_char_p * 3)(
        b"--std=c++14", f"--gpu-architecture=sm_{major}{minor}".encode(), f"-DFAMILY={family}".encode()
    )
    program = ctypes.c_void_p()
    _check(rtc.nvrtcCreateProgram(ctypes.byref(program), _SOURCE.encode(), b"adam.cu", 0, None, None),
           "program creation")
    try:
        size = ctypes.c_size_t()
        if rtc.nvrtcCompileProgram(program, len(options), options):
            rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        _check(rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)), "code size query")
        code = ctypes.create_string_buffer(size.value)
        _check(rtc.nvrtcGetCUBIN(program, code), "code generation")
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(program))
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(driver.cuModuleLoadData(ctypes.byref(module), code), "module load")
    _check(driver.cuModuleGetFunction(ctypes.byref(fn), module, b"fit"), "kernel lookup")
    return driver, fn


def _launch(case, rows, device, starts, max_steps, patience, stop_rel, learning_rate):
    import torch

    with torch.cuda.device(device):
        inputs = [torch.as_tensor(np.ascontiguousarray(array[rows]), dtype=torch.float64, device=device)
                  for array in (case.x, case.y, case.weights, case.starts[:, :starts], case.lower, case.upper)]
        params = case.starts.shape[-1]
        output = torch.empty((len(rows), starts, params + 3), dtype=torch.float64, device=device)
        driver, fn = _kernel(output.device.index, case.family)
        args = [ctypes.c_void_p(t.data_ptr()) for t in (*inputs, output)]
        args.extend(ctypes.c_int(i) for i in (case.x.shape[1], starts, max_steps, patience))
        args.extend(ctypes.c_double(v) for v in (stop_rel, learning_rate))
        argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
        stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        _check(driver.cuLaunchKernel(fn, len(rows) * starts, 1, 1, 32, 1, 1, 0, stream, argv, None),
               "Adam launch")
        return output.cpu().numpy()


def fit_case(case, *, device="cuda", max_steps=DEFAULT_MAX_STEPS, patience=DEFAULT_PATIENCE,
             stop_rel=DEFAULT_STOP_REL, max_starts=None, learning_rate=LEARNING_RATES["gpu_codes"],
             dtype="float64", score=score_fit):
    """Fit all selected starts. The actual prediction count equals total_nfev.

    The dense estimate assumes all starts remain in the batch until the
    longest-running start finishes, including slots for ineligible rows.
    """
    if dtype != "float64" or str(device).split(":")[0] != "cuda":
        raise ValueError("Fused Adam requires FP64 on CUDA")
    for value in (max_steps, patience, max_starts if max_starts is not None else 1):
        if not isinstance(value, (int, np.integer)) or not 1 <= value < 2**31 - 1:
            raise ValueError("Require positive integer max_steps, patience and max_starts")
    if learning_rate is None:
        learning_rate = LEARNING_RATES["gpu_codes"]
    if not math.isfinite(learning_rate) or learning_rate <= 0 or not 0 < stop_rel < 1:
        raise ValueError("Require positive finite learning rate and 0 < stop_rel < 1")
    n, starts, p = case.starts.shape
    if (case.family, p) not in ((1, 2), (3, 5), (5, 8)) or starts == 0:
        raise ValueError("Unexpected family or start dimensions")
    if (case.x.ndim != 2 or case.x.shape[0] != n or case.y.shape != case.x.shape
            or case.weights.shape != case.x.shape or case.lower.shape != (n, p)
            or case.upper.shape != (n, p) or case.eligible.shape != (n,)):
        raise ValueError("Inconsistent case dimensions")

    if max_starts is not None:
        starts = min(starts, int(max_starts))
    rows = np.flatnonzero(case.eligible)
    params = np.full((n, p), np.nan)
    status = np.full(n, -2, dtype=np.int16)
    nfev = np.zeros(n, dtype=np.int32)
    total = np.zeros(n, dtype=np.int64)
    index = np.full(n, -1, dtype=np.int16)
    attempted = np.zeros(n, dtype=np.int16)
    converged = np.zeros(n, dtype=np.int16)
    dense = np.zeros(n, dtype=np.int64)
    if len(rows):
        trials = _launch(case, rows, device, starts, max_steps, patience, stop_rel, learning_rate)
        costs, statuses, evaluations = trials[:, :, p:].transpose(2, 0, 1)
        valid = (costs < np.finfo(np.float64).max) & np.isfinite(trials[:, :, :p]).all(axis=2)
        best = np.where(valid, costs, np.inf).argmin(axis=1)
        usable = valid.any(axis=1)
        winner = trials[np.arange(len(rows)), best]
        params[rows[usable]] = winner[usable, :p]
        index[rows[usable]] = best[usable]
        status[rows] = winner[:, p + 1]
        nfev[rows] = winner[:, p + 2]
        attempted[rows] = starts
        converged[rows] = (statuses > 0).sum(axis=1)
        total[rows] = evaluations.sum(axis=1)
        dense.fill(starts * int(evaluations.max()))

    return score(case, params, status=status, converged=status > 0, nfev=nfev, start_index=index,
                 total_nfev=total, starts_attempted=attempted, starts_converged=converged,
                 prediction_evaluations=total.copy(), dense_prediction_evaluations=dense)


@dataclass(frozen=True, kw_only=True)
class FusedAdam(Adam):
    method = "fused"
    solve = staticmethod(fit_case)
    dtype: str = "float64"
