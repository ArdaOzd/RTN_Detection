"""Warp-parallel bounded trust-region reflective fits for the paper histograms.

Each CUDA block owns one start and reduces the weighted Jacobian products
across bins. Only the small (2, 5 or 8 variable) subproblem runs in lane zero.
The Coleman–Li scaling, reflection and stopping rules follow SciPy TRF with
linear loss and unit x_scale. We solve Moré's secular equation using shifted
Cholesky factors instead of computing an SVD of every tall augmented Jacobian.
For unobservable lobes a rank-dependent shift permits an interior step
instead of forcing a step to the trust boundary. This can change the path
and evaluation count relative to SciPy on rank-deficient starts.
"""

from dataclasses import dataclass
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from .fitting import LeastSquares
from .common_fit import score_fit


# FAMILY is specialized at compile time. No CUDA headers or host compiler
# are needed on the compute node.
_SOURCE = r"""
constexpr int S = FAMILY - 1;
constexpr int P = S + S / 2 + 2;
constexpr double BIG = 1.7976931348623157e308;

struct Model {
    double cost, g[P], H[P][P];
};

__device__ double dot(const double *x, const double *y) {
    double sum = 0;
    for (int j = 0; j < P; ++j) sum += x[j] * y[j];
    return sum;
}

__device__ double norm2(const double *x) { return sqrt(dot(x, x)); }

__device__ double warp_sum(double v) {
    for (int delta = warpSize / 2; delta > 0; delta >>= 1)
        v += __shfl_down_sync(0xffffffff, v, delta);
    return v;
}

// Accumulate the lower triangle of [J f]^T [J f] in registers.
__device__ void evaluate(const double *x, const double *y, const double *w,
                         int bins, const double *a, Model &m) {
    double gram[(P + 1) * (P + 2) / 2] = {};
    double mass = 1;
    for (int j = 0; j < S; ++j) mass -= a[j];
    double sigma = a[P - 1];
    double scale = 1 / (2.5066282746310002 * sigma);
    for (int k = threadIdx.x; k < bins; k += warpSize) {
        double row[P + 1] = {};
        double density = 0, central = 0;
        #pragma unroll
        for (int j = 0; j < FAMILY; ++j) {
            double center = a[S], amplitude = mass;
            int shift = S + 1 + (j - 1) / 2;
            double sign = j % 2 ? -1 : 1;
            if (j) {
                center += sign * a[shift];
                amplitude = a[j - 1];
            }
            double z = (x[k] - center) / sigma;
            double profile = exp(-0.5 * z * z) * scale;
            double component = amplitude * profile;
            double dc = component * z / sigma;
            density += component;
            row[S] += dc;
            row[P - 1] += component * (z * z - 1) / sigma;
            if (j) {
                row[j - 1] = profile - central;
                row[shift] += sign * dc;
            } else central = profile;
        }
        row[P] = density - y[k];
        #pragma unroll
        for (int i = 0; i <= P; ++i) {
            row[i] *= w[k];
            #pragma unroll
            for (int j = 0; j <= i; ++j)
                gram[i * (i + 1) / 2 + j] += row[i] * row[j];
        }
    }
    #pragma unroll
    for (int i = 0; i <= P; ++i) {
        #pragma unroll
        for (int j = 0; j <= i; ++j) {
            double value = warp_sum(gram[i * (i + 1) / 2 + j]);
            if (threadIdx.x == 0) {
                if (i < P) m.H[i][j] = m.H[j][i] = value;
                else if (j < P) m.g[j] = value;
                else m.cost = 0.5 * value;
            }
        }
    }
}

// Return p = -(H + alpha I)^(-1) g and ||L^(-1) p||^2, which gives
// d||p||/d alpha = -||L^(-1) p||^2 / ||p|| for L L^T = H + alpha I.
__device__ bool solve(const Model &m, double alpha, double *p, double &slope) {
    double L[P][P], v[P];
    for (int i = 0; i < P; ++i) {
        double t = -m.g[i];
        for (int j = 0; j <= i; ++j) {
            double b = m.H[i][j] + (i == j ? alpha : 0);
            for (int k = 0; k < j; ++k) b -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(b > 0)) return false;
                L[i][i] = sqrt(b);
            } else {
                L[i][j] = b / L[j][j];
                t -= L[i][j] * v[j];
            }
        }
        v[i] = t / L[i][i];
    }
    for (int i = P - 1; i >= 0; --i) {
        double t = v[i];
        for (int j = i + 1; j < P; ++j) t -= L[j][i] * p[j];
        p[i] = t / L[i][i];
    }
    for (int i = 0; i < P; ++i) {
        double t = p[i];
        for (int j = 0; j < i; ++j) t -= L[i][j] * v[j];
        v[i] = t / L[i][i];
    }
    slope = dot(v, v);
    return isfinite(slope);
}

__device__ bool trust_step(const Model &m, int observations, double radius, double &alpha, double *p) {
    // SciPy tests singular values against eps * observations * s_max.
    // Use ||J_aug||_F as a cheap upper bound on s_max and square the
    // cutoff for H. Without it, a distant lobe can have an effectively
    // zero column but a nonzero pivot and a huge spurious shift step.
    constexpr double eps = 2.220446049250313e-16;
    double trace = 0, slope;
    for (int i = 0; i < P; ++i) trace += m.H[i][i];
    double cutoff = eps * observations;
    double initial = trace * cutoff * cutoff;
    if (!solve(m, initial, p, slope)) {
        // Nearly identical columns can lose a pivot to Gram matrix
        // roundoff. In that case regularize at the precision of H.
        initial = 8 * eps * trace;
        if (!solve(m, initial, p, slope)) return false;
    }
    double length = norm2(p);
    if (length <= radius) {
        alpha = 0;
        return true;
    }
    double high = norm2(m.g) / radius;
    double low = fmin(high, initial + (length - radius) * length / slope);
    for (int iter = 0; iter < 10; ++iter) {
        if (alpha <= 0 || alpha < low || alpha > high)
            alpha = fmax(0.001 * high, sqrt(low * high));
        if (!solve(m, alpha, p, slope) || !(slope > 0)) {
            low = alpha;
            alpha = (low + high) / 2;
            continue;
        }
        double length = norm2(p), phi = length - radius;
        if (phi < 0) high = alpha;
        double correction = phi * length / slope;
        low = fmin(high, fmax(low, alpha + correction));
        alpha += length * correction / radius;
        if (fabs(phi) < 0.01 * radius) break;
    }
    // The final Newton update also needs a bracket check, particularly
    // when the iteration limit is reached with a nearly singular model.
    alpha = fmin(high, fmax(low, alpha));
    if (!solve(m, alpha, p, slope)) {
        alpha = fmax(high, 8 * eps * trace);
        if (!solve(m, alpha, p, slope)) return false;
    }
    double factor = radius / norm2(p);
    for (int i = 0; i < P; ++i) p[i] *= factor;
    return isfinite(factor);
}

__device__ double limit(double x, double step, double lo, double hi) {
    return step > 0 ? (hi - x) / step : step < 0 ? (lo - x) / step : BIG;
}

__device__ double product(const Model &m, const double *u, const double *v) {
    double value = 0;
    for (int i = 0; i < P; ++i) value += u[i] * dot(m.H[i], v);
    return value;
}

__device__ double quadratic(const Model &m, const double *p) {
    return dot(m.g, p) + 0.5 * product(m, p, p);
}

// Compare the strictly interior step, a reflection at the first face and
// the constrained Cauchy step, all in scaled coordinates.
__device__ double select_step(const Model &m, double *p, const double *d, const double *x,
                              const double *lo, const double *hi, double radius, double theta) {
    double hit[P], stride = BIG;
    for (int i = 0; i < P; ++i) {
        hit[i] = limit(x[i], p[i] * d[i], lo[i], hi[i]);
        stride = fmin(stride, hit[i]);
    }
    if (stride >= 1) return -quadratic(m, p);

    double r[P], ag[P], rb = BIG, ab = BIG;
    for (int i = 0; i < P; ++i) {
        r[i] = hit[i] == stride ? -p[i] : p[i];
        ag[i] = -m.g[i];
        p[i] *= stride;
        rb = fmin(rb, limit(x[i] + d[i] * p[i], d[i] * r[i], lo[i], hi[i]));
        ab = fmin(ab, limit(x[i], d[i] * ag[i], lo[i], hi[i]));
    }
    double a = dot(r, r), b = dot(p, r), c = fmin(0., dot(p, p) - radius * radius);
    double q = -(b + copysign(sqrt(b * b - a * c), b));
    double rt = fmax(q / a, c / q);
    double end = fmin(rt, rb), rv = BIG;
    if (end > 0) {
        double lower = (1 - theta) * stride / end;
        double upper = rb <= rt ? theta * rb : rt;
        if (lower <= upper) {
            double t = -(dot(m.g, r) + product(m, p, r)) / product(m, r, r);
            t = fmax(lower, fmin(upper, t));
            for (int i = 0; i < P; ++i) r[i] = p[i] + t * r[i];
            rv = quadratic(m, r);
        }
    }
    double at = radius / norm2(ag);
    double t = fmin(ab < at ? theta * ab : at, dot(ag, ag) / product(m, ag, ag));
    for (int i = 0; i < P; ++i) {
        ag[i] *= t;
        p[i] *= theta;
    }
    double pv = quadratic(m, p), av = quadratic(m, ag);
    if (pv < rv && pv < av) return -pv;
    bool reflect = rv < pv && rv < av;
    for (int i = 0; i < P; ++i) p[i] = reflect ? r[i] : ag[i];
    return reflect ? -rv : -av;
}

extern "C" __global__ void fit(const double *grid, const double *target, const double *weights,
                               const double *starts, const double *lower, const double *upper,
                               double *out, int bins, int nstarts, int budget) {
    int id = blockIdx.x, row = id / nstarts, base = row * bins;
    int observed = 0;
    for (int k = threadIdx.x; k < bins; k += warpSize) observed += weights[base + k] > 0;
    int observations = (int)warp_sum(observed);
    const double *lo = lower + row * P, *hi = upper + row * P;
    __shared__ double trial[P];
    __shared__ Model evaluated;
    __shared__ int done;
    double x[P], d[P], radius = 0, alpha = 0, theta = 0;
    double predicted = 0, length = 0, scaled_length = 0;
    Model current;
    int status = 0, nfev = 0;
    if (threadIdx.x == 0) {
        done = 0;
        for (int i = 0; i < P; ++i) {
            double u = starts[id * P + i];
            if (!(lo[i] <= u && u <= hi[i] && lo[i] < hi[i])) status = -1;
            double dl = 1e-10 * fmax(1., fabs(lo[i])), dh = 1e-10 * fmax(1., fabs(hi[i]));
            if (u - lo[i] <= fmin(hi[i] - u, dl)) u = lo[i] + dl;
            else if (hi[i] - u <= dh) u = hi[i] - dh;
            trial[i] = u;
        }
    }
    __syncwarp();
    while (!done) {
        evaluate(grid + base, target + base, weights + base, bins, trial, evaluated);
        __syncwarp();
        if (threadIdx.x == 0) {
            ++nfev;
            bool accept = nfev == 1;
            if (nfev == 1 && !isfinite(evaluated.cost)) status = -1;
            if (nfev > 1) {
                double actual = current.cost - evaluated.cost;
                double ratio = predicted > 0 ? actual / predicted :
                               (actual == 0 && predicted == 0 ? 1 : 0);
                double old = radius;
                if (ratio < 0.25 || !isfinite(evaluated.cost)) radius = 0.25 * scaled_length;
                else if (ratio > 0.75 && scaled_length > 0.95 * radius) radius *= 2;
                if (radius > 0) alpha *= old / radius;
                bool ftol = actual < 1e-8 * current.cost && ratio > 0.25;
                bool xtol = length < 1e-8 * (1e-8 + norm2(x));
                status = ftol ? (xtol ? 4 : 2) : (xtol ? 3 : 0);
                accept = actual > 0;
            }
            if (accept && status >= 0) {
                current.cost = evaluated.cost;
                double optimality = 0, initial = 0;
                for (int i = 0; i < P; ++i) {
                    x[i] = trial[i];
                    double g = evaluated.g[i];
                    double v = g < 0 ? hi[i] - x[i] : g > 0 ? x[i] - lo[i] : 1;
                    d[i] = sqrt(v);
                    optimality = fmax(optimality, fabs(g) * v);
                    current.g[i] = g * d[i];
                    if (nfev == 1) initial += x[i] * x[i] / v;
                }
                if (nfev == 1) radius = initial > 0 ? sqrt(initial) : 1;
                if (optimality < 1e-8) status = 1;
                theta = fmax(0.995, 1 - optimality);
                for (int i = 0; i < P; ++i) {
                    for (int j = 0; j < P; ++j)
                        current.H[i][j] = evaluated.H[i][j] * d[i] * d[j];
                    current.H[i][i] += fabs(evaluated.g[i]);
                }
            }
            if (status == 0 && nfev < budget) {
                double p[P];
                if (!trust_step(current, observations, radius, alpha, p)) status = -1;
                else {
                    predicted = select_step(current, p, d, x, lo, hi, radius, theta);
                    scaled_length = norm2(p);
                    for (int i = 0; i < P; ++i) {
                        p[i] *= d[i];
                        double u = x[i] + p[i];
                        trial[i] = u <= lo[i] ? nextafter(lo[i], hi[i]) :
                                   u >= hi[i] ? nextafter(hi[i], lo[i]) : u;
                    }
                    length = norm2(p);
                }
            }
            done = status != 0 || nfev >= budget;
            if (done) {
                double *result = out + id * (P + 3);
                for (int i = 0; i < P; ++i) result[i] = status >= 0 ? x[i] : 0;
                result[P] = status >= 0 ? current.cost : BIG;
                result[P + 1] = status;
                result[P + 2] = status >= 0 ? nfev : 0;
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
    _check(rtc.nvrtcCreateProgram(ctypes.byref(program), _SOURCE.encode(), b"trf.cu", 0, None, None),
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


def _launch(case, rows, device, budget):
    import torch

    with torch.cuda.device(device):
        inputs = [torch.as_tensor(np.ascontiguousarray(array[rows]), dtype=torch.float64, device=device)
                  for array in (case.x, case.y, case.weights, case.starts, case.lower, case.upper)]
        _, starts, params = case.starts.shape
        output = torch.empty((len(rows), starts, params + 3), dtype=torch.float64, device=device)
        driver, fn = _kernel(output.device.index, case.family)
        args = [ctypes.c_void_p(t.data_ptr()) for t in (*inputs, output)]
        args.extend(ctypes.c_int(i) for i in (case.x.shape[1], starts, budget))
        argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
        stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        _check(driver.cuLaunchKernel(fn, len(rows) * starts, 1, 1, 32, 1, 1, 0, stream, argv, None),
               "TRF launch")
        return output.cpu().numpy()


def fit_case(case, *, device="cuda", max_nfev=400, score=score_fit):
    """Optimize all eligible starts on CUDA and score the lowest-cost fit per row."""
    if not isinstance(max_nfev, (int, np.integer)) or not 1 <= max_nfev <= 2**31 - 1:
        raise ValueError("max_nfev must be a positive 32-bit integer")
    if str(device).split(":")[0] != "cuda":
        raise ValueError("GPU TRF requires a CUDA device")
    n, starts, p = case.starts.shape
    if (case.family, p) not in ((1, 2), (3, 5), (5, 8)) or starts == 0:
        raise ValueError("Unexpected family or start dimensions")
    if (case.x.ndim != 2 or case.x.shape[0] != n or case.y.shape != case.x.shape
            or case.weights.shape != case.x.shape or case.lower.shape != (n, p)
            or case.upper.shape != (n, p) or case.eligible.shape != (n,)):
        raise ValueError("Inconsistent case dimensions")

    rows = np.flatnonzero(case.eligible)
    params = np.full((n, p), np.nan)
    status = np.full(n, -2, dtype=np.int16)
    nfev = np.zeros(n, dtype=np.int32)
    total_nfev = np.zeros(n, dtype=np.int32)
    index = np.full(n, -1, dtype=np.int16)
    attempted = np.zeros(n, dtype=np.int16)
    converged = np.zeros(n, dtype=np.int16)
    if len(rows):
        trials = _launch(case, rows, device, int(max_nfev))
        costs, statuses, evaluations = trials[:, :, p:].transpose(2, 0, 1)
        valid = (statuses >= 0) & np.isfinite(costs) & np.isfinite(trials[:, :, :p]).all(axis=2)
        best = np.where(valid, costs, np.inf).argmin(axis=1)
        usable = valid.any(axis=1)
        selected = rows[usable]
        winner = trials[np.arange(len(rows)), best][usable]
        status[rows] = -1
        params[selected] = winner[:, :p]
        status[selected] = winner[:, p + 1]
        nfev[selected] = winner[:, p + 2]
        index[selected] = best[usable]
        attempted[rows] = starts
        converged[rows] = ((statuses > 0) & valid).sum(axis=1)
        total_nfev[rows] = evaluations.sum(axis=1)

    return score(case, params, status=status, converged=status > 0, nfev=nfev, start_index=index,
                 total_nfev=total_nfev, starts_attempted=attempted, starts_converged=converged)


@dataclass(frozen=True, kw_only=True)
class GPUTrustRegion(LeastSquares):
    method = "trf"
    solve = staticmethod(fit_case)
