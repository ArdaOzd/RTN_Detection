"""Small CUDA startup and consistency check inside a GPU allocation."""

import argparse
import time

import numpy as np
import torch

from codes.modular.cluster import Config, allocation
from codes.modular.common_fit import build_case
from codes.modular.cpu_fit import fit_cpu


def main(methods):
    Config.load().require_allocation(cuda=True, scheduled=True)
    allocation()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Run on one allocated GPU")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    x = np.broadcast_to(np.arange(-55., 56.), (24, 111))
    counts = np.rint(200 * np.exp(-0.5 * (x / 4) ** 2) + 32 * np.exp(-0.5 * ((x + 23) / 4) ** 2))
    for method in methods:
        if method == 'trf':
            from codes.modular.gpu_trf import fit_case
        elif method == 'adam':
            from codes.modular.gpu_adaptive import fit_case
        elif method == 'fused':
            from codes.modular.gpu_fused_adam import fit_case
        else:
            from codes.modular.gpu_lm import fit_case
        options = {'variable_projection': True} if method == 'varpro' else {}
        for family in (1, 3, 5):
            case = build_case(counts, x, np.ones_like(counts, bool), np.zeros(len(x)), 'c4', family)
            start = time.perf_counter()
            result = fit_case(case, **options)
            elapsed = time.perf_counter() - start
            reference = fit_cpu(build_case(counts[:1], x[:1], case.mask[:1], np.zeros(1), 'c4', family))
            assert np.isfinite(result['weighted_sse']).all()
            print(method, family, round(elapsed, 3), result['weighted_sse'].mean(),
                  reference['weighted_sse'][0], result['nfev'].mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+", choices=("trf", "adam", "fused", "lm", "varpro"))
    main(parser.parse_args().methods)
