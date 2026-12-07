"""Gaussian callbacks shared by fitting and notebook plots."""


import numpy as np

SQRT_2PI = np.sqrt(2 * np.pi)


def gaussian_1(x, w1, m1, s1, *, dx=None):
    """
    Single Gaussian function with weight.
    The function returns:
        w1 * (1/(s1 * sqrt(2*pi))) * exp( -0.5 * ((x-m1)/s1)**2 )
    so that the integrated area equals w1.
    """
    if dx is None:
        dx = np.mean(np.diff(x)) if len(x) > 1 else 1.0

    norm = 1.0 / (s1 * SQRT_2PI) * dx
    return w1 *norm * np.exp(-0.5 * ((x - m1) / s1)**2)


def gaussian2_pos(x,
                  w1, m,
                  mean_shift, s, *, dx=None):
    """
    Two Gaussian components with a positive mean shift.
    Each Gaussian is normalized to have area 1 so that the weights w1 and w2
    represent their respective fractional contributions.
    """
    m2 = m + mean_shift
    w2 = 1.0 - w1

    if dx is None:
        dx = np.mean(np.diff(x)) if len(x) > 1 else 1.0
    norm = 1.0 / (s * SQRT_2PI)
    g1 = w1 * norm * np.exp(-0.5 * ((x - m) / s)**2) * dx
    g2 = w2 * norm * np.exp(-0.5 * ((x - m2) / s)**2) * dx
    return g1 + g2


def gaussian2_neg(x,
                  w1,
                  m, mean_shift, s, *, dx=None):
    """
    Two Gaussian components with a negative mean shift.
    Each Gaussian is normalized to have area 1 so that the weights w1 and w2
    represent their respective contributions.
    """
    m2 = m - mean_shift

    w2 = 1.0 - w1

    if dx is None:
        dx = np.mean(np.diff(x)) if len(x) > 1 else 1.0
    norm = 1.0 / (s * SQRT_2PI)
    g1 = w1 * norm * np.exp(-0.5 * ((x - m) / s)**2) * dx
    g2 = w2 * norm * np.exp(-0.5 * ((x - m2) / s)**2) * dx
    return g1 + g2


def gaussian_3(x,
               w1, w3,
               m,
               mean_shift, s, *, dx=None):
    """
    Three Gaussian components with symmetric shifts.
    The Gaussians are centered at m - mean_shift, m, and m + mean_shift.
    They are normalized so that the weights w1, w2, and w3 represent the
    areas under the individual curves.
    """
    m1 = m - mean_shift
    m2 = m + mean_shift

    w2 = 1.0 - (w1+w3)

    if dx is None:
        dx = np.mean(np.diff(x)) if len(x) > 1 else 1.0

    norm = 1.0 / (s * SQRT_2PI)
    g1 = w1 * norm * np.exp(-0.5 * ((x - m1) / s)**2) * dx
    g2 = w2 * norm * np.exp(-0.5 * ((x - m) / s)**2) * dx
    g3 = w3 * norm * np.exp(-0.5 * ((x - m2) / s)**2) * dx
    return g1 + g2 + g3


def gaussian_5(x,
               w1, w3, w4, w5,
               m,
               mean_shift1, mean_shift2, s, *, dx=None):
    """
    Three Gaussian components with symmetric shifts.
    The Gaussians are centered at m - mean_shift, m, and m + mean_shift.
    They are normalized so that the weights w1, w2, and w3 represent the
    areas under the individual curves.
    """
    m1 = m - mean_shift1
    m2 = m + mean_shift1
    m4 = m - mean_shift2
    m5 = m + mean_shift2
    w2 = 1.0 - (w1+w3+w4+w5)
    if dx is None:
        dx = np.mean(np.diff(x)) if len(x) > 1 else 1.0

    norm = dx / (s * SQRT_2PI)
    g1 = w1 * norm * np.exp(-0.5 * ((x - m1) / s)**2)
    g2 = w2 * norm * np.exp(-0.5 * ((x - m) / s)**2)
    g3 = w3 * norm * np.exp(-0.5 * ((x - m2) / s)**2)
    g4 = w4 * norm * np.exp(-0.5 * ((x - m4) / s)**2)
    g5 = w5 * norm * np.exp(-0.5 * ((x - m5) / s)**2)

    return g1 + g2 + g3 + g4 + g5
