# -*- coding: utf-8 -*-
"""
Model-behaviour figures for the fractional discrete logistic.

These figures characterise the model itself, with no reference to any dataset
(except an optional rug of fitted alpha values on the phase diagram). They
answer: what does each parameter do, what sets the amplitude of the
oscillations, and where are the regime boundaries.

The analytic backbone, all of it verified against the model by --self-test:

  F_alpha(x) = (1+a)x - a x^2  is affinely conjugate to the standard logistic
  map u -> r u(1-u) with r = 1 + alpha, via x = (1+a)u/a. So every classical
  bifurcation value transfers with a shift of 1.

  Only alpha changes the shape of x(t). K is a pure vertical scale, delta_t a
  pure horizontal scale (the model sees t only through s = t/delta_t), and x0
  is a pure horizontal shift.

  First-peak height   = (1+alpha)^2 / (4 alpha)   exactly, because the flow is
  continuous and therefore sweeps through the map's critical point
  x* = (1+alpha)/(2 alpha), whose image is the map's critical value. Overshoot
  amplitude is (alpha-1)^2 / (4 alpha), independent of x0 and delta_t.

  Oscillation period  = 2 delta_t, independent of alpha.
  Convergence factor  = |1 - alpha| per step (the multiplier at x = 1), so the
  ring-down time is tau/delta_t = -1/ln|1-alpha|.

  Regime boundaries in alpha: 1 (overshoot onset, and superstable), 2 (period
  doubling), 1+sqrt(6) ~ 2.449 (period 4), ~2.570 (chaos onset), 3 (escape).
  The escape bound is exact: the flow stays non-negative iff F(x_peak) >= 0,
  i.e. iff (1+alpha) <= 4.

Usage:
    python model_behaviour.py                 # write all five figures
    python model_behaviour.py --figure M3     # just the amplitude figure
    python model_behaviour.py --self-test     # check the analytic identities
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from fit_logistic import (
    C_AXIS,
    C_CONTINUOUS,
    C_FRACTIONAL,
    C_GRID,
    C_OBSERVED,
    C_SURFACE,
    C_TEXT_SECONDARY,
    LW_FIT,
    apply_house_style,
    continuous_logistic_population,
    fractional_logistic_normalized,
    required_m,
    save_paths,
)


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FIGURE_DIR = os.path.join(HERE, "figures_model")
DEFAULT_SUMMARY_CSV = os.path.join(HERE, "model_fit_summary_dtscan.csv")

# Reference values used wherever a parameter has to be held fixed. x0 is small
# enough that every curve shows a full rise, and it only shifts the time axis
# anyway (see fig M1c).
X0_REF = 0.01
MARGIN = 75          # extra inverse/forward iterations; converged well past 25
ALPHA_CAP_FIT = 1.999  # the --alpha-max used when fitting data

# Regime boundaries, in alpha. These are the textbook logistic-map values for
# r minus 1, since r = 1 + alpha: r = 2, 3, 1+sqrt(6), 3.5699, 4.
A_SUPERSTABLE = 1.0                  # r = 2, superstable
A_PERIOD_2 = 2.0                     # r = 3
A_PERIOD_4 = np.sqrt(6.0)            # r = 1+sqrt(6) = 3.4495, so alpha = 2.4495
A_CHAOS = 2.5699456                  # r = 3.5699, Feigenbaum accumulation point
A_ESCAPE = 3.0                       # r = 4

# ---- Chart style -------------------------------------------------------
# alpha is an ordered magnitude, not an identity, so families of curves indexed
# by alpha wear an ordinal ramp of the sequential hue rather than categorical
# slots. These are steps 250/350/450/550/650 of the reference blue ramp; the
# 5-step and 4-step subsets both pass the ordinal checks on the light surface
# (monotone lightness, adjacent dL >= 0.06, light end 2.06:1 vs surface, one
# hue). The two-series comparisons (measured vs analytic, raw vs shifted) use
# categorical slots 1 and 2, which pass all-pairs CVD and normal-vision.
RAMP_5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
RAMP_4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
# The sequential ramp starts at the chart surface rather than at ramp step 100,
# so a cell holding zero reads as empty instead of as a pale but present blue.
SEQ_RAMP = [C_SURFACE, "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
            "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("house_blue", SEQ_RAMP)

C_BAND = "#eeeeea"       # regime shading, one step off surface
C_BAND_ALT = "#e2e1dc"
C_CRITICAL = "#1baf7a"   # categorical slot 3, for the critical point and its
                         # orbit; clears all-pairs CVD and normal-vision
                         # against the blue and orange already in fig M4
LW_THIN = 1.6

# How many iterates of the critical point to draw on the phase diagram. Past
# about six the curves fold too finely to read at this figure size.
N_CRITICAL_ORBIT = 6


# ============================================================
# 1. Vectorised model evaluation
# ============================================================

def _inverse_branch(y, a):
    """
    Zero-branch inverse of F_alpha, broadcasting over alpha.

    Same conjugate form as H_alpha_zero_branch in fit_logistic: 2y / [(1+a) +
    sqrt(disc)]. The textbook form subtracts two nearly equal numbers and
    collapses to exactly 0 after ~50 iterations.
    """
    disc = (1.0 + a) ** 2 - 4.0 * a * y
    out = np.full(np.broadcast(y, a).shape, np.nan, dtype=float)
    ok = disc >= 0.0
    denom = (1.0 + np.broadcast_to(a, out.shape)) + np.sqrt(np.where(ok, disc, 0.0))
    np.divide(2.0 * np.broadcast_to(y, out.shape), denom, out=out, where=ok)
    return out


def _forward(y, a, n):
    """Apply F_alpha n times, broadcasting over alpha."""
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(int(n)):
            y = (1.0 + a) * y - a * y * y
    return y


def flow(s, alphas, x0=X0_REF, margin=MARGIN, m=None):
    """
    x(s) for a whole family of alphas at once, s counted in discrete steps.

    This is fractional_logistic_normalized with delta_t = 1 and alpha promoted
    to an array axis, so the phase diagram and heatmap do not have to loop a
    few hundred forward iterations per alpha through scalar-alpha calls.

    s      : (T,) shared step grid, or (A, T) one grid per alpha
    alphas : (A,)
    returns: (A, T)
    """
    a = np.asarray(alphas, dtype=float).reshape(-1, 1)
    s = np.asarray(s, dtype=float)
    if s.ndim == 1:
        s = s[None, :]

    if m is None:
        m = int(np.ceil(np.nanmax(s))) + int(margin)

    y = np.full_like(a, float(x0))
    for _ in range(m):
        y = _inverse_branch(y, a)

    with np.errstate(over="ignore", invalid="ignore"):
        y = (1.0 + a) ** s * y

    return _forward(y, a, m)


def flow_tail(s_frac, alphas, burn_in, x0=X0_REF, margin=MARGIN):
    """
    x(s + burn_in) for s in [0, 2), using the semigroup property.

    Evaluating the interpolant directly at s ~ 300 would need (1+a)^300, which
    overflows for the larger alphas. Since F^n(x(s)) = x(s+n) exactly, the
    burn-in is done by iterating the map instead.
    """
    a = np.asarray(alphas, dtype=float).reshape(-1, 1)
    y = flow(s_frac, alphas, x0=x0, margin=margin)
    return _forward(y, a, burn_in)


def rise_steps(alpha, x0=X0_REF):
    """
    Rough number of steps for the flow to climb from x0 to 1. Used only to size
    per-alpha time grids, so the linearised estimate is good enough.
    """
    return np.log(1.0 / x0) / np.log1p(alpha)


# ---- Analytic laws ------------------------------------------------------

def critical_point(alpha):
    """
    x_c = (1+a)/(2a): where F_alpha' vanishes.

    Everything about the oscillation is generated here. The flow's extrema all
    occur one step after it passes x_c, because differentiating
    x(s+1) = F(x(s)) gives x'(s+1) = F'(x(s)) x'(s), which vanishes when
    x(s) = x_c. Note x_c <= 1 exactly when alpha >= 1: below that threshold the
    flow never reaches the critical point, which is why there is no overshoot.
    """
    alpha = np.asarray(alpha, dtype=float)
    return (1.0 + alpha) / (2.0 * alpha)


def peak_height(alpha):
    """(1+a)^2 / (4a): the map's critical value, and the flow's first peak."""
    alpha = np.asarray(alpha, dtype=float)
    return np.where(alpha > 1.0, (1.0 + alpha) ** 2 / (4.0 * alpha), 1.0)


def trough_height(alpha):
    """
    F(peak) = r^3 (4-r) / (16a) with r = 1+a: the flow's first local minimum.

    It is the image of the peak, one step later, since consecutive extrema of
    the flow are one step apart. Non-negative exactly when r <= 4, i.e. when
    alpha <= 3 -- the same condition as the escape boundary.
    """
    alpha = np.asarray(alpha, dtype=float)
    r = 1.0 + alpha
    return np.where(alpha > 1.0, r ** 3 * (4.0 - r) / (16.0 * alpha), 1.0)


def overshoot(alpha):
    """(a-1)^2 / (4a) above alpha = 1, exactly zero below."""
    alpha = np.asarray(alpha, dtype=float)
    return np.where(alpha > 1.0, (alpha - 1.0) ** 2 / (4.0 * alpha), 0.0)


def peak_to_trough(alpha):
    """
    epsilon = peak - trough = (a^2 - 1)^2 / (16a), zero below alpha = 1.

    The full excursion of the oscillation, and the one an observer can measure
    without knowing K: both ends of it are visible in a time series, whereas
    the overshoot above carrying capacity is only meaningful once K is known.
    Larger than the overshoot by exactly (1+alpha)^2/4.
    """
    alpha = np.asarray(alpha, dtype=float)
    return np.where(alpha > 1.0, (alpha ** 2 - 1.0) ** 2 / (16.0 * alpha), 0.0)


def critical_orbit(alphas, n):
    """
    F^1(x_c) .. F^n(x_c) for each alpha. Shape (n, A).

    These are the supertrack functions of the map. In the chaotic regime F^1 is
    the upper edge of the attractor and F^2 the lower edge exactly, so they are
    the skeleton the bifurcation diagram hangs on. F^1 and F^2 are also the
    peak and trough of fig M3: epsilon is the gap between them.
    """
    a = np.asarray(alphas, dtype=float)
    y = critical_point(a)
    out = np.empty((int(n), len(a)), dtype=float)
    for k in range(int(n)):
        y = _forward(y, a, 1)
        out[k] = y
    return out


def decay_per_step(alpha):
    """|1 - alpha|: the multiplier of F_alpha at the carrying-capacity fixed point."""
    return np.abs(1.0 - np.asarray(alpha, dtype=float))


def ringdown_steps(alpha):
    """tau/delta_t = -1/ln|1-alpha|. Zero at alpha=1 (superstable), pole at 2."""
    lam = decay_per_step(alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((lam > 0) & (lam < 1), -1.0 / np.log(lam), np.nan)


def two_cycle(alpha):
    """The period-2 orbit of F_alpha, real for alpha > 2. Returns (lo, hi)."""
    alpha = np.asarray(alpha, dtype=float)
    with np.errstate(invalid="ignore"):
        d = np.sqrt(alpha ** 2 - 4.0)
    return ((2.0 + alpha) - d) / (2.0 * alpha), ((2.0 + alpha) + d) / (2.0 * alpha)


# ============================================================
# 2. Metrics measured from the model
# ============================================================

def _refine_extremum(x, j, sign=+1):
    """
    Three-point parabolic refinement of an extremum at column index j.

    An extremum of a smooth curve read off a grid is limited by the grid
    spacing (~1e-7 at the resolutions used here), not by the model. Fitting a
    parabola through the best sample and its two neighbours removes that, which
    matters because fig M3 plots the residual against the closed form.

    sign is +1 at a maximum and -1 at a minimum; it only selects which
    curvature is admissible.
    """
    rows = np.arange(x.shape[0])
    y0, y1, y2 = x[rows, j - 1], x[rows, j], x[rows, j + 1]
    denom = y0 - 2.0 * y1 + y2
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(sign * denom < 0, (y0 - y2) ** 2 / (8.0 * denom), 0.0)
    out = y1 - corr
    return np.where(np.isfinite(out), out, y1)


def _flow_window(alphas, x0, n_points):
    """Per-alpha step grid covering the rise plus a few steps of ringing."""
    span = rise_steps(alphas, x0) * 1.25 + 8.0
    u = np.linspace(0.0, 1.0, n_points)
    s = span[:, None] * u[None, :]
    return s, flow(s, alphas, x0=x0)


def measured_extrema(alphas, x0=X0_REF, n_points=6000):
    """
    The flow's first local maximum, and the first local minimum after it.
    Returns (peak, trough).

    Both are located by finding them, not by applying the map to one to get the
    other, so that comparing peak - trough against the closed form is a real
    check rather than an identity.

    The peak has to be the *first* local maximum rather than the largest value
    in the window. The first peak is the global maximum analytically -- it is
    the map's critical value -- but past the chaos threshold the flow returns
    arbitrarily close to that value again and again, so on a finite grid the
    global argmax can land on a later, nearly equal peak that happens to be
    sampled at a worse offset. That showed up as spikes of 1e-6 in the residual
    at alpha = 2.57, 2.76 and 2.89, against 1e-10 everywhere else.

    trough is nan where no minimum is found: below alpha = 1 the flow is
    monotone and there is none.
    """
    alphas = np.asarray(alphas, dtype=float)
    _, x = _flow_window(alphas, x0, n_points)
    x = np.where(np.isfinite(x), x, np.nan)

    peak = np.full(len(alphas), np.nan)
    trough = np.full(len(alphas), np.nan)

    for i in range(len(alphas)):
        row = x[i]
        if not np.all(np.isfinite(row)):
            continue
        ups = np.flatnonzero((row[1:-1] > row[:-2]) & (row[1:-1] > row[2:])) + 1
        if not len(ups):
            # monotone approach: no interior extremum, the sup is the plateau
            peak[i] = np.nanmax(row)
            continue
        jp = int(np.clip(ups[0], 1, n_points - 2))
        peak[i] = _refine_extremum(row[None, :], np.array([jp]), sign=+1)[0]

        dns = np.flatnonzero((row[1:-1] < row[:-2]) & (row[1:-1] < row[2:])) + 1
        dns = dns[dns > ups[0]]
        if len(dns):
            jt = int(np.clip(dns[0], 1, n_points - 2))
            trough[i] = _refine_extremum(row[None, :], np.array([jt]), sign=-1)[0]

    return peak, trough


def measured_peak(alphas, x0=X0_REF, n_points=6000):
    """The flow's first local maximum. See measured_extrema."""
    return measured_extrema(alphas, x0=x0, n_points=n_points)[0]


def measured_trough(alphas, x0=X0_REF, n_points=6000):
    """The flow's first local minimum after the peak. See measured_extrema."""
    return measured_extrema(alphas, x0=x0, n_points=n_points)[1]


def measured_decay(alpha, x0=X0_REF, n_points=8000):
    """
    Per-step convergence factor, measured as the slope of log|x - 1| through
    the ring-down.

    For alpha < 1 the approach is monotone and every sample lies on the
    envelope; for alpha > 1 it alternates about 1, so only the local extrema
    do. Returns nan when |1-alpha| is too small to measure (near alpha = 1 the
    fixed point is superstable and the deviation falls into roundoff within a
    couple of steps).
    """
    lam = abs(1.0 - alpha)
    if lam < 0.05 or lam >= 1.0:
        return np.nan

    decades = 8.0
    width = decades * np.log(10.0) / (-np.log(lam))
    s0 = rise_steps(alpha, x0) + 2.0
    s = np.linspace(s0, s0 + width + 4.0, n_points)

    m = required_m(s[-1], 1.0, MARGIN)
    x = fractional_logistic_normalized(s, x0=x0, alpha=alpha, delta_t=1.0, m=m)
    if not np.all(np.isfinite(x)):
        return np.nan

    d = np.abs(x - 1.0)

    if alpha > 1.0:
        interior = (d[1:-1] > d[:-2]) & (d[1:-1] > d[2:])
        idx = np.flatnonzero(interior) + 1
    else:
        idx = np.arange(len(d))

    keep = idx[(d[idx] > 1e-12) & (d[idx] < 1e-2)]
    if len(keep) < 4:
        return np.nan

    slope = np.polyfit(s[keep], np.log(d[keep]), 1)[0]
    return float(np.exp(slope))


def visible_ringing(alphas, windows, x0=X0_REF, n_points=4000):
    """
    Largest excursion from carrying capacity that is actually visible inside an
    observation window of `windows` steps, for each alpha.

    The observation starts at x0 and runs for W steps; the metric is
    max |x - 1| over the part of that window at or after the first time the
    flow reaches 1. Zero if the flow has not reached 1 within the window --
    a record too short to see the plateau cannot constrain the ringing at all.

    Returns (A, W), with nan wherever the flow escapes.
    """
    alphas = np.asarray(alphas, dtype=float)
    windows = np.asarray(windows, dtype=float)

    s = np.linspace(0.0, float(windows.max()), n_points)
    x = flow(s, alphas, x0=x0)

    reached = x >= 1.0
    dev = np.where(reached, np.abs(x - 1.0), 0.0)
    dev = np.where(np.isfinite(x), dev, np.nan)

    # running max over the shared grid, then read off at each window edge
    run = np.fmax.accumulate(dev, axis=1)
    escaped = ~np.isfinite(x)
    run = np.where(np.logical_or.accumulate(escaped, axis=1), np.nan, run)

    edge = np.searchsorted(s, windows, side="right") - 1
    edge = np.clip(edge, 0, len(s) - 1)
    return run[:, edge]


def continuous_gap(alpha, x0=X0_REF, n_points=6000):
    """
    Sup-difference between the fractional iterate and the continuous logistic
    with matched initial rate rho = ln(1+alpha)/delta_t, before and after
    allowing an optimal time shift.

    The shift is the part a fit absorbs into t0, so the shifted number is the
    irreducible shape difference. Returns (raw, shifted, best_shift_in_steps).

    The comparison window is sized per alpha to cover the whole transition. A
    fixed window would report a spuriously small gap at small alpha, where the
    rise takes hundreds of steps and a short window only ever sees the two
    models still climbing together near x0.
    """
    s_max = rise_steps(alpha, x0) * 1.7 + 12.0
    s = np.linspace(0.0, s_max, n_points)
    m = required_m(s_max, 1.0, MARGIN)
    x = fractional_logistic_normalized(s, x0=x0, alpha=alpha, delta_t=1.0, m=m)
    rho = np.log1p(alpha)

    def gap(shift):
        y = continuous_logistic_population(s + shift, K=1.0, x0=x0, rho=rho)
        return np.nanmax(np.abs(x - y))

    raw = gap(0.0)
    grid = np.linspace(-3.0, 6.0, 901)
    vals = np.array([gap(g) for g in grid])
    j = int(np.nanargmin(vals))

    # local refinement around the coarse minimum
    lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    fine = np.linspace(lo, hi, 201)
    fvals = np.array([gap(g) for g in fine])
    k = int(np.nanargmin(fvals))

    return float(raw), float(fvals[k]), float(fine[k])


def fitted_alphas(summary_csv=DEFAULT_SUMMARY_CSV):
    """Fitted alpha values for the fractional model, for the phase-diagram rug."""
    import pandas as pd

    if not os.path.exists(summary_csv):
        return np.array([])
    df = pd.read_csv(summary_csv)
    rows = df[df["model"].astype(str).str.contains("fractional", case=False, na=False)]
    a = pd.to_numeric(rows["alpha"], errors="coerce").to_numpy()
    return a[np.isfinite(a)]


# ============================================================
# 3. Shared chart furniture
# ============================================================

def _panel_tag(ax, letter):
    ax.text(-0.14, 1.06, f"({letter})", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=11, fontweight="medium",
            color=C_OBSERVED)


def _finish(fig, save_path, dpi):
    """
    Write the figure, and hand it back still open. figure_guide.py re-uses the
    live figure to add callout badges and place it in the reading-guide PDF,
    so closing here would defeat that; callers own the close.
    """
    if save_path:
        for path in save_paths(save_path):
            fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=C_SURFACE)
        print(f"  wrote {os.path.basename(save_path)} (.png + .svg)")
    return fig


def _regime_bands(ax, alpha_max=A_ESCAPE, label=True, y_frac=0.975):
    """
    Shade the alpha regimes and mark the boundaries. Labels are positioned in
    axes fraction, so they sit just under the top spine whatever the y scale.
    """
    edges = [0.0, A_SUPERSTABLE, A_PERIOD_2, A_PERIOD_4, A_CHAOS, A_ESCAPE]
    names = ["monotone", "damped ringing", "period 2", "period 4", "chaos"]
    trans = ax.get_xaxis_transform()

    for i, (lo, hi, name) in enumerate(zip(edges[:-1], edges[1:], names)):
        if lo >= alpha_max:
            break
        hi = min(hi, alpha_max)
        ax.axvspan(lo, hi, color=C_BAND if i % 2 == 0 else C_BAND_ALT,
                   zorder=0, linewidth=0)
        if not label:
            continue
        wide = (hi - lo) > 0.10 * alpha_max
        ax.text(0.5 * (lo + hi), y_frac, name if wide else name.replace("period ", "P"),
                transform=trans, ha="center", va="top",
                rotation=0 if wide else 90, fontsize=8.5,
                color=C_TEXT_SECONDARY, zorder=5)

    if alpha_max > A_ESCAPE + 1e-9:
        ax.axvspan(A_ESCAPE, alpha_max, facecolor=C_BAND, edgecolor=C_AXIS,
                   hatch="///", linewidth=0, zorder=0, alpha=0.9)
        if label:
            ax.text(0.5 * (A_ESCAPE + alpha_max), y_frac, "extinction",
                    transform=trans, ha="center", va="top", rotation=90,
                    fontsize=8.5, color=C_TEXT_SECONDARY, zorder=5)

    for b in edges[1:]:
        if b < alpha_max - 1e-9:
            ax.axvline(b, color=C_AXIS, linewidth=0.8, linestyle=(0, (4, 3)),
                       zorder=1)


def _alpha_rug(ax, alphas, y_frac=0.0, height=0.045):
    """Ticks along the bottom axis marking where fitted alphas landed."""
    if len(alphas) == 0:
        return
    for a in alphas:
        ax.plot([a, a], [y_frac, y_frac + height], transform=ax.get_xaxis_transform(),
                color=C_CONTINUOUS, linewidth=1.3, alpha=0.75,
                clip_on=False, solid_capstyle="butt", zorder=6)


# ============================================================
# 4. Figures
# ============================================================

def fig_m1(save_path, dpi):
    """
    What each parameter does. K, delta_t and x0 are trivial transformations of
    one curve; alpha is the only parameter that changes its shape.

    Top row: four curves each, varying one parameter. Bottom row: the same
    curves after undoing that parameter's transformation. Three of the four
    collapse onto a single curve; alpha does not.
    """
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.2), sharey=True)
    t = np.linspace(0.0, 30.0, 4000)
    a_ref = 1.6

    def curve(K=1.0, x0=X0_REF, alpha=a_ref, dt=1.0, tt=None):
        tt = t if tt is None else tt
        m = required_m(np.max(tt), dt, MARGIN)
        return K * fractional_logistic_normalized(tt, x0=x0, alpha=alpha,
                                                  delta_t=dt, m=m)

    def half_time(tt, y):
        """Time at which the curve first reaches half of its plateau."""
        j = np.flatnonzero(y >= 0.5 * y[-1])
        return tt[j[0]] if len(j) else np.nan

    Ks = [0.4, 1.0, 2.5, 6.0]
    dts = [0.5, 1.0, 2.0, 4.0]
    x0s = [0.002, 0.01, 0.05, 0.2]
    alphas = [0.4, 1.0, 1.5, 1.9]

    # (a) K -- pure vertical scale
    for K, c in zip(Ks, RAMP_4):
        y = curve(K=K)
        axes[0, 0].plot(t, y / max(Ks), color=c, lw=LW_THIN, label=f"K = {K:g}")
        axes[1, 0].plot(t, y / K, color=c, lw=LW_THIN)

    # (b) delta_t -- pure horizontal scale
    for dt, c in zip(dts, RAMP_4):
        tt = np.linspace(0.0, 30.0 * max(dts), 4000)
        y = curve(dt=dt, tt=tt)
        axes[0, 1].plot(tt, y, color=c, lw=LW_THIN, label=f"$\\delta t$ = {dt:g}")
        axes[1, 1].plot(tt / dt, y, color=c, lw=LW_THIN)

    # (c) x0 -- pure horizontal shift
    for x0, c in zip(x0s, RAMP_4):
        y = curve(x0=x0)
        axes[0, 2].plot(t, y, color=c, lw=LW_THIN, label=f"$x_0$ = {x0:g}")
        axes[1, 2].plot(t - half_time(t, y), y, color=c, lw=LW_THIN)

    # (d) alpha -- the only shape parameter
    for a, c in zip(alphas, RAMP_4):
        y = curve(alpha=a)
        axes[0, 3].plot(t, y, color=c, lw=LW_THIN, label=f"$\\alpha$ = {a:g}")
        axes[1, 3].plot(t - half_time(t, y), y, color=c, lw=LW_THIN)

    titles = ["$K$ rescales the vertical axis",
              "$\\delta t$ rescales the time axis",
              "$x_0$ shifts the time origin",
              "$\\alpha$ changes the shape"]
    undo = ["plotted as $N/K$", "plotted against $t/\\delta t$",
            "aligned at $t_{1/2}$", "aligned at $t_{1/2}$"]
    verdict = ["collapses", "collapses", "collapses", "does not collapse"]

    for j in range(4):
        axes[0, j].set_title(titles[j], fontsize=11.5, pad=8)
        axes[0, j].legend(loc="lower right", handlelength=1.6, fontsize=9)
        axes[1, j].set_title(f"{undo[j]} $\\rightarrow$ {verdict[j]}", fontsize=10,
                             color=C_OBSERVED if j == 3 else C_TEXT_SECONDARY,
                             pad=6)
        for i in range(2):
            axes[i, j].set_ylim(-0.04, 1.24)
            _panel_tag(axes[i, j], "abcd"[j] + ("" if i == 0 else "'"))

    axes[1, 0].set_xlim(0, 30)
    axes[1, 1].set_xlim(0, 30)
    axes[1, 2].set_xlim(-9, 14)
    axes[1, 3].set_xlim(-9, 14)
    axes[0, 0].set_ylabel("$N(t) / \\max K$")
    axes[1, 0].set_ylabel("after undoing the parameter")
    for j, xl in enumerate(["t", "$t/\\delta t$", "$t - t_{1/2}$", "$t - t_{1/2}$"]):
        axes[1, j].set_xlabel(xl)

    # The three collapsed panels each hold four curves lying exactly on top of
    # one another, which is the point but looks like a single curve.
    for j in range(3):
        axes[1, j].text(0.97, 0.06, "4 curves,\nexactly superposed",
                        transform=axes[1, j].transAxes, ha="right", va="bottom",
                        fontsize=8.5, color=C_TEXT_SECONDARY)

    fig.suptitle("Only $\\alpha$ changes the shape of the fractional discrete "
                 "logistic — $K$, $\\delta t$ and $x_0$ only rescale and shift it",
                 fontsize=13.5, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _finish(fig, save_path, dpi)


def fig_m2(save_path, dpi):
    """
    The trajectory family in alpha, with the ring-down shown in log deviation
    so the |1-alpha| per-step slope is visible.
    """
    alphas = [0.5, 1.0, 1.5, 1.9, 2.05]
    s_max = 22.0
    s = np.linspace(0.0, s_max, 6000)
    x = flow(s, alphas)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4),
                             gridspec_kw={"width_ratios": [1.3, 1.0]})

    # ---- (a) the trajectories themselves
    ax = axes[0]
    ax.axhline(1.0, color=C_AXIS, lw=0.9, linestyle=(0, (4, 3)), zorder=1)

    steps = np.arange(0.0, s_max + 1)
    xs = flow(steps, alphas)
    for i, (a, c) in enumerate(zip(alphas, RAMP_5)):
        ax.plot(s, x[i], color=c, lw=LW_FIT, label=f"$\\alpha$ = {a:g}", zorder=3)
        ax.plot(steps, xs[i], "o", color=c, ms=5.0, mec=C_SURFACE, mew=1.4,
                zorder=4, linestyle="none")

    ax.set_xlabel("time in discrete steps,  $s = t/\\delta t$")
    ax.set_ylabel("$x = N/K$")
    ax.set_title("Approach to carrying capacity")
    ax.set_xlim(0, s_max)
    ax.set_ylim(0, 1.24)
    ax.legend(loc="lower right", handlelength=1.8)
    ax.text(0.03, 0.97,
            "markers: integer steps\nline: the fractional iterate between them",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            color=C_TEXT_SECONDARY)
    _panel_tag(ax, "a")

    # ---- (b) ring-down envelope
    # The raw |x - 1| touches zero at every crossing, so on a log axis it is a
    # comb of spikes. Tracking the local maxima instead gives the envelope,
    # whose slope is what the damping law predicts.
    ax2 = axes[1]
    for i, (a, c) in enumerate(zip(alphas, RAMP_5)):
        d = np.abs(x[i] - 1.0)
        if a > 1.0:
            interior = (d[1:-1] > d[:-2]) & (d[1:-1] > d[2:])
            j = np.flatnonzero(interior) + 1
        else:
            j = np.arange(len(d))
        # only the relaxation, not the flat |x-1| ~ 1 stretch before the rise
        arrived = np.flatnonzero(x[i] > 0.5)
        j = j[(d[j] > 1e-15) & (j >= (arrived[0] if len(arrived) else 0))]
        if not len(j):
            continue
        ax2.plot(s[j], d[j], color=c, lw=LW_THIN, marker="o" if a > 1 else "none",
                 ms=3.2, mec=C_SURFACE, mew=0.7, label=f"$\\alpha$ = {a:g}",
                 zorder=3)

        # predicted slope, anchored at the first envelope point
        lam = abs(1.0 - a)
        if 0.0 < lam < 1.0:
            ref = d[j[0]] * lam ** (s - s[j[0]])
            ax2.plot(s[s >= s[j[0]]], ref[s >= s[j[0]]], color=C_AXIS, lw=0.9,
                     linestyle=(0, (3, 3)), zorder=2)

    ax2.set_yscale("log")
    ax2.set_ylim(1e-14, 3.0)
    ax2.set_xlim(0, s_max)
    ax2.set_xlabel("time in discrete steps,  $s = t/\\delta t$")
    ax2.set_ylabel("$|x - 1|$   (envelope)")
    ax2.set_title("Ring-down: a factor $|1-\\alpha|$ per step")
    ax2.text(0.03, 0.42,
             "dashed: the predicted $|1-\\alpha|$ per step\n\n"
             "$\\alpha=1$ is superstable — the deviation\n"
             "reaches roundoff in a few steps.\n"
             "$\\alpha=2.05$ never decays.",
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.5,
             color=C_TEXT_SECONDARY)
    _panel_tag(ax2, "b")

    fig.suptitle("Monotone below $\\alpha=1$, ringing above, sustained past "
                 "$\\alpha=2$", fontsize=13.5, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _finish(fig, save_path, dpi)


def fig_m3(save_path, dpi, n_alpha=260):
    """
    The amplitude and damping laws: what actually sets the size of the
    oscillation, measured against closed form.
    """
    a_dense = np.linspace(0.02, A_ESCAPE, 1200)
    a_meas = np.linspace(0.05, A_ESCAPE, n_alpha)

    peak_meas, trough_meas = measured_extrema(a_meas)
    over_meas = np.where(a_meas > 1.0, peak_meas - 1.0, 0.0)
    resid_over = over_meas - overshoot(a_meas)

    eps_meas = np.where(a_meas > 1.0, peak_meas - trough_meas, 0.0)
    resid_eps = eps_meas - peak_to_trough(a_meas)

    lam_alphas = np.linspace(0.05, 1.95, 96)
    lam_meas = np.array([measured_decay(a) for a in lam_alphas])

    fig = plt.figure(figsize=(11.4, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.25], hspace=0.32, wspace=0.26)

    # (a) amplitude. Two measures of the same oscillation: the full excursion,
    # which is what a time series shows, and the overshoot above carrying
    # capacity, which needs K to be known. They differ by (1+alpha)^2/4.
    ax = fig.add_subplot(gs[0, 0])
    _regime_bands(ax)
    # The two curves are direct-labelled rather than put in the shared legend:
    # that legend also covers panels (b) and (d), where the same blue means
    # |1-alpha|, so naming a formula in it would misdescribe them.
    ax.plot(a_dense, peak_to_trough(a_dense), color=C_FRACTIONAL, lw=3.2,
            solid_capstyle="round", zorder=3, label="closed form")
    ax.plot(a_meas[::4], eps_meas[::4], "o", color=C_OBSERVED, ms=4.2,
            mec=C_SURFACE, mew=1.0, linestyle="none", zorder=5,
            label="measured from the model")
    ax.plot(a_dense, overshoot(a_dense), color="#86b6ef", lw=2.4,
            solid_capstyle="round", zorder=2)
    ax.plot(a_meas[::4], over_meas[::4], "o", color=C_OBSERVED, ms=3.0,
            mec=C_SURFACE, mew=0.8, linestyle="none", zorder=4, alpha=0.75)

    ax.text(2.30, 1.12, "$\\varepsilon = \\dfrac{(\\alpha^2-1)^2}{16\\alpha}$\n"
                        "peak to trough",
            fontsize=10, color=C_FRACTIONAL, ha="center", va="center", zorder=6)
    ax.annotate("$\\dfrac{(\\alpha-1)^2}{4\\alpha}$\npeak above $K$",
                xy=(2.90, 0.315), xytext=(2.99, 0.03), fontsize=9,
                color="#1c5cab", ha="right", va="bottom", zorder=6,
                arrowprops=dict(arrowstyle="-", color="#86b6ef", lw=1.0))
    ax.set_ylabel("oscillation amplitude, in units of $K$")
    ax.set_title("Oscillation amplitude is set by $\\alpha$ alone")
    ax.set_xlim(0, A_ESCAPE)
    ax.set_ylim(0, 1.42)
    ax.annotate("no oscillation below $\\alpha = 1$:\nthe flow never reaches the\n"
                "critical point $x_c = (1+\\alpha)/2\\alpha$",
                xy=(0.97, 0.012), xytext=(0.52, 0.62), fontsize=8.5,
                color=C_TEXT_SECONDARY, ha="center",
                arrowprops=dict(arrowstyle="-", color=C_AXIS, lw=0.8))
    _panel_tag(ax, "a")

    # (a') residual strip, for both series
    axr = fig.add_subplot(gs[1, 0], sharex=ax)
    axr.axhline(0.0, color=C_AXIS, lw=0.8)
    axr.plot(a_meas, resid_eps, color=C_OBSERVED, lw=1.2, label="$\\varepsilon$")
    axr.plot(a_meas, resid_over, color="#86b6ef", lw=1.2, label="peak above $K$")
    axr.set_xlabel("$\\alpha = \\rho_{max} = r_{max}\\,\\delta t$")
    axr.set_ylabel("measured $-$ exact")
    axr.set_xlim(0, A_ESCAPE)
    both = np.concatenate([resid_eps, resid_over])
    lim = max(1e-15, float(np.nanmax(np.abs(both))) * 1.6)
    axr.set_ylim(-lim, lim)
    axr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    _panel_tag(axr, "c")

    # (b) per-step decay
    ax2 = fig.add_subplot(gs[0, 1])
    _regime_bands(ax2, alpha_max=A_PERIOD_2)
    ax2.plot(a_dense[a_dense <= A_PERIOD_2],
             decay_per_step(a_dense[a_dense <= A_PERIOD_2]),
             color=C_FRACTIONAL, lw=3.2, solid_capstyle="round", zorder=3)
    ok = np.isfinite(lam_meas)
    ax2.plot(lam_alphas[ok], lam_meas[ok], "o", color=C_OBSERVED, ms=4.2,
             mec=C_SURFACE, mew=1.0, linestyle="none", zorder=4)
    ax2.set_ylabel("convergence factor per step")
    ax2.set_title("Damping: $|1-\\alpha|$ per step")
    ax2.set_xlim(0, A_PERIOD_2)
    ax2.set_ylim(0, 1.18)
    ax2.annotate("superstable at $\\alpha=1$:\ntoo fast to measure",
                 xy=(1.0, 0.02), xytext=(1.0, 0.30), ha="center", fontsize=8.5,
                 color=C_TEXT_SECONDARY,
                 arrowprops=dict(arrowstyle="-", color=C_AXIS, lw=0.8))
    _panel_tag(ax2, "b")

    # (b') ring-down time
    ax3 = fig.add_subplot(gs[1, 1], sharex=ax2)
    a_r = np.linspace(0.02, 1.985, 1500)
    ax3.plot(a_r, ringdown_steps(a_r), color=C_FRACTIONAL, lw=LW_THIN)
    ax3.set_xlabel("$\\alpha$")
    ax3.set_ylabel("$\\tau/\\delta t$")
    ax3.set_yscale("log")
    ax3.set_xlim(0, A_PERIOD_2)
    ax3.set_ylim(0.05, 200)
    ax3.axvline(A_PERIOD_2, color=C_AXIS, lw=0.8, linestyle=(0, (4, 3)))
    ax3.text(1.93, 60, "$\\tau\\to\\infty$", ha="right", fontsize=8.5,
             color=C_TEXT_SECONDARY)
    _panel_tag(ax3, "d")

    # One legend for the whole figure: panels (a) and (b) use the same two
    # encodings, and a per-panel box collides with the curves in both.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.015), handlelength=1.8, fontsize=10)

    fig.suptitle("What sets the amplitude, and how fast it dies away",
                 fontsize=13.5, y=0.97)
    # subplots_adjust, not tight_layout: the gridspec already sets the spacing,
    # and tight_layout warns that it cannot handle the figure-level legend.
    fig.subplots_adjust(left=0.085, right=0.985, top=0.885, bottom=0.115)
    return _finish(fig, save_path, dpi)


def fig_m4(save_path, dpi, n_alpha=900, burn_in=300, rug=True,
           summary_csv=DEFAULT_SUMMARY_CSV):
    """
    Phase diagram. (a) the attractor of the flow and of the map versus alpha;
    (b) how much of the ringing a finite record can actually see.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))

    # ---- (a) bifurcation / envelope
    ax = axes[0]
    a_grid = np.linspace(0.02, A_ESCAPE, n_alpha)
    s_frac = np.linspace(0.0, 2.0, 220, endpoint=False)
    tail = flow_tail(s_frac, a_grid, burn_in=burn_in)

    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(tail)
        tail_masked = np.where(bad, np.nan, tail)
        lo = np.nanmin(tail_masked, axis=1)
        hi = np.nanmax(tail_masked, axis=1)
    escaped = np.any(bad, axis=1) | ~np.isfinite(lo)

    _regime_bands(ax, alpha_max=A_ESCAPE + 0.18)
    ax.fill_between(a_grid[~escaped], lo[~escaped], hi[~escaped],
                    color="#b7d3f6", linewidth=0, zorder=2,
                    label="range swept by the continuous flow")

    # the map's own attractor: the flow sampled at integer steps
    int_tail = flow_tail(np.array([0.0]), a_grid, burn_in=burn_in)
    more = [int_tail]
    a_col = a_grid.reshape(-1, 1)
    y = int_tail
    for _ in range(24):
        y = _forward(y, a_col, 1)
        more.append(y)
    orbit = np.concatenate(more, axis=1)
    orbit = np.where(np.isfinite(orbit), orbit, np.nan)
    A = np.repeat(a_grid[:, None], orbit.shape[1], axis=1)
    # ~22k points; rasterise this layer only, or the SVG runs to 12 MB and
    # every reader's PDF viewer crawls. Axes, text and the envelope stay vector.
    ax.plot(A.ravel(), orbit.ravel(), ".", color=C_OBSERVED, ms=0.8, alpha=0.55,
            zorder=3, linestyle="none", label="attractor at integer steps",
            rasterized=True)

    # ---- the critical orbit: F^n of the critical point x_c.
    # These are the supertrack functions. F^1 is exactly the upper edge of the
    # attractor in the chaotic regime and F^2 exactly the lower edge, so they
    # are the skeleton the whole diagram hangs on -- and F^1, F^2 are the peak
    # and trough of fig M3, whose gap is epsilon.
    #
    # Drawn only for alpha >= 1. Below that x_c > 1, the flow never reaches the
    # critical point, and F^1 would rise to 1.41 along a curve no trajectory
    # ever visits. All the curves meet at (1, 1), so clipping there costs
    # nothing and removes a genuinely misleading region.
    a_crit = np.linspace(A_SUPERSTABLE, A_ESCAPE, 900)
    orbit_c = critical_orbit(a_crit, N_CRITICAL_ORBIT)
    for k in range(N_CRITICAL_ORBIT - 1, -1, -1):
        lead = k < 2
        ax.plot(a_crit, orbit_c[k], color=C_CRITICAL,
                lw=1.5 if lead else 0.85, alpha=1.0 if lead else 0.5,
                zorder=4 if lead else 3.5,
                label="critical orbit  $F^n(x_c)$" if k == 0 else None)

    ax.plot(a_crit, critical_point(a_crit), color=C_TEXT_SECONDARY, lw=1.0,
            linestyle=(0, (5, 3)), zorder=4,
            label="critical point  $x_c=(1+\\alpha)/2\\alpha$")

    # Aqua sits at 2.74:1 against the surface, under the 3:1 gate, so the
    # relief rule applies: the two curves that carry the meaning are labelled
    # directly rather than left to colour alone.
    ax.annotate("$F(x_c)$", xy=(2.74, peak_height(2.74)), xytext=(2.30, 1.245),
                fontsize=9, color=C_CRITICAL, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=C_CRITICAL, lw=0.8))
    ax.annotate("$F^2(x_c)$", xy=(2.74, trough_height(2.74)),
                xytext=(2.30, 0.30), fontsize=9, color=C_CRITICAL,
                ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=C_CRITICAL, lw=0.8))

    ax.axvline(ALPHA_CAP_FIT, color=C_CONTINUOUS, lw=1.4, zorder=4)
    ax.text(ALPHA_CAP_FIT - 0.05, 0.74, "fitting cap 1.999", rotation=90,
            ha="right", va="top", fontsize=8.5, color=C_CONTINUOUS)

    if rug:
        rug_vals = fitted_alphas(summary_csv)
        _alpha_rug(ax, rug_vals)
        if len(rug_vals):
            ax.text(0.015, 0.075, f"fitted $\\alpha$, n = {len(rug_vals)}",
                    transform=ax.transAxes, fontsize=8.5, color=C_CONTINUOUS)

    ax.set_xlabel("$\\alpha = \\rho_{max}$")
    ax.set_ylabel("$x = N/K$  (after burn-in)")
    ax.set_title("Phase diagram of the fractional discrete logistic")
    ax.set_xlim(0, A_ESCAPE + 0.18)
    ax.set_ylim(-0.03, 1.45)
    handles, labels = ax.get_legend_handles_labels()
    handles[1] = Line2D([], [], marker="o", color=C_OBSERVED, ms=4,
                        linestyle="none")
    # Upper left: below alpha = 2 the attractor is a flat line at x = 1, so the
    # strip above it is the one large empty region left in this panel.
    ax.legend(handles, labels, loc="upper left", handlelength=1.4, fontsize=8.5,
              bbox_to_anchor=(0.015, 0.905), borderpad=0.5)
    _panel_tag(ax, "a")

    # ---- (b) identifiability heatmap
    ax2 = axes[1]
    a_h = np.linspace(0.05, A_ESCAPE, 240)
    w_h = np.linspace(2.0, 60.0, 200)
    Z = visible_ringing(a_h, w_h)

    # 240 x 200 quads: vector by default, and the single largest contributor to
    # the SVG size. Rasterise the mesh; the contour and labels stay vector.
    pcm = ax2.pcolormesh(a_h, w_h, Z.T, cmap=SEQ_CMAP, shading="nearest",
                         vmin=0.0, vmax=np.nanpercentile(Z, 99.5),
                         rasterized=True)
    cs = ax2.contour(a_h, w_h, Z.T, levels=[0.02], colors=[C_CONTINUOUS],
                     linewidths=1.6)
    ax2.clabel(cs, fmt={0.02: "2% of K"}, fontsize=8.5, inline=True)

    cbar = fig.colorbar(pcm, ax=ax2, pad=0.02)
    cbar.set_label("largest visible excursion, $|N/K - 1|$", fontsize=9.5)
    cbar.outline.set_edgecolor(C_AXIS)
    cbar.outline.set_linewidth(0.8)

    ax2.set_xlabel("$\\alpha = \\rho_{max}$")
    ax2.set_ylabel("record length in steps,  $T_{obs}/\\delta t$")
    ax2.set_title("How much of the ringing a finite record can see")
    ax2.grid(False)
    for b, name in ((A_SUPERSTABLE, "no ringing\nbelow $\\alpha=1$"),
                    (A_PERIOD_2, "sustained\nabove $\\alpha=2$")):
        ax2.axvline(b, color=C_SURFACE, lw=1.1, linestyle=(0, (4, 3)), zorder=3)
        ax2.text(b, w_h.max() * 0.985, name, rotation=90, ha="right", va="top",
                 fontsize=8, color=C_TEXT_SECONDARY, zorder=4)
    _panel_tag(ax2, "b")

    fig.tight_layout()
    return _finish(fig, save_path, dpi)


def fig_m5(save_path, dpi, n_alpha=48):
    """
    When does discreteness matter? Deviation from the continuous logistic with
    matched initial rate, split into the part a fit absorbs as a time shift and
    the part it cannot.
    """
    a_grid = np.geomspace(0.01, A_PERIOD_2 - 0.001, n_alpha)
    raw, shifted, shift = np.array([continuous_gap(a) for a in a_grid]).T

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    ax.fill_between(a_grid, shifted, raw, color="#cde2fb", linewidth=0, zorder=1,
                    label="absorbed by a time shift")
    ax.plot(a_grid, raw, color=C_FRACTIONAL, lw=LW_FIT, zorder=3,
            label="raw $\\sup|x_{frac} - x_{cont}|$")
    ax.plot(a_grid, shifted, color=C_CONTINUOUS, lw=LW_FIT, zorder=3,
            label="after optimal time shift (irreducible)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$\\alpha = \\rho_{max}$")
    ax.set_ylabel("deviation, in units of K")
    ax.set_title("Discreteness versus the continuous logistic")
    ax.legend(loc="upper left", handlelength=1.8, fontsize=9)
    ax.set_xlim(a_grid[0], a_grid[-1])
    ax.set_ylim(1e-4, 1.0)
    ax.axvline(A_SUPERSTABLE, color=C_AXIS, lw=0.8, linestyle=(0, (4, 3)))
    ax.text(0.35, 6e-3, "roughly $\\propto \\alpha$", fontsize=9.5,
            color=C_TEXT_SECONDARY)
    _panel_tag(ax, "a")

    ax2 = axes[1]
    ax2.plot(a_grid, shift, color=C_FRACTIONAL, lw=LW_FIT)
    ax2.set_xscale("log")
    ax2.set_xlabel("$\\alpha = \\rho_{max}$")
    ax2.set_ylabel("best time shift, in steps")
    ax2.set_title("The fractional iterate lags the ODE by $\\approx \\delta t$")
    ax2.set_xlim(a_grid[0], a_grid[-1])
    ax2.set_ylim(0, 1.4)
    ax2.axhline(1.0, color=C_AXIS, lw=0.8, linestyle=(0, (4, 3)))
    _panel_tag(ax2, "b")

    fig.text(0.5, -0.02,
             "Matched initial rate $\\rho = \\ln(1+\\alpha)/\\delta t$, so the two "
             "models leave $x_0$ at the same speed and the gap is purely the "
             "effect of discreteness.",
             ha="center", fontsize=9, color=C_TEXT_SECONDARY)
    fig.tight_layout()
    return _finish(fig, save_path, dpi)


FIGURES = {
    "M1": ("m1_parameter_roles", fig_m1),
    "M2": ("m2_trajectory_family", fig_m2),
    "M3": ("m3_amplitude_and_damping", fig_m3),
    "M4": ("m4_phase_diagram", fig_m4),
    "M5": ("m5_continuous_limit", fig_m5),
}


# ============================================================
# 5. Self-test of the analytic identities
# ============================================================

def self_test():
    """
    Check every law the figures assert, against the model as implemented in
    fit_logistic. If one of these fails the figures are drawing a claim that is
    no longer true.
    """
    rows = []

    def check(name, ok, detail):
        rows.append((name, "PASS" if ok else "FAIL", detail))

    # vectorised flow agrees with the scalar reference implementation
    s = np.linspace(0.0, 25.0, 400)
    a_ref = [0.4, 1.3, 1.9, 2.4]
    got = flow(s, a_ref)
    want = np.array([
        fractional_logistic_normalized(s, x0=X0_REF, alpha=a, delta_t=1.0,
                                       m=required_m(25.0, 1.0, MARGIN))
        for a in a_ref
    ])
    d = np.nanmax(np.abs(got - want))
    check("vectorised flow == scalar model", d < 1e-12, f"max diff {d:.2e}")

    # peak height law
    a_test = np.array([1.2, 1.5, 1.8, 2.0, 2.6])
    pk = measured_peak(a_test)
    err = np.max(np.abs(pk - peak_height(a_test)))
    check("peak == (1+a)^2/(4a)", err < 1e-6, f"max diff {err:.2e}")

    # peak is independent of x0
    pk_x0 = [measured_peak(np.array([1.6]), x0=v)[0] for v in (0.005, 0.01, 0.05)]
    spread = max(pk_x0) - min(pk_x0)
    check("peak independent of x0", spread < 1e-9, f"spread {spread:.2e}")

    # trough law, and the amplitude the paper quotes
    a_amp = np.array([1.05, 1.2, 1.5, 1.8, 2.0, 2.5, 2.9])
    pk_a, tr_a = measured_extrema(a_amp)
    err = np.nanmax(np.abs(tr_a - trough_height(a_amp)))
    check("trough == r^3(4-r)/(16a)", err < 1e-6, f"max diff {err:.2e}")

    err = np.nanmax(np.abs((pk_a - tr_a) - peak_to_trough(a_amp)))
    check("peak - trough == (a^2-1)^2/(16a)", err < 1e-6, f"max diff {err:.2e}")

    # the trough is one step after the peak, which is why it is F(peak)
    worst = 0.0
    for a in (1.2, 1.6, 2.0, 2.6):
        span = rise_steps(a, X0_REF) * 1.6 + 10.0
        ss = np.linspace(0.0, span, 200001)
        x = fractional_logistic_normalized(ss, x0=X0_REF, alpha=a, delta_t=1.0,
                                           m=required_m(span, 1.0, MARGIN))
        ups = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])) + 1
        dns = np.flatnonzero((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])) + 1
        dns = dns[dns > ups[0]]
        worst = max(worst, abs((ss[dns[0]] - ss[ups[0]]) - 1.0))
    check("trough is 1 step after the peak", worst < 1e-3,
          f"max diff {worst:.2e} steps")

    # the claim the M4 overlay makes: the critical orbit bounds the attractor
    worst = 0.0
    for a in (2.7, 2.9):
        y = 0.31
        for _ in range(3000):
            y = (1.0 + a) * y - a * y * y
        orb = []
        for _ in range(4000):
            y = (1.0 + a) * y - a * y * y
            orb.append(y)
        orb = np.array(orb)
        f1, f2 = critical_orbit(np.array([a]), 2)[:, 0]
        worst = max(worst, abs(orb.max() - f1), abs(orb.min() - f2))
    check("F(x_c), F^2(x_c) bound the attractor", worst < 1e-5,
          f"max diff {worst:.2e}")

    # period is 2 delta_t. Crossings are only counted while the deviation is
    # still well above roundoff; once |x-1| reaches 1e-16 the sign of x-1 is
    # noise and flips at every sample.
    worst = 0.0
    for a in (1.2, 1.5, 1.8, 1.95):
        ss = np.linspace(0.0, 40.0, 40001)
        x = fractional_logistic_normalized(ss, x0=X0_REF, alpha=a, delta_t=1.0,
                                           m=required_m(40.0, 1.0, MARGIN))
        dev = x - 1.0
        live = np.abs(dev) > 1e-10
        idx = np.flatnonzero((np.diff(np.sign(dev)) != 0) & live[:-1] & live[1:])
        zc = ss[idx][-8:]
        worst = max(worst, abs(np.mean(np.diff(zc)) - 1.0))
    check("half-period == delta_t", worst < 1e-3, f"max diff {worst:.2e}")

    # per-step decay factor
    worst = 0.0
    for a in (0.3, 0.6, 1.3, 1.6, 1.9):
        r = measured_decay(a)
        worst = max(worst, abs(r - abs(1.0 - a)))
    check("decay factor == |1-alpha|", worst < 1e-2, f"max diff {worst:.2e}")

    # escape boundary at alpha = 3. Overflow past the boundary is the point of
    # the test, so the warning it raises is expected.
    ss = np.linspace(0.0, 45.0, 4000)
    m = required_m(45.0, 1.0, MARGIN)
    with np.errstate(over="ignore", invalid="ignore"):
        inside = fractional_logistic_normalized(ss, x0=X0_REF, alpha=2.99,
                                                delta_t=1.0, m=m)
        outside = fractional_logistic_normalized(ss, x0=X0_REF, alpha=3.05,
                                                 delta_t=1.0, m=m)
    check("bounded at alpha = 2.99",
          np.all(np.isfinite(inside)) and np.nanmin(inside) >= 0.0,
          f"min {np.nanmin(inside):.4f}")
    check("escapes at alpha = 3.05", not np.all(np.isfinite(outside)),
          f"finite fraction {np.mean(np.isfinite(outside)):.2f}")

    # regime boundaries: count the distinct points of the map's attractor just
    # inside each band. These constants are quoted in every figure's shading,
    # so they get checked rather than trusted.
    def attractor_period(a, burn_in=4000, n=64, tol=1e-6):
        x = X0_REF
        for _ in range(burn_in):
            x = (1.0 + a) * x - a * x * x
        orbit = []
        for _ in range(n):
            x = (1.0 + a) * x - a * x * x
            orbit.append(x)
        orbit = np.sort(np.array(orbit))
        return int(1 + np.sum(np.diff(orbit) > tol))

    bands = [(1.5, 1, "period 1 below alpha=2"),
             (2.2, 2, "period 2 in (2, sqrt6)"),
             (2.50, 4, "period 4 in (sqrt6, 2.5699)")]
    for a, want, name in bands:
        got = attractor_period(a)
        check(f"{name}", got == want, f"alpha={a}: period {got}, want {want}")
    check("period-4 edge ordering",
          A_SUPERSTABLE < A_PERIOD_2 < A_PERIOD_4 < A_CHAOS < A_ESCAPE,
          f"{A_PERIOD_4:.4f} < {A_CHAOS:.4f}")

    # conjugacy to the standard logistic map, r = 1 + alpha
    a = 1.7
    r = 1.0 + a
    u = 0.31
    x = (1.0 + a) * u / a
    lhs = ((1.0 + a) * x - a * x * x) * a / (1.0 + a)
    rhs = r * u * (1.0 - u)
    check("conjugate to r u(1-u), r = 1+alpha", abs(lhs - rhs) < 1e-12,
          f"diff {abs(lhs - rhs):.2e}")

    width = max(len(r[0]) for r in rows)
    print("\nSelf-test of the analytic identities")
    print("=" * (width + 22))
    for name, status, detail in rows:
        print(f"  {name.ljust(width)}  {status}   {detail}")
    n_fail = sum(1 for _, s_, _ in rows if s_ == "FAIL")
    print("=" * (width + 22))
    print(f"  {len(rows) - n_fail}/{len(rows)} passed\n")
    return n_fail == 0


# ============================================================
# 6. CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figure", default="all",
                        help="M1..M5, or 'all' (default)")
    parser.add_argument("--outdir", default=MODEL_FIGURE_DIR)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--no-rug", action="store_true",
                        help="drop the fitted-alpha rug from the phase diagram, "
                             "for a purely theoretical version")
    parser.add_argument("--summary-csv", default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--self-test", action="store_true",
                        help="check the analytic identities against the model "
                             "and exit")
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(0 if self_test() else 1)

    apply_house_style()
    os.makedirs(args.outdir, exist_ok=True)

    keys = list(FIGURES) if args.figure == "all" else [args.figure.upper()]
    for key in keys:
        if key not in FIGURES:
            raise SystemExit(f"unknown figure {key!r}; choose from {list(FIGURES)}")
        stem, fn = FIGURES[key]
        path = os.path.join(args.outdir, stem + ".svg")
        print(f"{key}: {fn.__doc__.strip().splitlines()[0]}")
        if key == "M4":
            fig = fn(path, args.dpi, rug=not args.no_rug,
                     summary_csv=args.summary_csv)
        else:
            fig = fn(path, args.dpi)
        plt.close(fig)

    print(f"\nFigures written to {args.outdir}")


if __name__ == "__main__":
    main()
