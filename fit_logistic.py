# -*- coding: utf-8 -*-
"""
Fractional discrete logistic model fitting, runnable outside Colab.

Contains sections 1-9 of discrete_logistic_luke.py (the model + fitting code),
with the Colab/ipywidgets exploration cells removed and figures written to disk
instead of shown inline.

Usage:
    python fit_logistic.py                      # fit every sheet, write summary + plots
    python fit_logistic.py --sheet Rhino        # fit a single sheet
    python fit_logistic.py --sheet Yeast --fit-space log --fit-delta-t
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # write figures to file, no display needed
import matplotlib.pyplot as plt

from scipy.optimize import least_squares


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EXCEL = os.path.join(HERE, "Logistic_growth_data.xlsx")
FIGURE_DIR = os.path.join(HERE, "figures")

# Sheets that hold references/metadata rather than a time series.
SKIP_SHEETS = {"Sheet13"}

# Sheets whose first row is data, not a header.
NO_HEADER_SHEETS = {"Paramecium caudatum"}

# Upper bound on backward/forward iterations, to bound cost when delta_t
# is fitted and drifts small.
M_CAP = 2500

# Leading observations to drop, keyed by sheet, in time_relative units of the
# untrimmed series. The Peregrine Falcon record opens with a DDT-era crash
# (5 birds in 1960 down to 1 by 1970) and only starts growing once the
# population bottoms out. Logistic growth has no decline phase, so the crash
# is not something the model can represent; fitting from the bottom of the
# trough onward is the part of the record that is actually logistic.
TRIM_BEFORE = {"Peregrine Falcon": 12.0}

# ---- Chart style -------------------------------------------------------
# Categorical slots 1 and 2 of the reference palette. Both hues clear the
# lightness band, chroma floor, all-pairs CVD separation, normal-vision
# floor and 3:1 surface contrast, in light and dark mode (validated, not
# eyeballed). Colour follows the entity: the fractional model's curve and
# its integer-step markers share one hue and differ by marker shape, so a
# reader never has to learn two colours for one model.
C_FRACTIONAL = "#2a78d6"   # slot 1, blue
C_CONTINUOUS = "#eb6834"   # slot 2, orange
C_OBSERVED = "#0b0b0b"     # text-primary ink: data is not a model, so it
                           # stays neutral and lets the fits carry colour
C_SURFACE = "#fcfcfb"      # chart surface, also the mark ring colour
C_GRID = "#e6e5e1"         # one step off surface, recessive
C_AXIS = "#8a8983"
C_TEXT_SECONDARY = "#52514e"

LW_FIT = 2.6               # spec floor is 2px; thicker reads better at the
                           # size these figures are viewed
MS_DATA = 8.5              # marker spec is >= 8px
RING = 2.0                 # surface ring, in points
MAX_STEP_MARKERS = 40      # thin model-step markers past this many


def apply_house_style():
    """
    Chart defaults: recessive grid and axes, data as the only loud thing.
    """
    plt.rcParams.update({
        "figure.facecolor": C_SURFACE,
        "axes.facecolor": C_SURFACE,
        "savefig.facecolor": C_SURFACE,
        "axes.edgecolor": C_AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_TEXT_SECONDARY,
        "axes.labelsize": 11,
        "axes.titlesize": 13.5,
        "axes.titleweight": "medium",
        "axes.titlepad": 12,
        "axes.grid": True,
        "axes.axisbelow": True,          # grid never sits on top of data
        "grid.color": C_GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",           # gridlines are solid, never dashed
        "xtick.color": C_TEXT_SECONDARY,
        "ytick.color": C_TEXT_SECONDARY,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": C_GRID,
        "legend.fancybox": False,
        "legend.fontsize": 9.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "font.size": 10,
    })


# ============================================================
# 1. Core model definitions
# ============================================================

def F_alpha(x, alpha):
    """
    Normalized discrete logistic map.

        x_{n+1} = F_alpha(x_n)
        F_alpha(x) = (1 + alpha)x - alpha x^2

    where x = N/K and alpha = rho_max = r_max * delta_t (paper Eq. 52/261).
    """
    x = np.asarray(x, dtype=float)
    return (1.0 + alpha) * x - alpha * x**2


def H_alpha_zero_branch(y, alpha):
    """
    Inverse branch of F_alpha that moves backward toward x = 0.

        H_alpha(y) = [(1+alpha) - sqrt((1+alpha)^2 - 4 alpha y)] / (2 alpha)

    This branch satisfies H_alpha(0) = 0. Values outside the real domain
    return nan.

    The formula above is evaluated in its conjugate form

        H_alpha(y) = 2y / [(1+alpha) + sqrt((1+alpha)^2 - 4 alpha y)]

    which is algebraically identical but numerically stable. The direct form
    subtracts two nearly equal quantities when y is small, and repeated
    application drives y toward zero geometrically, so it loses all
    significant digits after roughly 50 iterations in double precision and
    collapses to exactly 0. The conjugate form has no such cancellation.
    """
    y = np.asarray(y, dtype=float)

    if np.isclose(alpha, 0.0):
        return y

    disc = (1.0 + alpha)**2 - 4.0 * alpha * y

    out = np.full(np.shape(y), np.nan, dtype=float)
    valid = disc >= 0.0
    out[valid] = 2.0 * y[valid] / ((1.0 + alpha) + np.sqrt(disc[valid]))

    return out


def iterate_forward(x, alpha, n):
    """Apply F_alpha n times."""
    out = np.asarray(x, dtype=float)
    for _ in range(int(n)):
        out = F_alpha(out, alpha)
    return out


def iterate_inverse_zero_branch(x, alpha, n):
    """Apply H_alpha n times using the zero branch."""
    out = np.asarray(x, dtype=float)
    for _ in range(int(n)):
        out = H_alpha_zero_branch(out, alpha)
    return out


def required_m(t_max, delta_t, margin=75):
    """
    Smallest safe number of backward/forward iterations for a given time span.

    Near x = 0 the inverse map contracts by 1/(1+alpha) per step, so
    H^m(x0) ~ phi(x0) (1+alpha)^-m and the interpolation argument is

        (1+alpha)^s H^m(x0) ~ phi(x0) (1+alpha)^(s-m)

    That argument must stay inside the domain where F^m remains bounded,
    which requires m > s_max = t_max / delta_t. If m is too small the
    forward iteration overflows and the model returns nan/inf, which in
    turn flat-lines the optimizer. There is no penalty for larger m once
    the inverse branch is evaluated stably, so add a margin.

    The margin also controls accuracy. The approximation converges to the
    true fractional iterate roughly like (1+alpha)^-margin, so small alpha
    needs a larger margin; 75 keeps all datasets here converged to well
    past the precision of the data.
    """
    s_max = float(t_max) / float(delta_t)
    return int(np.ceil(s_max)) + int(margin)


def fractional_logistic_normalized(t, x0, alpha, delta_t=1.0, m=30):
    """
    Real-valued fractional iterate of the discrete logistic recurrence.

        x_m(t) = F_alpha^m( (1 + alpha)^(t/delta_t) H_alpha^m(x0) )

    One discrete step corresponds to delta_t of physical time, so the
    fractional step count is s = t / delta_t. See required_m for how to
    choose m; too small an m makes this return nan.
    """
    t = np.asarray(t, dtype=float)

    if delta_t <= 0:
        raise ValueError("delta_t must be positive.")

    if not (0 < x0 < 1):
        return np.full_like(t, np.nan, dtype=float)

    if alpha <= 0:
        return np.full_like(t, np.nan, dtype=float)

    # Move backward toward zero
    y0 = iterate_inverse_zero_branch(x0, alpha, m)

    if not np.all(np.isfinite(y0)):
        return np.full_like(t, np.nan, dtype=float)

    # Local exponential interpolation near zero, then move forward again
    y = (1.0 + alpha)**(t / delta_t) * y0

    return iterate_forward(y, alpha, m)


def fractional_logistic_population(t, K, x0, alpha, delta_t=1.0, m=30):
    """Population-scale version: N(t) = K x(t)."""
    x = fractional_logistic_normalized(
        t=t,
        x0=x0,
        alpha=alpha,
        delta_t=delta_t,
        m=m
    )
    return K * x


def continuous_logistic_population(t, K, x0, rho):
    """
    Standard continuous logistic ODE solution.

        x(t) = 1 / [1 + A exp(-rho t)],  A = (1 - x0)/x0
    """
    t = np.asarray(t, dtype=float)

    if not (0 < x0 < 1):
        return np.full_like(t, np.nan, dtype=float)

    if rho <= 0:
        return np.full_like(t, np.nan, dtype=float)

    A = (1.0 - x0) / x0
    return K / (1.0 + A * np.exp(-rho * t))


# ============================================================
# 2. Error metrics
# ============================================================

def compute_error_metrics(y_obs, y_pred, num_params):
    """
    Fit metrics. Main one is NRMSE_range; AICc assumes Gaussian residuals
    on the population scale and is only comparable at equal fit_space.
    """
    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = np.isfinite(y_obs) & np.isfinite(y_pred) & (y_obs > 0) & (y_pred > 0)
    y = y_obs[mask]
    yh = y_pred[mask]

    n = len(y)
    if n == 0:
        return {
            "n": 0,
            "RMSE": np.nan,
            "MAE": np.nan,
            "NRMSE_range": np.nan,
            "NRMSE_mean": np.nan,
            "R2": np.nan,
            "log_RMSE": np.nan,
            "AICc": np.nan
        }

    resid = y - yh
    sse = np.sum(resid**2)

    rmse = np.sqrt(np.mean(resid**2))
    mae = np.mean(np.abs(resid))

    y_range = np.max(y) - np.min(y)
    y_mean = np.mean(y)

    nrmse_range = rmse / y_range if y_range > 0 else np.nan
    nrmse_mean = rmse / y_mean if y_mean > 0 else np.nan

    sst = np.sum((y - np.mean(y))**2)
    r2 = 1.0 - sse / sst if sst > 0 else np.nan

    eps = 1e-12
    log_rmse = np.sqrt(np.mean((np.log(y + eps) - np.log(yh + eps))**2))

    k = int(num_params)
    if n > k + 1 and sse > 0:
        aic = n * np.log(sse / n) + 2 * k
        aicc = aic + (2 * k * (k + 1)) / (n - k - 1)
    else:
        aicc = np.nan

    return {
        "n": n,
        "RMSE": rmse,
        "MAE": mae,
        "NRMSE_range": nrmse_range,
        "NRMSE_mean": nrmse_mean,
        "R2": r2,
        "log_RMSE": log_rmse,
        "AICc": aicc
    }


# ============================================================
# 3. Excel loading
# ============================================================

def numeric_column_pairs(excel_path, sheet_name):
    """
    Numeric columns of a sheet, grouped into consecutive (time, population)
    pairs. Several sheets store repeated replicates side by side as
    x, y, x.1, y.1, x.2, y.2, ... so pair k is replicate k.
    """
    header = None if sheet_name in NO_HEADER_SHEETS else 0
    df_raw = pd.read_excel(excel_path, sheet_name=sheet_name, header=header)

    df_num = df_raw.apply(pd.to_numeric, errors="coerce")
    numeric_cols = [c for c in df_num.columns if df_num[c].notna().sum() > 0]

    pairs = [
        (numeric_cols[i], numeric_cols[i + 1])
        for i in range(0, len(numeric_cols) - 1, 2)
    ]
    return df_num, pairs


def count_replicates(excel_path, sheet_name):
    """Number of side-by-side (time, population) replicates in a sheet."""
    _, pairs = numeric_column_pairs(excel_path, sheet_name)
    return len(pairs)


def load_population_dataset_from_excel(
    excel_path,
    sheet_name=0,
    time_col=None,
    population_col=None,
    replicate=0,
    trim_before=None
):
    """
    Load a two-column (time, population) dataset from an Excel sheet.

    If time_col and population_col are not given, the columns are taken from
    replicate `replicate` (0-based) of the numeric column pairs. Sheets in
    NO_HEADER_SHEETS are read with header=None because their first row
    holds data.
    """
    if time_col is None or population_col is None:
        df, pairs = numeric_column_pairs(excel_path, sheet_name)

        if not pairs:
            raise ValueError(
                f"Could not find two numeric columns in sheet {sheet_name}."
            )

        if replicate >= len(pairs):
            raise ValueError(
                f"Sheet {sheet_name} has {len(pairs)} replicate(s); "
                f"replicate index {replicate} is out of range."
            )

        time_col, population_col = pairs[replicate]
    else:
        header = None if sheet_name in NO_HEADER_SHEETS else 0
        df = pd.read_excel(excel_path, sheet_name=sheet_name, header=header)

    data = df[[time_col, population_col]].copy()
    data.columns = ["time", "population"]

    data["time"] = pd.to_numeric(data["time"], errors="coerce")
    data["population"] = pd.to_numeric(data["population"], errors="coerce")

    data = data.dropna()
    data = data[data["population"] > 0]
    data = data.sort_values("time")

    # Average any duplicate time points
    data = data.groupby("time", as_index=False)["population"].mean()

    # Shift time so the first observation is t = 0
    data["time_relative"] = data["time"] - data["time"].min()

    # Drop a leading stretch that the logistic model cannot represent, then
    # re-zero so the retained record still starts at t = 0. trim_before is
    # given in time_relative units of the untrimmed series.
    if trim_before is None:
        trim_before = TRIM_BEFORE.get(sheet_name)

    if trim_before:
        kept = data[data["time_relative"] >= float(trim_before)].copy()

        if len(kept) < 4:
            raise ValueError(
                f"Trimming {sheet_name} at {trim_before} leaves only "
                f"{len(kept)} points."
            )

        data = kept
        data["time_relative"] = data["time_relative"] - data["time_relative"].min()
        data = data.reset_index(drop=True)

    return data


# ============================================================
# 4. Residual functions for fitting
# ============================================================

def residual_vector(y_obs, y_pred, fit_space="linear"):
    """
    Residuals used by the optimizer.

        "linear"   : population values directly, scaled by data range
        "log"      : log population, for data spanning orders of magnitude
        "relative" : fractional error
    """
    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if np.any(~np.isfinite(y_pred)) or np.any(y_pred <= 0):
        return np.ones_like(y_obs) * 1e6

    eps = 1e-12

    if fit_space == "linear":
        scale = np.max(y_obs) - np.min(y_obs)
        if scale <= 0:
            scale = np.mean(y_obs)
        if scale <= 0:
            scale = 1.0
        return (y_pred - y_obs) / scale

    elif fit_space == "log":
        return np.log(y_pred + eps) - np.log(y_obs + eps)

    elif fit_space == "relative":
        return (y_pred - y_obs) / np.maximum(y_obs, eps)

    raise ValueError("fit_space must be 'linear', 'log', or 'relative'.")


# ============================================================
# 5. Fit fractional discrete logistic model
# ============================================================

def fit_fractional_discrete_logistic(
    time,
    population,
    fixed_delta_t=1.0,
    fit_delta_t=False,
    m="auto",
    fit_space="linear",
    alpha_bounds=(1e-6, 1.999),
    fix_N0=True,
    verbose=False
):
    """
    Fit K and alpha (and optionally delta_t) of the fractional discrete
    logistic model. alpha is the paper's rho_max = r_max * delta_t
    (Eq. 52/261); this fit reports two derived dimensional rates, r_max =
    alpha/delta_t and r_eff = ln(1+alpha)/delta_t (Eq. 205) - see the r_max
    and r_eff assignments below for why they differ and which is which.

    With fix_N0=True (default) the initial population is held at the first
    observed value rather than fitted, since it is measured data, and x0 is
    the derived quantity N0/K. Set fix_N0=False to recover the older
    behaviour where x0 is free.

    For most datasets, fix delta_t to the sampling interval or the
    biological generation/cycle interval.
    """
    time = np.asarray(time, dtype=float)
    y = np.asarray(population, dtype=float)

    t = time - np.min(time)

    y0 = y[0]
    ymax = np.max(y)

    if ymax <= 0:
        raise ValueError("Population values must be positive.")

    K_guess = 1.2 * ymax
    K_lower = max(1.001 * y0, 0.05 * ymax)
    K_upper = 50.0 * ymax

    x0_guess = np.clip(y0 / K_guess, 1e-4, 0.95)

    positive_diffs = np.diff(np.sort(np.unique(t)))
    median_dt = np.median(positive_diffs) if len(positive_diffs) > 0 else 1.0

    if fixed_delta_t is None:
        fixed_delta_t = median_dt
        fit_delta_t = True

    # Early exponential growth gives the initial alpha guess
    if len(y) >= 2 and y[1] > 0 and y[0] > 0 and t[1] > t[0]:
        early_rate = np.log(y[1] / y[0]) / (t[1] - t[0])
        alpha_guess = np.exp(early_rate * fixed_delta_t) - 1.0
    else:
        alpha_guess = 0.5

    alpha_guess = np.clip(alpha_guess, alpha_bounds[0] * 10, alpha_bounds[1] * 0.8)

    # m must exceed the number of discrete steps spanned by the data. When
    # delta_t is fitted this is resolved per evaluation, since a small
    # delta_t means many steps; M_CAP keeps the cost bounded.
    m_spec = m

    def resolve_m(delta_t):
        if m_spec != "auto":
            return int(m_spec)
        return min(M_CAP, required_m(np.max(t), delta_t))

    # N0 is observed, not inferred: it is the population at the first time
    # point. Fixing it removes a free parameter and stops the optimizer from
    # using N0 as a shape knob to buy curvature elsewhere in the curve.
    # x0 = N0/K then varies with K rather than being independent.
    N0_obs = float(y[0])

    if fit_delta_t:
        # The continuous logistic model is the delta_t -> 0 limit of this
        # one (paper Appendix D/E), so this fit only nests the continuous
        # model - guaranteeing R2 at least matches it - once delta_t is
        # itself free to shrink toward that limit. Cap how far it can shrink
        # by keeping required_m within M_CAP: going smaller would just be
        # silently truncated to M_CAP anyway, which degrades the fit instead
        # of improving it. This scales the floor to each dataset's own time
        # span so cost stays bounded regardless of how long the record is.
        dt_lower = max(1e-6, np.max(t) / (M_CAP - 75))
        dt_upper = max(10 * dt_lower, 5.0 * median_dt, fixed_delta_t)
    else:
        dt_lower = max(1e-6, 0.05 * median_dt)
        dt_upper = max(10 * dt_lower, 5.0 * median_dt)

    if fix_N0:
        free_names = ["K", "alpha"]
        theta0 = [K_guess, alpha_guess]
        lower = [K_lower, alpha_bounds[0]]
        upper = [K_upper, alpha_bounds[1]]
    else:
        free_names = ["K", "x0", "alpha"]
        theta0 = [K_guess, x0_guess, alpha_guess]
        lower = [K_lower, 1e-6, alpha_bounds[0]]
        upper = [K_upper, 0.999999, alpha_bounds[1]]

    if fit_delta_t:
        free_names = free_names + ["delta_t"]
        theta0 = theta0 + [fixed_delta_t]
        lower = lower + [dt_lower]
        upper = upper + [dt_upper]

    theta0 = np.array(theta0, dtype=float)
    lower = np.array(lower, dtype=float)
    upper = np.array(upper, dtype=float)

    def unpack(theta):
        """Map the free parameter vector to (K, x0, alpha, delta_t)."""
        vals = dict(zip(free_names, theta))
        K = vals["K"]
        alpha = vals["alpha"]
        delta_t = vals["delta_t"] if fit_delta_t else fixed_delta_t
        x0 = (N0_obs / K) if fix_N0 else vals["x0"]
        return K, x0, alpha, delta_t

    def objective(theta):
        K, x0, alpha, delta_t = unpack(theta)
        pred = fractional_logistic_population(
            t=t, K=K, x0=x0, alpha=alpha, delta_t=delta_t, m=resolve_m(delta_t)
        )
        return residual_vector(y, pred, fit_space=fit_space)

    result = least_squares(
        objective,
        theta0,
        bounds=(lower, upper),
        max_nfev=5000,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10
    )

    K_fit, x0_fit, alpha_fit, delta_t_fit = unpack(result.x)
    num_params = len(free_names)

    # Two distinct dimensional rates follow from (alpha, delta_t); they are
    # not the same number except as alpha -> 0, so both are kept rather than
    # picked between:
    #
    # r_max = alpha / delta_t is the direct algebraic inverse of the paper's
    # defining relation alpha = rho_max = r_max * delta_t (paper Eq. 52/261).
    # It is the rate that was used to construct the forward-difference
    # recurrence in the first place.
    #
    # r_eff = ln(1 + alpha) / delta_t is the paper's "matched early-growth"
    # rate (Eq. 205): the continuous-time rate whose growth factor over one
    # delta_t, e^(r_eff * delta_t), equals the discrete map's actual
    # per-step multiplier (1 + alpha). It is the rate directly comparable to
    # a continuous logistic model's independently fitted rate, since that
    # rate governs exponential growth near N=0 the same way.
    r_max_fit = alpha_fit / delta_t_fit
    r_eff_fit = np.log1p(alpha_fit) / delta_t_fit
    N0_fit = K_fit * x0_fit
    m_fit = resolve_m(delta_t_fit)

    pred = fractional_logistic_population(
        t=t, K=K_fit, x0=x0_fit, alpha=alpha_fit, delta_t=delta_t_fit, m=m_fit
    )

    metrics = compute_error_metrics(y, pred, num_params=num_params)

    # A parameter resting on its bound is not a fitted value: the optimizer
    # wanted to go further and was stopped. Usually it means the model
    # cannot reproduce the data shape (so K runs away to flatten the curve)
    # or that delta_t is forcing alpha past the stable range.
    at_bounds = [
        name
        for name, val, lo, hi in zip(free_names, result.x, lower, upper)
        if np.isclose(val, lo, rtol=1e-6) or np.isclose(val, hi, rtol=1e-6)
    ]

    fit = {
        "model": "fractional_discrete_logistic",
        "at_bounds": at_bounds,
        "success": result.success,
        "message": result.message,
        "K": K_fit,
        "x0": x0_fit,
        "N0": N0_fit,
        "alpha": alpha_fit,
        "delta_t": delta_t_fit,
        "r_max": r_max_fit,
        "r_eff": r_eff_fit,
        "m": m_fit,
        "N0_fixed": bool(fix_N0),
        "num_params": num_params,
        "fit_space": fit_space,
        "time_relative": t,
        "observed": y,
        "predicted": pred,
        "metrics": metrics
    }

    if verbose:
        print("Fractional discrete logistic fit")
        print("--------------------------------")
        print(f"success       = {fit['success']}")
        print(f"K             = {K_fit:.6g}")
        print(f"N0            = {N0_fit:.6g}"
              f"{'  (fixed at first observation)' if fix_N0 else '  (fitted)'}")
        print(f"x0 = N0/K     = {x0_fit:.6g}")
        print(f"alpha         = {alpha_fit:.6g}")
        print(f"delta_t       = {delta_t_fit:.6g}")
        print(f"m (iterations)= {m_fit}")
        print(f"r_max=alpha/dt        = {r_max_fit:.6g}  (paper Eq. 52/261)")
        print(f"r_eff=ln(1+alpha)/dt  = {r_eff_fit:.6g}  (paper Eq. 205, matched rate)")
        print(f"NRMSE_range   = {metrics['NRMSE_range']:.6g}")
        print(f"RMSE          = {metrics['RMSE']:.6g}")
        print(f"R2            = {metrics['R2']:.6g}")
        print(f"AICc          = {metrics['AICc']:.6g}")

    return fit


# ============================================================
# 6. Fit standard continuous logistic model for comparison
# ============================================================

def fit_continuous_logistic(time, population, fit_space="linear",
                            fix_N0=True, verbose=False):
    """
    Fit K and r_max of N(t) = K / [1 + A exp(-r_max t)] (paper Eq. 9/45).

    The paper's own symbol for this rate is r_max (Eq. 9: dN/dt = r_max N(1
    - N/K)) - it never calls a dimensional rate "rho". rho is reserved
    throughout the paper for rho_max, the dimensionless discrete step
    strength (this code's `alpha`). Naming this fit's rate "rho" invited
    exactly the confusion this was renamed to avoid: this r_max is an
    independent least-squares fit to the data and is a different quantity
    from the fractional model's r_max = alpha/delta_t, which is instead
    algebraically fixed by that model's own alpha and delta_t. The two
    coincide only as delta_t -> 0 (paper Claim 5 / Remark 2).

    As in the fractional fit, N0 is held at the first observed value by
    default and x0 = N0/K is derived, so the two models are compared on
    equal terms and with the same parameter count.
    """
    time = np.asarray(time, dtype=float)
    y = np.asarray(population, dtype=float)

    t = time - np.min(time)

    y0 = y[0]
    ymax = np.max(y)

    K_guess = 1.2 * ymax
    K_lower = max(1.001 * y0, 0.05 * ymax)
    K_upper = 50.0 * ymax

    x0_guess = np.clip(y0 / K_guess, 1e-4, 0.95)

    if len(y) >= 2 and y[1] > 0 and y[0] > 0 and t[1] > t[0]:
        r_max_guess = max(1e-6, np.log(y[1] / y[0]) / (t[1] - t[0]))
    else:
        r_max_guess = 0.5

    N0_obs = float(y0)

    if fix_N0:
        free_names = ["K", "r_max"]
        theta0 = np.array([K_guess, r_max_guess], dtype=float)
        lower = np.array([K_lower, 1e-8], dtype=float)
        upper = np.array([K_upper, 100.0], dtype=float)
    else:
        free_names = ["K", "x0", "r_max"]
        theta0 = np.array([K_guess, x0_guess, r_max_guess], dtype=float)
        lower = np.array([K_lower, 1e-6, 1e-8], dtype=float)
        upper = np.array([K_upper, 0.999999, 100.0], dtype=float)

    def unpack(theta):
        vals = dict(zip(free_names, theta))
        K = vals["K"]
        r_max = vals["r_max"]
        x0 = (N0_obs / K) if fix_N0 else vals["x0"]
        return K, x0, r_max

    def objective(theta):
        K, x0, r_max = unpack(theta)
        pred = continuous_logistic_population(t, K=K, x0=x0, rho=r_max)
        return residual_vector(y, pred, fit_space=fit_space)

    result = least_squares(
        objective,
        theta0,
        bounds=(lower, upper),
        max_nfev=5000,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10
    )

    K_fit, x0_fit, r_max_fit = unpack(result.x)
    N0_fit = K_fit * x0_fit
    num_params = len(free_names)

    at_bounds = [
        name
        for name, val, lo, hi in zip(free_names, result.x, lower, upper)
        if np.isclose(val, lo, rtol=1e-6) or np.isclose(val, hi, rtol=1e-6)
    ]

    pred = continuous_logistic_population(t, K=K_fit, x0=x0_fit, rho=r_max_fit)
    metrics = compute_error_metrics(y, pred, num_params=num_params)

    fit = {
        "model": "continuous_logistic",
        "success": result.success,
        "message": result.message,
        "at_bounds": at_bounds,
        "K": K_fit,
        "x0": x0_fit,
        "N0": N0_fit,
        "r_max": r_max_fit,
        "N0_fixed": bool(fix_N0),
        "num_params": num_params,
        "fit_space": fit_space,
        "time_relative": t,
        "observed": y,
        "predicted": pred,
        "metrics": metrics
    }

    if verbose:
        print("Continuous logistic fit")
        print("-----------------------")
        print(f"success       = {fit['success']}")
        print(f"K             = {K_fit:.6g}")
        print(f"N0            = {N0_fit:.6g}"
              f"{'  (fixed at first observation)' if fix_N0 else '  (fitted)'}")
        print(f"x0 = N0/K     = {x0_fit:.6g}")
        print(f"r_max         = {r_max_fit:.6g}")
        print(f"NRMSE_range   = {metrics['NRMSE_range']:.6g}")
        print(f"RMSE          = {metrics['RMSE']:.6g}")
        print(f"R2            = {metrics['R2']:.6g}")
        print(f"AICc          = {metrics['AICc']:.6g}")

    return fit


# ============================================================
# 6b. Scan over small variations of delta_t
# ============================================================

DEFAULT_DT_MULTIPLIERS = (0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.8, 1.0,
                          1.25, 1.5, 2.0, 3.0)


def describe_time_axis(raw_time):
    """
    Describe what the x axis means for a dataset.

    The model always runs on time_relative = raw_time - min(raw_time), in
    whatever unit the sheet's own x column uses. That unit is not recorded
    anywhere in the workbook, so the only thing that can be stated without
    guessing is the origin and the sampling step. Calendar years are the
    one case that is self-evident from the values themselves.
    """
    t = np.asarray(raw_time, dtype=float)
    t0, t1 = float(np.min(t)), float(np.max(t))
    step = sampling_interval(t)

    if 1800 < t0 < 2100 and 1800 < t1 < 2100:
        return f"years, t=0 at {t0:.0f}, sampling step {step:.4g}"

    return f"sheet x units, t=0 at x={t0:.4g}, sampling step {step:.4g}"


def sampling_interval(time):
    """Median spacing between distinct observation times."""
    t = np.asarray(time, dtype=float)
    diffs = np.diff(np.sort(np.unique(t)))
    return float(np.median(diffs)) if len(diffs) else 1.0


def scan_delta_t(
    time,
    population,
    dt_values=None,
    dt_multipliers=DEFAULT_DT_MULTIPLIERS,
    m="auto",
    fit_space="linear",
    alpha_bounds=(1e-6, 1.999),
    select_by="NRMSE_range",
    fix_N0=True,
    verbose=False
):
    """
    Fit the fractional model at each of several fixed delta_t values and
    return every fit plus the best one.

    delta_t is the physical time represented by one discrete update. It is
    not directly observable, so rather than fitting it as a free parameter
    (which trades off against alpha, since alpha = rho_max = r_max*delta_t)
    it is often better to scan a few plausible values and compare.

    All fits in the scan hold delta_t fixed, so they share the same number
    of free parameters and their metrics are directly comparable.

    Parameters
    ----------
    dt_values : sequence, optional
        Absolute delta_t values. If None, these are dt_multipliers times
        the median sampling interval of the data.
    select_by : str
        Metric used to pick the best fit. Lower is better for
        NRMSE_range, RMSE, MAE, log_RMSE and AICc; R2 is handled inverted.
    """
    time = np.asarray(time, dtype=float)
    population = np.asarray(population, dtype=float)

    base_dt = sampling_interval(time)

    if dt_values is None:
        dt_values = [mult * base_dt for mult in dt_multipliers]

    dt_values = sorted({float(v) for v in dt_values if v > 0})

    results = []
    for dt in dt_values:
        try:
            fit = fit_fractional_discrete_logistic(
                time=time,
                population=population,
                fixed_delta_t=dt,
                fit_delta_t=False,
                m=m,
                fit_space=fit_space,
                alpha_bounds=alpha_bounds,
                fix_N0=fix_N0,
                verbose=False
            )
            results.append(fit)
        except Exception as e:
            if verbose:
                print(f"  delta_t={dt:.4g}: failed ({e})")

    if not results:
        raise RuntimeError("No delta_t in the scan produced a usable fit.")

    def score(fit):
        v = fit["metrics"][select_by]
        if not np.isfinite(v):
            return np.inf
        return -v if select_by == "R2" else v

    # Capture the grid edges before adding the free-delta_t refinement below,
    # since that refinement is appended to the same list and would otherwise
    # be mistaken for the true high edge in the edge-of-grid check.
    grid_edge_low = results[0]["delta_t"]
    grid_edge_high = results[-1]["delta_t"]

    # The continuous logistic model is the delta_t -> 0 limit of this model
    # (paper Appendix D/E), so a fixed-delta_t grid alone cannot guarantee
    # this model fits at least as well as continuous: at any single fixed
    # delta_t both are 2-parameter fits (K, alpha) vs (K, r_max) - different,
    # not nested, families (paper Claim 5). Nesting only holds once delta_t
    # itself is free to shrink toward that limit. This single refinement,
    # seeded from the best grid point, adds that - one extra optimization
    # rather than a second, finer grid, to keep the added cost bounded.
    grid_best = min(results, key=score)
    try:
        refined = fit_fractional_discrete_logistic(
            time=time,
            population=population,
            fixed_delta_t=grid_best["delta_t"],
            fit_delta_t=True,
            m=m,
            fit_space=fit_space,
            alpha_bounds=alpha_bounds,
            fix_N0=fix_N0,
            verbose=False
        )
        results.append(refined)
    except Exception as e:
        if verbose:
            print(f"  free delta_t refinement failed ({e})")

    best = min(results, key=score)

    # If the winner sits at either end of the original grid, the optimum is
    # outside the scanned range and the reported delta_t is a grid artefact
    # rather than a fitted value. Likewise, if the metric barely moves across
    # the whole grid, delta_t is not identifiable from these data. The free
    # refinement above is exempt: an interior optimum found by continuous
    # search isn't a grid artefact even if it happens to land near an edge.
    scores = [score(f) for f in results]
    finite = [v for v in scores if np.isfinite(v)]
    spread = (max(finite) - min(finite)) / abs(min(finite)) if finite and min(finite) else 0.0

    best.setdefault("scan_notes", [])
    if len(dt_values) > 1 and best.get("num_params") == 2:
        if best["delta_t"] == grid_edge_low:
            best["scan_notes"].append(
                "best delta_t is at the LOW edge of the scan; true optimum may be smaller"
            )
        elif best["delta_t"] == grid_edge_high:
            best["scan_notes"].append(
                "best delta_t is at the HIGH edge of the scan; true optimum may be larger"
            )
    if spread < 0.05:
        best["scan_notes"].append(
            f"{select_by} varies only {100 * spread:.1f}% across the whole grid; "
            "delta_t is weakly identified"
        )

    if verbose:
        print(f"delta_t scan (base sampling interval = {base_dt:.4g}, "
              f"selecting on {select_by})")
        print(f"  {'delta_t':>10} {'alpha':>10} {'r_max':>10} {'K':>12} "
              f"{'RMSE':>10} {'NRMSE':>9} {'R2':>9}")
        for fit in results:
            tag = " (free)" if fit.get("num_params") == 3 else ""
            mark = "  <-- best" if fit is best else ""
            mt = fit["metrics"]
            print(f"  {fit['delta_t']:>10.4g} {fit['alpha']:>10.4g} "
                  f"{fit['r_max']:>10.4g} {fit['K']:>12.6g} "
                  f"{mt['RMSE']:>10.4g} {mt['NRMSE_range']:>9.4g} "
                  f"{mt['R2']:>9.5f}{tag}{mark}")
        for note in best["scan_notes"]:
            print(f"  NOTE: {note}")

    return results, best


# ============================================================
# 7. Plotting
# ============================================================

def ordinal(n):
    """1 -> '1st', 2 -> '2nd', 3 -> '3rd', 4 -> '4th', 11 -> '11th'."""
    n = int(n)
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }".replace(" ", "")


def save_paths(save_path):
    """
    Every figure is written as both PNG and SVG: PNG to drop into slides or
    a viewer, SVG as the vector original for a paper or further editing.
    """
    if not save_path:
        return []
    base, _ = os.path.splitext(save_path)
    return [base + ".png", base + ".svg"]


def format_fit_caption(fractional_fit, continuous_fit=None, scan_results=None,
                       select_by="NRMSE_range"):
    """
    Build the monospaced parameter block printed beneath a fit plot.

    Reports every fitted parameter and every error metric, so the figure is
    self-contained.
    """
    f = fractional_fit
    mt = f["metrics"]

    n0_tag = "fixed at first obs" if f.get("N0_fixed") else "fitted"

    lines = []
    lines.append(
        "FRACTIONAL DISCRETE LOGISTIC     "
        f"K = {f['K']:.6g}    N0 = {f['N0']:.6g} ({n0_tag})"
        f"    x0 = N0/K = {f['x0']:.6g}"
    )
    lines.append(
        f"  x_(n+1) = (1+a)x - a x^2       "
        f"delta_t = {f['delta_t']:.6g}    alpha = rho_max = {f['alpha']:.6g}"
        f"    m = {f['m']}"
    )
    lines.append(
        f"  {'':<33}"
        f"r_max = alpha/delta_t = {f['r_max']:.6g}"
        f"    r_eff = ln(1+alpha)/delta_t = {f['r_eff']:.6g}"
    )
    lines.append(
        f"  fit space = {f['fit_space']:<8}           "
        f"RMSE = {mt['RMSE']:.6g}    NRMSE_range = {mt['NRMSE_range']:.4g}"
        f"    MAE = {mt['MAE']:.6g}"
    )
    lines.append(
        f"  n = {mt['n']:<4} params = {f['num_params']}            "
        f"R2 = {mt['R2']:.6f}    log_RMSE = {mt['log_RMSE']:.4g}"
        f"    AICc = {mt['AICc']:.6g}"
    )

    if continuous_fit is not None:
        c = continuous_fit
        cm = c["metrics"]
        lines.append("")
        lines.append(
            "CONTINUOUS LOGISTIC (reference)  "
            f"K = {c['K']:.6g}    N0 = {c['N0']:.6g}"
            f" ({'fixed at first obs' if c.get('N0_fixed') else 'fitted'})"
            f"    x0 = {c['x0']:.6g}    r_max = {c['r_max']:.6g}"
        )
        lines.append(
            f"  dN/dt = r_max N (1 - N/K)      "
            f"RMSE = {cm['RMSE']:.6g}    NRMSE_range = {cm['NRMSE_range']:.4g}"
            f"    R2 = {cm['R2']:.6f}    AICc = {cm['AICc']:.6g}"
        )

    if scan_results:
        lines.append("")
        lines.append(f"DELTA_T SCAN (best row selected on {select_by}, marked *)")
        lines.append(
            f"  {'delta_t':>9} {'alpha':>9} {'r_max':>9} {'K':>11} "
            f"{'RMSE':>10} {'NRMSE':>8} {'R2':>9}"
        )
        for fit in scan_results:
            mark = " *" if fit is f else "  "
            tag = " (free)" if fit.get("num_params") == 3 else ""
            s = fit["metrics"]
            lines.append(
                f" {mark}{fit['delta_t']:>8.4g} {fit['alpha']:>9.4g} "
                f"{fit['r_max']:>9.4g} {fit['K']:>11.6g} "
                f"{s['RMSE']:>10.4g} {s['NRMSE_range']:>8.4g} {s['R2']:>9.5f}{tag}"
            )

    if f.get("at_bounds"):
        lines.append(
            "  WARNING: " + ", ".join(f["at_bounds"]) +
            " pinned at the fit bound - not a determined value"
        )

    for note in f.get("scan_notes", []):
        lines.append(f"  NOTE: {note}")

    return "\n".join(lines)

def plot_fit_comparison(
    fractional_fit,
    continuous_fit=None,
    title=None,
    save_path=None,
    scan_results=None,
    select_by="NRMSE_range",
    time_units="",
    y_from_zero=True
):
    """
    Plot experimental data, fractional discrete fit, and optional continuous
    fit, with the full parameter set and error metrics printed beneath.

    y_from_zero anchors the population axis at 0. Population is a count on a
    ratio scale, so a zero baseline keeps the visual height of the curve
    proportional to the actual population and stops a narrow autoscaled
    window from exaggerating small fluctuations.
    """
    t_data = fractional_fit["time_relative"]
    y_obs = fractional_fit["observed"]

    t_grid = np.linspace(0, np.max(t_data), 800)

    y_frac_grid = fractional_logistic_population(
        t=t_grid,
        K=fractional_fit["K"],
        x0=fractional_fit["x0"],
        alpha=fractional_fit["alpha"],
        delta_t=fractional_fit["delta_t"],
        m=fractional_fit["m"]
    )

    apply_house_style()

    caption = format_fit_caption(
        fractional_fit, continuous_fit, scan_results, select_by=select_by
    )
    n_caption_lines = caption.count("\n") + 1

    # Reserve vertical room for the caption block below the axes: one line
    # is fontsize * 1.35 leading, in inches, plus a little padding.
    caption_fontsize = 7.5
    line_inches = caption_fontsize * 1.35 / 72.0
    caption_height = line_inches * n_caption_lines + 0.28
    fig_height = 6.0 + caption_height
    fig, ax = plt.subplots(figsize=(11, fig_height))

    # --- fitted curves first, so the observed data sits on top of them ---
    ax.plot(
        t_grid, y_frac_grid,
        color=C_FRACTIONAL, linewidth=LW_FIT, zorder=3,
        label="fractional discrete logistic"
    )

    # Integer discrete-step points of the fitted model. Same hue as the
    # curve they belong to, distinguished by marker shape.
    dt = fractional_fit["delta_t"]
    n_max = int(np.floor(np.max(t_grid) / dt))
    t_steps = np.arange(n_max + 1) * dt

    y_steps = fractional_logistic_population(
        t=t_steps,
        K=fractional_fit["K"],
        x0=fractional_fit["x0"],
        alpha=fractional_fit["alpha"],
        delta_t=fractional_fit["delta_t"],
        m=fractional_fit["m"]
    )

    # When delta_t is small the steps outnumber the data badly and the
    # markers merge into a band that hides both fitted curves. Thin them to
    # a readable count and say so, rather than drawing an unreadable mass.
    stride = max(1, int(np.ceil(len(t_steps) / MAX_STEP_MARKERS)))
    step_label = f"model steps ($\\Delta t$ = {dt:.4g})"
    if stride > 1:
        step_label += f", every {ordinal(stride)} shown"

    ax.plot(
        t_steps[::stride], y_steps[::stride],
        linestyle="none", marker="D", markersize=6.5,
        markerfacecolor=C_FRACTIONAL, markeredgecolor=C_SURFACE,
        markeredgewidth=1.6, zorder=4,
        label=step_label
    )

    if continuous_fit is not None:
        y_cont_grid = continuous_logistic_population(
            t_grid,
            K=continuous_fit["K"],
            x0=continuous_fit["x0"],
            rho=continuous_fit["r_max"]
        )
        # Drawn wider than the fractional curve (LW_FIT) despite sitting
        # behind it (zorder=2 < 3): when the two nearly coincide - which
        # happens whenever delta_t has shrunk toward the continuous limit -
        # the extra width still peeks out as a thin halo, so this curve
        # stays visible instead of being completely painted over.
        ax.plot(
            t_grid, y_cont_grid,
            color=C_CONTINUOUS, linewidth=LW_FIT + 2.2, linestyle=(0, (5, 2.5)),
            zorder=2, label="continuous logistic"
        )

    # --- observed data on top, with a surface ring so it stays legible ---
    ax.plot(
        t_data, y_obs,
        linestyle="none", marker="o", markersize=MS_DATA,
        markerfacecolor=C_OBSERVED, markeredgecolor=C_SURFACE,
        markeredgewidth=RING, zorder=6,
        label="observed data"
    )

    # Carrying capacity is an annotation, not a series: recessive line with
    # a direct label rather than another legend entry.
    K_frac = fractional_fit["K"]
    ax.axhline(K_frac, color=C_AXIS, linewidth=1.0,
               linestyle=(0, (1, 2.5)), zorder=1)

    if y_from_zero:
        # Top must clear both the data and the fitted carrying capacity.
        y_top = max(np.max(y_obs), K_frac)
        if continuous_fit is not None:
            y_top = max(y_top, continuous_fit["K"])
        ax.set_ylim(0, 1.12 * y_top)

    ax.set_xlim(left=0, right=np.max(t_data) * 1.02)

    ax.annotate(
        f"K = {K_frac:,.4g}",
        xy=(1.0, K_frac), xycoords=("axes fraction", "data"),
        xytext=(-6, 5), textcoords="offset points",
        ha="right", va="bottom",
        fontsize=9, color=C_TEXT_SECONDARY
    )

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    xlabel = "time since first observation"
    if time_units:
        xlabel += f"  ({time_units})"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("population")
    ax.set_title(title or "Population growth model fit", loc="left")
    ax.legend(loc="best")

    # Caption occupies the bottom strip; axes take the rest.
    bottom_frac = caption_height / fig_height
    fig.tight_layout(rect=(0, bottom_frac, 1, 1))
    fig.text(
        0.012,
        bottom_frac - 0.010,
        caption,
        family="monospace",
        fontsize=caption_fontsize,
        color=C_TEXT_SECONDARY,
        va="top",
        ha="left"
    )

    for path in save_paths(save_path):
        fig.savefig(path, dpi=200)
        print(f"Saved figure: {path}")

    plt.close(fig)


# ============================================================
# 7b. Minimal print-ready plots (panel figures)
# ============================================================

# A separate output directory from FIGURE_DIR: these are undecorated SVGs
# meant to be dropped into a multi-panel figure, not stand-alone plots.
MINIMAL_FIGURE_DIR = os.path.join(HERE, "figures_minimal")

# 2.5in x 2.0in: three panels plus gutters fit an 8.5in-wide legal page with
# margin to spare. Every panel uses this exact figsize and the exact same
# axes_rect below (not tight_layout, which would resize the plot box to fit
# each dataset's own tick-label width) so the boxes line up pixel-for-pixel
# when placed side by side, regardless of whether the y-axis reads "5" or
# "1,199,330".
MINIMAL_FIGSIZE = (2.4, 1.58)
MINIMAL_AXES_RECT = (0.21, 0.20, 0.76, 0.72)  # left, bottom, width, height

# Bolder than the annotated figures' specs: this is meant to survive being
# shrunk further inside a printed multi-panel layout, where thin lines and
# small dots disappear first.
MIN_LW_FRACTIONAL = 2.0
MIN_LW_CONTINUOUS = MIN_LW_FRACTIONAL + 1.2  # wider, drawn behind: same
                                              # overlap-halo trick as the
                                              # annotated plots, so the
                                              # continuous curve stays
                                              # visible even where it nearly
                                              # coincides with the fractional
                                              # one
MIN_MS_DATA = 4.5
MIN_BOX_LINEWIDTH = 1.4


def plot_fit_minimal(
    fractional_fit,
    continuous_fit=None,
    save_path=None,
    figsize=MINIMAL_FIGSIZE,
    axes_rect=MINIMAL_AXES_RECT
):
    """
    Undecorated, print-ready fit plot: data points and fitted curves only.

    No caption, no legend, no axis labels, no title, no gridlines. Tick
    numbers are kept and stay editable text in the SVG (svg.fonttype is
    forced to "none" for the save, then restored) rather than being
    outlined into paths. The full axes box is drawn on all four sides.

    Every call uses the same figsize and the same fixed axes_rect, so the
    plot box is the same physical size in every SVG this produces - required
    for lining panels up in a multi-panel figure - independent of each
    dataset's own K, so long tick labels (e.g. Wildebeest's 1,199,330) don't
    shrink that dataset's plot box to make room for themselves.
    """
    prev_fonttype = plt.rcParams.get("svg.fonttype", "path")

    t_data = fractional_fit["time_relative"]
    y_obs = fractional_fit["observed"]
    t_grid = np.linspace(0, np.max(t_data), 400)

    y_frac_grid = fractional_logistic_population(
        t=t_grid,
        K=fractional_fit["K"],
        x0=fractional_fit["x0"],
        alpha=fractional_fit["alpha"],
        delta_t=fractional_fit["delta_t"],
        m=fractional_fit["m"]
    )

    fig = plt.figure(figsize=figsize, facecolor="white")
    ax = fig.add_axes(axes_rect)
    ax.set_facecolor("white")

    if continuous_fit is not None:
        y_cont_grid = continuous_logistic_population(
            t_grid,
            K=continuous_fit["K"],
            x0=continuous_fit["x0"],
            rho=continuous_fit["r_max"]
        )
        ax.plot(
            t_grid, y_cont_grid,
            color=C_CONTINUOUS, linewidth=MIN_LW_CONTINUOUS,
            linestyle=(0, (4, 2)), solid_capstyle="round", zorder=2
        )

    ax.plot(
        t_grid, y_frac_grid,
        color=C_FRACTIONAL, linewidth=MIN_LW_FRACTIONAL,
        solid_capstyle="round", zorder=3
    )

    ax.plot(
        t_data, y_obs,
        linestyle="none", marker="o", markersize=MIN_MS_DATA,
        markerfacecolor=C_OBSERVED, markeredgecolor="white",
        markeredgewidth=0.8, zorder=5
    )

    y_top = max(np.max(y_obs), fractional_fit["K"])
    if continuous_fit is not None:
        y_top = max(y_top, continuous_fit["K"])
    ax.set_ylim(0, 1.08 * y_top)
    ax.set_xlim(0, np.max(t_data) * 1.02)

    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(MIN_BOX_LINEWIDTH)
        spine.set_color("black")

    ax.tick_params(
        axis="both", which="both",
        labelsize=10, labelcolor="black",
        width=1.0, length=3.5, color="black"
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")

    if save_path:
        plt.rcParams["svg.fonttype"] = "none"
        try:
            fig.savefig(save_path, format="svg")
        finally:
            plt.rcParams["svg.fonttype"] = prev_fonttype
        print(f"Saved figure: {save_path}")

    plt.close(fig)


def generate_minimal_plots(
    excel_path=DEFAULT_EXCEL,
    output_dir=MINIMAL_FIGURE_DIR,
    trim_before=None,
    fix_N0=True,
    fit_space="linear",
    alpha_bounds=(1e-6, 1.999),
    select_by="NRMSE_range"
):
    """
    Generate one minimal SVG per dataset replicate: data plus the
    fractional and continuous fit curves, sized and laid out identically
    across every file for use as panels in a multi-panel figure.

    Reuses the same delta_t-scan-plus-refinement fitting procedure as the
    main analysis (scan_delta_t), so the curves shown here match the fits
    reported in the annotated figures and summary CSV.
    """
    xls = pd.ExcelFile(excel_path)
    os.makedirs(output_dir, exist_ok=True)

    saved = []
    for sheet in xls.sheet_names:
        if sheet in SKIP_SHEETS:
            continue

        try:
            n_reps = count_replicates(excel_path, sheet)
        except Exception as e:
            print(f"Could not read sheet {sheet}: {e}")
            continue

        for rep in range(n_reps):
            label = sheet if n_reps == 1 else f"{sheet} [rep {rep}]"

            try:
                data = load_population_dataset_from_excel(
                    excel_path, sheet_name=sheet, replicate=rep,
                    trim_before=trim_before
                )
                if len(data) < 4:
                    print(f"Skipping {label}: only {len(data)} usable points.")
                    continue

                time = data["time_relative"].to_numpy()
                population = data["population"].to_numpy()

                _, frac_fit = scan_delta_t(
                    time=time,
                    population=population,
                    fit_space=fit_space,
                    alpha_bounds=alpha_bounds,
                    select_by=select_by,
                    fix_N0=fix_N0,
                    verbose=False
                )
                cont_fit = fit_continuous_logistic(
                    time=time,
                    population=population,
                    fit_space=fit_space,
                    fix_N0=fix_N0,
                    verbose=False
                )

                safe = str(sheet).strip().replace(" ", "_").replace("/", "_")
                tag = f"_rep{rep}" if n_reps > 1 else ""
                save_path = os.path.join(output_dir, f"fit_{safe}{tag}.svg")

                plot_fit_minimal(frac_fit, cont_fit, save_path=save_path)
                saved.append(save_path)

            except Exception as e:
                print(f"Could not plot {label}: {e}")

    return saved


# ============================================================
# 8. Fit one Excel sheet
# ============================================================

def fit_one_excel_sheet(
    excel_path=DEFAULT_EXCEL,
    sheet_name=0,
    time_col=None,
    population_col=None,
    replicate=0,
    trim_before=None,
    fixed_delta_t=1.0,
    fit_delta_t=False,
    m="auto",
    fit_space="linear",
    alpha_bounds=(1e-6, 1.999),
    scan_dt=False,
    dt_values=None,
    dt_multipliers=DEFAULT_DT_MULTIPLIERS,
    select_by="NRMSE_range",
    fix_N0=True,
    make_plot=True,
    figure_dir=FIGURE_DIR,
    verbose=True
):
    """
    Load one Excel sheet and fit both the fractional discrete logistic model
    and the continuous logistic model.

    With scan_dt=True the fractional model is fitted at several delta_t
    values and the best is kept; the whole scan is reported under the plot.
    """
    data = load_population_dataset_from_excel(
        excel_path=excel_path,
        sheet_name=sheet_name,
        time_col=time_col,
        population_col=population_col,
        replicate=replicate,
        trim_before=trim_before
    )

    time = data["time_relative"].to_numpy()
    population = data["population"].to_numpy()

    scan_results = None

    if scan_dt:
        scan_results, frac_fit = scan_delta_t(
            time=time,
            population=population,
            dt_values=dt_values,
            dt_multipliers=dt_multipliers,
            m=m,
            fit_space=fit_space,
            alpha_bounds=alpha_bounds,
            select_by=select_by,
            fix_N0=fix_N0,
            verbose=verbose
        )
        if verbose:
            print()
    else:
        frac_fit = fit_fractional_discrete_logistic(
            time=time,
            population=population,
            fixed_delta_t=fixed_delta_t,
            fit_delta_t=fit_delta_t,
            m=m,
            fit_space=fit_space,
            alpha_bounds=alpha_bounds,
            fix_N0=fix_N0,
            verbose=verbose
        )

    cont_fit = fit_continuous_logistic(
        time=time,
        population=population,
        fit_space=fit_space,
        fix_N0=fix_N0,
        verbose=verbose
    )

    if make_plot:
        os.makedirs(figure_dir, exist_ok=True)
        safe = str(sheet_name).strip().replace(" ", "_").replace("/", "_")
        tag = f"_rep{replicate}" if replicate else ""
        label = f"{sheet_name}" + (f" (replicate {replicate})" if replicate else "")
        plot_fit_comparison(
            fractional_fit=frac_fit,
            continuous_fit=cont_fit,
            title=f"Fit for sheet: {label}",
            save_path=os.path.join(figure_dir, f"fit_{safe}{tag}.png"),
            scan_results=scan_results,
            select_by=select_by,
            time_units=describe_time_axis(data["time"].to_numpy())
        )

    return data, frac_fit, cont_fit


# ============================================================
# 9. Fit all sheets in an Excel workbook
# ============================================================

def fit_all_excel_sheets(
    excel_path=DEFAULT_EXCEL,
    fixed_delta_t=1.0,
    fit_delta_t=False,
    m="auto",
    fit_space="linear",
    alpha_bounds=(1e-6, 1.999),
    scan_dt=False,
    dt_values=None,
    dt_multipliers=DEFAULT_DT_MULTIPLIERS,
    select_by="NRMSE_range",
    fix_N0=True,
    trim_before=None,
    make_plots=False,
    figure_dir=FIGURE_DIR
):
    """
    Fit every replicate of every data sheet in the workbook.

    Returns (summary_df, all_fits). all_fits is keyed by the same label
    used in the summary table, so multi-replicate sheets stay distinct.
    """
    xls = pd.ExcelFile(excel_path)

    rows = []
    all_fits = {}

    for sheet in xls.sheet_names:
        if sheet in SKIP_SHEETS:
            print(f"\nSkipping metadata sheet: {sheet}")
            continue

        print("\n" + "=" * 70)
        print(f"Fitting sheet: {sheet}")
        print("=" * 70)

        try:
            n_reps = count_replicates(excel_path, sheet)
        except Exception as e:
            print(f"Could not read sheet {sheet}: {e}")
            continue

        for rep in range(n_reps):
            label = sheet if n_reps == 1 else f"{sheet} [rep {rep}]"

            try:
                data = load_population_dataset_from_excel(
                    excel_path, sheet_name=sheet, replicate=rep,
                    trim_before=trim_before
                )

                if len(data) < 4:
                    print(f"Skipping {label}: only {len(data)} usable points.")
                    continue

                time = data["time_relative"].to_numpy()
                population = data["population"].to_numpy()

                scan_results = None

                if scan_dt:
                    scan_results, frac_fit = scan_delta_t(
                        time=time,
                        population=population,
                        dt_values=dt_values,
                        dt_multipliers=dt_multipliers,
                        m=m,
                        fit_space=fit_space,
                        alpha_bounds=alpha_bounds,
                        select_by=select_by,
                        fix_N0=fix_N0,
                        verbose=False
                    )
                else:
                    frac_fit = fit_fractional_discrete_logistic(
                        time=time,
                        population=population,
                        fixed_delta_t=fixed_delta_t,
                        fit_delta_t=fit_delta_t,
                        m=m,
                        fit_space=fit_space,
                        alpha_bounds=alpha_bounds,
                        fix_N0=fix_N0,
                        verbose=False
                    )

                cont_fit = fit_continuous_logistic(
                    time=time,
                    population=population,
                    fit_space=fit_space,
                    fix_N0=fix_N0,
                    verbose=False
                )

                all_fits[label] = {
                    "data": data,
                    "fractional": frac_fit,
                    "continuous": cont_fit
                }

                for fit in [frac_fit, cont_fit]:
                    rows.append({
                        "dataset": sheet,
                        "replicate": rep,
                        "label": label,
                        "model": fit["model"],
                        "success": fit["success"],
                        "K": fit["K"],
                        "N0": fit["N0"],
                        "x0": fit["x0"],
                        "r_max": fit.get("r_max", np.nan),
                        "r_eff": fit.get("r_eff", np.nan),
                        "alpha": fit.get("alpha", np.nan),
                        "delta_t": fit.get("delta_t", np.nan),
                        "m": fit.get("m", np.nan),
                        "N0_fixed": fit.get("N0_fixed", False),
                        "at_bounds": ";".join(fit.get("at_bounds", [])),
                        "scan_notes": " | ".join(fit.get("scan_notes", [])),
                        "num_params": fit["num_params"],
                        "fit_space": fit["fit_space"],
                        "n": fit["metrics"]["n"],
                        "RMSE": fit["metrics"]["RMSE"],
                        "MAE": fit["metrics"]["MAE"],
                        "NRMSE_range": fit["metrics"]["NRMSE_range"],
                        "NRMSE_mean": fit["metrics"]["NRMSE_mean"],
                        "R2": fit["metrics"]["R2"],
                        "log_RMSE": fit["metrics"]["log_RMSE"],
                        "AICc": fit["metrics"]["AICc"]
                    })

                if make_plots:
                    os.makedirs(figure_dir, exist_ok=True)
                    safe = str(sheet).strip().replace(" ", "_").replace("/", "_")
                    tag = f"_rep{rep}" if n_reps > 1 else ""
                    plot_fit_comparison(
                        fractional_fit=frac_fit,
                        continuous_fit=cont_fit,
                        title=f"Fit for sheet: {label}",
                        save_path=os.path.join(figure_dir, f"fit_{safe}{tag}.png"),
                        scan_results=scan_results,
                        select_by=select_by,
                        time_units=describe_time_axis(data["time"].to_numpy())
                    )

                print(
                    f"  {label}: n={len(data)}  "
                    f"fractional R2 = {frac_fit['metrics']['R2']:.4g} "
                    f"(NRMSE {frac_fit['metrics']['NRMSE_range']:.4g}), "
                    f"continuous R2 = {cont_fit['metrics']['R2']:.4g} "
                    f"(NRMSE {cont_fit['metrics']['NRMSE_range']:.4g})"
                )

            except Exception as e:
                print(f"Could not fit {label}: {e}")

    return pd.DataFrame(rows), all_fits


# ============================================================
# 10. Command line entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--excel", default=DEFAULT_EXCEL)
    parser.add_argument("--sheet", default=None, help="sheet name; omit to fit all sheets")
    parser.add_argument("--replicate", type=int, default=0,
                        help="0-based replicate index for sheets holding several "
                             "side-by-side x/y column pairs (used with --sheet)")
    parser.add_argument("--delta-t", type=float, default=1.0,
                        help="physical time per discrete step")
    parser.add_argument("--fit-delta-t", action="store_true",
                        help="also fit delta_t instead of fixing it")
    parser.add_argument("-m", default="auto",
                        help="backward/forward iterations in the fractional iterate; "
                             "'auto' sizes m to the data span (recommended)")
    parser.add_argument("--fit-space", default="linear",
                        choices=["linear", "log", "relative"])
    parser.add_argument("--alpha-max", type=float, default=1.999)
    parser.add_argument("--trim-before", type=float, default=None,
                        help="drop observations before this time_relative value, "
                             "then re-zero; overrides the per-sheet TRIM_BEFORE default")
    parser.add_argument("--free-N0", action="store_true",
                        help="fit N0 as a free parameter; by default N0 is held "
                             "at the first observed value, since it is measured")
    parser.add_argument("--scan-delta-t", action="store_true",
                        help="fit at several delta_t values and keep the best; "
                             "the full scan is printed under the plot")
    parser.add_argument("--dt-values", default=None,
                        help="comma-separated absolute delta_t values for the scan; "
                             "default is multiples of the median sampling interval")
    parser.add_argument("--select-by", default="NRMSE_range",
                        choices=["NRMSE_range", "RMSE", "MAE", "R2", "log_RMSE", "AICc"],
                        help="metric used to pick the best delta_t in the scan")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--summary-csv", default=os.path.join(HERE, "model_fit_summary.csv"))
    parser.add_argument("--minimal-plots", action="store_true",
                        help="generate undecorated, print-ready SVG panels (data + both "
                             "fit curves, no caption/legend/labels/grid) into "
                             "--minimal-dir instead of running the normal analysis")
    parser.add_argument("--minimal-dir", default=MINIMAL_FIGURE_DIR,
                        help="output directory for --minimal-plots")
    args = parser.parse_args()

    alpha_bounds = (1e-6, args.alpha_max)
    m = args.m if args.m == "auto" else int(args.m)
    dt_values = None
    if args.dt_values:
        dt_values = [float(v) for v in args.dt_values.split(",") if v.strip()]

    if args.minimal_plots:
        generate_minimal_plots(
            excel_path=args.excel,
            output_dir=args.minimal_dir,
            trim_before=args.trim_before,
            fix_N0=not args.free_N0,
            fit_space=args.fit_space,
            alpha_bounds=alpha_bounds,
            select_by=args.select_by
        )
        return

    if args.sheet:
        n_reps = count_replicates(args.excel, args.sheet)
        if n_reps > 1:
            print(f"Sheet '{args.sheet}' has {n_reps} replicates; "
                  f"fitting replicate {args.replicate}.\n")

        fit_one_excel_sheet(
            excel_path=args.excel,
            sheet_name=args.sheet,
            replicate=args.replicate,
            trim_before=args.trim_before,
            fixed_delta_t=args.delta_t,
            fit_delta_t=args.fit_delta_t,
            m=m,
            fit_space=args.fit_space,
            alpha_bounds=alpha_bounds,
            scan_dt=args.scan_delta_t,
            dt_values=dt_values,
            select_by=args.select_by,
            fix_N0=not args.free_N0,
            make_plot=not args.no_plots
        )
        return

    summary_df, _ = fit_all_excel_sheets(
        excel_path=args.excel,
        fixed_delta_t=args.delta_t,
        fit_delta_t=args.fit_delta_t,
        m=m,
        fit_space=args.fit_space,
        alpha_bounds=alpha_bounds,
        scan_dt=args.scan_delta_t,
        dt_values=dt_values,
        select_by=args.select_by,
        fix_N0=not args.free_N0,
        trim_before=args.trim_before,
        make_plots=not args.no_plots
    )

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    cols = ["label", "model", "K", "N0", "r_max", "r_eff", "alpha", "n",
            "NRMSE_range", "R2", "AICc"]
    print(summary_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    summary_df.to_csv(args.summary_csv, index=False)
    print(f"\nSaved summary: {args.summary_csv}")


if __name__ == "__main__":
    main()
