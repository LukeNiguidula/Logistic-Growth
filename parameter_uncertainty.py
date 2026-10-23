# -*- coding: utf-8 -*-
"""
Confidence intervals for every fitted parameter in Table 1, for both the AEDLM
and the CLM.

No refitting of the reported fits is needed: intervals come from the stored
full-precision optima in model_fit_summary_dtscan.csv.

Method
------
Both models were fitted by ordinary least squares on the population values,
with N0 held at the first observation:

    AEDLM  free parameters (K, rho_max, delta_t);  r_max = rho_max / delta_t
    CLM    free parameters (K, r_max)

1. Asymptotic (Wald) intervals. At the optimum, Cov = s^2 (J^T J)^-1 with
   s^2 = SSE / (n - p) and J the Jacobian of the model with respect to the
   free parameters (central differences). 95% interval = estimate
   +/- t_{0.975, n-p} SE. Derived r_max for the AEDLM uses the delta method.

2. Profile intervals, where the Wald interval is not valid. When a parameter
   sits on a bound of the search, the optimum is not a stationary point and a
   symmetric +/- interval means nothing. For that parameter the interval is
   the set of values whose profile SSE (the other parameters refitted) stays
   below SSE_min (1 + F_{1, n-p, 0.95} / (n - p)), the standard F-based
   profile threshold for nonlinear least squares. The bound end of such an
   interval is reported as the bound itself.

   The same profile is also computed for rho_max on every row, as a check on
   the Wald interval for the parameter the paper's argument rests on.

Usage:
    python parameter_uncertainty.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares

import fit_logistic as fl
from verify_stability import TABLE_1, load_data, load_fit, SUMMARY_CSV


HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "figures_model")
LEVEL = 0.95
ALPHA_BOUNDS = (1e-6, 1.999)   # as used when fitting


# ============================================================
# Models, in the parameterisation the fitter used
# ============================================================

def aedlm_pred(theta, t, N0, t_max):
    """N(t) for theta = (K, rho, dt). m is resolved per evaluation exactly as
    the fitter does: ceil(t_max/dt) + 75, capped at 2500."""
    K, rho, dt = theta
    m = min(fl.M_CAP, fl.required_m(t_max, dt))
    with np.errstate(over="ignore", invalid="ignore"):
        return fl.fractional_logistic_population(t, K, N0 / K, rho, dt, m)


def clm_pred(theta, t, N0):
    K, r = theta
    return fl.continuous_logistic_population(t, K, N0 / K, r)


def jacobian(f, theta, rel_step=1e-6):
    """Central-difference Jacobian of the model prediction."""
    theta = np.asarray(theta, dtype=float)
    cols = []
    for i in range(len(theta)):
        h = rel_step * max(abs(theta[i]), 1e-8)
        up, dn = theta.copy(), theta.copy()
        up[i] += h
        dn[i] -= h
        cols.append((f(up) - f(dn)) / (2.0 * h))
    return np.column_stack(cols)


# ============================================================
# Interval estimates
# ============================================================

def wald(f, theta, y, keep=None):
    """
    Wald SEs at the optimum. `keep` selects the parameters that are free; a
    parameter held at a bound is excluded from the covariance (conditioned
    on), which is the usual treatment when it is not at a stationary point.
    Degrees of freedom stay n - p for all fitted parameters, the conservative
    choice.
    """
    theta = np.asarray(theta, dtype=float)
    n, p = len(y), len(theta)
    keep = np.arange(p) if keep is None else np.asarray(keep)
    r = y - f(theta)
    sse = float(r @ r)
    dof = n - p
    s2 = sse / dof
    J = jacobian(f, theta)[:, keep]
    cov = np.full((p, p), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cov_k = s2 * np.linalg.pinv(J.T @ J)
    cov[np.ix_(keep, keep)] = cov_k
    return cov, sse, dof


def profile_interval(f, theta, y, j, bounds, sse_min, dof, n_grid=60):
    """
    Profile interval for parameter j: refit all others at each fixed value of
    theta_j and find where SSE crosses the F threshold. Searches outward from
    the optimum on each side, stopping at the parameter's bound.
    """
    theta = np.asarray(theta, dtype=float)
    lo_b, hi_b = bounds
    crit = sse_min * (1.0 + stats.f.ppf(LEVEL, 1, dof) / dof)
    others = [i for i in range(len(theta)) if i != j]

    best = [sse_min]

    def profile_sse(v, start):
        def resid(sub):
            full = theta.copy()
            full[j] = v
            full[others] = sub
            return y - f(full)
        lb = [b[0] for i, b in enumerate(ALL_BOUNDS) if i in others]
        ub = [b[1] for i, b in enumerate(ALL_BOUNDS) if i in others]
        res = least_squares(resid, np.clip(start, lb, ub), bounds=(lb, ub),
                            method="trf", max_nfev=400, x_scale="jac")
        val = float(res.fun @ res.fun)
        best[0] = min(best[0], val)
        return val, res.x

    def walk(direction, limit):
        # geometric steps outward from the optimum toward the bound
        v0 = theta[j]
        span = abs(limit - v0)
        if span < 1e-12:
            return limit, True
        start = theta[others]
        prev_v, prev_s = v0, sse_min
        for frac in np.geomspace(1e-4, 1.0, n_grid):
            v = v0 + direction * frac * span
            s, start = profile_sse(v, start)
            if s > crit:
                # linear interpolation for the crossing
                w = (crit - prev_s) / (s - prev_s) if s != prev_s else 1.0
                return prev_v + w * (v - prev_v), False
            prev_v, prev_s = v, s
        return limit, True       # never crossed: the interval runs to the bound

    lo, lo_open = walk(-1.0, lo_b)
    hi, hi_open = walk(+1.0, hi_b)
    return lo, hi, lo_open, hi_open, best[0] / sse_min


ALL_BOUNDS = None


def fitter_bounds(t, y, best_dt):
    """The bounds fit_fractional_discrete_logistic used in the delta_t scan."""
    y0, ymax = float(y[0]), float(np.max(y))
    K_lower = max(1.001 * y0, 0.05 * ymax)
    K_upper = 50.0 * ymax
    median_dt = fl.sampling_interval(t)
    dt_lower = max(1e-6, np.max(t) / (fl.M_CAP - 75))
    dt_upper = max(10 * dt_lower, 5.0 * median_dt, best_dt)
    return [(K_lower, K_upper), ALPHA_BOUNDS, (dt_lower, dt_upper)]


# ============================================================
# Per dataset
# ============================================================

def analyse(paper_label):
    global ALL_BOUNDS
    csv_label = TABLE_1[paper_label][0]
    frac = load_fit(csv_label)
    df = pd.read_csv(SUMMARY_CSV)
    cont = df[(df["label"] == csv_label)
              & df["model"].astype(str).str.contains("continuous")].iloc[0]

    t, y = load_data(frac)
    n, t_max, N0 = len(y), float(t.max()), float(frac["N0"])
    tq = lambda dof: stats.t.ppf(0.5 + LEVEL / 2, dof)

    # ---------------- AEDLM ----------------
    theta = np.array([frac["K"], frac["alpha"], frac["delta_t"]], dtype=float)
    f = lambda th: aedlm_pred(th, t, N0, t_max)
    ALL_BOUNDS = fitter_bounds(t, y, float(frac["delta_t"]))
    names = ["K", "rho", "dt"]

    at = str(frac["at_bounds"]) if pd.notna(frac["at_bounds"]) else ""
    bounded = [names.index({"alpha": "rho", "delta_t": "dt"}.get(b, b))
               for b in at.split(";") if b]
    keep = [i for i in range(3) if i not in bounded]

    cov, sse, dof = wald(f, theta, y, keep=keep)
    se = np.sqrt(np.diag(cov))
    out = {"dataset": paper_label, "n": n, "AEDLM_dof": dof,
           "AEDLM_at_bound": ",".join(names[i] for i in bounded)}

    for i, nm in enumerate(names):
        out[f"AEDLM_{nm}"] = theta[i]
        if i in bounded:
            lo, hi = profile_interval(f, theta, y, i, ALL_BOUNDS[i], sse, dof)[:2]
            out[f"AEDLM_{nm}_lo"], out[f"AEDLM_{nm}_hi"] = lo, hi
            out[f"AEDLM_{nm}_method"] = "profile (at bound)"
        else:
            out[f"AEDLM_{nm}_lo"] = theta[i] - tq(dof) * se[i]
            out[f"AEDLM_{nm}_hi"] = theta[i] + tq(dof) * se[i]
            out[f"AEDLM_{nm}_method"] = "Wald"

    # derived r_max = rho/dt (delta method over the free parameters)
    rho, dt = theta[1], theta[2]
    out["AEDLM_rmax"] = rho / dt
    g = np.array([0.0, 1.0 / dt, -rho / dt ** 2])
    gk = g[keep]
    var = float(gk @ cov[np.ix_(keep, keep)] @ gk)
    out["AEDLM_rmax_lo"] = rho / dt - tq(dof) * np.sqrt(var)
    out["AEDLM_rmax_hi"] = rho / dt + tq(dof) * np.sqrt(var)
    out["AEDLM_rmax_method"] = ("delta (conditional on bound)" if bounded
                                else "delta")
    if 1 in keep and 2 in keep:
        out["AEDLM_corr_rho_dt"] = cov[1, 2] / np.sqrt(cov[1, 1] * cov[2, 2])
    else:
        out["AEDLM_corr_rho_dt"] = np.nan

    # profile intervals for rho and dt on every row. Wald intervals for these
    # two are unreliable: they trade off almost perfectly, and several
    # symmetric intervals run below zero. Also record whether any profile
    # refit beat the stored optimum, which would mean Table 1 was not a
    # true least-squares fit.
    best_ratio = 1.0
    for j, nm in ((1, "rho"), (2, "dt")):
        plo, phi, _, _, ratio = profile_interval(f, theta, y, j, ALL_BOUNDS[j],
                                                 sse, dof)
        out[f"AEDLM_{nm}_profile_lo"], out[f"AEDLM_{nm}_profile_hi"] = plo, phi
        best_ratio = min(best_ratio, ratio)
    out["AEDLM_best_profile_sse_ratio"] = best_ratio

    # ---------------- CLM ----------------
    th_c = np.array([cont["K"], cont["r_max"]], dtype=float)
    fc = lambda th: clm_pred(th, t, N0)
    cov_c, sse_c, dof_c = wald(fc, th_c, y)
    se_c = np.sqrt(np.diag(cov_c))
    out["CLM_dof"] = dof_c
    for i, nm in enumerate(["K", "rmax"]):
        out[f"CLM_{nm}"] = th_c[i]
        out[f"CLM_{nm}_lo"] = th_c[i] - tq(dof_c) * se_c[i]
        out[f"CLM_{nm}_hi"] = th_c[i] + tq(dof_c) * se_c[i]
    return out


# ============================================================
# LaTeX output
# ============================================================

def _num(v, kind, ref=None):
    """Format to the precision Table 1 already uses for that column. `ref`
    sets the scale, so a half-width is written in the same style as its
    estimate."""
    scale = abs(v if ref is None else ref)
    if kind == "K":
        return f"{v:.3g}".replace("e+0", "e+") if scale >= 1e5 else f"{v:.2f}"
    return f"{v:.3f}"


def _pm(v, lo, hi, kind):
    """Symmetric interval as value +/- half-width. Large K is written as
    (a +/- b) x 10^e so both share one exponent."""
    half = (hi - lo) / 2.0
    if kind == "K" and abs(v) >= 1e5:
        e = int(np.floor(np.log10(abs(v))))
        return f"$({v / 10**e:.2f} \\pm {half / 10**e:.2f})\\times10^{{{e}}}$"
    return f"${_num(v, kind)} \\pm {_num(half, kind, ref=v)}$"


def _n0(v):
    """N0 as Table 1 prints it."""
    return f"{v:.0f}" if v >= 1000 or abs(v - round(v)) < 1e-6 else f"{v:.2f}"


def _cell(v, lo, hi, kind, at_bound=False, bounds=None, limited=()):
    """
    Asymmetric interval: value on top, [lo, hi] beneath, so the table keeps
    its current width. A dagger marks an estimate on a bound of the search; an
    asterisk marks an interval end that stopped at the edge of the searched
    range rather than where the data constrained it.
    """
    mark = "$^\\dagger$" if at_bound else ""

    def end(x, side):
        hit = side in limited or (bounds is not None and any(
            abs(x - b) <= 1e-6 * max(1.0, abs(b)) for b in bounds))
        return _num(x, kind) + ("$^{*}$" if hit else "")

    return (f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{_num(v, kind)}{mark}\\\\"
            f"\\scriptsize[{end(lo, 'lo')}, {end(hi, 'hi')}]\\end{{tabular}}")


TABLE_1_CLM_R2 = {   # CLM R^2 as printed in the submitted Table 1. Only used to
                     # report which cells change; the table is written from the fits.
    "Aphids (1)": 0.94, "Aphids (2)": 0.92, "Aphids (3)": 0.94,
    "Drosophila": 0.97, "Tribolium": 0.92, "Heliozoan": 0.87,
    "Paramecium caudatum": 0.97, "Peregrine Falcon": 0.93, "Rhinoceros": 0.97,
    "Diatoms (1)": 0.98, "Diatoms (2)": 0.99, "Diatoms (3)": 0.98,
    "Diatoms (4)": 0.96, "Diatoms (5)": 0.95, "Diatoms (6)": 0.96,
    "Diatoms (7)": 0.97, "Wildebeest": 0.83, "Wolf": 0.98, "Yeast": 1.00,
}

TABLE_1_NOTE = (
    r"Brackets and $\pm$ give 95\% confidence intervals. $K$ and $r_{max}$: "
    r"asymptotic intervals, $\hat\theta \pm t_{0.975,\,n-p}\,\mathrm{SE}$, with "
    r"$\mathrm{Cov}=s^2(J^{\mathsf T}J)^{-1}$ at the least-squares optimum and "
    r"$r_{max}=\rho_{max}/\Delta t$ by the delta method. $\Delta t$ and "
    r"$\rho_{max}$: profile intervals (other parameters refitted, F-based "
    r"threshold), since these two are strongly correlated and their asymptotic "
    r"intervals are not reliable. $^\dagger$Estimate lies on a bound of the "
    r"search; intervals for the other parameters are conditional on it. "
    r"$^{*}$Interval end set by the search range rather than by the data "
    r"($\rho_{max}\le1.999$; $\Delta t$ between the floor imposed by "
    r"$m\le2500$ and five sampling intervals)."
)


def write_latex(df):
    """
    Complete replacement for Table 1 with 95% intervals, plus a companion
    table for the CLM parameters, which Table 1 does not list.

    K and r_max are well determined with near-symmetric intervals, so they
    take +/-; rho_max and delta_t take profile intervals beneath the value, so
    the table keeps its current width.
    """
    full = pd.read_csv(SUMMARY_CSV)
    clm_r2_by_dataset = {}
    t1 = []
    for _, r in df.iterrows():
        bound = str(r["AEDLM_at_bound"]) if pd.notna(r["AEDLM_at_bound"]) else ""
        csv_label = TABLE_1[r["dataset"]][0]
        fit = load_fit(csv_label)
        t, y = load_data(fit)
        b = fitter_bounds(t, y, float(fit["delta_t"]))
        # rho = r_max * dt moves with dt, so when dt is pinned at a bound the
        # same end of rho's interval is limited by the search, not the data
        rho_limited = ()
        if "dt" in bound:
            rho_limited = (("lo",) if abs(r["AEDLM_dt"] - b[2][0])
                           < abs(r["AEDLM_dt"] - b[2][1]) else ("hi",))
        cont = full[(full["label"] == csv_label)
                    & full["model"].astype(str).str.contains("continuous")]
        clm_r2 = float(cont["R2"].iloc[0])
        clm_r2_by_dataset[r["dataset"]] = clm_r2
        if round(clm_r2, 2) != TABLE_1_CLM_R2[r["dataset"]]:
            print(f"  changed: CLM R2 for {r['dataset']}: "
                  f"{TABLE_1_CLM_R2[r['dataset']]:.2f} -> {clm_r2:.2f}")
        t1.append(" & ".join([
            r["dataset"],
            _n0(float(fit["N0"])),
            _pm(r["AEDLM_K"], r["AEDLM_K_lo"], r["AEDLM_K_hi"], "K"),
            _pm(r["AEDLM_rmax"], r["AEDLM_rmax_lo"], r["AEDLM_rmax_hi"], "r"),
            _cell(r["AEDLM_dt"], r["AEDLM_dt_profile_lo"],
                  r["AEDLM_dt_profile_hi"], "r", "dt" in bound, b[2]),
            _cell(r["AEDLM_rho"], r["AEDLM_rho_profile_lo"],
                  r["AEDLM_rho_profile_hi"], "r", "rho" in bound, b[1],
                  rho_limited),
            str(int(fit["m"])),
            f"{float(fit['R2']):.2f}",
            f"{clm_r2:.2f}",
        ]) + r" \\")

    head = (r"Dataset & $N_{[0]}$ & $K$ & $r_{max}$ & $\Delta t$ & "
            r"${\rho_{max}}$ & $m$ & $R^2$ & CLM $R^2$ \\")
    table1 = "\n".join([
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{longtable}{>{\raggedright\arraybackslash}p{0.17\textwidth}"
        r"cccccc c|c}",
        r"\caption{Datasets and fitted AEDLM parameters with 95\% confidence "
        r"intervals.}\label{tab:candidate_datasets}\\",
        r"\toprule", head, r"\midrule", r"\endfirsthead",
        r"\toprule", head, r"\midrule", r"\endhead",
        r"\bottomrule",
        r"\multicolumn{9}{p{0.95\textwidth}}{\footnotesize " + TABLE_1_NOTE
        + r"}\\",
        r"\endlastfoot",
        *t1,
        r"\end{longtable}",
    ])
    with open(os.path.join(OUT_DIR, "table1_with_ci.tex"), "w") as fh:
        fh.write(table1 + "\n")

    clm_rows = []
    for _, r in df.iterrows():
        clm_rows.append(" & ".join([
            r["dataset"],
            _pm(r["CLM_K"], r["CLM_K_lo"], r["CLM_K_hi"], "K"),
            _pm(r["CLM_rmax"], r["CLM_rmax_lo"], r["CLM_rmax_hi"], "r"),
            f"{clm_r2_by_dataset[r['dataset']]:.2f}",
        ]) + r" \\")
    clm = "\n".join([
        r"\begin{longtable}{>{\raggedright\arraybackslash}p{0.25\textwidth}ccc}",
        r"\caption{Fitted CLM parameters with 95\% confidence intervals.}"
        r"\label{tab:clm_parameters}\\",
        r"\toprule", r"Dataset & $K$ & $r_{max}$ & $R^2$ \\", r"\midrule",
        r"\endfirsthead",
        r"\toprule", r"Dataset & $K$ & $r_{max}$ & $R^2$ \\", r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\multicolumn{4}{p{0.85\textwidth}}{\footnotesize Asymptotic 95\% "
        r"intervals, $\hat\theta \pm t_{0.975,\,n-2}\,\mathrm{SE}$, with "
        r"$N_{[0]}$ fixed at the first observation as for the AEDLM.}\\",
        r"\endlastfoot",
        *clm_rows,
        r"\end{longtable}",
    ])
    with open(os.path.join(OUT_DIR, "table_clm_with_ci.tex"), "w") as fh:
        fh.write(clm + "\n")


def main():
    rows = []
    for name in TABLE_1:
        print(f"  {name}")
        rows.append(analyse(name))
    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "uncertainty_table.csv"), index=False)
    write_latex(df)
    return df


if __name__ == "__main__":
    main()
