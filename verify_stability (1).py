# -*- coding: utf-8 -*-
"""
Numerical-stability verification for every fit reported in Table 1.

Written in response to the reviewer's observation that the inverse branch, as
printed in Eq. (12),

    H(y) = [lambda - sqrt(lambda^2 - 4 rho y)] / (2 rho),     lambda = 1 + rho,

collapses to exactly zero after a few dozen compositions in float64, because it
subtracts two nearly equal numbers when y is small.

Every number in the paper was computed with fit_logistic.py, whose
H_alpha_zero_branch evaluates the algebraically identical conjugate form

    H(y) = 2y / [lambda + sqrt(lambda^2 - 4 rho y)],

which has no cancellation. This script demonstrates that, and checks each Table 1
fit at full precision (parameters from model_fit_summary_dtscan.csv, not the
rounded values printed in the table):

  round trip        F^m(H^m(x0)) returns x0 at the m reported in Table 1
  integer iterates  the fractional iterate at t = k dt equals F^k(x0), k = 1..5
  reproduction      m, rho, dt and R^2 recomputed now match Table 1
  truncation        the m-term approximation over the data span matches a
                    converged reference (relevant where the m = 2500 cap binds)

plus one global test showing the printed form does collapse to zero, i.e.
reproducing the reviewer's finding.

All arithmetic is IEEE-754 double precision (NumPy float64).

Usage:
    python verify_stability.py            # run the tests, print and save the table
    python verify_stability.py -v         # verbose unittest output
"""

import decimal
import os
import platform
import sys
import unittest

import numpy as np
import pandas as pd
import scipy

import fit_logistic as fl


HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY_CSV = os.path.join(HERE, "model_fit_summary_dtscan.csv")
OUT_DIR = os.path.join(HERE, "figures_model")

DTYPE = np.float64
N_INTEGER_ITERATES = 5

TOL_BACKWARD_REL = 1e-12     # H^m(x0) in float64 vs 50-digit decimal, relative
TOL_ROUNDTRIP = 1e-12        # |F^m(H^m(x0)) - x0|, in units of K
TOL_INTEGER_ITERATE = 1e-8   # |x(k dt) - F^k(x0)|, in units of K
TOL_R2 = 1e-10               # recomputed R^2 vs the stored fit
TOL_TRUNCATION = 1e-4        # m-term approximant vs converged limit, units of K

# Table 1 row -> (row label in model_fit_summary_dtscan.csv, values as printed
# in Table 1). The printed values are checked against the full-precision fit
# rounded the way the table rounds them.
#                   csv label                       m     rho     dt      R2
TABLE_1 = {
    "Aphids (1)":          ("Aphids  [rep 0]",              86, 1.684, 1.983, 0.97),
    "Aphids (2)":          ("Aphids  [rep 1]",              85, 1.628, 2.101, 0.97),
    "Aphids (3)":          ("Aphids  [rep 2]",              84, 1.667, 2.323, 0.98),
    "Drosophila":          ("Drosophilla",                  78, 1.999, 13.820, 0.97),
    "Tribolium":           ("Flour beetle",                 84, 1.485, 2.093, 0.94),
    "Heliozoan":           ("Heliozoan [rep 4]",            88, 1.661, 1.229, 0.91),
    "Paramecium caudatum": ("Paramecium caudatum",          88, 1.462, 1.774, 0.98),
    "Peregrine Falcon":    ("Peregrine Falcon",             92, 0.846, 2.686, 0.93),
    "Rhinoceros":          ("Rhino",                        83, 0.694, 5.000, 0.98),
    "Diatoms (1)":         ("single-cell diatoms [rep 0]",  92, 0.632, 0.423, 0.98),
    "Diatoms (2)":         ("single-cell diatoms [rep 1]", 2500, 0.004, 0.003, 0.99),
    "Diatoms (3)":         ("single-cell diatoms [rep 4]",  86, 1.133, 0.678, 0.99),
    "Diatoms (4)":         ("single-cell diatoms [rep 5]",  82, 1.248, 1.141, 0.98),
    "Diatoms (5)":         ("single-cell diatoms [rep 7]",  82, 1.981, 1.137, 0.98),
    "Diatoms (6)":         ("single-cell diatoms [rep 8]",  83, 1.605, 0.949, 0.98),
    "Diatoms (7)":         ("single-cell diatoms [rep 9]",  86, 1.725, 0.679, 0.99),
    "Wildebeest":          ("Wildebeest1",                  81, 1.862, 8.653, 0.92),
    "Wolf":                ("Wolf",                       2500, 0.005, 0.014, 0.98),
    "Yeast":               ("Yeast",                       171, 0.102, 0.189, 1.00),
}


# ============================================================
# The two forms of the inverse branch
# ============================================================

def H_printed(y, rho):
    """Eq. (12) exactly as printed. Unstable: catastrophic cancellation."""
    lam = 1.0 + rho
    return (lam - np.sqrt(lam * lam - 4.0 * rho * y)) / (2.0 * rho)


def H_stable(y, rho):
    """The conjugate form used for every number in the paper."""
    return fl.H_alpha_zero_branch(np.asarray(y, dtype=DTYPE), rho)


def backward_reference(x0, rho, m, digits=50):
    """
    H^m(x0) in 50-digit decimal arithmetic, as an arbitrary-precision reference
    for the float64 backward iteration. Either form is exact at this precision;
    the conjugate one is used for consistency.
    """
    ctx = decimal.Context(prec=digits)
    y, r = ctx.create_decimal(repr(float(x0))), ctx.create_decimal(repr(float(rho)))
    lam = ctx.add(1, r)
    disc_base = ctx.multiply(lam, lam)
    four_r = ctx.multiply(4, r)
    for _ in range(m):
        root = ctx.sqrt(ctx.subtract(disc_base, ctx.multiply(four_r, y)))
        y = ctx.divide(ctx.multiply(2, y), ctx.add(lam, root))
    return y


def backward_relative_error(x0, rho, m):
    """Relative error of float64 H_stable^m(x0) against the 50-digit reference."""
    y = np.asarray(x0, dtype=DTYPE)
    for _ in range(m):
        y = H_stable(y, rho)
    ref = backward_reference(x0, rho, m)
    return float(abs((decimal.Decimal(repr(float(y))) - ref) / ref))


def compositions_to_zero(H, x0, rho, max_steps=10_000):
    """Number of compositions of H after which the iterate is exactly 0."""
    y = DTYPE(x0)
    for k in range(1, max_steps + 1):
        y = H(y, rho)
        if y == 0.0:
            return k
    return None


# ============================================================
# Per-dataset checks
# ============================================================

def load_fit(csv_label):
    """One fitted row from the summary CSV, at full precision."""
    df = pd.read_csv(SUMMARY_CSV)
    rows = df[(df["label"] == csv_label)
              & df["model"].astype(str).str.contains("fractional")]
    if len(rows) != 1:
        raise LookupError(f"expected one fractional fit for {csv_label!r}, "
                          f"found {len(rows)}")
    return rows.iloc[0]


def load_data(fit):
    """The observations the fit was made to, with t = 0 at the first point."""
    rep = int(fit["replicate"]) if pd.notna(fit["replicate"]) else 0
    data = fl.load_population_dataset_from_excel(
        fl.DEFAULT_EXCEL, sheet_name=fit["dataset"], replicate=rep)
    return (data["time_relative"].to_numpy(DTYPE),
            data["population"].to_numpy(DTYPE))


def roundtrip_error(x0, rho, m):
    """|F^m(H^m(x0)) - x0|."""
    y = np.asarray(x0, dtype=DTYPE)
    for _ in range(m):
        y = H_stable(y, rho)
    return float(abs(fl.iterate_forward(y, rho, m) - x0))


def integer_iterate_error(x0, rho, dt, m, n=N_INTEGER_ITERATES):
    """max_k |x(k dt) - F^k(x0)| for k = 0..n, the fractional iterate pinned
    to the discrete orbit at integer steps."""
    t = np.arange(n + 1, dtype=DTYPE) * dt
    x_frac = fl.fractional_logistic_normalized(t, x0=x0, alpha=rho,
                                               delta_t=dt, m=m)
    orbit = [DTYPE(x0)]
    for _ in range(n):
        orbit.append(DTYPE(fl.F_alpha(orbit[-1], rho)))
    return float(np.max(np.abs(x_frac - np.array(orbit))))


def converged_m(t_max, dt, rho, digits=14):
    """m large enough that the neglected factor (1+rho)^-margin < 10^-digits."""
    margin = int(np.ceil(digits * np.log(10.0) / np.log1p(rho)))
    return int(np.ceil(t_max / dt)) + margin


def truncation_error(x0, rho, dt, m, t_max, n_points=400):
    """max over the data span of |x^m(t) - x^{m_ref}(t)|, the error committed
    by stopping at m compositions rather than the limit m -> infinity."""
    t = np.linspace(0.0, t_max, n_points, dtype=DTYPE)
    x_m = fl.fractional_logistic_normalized(t, x0, rho, dt, m)
    x_ref = fl.fractional_logistic_normalized(t, x0, rho, dt,
                                              converged_m(t_max, dt, rho))
    return float(np.max(np.abs(x_m - x_ref)))


def check_dataset(paper_label):
    """Every check for one Table 1 row. Returns a dict for the summary table."""
    csv_label, m_tab, rho_tab, dt_tab, r2_tab = TABLE_1[paper_label]
    fit = load_fit(csv_label)

    K, N0 = float(fit["K"]), float(fit["N0"])
    rho, dt, m = float(fit["alpha"]), float(fit["delta_t"]), int(fit["m"])
    x0 = N0 / K

    t, y = load_data(fit)
    pred = fl.fractional_logistic_population(t, K, x0, rho, dt, m)
    r2 = fl.compute_error_metrics(y, pred, num_params=4)["R2"]

    return {
        "dataset": paper_label,
        "csv_label": csv_label,
        "K": K, "N0": N0, "rho": rho, "dt": dt, "m": m,
        "t_max_over_dt": float(t.max() / dt),
        "backward_rel_err": backward_relative_error(x0, rho, m),
        "roundtrip_err": roundtrip_error(x0, rho, m),
        "integer_iterate_err": integer_iterate_error(x0, rho, dt, m),
        "truncation_err": truncation_error(x0, rho, dt, m, float(t.max())),
        "R2_stored": float(fit["R2"]),
        "R2_recomputed": float(r2),
        "m_table": m_tab, "rho_table": rho_tab, "dt_table": dt_tab,
        "R2_table": r2_tab,
    }


_RESULTS = None


def results():
    """Computed once and shared by every test and by the summary table."""
    global _RESULTS
    if _RESULTS is None:
        with np.errstate(over="ignore", invalid="ignore"):
            _RESULTS = [check_dataset(name) for name in TABLE_1]
    return _RESULTS


# ============================================================
# Helper for Figure 2: compare any inverse-branch implementation
# ============================================================

def compare_inverse_forms(H_func, rho_values, x0, m, s_max, n_points=400):
    """
    Largest difference, in units of K, between the fractional iterate built
    with H_func and the one built with the stable inverse, over s in [0, s_max]
    steps and every rho in rho_values.

    Use this to check code that was not written against fit_logistic.py: pass
    its inverse-branch function and the m it used. A result below ~1e-4 is
    invisible at figure line width.
    """
    s = np.linspace(0.0, s_max, n_points, dtype=DTYPE)
    worst = 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for rho in np.atleast_1d(rho_values):
            ys = np.asarray(x0, dtype=DTYPE)
            yh = np.asarray(x0, dtype=DTYPE)
            for _ in range(m):
                ys = H_stable(ys, rho)
                yh = H_func(yh, rho)
            xs = fl.iterate_forward((1.0 + rho) ** s * ys, rho, m)
            xh = fl.iterate_forward((1.0 + rho) ** s * yh, rho, m)
            worst = max(worst, float(np.nanmax(np.abs(xs - xh))))
    return worst


# ============================================================
# Tests
# ============================================================

class TestPrintedFormIsUnstable(unittest.TestCase):
    """Reproduces the reviewer's finding, as a documented contrast."""

    def test_printed_form_collapses_to_zero(self):
        fit = load_fit(TABLE_1["Aphids (1)"][0])
        x0, rho, m = fit["N0"] / fit["K"], float(fit["alpha"]), int(fit["m"])
        k = compositions_to_zero(H_printed, x0, rho)
        self.assertIsNotNone(k, "printed form never reached zero")
        self.assertLess(k, m, "printed form should collapse before m compositions")

    def test_stable_form_keeps_precision_to_underflow(self):
        # The conjugate form does eventually reach 0, but only by float64
        # underflow (y ~ 1e-322), not cancellation -- and far beyond any m used.
        fit = load_fit(TABLE_1["Aphids (1)"][0])
        x0, rho, m = fit["N0"] / fit["K"], float(fit["alpha"]), int(fit["m"])
        k = compositions_to_zero(H_stable, x0, rho)
        self.assertGreater(k, 5 * m)
        self.assertLess(backward_relative_error(x0, rho, 5 * m), 1e-12)

    def test_forms_agree_while_printed_is_still_accurate(self):
        # Algebraically identical: they agree to rounding at moderate y.
        y = np.linspace(0.05, 0.95, 50)
        for rho in (0.3, 1.0, 1.7, 2.5):
            np.testing.assert_allclose(H_printed(y, rho), H_stable(y, rho),
                                       rtol=1e-12)

    def test_arithmetic_is_float64(self):
        self.assertIs(np.result_type(H_stable(0.5, 1.5)).type, np.float64)


class TestTable1Fits(unittest.TestCase):
    """The reviewer's requested per-dataset tests, one subTest per row."""

    def test_backward_iterate_matches_50_digit_reference(self):
        for r in results():
            with self.subTest(dataset=r["dataset"]):
                self.assertLess(r["backward_rel_err"], TOL_BACKWARD_REL)

    def test_roundtrip_returns_x0(self):
        for r in results():
            with self.subTest(dataset=r["dataset"]):
                self.assertLess(r["roundtrip_err"], TOL_ROUNDTRIP)

    def test_integer_iterates_recovered(self):
        for r in results():
            with self.subTest(dataset=r["dataset"]):
                self.assertLess(r["integer_iterate_err"], TOL_INTEGER_ITERATE)

    def test_truncation_below_data_precision(self):
        for r in results():
            with self.subTest(dataset=r["dataset"]):
                self.assertLess(r["truncation_err"], TOL_TRUNCATION)

    def test_m_matches_table_1(self):
        for r in results():
            with self.subTest(dataset=r["dataset"]):
                self.assertEqual(r["m"], r["m_table"])

    def test_rho_and_dt_match_table_1(self):
        for r in results():
            with self.subTest(dataset=r["dataset"]):
                self.assertAlmostEqual(r["rho"], r["rho_table"], delta=5e-4)
                self.assertAlmostEqual(r["dt"], r["dt_table"], delta=5e-4)

    def test_r2_reproduces(self):
        for r in results():
            with self.subTest(dataset=r["dataset"]):
                self.assertLess(abs(r["R2_recomputed"] - r["R2_stored"]), TOL_R2)
                self.assertAlmostEqual(r["R2_recomputed"], r["R2_table"],
                                       delta=5e-3)


# ============================================================
# Summary table
# ============================================================

def environment():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "dtype": str(np.dtype(DTYPE)),
        "machine_epsilon": float(np.finfo(DTYPE).eps),
    }


def write_tables(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "stability_table.csv"), index=False)

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Dataset & $m$ & $H^m$ vs 50 digits & round trip & integer iterates "
        r"& truncation & $R^2$ \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['dataset']} & {r['m']} & {r['backward_rel_err']:.1e} & "
            f"{r['roundtrip_err']:.1e} & "
            f"{r['integer_iterate_err']:.1e} & {r['truncation_err']:.1e} & "
            f"{r['R2_recomputed']:.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT_DIR, "stability_table.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def print_summary(rows):
    env = environment()
    print("\nEnvironment: " + ", ".join(f"{k} {v}" for k, v in env.items()))

    fit = load_fit(TABLE_1["Aphids (1)"][0])
    k = compositions_to_zero(H_printed, fit["N0"] / fit["K"], float(fit["alpha"]))
    print(f"Printed Eq. (12) reaches exactly 0 after {k} compositions for "
          f"Aphids (1); Table 1 uses m = {int(fit['m'])}.")

    print(f"\n{'dataset':22s} {'m':>5s} {'H^m rel.':>9s} {'round trip':>11s} {'int. iter.':>11s} "
          f"{'truncation':>11s} {'R2 now':>8s} {'R2 tab':>7s}")
    for r in rows:
        print(f"{r['dataset']:22s} {r['m']:5d} {r['backward_rel_err']:9.1e} {r['roundtrip_err']:11.1e} "
              f"{r['integer_iterate_err']:11.1e} {r['truncation_err']:11.1e} "
              f"{r['R2_recomputed']:8.4f} {r['R2_table']:7.2f}")
    worst = {key: max(r[key] for r in rows)
             for key in ("backward_rel_err", "roundtrip_err",
                         "integer_iterate_err", "truncation_err")}
    print("worst: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    print(f"\nWrote {OUT_DIR}/stability_table.csv and stability_table.tex")


if __name__ == "__main__":
    verbosity = 2 if "-v" in sys.argv else 1
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    outcome = unittest.TextTestRunner(verbosity=verbosity).run(suite)

    rows = results()
    write_tables(rows)
    print_summary(rows)
    sys.exit(0 if outcome.wasSuccessful() else 1)
