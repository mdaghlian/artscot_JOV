"""Simulation check of spatial_scpc_euclidean.py / artscot_JOV.scpc_stats: does
scpc-python on Euclidean pial coordinates do what we expect on our ROI
geometries?

Questions
---------
1. Size: under a true null (mean d = 0) with spatially correlated noise, is the
   false-positive rate <= 5% whenever the true correlation is no stronger than
   the stated worst case, and how fast does it rise beyond it?
2. Robustness to the shape of d: same, with noise that has the skewed,
   heavy-tailed distribution of the real d (the SCPC guarantee is for Gaussian
   data).

Design
------
Geometry  : real thresholded ROIs (AS1 threshold), raw pial x, y, z (mm), both
            hemispheres together - exactly the input of spatial_scpc_euclidean.py.
True noise: random noise in which two vertices r mm apart are correlated by
            exp(-r / len_true), for true lengths len_true = 2, 3.5, 5, 10 and
            20 mm. This is the same shape SCPC assumes for its worst case. There
            is no extra vertex-specific (uncorrelated) noise on top ("nugget"):
            our noise measurements (noise_acf.py, noise_acf_results.csv) show
            neighbouring vertices correlate ~0.8 at < 1 mm, so there is little,
            and leaving it out is the stricter test. The noise is drawn exactly
            (Cholesky; see field_sampler).
Marginals : "gaussian" (unit variance), or "empirical": the Gaussian field is
            mapped through the quantiles of that ROI's real d minus its mean
            (Gaussian copula), so each vertex has the real distribution of d
            with mean 0. The mapping slightly weakens the correlation.
Options   : the worst-case lengths of spatial_scpc_euclidean.py
            (artscot_JOV.scpc_stats.DEFAULT_LENGTHS: len_5mm, len_3p5mm, len_10mm).

How scpc-python is used
-----------------------
Calling scpc() for every simulated dataset rebuilds the spatial setup each
time (~1 s), which is too slow for tens of thousands of datasets. The setup
depends only on the coordinates and the worst case (passed to scpc-python as
the avc implied by the worst-case length), so it is built once per geometry x
length with the package's own set_oms_wfin(). Each dataset then uses the
package's max_rp() for the p-value. For an intercept-only OLS model ('d ~ 1'),
scpc() computes the statistic from
wj = n * (X'X)^-1 * x_i * resid_i + coef = resid + mean = d itself, so
tau = sqrt(q) * w0'd / ||W1'd|| (scpc/core.py). The script checks this
shortcut against a full scpc() call on every CHECK_EVERY-th dataset of every
condition and stops if p differs by more than 1e-8.

Usage (artscot env, Python >= 3.11 with scpc-python; see README). ~20 min.
-----
cd analysis/r0_reports
python spatial_scpc_euclidean_simulate.py
python spatial_scpc_euclidean_simulate.py --n-sim 100
python spatial_scpc_euclidean_simulate.py --plot-only   # redraw figures from the saved CSV

Outputs (prf_for_pub/spatial_scpc_euclidean/simulate/)
------------------------------------------------------
sim_fpr.csv, sim_fpr.{png,svg,pdf} : false-positive rates
sim_scpc_summary.{png,svg,pdf}     : simplified figure for the paper (Fig. S5)
sim_summary.txt              : expectation checks
"""
import os
import sys
import math
import time
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
# keep text editable in Illustrator: TrueType fonts in pdf, <text> elements in svg
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
import matplotlib.pyplot as plt
import matplotlib.ticker

from scpc import scpc
from scpc.utils.spatial import set_oms_wfin, max_rp, get_distmat

from artscot_JOV.load_saved_info import get_roi
from artscot_JOV.scpc_stats import (  # same data loading and lengths as the main analysis
    load_pial_coords, load_shift_diff, avc_for_length, DEFAULT_LENGTHS as OPTIONS,
    AVC_MIN, AVC_MAX,
)
from spatial_scpc_euclidean import min_vx, out_dir as main_out_dir

opj = os.path.join
out_dir = opj(main_out_dir, 'simulate')
os.makedirs(out_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
GEOMETRIES = [                   # (subject, task used for the threshold, ROI)
    ('sub-02', 'AS1', 'v1custom'),     # large, flat-ish (n = 2296)
    ('sub-01', 'AS1', 'v4custom'),     # medium (n = 815)
    ('sub-02', 'AS1', 'TOcustom'),     # small (n = 465)
    ('sub-05', 'AS1', 'IPScustom'),    # large, folded (n = 2430)
]
LEN_TRUE = [2.0, 3.5, 5.0, 10.0, 20.0]      # true correlation length (mm)
MARGINALS = ['gaussian', 'empirical']
ALPHA = 0.05
N_SIM = 500
CHECK_EVERY = 250                      # compare with full scpc() every N datasets
SEED = 0


# ---------------------------------------------------------------------------
# scpc-python: setup once per geometry x option, p-value per dataset
# ---------------------------------------------------------------------------
def package_setup(xyz, avc):
    '''scpc-python's preparation step for one ROI and one worst case.

    This is the slow part of scpc() and it depends only on the vertex positions and
    the worst case, not on the data: the smooth spatial patterns, how many of them to
    use (q), and the tables needed to compute false-positive rates (steps 1, 2, 4 and
    5 in the artscot_JOV.scpc_stats module docstring). It is the package's own
    function, scpc.utils.spatial.set_oms_wfin, so it is computed exactly as scpc()
    computes it. Doing it once per ROI and worst case, instead of once per simulated
    dataset, is what makes the simulation fast enough.'''
    return set_oms_wfin(xyz, avc, latlong=False)


def package_pvalue(y, setup):
    '''The p-value scpc() would give for one simulated dataset y, using the
    preparation from package_setup.

    These lines copy the arithmetic in scpc/core.py (scpc-python, pinned version in
    environment.yml) for a regression with only an intercept. In that case the
    package's per-vertex input (called wj there) is simply y. That the copy is exact
    is checked while the simulation runs: every CHECK_EVERY-th dataset is also put
    through the real scpc() call (package_pvalue_full) and the two p-values must
    agree to 1e-8.'''
    # columns of w: first the constant (every vertex 1/sqrt(n)), then the q smooth
    # spatial patterns v1 ... vq
    w = np.asarray(setup.wfin, dtype=float)
    q = w.shape[1] - 1
    # perm = the vertex order the setup used; for ROIs under 4500 vertices (all of
    # ours) it is the original order, so this changes nothing here
    wj = y[np.asarray(setup.perm, dtype=int)]
    # how strongly y follows each smooth pattern (one number per pattern)
    proj = w[:, 1:].T @ wj
    # the t-like statistic: the mean of y divided by a noise level estimated from
    # those q numbers (written out in plain terms in the scpc_stats docstring, step 3).
    # w[:, 0] @ wj = sqrt(n) * mean(y).
    tau = math.sqrt(q) * float(w[:, 0] @ wj) / math.sqrt(float(np.sum(proj ** 2)))
    # p-value = the largest chance of a |tau| this big, over all correlation strengths
    # from the worst case down to almost none (step 6). max_rp is the package's
    # function; it expects tau / sqrt(q) and returns (probability, which strength).
    return max_rp(setup.omsfin, q, abs(tau) / math.sqrt(q))[0]


def package_pvalue_full(y, xyz, avc):
    '''The public scpc() call used in spatial_scpc_euclidean.py.'''
    df = pd.DataFrame(xyz, columns=['x', 'y', 'z'])
    df['d'] = y
    res = scpc(smf.ols('d ~ 1', data=df).fit(), df, coords_euclidean=['x', 'y', 'z'],
               avc=avc)
    return res.scpcstats[0][3]


# ---------------------------------------------------------------------------
# Null fields
# ---------------------------------------------------------------------------
def field_sampler(xyz, len_true):
    '''Returns a function draw(n_sim, rng) that makes n_sim random noise maps over the
    ROI's vertices: normally distributed, variance 1, mean 0 (the null is true), and
    with correlation exp(-r / len_true) between any two vertices r mm apart.

    How: R is the table of target correlations between every pair of vertices. The
    Cholesky decomposition splits it as R = L L' (L lower triangular). Mixing
    independent random numbers e with L, z = L e, gives noise whose correlations are
    exactly R (standard result: cov(L e) = L cov(e) L' = L L' = R). L is computed
    once and reused for every map.'''
    D = np.asarray(get_distmat(xyz, latlong=False), dtype=float)
    R = np.exp(-D / len_true)
    L = np.linalg.cholesky(R)
    return lambda n_sim, rng: rng.standard_normal((n_sim, len(xyz))) @ L.T


def to_empirical(Z, d_roi):
    '''Give the noise the same shape of distribution as the real d (skewed, with
    long tails) while keeping its spatial pattern. ("Gaussian copula.")

    Each value is replaced by the value at the same percentile of the real d
    (minus its mean): e.g. a noise value at the 90th percentile of a normal
    distribution becomes the 90th percentile of d. Higher stays higher, so the
    spatial pattern is kept, but the values now look like real d. The correlation
    gets slightly weaker, because the mapping is not a straight line, and the mean
    is close to, but not exactly, 0.'''
    r = np.sort(d_roi - d_roi.mean())
    return np.quantile(r, stats.norm.cdf(Z))


# ---------------------------------------------------------------------------
# Inputs per geometry
# ---------------------------------------------------------------------------
def geometry_inputs(sub, task, roi):
    '''Thresholded ROI vertices (global lh+rh indices), their pial coordinates and
    the real d.'''
    d, vx_mask = load_shift_diff(sub, task)
    m = vx_mask & get_roi(sub, roi)
    assert m.sum() >= min_vx
    vx = np.where(m)[0]
    return vx, load_pial_coords(sub)[vx], d[vx]


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(n_sim=N_SIM):
    rng = np.random.default_rng(SEED)
    fpr_rows, max_check = [], 0.0
    for sub, task, roi in GEOMETRIES:
        t0 = time.time()
        vx, xyz, d_roi = geometry_inputs(sub, task, roi)
        # one scpc-python setup per worst-case length
        setups, avcs, len0 = {}, {}, {}
        for name, length in OPTIONS.items():
            avcs[name] = float(np.clip(avc_for_length(xyz, length), AVC_MIN, AVC_MAX))
            setups[name] = package_setup(xyz, avcs[name])
            # the worst-case length the package actually used (step 1 in the
            # scpc_stats docstring: 1 / c0, in mm; ~ the requested length)
            len0[name] = 1.0 / setups[name].c0
        geo = f'{sub} {roi.replace("custom", "")} {task} (n={len(vx)})'

        def evaluate(Y, cond):
            '''Number of datasets (rows of Y) rejected at ALPHA, per worst-case length.
            Every CHECK_EVERY-th dataset is also run through the full scpc() call and
            must give the same p-value as the shortcut.'''
            nonlocal max_check
            rej = {name: 0 for name in OPTIONS}
            for i, y in enumerate(Y):
                for name, S in setups.items():
                    p = package_pvalue(y, S)
                    rej[name] += p < ALPHA
                    if i % CHECK_EVERY == 0:
                        p_full = package_pvalue_full(y, xyz, avcs[name])
                        max_check = max(max_check, abs(p - p_full))
                        if abs(p - p_full) > 1e-8:
                            raise RuntimeError(f'shortcut != scpc() ({cond}, {name}): '
                                               f'{p} vs {p_full}')
            return rej

        # 1-2. size, for each true length and marginal. The same Gaussian fields Z
        # are used for both marginals, so the two differ only in the distribution.
        for len_true in LEN_TRUE:
            Z = field_sampler(xyz, len_true)(n_sim, rng)
            for marg in MARGINALS:
                Y = Z if marg == 'gaussian' else to_empirical(Z, d_roi)
                rej = evaluate(Y, f'{geo} len={len_true} {marg}')
                for name, k in rej.items():
                    # false-positive rate = k rejections out of n_sim, with a 95%
                    # confidence interval for a proportion (Clopper-Pearson, scipy)
                    lo, hi = stats.binomtest(int(k), n_sim).proportion_ci()
                    fpr_rows.append({'geometry': geo, 'sub': sub, 'roi': roi, 'n_vx': len(vx),
                                     'marginal': marg, 'len_true': len_true, 'option': name,
                                     'avc': avcs[name], 'len0_mm': len0[name],
                                     'fpr': k / n_sim, 'ci_lo': lo, 'ci_hi': hi})
        print(f'  {geo} done ({time.time() - t0:.0f}s)', flush=True)
    return pd.DataFrame(fpr_rows), max_check


# ---------------------------------------------------------------------------
# Checks and figures
# ---------------------------------------------------------------------------
def summarise(fpr, max_check, n_sim):
    '''Expectation: for each worst-case length, FPR not significantly above 5% whenever the
    true length <= its worst-case length len0. Reported separately for Gaussian and
    real-d (empirical) noise.'''
    lines = [f'n_sim = {n_sim} per condition; shortcut vs scpc(): max |dp| = {max_check:.1e}']
    for marg in MARGINALS:
        f = fpr[fpr.marginal == marg]
        nominal = f.option.map(OPTIONS)   # len0_mm is implied via avc and can be 3.4991 for 3.5
        inside = f[f.len_true <= nominal + 1e-6]
        # "significantly above 5%" = even the low end of its 95% confidence interval
        # is above 5%. By chance alone this flags about 1 in 40 conditions whose true
        # rate is exactly 5%, so one flag among dozens is expected.
        bad = inside[inside.ci_lo > ALPHA]
        lines.append(f'[{marg}] within worst case (len_true <= len0): {len(inside)} conditions, '
                     f'FPR {inside.fpr.min():.3f}-{inside.fpr.max():.3f}; '
                     f'significantly above 5%: {len(bad)}'
                     + ('' if bad.empty else ' -> ' + '; '.join(
                         f'{r.geometry} {r.option} len={r.len_true:g}: {r.fpr:.3f}'
                         for r in bad.itertuples())))
        outside = f[f.len_true > nominal + 1e-6]
        lines.append(f'[{marg}] beyond worst case: {len(outside)} conditions, '
                     f'FPR {outside.fpr.min():.3f}-{outside.fpr.max():.3f}')
    txt = '\n'.join(lines)
    print(txt)
    open(opj(out_dir, 'sim_summary.txt'), 'w').write(txt + '\n')


LEN_COL = {'len_5mm': '#2a6fdb', 'len_3p5mm': '#1a9e77', 'len_10mm': '#d9730d'}


def plot_fpr(fpr):
    geoms = list(dict.fromkeys(fpr.geometry))
    fig, axs = plt.subplots(len(MARGINALS), len(geoms), figsize=(4.2 * len(geoms), 3.6 * len(MARGINALS)),
                            sharex=True, sharey=True, squeeze=False)
    for i, marg in enumerate(MARGINALS):
        for j, geo in enumerate(geoms):
            ax = axs[i, j]
            for name in OPTIONS:
                dt = fpr[(fpr.marginal == marg) & (fpr.geometry == geo) & (fpr.option == name)]
                l0 = dt.len0_mm.iloc[0]
                ax.errorbar(dt.len_true, dt.fpr.clip(lower=1e-3),
                            yerr=[dt.fpr - dt.ci_lo, dt.ci_hi - dt.fpr],
                            fmt='-o', ms=4, lw=2, capsize=2, color=LEN_COL[name],
                            label=f'{name} (len0 = {l0:.1f} mm)')
                ax.axvline(l0, color=LEN_COL[name], lw=0.7, ls='--')
            ax.axhline(ALPHA, color='#1f1f1f', lw=0.8, ls=':')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xticks(LEN_TRUE)
            ax.set_xticklabels([f'{v:g}' for v in LEN_TRUE])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f'{geo}\n{marg} noise', fontsize=9)
            ax.legend(fontsize=6.5, frameon=False, loc='upper left')
            for sp in ['top', 'right']:
                ax.spines[sp].set_visible(False)
            if i == len(MARGINALS) - 1:
                ax.set_xlabel('true correlation length (mm)')
        axs[i, 0].set_ylabel('false-positive rate (alpha = 0.05)')
    fig.suptitle('scpc-python, Euclidean coordinates: null simulation (dashed = worst-case '
                 'length of each option; dotted = 5%)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(opj(out_dir, 'sim_fpr.png'), dpi=120)
    fig.savefig(opj(out_dir, 'sim_fpr.svg'))
    fig.savefig(opj(out_dir, 'sim_fpr.pdf'))
    plt.close(fig)



def plot_summary(fpr):
    """Simplified summary for the paper (sim_scpc_summary.{png,svg,pdf}).

    False-positive rate vs true correlation length, noise with the real (empirical)
    distribution of d. One line per worst-case length l0 = mean over the four ROI
    geometries, band = min-max over geometries; dashed vertical = l0; dotted = 5%.
    The Gaussian-noise false-positive rates are summarised in the caption only.
    """
    INK, MUTED = '#1f1f1f', '#6b6b6b'
    opts = [o for o in ['len_3p5mm', 'len_5mm', 'len_10mm'] if o in set(fpr.option)]
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    f = fpr[fpr.marginal == 'empirical']
    for o in opts:
        g = f[f.option == o].groupby('len_true').fpr.agg(['mean', 'min', 'max']) * 100
        l0 = OPTIONS[o]
        main = o == 'len_5mm'
        ax.fill_between(g.index, g['min'], g['max'], color=LEN_COL[o], alpha=0.15, lw=0)
        ax.plot(g.index, g['mean'], '-o', color=LEN_COL[o], lw=2.4 if main else 1.6, ms=5 if main else 4,
                label=f'ℓ₀ = {l0:g} mm' + (' (main)' if main else ''))
        ax.axvline(l0, color=LEN_COL[o], lw=1, ls='--', alpha=0.8)
    ax.axhline(100 * ALPHA, color=INK, lw=1, ls=':')
    ax.text(LEN_TRUE[-1], 100 * ALPHA + 0.6, 'nominal 5%', ha='right', va='bottom', fontsize=8, color=INK)
    ax.set_xscale('log')
    ax.set_xticks(LEN_TRUE)
    ax.set_xticklabels([f'{v:g}' for v in LEN_TRUE])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, None)
    ax.set_xlabel('true correlation length of the noise (mm)')
    ax.set_ylabel('false-positive rate (%)')
    ax.legend(title='assumed worst case', fontsize=8.5, title_fontsize=8.5, frameon=False,
              loc='upper left')
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    fig.text(0.99, 0.01, 'lines: mean over 4 ROI geometries; bands: min–max', ha='right',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(opj(out_dir, 'sim_scpc_summary.png'), dpi=200)
    fig.savefig(opj(out_dir, 'sim_scpc_summary.svg'))
    fig.savefig(opj(out_dir, 'sim_scpc_summary.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    if '--plot-only' in sys.argv:   # redraw figures from the saved CSV, no simulation
        fpr = pd.read_csv(opj(out_dir, 'sim_fpr.csv'))
        plot_fpr(fpr)
        plot_summary(fpr)
        sys.exit(0)
    n_sim = N_SIM
    if '--n-sim' in sys.argv:
        n_sim = int(sys.argv[sys.argv.index('--n-sim') + 1])
    fpr, max_check = run(n_sim)
    fpr.to_csv(opj(out_dir, 'sim_fpr.csv'), index=False)
    summarise(fpr, max_check, n_sim)
    plot_fpr(fpr)
    plot_summary(fpr)
