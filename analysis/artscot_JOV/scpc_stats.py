"""Within-subject test of mean(d) = 0 across the vertices of an ROI, robust to
spatial autocorrelation: SCPC (Mueller & Watson 2022) on Euclidean pial
vertex coordinates, computed with the scpc-python package
(https://github.com/spatial-spur/scpc-python).

d = shift_mag(AS0 -> ASx, gauss) - shift_mag(AS0 -> ASx, norm)

All SCPC calculations are done by scpc-python; this module only prepares its
inputs. See r0_reports/scpc_explained.md.

Why a special test is needed
----------------------------
Neighbouring vertices are not independent: they share voxels and noise, so their
values of d go up and down together. An ordinary t-test treats every vertex as
a separate observation, which makes it far too confident (too many false
positives). SCPC is a t-test that allows for this, provided we say how strongly
neighbours can be correlated at most (the "worst case").

The worst case is given as a correlation length len0 (mm): two vertices a
distance r apart are assumed to be correlated by at most exp(-r / len0). E.g. with
len0 = 5 mm, vertices 5 mm apart correlate at most 0.37, 10 mm apart at most 0.14.
scpc-python does not take a length directly; it takes avc, the average
correlation over all pairs of vertices in the ROI. avc_for_length converts len0
into the avc it implies for each ROI.

How the test works
------------------
Source: Mueller & Watson (2022, Econometrica 90(6)) for the method; the step-by-step
description below is a summary of the scpc-python source code (version pinned in
environment.yml), files scpc/core.py, scpc/utils/spatial.py and scpc/utils/matrix.py.
Function names in brackets are where each step happens in that code. It applies to
ROIs with fewer than 4500 vertices (scpc-python's "exact" branch), i.e. all ROIs here.

Notation: y = the n values of d in the ROI; D = the n x n table of straight-line
distances (mm) between them.

1. Back from avc to a length [get_c0_from_avc]. The package searches for the c0
   at which the average of exp(-c0 * D) over all pairs equals avc. Because avc
   was made from len0, this gives c0 ~= 1 / len0 (the search stops within 0.001 of
   c0, which is why 3.5 mm can come back as 3.499 mm).
2. The patterns that correlated noise produces [get_w]. Correlated noise mostly
   shows up as smooth, large-scale patterns across the ROI (e.g. one end higher
   than the other), not as vertex-to-vertex speckle. The package finds these
   patterns as the top eigenvectors of the worst-case correlation matrix
   exp(-c0 * D), after removing the overall mean. Call them v1 ... vq.
3. The test statistic [scpc in core.py]:
       tau = mean(y) / se,   se = sqrt( sum_k (v_k . y)^2 / q ) / sqrt(n)
   This is a t-statistic, except that the noise level is estimated from how
   strongly y follows the q smooth patterns (v_k . y = how much of pattern k is in
   y), instead of from the vertex-to-vertex variance. Spatially correlated noise
   inflates exactly these patterns, so the noise estimate grows with it. If the
   noise were independent, tau would follow an ordinary t distribution with q
   degrees of freedom.
4. The threshold for significance [get_cv, get_rp]. Under spatial correlation tau
   is not exactly t-distributed, but for normally distributed noise with
   correlation exp(-c * D) its distribution can be calculated exactly. The package
   does this for a range of correlation strengths, from the worst case (c0) down
   to almost no correlation (steps of x1.2 in c), and picks the critical value cv
   so that the false-positive rate is at most 5% for EVERY one of them. That is
   the guarantee: at most 5% false positives whenever the true correlation is of
   this form and no stronger than the worst case.
5. How many patterns to use [set_final_w]: q is chosen to give the narrowest
   expected confidence interval (here 3-7 at len0 = 5 mm, 3-9 across all lengths).
6. Outputs: CI = mean +- cv * se; p-value = the largest probability, over the
   same range of correlation strengths, of a |tau| at least as large as the one
   observed [max_rp].

Typical use
-----------
>>> from artscot_JOV.scpc_stats import load_pial_coords, load_shift_diff, scpc_mean_test
>>> from artscot_JOV.load_saved_info import get_roi
>>> xyz_all = load_pial_coords('sub-02')
>>> d, vx_mask = load_shift_diff('sub-02', 'AS1')
>>> vx = np.where(vx_mask & get_roi('sub-02', 'v1custom'))[0]
>>> res = scpc_mean_test(d[vx], xyz_all[vx], len0=5.0)   # mean, se, pvalue, ci, ...
"""
import os
import pickle
import numpy as np
import pandas as pd

from artscot_JOV.load_saved_info import default_prf_dir, load_data_prf

opj = os.path.join
default_mesh_path = opj(default_prf_dir, 'mesh_info.pkl')

# scpc-python only accepts avc between 0.001 and 0.99 (it raises an error otherwise).
# If len0 implies a value outside that range (an ROI very large or very small compared
# with len0), the nearest allowed value is used and the result says avc_clipped = True.
AVC_MIN, AVC_MAX = 0.0011, 0.989

# Worst-case correlation lengths (mm) used in the analysis
DEFAULT_LENGTHS = {
    'len_5mm': 5.0,     # main analysis: ~3 voxels, above the measured noise length (2.3-3.5 mm)
    'len_3p5mm': 3.5,   # sensitivity: upper end of the measured noise length
    'len_10mm': 10.0,   # sensitivity: conservative
}

_MESH_CACHE = {}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_pial_coords(sub, mesh_path=default_mesh_path):
    '''Pial vertex coordinates (mm) for one subject, lh then rh (the same
    vertex order as the ROI masks from get_roi). From prf_for_pub/mesh_info.pkl.'''
    if mesh_path not in _MESH_CACHE:
        with open(mesh_path, 'rb') as f:
            _MESH_CACHE[mesh_path] = pickle.load(f)
    mesh = _MESH_CACHE[mesh_path][sub]
    return np.concatenate([mesh['lh']['coords'], mesh['rh']['coords']])


def load_shift_diff(sub, task, min_rsq=0.1, max_ecc=5, look_in=default_prf_dir):
    '''d = shift_mag(AS0 -> task, gauss) - shift_mag(AS0 -> task, norm) at every
    vertex, and the threshold mask (rsq > min_rsq and ecc < max_ecc in all four
    fits) - the same quantities as PAIRED_df in artscot_plots.ipynb.

    Returns
    -------
    d       : (n_vx,) float
    vx_mask : (n_vx,) bool
    '''
    from artscot_JOV.prfpy_functions import PrfMulti, Prf1T1M
    tasks, models = ['AS0', task], ['gauss', 'norm']
    pars = load_data_prf(sub=sub, task_list=tasks, model_list=models,
                         roi_fit='all', include='tc', look_in=look_in)
    short = {'gauss': 'G', 'norm': 'N'}
    objs, ids = [], []
    for t in tasks:
        for mdl in models:
            objs.append(Prf1T1M(prf_params=pars[t][mdl], model=mdl))
            ids.append(f'{t}f_{short[mdl]}')
    pm = PrfMulti(objs, ids)
    th = {}
    for i in ids:
        th[f'{i}-min-rsq'] = min_rsq
        th[f'{i}-max-ecc'] = max_ecc
    vx_mask = np.asarray(pm.return_vx_mask(th))
    sG = pm.return_diff_params('AS0f_G', f'{task}f_G', 'shift_mag')['shift_mag']
    sN = pm.return_diff_params('AS0f_N', f'{task}f_N', 'shift_mag')['shift_mag']
    return np.asarray(sG) - np.asarray(sN), vx_mask


# ---------------------------------------------------------------------------
# SCPC via scpc-python
# ---------------------------------------------------------------------------
def avc_for_length(xyz, len0):
    '''The avc (average correlation over all pairs of vertices) implied by a
    worst-case correlation length len0 (mm).

    For every pair of vertices, take their distance r and the worst-case
    correlation exp(-r / len0); avc is the average of these over all pairs:

        avc = average over pairs i < j of exp(-D_ij / len0)

    The same len0 gives a smaller avc for a larger ROI, because more of its pairs
    are far apart; that is why avc is worked out separately for every ROI.

    Uses scpc-python's own helpers so the numbers match what the package does
    internally: get_distmat (all pairwise distances, in mm because latlong=False),
    lvech (each pair once, without a vertex's distance to itself) and get_avc
    (the average of exp(-c * distance), with c = 1 / len0).'''
    from scpc.utils.spatial import get_distmat, get_avc
    from scpc.utils.matrix import lvech
    return get_avc(1.0 / len0, lvech(get_distmat(xyz, latlong=False)))


def scpc_mean_test(y, xyz, len0):
    '''SCPC test of mean(y) = 0 with scpc-python, on Euclidean coordinates.

    Parameters
    ----------
    y    : (n,) values at the ROI vertices (e.g. d[vx])
    xyz  : (n, 3) pial coordinates of the same vertices (mm)
    len0 : worst-case correlation length (mm): correlation exp(-distance / len0)

    Returns
    -------
    dict: mean, se, tau, pvalue, ci_lo, ci_hi (95%), q (number of spatial
    components), cv (critical value), avc (value passed to scpc-python, implied
    by len0 on these vertices), avc_clipped, c0, method ('exact' below 4500
    vertices), len0_mm (worst-case length recovered from c0; exact branch)
    '''
    import statsmodels.formula.api as smf
    from scpc import scpc
    avc = avc_for_length(xyz, len0)
    avc_use = float(np.clip(avc, AVC_MIN, AVC_MAX))
    df = pd.DataFrame(np.asarray(xyz, dtype=float), columns=['x', 'y', 'z'])
    df['d'] = np.asarray(y, dtype=float)
    # scpc-python works on a fitted regression. A regression with only an intercept
    # ('d ~ 1') estimates just the mean of y, so SCPC on it is a test of mean(y) = 0.
    # (In scpc/core.py each vertex's contribution to the intercept works out to y
    # itself, so the statistic is exactly the one in the module docstring.)
    model = smf.ols('d ~ 1', data=df).fit()
    res = scpc(model, df, coords_euclidean=['x', 'y', 'z'], avc=avc_use)
    # scpcstats has one row per regression coefficient; row 0 is the intercept (the mean)
    est, se, tau, p, ci_lo, ci_hi = res.scpcstats[0]
    return {
        'mean': est, 'se': se, 'tau': tau, 'pvalue': p, 'ci_lo': ci_lo, 'ci_hi': ci_hi,
        'q': res.q, 'cv': res.cv, 'avc': avc_use, 'avc_clipped': avc_use != avc,
        'c0': res.c0, 'method': res.method,
        # the worst-case length the package actually used: its kernel is exp(-c0 * distance)
        # with distance in mm (exact branch), so 1 / c0 is a length in mm (~len0)
        'len0_mm': 1.0 / res.c0 if res.method == 'exact' else np.nan,
    }
