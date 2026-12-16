"""How far is noise shared on the cortical surface? Correlation of BOLD time
series vs Euclidean distance between pial vertices in non-responsive cortex,
to motivate the SCPC worst case exp(-r / l0), l0 = 5 mm (3.5 and 10 mm as sensitivity;
artscot_JOV.scpc_stats.DEFAULT_LENGTHS).

No pRF model is refitted: only the saved time series and fit files in
prf_for_pub are used.

Data
----
- Time series: prf_for_pub/<sub>/ses-1/*_task-AS{0,1,2}_hemi-LR_desc-avg_bold.npy
  (vertices x 220 TRs, PSC, averaged over runs; via load_data_tc). The three
  tasks are pooled: each vertex is z-scored within task and the tasks are
  concatenated (660 TRs).
- Coordinates: scpc_stats.load_pial_coords (the same pial coordinates as
  spatial_scpc_euclidean.py), lh then rh. Pairs are always within a hemisphere.
- Valid vertices: non-constant time series and min EPI >= 50% of the
  subject's median in every task (lower values are signal dropout, where PSC
  blows up and would dominate the global signal).

Non-responsive vertices: valid, Gauss grid R2 < MAX_RSQ in all three tasks,
within BAND_MM (Euclidean, same hemisphere) of the union of the visual ROIs.

Pairs are sampled stratified by distance (PAIRS_PER_BIN per 1 mm bin, 0-25 mm,
fixed seed, no pair used twice). rho(r) = a exp(-r / l) + b (a, b >= 0, l > 0)
is fit to the bin means (weighted by SEM). No per-hemisphere CI: pairs share
vertices and nearby pairs share noise, so a bootstrap over pairs would be too
narrow; the spread of l across hemispheres is reported instead. Run with the
global signal (mean over valid vertices, per task) kept and regressed out.

Usage (artscot env)
-----
cd analysis/r0_reports
python noise_acf.py                 # all subjects
python noise_acf.py sub-01 sub-02
python noise_acf.py --plot-only     # redraw from saved csvs

Outputs (prf_for_pub/noise_acf/)
--------------------------------
noise_acf_results.csv : one row per subject x hemi x global-signal setting
noise_acf_bins.csv    : binned mean / SEM / n for each row
noise_acf_summary.{png,svg,pdf} : one figure across participants, global signal kept (curves; fitted lengths)
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
# keep text editable in Illustrator: TrueType fonts in pdf, <text> elements in svg
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

from dpu_mini.utils import dag_find_file_in_folder, dag_hyphen_parse
from artscot_JOV.load_saved_info import default_prf_dir, default_ses, get_roi, load_data_tc, load_data_prf
from artscot_JOV.scpc_stats import load_pial_coords, default_mesh_path, _MESH_CACHE, DEFAULT_LENGTHS

opj = os.path.join
out_dir = opj(default_prf_dir, 'noise_acf')
os.makedirs(out_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
sub_list = ['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-07']
roi_list = ['v1custom', 'v2custom', 'v3custom', 'v3abcustom', 'v4custom',
            'LOcustom', 'TOcustom', 'IPScustom']
task_list = ['AS0', 'AS1', 'AS2']
n_timepts = 220                     # saved time series already have cut_vols removed
MAX_RSQ = 0.05                      # non-responsive: R2 below this in every task
MIN_EPI_FRAC = 0.5                  # drop vertices with min EPI < 50% of the subject median
BAND_MM = 30.0                      # non-responsive band around the visual ROIs
MAX_R = 25.0                        # mm
BIN_MM = 1.0
PAIRS_PER_BIN = 800                 # x 25 bins = 20,000 pairs per hemisphere
SEED = 0

# Pairs are grouped by distance into 1 mm bins: 0-1 mm, 1-2 mm, ..., 24-25 mm
# (25 bins). Each bin is represented by its centre (0.5, 1.5, ..., 24.5 mm), and
# that is where the curve is fitted. (The + BIN_MM / 2 just makes sure the last
# edge, 25 mm, is included.)
bin_edges = np.arange(0, MAX_R + BIN_MM / 2, BIN_MM)
bin_centres = bin_edges[:-1] + BIN_MM / 2
n_bins = bin_centres.size


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_subject(sub):
    '''Returns xyz (n_vx, 3), hemi (n_vx,) 0 = lh / 1 = rh, tc {task: (n_vx, 220)},
    valid (n_vx,) bool, nonresp (n_vx,) bool.'''
    xyz = load_pial_coords(sub)
    # the vertex list is all left-hemisphere vertices followed by all right ones, so
    # every vertex numbered n_lh or higher is in the right hemisphere
    n_lh = _MESH_CACHE[default_mesh_path][sub]['lh']['coords'].shape[0]
    hemi = (np.arange(xyz.shape[0]) >= n_lh).astype(int)

    tc = load_data_tc(sub, task_list, n_timepts=n_timepts)

    # --- Valid vertices: drop vertices with bad signal ------------------------------
    # mean_epi = how bright the raw scan is at each vertex (averaged over runs and time;
    # saved by s0_analysis_steps/s1_psc.py, one file per task). Take the lowest of the
    # three tasks, so a vertex that loses signal in ANY task is excluded below.
    mean_epi = np.min([np.load(dag_find_file_in_folder(
        [sub, dag_hyphen_parse('task', t), 'mean_epi', '.npy'], opj(default_prf_dir, sub, default_ses)))
        for t in task_list], axis=0)
    # 1) the time series must vary in every task. A flat series (outside the scanned
    #    region or masked out) has no defined correlation.
    valid = np.all([tc[t].std(1) > 0 for t in task_list], axis=0)
    # 2) no signal dropout: brightness must be at least half (MIN_EPI_FRAC) the typical
    #    (median) brightness. Where the scan has almost no signal, converting to percent
    #    signal change divides by a number close to zero and the time series become
    #    enormous (we found SDs up to ~1e9), which would swamp the global signal.
    valid &= mean_epi >= MIN_EPI_FRAC * np.median(mean_epi[valid])

    # --- Responsiveness: how well the pRF model explains each vertex ------------------
    # R2 (variance explained) of the Gaussian pRF grid fit, per task (stored as the last
    # column of the saved fit parameters; failed fits, -inf, are set to -1). Keep the
    # best of the three tasks: "best R2 < MAX_RSQ" then means the vertex responds in
    # none of them. The grid fit is used because the later, refined fits were only run
    # for vertices with grid R2 > 0.1, so they do not exist for the vertices we want.
    grid = load_data_prf(sub, task_list, 'gauss', fit_stage='grid')
    rsq_max = np.max([np.nan_to_num(grid[t]['gauss'][:, -1], neginf=-1) for t in task_list], axis=0)

    # --- Keep only cortex near the visual areas ---------------------------------------
    # For every vertex, find the straight-line distance to the nearest vertex of any
    # visual ROI in the SAME hemisphere (a KD-tree is just a fast way to search for
    # nearest neighbours). Vertices within BAND_MM (30 mm) are in the "band"; the
    # search stops at 30 mm and anything further gets distance = infinity. Working one
    # hemisphere at a time stops vertices on the inner (medial) surface counting as
    # close to the other hemisphere across the midline. The aim is noise from tissue
    # comparable to visual cortex (similar coil sensitivity and blood supply).
    roi_any = np.any([get_roi(sub, r) for r in roi_list], axis=0)
    band = np.zeros(xyz.shape[0], bool)
    for h in (0, 1):
        roi_h = np.where(roi_any & (hemi == h))[0]
        cand = np.where(hemi == h)[0]
        d, _ = cKDTree(xyz[roi_h]).query(xyz[cand], distance_upper_bound=BAND_MM)
        band[cand[np.isfinite(d)]] = True
    # Non-responsive = good signal, near visual cortex, and no visual response in any
    # task: as far as the pRF model can tell, their time series are noise only.
    nonresp = valid & band & (rsq_max < MAX_RSQ)
    return dict(xyz=xyz, hemi=hemi, tc=tc, valid=valid, nonresp=nonresp)


def global_signal(tc, valid):
    '''The global signal: the average time series over all valid vertices in the
    brain, separately for each task. It captures fluctuations shared by the whole
    brain (e.g. breathing, heart rate, head motion).'''
    return {t: tc[t][valid].mean(0) for t in task_list}


def pooled_z(ts_per_task, gs=None):
    '''Prepare the time series so a correlation can be computed with one multiply.
    For each task: optionally remove the global signal, then standardise each
    vertex (subtract its mean, divide by its SD: a "z-score"). Then join the three
    tasks end to end (3 x 220 = 660 time points). Returns an (n vertices, 660) array.

    Why standardise each task separately: the correlation of two vertices then
    comes out as the simple average of their correlation in each of the three tasks
    (standard property of z-scores; each task has 220 time points, so equal
    weight). Differences in overall level between tasks cannot fake a correlation.'''
    out = []
    for t in task_list:
        y = ts_per_task[t].astype(np.float64)               # (n_vx, 220)
        if gs is not None:
            # Remove the global signal: for each vertex, fit
            #   vertex(time) = constant + slope * global_signal(time)
            # by ordinary least squares, and keep what is left over (the residual).
            # X holds the two predictors (a column of 1s and the global signal);
            # lstsq does the fit for every vertex at once.
            X = np.column_stack([np.ones(n_timepts), gs[t]])
            beta = np.linalg.lstsq(X, y.T, rcond=None)[0]
            y = y - (X @ beta).T
        # standardise each vertex over time. numpy's default SD (dividing by n, not
        # n - 1) is the one for which the average of z_i * z_j is exactly the Pearson
        # correlation. A flat series (excluded earlier anyway) is left at 0 instead of
        # dividing by zero.
        y = y - y.mean(1, keepdims=True)
        sd = y.std(1, keepdims=True)
        out.append(y / np.where(sd > 0, sd, 1))
    return np.concatenate(out, axis=1)                      # (n_vx, 3 * 220)


# ---------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------
def sample_pairs(xyz, rng, per_bin=PAIRS_PER_BIN):
    '''Choose pairs of vertices up to MAX_R (25 mm) apart, with the same number of
    pairs (per_bin) in every 1 mm distance bin. Returns (i, j, dist): the two
    vertices of each pair (as positions in xyz) and their distance in mm.

    Why not just pick pairs at random: there are far more vertex pairs 20 mm apart
    than 1 mm apart, so random pairs would almost all be far apart, and the short
    distances, which matter most for the correlation length, would be nearly empty.

    How: go through the vertices in random order. For each one (the "anchor"), pick
    one random partner in each 1 mm bin that still needs pairs. Stop when every bin
    is full. Taking at most one partner per bin from each anchor spreads every bin's
    pairs over many different vertices. A pair already picked from its other end is
    skipped, so no pair appears twice.'''
    tree = cKDTree(xyz)
    # for each distance bin: lists of anchors, partners and distances
    pi, pj, pd_ = [[] for _ in range(n_bins)], [[] for _ in range(n_bins)], [[] for _ in range(n_bins)]
    counts = np.zeros(n_bins, int)
    seen = set()                                            # pairs picked so far, as (smaller, larger)
    for a in rng.permutation(xyz.shape[0]):                 # anchors in random order
        # all vertices within 25 mm of the anchor (not the anchor itself). They are
        # sorted first because the search returns them in a different order on Mac and
        # Linux (found when testing in docker), which would otherwise change which
        # random pairs are picked.
        nb = np.sort(np.asarray(tree.query_ball_point(xyz[a], MAX_R)))
        nb = nb[nb != a]
        if nb.size == 0:
            continue
        nb = rng.permutation(nb)                            # shuffle the neighbours
        d = np.linalg.norm(xyz[nb] - xyz[a], axis=1)        # straight-line distance, mm
        # which 1 mm bin each neighbour falls in (0 = 0-1 mm, ...); a neighbour exactly
        # 25 mm away is put in the last bin rather than a non-existent 26th
        b = np.minimum((d // BIN_MM).astype(int), n_bins - 1)
        # for each bin, the first neighbour in the (shuffled) list that falls in it,
        # i.e. one random neighbour per bin
        bins, first = np.unique(b, return_index=True)
        for k, f in zip(bins, first):
            if counts[k] < per_bin:                         # only fill bins not yet full
                pair = (min(a, nb[f]), max(a, nb[f]))
                if pair in seen:                            # already picked from the other end
                    continue
                seen.add(pair)
                pi[k].append(a); pj[k].append(nb[f]); pd_[k].append(d[f])
                counts[k] += 1
        if counts.min() >= per_bin:                         # every bin full: done
            break
    # join the per-bin lists into three plain arrays
    cat = lambda L: np.concatenate([np.asarray(x) for x in L])
    return cat(pi).astype(int), cat(pj).astype(int), cat(pd_)


def bin_stats(dist, rho):
    '''For each 1 mm distance bin: the average correlation of its pairs, the
    standard error of that average (SEM), and the number of pairs.

    Standard formulas, computed from the count, sum and sum of squares per bin:
        mean     = sum(rho) / n
        variance = (sum(rho^2) / n - mean^2) * n / (n - 1)    (usual sample variance)
        SEM      = sqrt(variance) / sqrt(n)
    (Tiny negative variances from rounding are set to 0.) Empty bins give "not a
    number" and are left out of the fit.'''
    b = np.minimum((dist // BIN_MM).astype(int), n_bins - 1)   # bin of each pair, as in sample_pairs
    n = np.bincount(b, minlength=n_bins)
    s1 = np.bincount(b, rho, minlength=n_bins)          # sum of rho per bin
    s2 = np.bincount(b, rho ** 2, minlength=n_bins)     # sum of rho^2 per bin
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - mean ** 2, 0) * n / np.maximum(n - 1, 1))
        sem = sd / np.sqrt(n)
    return mean, sem, n


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
def f_floor(r, a, l, b):
    '''The curve fitted to correlation vs distance r (mm):

        correlation(r) = a * exp(-r / l) + b

    l = correlation length, the number we are after: every l mm further apart, the
        distance-dependent part of the correlation drops to 37% (1/e) of its value.
        The same shape, exp(-r / l0), is what SCPC uses for its worst case.
    a = size of that distance-dependent part. At zero distance the curve is a + b,
        so 1 - (a + b) is the part of the noise not shared even with the closest
        neighbour (the "nugget").
    b = floor: correlation that stays the same at every distance up to 25 mm. It is
        partly the global signal (removing the global signal lowers the median from
        0.06 to 0.04).'''
    return a * np.exp(-r / l) + b


def fit_curve(mean, sem):
    '''Fit the curve (f_floor) to the bin averages. Returns (a, l, b).

    Least-squares fit (scipy's curve_fit), weighted so that bins whose average is
    more precise (smaller SEM) count more. Starting guesses: a = how much the
    correlation drops from the first to the last bin, l = 2 mm, b = the value in the
    last bin (where the curve has levelled off). Allowed ranges: a 0 to 2, l 0.001
    to 200 mm, b 0 to 1.'''
    ok = np.isfinite(mean) & np.isfinite(sem) & (sem > 0)    # leave out empty bins
    r, m, s = bin_centres[ok], mean[ok], sem[ok]
    try:
        p, _ = curve_fit(f_floor, r, m, sigma=s, p0=[max(m[0] - m[-1], 1e-3), 2.0, max(m[-1], 0)],
                         bounds=([0, 1e-3, 0], [2, 200, 1]), maxfev=5000)
        return tuple(p)
    except (RuntimeError, ValueError):                       # fit did not converge
        return np.nan, np.nan, np.nan


def fit_pairs(dist, rho):
    '''Bin the pairs and fit the curve. Returns the fit and the binned curve.

    No confidence interval is computed for each hemisphere. The usual shortcut
    (bootstrapping: refitting on pairs drawn at random with replacement) assumes
    the pairs are independent. They are not: pairs share vertices, and nearby pairs
    share noise, so the intervals would come out too narrow. Instead, the spread of
    l across the 14 hemispheres (7 participants) is reported as the uncertainty.'''
    mean, sem, n = bin_stats(dist, rho)
    a, l, b = fit_curve(mean, sem)
    res = {'a': a, 'l': l, 'b': b, 'rho_lt1mm': mean[0], 'n_pairs': rho.size}
    return res, (mean, sem, n)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run_subject(sub):
    t0 = time.time()
    S = load_subject(sub)
    gs = global_signal(S['tc'], S['valid'])
    rows, bins = [], []
    vx = np.where(S['nonresp'])[0]
    for h, hname in enumerate(['lh', 'rh']):
        # random numbers seeded by (SEED, subject number, hemisphere): the same pairs
        # are drawn every run, and each hemisphere gets its own random sequence
        rng = np.random.default_rng([SEED, int(sub[-2:]), h])
        vh = vx[S['hemi'][vx] == h]                  # non-responsive vertices, this hemi
        i, j, dist = sample_pairs(S['xyz'][vh], rng)     # i, j index into vh
        # Bookkeeping to save memory: load time series only for vertices that appear in
        # at least one pair (`used`), and work out where each pair's two vertices sit in
        # that shorter list (loc_i, loc_j).
        used = np.unique(np.concatenate([i, j]))
        loc_i, loc_j = np.searchsorted(used, i), np.searchsorted(used, j)
        ts = {t: S['tc'][t][vh[used]] for t in task_list}
        for gs_on in (False, True):
            z = pooled_z(ts, gs if gs_on else None)      # (n_used, 660), z-scored per task
            # Correlation of every pair at once: with standardised time series, the
            # correlation of two vertices is just the average, over the 660 time points,
            # of their values multiplied together (einsum does this row by row). This is
            # the average of their correlations in the three tasks (see pooled_z).
            rho = np.einsum('ij,ij->i', z[loc_i], z[loc_j]) / z.shape[1]
            res, (m, s, n) = fit_pairs(dist, rho)
            key = {'sub': sub, 'hemi': hname, 'global_signal': 'regressed' if gs_on else 'kept'}
            rows.append({**key, 'n_vertices': vh.size, **res})
            bins.append(pd.DataFrame({**key, 'r_mm': bin_centres, 'rho_mean': m, 'rho_sem': s, 'n': n}))
    print(f'  {sub} done ({time.time() - t0:.0f}s)', flush=True)
    return pd.DataFrame(rows), pd.concat(bins, ignore_index=True)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
L0_COL = {5.0: '#2a6fdb', 3.5: '#1a9e77', 10.0: '#d9730d'}   # as in sim_fpr.png
INK, MUTED, LIGHT = '#1f1f1f', '#6b6b6b', '#b8b8b8'


def plot_curves(df, bins):
    """One summary figure across participants (saved as noise_acf_summary.{png,svg,pdf}).

    Global signal kept (the data as analysed). The global-signal-regressed fits stay in
    noise_acf_results.csv and are summarised in the caption / noise_acf.md only.
    A: correlation vs distance. Thin grey lines = each participant x hemisphere (1 mm bin
       means); black = mean across them, band = +-1 SD; coloured = SCPC worst cases
       b + a exp(-r/l0) for every l0 in DEFAULT_LENGTHS, with a and b the medians of the fits.
    B: fitted correlation length l per participant and hemisphere,
       against the worst-case lengths.
    """
    d = df[df.global_signal == 'kept']
    bn = bins[bins.global_signal == 'kept']
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={'width_ratios': [1.25, 1]})
    r = np.linspace(0, MAX_R, 300)

    # A: correlation vs distance
    ax = axs[0]
    piv = bn.pivot_table(index='r_mm', columns=['sub', 'hemi'], values='rho_mean')
    for col in piv.columns:
        ax.plot(piv.index, piv[col], color=LIGHT, lw=0.8, zorder=1)
    m, sd = piv.mean(axis=1), piv.std(axis=1)
    ax.fill_between(piv.index, m - sd, m + sd, color=INK, alpha=0.12, lw=0, zorder=2)
    ax.plot(piv.index, m, color=INK, lw=2.2, zorder=4,
            label=f'data: mean of {piv.shape[1]} hemispheres (±1 SD)')
    a_med, b_med = d.a.median(), d.b.median()
    for l0 in sorted(DEFAULT_LENGTHS.values()):
        main = l0 == 5.0
        ax.plot(r, b_med + a_med * np.exp(-r / l0), color=L0_COL.get(l0, MUTED),
                lw=2.0 if main else 1.4, ls='-' if main else '--', zorder=3,
                label=f'SCPC worst case, ℓ₀ = {l0:g} mm' + (' (main)' if main else ''))
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.text(0.97, 0.58, f'fitted ℓ: median {d.l.median():.1f} mm\n'
            f'(range {d.l.min():.1f}–{d.l.max():.1f})\n'
            f'floor b: median {d.b.median():.2f}\n(range {d.b.min():.2f}–{d.b.max():.2f})',
            transform=ax.transAxes, ha='right', va='top', fontsize=8.5, color=INK)
    ax.set_xlim(0, MAX_R)
    ax.set_ylim(-0.05, 0.9)
    ax.set_xlabel('distance between vertices (mm)')
    ax.set_ylabel('correlation of BOLD time series')
    ax.set_title('A. Noise correlation vs distance', loc='left', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, frameon=False, loc='upper right')

    # B: fitted lengths
    ax = axs[1]
    order = sorted(df['sub'].unique())
    ypos = {(s, h): i * 3 + (0 if h == 'lh' else 1) for i, s in enumerate(order) for h in ('lh', 'rh')}
    y = np.array([ypos[(s, h)] for s, h in zip(d['sub'], d.hemi)])
    ax.plot(d.l, y, 'o', ms=4.5, color=INK, ls='none')
    for l0 in sorted(DEFAULT_LENGTHS.values()):
        ax.axvline(l0, color=L0_COL.get(l0, MUTED), lw=2 if l0 == 5.0 else 1.3,
                   ls='-' if l0 == 5.0 else '--')
    ax.set_yticks([i * 3 + 0.5 for i in range(len(order))])
    ax.set_yticklabels([f'P{s.split("-")[1].lstrip("0")}' for s in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 11)
    ax.set_xlabel('fitted correlation length ℓ (mm)')
    ax.set_title('B. Fitted length per hemisphere', loc='left', fontsize=11, fontweight='bold')
    ax.text(1.0, -0.2, 'rows: left / right hemisphere', transform=ax.transAxes,
            ha='right', fontsize=7.5, color=MUTED)
    for a in axs:
        for sp in ['top', 'right']:
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(opj(out_dir, 'noise_acf_summary.png'), dpi=200)
    fig.savefig(opj(out_dir, 'noise_acf_summary.svg'))
    fig.savefig(opj(out_dir, 'noise_acf_summary.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    res_csv, bin_csv = opj(out_dir, 'noise_acf_results.csv'), opj(out_dir, 'noise_acf_bins.csv')
    if '--plot-only' not in sys.argv:
        out = [run_subject(s) for s in (args or sub_list)]
        pd.concat([o[0] for o in out], ignore_index=True).to_csv(res_csv, index=False)
        pd.concat([o[1] for o in out], ignore_index=True).to_csv(bin_csv, index=False)
    df, bins = pd.read_csv(res_csv), pd.read_csv(bin_csv)
    plot_curves(df, bins)
    print(df.groupby('global_signal')[['l', 'b', 'rho_lt1mm']].describe().T.round(2))
