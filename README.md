# Artificial Scotoma — JOV

Code for the experiment and analyses accompanying the artificial scotoma paper.

Participants viewed standard drifting-bar retinotopic stimuli (AS0) with a mean-luminance patch — an artificial scotoma — overlaid at two sizes and locations (AS1, AS2). Population receptive field (pRF) positions are compared across conditions to measure cortical remapping, and two neural models (isotropic Gaussian and Divisive Normalisation) are evaluated against each other.

## Task conditions

| ID  | Description | Scotoma radius | Centre (visual degrees) |
|-----|-------------|---------------|------------------------|
| AS0 | No scotoma (baseline) | — | — |
| AS1 | Small scotoma, offset | 0.89° | [0.89, 0.89] |
| AS2 | Large scotoma, centred | 2.14° | [0, 0] |

Values are in the visual degrees of the pRF fits, which use the actual screen distance (196 cm).
The experiment code (`experiment/`, exptools) assumed 210 cm and specifies the scotomas as
0.83° at [0.83, 0.83] and 2.0°; `get_scotoma_info` converts these to the fitting space.

## Data

Pre-processed data are archived on Zenodo: https://zenodo.org/records/24397129

Download the `prf_for_pub/` folder and place it at the repo root before running the notebooks.
`mesh_info.pkl` is a separate file in the Zenodo record (not inside `prf_for_pub.zip`): download it and
put it inside `prf_for_pub/`, i.e. at `prf_for_pub/mesh_info.pkl`. The SCPC tests need it.
Seven subjects (`sub-01` … `sub-07`) are included, each with the same file set.
One extra file is not used: `sub-03/ses-1/sub-03_model-gauss_roi-v1custom_task-AS0-fits_stage-grid_desc-prf_params.pkl`,
an early V1-only grid fit. The loaders select the `roi-all` fits, so it is ignored.

### Directory layout

```
prf_for_pub/
  mesh_info.pkl              ← native FreeSurfer pial meshes, all subjects (vertex coordinates for SCPC)
  figures_main/              ← figures written by artscot_plots.ipynb
  group_stats/               ← within- and across-subject stats CSVs written by artscot_plots.ipynb
  figures_sim/               ← figures and pickles written by art_scot_simulations.ipynb
  spatial_scpc_euclidean/    ← SCPC results and simulation (written by r0_reports/spatial_scpc_euclidean*.py)
  noise_acf/                 ← noise correlation length (written by r0_reports/noise_acf.py)
  supp_tables/               ← supplementary tables (written by r0_reports/supp_tables.py)
  sub-01/
  │   sub-01_roi.npz           ← ROI masks (bool, 617 224 vertices = both hemispheres)
  │   sub-01_us_factor.npy     ← scalar: vol→surface upsampling factor
  └── ses-1/
      ├── *_desc-avg_bold.npy      ← PSC time courses  (3 files, one per task)
      ├── *_mean_epi.npy           ← mean EPI signal per vertex  (3 files)
      ├── *_run_correlation.npy    ← inter-run correlation per vertex  (3 files)
      ├── *_stage-grid_*.pkl       ← grid-search pRF fit  (6 files: 2 models × 3 tasks)
      └── *_stage-iter_*.pkl       ← iterative pRF fit  (6 files: 2 models × 3 tasks)
```

### File types

#### `*_desc-avg_bold.npy`

Percent signal change (PSC) time courses for one task, averaged across the two runs.
Shape: **(617 224 vertices × 220 TRs)**. The first 5 TRs were discarded during preprocessing
(scanner settling / scotoma onset artefact), leaving 220 of the original 225 TRs.

#### `*_mean_epi.npy`

Mean BOLD signal per surface vertex before PSC conversion.

#### `*_run_correlation.npy`

Split-half reliability per vertex: the Pearson correlation between the PSC time courses of
run 1 and run 2 (each converted to PSC with the same baseline as the averaged data), and 0 where
either run is flat. Written by `s1_psc.py`. Not used by the analyses.

#### `*_stage-grid_desc-prf_params.pkl` and `*_stage-iter_desc-prf_params.pkl`

Python pickled dicts with the following keys:

| Key | Type | Description |
|-----|------|-------------|
| `pars` | ndarray | Fitted parameters |
| `settings` | dict | All fitting hyperparameters from `s0_prf_analysis.yml` plus job metadata |
| `preds` | ndarray | Predicted time courses, shape (vertices × 220); iter files only |
| `start_time` / `end_time` | str | Fitting timestamps (`YYYY-MM-DD_HH-MM`) |
| `prfpy_model` | object | Fitted prfpy model object; norm iter files only. The shipped Gaussian fits were made with an earlier `s2_G_fit.py` that did not save it; the current script saves it for Gaussian fits too |

The `pars` array columns follow the `prfpy_params_dict()` order defined in
[`prfpy_functions.py`](analysis/artscot_JOV/prfpy_functions.py):

**Gaussian model** (`n_params = 8`):

| Col | Name | Notes |
|-----|------|-------|
| 0 | `x` | pRF centre, visual degrees |
| 1 | `y` | pRF centre, visual degrees |
| 2 | `size_1` | pRF sigma, visual degrees |
| 3 | `amp_1` | response amplitude |
| 4 | `bold_baseline` | fixed to 0 |
| 5 | `hrf_deriv` | fixed to 1 |
| 6 | `hrf_disp` | fixed to 0 |
| 7 | `rsq` | variance explained (R²) |

**Divisive Normalisation model** (`n_params = 12`):

| Col | Name | Notes |
|-----|------|-------|
| 0 | `x` | pRF centre, visual degrees |
| 1 | `y` | pRF centre, visual degrees |
| 2 | `size_1` | excitatory pRF sigma |
| 3 | `amp_1` | excitatory amplitude |
| 4 | `bold_baseline` | fixed to 0 |
| 5 | `amp_2` | suppressive amplitude |
| 6 | `size_2` | suppressive pRF sigma |
| 7 | `b_val` | neural baseline |
| 8 | `d_val` | suppressive baseline |
| 9 | `hrf_deriv` | fixed to 1 |
| 10 | `hrf_disp` | fixed to 0 |
| 11 | `rsq` | variance explained (R²) |

Grid files contain only `pars` and `settings` (no `preds`); parameter
ranges may include `-inf`/`nan` for vertices excluded from the grid search.
The iterative fit is what the notebooks and analysis scripts use.

#### `sub-XX_roi.npz`

Boolean surface masks for 9 ROIs, each a flat array of **617 224 vertices**
(left + right hemispheres concatenated):

| Key | ROI |
|-----|-----|
| `all` | every vertex (all True) |
| `v1custom` | V1 |
| `v2custom` | V2 |
| `v3custom` | V3 |
| `v3abcustom` | V3A/B |
| `v4custom` | V4 |
| `LOcustom` | Lateral Occipital |
| `TOcustom` | Temporal Occipital |
| `IPScustom` | Intraparietal Sulcus |

ROIs were drawn manually on each subject's FreeSurfer surface and saved as
boolean arrays aligned to the fsnative surface space.

#### `sub-XX_us_factor.npy`

Scalar float. The ratio of surface vertices to volumetric voxels for this
subject (≈ 5.4 for sub-01). Not used by the current analysis: within-subject
tests account for spatial dependence with SCPC instead (see
[Within-subject spatial statistics](#within-subject-spatial-statistics-scpc)).

#### `mesh_info.pkl`

Native FreeSurfer pial meshes for all subjects, as a pickled dict
`d[sub][hemi]` with `coords` (V×3, mm), `faces` (F×3) and `volume_info`
(the FreeSurfer header; its source-volume `filename` is set to `n/a`).
The pial vertex coordinates are loaded by `artscot_JOV.scpc_stats.load_pial_coords`
(vertex order lh then rh, matching the ROI masks) and used as the locations for
the within-subject SCPC tests (see [Within-subject spatial statistics](#within-subject-spatial-statistics-scpc)).

---

## Setup

Tested on macOS (Apple silicon) with conda (miniforge). Creating the environment takes about 5 minutes.

```bash
# 1. Clone, including the two pRF packages (git submodules, pinned commits)
git clone --recursive https://github.com/mdaghlian/artscot_JOV.git
cd artscot_JOV

# 2. Create the environment. This also installs scpc-python (pinned commit),
#    the two submodules and this repo's analysis package, all as editable installs.
conda env create -f environment.yml
conda activate artscot

# 3. Register the Jupyter kernel used by the notebooks
python -m ipykernel install --user --name artscot --display-name "artscot"
```

If the repository was cloned without `--recursive`, fetch the submodules before step 2:

```bash
git submodule update --init --recursive
```

Then download the data (see [Data](#data)) and place `prf_for_pub/` at the repo root.

`environment.yml` pins the direct dependencies only. For the exact environment (every package,
with conda build strings), use the lock file for your platform in step 2 instead:
`environment.osx-arm64.lock.yml` (the environment that ran the notebooks and SCPC analyses) or
`environment.linux-64.lock.yml` (a clean Linux install that reproduced them):

```bash
conda env create -f environment.osx-arm64.lock.yml   # or environment.linux-64.lock.yml
```

What gets installed:
- Python 3.12 and pinned versions of numpy, scipy, matplotlib, pandas, seaborn, scikit-learn, statsmodels, nibabel, nilearn, joblib, pyyaml, jupyterlab (see `environment.yml`)
- [`scpc-python`](https://github.com/spatial-spur/scpc-python): SCPC spatial-correlation-robust inference (Müller & Watson 2022), pinned to a tested commit. Needs Python ≥ 3.11
- `prf_packages/prfpy_csenf`: pRF modelling and fitting ([spinoza-centre/prfpy_csenf](https://github.com/spinoza-centre/prfpy_csenf))
- `prf_packages/dpu_mini`: general MRI/surface utilities ([mdaghlian/dpu_mini](https://github.com/mdaghlian/dpu_mini))
- `analysis/`: this repo's `artscot_JOV` package

## Reproducing the results

Everything below starts from the pre-processed data in `prf_for_pub/` (the pRF fits are included, so steps 1–3 of the [analysis pipeline](#analysis-pipeline) do not need to be rerun). All outputs are written inside `prf_for_pub/`. Run in this order, with the `artscot` environment active:

```bash
cd analysis/r0_reports

# 1. Within-subject SCPC tests, all subjects x ROIs x tasks           (~8 min)
python spatial_scpc_euclidean.py            # -> prf_for_pub/spatial_scpc_euclidean/

# 2. Null simulation of the SCPC tests                                (~20 min)
python spatial_scpc_euclidean_simulate.py   # -> prf_for_pub/spatial_scpc_euclidean/simulate/

# 3. Spatial correlation length of BOLD noise (motivates l0 = 5 mm)   (~1 min)
python noise_acf.py                         # -> prf_for_pub/noise_acf/

# 4. Main figures and statistics                                      (~5 min)
jupyter nbconvert --to notebook --execute --inplace artscot_plots.ipynb
#    -> prf_for_pub/figures_main/, prf_for_pub/group_stats/

# 5. Model simulations: refits 60,000 synthetic time series           (~40 min)
jupyter nbconvert --to notebook --execute --inplace art_scot_simulations.ipynb
#    -> prf_for_pub/figures_sim/

# 6. Supplementary tables (reads the group_stats/ CSVs from step 4)   (<1 min)
python supp_tables.py                       # -> prf_for_pub/supp_tables/
```

Steps 1–3 are independent of each other and of the notebooks. Step 6 needs the outputs of step 4. Step 4 does not read the outputs of step 1: the notebook runs its own SCPC tests. The notebooks can also be run interactively (`jupyter lab`, **artscot** kernel).

---

## Repository structure

```
artscot_JOV/
├── analysis/
│   ├── artscot_JOV/            ← Python package (importable as artscot_JOV)
│   │   ├── utils.py            ← scotoma geometry and time-series helpers
│   │   ├── load_saved_info.py  ← data loading: time courses, pRF fits, stimuli, ROIs
│   │   ├── scpc_stats.py       ← within-subject SCPC tests (scpc-python on pial coordinates)
│   │   ├── prfpy_functions.py  ← Prf1T1M / PrfMulti / PrfDiff classes
│   │   └── prfpy_ts_plotter.py ← time-series plotting utilities
│   ├── r0_reports/
│   │   ├── artscot_plots.ipynb        ← main results notebook
│   │   ├── spatial_scpc_euclidean.py  ← within-subject SCPC tests, all subjects × ROIs × tasks
│   │   ├── spatial_scpc_euclidean_simulate.py ← null simulation of the SCPC tests
│   │   ├── scpc_explained.md          ← what SCPC does and how it is applied here
│   │   ├── noise_acf.py               ← correlation length of BOLD noise (motivates l0 = 5 mm)
│   │   ├── noise_acf.md               ← method and results of noise_acf.py
│   │   ├── supp_tables.py             ← supplementary tables (from the group_stats/ CSVs)
│   │   └── art_scot_simulations.ipynb ← simulation validation notebook
│   └── s0_analysis_steps/
│       ├── s0_prf_analysis.yml ← fitting hyperparameters
│       ├── s1_psc.py           ← step 1: percent signal change
│       ├── s2_G_fit.py         ← step 2: Gaussian pRF fit
│       ├── s3_N_fit.py         ← step 3: Normalisation model fit
│       ├── s2_start_G.py       ← runs s2 for all subjects × tasks
│       └── s3_start_N.py       ← runs s3 for all subjects × tasks
├── prf_packages/
│   ├── dpu_mini/               ← git submodule (pinned)
│   └── prfpy_csenf/            ← git submodule
├── prf_for_pub/                ← downloaded data (not tracked)
├── experiment/                 ← stimulus delivery code
├── environment.yml               ← direct dependencies (portable)
├── environment.osx-arm64.lock.yml ← exact lock, macOS (Apple silicon)
└── environment.linux-64.lock.yml  ← exact lock, Linux x86-64
```

---

## Analysis pipeline

The pipeline runs in three sequential steps, followed by notebook-based analysis.

### Preprocessing

Raw BOLD data are preprocessed using the [linescanning](https://github.com/gjheij/linescanning) pipeline (not included here). The output is a per-subject, per-task `.npy` file containing the surface-projected time series (vertices × TRs), stored in `prf_for_pub/<sub>/ses-1/`.

### Step 1 — Percent signal change (`s1_psc.py`)

Converts the denoised BOLD time courses to percent signal change. The first 5 TRs of each run (screen-change artefact) are discarded, leaving 220 TRs, and the two runs per task are averaged. PSC is then computed on the averaged time course, with the baseline taken as the mean of the first 10 and last 10 of the remaining TRs (TRs 0–9 and 210–219). It writes the PSC time courses (`*_desc-avg_bold.npy`), the mean EPI (`*_mean_epi.npy`) and the run 1 vs run 2 correlation (`*_run_correlation.npy`).

```bash
cd analysis/s0_analysis_steps
python s1_psc.py --sub 01 --task AS0 \
    --input_dir /path/to/pybest_output \
    --fs_dir /path/to/freesurfer_subjects \
    --prf_out /path/to/prf_out
```

`--input_dir` is the denoised output, organised as `<input_dir>/<sub>/ses-1/unzscored/`. `--fs_dir` is the FreeSurfer subjects directory, used to check the vertex count. All three arguments are required.

### Step 2 — Gaussian pRF fit (`s2_G_fit.py`)

Fits an isotropic 2D Gaussian pRF model to the PSC time courses using `prfpy_csenf`. Grid search followed by iterative optimisation (trust-constr, `--constraints tc`). Fitting settings are read from `s0_prf_analysis.yml`.

```bash
python s2_G_fit.py --sub 01 --task AS0 --roi_fit all --constraints tc \
    --prf_out /path/to/prf_out --nr_jobs 10
```

`--prf_out` is required. The PSC time courses and ROI masks are read from `prf_for_pub/` at the repo root by default (change with `--prf_in`). `--constraints tc` (trust-constr) is the setting used for the shipped fits. `s2_start_G.py` runs this for all subjects and tasks (set `prf_dir` at the top of the script first).

Key parameters from `s0_prf_analysis.yml`:

| Parameter | Value |
|-----------|-------|
| Screen size | 39.3 cm at 196 cm |
| Visual field extent | ±5° |
| TR | 1.5 s |
| Grid points | 10 |
| R² threshold | 0.1 |

### Step 3 — Normalisation model fit (`s3_N_fit.py`)

Fits the Divisive Normalisation (DN) model, initialised from the Gaussian fit of the same task. Supports `norm`, `css`, and `dog` models via `--model`.

```bash
python s3_N_fit.py --sub 01 --task AS0 --model norm --roi_fit all --constraints tc \
    --prf_out /path/to/prf_out --nr_jobs 10
```

`--prf_out` is required and must contain the step 2 Gaussian fits. `s3_start_N.py` runs this for all subjects and tasks.

### Within-subject spatial statistics (SCPC)

Tests, within each subject × ROI × task, whether the mean pRF shift difference
d = shift(Gauss) − shift(DN) across vertices differs from zero. Neighbouring
vertices are not independent, so vertex-wise tests are replaced by SCPC
(Müller & Watson 2022), computed with the `scpc-python` package on the pial
vertex coordinates (Euclidean distance). The assumed worst-case spatial
correlation is stated as a correlation length: 5 mm (main analysis), with
3.5 mm and 10 mm as sensitivity analyses. See
[`analysis/r0_reports/scpc_explained.md`](analysis/r0_reports/scpc_explained.md).

```bash
conda activate artscot
cd analysis/r0_reports
python spatial_scpc_euclidean.py            # ~8 min; writes prf_for_pub/spatial_scpc_euclidean/
python spatial_scpc_euclidean_simulate.py   # ~20 min; writes prf_for_pub/spatial_scpc_euclidean/simulate/
python noise_acf.py                         # ~1 min; writes prf_for_pub/noise_acf/
```

The choice of 5 mm is motivated in
[`analysis/r0_reports/noise_acf.md`](analysis/r0_reports/noise_acf.md): BOLD noise
in non-responsive cortex decays with a length of about 3 mm (2.3–3.5 mm), so
5 mm is above the measured range and 3.5 mm is its upper end.

`scpc_euclidean_results.csv` has one row per subject × task × ROI × length. Its
`p_bonf` column is the p-value Bonferroni-corrected across the ROIs of one
subject × task.

In code:

```python
from artscot_JOV.scpc_stats import load_pial_coords, load_shift_diff, scpc_mean_test
from artscot_JOV.load_saved_info import get_roi
xyz_all = load_pial_coords('sub-02')
d, vx_mask = load_shift_diff('sub-02', 'AS1')          # rsq > 0.1, ecc < 5 in all four fits
vx = np.where(vx_mask & get_roi('sub-02', 'v1custom'))[0]
res = scpc_mean_test(d[vx], xyz_all[vx], len0=5.0)     # mean, se, pvalue, ci_lo, ci_hi, q, ...
```

---

## Notebooks

Figures are saved as `.png`, `.svg` and `.pdf` files to the output directory set at the top of each notebook (`fig_output`), inside `prf_for_pub/` so they are kept with the data rather than in git.

### `artscot_plots.ipynb` — main results

Loads the pre-computed pRF fit files from `prf_for_pub/` and produces all main paper figures.

| Section | What it does |
|---------|-------------|
| **Load** | Reads pRF parameters for all subjects and tasks into `prf_obj` (a dict of `PrfMulti` objects) |
| **Timeseries plots** | Example vertex time series overlaid with model predictions (`ts_plot_eg2.png`) |
| **Vector plots** | Arrow plots showing per-vertex pRF position shifts between AS0→AS1 and AS0→AS2, split by ROI and model (`vector_plot*.png`) |
| **Paired bar** | Per subject × ROI mean pRF shift magnitude, Gaussian vs DN; bars are the mean across subjects |
| **Stats** | Within-subject SCPC tests (`scpc_mean_test`) of the Gaussian − DN shift-magnitude difference per subject × ROI; markers in the bar plots show p < 0.05, uncorrected (ℓ₀ = 5 mm). Per-subject statistics at ℓ₀ = 5, 3.5 and 10 mm, uncorrected and Bonferroni-corrected across ROIs within subject × task (`p_bonf_*`), are saved to `prf_for_pub/group_stats/within_subject_stats_{task}.csv` |
| **Group stats** | Across subjects, per ROI: paired t-test of the per-subject mean shift (Gaussian vs DN), Benjamini–Hochberg FDR across ROIs within a task, α = 0.05 (`group_stats_{task}.csv`) |
| **Nonlinearities** | DN suppression parameters (b, d, amplitude ratio) per ROI (`param_roi_plot.png`) |
| **Correlation** | Scatter of DN amplitude ratio vs Gaussian–DN shift difference (`amp_ratio_dshift_corr.png`) |

Set `fig_output` at the top of the notebook to control where figures are saved (default: `prf_for_pub/figures_main`).

### `art_scot_simulations.ipynb` — simulation validation

Validates that the shift-magnitude analysis can distinguish Gaussian-generated from DN-generated data when both are fit with a 1-Gaussian model.

| Section | What it does |
|---------|-------------|
| **Simulate** | Generates synthetic pRF grids under both models (`sim_gridG`, `sim_gridN`) for each task; saves ground-truth and predicted time series to `prf_for_pub/figures_sim/` |
| **Fit** | Fits a 1-Gaussian model to both sets of synthetic time courses |
| **Arrow plots** | Visual field arrows for simulated Gaussian vs DN fits (`sim_arrows*.png`) |
| **Shift summary** | Bar chart of mean shift magnitude per model type (`mean_shift_sim.png`) |
| **Correlations** | Correlation matrices between simulation parameters |

Intermediate results (ground-truth grids, fit objects) are pickled to `prf_for_pub/figures_sim/`. Set `REFIT = False` in the fitting cell to reload them instead of refitting (~40 min). The correlations of shift with the ground-truth DN parameters (Table 1) are saved as `sim_shift_corr_{DN,1G}sim_{task}.csv`.

---

## Code reference

### `artscot_JOV/prfpy_functions.py`

Contains the three main data-container classes used throughout the notebooks:

- **`Prf1T1M`** — holds pRF parameters for one subject × one task × one model. Provides `return_vx_mask(th)` for threshold-based voxel selection, plus `hist`, `scatter`, `visual_field`, and `arrow` plot methods.
- **`PrfMulti`** — aggregates several `Prf1T1M` objects (e.g., all tasks and models for one subject). Keys are `'{task}f_{model}'` strings. Supports cross-condition comparisons via `return_diff_params` and `add_prf_diff`.
- **`PrfDiff`** — stores the parameter-wise difference between two `Prf1T1M` objects; used internally by `PrfMulti.add_prf_diff`.

Threshold dict convention (used throughout):
```python
th = {
    'AS0f_G-min-rsq': 0.3,   # R² > 0.3 for Gaussian fit of AS0
    'AS1f_G-max-ecc': 5.0,   # eccentricity < 5° for AS1 Gaussian fit
    'roi': boolean_array,     # optional surface ROI mask
}
```

### `artscot_JOV/load_saved_info.py`

Handles all file I/O. Key functions:

- `load_data_tc(sub, task_list)` — load PSC time courses
- `load_data_prf(sub, task_list, model_list)` — load pRF fit `.pkl` files
- `get_scotoma_info(sub)` — returns scotoma centre, radius, and pixel grid for each task
- `get_prfpy_stim(sub, task_list)` — construct `PRFStimulus2D` objects from design matrices
- `get_roi(sub, label)` — boolean surface mask for a named ROI

### `artscot_JOV/scpc_stats.py`

Within-subject SCPC tests of mean(d) = 0 over an ROI, via `scpc-python`:

- `load_pial_coords(sub)` — pial vertex coordinates (mm), lh then rh
- `load_shift_diff(sub, task)` — d = shift(Gauss) − shift(DN) at every vertex, and the threshold mask
- `avc_for_length(xyz, len0)` — the `avc` that `scpc-python` needs for a worst-case correlation length `len0` (mm), computed with the package's own helpers
- `scpc_mean_test(y, xyz, len0)` — SCPC test and 95% CI for the mean of `y`, for a worst-case correlation length `len0` (mm; no default, the main analysis uses 5.0)
- `DEFAULT_LENGTHS` — the worst-case correlation lengths reported (`len_5mm` main; `len_3p5mm`, `len_10mm` sensitivity)

---

## License

The code in this repository is released under the [MIT License](LICENSE). The submodules keep their own licenses: `prf_packages/dpu_mini` is MIT and `prf_packages/prfpy_csenf` is GPL-3.0.
