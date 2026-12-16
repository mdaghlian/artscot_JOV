# analysis/

This directory contains the `artscot_JOV` Python package, the pRF fitting scripts, and the
scripts and notebooks that produce the results.

See the top-level [README](../README.md) for setup, the data, and the order in which to
reproduce the results.

## Layout

```
analysis/
├── setup.py                ← installs artscot_JOV (editable, via environment.yml)
├── artscot_JOV/            ← Python package
│   ├── utils.py            ← scotoma geometry, time-series helpers
│   ├── load_saved_info.py  ← I/O: time courses, pRF fits, stimuli, ROIs
│   ├── scpc_stats.py       ← within-subject SCPC tests (scpc-python on pial coordinates)
│   ├── prfpy_functions.py  ← Prf1T1M / PrfMulti / PrfDiff classes
│   ├── prfpy_ts_plotter.py ← time-series plotting utilities
│   └── design_task-AS*.mat ← stimulus design matrices
├── r0_reports/
│   ├── artscot_plots.ipynb                ← main results notebook (figures, within- and across-subject stats)
│   ├── art_scot_simulations.ipynb         ← simulation notebook (Table 1)
│   ├── spatial_scpc_euclidean.py          ← within-subject SCPC tests, all subjects × ROIs × tasks
│   ├── spatial_scpc_euclidean_simulate.py ← null simulation of the SCPC tests
│   ├── noise_acf.py                       ← spatial correlation length of BOLD noise
│   ├── supp_tables.py                     ← supplementary tables
│   ├── scpc_explained.md                  ← what SCPC does and how it is applied here
│   └── noise_acf.md                       ← method and results of noise_acf.py
└── s0_analysis_steps/
    ├── s0_prf_analysis.yml ← fitting settings
    ├── s1_psc.py           ← step 1: percent signal change
    ├── s2_G_fit.py         ← step 2: Gaussian pRF fit
    ├── s3_N_fit.py         ← step 3: Divisive Normalisation fit
    ├── s2_start_G.py       ← runs step 2 for all subjects × tasks
    └── s3_start_N.py       ← runs step 3 for all subjects × tasks
```

## Fitting pipeline (`s0_analysis_steps/`)

The data on Zenodo already contain the output of all three steps (PSC time courses and the
pRF fits), so these steps are needed only to refit.

```bash
cd analysis/s0_analysis_steps

# Step 1: percent signal change. Needs the denoised, surface-projected BOLD data and
# FreeSurfer, which are not part of the data release.
python s1_psc.py --sub 01 --task AS0 \
    --input_dir /path/to/pybest_output --fs_dir /path/to/freesurfer_subjects \
    --prf_out /path/to/prf_out

# Step 2: Gaussian pRF fit. Reads the time courses and ROIs from <repo>/prf_for_pub
# (change with --prf_in).
python s2_G_fit.py --sub 01 --task AS0 --roi_fit all --constraints tc \
    --prf_out /path/to/prf_out --nr_jobs 10

# Step 3: Normalisation model fit, started from the step 2 fit in --prf_out.
python s3_N_fit.py --sub 01 --task AS0 --model norm --roi_fit all --constraints tc \
    --prf_out /path/to/prf_out --nr_jobs 10
```

`--roi_fit all` and `--constraints tc` (trust-constr) are the settings of the shipped fits.
`s2_start_G.py` and `s3_start_N.py` run steps 2 and 3 for all 7 subjects and 3 tasks; set
`prf_dir` at the top of each script first. Run any script with `--help` for its options.

## Results (`r0_reports/`)

Run with the `artscot` environment active. Outputs go to `prf_for_pub/`.

```bash
cd analysis/r0_reports
python spatial_scpc_euclidean.py            # ~8 min
python spatial_scpc_euclidean_simulate.py   # ~20 min
python noise_acf.py                         # ~1 min
jupyter nbconvert --to notebook --execute --inplace artscot_plots.ipynb         # ~5 min
jupyter nbconvert --to notebook --execute --inplace art_scot_simulations.ipynb  # ~40 min
python supp_tables.py                       # <1 min; needs the artscot_plots.ipynb outputs
```

- **`artscot_plots.ipynb`** loads the shipped fits and produces the main figures, the
  within-subject SCPC statistics and the across-subject tests.
- **`art_scot_simulations.ipynb`** simulates pRFs under the Gaussian and DN models, refits
  both with a Gaussian model, and checks that the shift analysis tells them apart. Set
  `REFIT = False` to reload the saved fits instead of refitting.
