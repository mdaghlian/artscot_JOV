# Spatial noise correlation length on the cortical surface

**Question.** SCPC assumes the worst-case spatial correlation between vertices is exp(−r / ℓ₀), with ℓ₀ = 5 mm in the main analysis (3.5 and 10 mm as sensitivity analyses). How far is noise actually shared?

**Approach.** We correlated BOLD time series between pairs of vertices in cortex near the visual ROIs that does not respond to the stimulus, then measured how the correlation falls off with Euclidean distance between pial vertices. These are the same coordinates as `spatial_scpc_euclidean.py`. No pRF model was refitted.

Run from `analysis/r0_reports/`: `python noise_acf.py [sub-01 ...]` (artscot env, about 1 min). Outputs go to `prf_for_pub/noise_acf/`.

## What was done

- **Data.** Surface time series `*_hemi-LR_desc-avg_bold.npy` (220 TRs, PSC, averaged over runs). The three tasks are pooled: each vertex is z-scored within task and the tasks are concatenated.
- **Valid vertices.** The raw scan brightness at the vertex (mean EPI, saved by `s0_analysis_steps/s1_psc.py`) must be at least 50% of the subject's median in every task. The lowest of the three tasks is used. Lower values are signal dropout, where PSC blows up and would dominate the global signal.
- **Non-responsive vertices.** Gauss grid R² < 0.05 in all three tasks, within 30 mm (Euclidean, same hemisphere) of the union of the visual ROIs. This gives 39–86k vertices per hemisphere. The iter fits only exist where grid R² > 0.1, so the grid R² is the R² of all fits here.
- **Pairs.** 20,000 per hemisphere, stratified to 800 per 1 mm bin from 0 to 25 mm, with a fixed seed. Each pair of vertices is used at most once. Neighbour lists are sorted before the seeded shuffle, so the same pairs are drawn on every platform.
- **Fit.** ρ(r) = a·exp(−r/ℓ) + b (a, b ≥ 0), fit to the bin means. The uncertainty reported is the spread of ℓ across the 14 hemispheres.
- **Global signal.** Everything was repeated after regressing out the global signal (the mean over all valid vertices, per task).

## Key numbers (7 subjects × 2 hemispheres)

| | Global signal kept | Global signal regressed |
| --- | --- | --- |
| ℓ, median [range] | **3.2 mm** [2.3, 3.5] | 3.3 mm [2.3, 3.6] |
| floor b, median [range] | 0.06 [0.04, 0.13] | 0.04 [0.02, 0.05] |
| ρ at r < 1 mm, median | 0.80 | 0.79 |

lh and rh agree within about 0.3 mm in every subject (largest difference 0.31 mm, sub-06).

`noise_acf_results.csv` has one row per subject × hemisphere × global-signal setting. `noise_acf_bins.csv` has the binned curves. `noise_acf_summary.{png,svg,pdf}` is one figure across participants, with the global signal kept (the data as analysed): (A) correlation vs distance, each hemisphere in grey with the mean ± SD in black, and the SCPC worst cases b + a·exp(−r/ℓ₀) for ℓ₀ = 3.5, 5 and 10 mm using the median fitted amplitude and floor; (B) the fitted length ℓ per participant and hemisphere. The global-signal-regressed fits are in the CSV only and are summarised in one clause of the figure caption. Redraw with `--plot-only`.

## Conclusion

In non-responsive cortex, the spatial correlation of BOLD noise decayed with a length of about 3 mm (range 2.3–3.5 mm across subjects and hemispheres). On top of that there is a weak, spatially uniform component (b ≈ 0.04–0.13), which is partly global signal: regressing out the global signal lowers it to 0.02–0.05 (median 0.06 → 0.04). We therefore set ℓ₀ = 5 mm (about three voxels, above the measured range), and report ℓ₀ = 3.5 mm (the upper end of the measured range) and ℓ₀ = 10 mm (a conservative bound) as sensitivity analyses.
