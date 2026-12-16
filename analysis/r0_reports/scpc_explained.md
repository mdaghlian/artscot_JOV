# SCPC for within-subject tests on the cortical surface

**Summary.** Within each subject × ROI × task, we test whether the mean pRF shift difference d = shift(Gauss) − shift(DN) across vertices differs from zero. Neighbouring vertices are not independent, so ordinary vertex-wise tests give false positives far above 5%.

We use SCPC (spatial correlation principal components; Müller & Watson 2022), which gives a valid test and confidence interval for a mean under spatial correlation, up to a worst-case strength stated in advance. It is computed with the [`scpc-python`](https://github.com/spatial-spur/scpc-python) package (Becker, Boll & Voth 2026). The locations are the pial vertex coordinates (Euclidean distance). The worst case is stated as a correlation length of 5 mm (main analysis), with 3.5 mm and 10 mm as sensitivity analyses.

## 1. What SCPC-python does

**The problem.** The ROI mean of n vertices has variance σ²/n only if vertices are independent. With spatial correlation it is much larger.

**The idea.** Assume a worst case: the correlation between two vertices falls off with distance at least as fast as exp(−distance / ℓ₀). Then build a test that keeps its 5% false-positive rate for every correlation pattern up to that worst case.

1. **Variance from a few smooth spatial patterns.** Under the worst-case correlation, find the smooth spatial patterns ("principal components") along which the demeaned data would vary most. Project the data onto the first q of them. Average the squared projections to estimate the variance of the mean. These patterns capture the slow, spatially coherent fluctuations that make the mean uncertain.
2. **A t-statistic.** τ = √n · mean / σ̂.
3. **A critical value that is safe under the worst case.** The critical value is chosen so that the rejection rate is at most 5% for every correlation between "none" and the worst case. For Gaussian data these rates are computed exactly, without simulation. q is chosen to give the shortest expected confidence interval.

**Outputs.** p-value, 95% CI for the mean, and the number of components q (3–7 at ℓ₀ = 5 mm; 3–9 across all three lengths).

## 2. How it is applied here

**Locations: Euclidean pial coordinates.** Each vertex's location is its pial x, y, z (mm), with both hemispheres together, so distance is the straight line between vertices.

This fits the main source of correlation we want to guard against: measurement noise. Voxel sampling and volume-to-surface upsampling, the BOLD point-spread and motion-correction interpolation all act in the 3-D volume. Vertices on opposite banks of a sulcus, or on either side of the midline, can share voxels and therefore noise, even though they are far apart along the surface. Straight-line distance treats them as close.

Distance measured along the surface would ignore that sharing. It would also be more permissive: straight-line distances are never longer, so the same worst case implies stronger correlation.

**Worst case: a correlation length ℓ₀, converted to avc.** `scpc-python` takes the worst case as `avc`, the average over all pairs of vertices of the worst-case correlation. For each ROI we therefore compute the avc implied by exp(−distance / ℓ₀) on that ROI's distances, using the package's own helpers (`get_avc` on `get_distmat` / `lvech`), and pass it to `scpc()`.

- **ℓ₀ = 5 mm** (main analysis) is about three voxels (1.7 mm), above the measured noise correlation length (2.3–3.5 mm; `noise_acf.md`).
- **ℓ₀ = 3.5 mm** (sensitivity) is the upper end of the measured noise correlation length.
- **ℓ₀ = 10 mm** is a conservative bound. In simulation (section 5), SCPC holds 5% at or below ℓ₀ and inflates gradually beyond it. A result significant at 10 mm is therefore robust to twice the assumed range.

**Why a length.** A correlation length is a physical claim about the measurement, which can be justified from the acquisition. It makes the same assumption in every ROI and subject: the avc passed to `scpc-python` is computed separately for each ROI, because it depends on the ROI's size, shape and vertex layout as well as on ℓ₀.

p-values are per subject × ROI and are not corrected for multiple comparisons; this is what the figures mark. Bonferroni across the ROIs of each subject × task is also saved (`p_bonf` / `p_bonf_*`). The group test (paired t-test across subjects per ROI) is FDR-corrected across ROIs.

The effect estimates (ROI means) are the same in every row; only the uncertainty changes.

## 3. How to run it

In the `artscot` environment (Python ≥ 3.11 with `scpc-python`; see the README):

```python
import numpy as np
from artscot_JOV.scpc_stats import load_pial_coords, load_shift_diff, scpc_mean_test
from artscot_JOV.load_saved_info import get_roi

xyz_all = load_pial_coords('sub-02')                    # pial x, y, z (mm), lh then rh
d, vx_mask = load_shift_diff('sub-02', 'AS1')          # d at every vertex; rsq > 0.1, ecc < 5
vx = np.where(vx_mask & get_roi('sub-02', 'v1custom'))[0]
res = scpc_mean_test(d[vx], xyz_all[vx], len0=5.0)     # worst-case correlation length (mm)
# res: mean, se, tau, pvalue, ci_lo, ci_hi, q, cv, avc (implied by len0), c0, method, len0_mm
```

All subjects × ROIs × tasks, at every length in `DEFAULT_LENGTHS` (5, 3.5 and 10 mm):

```
cd analysis/r0_reports
python spatial_scpc_euclidean.py          # -> prf_for_pub/spatial_scpc_euclidean/scpc_euclidean_results.csv, _bars.{png,svg,pdf}
python spatial_scpc_euclidean_simulate.py # -> prf_for_pub/spatial_scpc_euclidean/simulate/
```

## 4. How it is implemented

All SCPC calculations are done by `scpc-python`; `artscot_JOV/scpc_stats.py` only prepares the inputs.

| Step | Where | What it does |
| --- | --- | --- |
| Locations | `scpc_stats.load_pial_coords` | Pial vertex coordinates from `prf_for_pub/mesh_info.pkl`, lh then rh (the ROI-mask order). |
| d and threshold | `scpc_stats.load_shift_diff` | d = shift_mag(AS0 → ASx, Gauss) − shift_mag(AS0 → ASx, DN). Vertices are kept with rsq > 0.1 and ecc < 5 in all four fits (as `PAIRED_df`). |
| Worst case | `scpc_stats.avc_for_length` | avc = mean over vertex pairs of exp(−distance / ℓ₀), via `scpc.utils.spatial.get_avc`, `get_distmat` and `scpc.utils.matrix.lvech`. |
| Model | `scpc_stats.scpc_mean_test` | `statsmodels` OLS `d ~ 1`; the intercept is the ROI mean. |
| SCPC | `scpc.scpc(model, df, coords_euclidean=['x','y','z'], avc=<implied by ℓ₀>)` | Builds the principal components, critical value and p-value. It uses the exact method below 4,500 vertices, which covers every ROI here. The default conditional adjustment is identical to the unadjusted result for an intercept-only model. |

## 5. Validation (`spatial_scpc_euclidean_simulate.py`)

**Design.**

- **Geometries:** four real ROI geometries (sub-02 V1, sub-01 V4, sub-02 TO, sub-05 IPS), with the same coordinates and thresholds as the analysis.
- **Null fields:** random noise with a true mean of zero, in which two vertices a distance r apart are correlated by exp(−r / ℓ). This is the same shape SCPC assumes for its worst case. The true length ℓ was 2, 3.5, 5, 10 or 20 mm, with 500 datasets for each. 
- **Noise distributions:** Gaussian, and the real distribution of d (mean-removed; Gaussian copula), which is skewed and heavy-tailed.
- **Package calls:** the package setup is built once per geometry with `scpc.utils.spatial.set_oms_wfin` and each dataset uses `max_rp`. This matched full `scpc()` calls to within 2e-15 (`sim_summary.txt`).

**Size (false positives).** Results are from `sim_summary.txt` and `sim_fpr.csv` (`prf_for_pub/spatial_scpc_euclidean/simulate/`). When the true correlation was no stronger than the assumed worst case, the false-positive rate was 0.6–7.0% with normally distributed noise and 0–8.2% with noise shaped like the real d. Only one of those 72 conditions was significantly above 5% (real-d noise, sub-05 IPS, ℓ₀ = 10 mm, true length 10 mm: 8.2%). With this many conditions, about one is expected to cross that line by chance. When the true correlation is stronger than the worst case, the rate rises gradually. Rates by true correlation length, as ranges over the four ROIs (Gaussian noise):

| Worst case | 2 mm | 3.5 mm | 5 mm | 10 mm | 20 mm |
| --- | --- | --- | --- | --- | --- |
| ℓ₀ = 5 mm | 2% | 3% | 4–7% | 7–15% | 15–28% |
| ℓ₀ = 3.5 mm | 3% | 4–5% | 7–10% | 11–22% | 20–37% |
| ℓ₀ = 10 mm | 1% | 1–2% | 1% | 3–6% | 7–12% |

**Shape of d.** SCPC's guarantee is proven for normally distributed data, but the real d is skewed and has long tails. Giving the noise the real distribution of d changed false-positive rates by at most 3 percentage points when the true correlation was within the worst case (−3.0 to +2.6), so the guarantee also holds in practice for d as it is. Beyond the worst case the changes were larger, −9.6 to +4.2 points. The largest were decreases in V1 at true lengths of 10–20 mm (e.g. ℓ₀ = 5 mm, true length 20 mm: 28.2% → 18.6%). The largest increases were about 4 points, in TO and V4.

## 6. Assumptions and caveats

- **The worst case is an assumption, not an estimate.** Results should be read against it, so all three lengths are reported. ℓ₀ = 5 mm is tied to the acquisition (about three 1.7 mm voxels) and checked against the measured noise correlation length (section 2).
- **Correlation beyond ℓ₀ inflates the false-positive rate.** For example, a true 10 mm correlation gives 7–15% at ℓ₀ = 5 mm (section 5). Correlation that reaches across a whole ROI, such as eye-position or session effects, is not addressed by any within-subject test. It is handled by comparing across subjects.
- **Multiple comparisons.** The p-values are per subject × ROI × task. They are reported uncorrected (as in the figures) and Bonferroni-corrected across the ROIs of each subject × task.

## References

- Müller & Watson (2022). Spatial Correlation Robust Inference. *Econometrica* 90(6), 2901–2935. https://www.princeton.edu/~mwatson/papers/ECTA19465.pdf
- Müller & Watson (2023). Spatial correlation robust inference in linear regression and panel models. *JBES* 41(4).
- Becker, Boll & Voth (2026). `scpc-python`. https://github.com/spatial-spur/scpc-python
