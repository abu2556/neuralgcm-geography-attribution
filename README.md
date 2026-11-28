# Physics or memorized geography? Attributing NeuralGCM's spatial-generalization failure

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abu2556/neuralgcm-geography-attribution/blob/main/notebooks/neuralgcm_invariance_v3.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** Md Abu basir Mojumder · November 2026 · preliminary research

NeuralGCM, a hybrid physics–ML weather model, fails the planet-rotation and planet-mirroring tests of
Höver et al. (2026). This repository shows that the failure comes from **two learned parameter sets that
are fixed to Earth's real geography**: the learned orography correction, which is used by the encoder
and by the dynamical core, and the learned positional features, used by the encoder, decoder and physics.
If both are transformed together with the planet, NeuralGCM's rotated 10-day forecast matches its normal
forecast to within 1% of forecast error.

## Key result (NeuralGCM 2.8° deterministic, 240 h, mean over 7 initial dates in 2020)

| Test | Arm | Z500 gen. error ÷ forecast error | T850 gen. error ÷ forecast error | Excess \|V − Vg\| median (m/s) |
|---|---|---|---|---|
| Rotate 180° | H (Höver test) | 10.8 | 1.51 | 21.3 |
| Rotate 180° | H + learned orography | 1.58 | 1.12 | 7.7 |
| Rotate 180° | H + learned orography + positional features | **0.010** | **0.012** | **0.0** |
| Mirror N–S | H (Höver test) | 11.6 | 1.64 | 26.1 |
| Mirror N–S | H + learned orography | 1.67 | 1.17 | 8.9 |
| Mirror N–S | H + learned orography + positional features | 0.97 | 0.93 | 0.8 |

- **Generalization error:** RMSE between the reverted transformed forecast and the normal forecast, area-weighted, with below-ground points masked. It is divided by the normal forecast's error against ERA5 (Z500 781 m²/s², T850 3.38 K).
- **Excess |V − Vg|:** the geostrophic wind error at 500 hPa, for |lat| > 20°, relative to the normal forecast.

**Findings**
1. **Rotation:** transforming both learned parameter sets removes 99.9% of the error. The rest of the model is rotation-equivariant.
2. **The learned orography correction dominates:** transforming it alone removes 85% of the 240 h Z500 error and about two thirds of the geostrophic imbalance.
3. **Mirroring:** an error of about one forecast error remains even with both sets transformed. Shifting the season by 181–185 days does not change it, so it comes from the learned networks. That forecast is wrong but balanced.
4. **Mismatched geography:** the forecast is wrong *and* unbalanced. The imbalance stays near its t = 0 level for 10 days.
   - In 4 of 14 Höver-test runs it flares to 1.4–2.9× that level for 1–3 days.
   - No flare occurs once the learned orography is transformed (0 of 28 runs).

![Attribution at 240 h](figures/fig_attribution_robustness.png)
![Error and imbalance vs lead time](figures/fig_leadtime.png)
![Where the residual and the imbalance sit](figures/fig_checks_maps.png)

**Where the geography is hidden.** At t = 0 the error appears on each real mountain range and on its transformed "ghost" copy (first figure, 2020-02-14). The learned orography corrections that cause most of it sit on the same high terrain, in both the encoder and the dynamical core (second figure).

![Ghost continents at t = 0](figures/fig_ghost_t0.png)
![Learned orography corrections](figures/fig_learned_orography.png)

## Reproduce

Open `notebooks/neuralgcm_invariance_v3.ipynb` in Google Colab with a GPU runtime (a T4 is enough), then choose *Run all*.

- Every forecast is cached to Google Drive (`MyDrive/ngcm_invariance/`), so if the runtime resets, run the notebook again from the top.
- A first full run takes about 2 hours, mostly D6. Each 10-day forecast takes about 95 s on a T4.
- All data is read anonymously from public buckets. No Google Cloud project or billing is needed:
  - the NeuralGCM checkpoint `gs://neuralgcm/models/v1/deterministic_2_8_deg.pkl`;
  - ARCO-ERA5 `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`.

| Notebook section | What it does |
|---|---|
| G1–G5 | Gate tests: the model runs, static fields are found and used, transforms are exact, init time drives insolation |
| D1 | Maps of the t = 0 error ("ghost continents") |
| D3 | Chaos control. Not used in the conclusions: re-encoding a decoded state is unstable at t = 0 |
| D4 | Attribution arms for one date |
| D5 | Maps of the learned orography, season-shift sweep, geostrophic imbalance per arm |
| D6 | Robustness across 7 initial dates. Writes `robustness_by_date.csv`, `robustness_summary.csv` and `fig_attribution_robustness.png` |
| D7 | Robust balance statistics, outlier date, residual maps. Writes `geostrophic_robust_by_date.csv` and `fig_checks_maps.png` |

`results/` holds the CSVs from these runs. `figures/` holds the PNGs.
- `fig_leadtime.png` is redrawn from `results/robustness_by_date.csv` by `scripts/make_leadtime.py`.
- `fig_ghost_t0.png` comes from notebook section D1, and `fig_learned_orography.png` from D5.

## Method notes
- **Transforms are applied on the model grid**, where they are exact (a double transform returns the input exactly). They cover the atmosphere, SST, sea ice, surface geopotential and land–sea mask.
  - Rotation: shift the init time by −12 h.
  - Mirroring: v → −v and shift the init time by +183 days.
- **Test arm vs attribution arms:** the Höver test arm leaves all learned parameters untouched. The attribution arms also transform learned parameters; they are diagnostics, not a weaker version of the test.
  - The learned orography is stored as spectral coefficients. It is transformed with the sign rule (−1)^m for rotation and (−1)^(l+m) for mirroring.
  - That rule is validated against the real orography before use.
- **Coordinates:** ERA5 regridded to the model grid and NeuralGCM output differ in latitude labels by float round-off. Both are snapped to one set of coordinates.

## Limitations
- Only one configuration was tested (2.8° deterministic), on 7 dates in a single year (2020).
- The mirror-test geostrophic RMS spread (±25 m/s) comes from imbalance flares on 15 May and 15 Nov 2020; the median is stable (26 ± 1 m/s).
- Errors are measured against the model's own forecast: the test measures consistency, not skill.

## Data and licences
- **Code:** MIT ([LICENSE](LICENSE)).
- **ERA5:** read from ARCO-ERA5 on Google Cloud. Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
  - Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Q. J. R. Meteorol. Soc.* 146, 1999–2049. doi:10.1002/qj.3803
- **NeuralGCM checkpoints:** distributed by Google under CC BY-SA 4.0 ([checkpoints page](https://neuralgcm.readthedocs.io/en/stable/checkpoints.html)). They are loaded at run time and are not redistributed here.

## How to cite
Use GitHub's **"Cite this repository"** button (from `CITATION.cff`), or:

> Mojumder, M. A. B. (2026). *Physics or memorized geography? Attributing NeuralGCM's spatial-generalization failure* (v0.1.0) [Code and results]. https://github.com/abu2556/neuralgcm-geography-attribution

## References
- Höver, M., Klöwer, M., Schroeder de Witt, C., Christensen, H. M. (2026). Spatial Generalization Tests for Machine Learning-based Weather Models to Assess Physical Consistency. arXiv:2607.20716.
- Kasteleyn, E. et al. (2026). PhysMetrics.Weather: An Evaluation Framework for Physical Consistency in ML Weather Models. arXiv:2606.10642.
- Kochkov, D. et al. Neural General Circulation Models for Weather and Climate. arXiv:2311.07222.
- NeuralGCM GitHub issue #8, on the learned orography as a correction to the filtered orography: https://github.com/google-research/neuralgcm/issues/8
