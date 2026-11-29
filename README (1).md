# Physics or memorized geography? Attributing NeuralGCM's spatial-generalization failure

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abu2556/neuralgcm-geography-attribution/blob/main/notebooks/neuralgcm_invariance_v3.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24664111.svg)](https://doi.org/10.5281/zenodo.24664111)

**Author:** Md Abu Basir Mojumder · November 2026 · preliminary research

NeuralGCM, a hybrid physics–ML weather model, fails the planet-rotation and planet-mirroring tests of
Höver et al. (2026). This repository shows that the failure comes from **two learned parameter sets that
are fixed to Earth's real geography**: the learned orography correction, which is used by the encoder
and by the dynamical core, and the learned positional features, used by the encoder, decoder and physics.
If both are transformed together with the planet, NeuralGCM's rotated 10-day forecast matches its normal
forecast to within 1% of forecast error.

**Phase 2** (below) asks three follow-up questions:
1. **Where inside the model does the remaining mirror asymmetry sit?** In the decoder and the learned physics; the dynamical core is exactly symmetric.
2. **Does the attribution hold for another checkpoint?** Yes, for NeuralGCM 1.4° stochastic.
3. **How does a purely data-driven model behave?** GraphCast-small fails mildly and stays balanced.

It also adds a regime-conditioned balance study of Pangu-Weather and GraphCast with PhysMetrics.Weather.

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

## Phase 2 (November 2026)

All Phase 2 runs use the same transforms and metrics as above. Each is one initial date unless stated otherwise.

### Step 1: where the mirror asymmetry sits (NeuralGCM 2.8°, 2020-02-14, all learned geography transformed)
Each stage is tested for equivariance in **spectral state space**, using the exact transform `T_s`. Under the mirror, vorticity changes sign and every field gets the spherical-harmonic parity (−1)^(l+|m|).

| Probe | Rotation (control) | Mirror |
|---|---|---|
| Dynamical core alone (learned physics weights set to 0), one 1-h step | ≤ 3×10⁻⁵ | **≤ 2×10⁻⁵** |
| Full model, one 1-h step: residual ÷ tendency | ≤ 2×10⁻³ | 0.37–0.83 |
| Encoder: residual ÷ 24-h state change | ≤ 1.4×10⁻³ | 0.05–0.08 (clouds 0.19–0.24) |
| Decoder alone: Z500 error at t = 0 (m²/s²) | 0.05 | **192** (≈ 20 gpm) |

![Perfect-encoder forecasts](figures/phase2/fig_d8_perfect_encoder.png)

- **The dynamical core is exactly mirror-equivariant.** The asymmetry comes from the learned networks.
- **The encoder does not matter.** A forecast started from a perfectly mirrored state (no encoder error) has the same error as the full run at every lead: Z500 at 24 / 120 / 240 h is 203 / 346 / 765 vs 206 / 332 / 703 m²/s².
- **The decoder sets a constant output floor** of about 192 m²/s². It dominates the first day (3.7 × the 24-h forecast error).
- **The learned physics step makes the error grow,** to about one forecast error at 240 h. Its one-step mirror residual is 0.6–1.2 × the physics tendency itself.
- **Which inputs:** the encoder, decoder and physics all receive `LatitudeFeatures` and `RadiationFeatures` (model config). Rotation leaves these unchanged; the mirror flips sin φ.
- **Steep terrain is not the main source:** residual variance over terrain > 1500 m is only 1.4–1.9 × that terrain's area share.

![Lat × level structure of the one-step mirror residual](figures/phase2/fig_d8_mirror_step_residual_latlevel.png)

*Panels left to right: vorticity, divergence, temperature, specific humidity (the run's panel titles show the state indices 0, 1, 2). Top row: zonal RMS of the one-step mirror residual; bottom row: residual ÷ tendency.*

### Step 2a: second checkpoint (NeuralGCM 1.4° stochastic, 2020-02-14, 3 seeds)
**What this checkpoint has:** positional features in the encoder, decoder and physics, and one learned orography (dynamical core only).

**Metric:** generalization error ÷ *ensemble noise floor* (mean RMSE between normal-run members). A model that treats both worlds the same scores ≈ 1.

| Test | Arm | Z500 ratio 24 / 120 / 240 h | Median geostrophic excess (m/s) |
|---|---|---|---|
| Rotate | H | 9.4 / 5.1 / 4.7 | 7–8 |
| Rotate | + orography | 1.33 / 1.01 / 1.08 | 1.5 |
| Rotate | + orography + positional | **0.99 / 0.98 / 1.00** | ≈ 0 |
| Mirror | H | 10.0 / 5.3 / 4.8 | 9–10 |
| Mirror | + orography | 1.71 / 1.12 / 1.09 | 1.7–1.8 |
| Mirror | + orography + positional | **1.43 / 1.07 / 1.02** | 0.1 |

- **Same failure, same cause.** The orography alone removes ~90% of the excess.
- **Rotation reaches the noise floor** once both learned sets are transformed.
- **A mirror residual remains, mainly at early leads.** This is consistent with the decoder floor found in Step 1.

![1.4° stochastic attribution](figures/phase2/fig_d9_stochastic14.png)

### Step 2b: data-driven contrast (GraphCast-small 1°, 2022-01-01, test arm only)
**Why only the test arm:** GraphCast has no learned geographic arrays. Position enters only through fixed node features and the icosahedral mesh. Changing either would mean altering embeddings, which the protocol does not allow.

**The mesh is not symmetric:** the mesh (10,242 nodes) is not invariant under either transform; vertices land up to 0.68 mesh spacings from any existing vertex. Part of GraphCast's error is therefore discretisation.

| Lead | Rotate: Z500 ÷ forecast error | Mirror: Z500 ÷ forecast error |
|---|---|---|
| 6 h | 0.93 | 1.11 |
| 24 h | 1.18 | 2.27 |
| 120 h | 1.13 | 2.41 |
| 240 h | 0.96 | 1.19 |

- **GraphCast is not equivariant either:** about one forecast error after the first 6-h step.
- **But it fails about 10× more mildly than NeuralGCM:** 29 vs 2306 m²/s² at the first output.
- **It stays balanced:** geostrophic excess −0.02 to −0.19 m/s.
- **NeuralGCM's severe, unbalanced failure is specific to its learned geographic arrays.**

![GraphCast-small](figures/phase2/fig_d10_graphcast_small.png)

### Step 3: regime-conditioned balance with PhysMetrics.Weather (WeatherBench 2, 2020, 12 dates, native 0.25° grids)
**Method:**
- Regimes are defined from ERA5 at the valid time: cyclones (top 5% of 850-hPa cyclonic vorticity), baroclinic zones (top 10% of |∇T850|), heatwaves (land, 2-m temperature anomaly ≥ +5 K), and calm flow.
- PhysMetrics functions are called with `area × regime mask`.
- **Excess** = model − ERA5 on the same native grid. Geostrophic latitude cut-off 10°.

| Finding (Pangu-Weather and GraphCast, native grids) | Numbers at 5–10 d |
|---|---|
| Cyclones lose their curved, non-geostrophic flow: the forecast flow is *closer* to geostrophic than ERA5 | geostrophic excess −1.1 to −2.4 m/s |
| Fronts are smoothed most: baroclinic zones have the largest hydrostatic deficit | −35 to −61 m²/s² (2–5.6 × global) |
| The vertical temperature structure is most wrong in heat domes and storms | lapse-rate W1 at 10 d: heatwave 4–5 ×, cyclone 2.6–3.6 × global |

**Regridding changes the geostrophic answer.** The same GraphCast forecasts regridded to 1.5° (WeatherBench 2, conservative) look over-balanced in every regime. At 0.25° they show positive geostrophic excess at 10 d in baroclinic zones, heatwaves and calm flow. Hydrostatic and lapse-rate results barely change. Only native-grid numbers should be quoted.

![Regime balance at 5 d](figures/phase2/fig_d11_regime_balance_5d.png)

**Phase 2 summary:**
- **On ordinary weather,** these AI models are slightly *too smooth*; they lose structure in storms, fronts and heat domes.
- **Large *added* imbalance** appears only when NeuralGCM's learned geography is mismatched.
- **The remaining mirror asymmetry** is learned behaviour in NeuralGCM's decoder and physics network. It is not in its dynamical core.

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

**Phase 2 notebooks** (`notebooks/phase2/`; results in `results/phase2/`, figures in `figures/phase2/`):

| Notebook | Runtime | What it does |
|---|---|---|
| `phase2_step1_mirror_localization.ipynb` | T4 GPU, ~30 min | Step 1. The 240-h part is impractical on CPU |
| `phase2_step2a_stochastic_1p4.ipynb` | T4 GPU, ~7 min per run (~2.5 h) | Step 2a |
| `phase2_step2b_graphcast_small.ipynb` | T4 GPU, ~15 min, **separate runtime** | Step 2b. Uses the `weathernext` package (the renamed GraphCast repo) |
| `phase2_step3_regime_balance.ipynb` | CPU, ~1–2 h per model | Step 3. Streams WeatherBench 2 data |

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
- The main attribution uses 7 dates in one year (2020). Phase 2 steps 1, 2a and 2b each use one date.
- The 1.4° ensemble has 3 seeds, so its noise floor is uncertain by about ±20%.
- The mirror residual is learned, but two explanations are not separated: explicit latitude dependence (`LatitudeFeatures`) versus continents placed in hemispheres the model never trained on.
- GraphCast's error mixes learned behaviour with the mesh's own asymmetry.
- Regime thresholds are operational and have not been sensitivity-tested.
- Tropical balance (gradient wind, |lat| < 10°) is not evaluated.
- WeatherBench 2 has no NeuralGCM store, so NeuralGCM is missing from Step 3.
- **PhysMetrics CLI check:** the CLI's per-lead time series reproduces our 12-h values exactly (geostrophic 5.0366 m/s, hydrostatic 216.342 m²/s² for Pangu, 2020-01-15). Its summary row labelled "12 h" reports the end of its 12–24 h drift window instead. One small difference at 24 h remains unexplained (CLI 5.99 vs our 5.18 m/s); see the Step 3 notebook.
- The mirror-test geostrophic RMS spread (±25 m/s) comes from imbalance flares on 15 May and 15 Nov 2020; the median is stable (26 ± 1 m/s).
- Errors are measured against the model's own forecast: the test measures consistency, not skill.

## Data and licences
- **Code:** MIT ([LICENSE](LICENSE)).
- **ERA5:** read from ARCO-ERA5 on Google Cloud. Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
  - Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Q. J. R. Meteorol. Soc.* 146, 1999–2049. doi:10.1002/qj.3803
- **GraphCast-small weights:** CC BY-NC-SA 4.0, loaded at run time from `gs://dm_graphcast` and not redistributed here.
- **WeatherBench 2 forecasts and ERA5:** read at run time from `gs://weatherbench2`; see the WeatherBench 2 documentation for terms.
- **NeuralGCM checkpoints:** distributed by Google under CC BY-SA 4.0 ([checkpoints page](https://neuralgcm.readthedocs.io/en/stable/checkpoints.html)). They are loaded at run time and are not redistributed here.

## How to cite
Archived on Zenodo: [doi:10.5281/zenodo.24664111](https://doi.org/10.5281/zenodo.24664111). Use GitHub's **"Cite this repository"** button (from `CITATION.cff`), or:

> Mojumder, M. A. B. (2026). *Physics or memorized geography? Attributing NeuralGCM's spatial-generalization failure* (v0.2.1) [Code and results]. Zenodo. https://doi.org/10.5281/zenodo.24664111

## References
- Höver, M., Klöwer, M., Schroeder de Witt, C., Christensen, H. M. (2026). Spatial Generalization Tests for Machine Learning-based Weather Models to Assess Physical Consistency. arXiv:2607.20716.
- Kasteleyn, E. et al. (2026). PhysMetrics.Weather: An Evaluation Framework for Physical Consistency in ML Weather Models. arXiv:2606.10642.
- Kochkov, D. et al. Neural General Circulation Models for Weather and Climate. arXiv:2311.07222.
- Lam, R. et al. (2023). Learning skillful medium-range global weather forecasting. *Science* 382, 1416–1421.
- Bi, K. et al. (2023). Accurate medium-range global weather forecasting with 3D neural networks. *Nature* 619, 533–538.
- Rasp, S. et al. (2024). WeatherBench 2: A benchmark for the next generation of data-driven global weather models. *J. Adv. Model. Earth Syst.* 16, e2023MS004019.
- NeuralGCM GitHub issue #8, on the learned orography as a correction to the filtered orography: https://github.com/google-research/neuralgcm/issues/8
