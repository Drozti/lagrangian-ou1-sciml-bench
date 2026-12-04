# lagrangian-ou1-sciml-bench

Synthetic 2D double-gyre Lagrangian trajectory benchmark for inverse physical calibration, additive heteroscedastic velocity variance, continuous-time 1-timescale Ornstein-Uhlenbeck (`OU1`) stochastic rollouts, and leakage-free Penalized B-Spline residual discovery.

## Problem Formulation

Observed trajectories follow a time-dependent 2D Shadden double-gyre flow $\mathbf{u}_{\text{flow}}(x, y, t)$ coupled with a non-collinear wave Stokes drift $\mathbf{u}_{\text{stokes}}(x, y, t)$, two synthetic environmental scalar fields ($T$, $\Phi$), a smooth seasonal photoperiod driver $L$, and irregular sampling intervals $\Delta t_k \in \{1, 2, 3\}\,\text{days}$ (82.4% 1-day steps across 60 trajectories, 5,531 intervals).

1. **Background flow and Stokes decomposition** (`FlowDecompositionModel`):
   $$\mathbf{v}_{\text{act}} = \mathbf{v}_{\text{tot}} - \left(c_{vo}\,\mathbf{u}_{\text{flow}} + \alpha\,\mathbf{u}_{\text{stokes}}\right)$$
2. **Mechanistic inverse calibration** (`BaseModel`, `CalibrationEngine`, `CalibrationEngineWithLogLikelihood`):
   Contrasts a local-gradient suitability formulation $\mathbf{v} = v_m (1 - H_T H_\Phi)\,\nabla(H_T H_\Phi)/\|\nabla(H_T H_\Phi)\|$ evaluated on finite-grid noisy spatial gradients against a parsimonious direct scalar-response model (`ParsimoniousDirectModel`) calibrated with bounded `L-BFGS-B` and derivative-free `Powell` optimization under 5-fold `GroupKFold` by trajectory ID.
3. **Additive heteroscedastic variance** $\sigma_{\text{tot}}(X)$:
   Fitted by 2D Gaussian negative log-likelihood under 5-fold `GroupKFold`, separating behavioral/environmental log-variance (clipped to $[-6.0, 1.1]$) from Eulerian kinetic-energy and vorticity variance:
   $$\sigma_{\text{beh}}(X) = \exp\!\left(\operatorname{clip}\!\left(\beta_0 + w_\Phi \tilde{\Phi} + w_T \widetilde{(T - T_0)^2} + w_s \sin\!\left(\tfrac{2\pi\,\text{doy}}{365.25}\right), -6.0, 1.1\right)\right)$$
   $$\sigma_{\text{tot}}(X) = \sqrt{\sigma_{\text{beh}}(X)^2 + \left(c_{\text{curr}}\|\mathbf{u}_{\text{flow}}\|\right)^2 + \left(c_{\text{vort}}|\zeta|\right)^2}$$
4. **Continuous-time `OU1` stochastic simulator** (`stochastic_ou1.py`):
   Residual autocorrelation is estimated strictly on training trajectories using pairs satisfying $|\Delta t_{\text{days}} - k| < 0.5$. Ensemble paths ($M = 120$) propagate standardized latent state $(z_x, z_y)$ across irregular steps via:
   $$p_k = \hat{\phi}^{\Delta t_k / 86400}, \qquad z_k = p_k z_{k-1} + \sqrt{1 - p_k^2}\,\eta_k, \qquad \mathbf{v}_k = \hat{\mathbf{v}}_{\text{mean},k} + \sigma_{\text{tot}}(X_k)\,\mathbf{z}_k$$
   Setting $\phi = 0$ recovers the white-noise (`WN`) baseline.
5. **Leakage-free glass-box residual discovery** (`glassbox_sciml.py`):
   Fits $\hat{\mathbf{v}} = \mathbf{v}_{\text{prior}} + \Delta\mathbf{v}_{\text{ML}}(X_{\text{safe}})$ with nested 5-fold `GroupKFold` (outer prior + inner hyperparameter tuning), strictly excluding raw coordinates $(x, y)$ and raw background velocity components $(u_{\text{flow}}, v_{\text{flow}}, u_{\text{stokes}}, v_{\text{stokes}})$ to block spatial memorization. Compares Linear Ridge, Random Forest, and a second-difference Penalized B-Spline additive model (`PenalizedBSplineAdditive`).

## Reproducible Results (`--seed 42`)

All numbers below are recorded directly in [results/summary.json](results/summary.json) from `py -m lagrangian_ou1_sciml.cli --seed 42` on 60 trajectories (5,531 steps).

Flow decomposition on total velocities recovers `cvo = 0.7851` (true `0.88`), `alpha = 0.6599` (true `0.72`), total $R^2 = 0.6252$.

### 1. Mechanistic Baselines (5-Fold `GroupKFold`)

| Model | Optimizer | OOF $R^2_y$ | OOF 2D RMSE (m/s) | Meridional Dir. Acc. | 10-Day Pos. RMSE (km) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `NullModel` | `L-BFGS-B` | `-0.1364` | `0.1705` | `0.0%` | `151.5` |
| `LocalGradientHabitatModel` | `L-BFGS-B` | `-0.1351` | `0.1705` | `32.1%` | `151.4` |
| `LinearThermalModel` | `L-BFGS-B` | `+0.2708` | `0.1396` | `70.8%` | `110.5` |
| `ParsimoniousDirectModel` | `L-BFGS-B` | `+0.3155` | `0.1375` | `70.5%` | `107.2` |
| `ParsimoniousDirectModel` | `Powell` | `+0.3156` | `0.1375` | `70.5%` | `107.2` |

Under realistic coarse-grid gradient noise, `LocalGradientHabitatModel` collapses to near-zero speed (`v0 = 0.012`) during inverse calibration and matches the null baseline, whereas `ParsimoniousDirectModel` reduces 10-day integrated displacement RMSE from `151.5 km` to `107.2 km` under both gradient-based and derivative-free solvers.

### 2. Heteroscedastic Variance $\sigma(X)$ (5-Fold `GroupKFold`)

Baseline homoscedastic out-of-fold $\sigma_0 = 0.0972\,\text{m/s}$.

| Variance Specification | Held-Out $\Delta\text{NLL}$ Total | $\Delta\text{NLL}$ / Step | Per-Track $t$-test $p$ | Tracks Improved | $\sigma(X)$ 5th–95th (m/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Phi` | `+17.2` | `+0.00310` | `3.46e-01` | `61.7%` | `0.090–0.105` |
| `(T - t0)^2` | `+37.3` | `+0.00675` | `1.52e-01` | `50.0%` | `0.091–0.109` |
| `sin(doy)` | `+72.0` | `+0.01302` | `1.92e-02` | `61.7%` | `0.086–0.108` |
| `Behavioral (Phi + (T-t0)^2 + sin)` | `+141.2` | `+0.02554` | `3.99e-03` | `63.3%` | `0.080–0.115` |
| `Eulerian (curr_speed^2 + vort_mag^2)` | `+15.0` | `+0.00271` | `4.58e-01` | `50.0%` | `0.090–0.105` |
| `Additive Full (Behavioral + Eulerian)` | `+183.6` | `+0.03319` | `9.53e-04` | `65.0%` | `0.076–0.119` |

### 3. Held-Out `OU1` vs White-Noise Ensemble Rollouts ($M = 120$)

Training-fold lag-1 persistence across the 5 folds is $\hat{\phi} = 0.772 \pm 0.007$ (OOF per-trajectory lag-1 means: $0.693$ in $x$, $0.725$ in $y$).

| Horizon | Stochastic Model | 2D Energy Score (km) | Spread / RMSE | 90% Cone Coverage | Median Mean Drift (km) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `30d` | `White-Noise` ($\phi = 0$) | `159.1` | `0.35` | `25.0%` | `190.0` |
| `30d` | `OU1` ($\hat{\phi} = 0.772$) | `139.6` | `0.77` | `68.3%` | `200.2` |
| `60d` | `White-Noise` ($\phi = 0$) | `246.2` | `0.32` | `25.0%` | `269.6` |
| `60d` | `OU1` ($\hat{\phi} = 0.772$) | `214.9` | `0.74` | `68.3%` | `286.0` |

![OU1 persistence, heteroscedastic NLL, and 60-day ensemble cone diagnostics](docs/figures/ou1_diagnostics.png)

### 4. Nested 5-Fold `GroupKFold` Glass-Box Residual Discovery

Safe feature set (`SAFE_GLASSBOX_FEATURES`): `flow_stokes_cross`, `sin_doy`, `cos_doy`, `log_phi`, `T`, `curr_speed`, `vort_mag`, `stokes_speed`.

| Model | Held-Out Total $R^2$ (2D) | Held-Out Residual $R^2$ (2D) | Held-Out Residual RMSE (m/s) |
| :--- | :---: | :---: | :---: |
| `PhysicsPriorOnly` | `0.7498` | `0.0000` | `0.1384` |
| `HybridLinearRidge` | `0.8104` | `+0.2405` | `0.1206` |
| `HybridRandomForest` | `0.8299` | `+0.3144` | `0.1145` |
| `HybridPenalizedBSpline` | `0.8342` | `+0.3306` | `0.1131` |

Recovered 1D glass-box B-spline partial effects vs planted nonlinear truth (Pearson $r$ / curve RMSE):
- `vy_flow_stokes_cross`: `r = 0.997` (`0.0124 m/s`)
- `vy_sin_doy`: `r = 0.932` (`0.0080 m/s`)
- `vy_log_phi`: `r = 0.786` (`0.0165 m/s`)
- `vx_flow_stokes_cross`: `r = 0.998` (`0.0102 m/s`)
- `vx_cos_doy`: `r = 0.997` (`0.0046 m/s`)
- `vx_T`: `r = 0.921` (`0.0123 m/s`)

![Nested GroupKFold residual discovery and Penalized B-Spline curve recovery](docs/figures/glassbox_discovery.png)

## Limitations

- **Residual low-frequency bias in `OU1` rollouts**: In Section 3, `OU1` rolls out around the parametric physics prior without the discovered B-spline correction. The unmodeled smooth nonlinear terms induce slow multi-week correlation that inflates $\hat{\phi}$ (`0.772` vs planted `0.64`), creates a positive long-lag tail in panel (a) beyond $\hat{\phi}^k$, and leaves `Spread/RMSE` at `0.74–0.77` (`68.3%` coverage) instead of `~1.0` (`~90%`).
- **Two-stage flow confounding**: Estimating `(cvo, alpha)` prior to the active-velocity model partially absorbs spatially correlated active velocity into `cvo` (`0.785` vs `0.88`). Joint estimation reduces this bias when the active prior is well specified.
- **Additive glass-box assumption**: `PenalizedBSplineAdditive` captures univariate nonlinearities cleanly and avoids overfitting, but cannot represent higher-order pairwise interactions unless tensor-product spline terms are added explicitly.

## Usage

Requires Python `>=3.10` with `numpy`, `scipy`, `scikit-learn`, and `matplotlib`.

```bash
pip install -e .
python -m unittest discover -s tests -v
python -m lagrangian_ou1_sciml.cli --seed 42 --out-dir results --fig-dir docs/figures
```

On Windows PowerShell (with the `py` launcher):

```powershell
py -m pip install --no-deps --no-build-isolation -e .
py -m unittest discover -s tests -v
py -m lagrangian_ou1_sciml.cli --seed 42 --out-dir results --fig-dir docs/figures
```

## Repository Layout

```text
lagrangian-ou1-sciml-bench/
├── .github/workflows/ci.yml
├── docs/figures/
│   ├── ou1_diagnostics.png
│   └── glassbox_discovery.png
├── results/
│   └── summary.json
├── src/lagrangian_ou1_sciml/
│   ├── __init__.py
│   ├── synthetic_gyre.py
│   ├── models.py
│   ├── calibration.py
│   ├── stochastic_ou1.py
│   ├── glassbox_sciml.py
│   └── cli.py
├── tests/
│   └── test_lagrangian_ou1_sciml.py
├── pyproject.toml
├── LICENSE
└── README.md
```
