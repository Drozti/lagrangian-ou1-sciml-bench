"""Leakage-free Physics-Guided Glass-Box Residual Discovery via Penalized B-Splines.

Fits additive residual corrections v_hat = v_prior + delta_v_ml using strictly non-spatial
physical/environmental invariants (explicitly excluding raw (x, y) coordinates and raw
background flow components) under nested 5-fold GroupKFold by trajectory ID.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .calibration import CalibrationEngine, d2_loss
from .models import FlowDecompositionModel, ParsimoniousDirectModel, decompose_active_velocity
from .synthetic_gyre import TrajectoryDataset, planted_nonlinear_residual

SAFE_GLASSBOX_FEATURES: tuple[str, ...] = (
    "flow_stokes_cross",
    "sin_doy",
    "cos_doy",
    "log_phi",
    "T",
    "curr_speed",
    "vort_mag",
    "stokes_speed",
)

FORBIDDEN_SPATIAL_FEATURES: frozenset[str] = frozenset(
    {"x", "y", "x_next", "y_next", "u_flow", "v_flow", "u_stokes", "v_stokes"}
)


def extract_safe_feature_matrix(
    data: TrajectoryDataset, feature_names: tuple[str, ...] = SAFE_GLASSBOX_FEATURES
) -> np.ndarray:
    """Build feature matrix while enforcing strict exclusion of raw coordinates and raw flow."""
    forbidden_hit = set(feature_names).intersection(FORBIDDEN_SPATIAL_FEATURES)
    if forbidden_hit:
        raise ValueError(
            f"Spatial/background velocity leakage detected in features: {sorted(forbidden_hit)}"
        )
    return np.column_stack([np.asarray(data[col], dtype=float) for col in feature_names])


class PenalizedBSplineAdditive:
    """Glass-box Penalized B-Spline (P-spline) additive model with 2nd-order roughness penalty.

    Models y(X) = beta_0 + sum_{j=1}^p B_j(x_j) @ w_j where each feature j has its own cubic
    B-spline basis B_j and second-difference smoothness penalty lambda * ||D_2 w_j||_2^2.
    """

    def __init__(self, n_knots: int = 8, lam: float = 20.0, ridge_eps: float = 1e-4) -> None:
        self.n_knots = int(n_knots)
        self.lam = float(lam)
        self.ridge_eps = float(ridge_eps)
        self.transformers_: list[SplineTransformer] = []
        self.slices_: list[slice] = []
        self.intercept_: float = 0.0
        self.coef_: np.ndarray = np.empty(0, dtype=float)
        self.feature_means_: list[float] = []

    def _build_basis(self, x: np.ndarray, fit: bool) -> np.ndarray:
        n_samples, n_features = x.shape
        blocks: list[np.ndarray] = []
        if fit:
            self.transformers_ = []
            self.slices_ = []
        offset = 0
        for j in range(n_features):
            col = x[:, j : j + 1]
            if fit:
                st = SplineTransformer(
                    n_knots=self.n_knots,
                    degree=3,
                    knots="quantile",
                    include_bias=False,
                    extrapolation="linear",
                )
                b_j = st.fit_transform(col)
                self.transformers_.append(st)
                self.slices_.append(slice(offset, offset + b_j.shape[1]))
            else:
                b_j = self.transformers_[j].transform(col)
            blocks.append(b_j)
            offset += b_j.shape[1]
        return np.hstack(blocks)

    def fit(self, x: np.ndarray, y: np.ndarray) -> PenalizedBSplineAdditive:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        basis = self._build_basis(x, fit=True)
        n_basis = basis.shape[1]

        # Build block-diagonal second-order difference penalty D_2^T D_2
        penalty = np.zeros((n_basis, n_basis), dtype=float)
        for sl in self.slices_:
            k = sl.stop - sl.start
            if k >= 3:
                d2 = np.diff(np.eye(k), n=2, axis=0)
                penalty[sl, sl] = self.lam * (d2.T @ d2) + self.ridge_eps * np.eye(k)
            else:
                penalty[sl, sl] = (self.lam + self.ridge_eps) * np.eye(k)

        # Augment with unpenalized intercept column
        design = np.column_stack([np.ones(len(y), dtype=float), basis])
        full_penalty = np.zeros((n_basis + 1, n_basis + 1), dtype=float)
        full_penalty[1:, 1:] = penalty

        lhs = design.T @ design + full_penalty
        rhs = design.T @ y
        theta = np.linalg.solve(lhs, rhs)
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]

        # Record per-feature mean contributions on training set for centered partial dependence
        self.feature_means_ = [
            float(np.mean(basis[:, sl] @ self.coef_[sl])) for sl in self.slices_
        ]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        basis = self._build_basis(x, fit=False)
        return self.intercept_ + basis @ self.coef_

    def partial_effect(self, feature_idx: int, grid_values: np.ndarray) -> np.ndarray:
        """Return centered 1D glass-box partial effect f_j(grid) for feature j."""
        g = np.asarray(grid_values, dtype=float).reshape(-1, 1)
        b_j = self.transformers_[feature_idx].transform(g)
        sl = self.slices_[feature_idx]
        raw = b_j @ self.coef_[sl]
        return raw - self.feature_means_[feature_idx]


def _tune_ridge_inner(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 50.0, 200.0),
) -> tuple[StandardScaler, Ridge, float]:
    gkf = GroupKFold(n_splits=4)
    best_alpha = alphas[0]
    best_mse = float("inf")
    for alpha in alphas:
        mses: list[float] = []
        for itr, iva in gkf.split(x_tr, y_tr, groups=groups_tr):
            sc = StandardScaler().fit(x_tr[itr])
            reg = Ridge(alpha=alpha).fit(sc.transform(x_tr[itr]), y_tr[itr])
            pred = reg.predict(sc.transform(x_tr[iva]))
            mses.append(float(np.mean((y_tr[iva] - pred) ** 2)))
        mean_mse = float(np.mean(mses))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_alpha = alpha

    scaler = StandardScaler().fit(x_tr)
    model = Ridge(alpha=best_alpha).fit(scaler.transform(x_tr), y_tr)
    return scaler, model, best_alpha


def _tune_rf_inner(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    seed: int,
    grid: tuple[tuple[int, int], ...] = ((4, 20), (6, 12), (9, 6)),
) -> tuple[RandomForestRegressor, tuple[int, int]]:
    gkf = GroupKFold(n_splits=3)
    best_cfg = grid[0]
    best_mse = float("inf")
    for depth, min_leaf in grid:
        mses: list[float] = []
        for itr, iva in gkf.split(x_tr, y_tr, groups=groups_tr):
            rf = RandomForestRegressor(
                n_estimators=30,
                max_depth=depth,
                min_samples_leaf=min_leaf,
                max_features=0.7,
                random_state=seed,
                n_jobs=-1,
            ).fit(x_tr[itr], y_tr[itr])
            pred = rf.predict(x_tr[iva])
            mses.append(float(np.mean((y_tr[iva] - pred) ** 2)))
        mean_mse = float(np.mean(mses))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_cfg = (depth, min_leaf)

    rf_final = RandomForestRegressor(
        n_estimators=60,
        max_depth=best_cfg[0],
        min_samples_leaf=best_cfg[1],
        max_features=0.7,
        random_state=seed,
        n_jobs=-1,
    ).fit(x_tr, y_tr)
    return rf_final, best_cfg


def _tune_bspline_inner(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    grid: tuple[tuple[int, float], ...] = (
        (6, 2.0),
        (8, 10.0),
        (8, 40.0),
        (10, 120.0),
        (10, 350.0),
    ),
) -> tuple[PenalizedBSplineAdditive, tuple[int, float]]:
    gkf = GroupKFold(n_splits=4)
    best_cfg = grid[0]
    best_mse = float("inf")
    for n_knots, lam in grid:
        mses: list[float] = []
        for itr, iva in gkf.split(x_tr, y_tr, groups=groups_tr):
            mdl = PenalizedBSplineAdditive(n_knots=n_knots, lam=lam).fit(x_tr[itr], y_tr[itr])
            pred = mdl.predict(x_tr[iva])
            mses.append(float(np.mean((y_tr[iva] - pred) ** 2)))
        mean_mse = float(np.mean(mses))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_cfg = (n_knots, lam)

    final_mdl = PenalizedBSplineAdditive(n_knots=best_cfg[0], lam=best_cfg[1]).fit(x_tr, y_tr)
    return final_mdl, best_cfg


def run_glassbox_discovery_benchmark(
    data: TrajectoryDataset,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Nested 5-fold GroupKFold glass-box residual discovery: Penalized B-Spline vs Ridge & RF.

    Fits flow decomposition and parsimonious physics prior strictly inside each outer training
    fold to guarantee zero leakage, then learns residual correction delta_v_ml on
    SAFE_GLASSBOX_FEATURES (zero raw coordinates, zero raw background velocities).
    """
    x_safe = extract_safe_feature_matrix(data, SAFE_GLASSBOX_FEATURES)
    y_tot = np.column_stack([data["vx_tot"], data["vy_tot"]])
    groups = data["traj_id"]
    n_rows = len(data)

    oof_prior = np.zeros_like(y_tot)
    oof_ridge = np.zeros_like(y_tot)
    oof_rf = np.zeros_like(y_tot)
    oof_bspline = np.zeros_like(y_tot)
    oof_res_true = np.zeros_like(y_tot)

    init_flow = {"cvo": [1.0, (-2.0, 2.0)], "alpha": [0.2, (-2.0, 2.0)]}
    init_kin = {
        "v0": [0.5, (0.01, 2.0)],
        "t0": [15.0, (10.0, 22.0)],
        "b0": [0.5, (0.0, 1.0)],
        "u0": [0.02, (-1.0, 1.0)],
    }

    gkf_outer = GroupKFold(n_splits=n_splits)
    for fold_idx, (tr_idx, te_idx) in enumerate(gkf_outer.split(x_safe, groups=groups)):
        tr_raw = data.subset(tr_idx)
        te_raw = data.subset(te_idx)

        # Step 1: fit flow + Stokes decomposition strictly on outer training fold
        flow_mdl = FlowDecompositionModel("flow_outer")
        _, p_flow, _ = CalibrationEngine(flow_mdl, loss=d2_loss).fit(
            tr_raw, ("vx_tot", "vy_tot"), init_flow
        )
        tr_dec = decompose_active_velocity(tr_raw, p_flow["cvo"], p_flow["alpha"])
        te_dec = decompose_active_velocity(te_raw, p_flow["cvo"], p_flow["alpha"])

        # Step 2: fit parsimonious mechanistic prior strictly on outer training fold
        kin_mdl = ParsimoniousDirectModel("kin_outer")
        _, p_kin, _ = CalibrationEngine(kin_mdl, loss=d2_loss).fit(
            tr_dec, ("vx_act", "vy_act"), init_kin
        )

        v_prior_tr = flow_mdl.predict(tr_raw, p_flow) + kin_mdl.predict(tr_dec, p_kin)
        v_prior_te = flow_mdl.predict(te_raw, p_flow) + kin_mdl.predict(te_dec, p_kin)
        oof_prior[te_idx] = v_prior_te

        res_tr = y_tot[tr_idx] - v_prior_tr
        res_te = y_tot[te_idx] - v_prior_te
        oof_res_true[te_idx] = res_te

        x_tr, x_te = x_safe[tr_idx], x_safe[te_idx]
        g_tr = groups[tr_idx]

        # Fit separate 1D residual models for vx (dim 0) and vy (dim 1) with inner GroupKFold
        delta_ridge = np.empty_like(res_te)
        delta_rf = np.empty_like(res_te)
        delta_bs = np.empty_like(res_te)

        for dim in (0, 1):
            sc, r_mdl, _ = _tune_ridge_inner(x_tr, res_tr[:, dim], g_tr)
            delta_ridge[:, dim] = r_mdl.predict(sc.transform(x_te))

            rf_mdl, _ = _tune_rf_inner(x_tr, res_tr[:, dim], g_tr, seed=seed + 10 * fold_idx + dim)
            delta_rf[:, dim] = rf_mdl.predict(x_te)

            bs_mdl, _ = _tune_bspline_inner(x_tr, res_tr[:, dim], g_tr)
            delta_bs[:, dim] = bs_mdl.predict(x_te)

        oof_ridge[te_idx] = v_prior_te + delta_ridge
        oof_rf[te_idx] = v_prior_te + delta_rf
        oof_bspline[te_idx] = v_prior_te + delta_bs

    # Summarize held-out metrics on total velocity and on the residual target
    def _eval_pred(v_hat: np.ndarray) -> dict[str, float]:
        delta_hat = v_hat - oof_prior
        return {
            "total_r2_2d": float(r2_score(y_tot, v_hat)),
            "total_rmse_2d_mps": float(np.sqrt(d2_loss(v_hat, y_tot))),
            "residual_r2_2d": float(r2_score(oof_res_true, delta_hat)),
            "residual_r2_vx": float(r2_score(oof_res_true[:, 0], delta_hat[:, 0])),
            "residual_r2_vy": float(r2_score(oof_res_true[:, 1], delta_hat[:, 1])),
            "residual_rmse_2d_mps": float(np.sqrt(d2_loss(delta_hat, oof_res_true))),
        }

    models_summary = {
        "PhysicsPriorOnly": _eval_pred(oof_prior),
        "HybridLinearRidge": _eval_pred(oof_ridge),
        "HybridRandomForest": _eval_pred(oof_rf),
        "HybridPenalizedBSpline": _eval_pred(oof_bspline),
    }

    # Fit full-data glass-box B-spline models to extract smooth 1D partial-dependence curves
    # and quantify exact planted-signal recovery
    flow_full = FlowDecompositionModel("flow_full")
    _, p_flow_full, _ = CalibrationEngine(flow_full, loss=d2_loss).fit(
        data, ("vx_tot", "vy_tot"), init_flow
    )
    dec_full = decompose_active_velocity(data, p_flow_full["cvo"], p_flow_full["alpha"])
    kin_full = ParsimoniousDirectModel("kin_full")
    _, p_kin_full, _ = CalibrationEngine(kin_full, loss=d2_loss).fit(
        dec_full, ("vx_act", "vy_act"), init_kin
    )
    res_full = y_tot - (flow_full.predict(data, p_flow_full) + kin_full.predict(dec_full, p_kin_full))

    bs_vx, cfg_vx = _tune_bspline_inner(x_safe, res_full[:, 0], groups)
    bs_vy, cfg_vy = _tune_bspline_inner(x_safe, res_full[:, 1], groups)

    # Evaluate partial effects on 120-point grids across the 2nd-98th empirical quantiles
    curves: dict[str, dict[str, Any]] = {}
    zeros_grid = np.zeros(120, dtype=float)
    curve_specs = [
        ("vy_flow_stokes_cross", bs_vy, "flow_stokes_cross", "fy_cross"),
        ("vy_sin_doy", bs_vy, "sin_doy", "fy_sin_doy"),
        ("vy_log_phi", bs_vy, "log_phi", "fy_log_phi"),
        ("vx_flow_stokes_cross", bs_vx, "flow_stokes_cross", "fx_cross"),
        ("vx_cos_doy", bs_vx, "cos_doy", "fx_cos_doy"),
        ("vx_T", bs_vx, "T", "fx_temp"),
    ]
    for key, mdl, feat_name, truth_key in curve_specs:
        f_idx = SAFE_GLASSBOX_FEATURES.index(feat_name)
        q_lo, q_hi = np.quantile(x_safe[:, f_idx], [0.02, 0.98])
        grid = np.linspace(q_lo, q_hi, 120)
        est = mdl.partial_effect(f_idx, grid)

        kwargs = {
            "flow_stokes_cross": grid if feat_name == "flow_stokes_cross" else zeros_grid,
            "sin_doy": grid if feat_name == "sin_doy" else zeros_grid,
            "cos_doy": grid if feat_name == "cos_doy" else zeros_grid,
            "log_phi": grid if feat_name == "log_phi" else zeros_grid,
            "temp_field": grid if feat_name == "T" else np.full(120, 15.5),
        }
        truth_raw = planted_nonlinear_residual(**kwargs)[truth_key]
        truth_centered = truth_raw - float(np.mean(truth_raw))
        est_centered = est - float(np.mean(est))
        corr = float(np.corrcoef(truth_centered, est_centered)[0, 1])
        rmse_curve = float(np.sqrt(np.mean((est_centered - truth_centered) ** 2)))
        curves[key] = {
            "feature": feat_name,
            "grid": grid,
            "truth": truth_centered,
            "estimated": est_centered,
            "pearson_r": corr,
            "curve_rmse_mps": rmse_curve,
        }

    return {
        "n_obs": n_rows,
        "features": list(SAFE_GLASSBOX_FEATURES),
        "models": models_summary,
        "bspline_selected_cfg": {
            "vx": {"n_knots": cfg_vx[0], "lam": cfg_vx[1]},
            "vy": {"n_knots": cfg_vy[0], "lam": cfg_vy[1]},
        },
        "recovery_curves": curves,
    }
