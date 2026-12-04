"""Inverse calibration engines, loss functions, and heteroscedastic variance cross-validation.

Implements bounded L-BFGS-B and optional derivative-free optimization (Powell / Nelder-Mead)
for BaseModel subclasses, plus two-stage Gaussian negative log-likelihood heteroscedastic
variance calibration under strict GroupKFold by trajectory ID.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import stats
from scipy.optimize import OptimizeResult, minimize
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from .models import (
    BaseModel,
    LinearThermalModel,
    LocalGradientHabitatModel,
    NullModel,
    ParsimoniousDirectModel,
    softmax,
)
from .synthetic_gyre import TrajectoryDataset

LOG_SIGMA_MIN = -6.0
LOG_SIGMA_MAX = 1.1

DEFAULT_LBFGS_OPTIONS: dict[str, Any] = {
    "ftol": 1e-10,
    "gtol": 1e-7,
    "maxiter": 400,
}


def _prepare_target(data: TrajectoryDataset, output_var: str | tuple[str, str]) -> np.ndarray:
    if isinstance(output_var, (tuple, list)):
        return np.column_stack([data[col] for col in output_var]).astype(float)
    return np.asarray(data[output_var], dtype=float)


def _format_prediction(y_pred: Any, n_rows: int, target_ndim: int) -> np.ndarray:
    arr = np.asarray(y_pred, dtype=float)
    if arr.ndim == 0:
        if target_ndim == 2:
            return np.full((n_rows, 2), float(arr), dtype=float)
        return np.full(n_rows, float(arr), dtype=float)
    if arr.ndim == 1 and target_ndim == 2:
        return np.column_stack([arr, np.zeros_like(arr)])
    return arr


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def mse_loss(v_pred: np.ndarray, v_true: np.ndarray, data: TrajectoryDataset | None = None) -> float:
    """Mean squared velocity error."""
    vp = np.asarray(v_pred, dtype=float)
    vt = np.asarray(v_true, dtype=float)
    return float(np.mean((vp - vt) ** 2))


def d2_loss(v_pred: np.ndarray, v_true: np.ndarray, data: TrajectoryDataset | None = None) -> float:
    """Mean squared 2D Euclidean velocity error ||v_pred - v_true||_2^2."""
    vp = np.asarray(v_pred, dtype=float)
    vt = np.asarray(v_true, dtype=float)
    return float(np.mean((vp[:, 0] - vt[:, 0]) ** 2 + (vp[:, 1] - vt[:, 1]) ** 2))


def bivariate_loss(
    v_pred: np.ndarray,
    v_true: np.ndarray,
    data: TrajectoryDataset | None = None,
    lam: float = 0.05,
) -> float:
    """2D velocity MSE plus cosine angular penalty lam * (1 - cos_sim)."""
    vp = np.asarray(v_pred, dtype=float)
    vt = np.asarray(v_true, dtype=float)
    if vp.ndim == 1:
        vp = vp[:, None]
    if vt.ndim == 1:
        vt = vt[:, None]

    diff_sq = np.sum((vp - vt) ** 2, axis=1)
    norm_p = np.sqrt(np.sum(vp ** 2, axis=1))
    norm_t = np.sqrt(np.sum(vt ** 2, axis=1))
    denom = norm_p * norm_t

    cos_sim = np.zeros_like(denom)
    valid = denom > 0.0
    cos_sim[valid] = np.clip(np.sum(vp[valid] * vt[valid], axis=1) / denom[valid], -1.0, 1.0)
    both_zero = (norm_p == 0.0) & (norm_t == 0.0)
    ang_diff = np.where(valid, 1.0 - cos_sim, np.where(both_zero, 0.0, 1.0))
    return float(np.mean(diff_sq + lam * ang_diff))


def multistep_position_loss(
    v_pred: np.ndarray,
    v_true: np.ndarray,
    data: TrajectoryDataset,
    ndays: int = 10,
) -> float:
    """Multi-step integrated 2D displacement squared error (km^2) over ndays-step windows."""
    vp = np.asarray(v_pred, dtype=float)
    vt = np.asarray(v_true, dtype=float)
    dt_s = data["dt_s"]
    traj_ids = data["traj_id"]

    # Active-velocity displacement error integrates identically to total displacement error
    # when background velocity is identical for predicted and observed tracks.
    err_dx_km = (vp[:, 0] - vt[:, 0]) * dt_s / 1000.0
    err_dy_km = (vp[:, 1] - vt[:, 1]) * dt_s / 1000.0

    sq_errors: list[np.ndarray] = []
    for tid in np.unique(traj_ids):
        mask = traj_ids == tid
        dx = err_dx_km[mask]
        dy = err_dy_km[mask]
        if len(dx) < ndays:
            continue
        csum_x = np.concatenate([[0.0], np.cumsum(dx)])
        csum_y = np.concatenate([[0.0], np.cumsum(dy)])
        win_x = csum_x[ndays:] - csum_x[:-ndays]
        win_y = csum_y[ndays:] - csum_y[:-ndays]
        sq_errors.append(win_x ** 2 + win_y ** 2)

    if not sq_errors:
        return float(np.mean(err_dx_km ** 2 + err_dy_km ** 2))
    return float(np.mean(np.concatenate(sq_errors)))


# ---------------------------------------------------------------------------
# Heteroscedastic Gaussian negative log-likelihood functions
# ---------------------------------------------------------------------------

def gaussian_nll_2d(residuals: np.ndarray, var_total: np.ndarray | float) -> np.ndarray:
    """Per-observation 2D isotropic Gaussian negative log-likelihood (up to additive constant).

    For r = (rx, ry) ~ N(0, var * I_2):
        -log p(r) = const + log(var) + 0.5 * (rx^2 + ry^2) / var
    """
    r = np.asarray(residuals, dtype=float)
    if r.ndim == 2:
        r2 = np.sum(r ** 2, axis=1)
        v = np.broadcast_to(np.asarray(var_total, dtype=float), r2.shape)
        return np.log(v) + 0.5 * r2 / v
    r2 = r ** 2
    v = np.broadcast_to(np.asarray(var_total, dtype=float), r2.shape)
    return 0.5 * (np.log(v) + r2 / v)


def _sum_nll(residuals: np.ndarray, var_total: np.ndarray | float) -> float:
    nll = gaussian_nll_2d(residuals, var_total)
    valid = np.isfinite(nll)
    return float(np.sum(nll[valid]))


def simple_log_likelihood(
    data: TrajectoryDataset,
    params: dict[str, float],
    residuals: np.ndarray,
    var_eulerian: np.ndarray | float = 0.0,
) -> float:
    """Homoscedastic baseline Gaussian NLL (optionally adding Eulerian variance)."""
    log_sig = np.clip(float(params["log_sigma"]), LOG_SIGMA_MIN, LOG_SIGMA_MAX)
    var_total = np.exp(2.0 * log_sig) + var_eulerian
    return _sum_nll(residuals, var_total)


def eulerian_variance_log_likelihood(
    data: TrajectoryDataset,
    params: dict[str, float],
    residuals: np.ndarray,
) -> float:
    """Eulerian kinetic energy (curr_speed^2) + vorticity (vort_mag^2) variance NLL."""
    log_sig0 = np.clip(float(params["log_sigma"]), LOG_SIGMA_MIN, LOG_SIGMA_MAX)
    g_curr = float(params["gamma_curr"])
    g_vort = float(params.get("gamma_vort", 0.0))
    var_total = (
        np.exp(2.0 * log_sig0)
        + (g_curr * data["curr_speed"]) ** 2
        + (g_vort * data["vort_mag"]) ** 2
    )
    return _sum_nll(residuals, var_total)


def heteroscedastic_log_likelihood(
    data: TrajectoryDataset,
    params: dict[str, float],
    residuals: np.ndarray,
    var_eulerian: np.ndarray | float = 0.0,
) -> float:
    """Additive heteroscedastic Gaussian NLL separating behavioral and Eulerian variance.

    Behavioral/environmental log_sigma(X) uses normalized Phi, (T - t0)^2, and
    sin(2*pi*doy/365.25), clipped strictly to [-6.0, 1.1].
    """
    t0 = float(params.get("t0", 15.5))
    phi_norm = np.log1p(np.maximum(data["Phi"], 0.0))
    phi_scale = float(np.max(phi_norm)) or 1.0
    dt2 = (data["T"] - t0) ** 2
    dt2_scale = float(np.max(dt2)) or 1.0

    log_sigma = (
        float(params["log_sigma"])
        + float(params.get("gamma_phi", 0.0)) * (phi_norm / phi_scale)
        + float(params.get("gamma_t", 0.0)) * (dt2 / dt2_scale)
        + float(params.get("gamma_s", 0.0)) * data["sin_doy"]
    )
    log_sigma = np.clip(log_sigma, LOG_SIGMA_MIN, LOG_SIGMA_MAX)
    var_total = np.exp(2.0 * log_sigma) + var_eulerian
    return _sum_nll(residuals, var_total)


# ---------------------------------------------------------------------------
# Calibration Engines
# ---------------------------------------------------------------------------

class CalibrationEngine:
    """Bounded inverse calibration engine supporting L-BFGS-B and derivative-free optimizers."""

    def __init__(
        self,
        model: BaseModel,
        loss: Callable[..., float] = d2_loss,
        optimiser: str = "L-BFGS-B",
        options: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.loss = loss
        self.optimiser = optimiser
        self.options = options if options is not None else (
            dict(DEFAULT_LBFGS_OPTIONS) if optimiser == "L-BFGS-B" else {"maxiter": 600}
        )

    def fit(
        self,
        data: TrajectoryDataset,
        output_var: str | tuple[str, str],
        initial_params: dict[str, list[Any]],
    ) -> tuple[OptimizeResult | None, dict[str, float], float]:
        param_names = list(initial_params.keys())
        y_true = _prepare_target(data, output_var)
        n_rows = len(data)

        if not param_names:
            y_opt = _format_prediction(self.model.predict(data, {}), n_rows, y_true.ndim)
            return None, {}, float(r2_score(y_true, y_opt))

        x0 = np.array([item[0] for item in initial_params.values()], dtype=float)
        bounds = [tuple(item[1]) for item in initial_params.values()]

        def objective(x: np.ndarray) -> float:
            current = dict(zip(param_names, x))
            y_pred = _format_prediction(self.model.predict(data, current), n_rows, y_true.ndim)
            return float(self.loss(y_pred, y_true, data))

        res = minimize(
            objective,
            x0=x0,
            method=self.optimiser,
            bounds=bounds,
            options=self.options,
        )

        optimal_params = {k: float(v) for k, v in zip(param_names, res.x)}
        b_keys = [k for k in param_names if k.startswith("b")]
        if len(b_keys) > 1:
            b_norm = softmax([optimal_params[k] for k in b_keys])
            for k, val in zip(b_keys, b_norm):
                optimal_params[f"{k}_normalized"] = float(val)

        y_opt = _format_prediction(self.model.predict(data, optimal_params), n_rows, y_true.ndim)
        return res, optimal_params, float(r2_score(y_true, y_opt))


class CalibrationEngineWithLogLikelihood:
    """Two-stage deterministic + Gaussian NLL heteroscedastic variance calibration engine."""

    def __init__(
        self,
        model: BaseModel,
        loss: Callable[..., float] = d2_loss,
        optimiser: str = "L-BFGS-B",
        options: dict[str, Any] | None = None,
        noise: Callable[..., float] = heteroscedastic_log_likelihood,
        noise_eulerian: bool = True,
    ) -> None:
        self.model = model
        self.loss = loss
        self.optimiser = optimiser
        self.options = options if options is not None else dict(DEFAULT_LBFGS_OPTIONS)
        self.noise = noise
        self.noise_eulerian = noise_eulerian

    def fit(
        self,
        data: TrajectoryDataset,
        output_var: str | tuple[str, str],
        initial_params: dict[str, list[Any]],
    ) -> tuple[OptimizeResult, dict[str, float], float]:
        param_names = list(initial_params.keys())
        x0 = np.array([item[0] for item in initial_params.values()], dtype=float)
        bounds = [tuple(item[1]) for item in initial_params.values()]
        y_true = _prepare_target(data, output_var)
        n_rows = len(data)

        # Stage 1: fit deterministic mean parameters via loss
        def objective(x: np.ndarray) -> float:
            current = dict(zip(param_names, x))
            y_pred = _format_prediction(self.model.predict(data, current), n_rows, y_true.ndim)
            return float(self.loss(y_pred, y_true, data))

        res_det = minimize(
            objective, x0=x0, method=self.optimiser, bounds=bounds, options=self.options
        )
        stage1_params = {k: float(v) for k, v in zip(param_names, res_det.x)}
        y_stage1 = _format_prediction(self.model.predict(data, stage1_params), n_rows, y_true.ndim)
        residuals = y_true - y_stage1

        # Optional Eulerian variance decomposition stage (curr_speed^2 + vort_mag^2)
        var_eulerian: np.ndarray | float = 0.0
        opt_eul: dict[str, float] = {}
        if self.noise_eulerian:
            eul_init = {
                "log_sigma": [-2.5, (LOG_SIGMA_MIN, LOG_SIGMA_MAX)],
                "gamma_curr": [0.15, (0.0, 2.0)],
                "gamma_vort": [0.02, (0.0, 1.0)],
            }
            eul_names = list(eul_init.keys())
            eul_x0 = np.array([v[0] for v in eul_init.values()], dtype=float)
            eul_bounds = [tuple(v[1]) for v in eul_init.values()]

            def eul_obj(x: np.ndarray) -> float:
                return eulerian_variance_log_likelihood(data, dict(zip(eul_names, x)), residuals)

            eul_res = minimize(
                eul_obj, x0=eul_x0, method="L-BFGS-B", bounds=eul_bounds, options=self.options
            )
            opt_eul = {k: float(v) for k, v in zip(eul_names, eul_res.x)}
            var_eulerian = (
                (opt_eul["gamma_curr"] * data["curr_speed"]) ** 2
                + (opt_eul["gamma_vort"] * data["vort_mag"]) ** 2
            )

        # Stage 2: fit behavioral/environmental heteroscedastic variance parameters
        def likelihood_obj(x: np.ndarray) -> float:
            current = dict(zip(param_names, x))
            return float(self.noise(data, current, residuals, var_eulerian=var_eulerian))

        like_res = minimize(
            likelihood_obj, x0=res_det.x, method="L-BFGS-B", bounds=bounds, options=self.options
        )

        # Preserve stage-1 kinematic mean parameters while recording fitted noise parameters
        optimal_params = dict(stage1_params)
        for k, v in zip(param_names, like_res.x):
            if k == "log_sigma" or k.startswith("gamma_"):
                optimal_params[k] = float(v)
        if self.noise_eulerian:
            optimal_params["gamma_curr"] = opt_eul["gamma_curr"]
            optimal_params["gamma_vort"] = opt_eul["gamma_vort"]

        y_opt = _format_prediction(self.model.predict(data, optimal_params), n_rows, y_true.ndim)
        return like_res, optimal_params, float(r2_score(y_true, y_opt))


# ---------------------------------------------------------------------------
# Benchmark 1: Mechanistic Baseline Comparison (5-fold GroupKFold)
# ---------------------------------------------------------------------------

def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction (%) of samples where predicted meridional sign matches observed."""
    yt = y_true[:, 1] if y_true.ndim == 2 else y_true
    yp = y_pred[:, 1] if y_pred.ndim == 2 else y_pred
    valid = np.abs(yt) > 1e-12
    if not np.any(valid):
        return 0.0
    return float(100.0 * np.mean(np.sign(yp[valid]) == np.sign(yt[valid])))


def evaluate_mechanistic_baselines(
    data: TrajectoryDataset,
    n_splits: int = 5,
) -> dict[str, dict[str, Any]]:
    """5-fold GroupKFold comparison of mechanistic active-velocity formulations.

    Contrasts a noisy local-gradient habitat model against parsimonious direct scalar models
    (under both L-BFGS-B and derivative-free Powell optimization).
    """
    specs: list[tuple[str, BaseModel, dict[str, list[Any]], str]] = [
        ("NullModel", NullModel("null"), {}, "L-BFGS-B"),
        (
            "LocalGradientHabitatModel",
            LocalGradientHabitatModel("local_grad"),
            {
                "v0": [0.35, (0.01, 1.5)],
                "p0": [1.5, (0.15, 6.0)],
                "t0": [13.0, (8.0, 20.0)],
                "delta": [5.0, (1.0, 12.0)],
            },
            "L-BFGS-B",
        ),
        (
            "LinearThermalModel",
            LinearThermalModel("linear_T"),
            {
                "a": [0.02, (-0.2, 0.2)],
                "c": [-0.3, (-2.0, 2.0)],
                "u0": [0.02, (-1.0, 1.0)],
            },
            "L-BFGS-B",
        ),
        (
            "ParsimoniousDirectModel (L-BFGS-B)",
            ParsimoniousDirectModel("direct_lbfgs"),
            {
                "v0": [0.5, (0.01, 2.0)],
                "t0": [15.0, (10.0, 22.0)],
                "b0": [0.5, (0.0, 1.0)],
                "u0": [0.02, (-1.0, 1.0)],
            },
            "L-BFGS-B",
        ),
        (
            "ParsimoniousDirectModel (Powell)",
            ParsimoniousDirectModel("direct_powell"),
            {
                "v0": [0.5, (0.01, 2.0)],
                "t0": [15.0, (10.0, 22.0)],
                "b0": [0.5, (0.0, 1.0)],
                "u0": [0.02, (-1.0, 1.0)],
            },
            "Powell",
        ),
    ]

    gkf = GroupKFold(n_splits=n_splits)
    y_true = np.column_stack([data["vx_act"], data["vy_act"]])
    groups = data["traj_id"]
    results: dict[str, dict[str, Any]] = {}

    for label, model, init_params, optimiser in specs:
        y_oof = np.zeros_like(y_true)
        fold_params_list: list[dict[str, float]] = []
        for tr_idx, te_idx in gkf.split(y_true, groups=groups):
            tr_data = data.subset(tr_idx)
            te_data = data.subset(te_idx)
            eng = CalibrationEngine(model=model, loss=d2_loss, optimiser=optimiser)
            _, fold_p, _ = eng.fit(tr_data, ("vx_act", "vy_act"), init_params)
            fold_params_list.append(fold_p)
            y_oof[te_idx] = model.predict(te_data, fold_p)

        rmse_2d = float(np.sqrt(d2_loss(y_oof, y_true)))
        r2_y = float(r2_score(y_true[:, 1], y_oof[:, 1]))
        r2_2d = float(r2_score(y_true, y_oof))
        pos10_rmse_km = float(np.sqrt(multistep_position_loss(y_oof, y_true, data, ndays=10)))
        dir_acc = _directional_accuracy(y_true, y_oof)

        mean_params: dict[str, float] = {}
        if fold_params_list and fold_params_list[0]:
            for k in fold_params_list[0]:
                mean_params[k] = float(np.mean([fp[k] for fp in fold_params_list]))

        results[label] = {
            "optimiser": optimiser,
            "oof_r2_meridional": r2_y,
            "oof_r2_2d": r2_2d,
            "oof_rmse_2d_mps": rmse_2d,
            "oof_dir_acc_pct": dir_acc,
            "oof_10d_pos_rmse_km": pos10_rmse_km,
            "mean_params": mean_params,
        }

    return results


# ---------------------------------------------------------------------------
# Benchmark 2: Additive Heteroscedastic Variance sigma(X) (5-fold GroupKFold)
# ---------------------------------------------------------------------------

def _scale_pair(
    x_tr: np.ndarray, x_te: np.ndarray, do_log: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    a_tr = np.asarray(x_tr, dtype=float)
    a_te = np.asarray(x_te, dtype=float)
    if do_log:
        pos = a_tr[a_tr > 0.0]
        med = float(np.median(pos)) if len(pos) > 0 else 1.0
        a_tr = np.log1p(np.maximum(a_tr, 0.0) / med)
        a_te = np.log1p(np.maximum(a_te, 0.0) / med)
    mu = float(np.mean(a_tr))
    sd = float(np.std(a_tr)) or 1.0
    return (a_tr - mu) / sd, (a_te - mu) / sd


def fit_additive_sigma_model(
    tr_data: TrajectoryDataset,
    te_data: TrajectoryDataset,
    res_tr: np.ndarray,
    t0_ref: float,
    beh_cols: list[str],
    eul_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit additive heteroscedastic variance model on training fold and predict sigma_tot on test.

    Model:
        var_tot(X) = exp(2 * clip(A_beh @ w_beh, -6.0, 1.1)) + sum_j (exp(a_j) * O_j)^2
    strictly separating behavioral/environmental log-variance from Eulerian KE/vorticity variance.
    """
    log_beh_set = {"Phi"}

    def _extract_beh(d: TrajectoryDataset, col: str) -> np.ndarray:
        if col == "dT2":
            return (d["T"] - t0_ref) ** 2
        return d[col]

    beh_tr_cols: list[np.ndarray] = [np.ones(len(tr_data), dtype=float)]
    beh_te_cols: list[np.ndarray] = [np.ones(len(te_data), dtype=float)]
    for col in beh_cols:
        s_tr, s_te = _scale_pair(
            _extract_beh(tr_data, col), _extract_beh(te_data, col), do_log=(col in log_beh_set)
        )
        beh_tr_cols.append(s_tr)
        beh_te_cols.append(s_te)

    a_beh_tr = np.column_stack(beh_tr_cols)
    a_beh_te = np.column_stack(beh_te_cols)

    o_tr: list[np.ndarray] = []
    o_te: list[np.ndarray] = []
    eul_rms: list[float] = []
    for col in eul_cols:
        v_tr = np.asarray(tr_data[col], dtype=float)
        v_te = np.asarray(te_data[col], dtype=float)
        rms = float(np.sqrt(np.mean(v_tr ** 2))) or 1.0
        o_tr.append(v_tr / rms)
        o_te.append(v_te / rms)
        eul_rms.append(rms)

    n_b = a_beh_tr.shape[1]
    n_e = len(eul_cols)
    var0 = max(float(0.5 * np.mean(np.sum(res_tr ** 2, axis=1))), 1e-8)

    def obj(theta: np.ndarray) -> float:
        wb = theta[:n_b]
        ae = np.clip(theta[n_b:], -12.0, 2.0)
        var = np.exp(2.0 * np.clip(a_beh_tr @ wb, LOG_SIGMA_MIN, LOG_SIGMA_MAX))
        for j in range(n_e):
            var = var + (np.exp(ae[j]) * o_tr[j]) ** 2
        return float(np.sum(gaussian_nll_2d(res_tr, var)))

    x0 = np.concatenate(
        [np.array([0.5 * np.log(var0)]), np.zeros(n_b - 1), np.full(n_e, np.log(0.05))]
    )
    res_opt = minimize(obj, x0=x0, method="L-BFGS-B", options=DEFAULT_LBFGS_OPTIONS)
    wb = res_opt.x[:n_b]
    ae = np.clip(res_opt.x[n_b:], -12.0, 2.0)

    var_tr = np.exp(2.0 * np.clip(a_beh_tr @ wb, LOG_SIGMA_MIN, LOG_SIGMA_MAX))
    var_te = np.exp(2.0 * np.clip(a_beh_te @ wb, LOG_SIGMA_MIN, LOG_SIGMA_MAX))
    for j in range(n_e):
        var_tr = var_tr + (np.exp(ae[j]) * o_tr[j]) ** 2
        var_te = var_te + (np.exp(ae[j]) * o_te[j]) ** 2

    fitted: dict[str, float] = {"w_intercept": float(wb[0])}
    for j, col in enumerate(beh_cols):
        fitted[f"w_{col}"] = float(wb[1 + j])
    for j, col in enumerate(eul_cols):
        fitted[f"c_{col}"] = float(np.exp(ae[j]) / eul_rms[j])

    return np.sqrt(var_tr), np.sqrt(var_te), fitted


def evaluate_heteroscedastic_cv(
    data: TrajectoryDataset,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Strict 5-fold GroupKFold comparison of additive heteroscedastic variance models sigma(X)."""
    specs: list[tuple[str, list[str], list[str]]] = [
        ("Phi", ["Phi"], []),
        ("(T - t0)^2", ["dT2"], []),
        ("sin(doy)", ["sin_doy"], []),
        ("Behavioral (Phi + (T-t0)^2 + sin)", ["Phi", "dT2", "sin_doy"], []),
        ("Eulerian (curr_speed^2 + vort_mag^2)", [], ["curr_speed", "vort_mag"]),
        ("Additive Full (Behavioral + Eulerian)", ["Phi", "dT2", "sin_doy"], ["curr_speed", "vort_mag"]),
    ]

    gkf = GroupKFold(n_splits=n_splits)
    y_true = np.column_stack([data["vx_act"], data["vy_act"]])
    groups = data["traj_id"]
    n_rows = len(data)

    nll_homo = np.empty(n_rows, dtype=float)
    nll_models = {name: np.empty(n_rows, dtype=float) for name, _, _ in specs}
    sig_models = {name: np.empty(n_rows, dtype=float) for name, _, _ in specs}
    params_models: dict[str, list[dict[str, float]]] = {name: [] for name, _, _ in specs}

    res_oof = np.empty_like(y_true)
    init_kin = {
        "v0": [0.5, (0.01, 2.0)],
        "t0": [15.0, (10.0, 22.0)],
        "b0": [0.5, (0.0, 1.0)],
        "u0": [0.02, (-1.0, 1.0)],
    }

    for tr_idx, te_idx in gkf.split(y_true, groups=groups):
        tr_data = data.subset(tr_idx)
        te_data = data.subset(te_idx)
        model = ParsimoniousDirectModel("direct_var_cv")
        eng = CalibrationEngine(model=model, loss=d2_loss, optimiser="L-BFGS-B")
        _, p_kin, _ = eng.fit(tr_data, ("vx_act", "vy_act"), init_kin)

        res_tr = y_true[tr_idx] - model.predict(tr_data, p_kin)
        res_te = y_true[te_idx] - model.predict(te_data, p_kin)
        res_oof[te_idx] = res_te

        var0 = float(0.5 * np.mean(np.sum(res_tr ** 2, axis=1)))
        nll_homo[te_idx] = gaussian_nll_2d(res_te, var0)

        for name, b_cols, e_cols in specs:
            _, sig_te, fitted = fit_additive_sigma_model(
                tr_data, te_data, res_tr, t0_ref=p_kin["t0"], beh_cols=b_cols, eul_cols=e_cols
            )
            sig_models[name][te_idx] = sig_te
            nll_models[name][te_idx] = gaussian_nll_2d(res_te, sig_te ** 2)
            params_models[name].append(fitted)

    unique_tids = np.unique(groups)
    summary_rows: list[dict[str, Any]] = []
    for name, _, _ in specs:
        delta = nll_homo - nll_models[name]
        per_traj = np.array([float(np.mean(delta[groups == tid])) for tid in unique_tids])
        t_p = float(stats.ttest_1samp(per_traj, 0.0).pvalue)
        w_p = float(stats.wilcoxon(per_traj).pvalue)
        pct_improved = float(100.0 * np.mean(per_traj > 0.0))
        q05, q50, q95 = np.quantile(sig_models[name], [0.05, 0.50, 0.95])
        mean_p = {
            k: float(np.mean([fp[k] for fp in params_models[name]]))
            for k in params_models[name][0]
        }
        summary_rows.append(
            {
                "name": name,
                "delta_nll_total": float(np.sum(delta)),
                "delta_nll_per_step": float(np.mean(delta)),
                "ttest_p": t_p,
                "wilcoxon_p": w_p,
                "trajectories_improved_pct": pct_improved,
                "sigma_q05_mps": float(q05),
                "sigma_median_mps": float(q50),
                "sigma_q95_mps": float(q95),
                "mean_params": mean_p,
            }
        )

    return {
        "n_obs": n_rows,
        "n_trajectories": int(len(unique_tids)),
        "homoscedastic_sigma_mps": float(np.sqrt(0.5 * np.mean(np.sum(res_oof ** 2, axis=1)))),
        "oof_residuals": res_oof,
        "oof_sigma_full": sig_models["Additive Full (Behavioral + Eulerian)"],
        "models": summary_rows,
    }
