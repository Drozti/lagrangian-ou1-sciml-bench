"""Temporal autocorrelation diagnostics and continuous-time OU1 stochastic trajectory rollouts.

Strictly implements the 1-timescale continuous-time Ornstein-Uhlenbeck (OU1) process
with irregular-step transition p_step = phi ** (dt / 86400) and state-dependent sigma_tot(X),
benchmarked against the White-Noise (phi = 0) baseline on held-out 30-day and 60-day
ensemble rollouts (M = 120).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from .calibration import CalibrationEngine, d2_loss, fit_additive_sigma_model
from .models import ParsimoniousDirectModel
from .synthetic_gyre import SECONDS_PER_DAY, TrajectoryDataset

CHI2_2DOF_90 = 4.605170185988092  # scipy.stats.chi2.ppf(0.90, df=2)


# ---------------------------------------------------------------------------
# Irregular-dt Temporal Autocorrelation Diagnostics
# ---------------------------------------------------------------------------

def lag_autocorrelations(
    traj_ids: np.ndarray,
    times_s: np.ndarray,
    residuals: np.ndarray,
    max_lag: int = 20,
    tol_days: float = 0.5,
) -> np.ndarray:
    """Compute residual autocorrelation for lags 1..max_lag handling irregular time steps.

    Only pairs separated by |dt_days - lag| < tol_days within the same trajectory are included.
    """
    tids = np.asarray(traj_ids)
    times = np.asarray(times_s, dtype=float)
    r_all = np.asarray(residuals, dtype=float)

    mean_r = float(np.mean(r_all))
    norm = float(np.mean((r_all - mean_r) ** 2))
    if norm <= 0.0:
        return np.zeros(max_lag, dtype=float)

    # Pre-split per trajectory for fast lag scanning
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    for tid in np.unique(tids):
        mask = tids == tid
        t_g = times[mask] / SECONDS_PER_DAY
        order = np.argsort(t_g)
        groups.append((t_g[order], r_all[mask][order] - mean_r))

    corrs = np.empty(max_lag, dtype=float)
    for lag in range(1, max_lag + 1):
        products: list[np.ndarray] = []
        for t_days, r_g in groups:
            n = len(r_g)
            if n < 2:
                continue
            # Check pair offsets k = 1..min(lag, n-1) because irregular steps can span lag days
            # in fewer than `lag` index steps.
            for idx_step in range(1, min(lag, n - 1) + 1):
                dt_days = t_days[idx_step:] - t_days[:-idx_step]
                valid = np.abs(dt_days - float(lag)) < tol_days
                if np.any(valid):
                    products.append(r_g[:-idx_step][valid] * r_g[idx_step:][valid])
        if products:
            corrs[lag - 1] = float(np.mean(np.concatenate(products)) / norm)
        else:
            corrs[lag - 1] = np.nan

    return corrs


def per_trajectory_lag1(
    traj_ids: np.ndarray,
    times_s: np.ndarray,
    residuals: np.ndarray,
    lag: int = 1,
    min_obs: int = 30,
    tol_days: float = 0.5,
) -> np.ndarray:
    """Compute per-trajectory lag-1 residual autocorrelation distribution with irregular-dt guard."""
    tids = np.asarray(traj_ids)
    times = np.asarray(times_s, dtype=float)
    r_all = np.asarray(residuals, dtype=float)

    per_traj: list[float] = []
    for tid in np.unique(tids):
        mask = tids == tid
        if int(np.sum(mask)) < min_obs:
            continue
        t_days = times[mask] / SECONDS_PER_DAY
        order = np.argsort(t_days)
        t_days = t_days[order]
        r_g = r_all[mask][order]
        r_g = r_g - np.mean(r_g)
        norm_t = float(np.mean(r_g ** 2))
        if norm_t <= 0.0:
            continue

        dt_days = t_days[1:] - t_days[:-1]
        valid = np.abs(dt_days - float(lag)) < tol_days
        if np.any(valid):
            per_traj.append(float(np.mean(r_g[:-1][valid] * r_g[1:][valid]) / norm_t))

    return np.asarray(per_traj, dtype=float)


def estimate_phi_from_training(
    traj_ids: np.ndarray,
    times_s: np.ndarray,
    res_x: np.ndarray,
    res_y: np.ndarray,
    tol_days: float = 0.5,
) -> float:
    """Estimate isotropic 1-day OU1 persistence phi strictly from training lag-1 autocorrelation."""
    ac_x = lag_autocorrelations(traj_ids, times_s, res_x, max_lag=1, tol_days=tol_days)[0]
    ac_y = lag_autocorrelations(traj_ids, times_s, res_y, max_lag=1, tol_days=tol_days)[0]
    phi_est = float(0.5 * (ac_x + ac_y))
    return float(np.clip(phi_est, 0.01, 0.98))


# ---------------------------------------------------------------------------
# Continuous-Time OU1 Ensemble Simulator & Proper Scoring Rules
# ---------------------------------------------------------------------------

def simulate_ou1_ensemble(
    x0: float,
    y0: float,
    dt_s: np.ndarray,
    vx_mean: np.ndarray,
    vy_mean: np.ndarray,
    sigma_tot: np.ndarray,
    phi: float,
    n_members: int = 120,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate M continuous-time OU1 (or White-Noise when phi=0) 2D trajectory paths.

    Returns (x_paths, y_paths) shaped (n_members, n_steps + 1) in meters.
    """
    rng = rng or np.random.default_rng(0)
    dt_s = np.asarray(dt_s, dtype=float)
    vx_mean = np.asarray(vx_mean, dtype=float)
    vy_mean = np.asarray(vy_mean, dtype=float)
    sigma_tot = np.asarray(sigma_tot, dtype=float)
    n_steps = len(dt_s)

    zx = np.empty((n_members, n_steps), dtype=float)
    zy = np.empty((n_members, n_steps), dtype=float)
    zx[:, 0] = rng.standard_normal(n_members)
    zy[:, 0] = rng.standard_normal(n_members)

    if phi > 0.0:
        dt_days = np.clip(dt_s[:-1] / SECONDS_PER_DAY, 0.0, 5.0)
        p_steps = phi ** dt_days
        innov_scales = np.sqrt(np.maximum(1.0 - p_steps ** 2, 0.0))
        for i in range(1, n_steps):
            p_i = p_steps[i - 1]
            s_i = innov_scales[i - 1]
            zx[:, i] = p_i * zx[:, i - 1] + s_i * rng.standard_normal(n_members)
            zy[:, i] = p_i * zy[:, i - 1] + s_i * rng.standard_normal(n_members)
    else:
        if n_steps > 1:
            zx[:, 1:] = rng.standard_normal((n_members, n_steps - 1))
            zy[:, 1:] = rng.standard_normal((n_members, n_steps - 1))

    vx_ens = vx_mean[None, :] + sigma_tot[None, :] * zx
    vy_ens = vy_mean[None, :] + sigma_tot[None, :] * zy

    dx = vx_ens * dt_s[None, :]
    dy = vy_ens * dt_s[None, :]

    x_paths = np.empty((n_members, n_steps + 1), dtype=float)
    y_paths = np.empty((n_members, n_steps + 1), dtype=float)
    x_paths[:, 0] = x0
    y_paths[:, 0] = y0
    x_paths[:, 1:] = x0 + np.cumsum(dx, axis=1)
    y_paths[:, 1:] = y0 + np.cumsum(dy, axis=1)
    return x_paths, y_paths


def energy_score_2d(ensemble_xy_km: np.ndarray, truth_xy_km: np.ndarray) -> float:
    """Strictly proper 2D Energy Score (km) averaged over trajectories.

    ensemble_xy_km: shape (K, M, 2)
    truth_xy_km:    shape (K, 2)
    """
    ens = np.asarray(ensemble_xy_km, dtype=float)
    truth = np.asarray(truth_xy_km, dtype=float)
    n_traj, m_ens, _ = ens.shape

    scores = np.empty(n_traj, dtype=float)
    for k in range(n_traj):
        # Term 1: (1/M) sum ||x_m - y||_2
        term1 = float(np.mean(np.linalg.norm(ens[k] - truth[k][None, :], axis=1)))
        # Term 2: (1 / (2 M (M - 1))) sum_{m != m'} ||x_m - x_m'||_2
        diffs = ens[k][:, None, :] - ens[k][None, :, :]
        pair_dists = np.linalg.norm(diffs, axis=2)
        term2 = float(np.sum(pair_dists) / (2.0 * m_ens * (m_ens - 1)))
        scores[k] = term1 - term2
    return float(np.mean(scores))


def spread_rmse_ratio(ensemble_xy_km: np.ndarray, truth_xy_km: np.ndarray) -> dict[str, float]:
    """Compute ensemble RMS spread, ensemble-mean RMSE, and Spread/RMSE calibration ratio."""
    ens = np.asarray(ensemble_xy_km, dtype=float)
    truth = np.asarray(truth_xy_km, dtype=float)
    ens_mean = np.mean(ens, axis=1)

    sq_err = np.sum((ens_mean - truth) ** 2, axis=1)
    rmse_km = float(np.sqrt(np.mean(sq_err)))

    # Unbiased per-trajectory trace of 2D ensemble covariance
    diffs = ens - ens_mean[:, None, :]
    m_ens = ens.shape[1]
    per_traj_var = np.sum(diffs ** 2, axis=(1, 2)) / max(m_ens - 1, 1)
    spread_km = float(np.sqrt(np.mean(per_traj_var)))

    return {
        "spread_km": spread_km,
        "rmse_km": rmse_km,
        "spread_rmse_ratio": float(spread_km / max(rmse_km, 1e-12)),
    }


def cone_coverage_90(ensemble_xy_km: np.ndarray, truth_xy_km: np.ndarray) -> float:
    """Empirical 90% 2D uncertainty cone coverage (%) via Mahalanobis chi2(df=2, 0.90) ellipse."""
    ens = np.asarray(ensemble_xy_km, dtype=float)
    truth = np.asarray(truth_xy_km, dtype=float)
    n_traj = ens.shape[0]
    inside = 0
    for k in range(n_traj):
        mean_k = np.mean(ens[k], axis=0)
        cov_k = np.cov(ens[k], rowvar=False) + 1e-6 * np.eye(2)
        delta = truth[k] - mean_k
        d2 = float(delta @ np.linalg.solve(cov_k, delta))
        if d2 <= CHI2_2DOF_90:
            inside += 1
    return float(100.0 * inside / max(n_traj, 1))


def median_endpoint_drift_km(ensemble_xy_km: np.ndarray, truth_xy_km: np.ndarray) -> dict[str, float]:
    """Median Euclidean endpoint drift (km) for ensemble mean and per-member trajectories."""
    ens = np.asarray(ensemble_xy_km, dtype=float)
    truth = np.asarray(truth_xy_km, dtype=float)
    mean_drift = np.linalg.norm(np.mean(ens, axis=1) - truth, axis=1)
    member_drift = np.linalg.norm(ens - truth[:, None, :], axis=2)
    return {
        "median_mean_drift_km": float(np.median(mean_drift)),
        "median_member_drift_km": float(np.median(member_drift)),
    }


def _horizon_slice_index(times_s: np.ndarray, horizon_days: float) -> int | None:
    elapsed_days = (times_s - times_s[0]) / SECONDS_PER_DAY
    idx = int(np.searchsorted(elapsed_days, horizon_days, side="left"))
    if idx >= len(times_s):
        return None
    return max(idx, 1)


def run_ou1_rollout_benchmark(
    data: TrajectoryDataset,
    horizons_days: tuple[int, ...] = (30, 60),
    n_members: int = 120,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Held-out 5-fold GroupKFold 30-day and 60-day stochastic rollout benchmark (OU1 vs White-Noise).

    In every fold, the deterministic mean prior, additive heteroscedastic sigma_tot(X), and
    OU1 persistence phi are estimated strictly on the training trajectories and rolled out on
    unseen held-out trajectories.
    """
    gkf = GroupKFold(n_splits=n_splits)
    y_act = np.column_stack([data["vx_act"], data["vy_act"]])
    groups = data["traj_id"]

    init_kin = {
        "v0": [0.5, (0.01, 2.0)],
        "t0": [15.0, (10.0, 22.0)],
        "b0": [0.5, (0.0, 1.0)],
        "u0": [0.02, (-1.0, 1.0)],
    }

    rng = np.random.default_rng(seed)
    phi_folds: list[float] = []
    oof_res_x = np.empty(len(data), dtype=float)
    oof_res_y = np.empty(len(data), dtype=float)

    # Collect held-out endpoints for each horizon and method
    endpoints: dict[int, dict[str, list[np.ndarray]]] = {
        h: {"truth": [], "white_noise": [], "ou1": []} for h in horizons_days
    }
    rollouts_60d: list[dict[str, Any]] = []

    for tr_idx, te_idx in gkf.split(y_act, groups=groups):
        tr_data = data.subset(tr_idx)
        te_data = data.subset(te_idx)

        model = ParsimoniousDirectModel("direct_ou1")
        eng = CalibrationEngine(model=model, loss=d2_loss, optimiser="L-BFGS-B")
        _, p_kin, _ = eng.fit(tr_data, ("vx_act", "vy_act"), init_kin)

        pred_tr = model.predict(tr_data, p_kin)
        pred_te = model.predict(te_data, p_kin)
        res_tr = y_act[tr_idx] - pred_tr
        res_te = y_act[te_idx] - pred_te
        oof_res_x[te_idx] = res_te[:, 0]
        oof_res_y[te_idx] = res_te[:, 1]

        # Fit additive heteroscedastic sigma_tot(X) strictly on training fold
        _, sig_te, _ = fit_additive_sigma_model(
            tr_data,
            te_data,
            res_tr,
            t0_ref=p_kin["t0"],
            beh_cols=["Phi", "dT2", "sin_doy"],
            eul_cols=["curr_speed", "vort_mag"],
        )

        # Estimate OU1 phi strictly from training fold residuals
        phi_hat = estimate_phi_from_training(
            tr_data["traj_id"], tr_data["time_s"], res_tr[:, 0], res_tr[:, 1]
        )
        phi_folds.append(phi_hat)

        # Mean total velocity on held-out test fold
        vx_mean_te = te_data["vx_bg"] + pred_te[:, 0]
        vy_mean_te = te_data["vy_bg"] + pred_te[:, 1]

        for tid in np.unique(te_data["traj_id"]):
            mask = te_data["traj_id"] == tid
            t_s = te_data["time_s"][mask]
            dt_s = te_data["dt_s"][mask]
            x_true = te_data["x"][mask]
            y_true = te_data["y"][mask]
            x_next = te_data["x_next"][mask]
            y_next = te_data["y_next"][mask]
            vx_m = vx_mean_te[mask]
            vy_m = vy_mean_te[mask]
            sig_m = sig_te[mask]

            # Build full observed trajectory positions (length n + 1)
            obs_x = np.concatenate([[x_true[0]], x_next])
            obs_y = np.concatenate([[y_true[0]], y_next])
            obs_t = np.concatenate([t_s, [t_s[-1] + dt_s[-1]]])

            max_h = max(horizons_days)
            n_max = _horizon_slice_index(obs_t, float(max_h))
            if n_max is None:
                continue

            wn_x, wn_y = simulate_ou1_ensemble(
                obs_x[0], obs_y[0], dt_s[:n_max], vx_m[:n_max], vy_m[:n_max],
                sig_m[:n_max], phi=0.0, n_members=n_members, rng=rng
            )
            ou_x, ou_y = simulate_ou1_ensemble(
                obs_x[0], obs_y[0], dt_s[:n_max], vx_m[:n_max], vy_m[:n_max],
                sig_m[:n_max], phi=phi_hat, n_members=n_members, rng=rng
            )

            for h in horizons_days:
                idx_h = _horizon_slice_index(obs_t, float(h))
                if idx_h is None or idx_h > n_max:
                    continue
                endpoints[h]["truth"].append(np.array([obs_x[idx_h], obs_y[idx_h]]) / 1000.0)
                endpoints[h]["white_noise"].append(
                    np.column_stack([wn_x[:, idx_h], wn_y[:, idx_h]]) / 1000.0
                )
                endpoints[h]["ou1"].append(
                    np.column_stack([ou_x[:, idx_h], ou_y[:, idx_h]]) / 1000.0
                )

            if 60 in horizons_days:
                idx_60 = _horizon_slice_index(obs_t, 60.0)
                if idx_60 is not None:
                    ou_end_mean = np.array([np.mean(ou_x[:, idx_60]), np.mean(ou_y[:, idx_60])])
                    obs_end = np.array([obs_x[idx_60], obs_y[idx_60]])
                    drift_km = float(np.linalg.norm(ou_end_mean - obs_end) / 1000.0)
                    rollouts_60d.append(
                        {
                            "traj_id": int(tid),
                            "drift_km": drift_km,
                            "obs_x_km": obs_x[: idx_60 + 1] / 1000.0,
                            "obs_y_km": obs_y[: idx_60 + 1] / 1000.0,
                            "wn_x_km": wn_x[:, : idx_60 + 1] / 1000.0,
                            "wn_y_km": wn_y[:, : idx_60 + 1] / 1000.0,
                            "ou1_x_km": ou_x[:, : idx_60 + 1] / 1000.0,
                            "ou1_y_km": ou_y[:, : idx_60 + 1] / 1000.0,
                        }
                    )

    # Select representative 60-day rollout closest to the median endpoint drift
    sample_rollout_60d: dict[str, Any] | None = None
    if rollouts_60d:
        drifts = np.array([r["drift_km"] for r in rollouts_60d], dtype=float)
        med_idx = int(np.argmin(np.abs(drifts - float(np.median(drifts)))))
        sample_rollout_60d = rollouts_60d[med_idx]

    # Autocorrelation diagnostics on OOF residuals
    acf_x = lag_autocorrelations(data["traj_id"], data["time_s"], oof_res_x, max_lag=20)
    acf_y = lag_autocorrelations(data["traj_id"], data["time_s"], oof_res_y, max_lag=20)
    per_traj_x = per_trajectory_lag1(data["traj_id"], data["time_s"], oof_res_x, lag=1)
    per_traj_y = per_trajectory_lag1(data["traj_id"], data["time_s"], oof_res_y, lag=1)

    horizon_metrics: dict[str, Any] = {}
    for h in horizons_days:
        truth_arr = np.asarray(endpoints[h]["truth"], dtype=float)
        wn_arr = np.asarray(endpoints[h]["white_noise"], dtype=float)
        ou_arr = np.asarray(endpoints[h]["ou1"], dtype=float)

        h_out: dict[str, Any] = {"n_trajectories": int(len(truth_arr)), "n_members": n_members}
        for m_name, ens_arr in [("white_noise", wn_arr), ("ou1", ou_arr)]:
            es = energy_score_2d(ens_arr, truth_arr)
            sr = spread_rmse_ratio(ens_arr, truth_arr)
            cov90 = cone_coverage_90(ens_arr, truth_arr)
            drift = median_endpoint_drift_km(ens_arr, truth_arr)
            h_out[m_name] = {
                "energy_score_km": es,
                "spread_km": sr["spread_km"],
                "rmse_km": sr["rmse_km"],
                "spread_rmse_ratio": sr["spread_rmse_ratio"],
                "cone_coverage_90_pct": cov90,
                "median_mean_drift_km": drift["median_mean_drift_km"],
                "median_member_drift_km": drift["median_member_drift_km"],
            }
        horizon_metrics[f"{h}d"] = h_out

    return {
        "phi_hat_mean": float(np.mean(phi_folds)),
        "phi_hat_std": float(np.std(phi_folds)),
        "acf_x": acf_x,
        "acf_y": acf_y,
        "per_traj_lag1_x": per_traj_x,
        "per_traj_lag1_y": per_traj_y,
        "horizons": horizon_metrics,
        "sample_rollout_60d": sample_rollout_60d,
    }
