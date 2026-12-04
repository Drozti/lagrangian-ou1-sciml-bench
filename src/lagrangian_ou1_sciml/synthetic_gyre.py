"""Analytical 2D time-dependent double-gyre fields and synthetic Lagrangian trajectory generator.

All fields, trajectories, and stochastic perturbations in this module are 100% synthetic and
analytically defined on a 2D Cartesian basin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

SECONDS_PER_DAY = 86400.0
DAYS_PER_YEAR = 365.25
ALLOMETRIC_D = (0.831 * 2.82 - 2.0) / 3.0


@dataclass(frozen=True)
class GroundTruthConfig:
    """True generative parameters for the synthetic 2D double-gyre benchmark."""

    # Basin geometry (meters) and double-gyre parameters
    lx_m: float = 4.0e6
    ly_m: float = 2.0e6
    gyre_amplitude: float = 0.135  # yields O(0.25-0.45 m/s) background speeds
    gyre_epsilon: float = 0.25
    gyre_period_days: float = 60.0

    # Background advection + wave Stokes decomposition
    cvo_true: float = 0.88
    alpha_true: float = 0.72

    # Parsimonious direct active-velocity prior
    v0_true: float = 0.68
    t0_true: float = 15.5
    b0_true: float = 0.62
    u0_true: float = 0.045

    # Heteroscedastic sigma(X) parameters (behavioral/environmental + Eulerian)
    log_sigma0: float = -3.35
    gamma_phi: float = 0.55
    gamma_dt2: float = 0.45
    gamma_season: float = 0.42
    gamma_curr: float = 0.14
    gamma_vort: float = 0.030

    # Continuous-time 1-timescale Ornstein-Uhlenbeck (OU1) 1-day persistence
    phi_ou1_true: float = 0.64

    # Coarse-grid mesoscale gradient noise (m^-1 * field units)
    grad_noise_t: float = 3.2e-5
    grad_noise_phi: float = 4.5e-6


@dataclass
class TrajectoryDataset:
    """Lightweight column-store container for multi-trajectory Lagrangian observations."""

    columns: dict[str, np.ndarray] = field(default_factory=dict)

    def __getitem__(self, key: str) -> np.ndarray:
        return self.columns[key]

    def __setitem__(self, key: str, value: np.ndarray) -> None:
        arr = np.asarray(value)
        if self.columns:
            expected = len(self)
            if len(arr) != expected:
                raise ValueError(f"Column '{key}' length {len(arr)} != dataset length {expected}")
        self.columns[key] = arr

    def __contains__(self, key: str) -> bool:
        return key in self.columns

    def __len__(self) -> int:
        if not self.columns:
            return 0
        first = next(iter(self.columns.values()))
        return int(len(first))

    def copy(self) -> TrajectoryDataset:
        return TrajectoryDataset({k: v.copy() for k, v in self.columns.items()})

    def subset(self, indices: np.ndarray) -> TrajectoryDataset:
        idx = np.asarray(indices)
        return TrajectoryDataset({k: v[idx].copy() for k, v in self.columns.items()})

    def unique_trajectories(self) -> np.ndarray:
        return np.unique(self.columns["traj_id"])

    def iter_trajectories(self) -> Iterator[tuple[int, TrajectoryDataset]]:
        traj_ids = self.columns["traj_id"]
        for tid in np.unique(traj_ids):
            mask = traj_ids == tid
            yield int(tid), self.subset(np.flatnonzero(mask))


class DoubleGyreField:
    """Analytical time-dependent 2D double-gyre flow, Stokes drift, and scalar fields."""

    def __init__(self, cfg: GroundTruthConfig | None = None) -> None:
        self.cfg = cfg or GroundTruthConfig()
        self.omega_gyre = 2.0 * np.pi / (self.cfg.gyre_period_days * SECONDS_PER_DAY)
        self.omega_year = 2.0 * np.pi / (DAYS_PER_YEAR * SECONDS_PER_DAY)

    def evaluate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        time_s: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Evaluate Eulerian velocities, velocity gradients, Stokes drift, and scalar fields."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        time_s = np.asarray(time_s, dtype=float)

        ly = self.cfg.ly_m
        xn = x / ly  # dimensionless [0, 2]
        yn = y / ly  # dimensionless [0, 1]

        # Time-dependent Shadden double-gyre streamfunction
        s_gyre = np.sin(self.omega_gyre * time_s)
        a_t = self.cfg.gyre_epsilon * s_gyre
        b_t = 1.0 - 2.0 * a_t
        f_x = a_t * (xn ** 2) + b_t * xn
        df_dxn = 2.0 * a_t * xn + b_t
        d2f_dxn2 = 2.0 * a_t

        amp = self.cfg.gyre_amplitude
        pi = np.pi
        sin_pf = np.sin(pi * f_x)
        cos_pf = np.cos(pi * f_x)
        sin_py = np.sin(pi * yn)
        cos_py = np.cos(pi * yn)

        u_flow = -pi * amp * sin_pf * cos_py
        v_flow = pi * amp * cos_pf * sin_py * df_dxn

        # Analytical spatial derivatives (in dimensionless 1/ly scaled to 1e-6 s^-1 units)
        inv_l = 1.0 / ly
        du_dx = -(pi ** 2) * amp * cos_pf * cos_py * df_dxn * inv_l
        du_dy = (pi ** 2) * amp * sin_pf * sin_py * inv_l
        dv_dx = (
            -(pi ** 2) * amp * sin_pf * sin_py * (df_dxn ** 2)
            + pi * amp * cos_pf * sin_py * d2f_dxn2
        ) * inv_l
        dv_dy = (pi ** 2) * amp * cos_pf * cos_py * df_dxn * inv_l

        curr_speed = np.hypot(u_flow, v_flow)
        # Scale vorticity/divergence magnitude to O(1) dimensionless units (f0 ~ 1e-6 s^-1)
        vort_mag = np.hypot(dv_dx - du_dy, du_dx + dv_dy) * 1.0e6

        # Smooth zero-mean non-collinear wave Stokes drift
        phase_yr = self.omega_year * time_s
        u_stokes = 0.070 * np.cos(2.0 * pi * yn) + 0.048 * np.sin(phase_yr + 0.45 * pi * xn)
        v_stokes = 0.052 * np.sin(pi * xn) * np.cos(phase_yr) + 0.040 * np.cos(pi * yn)
        stokes_speed = np.hypot(u_stokes, v_stokes)
        flow_stokes_cross = u_flow * v_stokes - v_flow * u_stokes

        # Day of year and seasonal harmonics
        doy = (time_s / SECONDS_PER_DAY) % DAYS_PER_YEAR
        sin_doy = np.sin(2.0 * pi * doy / DAYS_PER_YEAR)
        cos_doy = np.cos(2.0 * pi * doy / DAYS_PER_YEAR)

        # Synthetic thermal scalar field T and exact analytical gradients
        t_season = 2.6 * np.sin(2.0 * pi * (doy - 105.0) / DAYS_PER_YEAR)
        temp_field = 21.8 - 10.5 * yn + t_season + 1.3 * np.sin(pi * xn) * np.sin(pi * yn)
        dt_dx = (1.3 * pi * np.cos(pi * xn) * np.sin(pi * yn)) * inv_l
        dt_dy = (-10.5 + 1.3 * pi * np.sin(pi * xn) * np.cos(pi * yn)) * inv_l

        # Synthetic positive scalar field Phi and exact analytical gradients
        log_phi = 0.55 * np.cos(pi * yn) + 0.45 * np.sin(pi * xn) + 0.32 * cos_doy
        phi_field = np.exp(log_phi)
        dphi_dx = phi_field * (0.45 * pi * np.cos(pi * xn)) * inv_l
        dphi_dy = phi_field * (-0.55 * pi * np.sin(pi * yn)) * inv_l

        # Synthetic smooth photoperiod / seasonal driver
        photoperiod = 12.0 + 3.2 * (0.4 + 0.6 * np.clip(yn, 0.0, 1.0)) * np.sin(
            2.0 * pi * (doy - 80.0) / DAYS_PER_YEAR
        )

        return {
            "u_flow": u_flow,
            "v_flow": v_flow,
            "du_dx": du_dx,
            "du_dy": du_dy,
            "dv_dx": dv_dx,
            "dv_dy": dv_dy,
            "curr_speed": curr_speed,
            "vort_mag": vort_mag,
            "u_stokes": u_stokes,
            "v_stokes": v_stokes,
            "stokes_speed": stokes_speed,
            "flow_stokes_cross": flow_stokes_cross,
            "doy": doy,
            "sin_doy": sin_doy,
            "cos_doy": cos_doy,
            "T": temp_field,
            "dT_dx_clean": dt_dx,
            "dT_dy_clean": dt_dy,
            "Phi": phi_field,
            "log_phi": log_phi,
            "dPhi_dx_clean": dphi_dx,
            "dPhi_dy_clean": dphi_dy,
            "photoperiod": photoperiod,
        }


def planted_nonlinear_residual(
    flow_stokes_cross: np.ndarray,
    sin_doy: np.ndarray,
    cos_doy: np.ndarray,
    log_phi: np.ndarray,
    temp_field: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact planted smooth nonlinear residual components (in non-spatial invariant features).

    Returns per-feature additive contributions and totals (dvx_nl, dvy_nl) so glass-box
    B-spline recovery can be benchmarked quantitatively against exact ground truth.
    """
    fsc = np.asarray(flow_stokes_cross, dtype=float)
    sd = np.asarray(sin_doy, dtype=float)
    cd = np.asarray(cos_doy, dtype=float)
    lp = np.asarray(log_phi, dtype=float)
    tf = np.asarray(temp_field, dtype=float)

    # Meridional (y) genuinely nonlinear terms (quadratic seasonal + unimodal scalar optimum + sharp cross-axis S-curve)
    fy_cross = 0.052 * np.tanh(fsc / 0.009)
    fy_sin_doy = -0.052 * (sd ** 2) + 0.026
    fy_log_phi = 0.048 * np.exp(-((lp - 0.20) ** 2) / 0.28) - 0.022

    # Zonal (x) genuinely nonlinear terms (odd cos_doy harmonic orthogonal to sin_doy + thermal optimum)
    fx_cross = -0.048 * np.tanh(fsc / 0.009)
    fx_cos_doy = 0.044 * np.sin(2.4 * cd)
    fx_temp = 0.042 * np.cos((tf - 15.5) / 2.1)

    return {
        "fx_cross": fx_cross,
        "fx_cos_doy": fx_cos_doy,
        "fx_temp": fx_temp,
        "fy_cross": fy_cross,
        "fy_sin_doy": fy_sin_doy,
        "fy_log_phi": fy_log_phi,
        "dvx_nl": fx_cross + fx_cos_doy + fx_temp,
        "dvy_nl": fy_cross + fy_sin_doy + fy_log_phi,
    }


def _true_sigma_tot(
    phi_field: np.ndarray,
    temp_field: np.ndarray,
    sin_doy: np.ndarray,
    curr_speed: np.ndarray,
    vort_mag: np.ndarray,
    cfg: GroundTruthConfig,
) -> np.ndarray:
    """True additive heteroscedastic standard deviation sigma_tot(X)."""
    phi_norm = np.log1p(phi_field) / 1.5
    dt2_norm = np.minimum(((temp_field - cfg.t0_true) ** 2) / 36.0, 2.5)
    log_sig_beh = np.clip(
        cfg.log_sigma0
        + cfg.gamma_phi * phi_norm
        + cfg.gamma_dt2 * dt2_norm
        + cfg.gamma_season * sin_doy,
        -6.0,
        1.1,
    )
    var_beh = np.exp(2.0 * log_sig_beh)
    var_eul = (cfg.gamma_curr * curr_speed) ** 2 + (cfg.gamma_vort * vort_mag) ** 2
    return np.sqrt(var_beh + var_eul)


def generate_synthetic_dataset(
    n_trajectories: int = 60,
    min_days: int = 95,
    max_days: int = 135,
    seed: int = 42,
    cfg: GroundTruthConfig | None = None,
) -> TrajectoryDataset:
    """Generate synthetic 2D double-gyre Lagrangian trajectories with OU1 heteroscedastic noise.

    Trajectories have realistic irregular telemetry intervals (predominantly 1-day steps with
    occasional 2-day and 3-day gaps) so irregular-dt autocorrelation and continuous-time OU1
    propagation p_step = phi ** (dt / 86400) are exercised directly.
    """
    cfg = cfg or GroundTruthConfig()
    field_model = DoubleGyreField(cfg)
    rng = np.random.default_rng(seed)

    records: dict[str, list[np.ndarray]] = {}

    def _append(key: str, val: np.ndarray) -> None:
        records.setdefault(key, []).append(np.asarray(val))

    for tid in range(n_trajectories):
        # Sample irregular time grid spanning [min_days, max_days]
        target_span_days = float(rng.integers(min_days, max_days + 1))
        t0_day = float(rng.uniform(0.0, DAYS_PER_YEAR))
        days = [t0_day]
        while (days[-1] - t0_day) < target_span_days:
            # 82% 1-day, 13% 2-day, 5% 3-day intervals
            step_days = float(rng.choice([1.0, 2.0, 3.0], p=[0.82, 0.13, 0.05]))
            days.append(days[-1] + step_days)
        times_s = np.asarray(days, dtype=float) * SECONDS_PER_DAY
        n_steps = len(times_s)
        dt_s = np.diff(times_s)

        # Spawn inside central region of the 4000 km x 2000 km basin
        x = np.empty(n_steps, dtype=float)
        y = np.empty(n_steps, dtype=float)
        x[0] = rng.uniform(0.20 * cfg.lx_m, 0.72 * cfg.lx_m)
        y[0] = rng.uniform(0.22 * cfg.ly_m, 0.78 * cfg.ly_m)

        scale_val = float(rng.uniform(0.58, 0.98))
        vm = cfg.v0_true * (scale_val ** ALLOMETRIC_D)

        # Exact continuous-time OU1 standardized latent vectors
        zx = np.empty(n_steps, dtype=float)
        zy = np.empty(n_steps, dtype=float)
        zx[0], zy[0] = rng.standard_normal(2)
        for i in range(1, n_steps):
            p_step = cfg.phi_ou1_true ** (dt_s[i - 1] / SECONDS_PER_DAY)
            innov = np.sqrt(max(1.0 - p_step ** 2, 0.0))
            zx[i] = p_step * zx[i - 1] + innov * rng.standard_normal()
            zy[i] = p_step * zy[i - 1] + innov * rng.standard_normal()

        vx_tot = np.empty(n_steps, dtype=float)
        vy_tot = np.empty(n_steps, dtype=float)
        vx_act_true = np.empty(n_steps, dtype=float)
        vy_act_true = np.empty(n_steps, dtype=float)
        dvx_nl_arr = np.empty(n_steps, dtype=float)
        dvy_nl_arr = np.empty(n_steps, dtype=float)
        sig_true_arr = np.empty(n_steps, dtype=float)

        # Evaluate fields sequentially along the evolving trajectory
        step_fields: dict[str, np.ndarray] = {}
        for i in range(n_steps):
            f_i = field_model.evaluate(
                np.array([x[i]]), np.array([y[i]]), np.array([times_s[i]])
            )
            if i == 0:
                for k in f_i:
                    step_fields[k] = np.empty(n_steps, dtype=float)
            for k, val in f_i.items():
                step_fields[k][i] = float(val[0])

            t_val = step_fields["T"][i]
            photo_val = step_fields["photoperiod"][i]
            vy_mech = vm * (
                cfg.b0_true * ((t_val - cfg.t0_true) / cfg.t0_true)
                + (1.0 - cfg.b0_true) * ((photo_val - 12.0) / 12.0)
            )
            vx_mech = cfg.u0_true

            nl = planted_nonlinear_residual(
                step_fields["flow_stokes_cross"][i],
                step_fields["sin_doy"][i],
                step_fields["cos_doy"][i],
                step_fields["log_phi"][i],
                t_val,
            )
            dvx_nl_arr[i] = float(nl["dvx_nl"])
            dvy_nl_arr[i] = float(nl["dvy_nl"])

            sig_i = float(
                _true_sigma_tot(
                    np.array([step_fields["Phi"][i]]),
                    np.array([t_val]),
                    np.array([step_fields["sin_doy"][i]]),
                    np.array([step_fields["curr_speed"][i]]),
                    np.array([step_fields["vort_mag"][i]]),
                    cfg,
                )[0]
            )
            sig_true_arr[i] = sig_i

            vx_act_true[i] = vx_mech + dvx_nl_arr[i] + sig_i * zx[i]
            vy_act_true[i] = vy_mech + dvy_nl_arr[i] + sig_i * zy[i]

            vx_tot[i] = (
                cfg.cvo_true * step_fields["u_flow"][i]
                + cfg.alpha_true * step_fields["u_stokes"][i]
                + vx_act_true[i]
            )
            vy_tot[i] = (
                cfg.cvo_true * step_fields["v_flow"][i]
                + cfg.alpha_true * step_fields["v_stokes"][i]
                + vy_act_true[i]
            )

            if i < n_steps - 1:
                x[i + 1] = x[i] + vx_tot[i] * dt_s[i]
                y[i + 1] = y[i] + vy_tot[i] * dt_s[i]

        # Add coarse-grid mesoscale noise to observed local gradients
        dt_dx_obs = step_fields["dT_dx_clean"] + rng.normal(0.0, cfg.grad_noise_t, size=n_steps)
        dt_dy_obs = step_fields["dT_dy_clean"] + rng.normal(0.0, cfg.grad_noise_t, size=n_steps)
        dphi_dx_obs = step_fields["dPhi_dx_clean"] + rng.normal(
            0.0, cfg.grad_noise_phi, size=n_steps
        )
        dphi_dy_obs = step_fields["dPhi_dy_clean"] + rng.normal(
            0.0, cfg.grad_noise_phi, size=n_steps
        )

        # Keep first n_steps - 1 intervals where forward finite-difference velocity is observed
        sl = slice(0, n_steps - 1)
        m = n_steps - 1
        _append("traj_id", np.full(m, tid, dtype=int))
        _append("step_idx", np.arange(m, dtype=int))
        _append("time_s", times_s[sl])
        _append("dt_s", dt_s)
        _append("x", x[sl])
        _append("y", y[sl])
        _append("x_next", x[1:])
        _append("y_next", y[1:])
        _append("scale", np.full(m, scale_val, dtype=float))
        _append("vx_tot", (x[1:] - x[sl]) / dt_s)
        _append("vy_tot", (y[1:] - y[sl]) / dt_s)
        _append("vx_act_true", vx_act_true[sl])
        _append("vy_act_true", vy_act_true[sl])
        _append("dvx_nl_true", dvx_nl_arr[sl])
        _append("dvy_nl_true", dvy_nl_arr[sl])
        _append("sigma_tot_true", sig_true_arr[sl])
        _append("dT_dx", dt_dx_obs[sl])
        _append("dT_dy", dt_dy_obs[sl])
        _append("dPhi_dx", dphi_dx_obs[sl])
        _append("dPhi_dy", dphi_dy_obs[sl])
        for k, arr in step_fields.items():
            if not k.endswith("_clean"):
                _append(k, arr[sl])

    return TrajectoryDataset({k: np.concatenate(v) for k, v in records.items()})
