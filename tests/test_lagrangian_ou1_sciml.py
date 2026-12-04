"""Unit and integration tests for lagrangian_ou1_sciml."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lagrangian_ou1_sciml.calibration import (
    LOG_SIGMA_MAX,
    LOG_SIGMA_MIN,
    CalibrationEngine,
    CalibrationEngineWithLogLikelihood,
    bivariate_loss,
    d2_loss,
    evaluate_heteroscedastic_cv,
    evaluate_mechanistic_baselines,
    heteroscedastic_log_likelihood,
    multistep_position_loss,
)
from lagrangian_ou1_sciml.cli import main as cli_main
from lagrangian_ou1_sciml.glassbox_sciml import (
    FORBIDDEN_SPATIAL_FEATURES,
    SAFE_GLASSBOX_FEATURES,
    PenalizedBSplineAdditive,
    extract_safe_feature_matrix,
    run_glassbox_discovery_benchmark,
)
from lagrangian_ou1_sciml.models import (
    FlowDecompositionModel,
    LocalGradientHabitatModel,
    ParsimoniousDirectModel,
    decompose_active_velocity,
    softmax,
)
from lagrangian_ou1_sciml.stochastic_ou1 import (
    cone_coverage_90,
    energy_score_2d,
    estimate_phi_from_training,
    lag_autocorrelations,
    per_trajectory_lag1,
    run_ou1_rollout_benchmark,
    simulate_ou1_ensemble,
    spread_rmse_ratio,
)
from lagrangian_ou1_sciml.synthetic_gyre import (
    SECONDS_PER_DAY,
    GroundTruthConfig,
    generate_synthetic_dataset,
)


class TestSyntheticGyreAndModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = GroundTruthConfig()
        cls.raw = generate_synthetic_dataset(n_trajectories=35, min_days=90, max_days=115, seed=7, cfg=cls.cfg)
        flow_eng = CalibrationEngine(FlowDecompositionModel("flow"), loss=d2_loss)
        _, cls.flow_p, cls.flow_r2 = flow_eng.fit(
            cls.raw, ("vx_tot", "vy_tot"), {"cvo": [1.0, (-2.0, 2.0)], "alpha": [0.2, (-2.0, 2.0)]}
        )
        cls.data = decompose_active_velocity(cls.raw, cls.flow_p["cvo"], cls.flow_p["alpha"])

    def test_flow_decomposition_recovers_coefficients(self) -> None:
        self.assertAlmostEqual(self.flow_p["cvo"], self.cfg.cvo_true, delta=0.18)
        self.assertAlmostEqual(self.flow_p["alpha"], self.cfg.alpha_true, delta=0.22)
        self.assertGreater(self.flow_r2, 0.55)

    def test_softmax_simplex_and_losses(self) -> None:
        w = softmax([1.2, -0.4, 0.3])
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=10)
        self.assertTrue(np.all(w > 0.0))

        v_true = np.column_stack([self.data["vx_act"], self.data["vy_act"]])
        self.assertAlmostEqual(bivariate_loss(v_true, v_true), 0.0, places=12)
        self.assertAlmostEqual(multistep_position_loss(v_true, v_true, self.data, ndays=10), 0.0, places=12)

    def test_parsimonious_outperforms_local_gradient_habitat(self) -> None:
        res = evaluate_mechanistic_baselines(self.data, n_splits=5)
        r2_direct = res["ParsimoniousDirectModel (L-BFGS-B)"]["oof_r2_meridional"]
        r2_powell = res["ParsimoniousDirectModel (Powell)"]["oof_r2_meridional"]
        r2_grad = res["LocalGradientHabitatModel"]["oof_r2_meridional"]

        self.assertGreater(r2_direct, r2_grad + 0.15)
        self.assertGreater(r2_powell, r2_grad + 0.15)
        self.assertLess(
            res["ParsimoniousDirectModel (L-BFGS-B)"]["oof_10d_pos_rmse_km"],
            res["LocalGradientHabitatModel"]["oof_10d_pos_rmse_km"],
        )

    def test_two_stage_log_likelihood_engine_and_clipping(self) -> None:
        eng = CalibrationEngineWithLogLikelihood(
            model=ParsimoniousDirectModel("ll_test"),
            loss=d2_loss,
            noise=heteroscedastic_log_likelihood,
            noise_eulerian=True,
        )
        res, params, _ = eng.fit(
            self.data,
            ("vx_act", "vy_act"),
            {
                "v0": [0.5, (0.01, 2.0)],
                "t0": [15.0, (10.0, 22.0)],
                "b0": [0.5, (0.0, 1.0)],
                "u0": [0.02, (-1.0, 1.0)],
                "log_sigma": [-2.5, (LOG_SIGMA_MIN, LOG_SIGMA_MAX)],
                "gamma_phi": [0.0, (-3.0, 3.0)],
                "gamma_t": [0.0, (-3.0, 3.0)],
                "gamma_s": [0.0, (-3.0, 3.0)],
            },
        )
        self.assertTrue(np.isfinite(res.fun))
        self.assertGreaterEqual(params["log_sigma"], LOG_SIGMA_MIN)
        self.assertLessEqual(params["log_sigma"], LOG_SIGMA_MAX)
        self.assertGreater(params["gamma_curr"], 0.05)

    def test_heteroscedastic_cv_beats_homoscedastic(self) -> None:
        het = evaluate_heteroscedastic_cv(self.data, n_splits=5)
        full_row = [r for r in het["models"] if "Additive Full" in r["name"]][0]
        self.assertGreater(full_row["delta_nll_total"], 60.0)
        self.assertLess(full_row["ttest_p"], 1e-2)
        self.assertGreater(full_row["trajectories_improved_pct"], 65.0)


class TestOU1DiagnosticsAndRollouts(unittest.TestCase):
    def test_irregular_dt_autocorrelation_guard(self) -> None:
        """Irregular time steps must only pair observations with |dt_days - lag| < 0.5."""
        rng = np.random.default_rng(123)
        phi_true = 0.70
        traj_ids, times_s, vals = [], [], []
        for tid in range(30):
            days = [0.0]
            for _ in range(120):
                days.append(days[-1] + float(rng.choice([1.0, 2.0, 3.0], p=[0.75, 0.18, 0.07])))
            t = np.asarray(days) * SECONDS_PER_DAY
            z = np.empty(len(t))
            z[0] = rng.standard_normal()
            for i in range(1, len(t)):
                p = phi_true ** ((t[i] - t[i - 1]) / SECONDS_PER_DAY)
                z[i] = p * z[i - 1] + np.sqrt(1.0 - p ** 2) * rng.standard_normal()
            traj_ids.append(np.full(len(t), tid, dtype=int))
            times_s.append(t)
            vals.append(z)

        tids = np.concatenate(traj_ids)
        ts = np.concatenate(times_s)
        r = np.concatenate(vals)

        acf = lag_autocorrelations(tids, ts, r, max_lag=5)
        self.assertAlmostEqual(float(acf[0]), phi_true, delta=0.05)
        self.assertAlmostEqual(float(acf[1]), phi_true ** 2, delta=0.06)
        self.assertAlmostEqual(float(acf[2]), phi_true ** 3, delta=0.07)

        per_t = per_trajectory_lag1(tids, ts, r, lag=1)
        self.assertEqual(len(per_t), 30)
        self.assertGreater(float(np.mean(per_t)), 0.55)

    def test_ou1_simulator_and_proper_scoring(self) -> None:
        rng = np.random.default_rng(99)
        dt_s = np.full(40, SECONDS_PER_DAY)
        vx = np.full(40, 0.1)
        vy = np.full(40, 0.05)
        sig = np.full(40, 0.08)

        wn_x, wn_y = simulate_ou1_ensemble(0.0, 0.0, dt_s, vx, vy, sig, phi=0.0, n_members=150, rng=rng)
        ou_x, ou_y = simulate_ou1_ensemble(0.0, 0.0, dt_s, vx, vy, sig, phi=0.65, n_members=150, rng=rng)
        # Positive persistence increases endpoint dispersion significantly relative to white noise
        self.assertGreater(float(np.std(ou_x[:, -1])), 1.5 * float(np.std(wn_x[:, -1])))
        self.assertGreater(float(np.std(ou_y[:, -1])), 1.5 * float(np.std(wn_y[:, -1])))

        # Calibrated synthetic ensemble should have ~90% cone coverage and Spread/RMSE near 1.0
        k_traj = 200
        truth = rng.normal(0.0, 10.0, size=(k_traj, 2))
        ens = rng.normal(0.0, 10.0, size=(k_traj, 120, 2))
        sr = spread_rmse_ratio(ens, truth)
        cov = cone_coverage_90(ens, truth)
        es = energy_score_2d(ens, truth)
        self.assertAlmostEqual(sr["spread_rmse_ratio"], 1.0, delta=0.15)
        self.assertGreater(cov, 82.0)
        self.assertLess(cov, 97.0)
        self.assertGreater(es, 0.0)

    def test_ou1_beats_white_noise_on_held_out_rollouts(self) -> None:
        raw = generate_synthetic_dataset(n_trajectories=35, min_days=90, max_days=115, seed=11)
        flow_eng = CalibrationEngine(FlowDecompositionModel("f"), loss=d2_loss)
        _, fp, _ = flow_eng.fit(raw, ("vx_tot", "vy_tot"), {"cvo": [1.0, (-2, 2)], "alpha": [0.2, (-2, 2)]})
        data = decompose_active_velocity(raw, fp["cvo"], fp["alpha"])

        out = run_ou1_rollout_benchmark(data, horizons_days=(30, 60), n_members=80, n_splits=5, seed=11)
        self.assertGreater(out["phi_hat_mean"], 0.45)
        for h_key in ("30d", "60d"):
            ou = out["horizons"][h_key]["ou1"]
            wn = out["horizons"][h_key]["white_noise"]
            self.assertLess(ou["energy_score_km"], wn["energy_score_km"])
            self.assertGreater(ou["cone_coverage_90_pct"], wn["cone_coverage_90_pct"] + 15.0)
            self.assertLess(abs(ou["spread_rmse_ratio"] - 1.0), abs(wn["spread_rmse_ratio"] - 1.0))


class TestGlassBoxSciML(unittest.TestCase):
    def test_strict_spatial_feature_guard(self) -> None:
        raw = generate_synthetic_dataset(n_trajectories=10, min_days=40, max_days=50, seed=3)
        self.assertTrue(set(SAFE_GLASSBOX_FEATURES).isdisjoint(FORBIDDEN_SPATIAL_FEATURES))
        for bad in ("x", "y", "u_flow", "v_flow", "u_stokes", "v_stokes"):
            with self.assertRaises(ValueError):
                extract_safe_feature_matrix(raw, feature_names=("sin_doy", bad))

    def test_penalized_bspline_recovers_nonlinear_1d_function(self) -> None:
        rng = np.random.default_rng(5)
        x = rng.uniform(-2.0, 2.0, size=(600, 2))
        y = 0.5 * np.tanh(1.5 * x[:, 0]) - 0.3 * (x[:, 1] ** 2) + rng.normal(0.0, 0.05, size=600)
        mdl = PenalizedBSplineAdditive(n_knots=8, lam=15.0).fit(x, y)
        grid = np.linspace(-1.8, 1.8, 80)
        eff0 = mdl.partial_effect(0, grid)
        truth0 = 0.5 * np.tanh(1.5 * grid)
        truth0 -= np.mean(truth0)
        self.assertGreater(float(np.corrcoef(eff0, truth0)[0, 1]), 0.98)

    def test_glassbox_bspline_beats_ridge_and_recovers_planted_curves(self) -> None:
        raw = generate_synthetic_dataset(n_trajectories=35, min_days=85, max_days=105, seed=19)
        gb = run_glassbox_discovery_benchmark(raw, n_splits=5, seed=19)
        bs_r2 = gb["models"]["HybridPenalizedBSpline"]["residual_r2_2d"]
        ridge_r2 = gb["models"]["HybridLinearRidge"]["residual_r2_2d"]
        self.assertGreater(bs_r2, ridge_r2 + 0.008)
        self.assertGreater(gb["recovery_curves"]["vy_flow_stokes_cross"]["pearson_r"], 0.90)
        self.assertGreater(gb["recovery_curves"]["vx_cos_doy"]["pearson_r"], 0.90)


class TestCLIIntegration(unittest.TestCase):
    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            fig_dir = Path(tmp) / "fig"
            code = cli_main(
                [
                    "--seed",
                    "42",
                    "--n-trajectories",
                    "25",
                    "--n-members",
                    "40",
                    "--out-dir",
                    str(out_dir),
                    "--fig-dir",
                    str(fig_dir),
                ]
            )
            self.assertEqual(code, 0)
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.exists())
            self.assertTrue((fig_dir / "ou1_diagnostics.png").exists())
            self.assertTrue((fig_dir / "glassbox_discovery.png").exists())
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertIn("ou1_diagnostics_and_rollouts", payload)
            self.assertIn("glassbox_sciml_nested_cv", payload)


if __name__ == "__main__":
    unittest.main()
