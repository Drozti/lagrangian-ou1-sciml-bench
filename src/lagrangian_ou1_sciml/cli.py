"""Command-line entry point for the synthetic 2D Lagrangian OU1 + glass-box SciML benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

from .calibration import (
    CalibrationEngine,
    CalibrationEngineWithLogLikelihood,
    d2_loss,
    evaluate_heteroscedastic_cv,
    evaluate_mechanistic_baselines,
    heteroscedastic_log_likelihood,
)
from .glassbox_sciml import run_glassbox_discovery_benchmark
from .models import FlowDecompositionModel, ParsimoniousDirectModel, decompose_active_velocity
from .stochastic_ou1 import CHI2_2DOF_90, run_ou1_rollout_benchmark
from .synthetic_gyre import GroundTruthConfig, generate_synthetic_dataset


def _add_cov_ellipse(
    ax: plt.Axes,
    points_xy: np.ndarray,
    edgecolor: str,
    facecolor: str,
    label: str,
    linestyle: str = "-",
) -> None:
    """Draw the 90% Mahalanobis confidence ellipse of 2D ensemble endpoints."""
    mean = np.mean(points_xy, axis=0)
    cov = np.cov(points_xy, rowvar=False) + 1e-6 * np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1e-9)
    eigvecs = eigvecs[:, order]
    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    width = 2.0 * float(np.sqrt(CHI2_2DOF_90 * eigvals[0]))
    height = 2.0 * float(np.sqrt(CHI2_2DOF_90 * eigvals[1]))
    ell = Ellipse(
        xy=(float(mean[0]), float(mean[1])),
        width=width,
        height=height,
        angle=angle,
        edgecolor=edgecolor,
        facecolor=facecolor,
        linewidth=2.0,
        linestyle=linestyle,
        alpha=0.9,
        label=label,
        zorder=6,
    )
    ax.add_patch(ell)


def _plot_ou1_diagnostics(
    out_path: Path,
    het_res: dict[str, Any],
    ou1_res: dict[str, Any],
) -> None:
    """Generate 2x2 diagnostic figure for OU1 persistence, heteroscedastic NLL, and 60d cone."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=180)
    plt.rcParams.update({"font.size": 9.5})

    # (a) Residual lag autocorrelation (lags 1..20) + OU1 exponential decay
    ax = axes[0, 0]
    lags = np.arange(1, len(ou1_res["acf_x"]) + 1)
    phi_hat = ou1_res["phi_hat_mean"]
    ax.plot(lags, ou1_res["acf_x"], "o-", color="#1d4ed8", lw=1.8, ms=4.5, label=r"OOF residual $r_x$")
    ax.plot(lags, ou1_res["acf_y"], "s-", color="#d97706", lw=1.8, ms=4.5, label=r"OOF residual $r_y$")
    ax.plot(
        lags,
        phi_hat ** lags,
        "--",
        color="#111827",
        lw=2.0,
        label=rf"OU1 decay $\hat{{\phi}}^k$ ($\hat{{\phi}}={phi_hat:.2f}$)",
    )
    ax.axhline(0.0, color="#6b7280", ls=":", lw=1.2, label="White-Noise baseline (0)")
    ax.set_title("(a) Irregular-dt Residual Autocorrelation (Lags 1-20)", fontweight="bold")
    ax.set_xlabel("Lag k (days, |dt - k| < 0.5 d)")
    ax.set_ylabel("Autocorrelation")
    ax.set_xticks(lags[::2])
    ax.set_ylim(-0.15, 0.85)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # (b) Per-trajectory lag-1 autocorrelation distribution
    ax = axes[0, 1]
    bins = np.linspace(0.0, 1.0, 21)
    pt_x = ou1_res["per_traj_lag1_x"]
    pt_y = ou1_res["per_traj_lag1_y"]
    ax.hist(pt_x, bins=bins, alpha=0.55, color="#1d4ed8", edgecolor="#1e3a8a", label=rf"$r_x$ (mean={np.mean(pt_x):.2f})")
    ax.hist(pt_y, bins=bins, alpha=0.50, color="#d97706", edgecolor="#92400e", label=rf"$r_y$ (mean={np.mean(pt_y):.2f})")
    ax.axvline(float(np.mean(pt_x)), color="#1d4ed8", ls="--", lw=1.8)
    ax.axvline(float(np.mean(pt_y)), color="#d97706", ls="--", lw=1.8)
    ax.set_title(f"(b) Per-Trajectory Lag-1 Persistence (N={len(pt_x)} tracks)", fontweight="bold")
    ax.set_xlabel(r"Per-trajectory lag-1 autocorrelation ($\phi_i$)")
    ax.set_ylabel("Number of trajectories")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    # (c) 5-fold GroupKFold heteroscedastic variance Delta-NLL
    ax = axes[1, 0]
    m_rows = het_res["models"]
    labels = [
        r["name"]
        .replace("Behavioral (Phi + (T-t0)^2 + sin)", "Behavioral\n(Phi + dT^2 + sin)")
        .replace("Eulerian (curr_speed^2 + vort_mag^2)", "Eulerian\n(KE + vort^2)")
        .replace("Additive Full (Behavioral + Eulerian)", "Additive Full\n(Beh + Eul)")
        for r in m_rows
    ]
    deltas = [r["delta_nll_total"] for r in m_rows]
    colors = ["#64748b", "#64748b", "#64748b", "#0284c7", "#0d9488", "#1d4ed8"]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, deltas, color=colors, edgecolor="#0f172a", height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#111827", lw=1.0)
    span = max(max(deltas) - min(min(deltas), 0.0), 1.0)
    for bar, r in zip(bars, m_rows):
        x_val = bar.get_width()
        x_txt = max(x_val, 0.0) + span * 0.025
        ax.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2.0,
            f"{x_val:+.0f} ({r['trajectories_improved_pct']:.0f}% up)",
            va="center",
            fontsize=8.2,
        )
    x_min = min(0.0, min(deltas) - span * 0.08)
    ax.set_xlim(x_min, max(deltas) + span * 0.34)
    ax.set_title(r"(c) 5-Fold GroupKFold $\Delta$NLL vs Homoscedastic $\sigma_0$", fontweight="bold")
    ax.set_xlabel(r"Held-out $\Delta$NLL total (higher is better)")
    ax.grid(True, axis="x", ls="--", alpha=0.35)

    # (d) Representative held-out 60-day 2D ensemble rollout (OU1 vs White-Noise)
    ax = axes[1, 1]
    sample = ou1_res["sample_rollout_60d"]
    if sample is not None:
        # Plot a subset of OU1 trajectories for clarity
        for m in range(min(30, len(sample["ou1_x_km"]))):
            ax.plot(
                sample["ou1_x_km"][m],
                sample["ou1_y_km"][m],
                color="#93c5fd",
                alpha=0.28,
                lw=0.9,
                zorder=2,
            )
        ax.plot(
            sample["obs_x_km"],
            sample["obs_y_km"],
            "-",
            color="#111827",
            lw=2.4,
            label="True held-out track (60d)",
            zorder=8,
        )
        ax.scatter(
            [sample["obs_x_km"][0]],
            [sample["obs_y_km"][0]],
            color="#10b981",
            edgecolor="black",
            s=55,
            zorder=9,
            label="Start (t=0)",
        )
        ax.scatter(
            [sample["obs_x_km"][-1]],
            [sample["obs_y_km"][-1]],
            color="#dc2626",
            edgecolor="black",
            marker="X",
            s=75,
            zorder=10,
            label="True 60d endpoint",
        )
        wn_end = np.column_stack([sample["wn_x_km"][:, -1], sample["wn_y_km"][:, -1]])
        ou_end = np.column_stack([sample["ou1_x_km"][:, -1], sample["ou1_y_km"][:, -1]])
        _add_cov_ellipse(ax, ou_end, edgecolor="#1d4ed8", facecolor="#bfdbfe", label="OU1 90% cone")
        _add_cov_ellipse(
            ax,
            wn_end,
            edgecolor="#dc2626",
            facecolor="none",
            label="White-Noise 90% cone",
            linestyle="--",
        )

    ax.autoscale_view()
    y_lo, y_hi = ax.get_ylim()
    y_span = max(y_hi - y_lo, 1.0)
    ax.set_ylim(y_lo - 0.24 * y_span, y_hi + 0.14 * y_span)

    h60 = ou1_res["horizons"]["60d"]
    ax.text(
        0.98,
        0.97,
        f"60d OOF (M={h60['n_members']}): OU1 ES={h60['ou1']['energy_score_km']:.0f} km, "
        f"Cov90={h60['ou1']['cone_coverage_90_pct']:.0f}%\n"
        f"WN ES={h60['white_noise']['energy_score_km']:.0f} km, "
        f"Cov90={h60['white_noise']['cone_coverage_90_pct']:.0f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cbd5e1"},
    )
    ax.set_title("(d) Held-Out 60-Day 2D Ensemble Rollout (OU1 vs WN)", fontweight="bold")
    ax.set_xlabel("x position (km)")
    ax.set_ylabel("y position (km)")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.92, ncol=2)

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_glassbox_discovery(out_path: Path, gb_res: dict[str, Any]) -> None:
    """Generate 2x2 figure showing nested CV residual gain and glass-box B-spline curve recovery."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    plt.rcParams.update({"font.size": 9.5})

    # (a) Nested 5-fold GroupKFold residual R^2 & RMSE comparison
    ax = axes[0, 0]
    order = ["PhysicsPriorOnly", "HybridLinearRidge", "HybridRandomForest", "HybridPenalizedBSpline"]
    short_names = ["Physics\nPrior", "Hybrid\nLinear Ridge", "Hybrid\nRandom Forest", "Hybrid\nPenalized B-Spline"]
    res_r2 = [gb_res["models"][k]["residual_r2_2d"] for k in order]
    res_rmse = [gb_res["models"][k]["residual_rmse_2d_mps"] for k in order]
    bar_colors = ["#94a3b8", "#64748b", "#d97706", "#1d4ed8"]
    x_pos = np.arange(len(order))
    bars = ax.bar(x_pos, res_r2, color=bar_colors, edgecolor="#0f172a", width=0.58)
    ax.axhline(0.0, color="#111827", lw=1.0)
    for bar, r2v, rmv in zip(bars, res_r2, res_rmse):
        r2_disp = 0.0 if abs(r2v) < 5e-4 else r2v
        y_txt = max(r2v, 0.0) + max(max(res_r2) * 0.03, 0.008)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_txt,
            f"R²={r2_disp:+.3f}\n({rmv:.4f} m/s)" if r2_disp != 0.0 else f"R²=0.000\n({rmv:.4f} m/s)",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, fontsize=8.8)
    ax.set_ylim(min(min(res_r2) - 0.03, -0.02), max(res_r2) * 1.28 + 0.02)
    ax.set_title("(a) Nested 5-Fold GroupKFold Residual Discovery (No Raw x,y,u,v)", fontweight="bold")
    ax.set_ylabel(r"Held-out Residual $R^2$ (2D)")
    ax.grid(True, axis="y", ls="--", alpha=0.35)

    # (b, c, d) Glass-box 1D partial dependence curves vs planted ground truth
    panels = [
        (
            axes[0, 1],
            "vy_flow_stokes_cross",
            "(b) Recovered Cross-Axis Stokes/Flow Effect on vy",
            r"$\mathbf{u}_{\mathrm{flow}} \times \mathbf{u}_{\mathrm{stokes}}$ ($\mathrm{m}^2/\mathrm{s}^2$)",
        ),
        (
            axes[1, 0],
            "vy_sin_doy",
            "(c) Recovered Nonlinear Seasonal Harmonic on vy",
            r"$\sin(2\pi\,\mathrm{doy}/365.25)$",
        ),
        (
            axes[1, 1],
            "vy_log_phi",
            "(d) Recovered Scalar-Field Optimum on vy",
            r"$\log(\Phi)$",
        ),
    ]
    for ax, key, title, xlabel in panels:
        c = gb_res["recovery_curves"][key]
        ax.plot(c["grid"], c["truth"], "--", color="#111827", lw=2.3, label="Planted nonlinear truth")
        ax.plot(
            c["grid"],
            c["estimated"],
            "-",
            color="#1d4ed8",
            lw=2.4,
            label=f"Penalized B-Spline (r = {c['pearson_r']:.3f})",
        )
        ax.axhline(0.0, color="#9ca3af", ls=":", lw=1.0)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"Centered partial effect $\Delta \hat{v}_y$ (m/s)")
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.5, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_benchmark(
    seed: int = 42,
    n_trajectories: int = 60,
    n_members: int = 120,
    out_dir: Path = Path("results"),
    fig_dir: Path = Path("docs/figures"),
) -> dict[str, Any]:
    """Run the complete end-to-end synthetic 2D Lagrangian OU1 + glass-box SciML benchmark."""
    cfg = GroundTruthConfig()
    raw_data = generate_synthetic_dataset(n_trajectories=n_trajectories, seed=seed, cfg=cfg)

    # 1. Background flow + wave Stokes drift decomposition
    flow_model = FlowDecompositionModel("flow_decomp")
    flow_engine = CalibrationEngine(model=flow_model, loss=d2_loss, optimiser="L-BFGS-B")
    _, flow_params, flow_r2 = flow_engine.fit(
        raw_data,
        output_var=("vx_tot", "vy_tot"),
        initial_params={"cvo": [1.0, (-2.0, 2.0)], "alpha": [0.2, (-2.0, 2.0)]},
    )
    data = decompose_active_velocity(raw_data, flow_params["cvo"], flow_params["alpha"])

    # Also fit two-stage CalibrationEngineWithLogLikelihood on full data as reference check
    ll_engine = CalibrationEngineWithLogLikelihood(
        model=ParsimoniousDirectModel("direct_ll"),
        loss=d2_loss,
        optimiser="L-BFGS-B",
        noise=heteroscedastic_log_likelihood,
        noise_eulerian=True,
    )
    _, ll_params, ll_r2 = ll_engine.fit(
        data,
        output_var=("vx_act", "vy_act"),
        initial_params={
            "v0": [0.5, (0.01, 2.0)],
            "t0": [15.0, (10.0, 22.0)],
            "b0": [0.5, (0.0, 1.0)],
            "u0": [0.02, (-1.0, 1.0)],
            "log_sigma": [-2.5, (-6.0, 1.1)],
            "gamma_phi": [0.0, (-3.0, 3.0)],
            "gamma_t": [0.0, (-3.0, 3.0)],
            "gamma_s": [0.0, (-3.0, 3.0)],
        },
    )

    # 2. Mechanistic baseline 5-fold GroupKFold comparison
    mech_res = evaluate_mechanistic_baselines(data, n_splits=5)

    # 3. Additive heteroscedastic variance sigma(X) 5-fold GroupKFold comparison
    het_res = evaluate_heteroscedastic_cv(data, n_splits=5)

    # 4. OU1 vs White-Noise 30d & 60d held-out ensemble rollout benchmark (M = 120)
    ou1_res = run_ou1_rollout_benchmark(
        data, horizons_days=(30, 60), n_members=n_members, n_splits=5, seed=seed
    )

    # 5. Leakage-free nested 5-fold GroupKFold glass-box Penalized B-Spline residual discovery
    gb_res = run_glassbox_discovery_benchmark(raw_data, n_splits=5, seed=seed)

    # Generate diagnostic plots
    fig_dir.mkdir(parents=True, exist_ok=True)
    ou1_fig_path = fig_dir / "ou1_diagnostics.png"
    gb_fig_path = fig_dir / "glassbox_discovery.png"
    _plot_ou1_diagnostics(ou1_fig_path, het_res, ou1_res)
    _plot_glassbox_discovery(gb_fig_path, gb_res)

    # Assemble JSON-serializable summary
    summary: dict[str, Any] = {
        "seed": seed,
        "dataset": {
            "n_trajectories": int(len(data.unique_trajectories())),
            "n_observations": int(len(data)),
            "frac_1d_steps": float(np.mean(np.abs(data["dt_s"] / 86400.0 - 1.0) < 0.1)),
            "ground_truth": {
                "cvo": cfg.cvo_true,
                "alpha": cfg.alpha_true,
                "v0": cfg.v0_true,
                "t0": cfg.t0_true,
                "b0": cfg.b0_true,
                "u0": cfg.u0_true,
                "phi_ou1": cfg.phi_ou1_true,
            },
        },
        "flow_decomposition": {
            "cvo_est": flow_params["cvo"],
            "alpha_est": flow_params["alpha"],
            "r2_total": flow_r2,
        },
        "two_stage_log_likelihood_fit": {
            "r2_active": ll_r2,
            "params": ll_params,
        },
        "mechanistic_baselines_cv": mech_res,
        "heteroscedastic_variance_cv": {
            "n_obs": het_res["n_obs"],
            "n_trajectories": het_res["n_trajectories"],
            "homoscedastic_sigma_mps": het_res["homoscedastic_sigma_mps"],
            "models": het_res["models"],
        },
        "ou1_diagnostics_and_rollouts": {
            "phi_hat_mean": ou1_res["phi_hat_mean"],
            "phi_hat_std": ou1_res["phi_hat_std"],
            "acf_x_lags_1_to_10": [float(v) for v in ou1_res["acf_x"][:10]],
            "acf_y_lags_1_to_10": [float(v) for v in ou1_res["acf_y"][:10]],
            "per_traj_lag1_x_mean": float(np.mean(ou1_res["per_traj_lag1_x"])),
            "per_traj_lag1_y_mean": float(np.mean(ou1_res["per_traj_lag1_y"])),
            "horizons": ou1_res["horizons"],
        },
        "glassbox_sciml_nested_cv": {
            "n_obs": gb_res["n_obs"],
            "features": gb_res["features"],
            "models": gb_res["models"],
            "bspline_selected_cfg": gb_res["bspline_selected_cfg"],
            "curve_recovery": {
                k: {
                    "feature": v["feature"],
                    "pearson_r": v["pearson_r"],
                    "curve_rmse_mps": v["curve_rmse_mps"],
                }
                for k, v in gb_res["recovery_curves"].items()
            },
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    ds = summary["dataset"]
    fd = summary["flow_decomposition"]
    print(
        f"Dataset: {ds['n_trajectories']} trajectories, {ds['n_observations']} steps "
        f"({100.0 * ds['frac_1d_steps']:.1f}% 1-day steps)"
    )
    print(
        f"Flow decomposition: cvo={fd['cvo_est']:.4f} (true {ds['ground_truth']['cvo']:.2f}), "
        f"alpha={fd['alpha_est']:.4f} (true {ds['ground_truth']['alpha']:.2f}), R2={fd['r2_total']:.4f}"
    )

    print("\n--- 5-Fold GroupKFold Mechanistic Baselines ---")
    for name, m in summary["mechanistic_baselines_cv"].items():
        print(
            f"  {name:<35} | R2_y={m['oof_r2_meridional']:+.4f} | RMSE_2D={m['oof_rmse_2d_mps']:.4f} m/s | "
            f"Dir={m['oof_dir_acc_pct']:.1f}% | 10d_Pos_RMSE={m['oof_10d_pos_rmse_km']:.1f} km"
        )

    print("\n--- 5-Fold GroupKFold Heteroscedastic Variance sigma(X) ---")
    for m in summary["heteroscedastic_variance_cv"]["models"]:
        print(
            f"  {m['name']:<40} | dNLL={m['delta_nll_total']:+7.1f} | "
            f"p_t={m['ttest_p']:.2e} | up={m['trajectories_improved_pct']:5.1f}% | "
            f"sigma(5-95%)={m['sigma_q05_mps']:.3f}-{m['sigma_q95_mps']:.3f} m/s"
        )

    ou = summary["ou1_diagnostics_and_rollouts"]
    print(
        f"\n--- OU1 vs White-Noise Held-Out Rollouts (phi_hat={ou['phi_hat_mean']:.3f} "
        f"+/- {ou['phi_hat_std']:.3f}, true={ds['ground_truth']['phi_ou1']:.2f}) ---"
    )
    for h_key, h_val in ou["horizons"].items():
        for m_name in ("white_noise", "ou1"):
            r = h_val[m_name]
            print(
                f"  {h_key} {m_name:<11} | ES={r['energy_score_km']:6.1f} km | "
                f"Spread/RMSE={r['spread_rmse_ratio']:.2f} | "
                f"Cov90={r['cone_coverage_90_pct']:5.1f}% | "
                f"MedMeanDrift={r['median_mean_drift_km']:5.1f} km"
            )

    print("\n--- Nested 5-Fold GroupKFold Glass-Box Residual Discovery ---")
    for name, m in summary["glassbox_sciml_nested_cv"]["models"].items():
        print(
            f"  {name:<24} | Total_R2={m['total_r2_2d']:.4f} | Res_R2={m['residual_r2_2d']:+.4f} | "
            f"Res_RMSE={m['residual_rmse_2d_mps']:.4f} m/s"
        )
    print("  B-Spline planted curve recovery (Pearson r):")
    for k, v in summary["glassbox_sciml_nested_cv"]["curve_recovery"].items():
        print(f"    {k:<22} : r={v['pearson_r']:.3f}, rmse={v['curve_rmse_mps']:.4f} m/s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthetic 2D Lagrangian OU1 heteroscedastic dynamics & B-spline SciML benchmark."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--n-trajectories", type=int, default=60, help="Number of synthetic trajectories (default: 60)."
    )
    parser.add_argument(
        "--n-members", type=int, default=120, help="Ensemble members per rollout (default: 120)."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="JSON output directory.")
    parser.add_argument(
        "--fig-dir", type=Path, default=Path("docs/figures"), help="Figure output directory."
    )
    args = parser.parse_args(argv)

    summary = run_benchmark(
        seed=args.seed,
        n_trajectories=args.n_trajectories,
        n_members=args.n_members,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
