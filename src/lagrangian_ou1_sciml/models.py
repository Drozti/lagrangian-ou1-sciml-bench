"""Extensible physical and mechanistic velocity models for 2D Lagrangian trajectories.

All 2D models return predictions shaped (N, 2) ordered as [vx, vy] in m/s.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from .synthetic_gyre import TrajectoryDataset

ALLOMETRIC_EXPONENT = (0.831 * 2.82 - 2.0) / 3.0


def softmax(betas: np.ndarray | list[float]) -> np.ndarray:
    """Numerically stable softmax for simplex-constrained model weights."""
    arr = np.asarray(betas, dtype=float)
    shifted = arr - np.max(arr)
    exp_b = np.exp(shifted)
    return exp_b / np.sum(exp_b)


def _temp_cue(temp: np.ndarray, t0: float) -> np.ndarray:
    return (temp - t0) / t0


def _photoperiod_cue(photoperiod: np.ndarray, ref_hours: float = 12.0) -> np.ndarray:
    return (photoperiod - ref_hours) / ref_hours


@dataclass
class BaseModel(ABC):
    """Abstract base class for mechanistic and physical 2D Lagrangian velocity models."""

    name: str
    params: dict[str, Any] | None = None

    @abstractmethod
    def predict(self, data: TrajectoryDataset, params: dict[str, float]) -> np.ndarray:
        """Predict velocity array shaped (N, 2) as [vx, vy] (or (N,) for 1D models)."""


class FlowDecompositionModel(BaseModel):
    """Background Eulerian flow + wave Stokes drift decomposition: cvo * u_flow + alpha * u_stokes."""

    def predict(self, data: TrajectoryDataset, params: dict[str, float]) -> np.ndarray:
        cvo = float(params["cvo"])
        alpha = float(params["alpha"])
        vx_pred = cvo * data["u_flow"] + alpha * data["u_stokes"]
        vy_pred = cvo * data["v_flow"] + alpha * data["v_stokes"]
        return np.column_stack([vx_pred, vy_pred])


def decompose_active_velocity(
    data: TrajectoryDataset, cvo: float, alpha: float
) -> TrajectoryDataset:
    """Return a copy of data with active residual velocities (vx_act, vy_act) attached."""
    out = data.copy()
    bg_x = float(cvo) * out["u_flow"] + float(alpha) * out["u_stokes"]
    bg_y = float(cvo) * out["v_flow"] + float(alpha) * out["v_stokes"]
    out["vx_bg"] = bg_x
    out["vy_bg"] = bg_y
    out["vx_act"] = out["vx_tot"] - bg_x
    out["vy_act"] = out["vy_tot"] - bg_y
    return out


class ParsimoniousDirectModel(BaseModel):
    """Parsimonious 2D direct scalar-field and seasonal active-velocity model."""

    def predict(self, data: TrajectoryDataset, params: dict[str, float]) -> np.ndarray:
        v0 = float(params["v0"])
        t0 = float(params["t0"])
        b0 = float(params["b0"])
        u0 = float(params["u0"])

        vm = v0 * (data["scale"] ** ALLOMETRIC_EXPONENT)
        vy_pred = vm * (b0 * _temp_cue(data["T"], t0) + (1.0 - b0) * _photoperiod_cue(data["photoperiod"]))
        vx_pred = np.full_like(vy_pred, u0, dtype=float)
        return np.column_stack([vx_pred, vy_pred])


class LinearThermalModel(BaseModel):
    """Simple linear scalar-response 2D baseline."""

    def predict(self, data: TrajectoryDataset, params: dict[str, float]) -> np.ndarray:
        a = float(params["a"])
        c = float(params["c"])
        u0 = float(params["u0"])
        vy_pred = a * data["T"] + c
        vx_pred = np.full_like(vy_pred, u0, dtype=float)
        return np.column_stack([vx_pred, vy_pred])


class LocalGradientHabitatModel(BaseModel):
    """Local-gradient suitability baseline relying on noisy finite-grid spatial gradients.

    Computes composite suitability H = H_T(T) * H_Phi(Phi) and sets active velocity
    v = v_m * (1 - H) * grad(H) / ||grad(H)||. Included to demonstrate why local-gradient
    habitat formulations suffer in inverse calibration under realistic mesoscale gradient noise.
    """

    def predict(self, data: TrajectoryDataset, params: dict[str, float]) -> np.ndarray:
        v0 = float(params["v0"])
        p0 = max(float(params["p0"]), 1e-6)
        t0 = float(params["t0"])
        delta = max(float(params["delta"]), 0.5)
        t1 = t0 + delta

        temp = data["T"]
        phi_val = data["Phi"]
        scale = data["scale"]

        # Scalar suitability H_Phi = min(1, Phi / p0)
        ratio = phi_val / p0
        h_phi = np.where(ratio < 1.0, ratio, 1.0)
        dh_phi_dx = np.where(ratio < 1.0, data["dPhi_dx"] / p0, 0.0)
        dh_phi_dy = np.where(ratio < 1.0, data["dPhi_dy"] / p0, 0.0)

        # Thermal suitability H_T = exp(-2 * ((T - t1) / delta)^2) for T < t1 else 1
        diff = (temp - t1) / delta
        h_t_cold = np.exp(-2.0 * (diff ** 2))
        h_t = np.where(temp < t1, h_t_cold, 1.0)
        dh_t_factor = -4.0 * (temp - t1) / (delta ** 2) * h_t_cold
        dh_t_dx = np.where(temp < t1, dh_t_factor * data["dT_dx"], 0.0)
        dh_t_dy = np.where(temp < t1, dh_t_factor * data["dT_dy"], 0.0)

        # Product rule: grad(H_T * H_Phi) = grad(H_T)*H_Phi + H_T*grad(H_Phi)
        dh_dx = dh_t_dx * h_phi + h_t * dh_phi_dx
        dh_dy = dh_t_dy * h_phi + h_t * dh_phi_dy
        grad_norm = np.hypot(dh_dx, dh_dy)

        dir_x = np.divide(dh_dx, grad_norm, out=np.zeros_like(dh_dx), where=grad_norm > 1e-15)
        dir_y = np.divide(dh_dy, grad_norm, out=np.zeros_like(dh_dy), where=grad_norm > 1e-15)

        vm = v0 * (scale ** ALLOMETRIC_EXPONENT)
        speed = vm * (1.0 - h_t * h_phi)
        return np.column_stack([speed * dir_x, speed * dir_y])


class NullModel(BaseModel):
    """Zero-active-velocity baseline."""

    def predict(self, data: TrajectoryDataset, params: dict[str, float]) -> np.ndarray:
        return np.zeros((len(data), 2), dtype=float)
