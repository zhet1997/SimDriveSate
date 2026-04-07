"""
H5-based similarity augmentation utilities

Two-stage workflow:
1) gen-alpha: per-sample constrained sampling to produce alpha array [N,K,4]
2) apply: apply alphas to outputs (if present) and write a merged augmented H5

Constraints and q0 extraction are driven by a YAML config placed at
configs/augmentation_satellite.yml by default.

Sampling policy:
- Fixed box constraint on eta: -r <= eta <= r
- Linear strip constraints: l <= G @ eta <= u
- Rejection sampling without dynamic adjustment; if insufficient feasible
  candidates after max_trials, fallback to unconstrained (strip-wise) random
  eta within the box and print WARNING.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


import h5py  # type: ignore
import yaml  # type: ignore

from .dimensional_analysis import (
    find_orthogonal_basis,
    calculate_scaling_factors,
)

logger = logging.getLogger(__name__)


@dataclass
class SamplingConfig:
    box_range: float = 0.2
    distribution: str = "uniform"  # or "trunc_norm"
    trunc_norm_std: float = 0.1
    max_trials: int = 10
    oversample_factor: int = 3
    seed: Optional[int] = None


def build_dimensional_matrix(channel_names, dim_exponents_dict) -> Tuple[np.ndarray, List[str]]:
    """
    构建量纲矩阵 S (4 x m)
    
    Args:
        cfg: 配置字典
    
    Returns:
        S: 量纲矩阵，shape (4, m)
        channel_names: 通道名称列表
    """
    
    # 构建矩阵：每列是一个通道的量纲指数 [M, L, t, T]
    S = np.array([
        dim_exponents_dict[name] 
        for name in channel_names
    ], dtype=np.float64).T  # 转置为 (4, m)
    
    logger.info(f"量纲矩阵 S: shape={S.shape}")
    return S, channel_names


def _detect_channel_axis(arr: np.ndarray, axis_hint: str = "auto") -> Tuple[int, Tuple[int, int, int, int]]:
    """Detect channel axis and return (channel_axis, shape as NCHW).

    Supports NCHW and NHWC. If auto fails, assume channel_first.
    """
    if arr.ndim != 4:
        raise ValueError(f"inputs dataset must be 4D, got shape={arr.shape}")

    def as_nchw(axis_c: int) -> Tuple[int, Tuple[int, int, int, int]]:
        N = arr.shape[0]
        if axis_c == 1:  # NCHW
            return 1, (N, arr.shape[1], arr.shape[2], arr.shape[3])
        if axis_c == 3:  # NHWC
            return 3, (N, arr.shape[3], arr.shape[1], arr.shape[2])
        return axis_c, (N, arr.shape[1], arr.shape[2], arr.shape[3])

    if axis_hint == "channel_first":
        return as_nchw(1)
    if axis_hint == "channel_last":
        return as_nchw(3)

    # auto: try to infer by simple heuristic (prefer channel_first)
    if arr.shape[1] <= 64:  # typical channel count
        return as_nchw(1)
    if arr.shape[3] <= 64:
        return as_nchw(3)
    return as_nchw(1)


def _get_input_sample(h5: "h5py.File", sample_idx: int) -> np.ndarray:
    if h5py is None:
        raise ImportError("h5py is required: pip install h5py")
    ds = h5["inputs"]
    return ds[sample_idx]


def _reduce_spatial(x: np.ndarray, how: str) -> float:
    if how == "value":
        return float(np.asarray(x).item())
    if how == "max":
        return float(np.nanmax(x))
    if how == "mean":
        return float(np.nanmean(x))
    if how == "mean_abs":
        return float(np.nanmean(np.abs(x)))
    raise ValueError(f"Unknown reduce_spatial: {how}")



def build_dimensional_matrices(yaml_cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Build S(4xm), qmin, qmax arrays and channel names from YAML config."""
    channels_cfg = yaml_cfg["channels"]
    S_cols: List[np.ndarray] = []
    qmin_list: List[float] = []
    qmax_list: List[float] = []
    names: List[str] = []
    for ch in channels_cfg:
        names.append(ch.get("name", f"ch{len(names)}"))
        exps = np.asarray(ch.get("dim_exponents", [0, 0, 0, 0]), dtype=np.float64)
        if exps.shape != (4,):
            raise ValueError("dim_exponents must be length-4 [M,L,t,T]")
        S_cols.append(exps.reshape(4, 1))
        b = ch.get("bounds")
        if not (isinstance(b, (list, tuple)) and len(b) == 2):
            raise ValueError("bounds must be a 2-length list [min, max]")
        qmin, qmax = float(b[0]), float(b[1])
        # Safety: fix invalid bounds
        if not np.isfinite(qmin) or qmin <= 1e-6:
            logger.warning(f"qmin adjusted for {names[-1]}: {qmin} -> 1e-3")
            qmin = 1e-3
        if not np.isfinite(qmax) or qmax <= qmin:
            new_qmax = max(qmin * 10.0, 1.0)
            logger.warning(f"qmax adjusted for {names[-1]}: {b[1]} -> {new_qmax}")
            qmax = new_qmax
        qmin_list.append(qmin)
        qmax_list.append(qmax)

    S = np.concatenate(S_cols, axis=1)  # 4 x m
    qmin_arr = np.asarray(qmin_list, dtype=np.float64)
    qmax_arr = np.asarray(qmax_list, dtype=np.float64)
    return S, qmin_arr, qmax_arr, names


def _sample_eta_batch(M: int, r: float, distribution: str, std: float, rng: np.random.Generator) -> np.ndarray:
    if distribution == "uniform":
        eta = rng.uniform(low=-r, high=r, size=(M, 3))
    elif distribution == "trunc_norm":
        eta = rng.normal(loc=0.0, scale=std, size=(M, 3))
        eta = np.clip(eta, -r, r)
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    return eta.astype(np.float64)


def sample_etas_for_sample(
    S: np.ndarray,
    q0: np.ndarray,
    qmin: np.ndarray,
    qmax: np.ndarray,
    B: np.ndarray,
    sampling_cfg: SamplingConfig,
    K: int,
) -> np.ndarray:
    """Rejection sample eta (Kx3) under fixed box and strip constraints.

    If insufficient feasible samples after max_trials, fallback to unconstrained
    (strip-wise) random eta inside the box, with WARNING.
    """
    assert S.shape[0] == 4
    m = S.shape[1]
    if m != len(q0):
        raise ValueError("S columns (m) must match length of q0")

    # Build G and strip bounds in log-domain
    # B: 3x4, S: 4xm => (B @ S): 3xm, transpose => m x 3
    BS = B @ S  # 3 x m
    G = BS.T    # m x 3
    l = np.log(qmin) - np.log(q0)
    u = np.log(qmax) - np.log(q0)

    rng = np.random.default_rng(sampling_cfg.seed)
    r = float(sampling_cfg.box_range)
    overs = int(sampling_cfg.oversample_factor)

    accepted: List[np.ndarray] = []
    need = int(K)
    for _ in range(int(sampling_cfg.max_trials)):
        M = max(need, 1) * overs
        eta = _sample_eta_batch(M, r, sampling_cfg.distribution, sampling_cfg.trunc_norm_std, rng)
        # Box mask is always satisfied by construction; check strip constraints
        y = eta @ G.T  # [M, m]
        mask = np.all((y >= l) & (y <= u), axis=1)
        feas = eta[mask]
        if feas.size:
            take = min(need, len(feas))
            accepted.append(feas[:take])
            need -= take
        if need <= 0:
            break

    eta_sel = np.concatenate(accepted, axis=0) if accepted else np.empty((0, 3), dtype=np.float64)
    if len(eta_sel) < K:
        fallback = _sample_eta_batch(K - len(eta_sel), r, sampling_cfg.distribution, sampling_cfg.trunc_norm_std, rng)
        logger.warning(
            f"Fallback to unconstrained eta: accepted={len(eta_sel)}, required={K}, r={r}, trials={sampling_cfg.max_trials}"
        )
        eta_sel = np.vstack([eta_sel, fallback])

    return eta_sel.astype(np.float64)


def etas_to_alphas(etas: np.ndarray, B: np.ndarray) -> np.ndarray:
    """alpha = eta @ B, with B shape (3,4). Returns shape [K,4]."""
    if B.shape != (3, 4):
        raise ValueError("B must be shape (3,4)")
    return (etas @ B).astype(np.float64)

    


def load_alphas(path: str) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim not in (2, 3) or arr.shape[-1] != 4:
        raise ValueError("alphas must have shape [N,K,4] or [M,4]")
    return arr


def compute_scales_from_alpha(alpha: np.ndarray) -> Dict[str, float]:
    # Reuse existing stable implementation
    scales = calculate_scaling_factors(alpha.astype(np.float64))
    return {k: float(v) for k, v in scales.items()}


def apply_alpha_to_outputs(outputs: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Scale outputs (temperature fields) by temperature scale.

    Assumes outputs is an array for a single sample (e.g., HxW or CHW/NHW...);
    We apply a uniform multiplicative factor.
    """
    scales = compute_scales_from_alpha(alpha)
    temp_scale = scales.get("temperature", 1.0)
    return (outputs * temp_scale).astype(outputs.dtype)


def write_augmented_h5(
    src_h5_path: str,
    alphas: np.ndarray,
    dst_h5_path: str,
    allow_inputs_only: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if h5py is None:
        raise ImportError("h5py is required: pip install h5py")
    stats: Dict[str, Any] = {}
    with h5py.File(src_h5_path, "r") as src, h5py.File(dst_h5_path, "w") as dst:
        # Copy original groups
        grp_orig = dst.create_group("original")
        for key in src.keys():
            if key in ("original", "augmented"):
                continue
            src.copy(key, grp_orig, name=key)

        # Prepare augmented group
        grp_aug = dst.create_group("augmented")

        # Determine N and K
        if alphas.ndim == 3:
            N, K, _ = alphas.shape
        else:
            # single list of alphas across dataset; infer N from original
            if "sample_ids" in src:
                N = int(len(src["sample_ids"]))
            elif "inputs" in src:
                N = int(src["inputs"].shape[0])
            else:
                raise ValueError("Cannot infer N from source H5; provide [N,K,4] alphas")
            K = int(alphas.shape[0] // max(N, 1))
            alphas = alphas.reshape(N, K, 4)

        grp_aug.create_dataset("alpha", data=alphas.reshape(N * K, 4), compression="gzip")

        # Compute scales for all alphas
        all_scales: List[List[float]] = []
        for i in range(N):
            for k in range(K):
                sdict = compute_scales_from_alpha(alphas[i, k])
                all_scales.append([
                    sdict["mass"], sdict["length"], sdict["time"], sdict["temperature"],
                    sdict["area"], sdict["power"], sdict["power_density"], sdict["thermal_conductivity"],
                ])
        grp_aug.create_dataset(
            "scales",
            data=np.asarray(all_scales, dtype=np.float32),
            compression="gzip",
        )

        # original_sample_id mapping
        grp_aug.create_dataset(
            "original_sample_id",
            data=np.repeat(np.arange(N, dtype=np.int64), K),
            compression="gzip",
        )

        # Apply to outputs if present
        if "outputs" in src:
            out_ds = src["outputs"]
            out_shape = out_ds.shape
            # Prepare augmented outputs dataset as (N*K, ...)
            aug_shape = (N * K,) + out_shape[1:]
            aug_out = grp_aug.create_dataset("outputs", shape=aug_shape, dtype=out_ds.dtype, compression="gzip")
            write_idx = 0
            for i in range(N):
                base = out_ds[i]
                for k in range(K):
                    aug_out[write_idx] = apply_alpha_to_outputs(base, alphas[i, k])
                    write_idx += 1
        else:
            if not allow_inputs_only:
                raise KeyError("outputs dataset not found and inputs-only not allowed")
            logger.info("No outputs in source H5; wrote alpha/scales only (inputs-only mode)")

        # metadata
        meta_grp = grp_aug.create_group("metadata")
        meta_dict = metadata or {}
        meta_dict.setdefault("generation_method", "similarity_augmentation")
        for key, val in meta_dict.items():
            if isinstance(val, (str, bytes)):
                meta_grp.attrs[key] = val
            else:
                meta_grp.attrs[key] = json.dumps(val)

        stats.update({
            "N": int(N),
            "K": int(K),
            "wrote_outputs": bool("outputs" in src),
        })
    return stats


