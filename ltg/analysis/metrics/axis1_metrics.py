import numpy as np
from typing import Dict, Tuple

from ..types import MetricDirection
from .axis1_cache import TrajectoryCache


def scalar_metrics_from_cache(
    C: TrajectoryCache,
    eps: float = 1e-12,
    disp_min: float = 1e-6,
    ang_min: float = 1e-3,
) -> Tuple[Dict[str, np.ndarray], Dict[str, MetricDirection]]:
    N, L = C.norms.shape
    scores = {}
    directions = {}

    Z_mag = C.Z_mag
    Z_ang = C.Z_ang
    path_length = np.sum(C.speed, axis=1).astype(np.float32)

    scores["z_mag"] = Z_mag
    directions["z_mag"] = MetricDirection.HIGHER_BETTER

    scores["z_ang"] = Z_ang
    directions["z_ang"] = MetricDirection.LOWER_BETTER

    if L > 1:
        valid_disp = Z_mag > disp_min
        valid_ang = Z_ang > ang_min
        valid_coe = valid_disp & valid_ang

        n_steps = L - 1
        sum_speed = path_length
        sum_angle = np.sum(C.state_angle, axis=1).astype(np.float32)

        scores["path_length"] = path_length
        directions["path_length"] = MetricDirection.HIGHER_BETTER

        if n_steps > 0:
            scores["mean_step_mag"] = (sum_speed / n_steps).astype(np.float32)
            directions["mean_step_mag"] = MetricDirection.HIGHER_BETTER

            scores["mean_step_ang"] = (sum_angle / n_steps).astype(np.float32)
            directions["mean_step_ang"] = MetricDirection.LOWER_BETTER

        mag_norm_mean = np.full(N, np.nan, dtype=np.float32)
        ang_norm_mean = np.full(N, np.nan, dtype=np.float32)

        if n_steps > 0:
            mag_norm_mean[valid_disp] = sum_speed[valid_disp] / (Z_mag[valid_disp] * n_steps)
            ang_norm_mean[valid_ang] = sum_angle[valid_ang] / (Z_ang[valid_ang] * n_steps)

        scores["mag_norm_mean"] = mag_norm_mean
        directions["mag_norm_mean"] = MetricDirection.HIGHER_BETTER

        scores["ang_norm_mean"] = ang_norm_mean
        directions["ang_norm_mean"] = MetricDirection.LOWER_BETTER

        coe_r = np.full(N, np.nan, dtype=np.float32)
        coe_r[valid_coe] = mag_norm_mean[valid_coe] - ang_norm_mean[valid_coe]
        scores["coe_r"] = coe_r
        directions["coe_r"] = MetricDirection.HIGHER_BETTER

        sum_speed_cos = (C.ps_speed_cos[:, -1] - C.ps_speed_cos[:, 0]).astype(np.float32)
        sum_speed_sin = (C.ps_speed_sin[:, -1] - C.ps_speed_sin[:, 0]).astype(np.float32)
        coe_c = np.full(N, np.nan, dtype=np.float32)
        if n_steps > 0 and np.any(valid_disp):
            x = sum_speed_cos[valid_disp] / (Z_mag[valid_disp] * n_steps)
            y = sum_speed_sin[valid_disp] / (Z_mag[valid_disp] * n_steps)
            coe_c[valid_disp] = np.sqrt(x ** 2 + y ** 2)
        scores["coe_c"] = coe_c
        directions["coe_c"] = MetricDirection.HIGHER_BETTER

        valid_path = path_length > eps
        efficiency = np.full(N, np.nan, dtype=np.float32)
        efficiency[valid_path] = Z_mag[valid_path] / path_length[valid_path]
        scores["efficiency"] = efficiency
        directions["efficiency"] = MetricDirection.HIGHER_BETTER

    final_norm = C.norms[:, -1]
    mean_norm = np.mean(C.norms, axis=1).astype(np.float32)
    initial_norm = C.norms[:, 0]

    ndr = mean_norm / (final_norm + eps)
    scores["ndr"] = ndr.astype(np.float32)
    directions["ndr"] = MetricDirection.HIGHER_BETTER

    if L >= 2:
        ndr_last2 = (C.norms[:, -2] - C.norms[:, -1]) / (final_norm + eps)
        scores["ndr_last2"] = ndr_last2.astype(np.float32)
        directions["ndr_last2"] = MetricDirection.HIGHER_BETTER

    norm_ratio = final_norm / (initial_norm + eps)
    scores["norm_ratio"] = norm_ratio.astype(np.float32)
    directions["norm_ratio"] = MetricDirection.HIGHER_BETTER

    if L > 1:
        norm_cv = np.std(C.norms, axis=1) / (mean_norm + eps)
        scores["norm_cv"] = norm_cv.astype(np.float32)
        directions["norm_cv"] = MetricDirection.LOWER_BETTER

        norm_drift_signed = (final_norm - initial_norm) / (mean_norm + eps)
        scores["norm_drift_signed"] = norm_drift_signed.astype(np.float32)
        directions["norm_drift_signed"] = MetricDirection.HIGHER_BETTER

        normdiff = np.abs(np.diff(C.norms, axis=1))
        mean_abs_dnorm_rel = np.mean(normdiff / (mean_norm[:, None] + eps), axis=1).astype(np.float32)
        scores["mean_abs_dnorm_rel"] = mean_abs_dnorm_rel
        directions["mean_abs_dnorm_rel"] = MetricDirection.LOWER_BETTER

    if C.state_angle.shape[1] > 0:
        state_angle_pi_mean = np.mean(C.state_angle / np.pi, axis=1).astype(np.float32)
        scores["state_angle_pi_mean"] = state_angle_pi_mean
        directions["state_angle_pi_mean"] = MetricDirection.LOWER_BETTER

        state_cos_mean = np.mean(np.cos(C.state_angle), axis=1).astype(np.float32)
        scores["state_cos_mean"] = state_cos_mean
        directions["state_cos_mean"] = MetricDirection.HIGHER_BETTER

        if L > 6:
            state_angle_pi_p90 = np.percentile(C.state_angle / np.pi, 90, axis=1).astype(np.float32)
            scores["state_angle_pi_p90"] = state_angle_pi_p90
            directions["state_angle_pi_p90"] = MetricDirection.LOWER_BETTER

    if C.turn_angle.shape[1] > 0:
        turn_angle_pi_mean = np.mean(C.turn_angle / np.pi, axis=1).astype(np.float32)
        scores["turn_angle_pi_mean"] = turn_angle_pi_mean
        directions["turn_angle_pi_mean"] = MetricDirection.LOWER_BETTER

        turn_cos_mean = np.mean(np.cos(C.turn_angle), axis=1).astype(np.float32)
        scores["turn_cos_mean"] = turn_cos_mean
        directions["turn_cos_mean"] = MetricDirection.HIGHER_BETTER

        if L > 7:
            turn_angle_pi_p90 = np.percentile(C.turn_angle / np.pi, 90, axis=1).astype(np.float32)
            scores["turn_angle_pi_p90"] = turn_angle_pi_p90
            directions["turn_angle_pi_p90"] = MetricDirection.LOWER_BETTER

    if L > 1:
        d_total = C.states[:, -1, :] - C.states[:, 0, :]
        d_norm = np.linalg.norm(d_total, axis=1) + eps
        d_hat = d_total / d_norm[:, None]

        dh = C.states[:, 1:, :] - C.states[:, :-1, :]
        proj = np.sum(dh * d_hat[:, None, :], axis=2)
        dh_norm = np.linalg.norm(dh, axis=2) + eps
        cos_align = proj / dh_norm

        valid_disp = Z_mag > disp_min
        cos_align_mean = np.full(N, np.nan, dtype=np.float32)
        cos_align_abs_mean = np.full(N, np.nan, dtype=np.float32)
        cos_align_mean[valid_disp] = np.mean(cos_align[valid_disp], axis=1)
        cos_align_abs_mean[valid_disp] = np.mean(np.abs(cos_align[valid_disp]), axis=1)
        scores["cos_align_mean"] = cos_align_mean
        scores["cos_align_abs_mean"] = cos_align_abs_mean
        directions["cos_align_mean"] = MetricDirection.HIGHER_BETTER
        directions["cos_align_abs_mean"] = MetricDirection.HIGHER_BETTER

        perp = dh - proj[:, :, None] * d_hat[:, None, :]
        perp_norm = np.linalg.norm(perp, axis=2)
        orth_ratio = np.full(N, np.nan, dtype=np.float32)
        orth_ratio[valid_disp] = np.sum(perp_norm[valid_disp], axis=1) / (np.sum(dh_norm[valid_disp], axis=1) + eps)
        scores["orth_ratio"] = orth_ratio
        directions["orth_ratio"] = MetricDirection.HIGHER_BETTER

        backtrack_frac = np.full(N, np.nan, dtype=np.float32)
        backtrack_ratio = np.full(N, np.nan, dtype=np.float32)
        backtrack_frac[valid_disp] = np.mean(proj[valid_disp] < 0, axis=1)
        backtrack_ratio[valid_disp] = np.sum(np.maximum(-proj[valid_disp], 0), axis=1) / (np.sum(np.abs(proj[valid_disp]), axis=1) + eps)
        scores["backtrack_frac"] = backtrack_frac
        scores["backtrack_ratio"] = backtrack_ratio
        directions["backtrack_frac"] = MetricDirection.LOWER_BETTER
        directions["backtrack_ratio"] = MetricDirection.LOWER_BETTER

    if L > 1:
        sum_speed = (C.ps_speed[:, -1] - C.ps_speed[:, 0]).astype(np.float32)
        sum_radial = (C.ps_radial[:, -1] - C.ps_radial[:, 0]).astype(np.float32)
        sum_abs_radial = (C.ps_abs_radial[:, -1] - C.ps_abs_radial[:, 0]).astype(np.float32)
        sum_tangential = (C.ps_tangential[:, -1] - C.ps_tangential[:, 0]).astype(np.float32)

        valid_speed = sum_speed > eps
        radial_signed_ratio = np.full(N, np.nan, dtype=np.float32)
        radial_abs_ratio = np.full(N, np.nan, dtype=np.float32)
        tangential_ratio = np.full(N, np.nan, dtype=np.float32)

        radial_signed_ratio[valid_speed] = sum_radial[valid_speed] / sum_speed[valid_speed]
        radial_abs_ratio[valid_speed] = sum_abs_radial[valid_speed] / sum_speed[valid_speed]
        tangential_ratio[valid_speed] = sum_tangential[valid_speed] / sum_speed[valid_speed]

        scores["radial_signed_ratio"] = radial_signed_ratio
        scores["radial_abs_ratio"] = radial_abs_ratio
        scores["tangential_ratio"] = tangential_ratio
        directions["radial_signed_ratio"] = MetricDirection.HIGHER_BETTER
        directions["radial_abs_ratio"] = MetricDirection.LOWER_BETTER
        directions["tangential_ratio"] = MetricDirection.LOWER_BETTER

    if C.curvature.shape[1] > 0:
        curvature_mean = np.mean(C.curvature, axis=1).astype(np.float32)
        scores["curvature_mean"] = curvature_mean
        directions["curvature_mean"] = MetricDirection.LOWER_BETTER

        curvature_mean_scaled = Z_mag * curvature_mean
        scores["curvature_mean_scaled"] = curvature_mean_scaled
        directions["curvature_mean_scaled"] = MetricDirection.LOWER_BETTER

        if L > 7:
            curvature_p90_scaled = Z_mag * np.percentile(C.curvature, 90, axis=1).astype(np.float32)
            scores["curvature_p90_scaled"] = curvature_p90_scaled
            directions["curvature_p90_scaled"] = MetricDirection.LOWER_BETTER

    if C.accel_norm.shape[1] > 0:
        mean_speed = np.mean(C.speed, axis=1)
        valid_speed = mean_speed > eps
        accel_rel_speed = np.full(N, np.nan, dtype=np.float32)
        accel_rel_speed[valid_speed] = np.mean(C.accel_norm[valid_speed], axis=1) / mean_speed[valid_speed]
        scores["accel_rel_speed"] = accel_rel_speed
        directions["accel_rel_speed"] = MetricDirection.LOWER_BETTER

    if C.jerk_norm.shape[1] > 0:
        mean_speed = np.mean(C.speed, axis=1)
        valid_speed = mean_speed > eps
        jerk_rel_speed = np.full(N, np.nan, dtype=np.float32)
        jerk_rel_speed[valid_speed] = np.mean(C.jerk_norm[valid_speed], axis=1) / mean_speed[valid_speed]
        scores["jerk_rel_speed"] = jerk_rel_speed
        directions["jerk_rel_speed"] = MetricDirection.LOWER_BETTER

    if L > 2:
        speed_cv = np.full(N, np.nan, dtype=np.float32)
        mean_speed = np.mean(C.speed, axis=1)
        valid_speed = mean_speed > eps
        speed_cv[valid_speed] = np.std(C.speed[valid_speed], axis=1) / mean_speed[valid_speed]
        scores["speed_cv"] = speed_cv
        directions["speed_cv"] = MetricDirection.LOWER_BETTER

    return scores, directions


def series_metrics_from_cache(
    C: TrajectoryCache,
    eps: float = 1e-12,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    N, L = C.norms.shape
    out = {}

    out["norms"] = (C.norms.astype(np.float32), np.arange(L, dtype=np.int32))

    if L > 1:
        out["speed"] = (C.speed.astype(np.float32), np.arange(L - 1, dtype=np.int32))
        out["state_angle"] = (C.state_angle.astype(np.float32), np.arange(L - 1, dtype=np.int32))
        out["state_angle_pi"] = ((C.state_angle / np.pi).astype(np.float32), np.arange(L - 1, dtype=np.int32))

    if C.turn_angle.shape[1] > 0:
        out["turn_angle"] = (C.turn_angle.astype(np.float32), np.arange(L - 2, dtype=np.int32))
        out["turn_angle_pi"] = ((C.turn_angle / np.pi).astype(np.float32), np.arange(L - 2, dtype=np.int32))

    if C.curvature.shape[1] > 0:
        out["curvature"] = (C.curvature.astype(np.float32), np.arange(1, L - 1, dtype=np.int32))

    if C.accel_norm.shape[1] > 0:
        out["accel_norm"] = (C.accel_norm.astype(np.float32), np.arange(1, L - 1, dtype=np.int32))

    if C.jerk_norm.shape[1] > 0:
        out["jerk_norm"] = (C.jerk_norm.astype(np.float32), np.arange(1, L - 2, dtype=np.int32))

    return out