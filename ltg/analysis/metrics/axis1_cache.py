from dataclasses import dataclass
import numpy as np


@dataclass
class TrajectoryCache:
    states: np.ndarray
    norms: np.ndarray
    speed: np.ndarray
    state_angle: np.ndarray
    turn_angle: np.ndarray
    accel_norm: np.ndarray
    jerk_norm: np.ndarray
    curvature: np.ndarray
    Z_mag: np.ndarray
    Z_ang: np.ndarray

    ps_speed: np.ndarray
    ps_state_angle: np.ndarray
    ps_turn_angle: np.ndarray
    ps_accel_norm: np.ndarray
    ps_curvature: np.ndarray
    ps_jerk_norm: np.ndarray
    ps_norms: np.ndarray
    ps_normdiff: np.ndarray

    ps_speed_cos: np.ndarray
    ps_speed_sin: np.ndarray
    ps_radial: np.ndarray
    ps_abs_radial: np.ndarray
    ps_tangential: np.ndarray
    ps_speed2: np.ndarray
    ps_norm2: np.ndarray


def _prefix_sum_steps(x: np.ndarray, L: int) -> np.ndarray:
    ps = np.zeros((x.shape[0], L), dtype=np.float32)
    ps[:, 1:] = np.cumsum(x.astype(np.float32), axis=1)
    return ps


def _prefix_sum_layers(x: np.ndarray) -> np.ndarray:
    ps = np.zeros((x.shape[0], x.shape[1] + 1), dtype=np.float32)
    ps[:, 1:] = np.cumsum(x.astype(np.float32), axis=1)
    return ps


def compute_cache(states: np.ndarray, eps: float = 1e-12) -> TrajectoryCache:
    states = states.astype(np.float32, copy=False)
    N, L, H = states.shape

    norms = np.linalg.norm(states, axis=2).astype(np.float32)

    dh = states[:, 1:, :] - states[:, :-1, :]
    speed = np.linalg.norm(dh, axis=2).astype(np.float32)

    a = states[:, :-1, :]
    b = states[:, 1:, :]
    na = np.maximum(np.linalg.norm(a, axis=2), eps)
    nb = np.maximum(np.linalg.norm(b, axis=2), eps)
    cos = np.sum(a * b, axis=2) / (na * nb)
    state_angle = np.arccos(np.clip(cos, -1.0, 1.0)).astype(np.float32)

    h0 = states[:, 0, :]
    hL = states[:, -1, :]
    net = hL - h0
    Z_mag = np.linalg.norm(net, axis=1).astype(np.float32)

    n0 = np.maximum(np.linalg.norm(h0, axis=1), eps)
    nL = np.maximum(np.linalg.norm(hL, axis=1), eps)
    cos_end = np.sum(h0 * hL, axis=1) / (n0 * nL)
    Z_ang = np.maximum(np.arccos(np.clip(cos_end, -1.0, 1.0)), 1e-6).astype(np.float32)

    if L >= 3:
        u = dh[:, :-1, :]
        v = dh[:, 1:, :]
        nu = np.maximum(np.linalg.norm(u, axis=2), eps)
        nv = np.maximum(np.linalg.norm(v, axis=2), eps)
        cos_t = np.sum(u * v, axis=2) / (nu * nv)
        turn_angle = np.arccos(np.clip(cos_t, -1.0, 1.0)).astype(np.float32)
    else:
        turn_angle = np.zeros((N, 0), dtype=np.float32)

    if L >= 3:
        accel = states[:, 2:, :] - 2 * states[:, 1:-1, :] + states[:, :-2, :]
        accel_norm = np.linalg.norm(accel, axis=2).astype(np.float32)
    else:
        accel_norm = np.zeros((N, 0), dtype=np.float32)

    if L >= 4:
        jerk = states[:, 3:, :] - 3 * states[:, 2:-1, :] + 3 * states[:, 1:-2, :] - states[:, :-3, :]
        jerk_norm = np.linalg.norm(jerk, axis=2).astype(np.float32)
    else:
        jerk_norm = np.zeros((N, 0), dtype=np.float32)

    if L >= 3:
        vcen = (states[:, 2:, :] - states[:, :-2, :]) * 0.5
        a2 = accel
        v2 = np.sum(vcen * vcen, axis=2) + eps
        a2n = np.sum(a2 * a2, axis=2)
        av = np.sum(a2 * vcen, axis=2)
        num = np.sqrt(np.maximum(a2n * v2 - av * av, 0.0))
        den = np.maximum(v2, eps) ** 1.5
        curvature = (num / den).astype(np.float32)
    else:
        curvature = np.zeros((N, 0), dtype=np.float32)

    ps_speed = _prefix_sum_steps(speed, L)
    ps_state_angle = _prefix_sum_steps(state_angle, L)

    if turn_angle.shape[1] > 0:
        ps_turn_angle = np.zeros((N, L - 1), dtype=np.float32)
        ps_turn_angle[:, 1:] = np.cumsum(turn_angle, axis=1)
    else:
        ps_turn_angle = np.zeros((N, max(L - 1, 1)), dtype=np.float32)

    if accel_norm.shape[1] > 0:
        ps_accel_norm = np.zeros((N, L - 1), dtype=np.float32)
        ps_accel_norm[:, 1:] = np.cumsum(accel_norm, axis=1)
    else:
        ps_accel_norm = np.zeros((N, max(L - 1, 1)), dtype=np.float32)

    if curvature.shape[1] > 0:
        ps_curvature = np.zeros((N, L - 1), dtype=np.float32)
        ps_curvature[:, 1:] = np.cumsum(curvature, axis=1)
    else:
        ps_curvature = np.zeros((N, max(L - 1, 1)), dtype=np.float32)

    if jerk_norm.shape[1] > 0:
        ps_jerk_norm = np.zeros((N, L - 2), dtype=np.float32)
        ps_jerk_norm[:, 1:] = np.cumsum(jerk_norm, axis=1)
    else:
        ps_jerk_norm = np.zeros((N, max(L - 2, 1)), dtype=np.float32)

    ps_norms = _prefix_sum_layers(norms)

    normdiff = np.abs(np.diff(norms, axis=1)).astype(np.float32)
    ps_normdiff = _prefix_sum_steps(normdiff, L)

    speed_cos = speed * np.cos(state_angle)
    speed_sin = speed * np.sin(state_angle)
    ps_speed_cos = _prefix_sum_steps(speed_cos, L)
    ps_speed_sin = _prefix_sum_steps(speed_sin, L)

    h_hat = states[:, :-1, :] / (norms[:, :-1, None] + eps)
    radial = np.sum(dh * h_hat, axis=2).astype(np.float32)
    abs_radial = np.abs(radial).astype(np.float32)
    tangential = np.sqrt(np.maximum(speed ** 2 - radial ** 2, 0.0)).astype(np.float32)

    ps_radial = _prefix_sum_steps(radial, L)
    ps_abs_radial = _prefix_sum_steps(abs_radial, L)
    ps_tangential = _prefix_sum_steps(tangential, L)

    ps_speed2 = _prefix_sum_steps(speed ** 2, L)
    ps_norm2 = _prefix_sum_layers(norms ** 2)

    return TrajectoryCache(
        states=states,
        norms=norms,
        speed=speed,
        state_angle=state_angle,
        turn_angle=turn_angle,
        accel_norm=accel_norm,
        jerk_norm=jerk_norm,
        curvature=curvature,
        Z_mag=Z_mag,
        Z_ang=Z_ang,
        ps_speed=ps_speed,
        ps_state_angle=ps_state_angle,
        ps_turn_angle=ps_turn_angle,
        ps_accel_norm=ps_accel_norm,
        ps_curvature=ps_curvature,
        ps_jerk_norm=ps_jerk_norm,
        ps_norms=ps_norms,
        ps_normdiff=ps_normdiff,
        ps_speed_cos=ps_speed_cos,
        ps_speed_sin=ps_speed_sin,
        ps_radial=ps_radial,
        ps_abs_radial=ps_abs_radial,
        ps_tangential=ps_tangential,
        ps_speed2=ps_speed2,
        ps_norm2=ps_norm2,
    )