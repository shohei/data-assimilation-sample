"""
da_ekf.py — Extended Kalman Filter (EKF) によるデータ同化
対象モデル: Lorenz 63
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List, Tuple


# ── Lorenz 63 ────────────────────────────────────────────────────

def lorenz63(x: np.ndarray, sigma=10.0, rho=28.0, beta=8/3) -> np.ndarray:
    return np.array([
        sigma * (x[1] - x[0]),
        x[0] * (rho - x[2]) - x[1],
        x[0] * x[1] - beta * x[2],
    ])


def lorenz_jacobian(x: np.ndarray, sigma=10.0, rho=28.0, beta=8/3) -> np.ndarray:
    return np.array([
        [-sigma,      sigma,    0.0  ],
        [rho - x[2], -1.0,    -x[0] ],
        [x[1],        x[0],  -beta  ],
    ])


def rk4(f, x: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def compute_transition_matrix(x: np.ndarray, dt: float, n_sub: int = 10) -> np.ndarray:
    """接線形モデルを小刻みに積分して遷移行列 M を計算する。"""
    sub_dt = dt / n_sub
    n = len(x)
    M = np.eye(n)
    xc = x.copy()
    for _ in range(n_sub):
        J = lorenz_jacobian(xc)
        M = (np.eye(n) + sub_dt * J) @ M
        xc = rk4(lorenz63, xc, sub_dt)
    return M


# ── EKF ──────────────────────────────────────────────────────────

@dataclass
class EKFResult:
    t:         List[float]       = field(default_factory=list)
    xa:        List[np.ndarray]  = field(default_factory=list)  # 解析値
    xf:        List[np.ndarray]  = field(default_factory=list)  # 予報値
    Pa_trace:  List[float]       = field(default_factory=list)  # tr(Pa)


def run_ekf(
    x0: np.ndarray,
    P0: np.ndarray,
    Q:  np.ndarray,
    R:  np.ndarray,
    H:  np.ndarray,
    obs_times:  List[float],
    obs_values: List[np.ndarray],
    dt: float,
    t_end: float,
) -> EKFResult:
    n = len(x0)
    xa = x0.copy()
    Pa = P0.copy()

    obs_iter = iter(zip(obs_times, obs_values))
    next_obs = next(obs_iter, None)

    result = EKFResult()
    t = 0.0

    for _ in range(int(t_end / dt)):
        # ── 予報ステップ ─────────────────────────────────
        xf = rk4(lorenz63, xa, dt)
        M  = compute_transition_matrix(xa, dt)
        Pf = M @ Pa @ M.T + Q
        t += dt

        # ── 解析ステップ ─────────────────────────────────
        if next_obs is not None and np.isclose(t, next_obs[0], atol=dt * 0.5):
            y     = next_obs[1]
            innov = y - H @ xf
            S     = H @ Pf @ H.T + R
            K     = Pf @ H.T @ np.linalg.inv(S)
            xa    = xf + K @ innov
            Pa    = (np.eye(n) - K @ H) @ Pf
            next_obs = next(obs_iter, None)
        else:
            xa = xf
            Pa = Pf

        result.t.append(t)
        result.xf.append(xf.copy())
        result.xa.append(xa.copy())
        result.Pa_trace.append(np.trace(Pa))

    return result


# ── 実験 ─────────────────────────────────────────────────────────

def make_truth_and_obs(dt, t_end, obs_interval, H, obs_noise_std, seed=42):
    np.random.seed(seed)
    steps = int(t_end / dt)

    # スピンアップ
    x = np.array([1.0, 0.0, 0.0])
    for _ in range(2000):
        x = rk4(lorenz63, x, dt)

    x_true = np.zeros((steps + 1, 3))
    x_true[0] = x
    for i in range(steps):
        x_true[i + 1] = rk4(lorenz63, x_true[i], dt)

    obs_times, obs_values = [], []
    for i in range(obs_interval, steps + 1, obs_interval):
        y = H @ x_true[i] + np.random.randn(H.shape[0]) * obs_noise_std
        obs_times.append(i * dt)
        obs_values.append(y)

    return x_true, obs_times, obs_values


def main():
    dt           = 0.01
    t_end        = 10.0
    obs_interval = 10          # 10ステップごとに観測
    obs_noise_std = 1.0

    # x, y を観測
    H = np.array([[1, 0, 0],
                  [0, 1, 0]], dtype=float)
    R = obs_noise_std**2 * np.eye(2)
    Q = 0.01 * np.eye(3)

    x_true, obs_times, obs_values = make_truth_and_obs(
        dt, t_end, obs_interval, H, obs_noise_std)

    x0 = x_true[0] + np.array([2.0, -2.0, 2.0])
    P0 = 5.0 * np.eye(3)

    result = run_ekf(x0, P0, Q, R, H, obs_times, obs_values, dt, t_end)

    # ── RMSE ─────────────────────────────────────────────────────
    steps   = int(t_end / dt)
    xa_arr  = np.array(result.xa)
    rmse    = np.sqrt(np.mean((xa_arr - x_true[1:])**2, axis=0))
    total   = np.sqrt(np.mean((xa_arr - x_true[1:])**2))
    print(f"[EKF] RMSE  x={rmse[0]:.3f}  y={rmse[1]:.3f}  z={rmse[2]:.3f}  total={total:.3f}")

    # ── 描画 ─────────────────────────────────────────────────────
    t_arr  = np.array(result.t)
    labels = ["x", "y", "z"]
    colors = ["steelblue", "tomato", "seagreen"]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("EKF Data Assimilation — Lorenz 63", fontsize=13)

    for i in range(3):
        axes[i].plot(np.arange(1, steps + 1) * dt, x_true[1:, i],
                     "k-", lw=1.2, label="True")
        axes[i].plot(t_arr, xa_arr[:, i],
                     color=colors[i], lw=1.0, ls="--", label="EKF")
        if i < H.shape[0]:
            axes[i].scatter(obs_times, [v[i] for v in obs_values],
                            s=8, c="gray", zorder=5,
                            label="Obs" if i == 0 else "")
        axes[i].set_ylabel(labels[i])
        axes[i].legend(loc="upper right", fontsize=8)

    axes[3].semilogy(t_arr, result.Pa_trace, color="purple")
    axes[3].set_ylabel("tr(Pᵃ)")
    axes[3].set_xlabel("Time")
    axes[3].set_title("Analysis error covariance trace")

    plt.tight_layout()
    plt.savefig("ekf_result.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
