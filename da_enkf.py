"""
da_enkf.py — Ensemble Kalman Filter (EnKF) によるデータ同化
対象モデル: Lorenz 63

実装: Evensen (2003) の確率的 EnKF
  - アンサンブルサイズ N で誤差共分散を近似
  - 観測をパーターブ（perturbed observations）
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


def rk4(f, x: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


# ── EnKF ─────────────────────────────────────────────────────────

@dataclass
class EnKFResult:
    t:         List[float]       = field(default_factory=list)
    xa_mean:   List[np.ndarray]  = field(default_factory=list)  # アンサンブル平均（解析）
    xf_mean:   List[np.ndarray]  = field(default_factory=list)  # アンサンブル平均（予報）
    spread:    List[float]       = field(default_factory=list)  # アンサンブルスプレッド（trace）


def run_enkf(
    ensemble: np.ndarray,       # 初期アンサンブル (N, n)
    Q_std:    float,            # モデルノイズの標準偏差（等方性）
    R:        np.ndarray,       # 観測誤差共分散 (m, m)
    H:        np.ndarray,       # 観測行列 (m, n)
    obs_times:  List[float],
    obs_values: List[np.ndarray],
    dt:    float,
    t_end: float,
    inflation: float = 1.05,    # 共分散インフレーション係数
) -> EnKFResult:
    N, n = ensemble.shape
    m    = H.shape[0]

    obs_iter = iter(zip(obs_times, obs_values))
    next_obs = next(obs_iter, None)

    result = EnKFResult()
    t = 0.0
    ens = ensemble.copy()

    for _ in range(int(t_end / dt)):
        # ── 予報ステップ（各メンバーを独立に積分） ─────────
        for k in range(N):
            noise = np.random.randn(n) * Q_std
            ens[k] = rk4(lorenz63, ens[k], dt) + noise
        t += dt

        xf_mean = ens.mean(axis=0)

        # ── 解析ステップ（観測があれば同化） ────────────────
        if next_obs is not None and np.isclose(t, next_obs[0], atol=dt * 0.5):
            y = next_obs[1]

            # 共分散インフレーション
            ens = xf_mean + inflation * (ens - xf_mean)

            # アンサンブル偏差行列  A: (n, N)
            A  = (ens - xf_mean).T          # (n, N)
            Pf = (A @ A.T) / (N - 1)        # (n, n)

            # カルマンゲイン
            S = H @ Pf @ H.T + R
            K = Pf @ H.T @ np.linalg.inv(S)

            # パーターブ観測でアンサンブルを更新
            R_chol = np.linalg.cholesky(R)
            for k in range(N):
                y_k     = y + R_chol @ np.random.randn(m)
                innov_k = y_k - H @ ens[k]
                ens[k]  = ens[k] + K @ innov_k

            next_obs = next(obs_iter, None)

        xa_mean = ens.mean(axis=0)
        Aa = (ens - xa_mean).T
        spread = np.trace((Aa @ Aa.T) / (N - 1))

        result.t.append(t)
        result.xf_mean.append(xf_mean.copy())
        result.xa_mean.append(xa_mean.copy())
        result.spread.append(spread)

    return result


# ── 実験 ─────────────────────────────────────────────────────────

def make_truth_and_obs(dt, t_end, obs_interval, H, obs_noise_std, seed=42):
    np.random.seed(seed)
    steps = int(t_end / dt)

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


def make_initial_ensemble(x_true_0: np.ndarray, N: int, spread: float) -> np.ndarray:
    """真値周辺にランダムなアンサンブルを生成する。"""
    return x_true_0 + np.random.randn(N, len(x_true_0)) * spread


def main():
    np.random.seed(0)

    dt            = 0.01
    t_end         = 10.0
    obs_interval  = 10
    obs_noise_std = 1.0
    N             = 50         # アンサンブルサイズ

    H = np.array([[1, 0, 0],
                  [0, 1, 0]], dtype=float)
    R = obs_noise_std**2 * np.eye(2)

    x_true, obs_times, obs_values = make_truth_and_obs(
        dt, t_end, obs_interval, H, obs_noise_std)

    # 初期アンサンブル（真値から ±2 程度の誤差）
    ensemble = make_initial_ensemble(
        x_true[0] + np.array([2.0, -2.0, 2.0]), N=N, spread=2.0)

    result = run_enkf(
        ensemble, Q_std=0.1, R=R, H=H,
        obs_times=obs_times, obs_values=obs_values,
        dt=dt, t_end=t_end, inflation=1.05)

    # ── RMSE ─────────────────────────────────────────────────────
    steps  = int(t_end / dt)
    xa_arr = np.array(result.xa_mean)
    rmse   = np.sqrt(np.mean((xa_arr - x_true[1:])**2, axis=0))
    total  = np.sqrt(np.mean((xa_arr - x_true[1:])**2))
    print(f"[EnKF N={N}] RMSE  x={rmse[0]:.3f}  y={rmse[1]:.3f}  z={rmse[2]:.3f}  total={total:.3f}")

    # ── 描画 ─────────────────────────────────────────────────────
    t_arr  = np.array(result.t)
    labels = ["x", "y", "z"]
    colors = ["steelblue", "tomato", "seagreen"]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"EnKF Data Assimilation — Lorenz 63  (N={N})", fontsize=13)

    for i in range(3):
        axes[i].plot(np.arange(1, steps + 1) * dt, x_true[1:, i],
                     "k-", lw=1.2, label="True")
        axes[i].plot(t_arr, xa_arr[:, i],
                     color=colors[i], lw=1.0, ls="--", label="EnKF mean")
        if i < H.shape[0]:
            axes[i].scatter(obs_times, [v[i] for v in obs_values],
                            s=8, c="gray", zorder=5,
                            label="Obs" if i == 0 else "")
        axes[i].set_ylabel(labels[i])
        axes[i].legend(loc="upper right", fontsize=8)

    axes[3].semilogy(t_arr, result.spread, color="orange")
    axes[3].set_ylabel("Ensemble spread\n(tr of Pa)")
    axes[3].set_xlabel("Time")

    plt.tight_layout()
    plt.savefig("enkf_result.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
