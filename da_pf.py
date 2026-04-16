"""
da_pf.py — Particle Filter (PF) / Sequential Monte Carlo によるデータ同化
対象モデル: Lorenz 63

実装:
  - SIR (Sequential Importance Resampling) フィルタ
  - 重みの計算: ガウス尤度 p(y|x)
  - リサンプリング: 系統的リサンプリング (Systematic Resampling)
  - 粒子縮退対策: jitter (小ノイズ付与) + 必要に応じて MCMC step
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List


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


# ── リサンプリング ────────────────────────────────────────────────

def systematic_resample(weights: np.ndarray) -> np.ndarray:
    """
    系統的リサンプリング。
    均一乱数 1 つで N 個のインデックスを選択する。O(N)。
    """
    N = len(weights)
    positions = (np.arange(N) + np.random.uniform()) / N
    cumsum = np.cumsum(weights)
    indices = np.searchsorted(cumsum, positions)
    return indices


def effective_sample_size(weights: np.ndarray) -> float:
    """有効サンプルサイズ N_eff = 1 / Σw²"""
    return 1.0 / np.sum(weights**2)


# ── Particle Filter (SIR) ─────────────────────────────────────────

@dataclass
class PFResult:
    t:          List[float]       = field(default_factory=list)
    xa_mean:    List[np.ndarray]  = field(default_factory=list)
    xa_std:     List[np.ndarray]  = field(default_factory=list)
    neff:       List[float]       = field(default_factory=list)
    n_resample: int               = 0


def log_likelihood_gaussian(y: np.ndarray, Hx: np.ndarray, R: np.ndarray) -> float:
    """ガウス観測尤度の対数値 log p(y|x)"""
    m    = len(y)
    diff = y - Hx
    sign, logdet = np.linalg.slogdet(R)
    return -0.5 * (m * np.log(2 * np.pi) + logdet + diff @ np.linalg.solve(R, diff))


def run_pf(
    particles:  np.ndarray,     # 初期粒子群 (N, n)
    Q_std:      float,          # モデルノイズ標準偏差
    R:          np.ndarray,     # 観測誤差共分散 (m, m)
    H:          np.ndarray,     # 観測行列 (m, n)
    obs_times:  List[float],
    obs_values: List[np.ndarray],
    dt:         float,
    t_end:      float,
    resample_threshold: float = 0.5,  # N_eff / N がこの値を下回ったらリサンプル
    jitter_std: float = 0.05,         # リサンプル後の jitter 強度
) -> PFResult:
    N, n = particles.shape
    weights = np.ones(N) / N  # 初期重みは一様

    obs_iter = iter(zip(obs_times, obs_values))
    next_obs = next(obs_iter, None)

    result = PFResult()
    t = 0.0

    for _ in range(int(t_end / dt)):
        # ── 予報ステップ（各粒子を独立に伝播） ──────────────
        for k in range(N):
            noise        = np.random.randn(n) * Q_std
            particles[k] = rk4(lorenz63, particles[k], dt) + noise
        t += dt

        # ── 重み更新（観測があれば） ─────────────────────────
        if next_obs is not None and np.isclose(t, next_obs[0], atol=dt * 0.5):
            y = next_obs[1]

            # 対数重みを計算して数値安定に正規化
            log_w = np.array([
                log_likelihood_gaussian(y, H @ particles[k], R)
                for k in range(N)
            ])
            log_w += np.log(weights + 1e-300)           # 前ステップの重みを乗算（log空間）
            log_w -= log_w.max()                         # オーバーフロー防止
            weights = np.exp(log_w)
            weights /= weights.sum()

            # 有効サンプルサイズが閾値未満ならリサンプリング
            neff = effective_sample_size(weights)
            if neff < resample_threshold * N:
                idx       = systematic_resample(weights)
                particles = particles[idx].copy()
                # jitter: リサンプル後の粒子縮退を緩和
                particles += np.random.randn(*particles.shape) * jitter_std
                weights    = np.ones(N) / N
                result.n_resample += 1

            next_obs = next(obs_iter, None)

        # 加重平均・加重標準偏差
        xa_mean = np.average(particles, weights=weights, axis=0)
        xa_var  = np.average((particles - xa_mean)**2, weights=weights, axis=0)

        result.t.append(t)
        result.xa_mean.append(xa_mean.copy())
        result.xa_std.append(np.sqrt(xa_var))
        result.neff.append(effective_sample_size(weights))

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


def main():
    np.random.seed(1)

    dt            = 0.01
    t_end         = 10.0
    obs_interval  = 10
    obs_noise_std = 1.0
    N             = 500        # 粒子数（多いほど精度↑、計算コスト↑）

    H = np.array([[1, 0, 0],
                  [0, 1, 0]], dtype=float)
    R = obs_noise_std**2 * np.eye(2)

    x_true, obs_times, obs_values = make_truth_and_obs(
        dt, t_end, obs_interval, H, obs_noise_std)

    # 初期粒子群
    x0 = x_true[0] + np.array([2.0, -2.0, 2.0])
    particles = x0 + np.random.randn(N, 3) * 2.0

    result = run_pf(
        particles, Q_std=0.1, R=R, H=H,
        obs_times=obs_times, obs_values=obs_values,
        dt=dt, t_end=t_end,
        resample_threshold=0.5, jitter_std=0.05)

    # ── RMSE ─────────────────────────────────────────────────────
    steps  = int(t_end / dt)
    xa_arr = np.array(result.xa_mean)
    rmse   = np.sqrt(np.mean((xa_arr - x_true[1:])**2, axis=0))
    total  = np.sqrt(np.mean((xa_arr - x_true[1:])**2))
    print(f"[PF N={N}] RMSE  x={rmse[0]:.3f}  y={rmse[1]:.3f}  z={rmse[2]:.3f}  total={total:.3f}")
    print(f"[PF N={N}] Resampling 回数: {result.n_resample}")

    # ── 描画 ─────────────────────────────────────────────────────
    t_arr   = np.array(result.t)
    std_arr = np.array(result.xa_std)
    labels  = ["x", "y", "z"]
    colors  = ["steelblue", "tomato", "seagreen"]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"Particle Filter (SIR) — Lorenz 63  (N={N})", fontsize=13)

    for i in range(3):
        axes[i].plot(np.arange(1, steps + 1) * dt, x_true[1:, i],
                     "k-", lw=1.2, label="True")
        axes[i].plot(t_arr, xa_arr[:, i],
                     color=colors[i], lw=1.0, ls="--", label="PF mean")
        axes[i].fill_between(
            t_arr,
            xa_arr[:, i] - std_arr[:, i],
            xa_arr[:, i] + std_arr[:, i],
            color=colors[i], alpha=0.2, label="±1σ")
        if i < H.shape[0]:
            axes[i].scatter(obs_times, [v[i] for v in obs_values],
                            s=8, c="gray", zorder=5,
                            label="Obs" if i == 0 else "")
        axes[i].set_ylabel(labels[i])
        axes[i].legend(loc="upper right", fontsize=8)

    axes[3].plot(t_arr, result.neff, color="darkorange")
    axes[3].axhline(N * 0.5, color="red", ls=":", lw=1, label="resample threshold")
    axes[3].set_ylabel("N_eff")
    axes[3].set_xlabel("Time")
    axes[3].set_title("Effective Sample Size")
    axes[3].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("pf_result.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
