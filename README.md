# データ同化サンプルコード集

Lorenz 63 モデルを対象に、3種類のデータ同化手法を実装したサンプルコードです。

## 手法一覧

| ファイル | 手法 | クラス |
|---|---|---|
| `da_ekf.py` | Extended Kalman Filter (EKF) | 逐次型・線形化ベース |
| `da_enkf.py` | Ensemble Kalman Filter (EnKF) | 逐次型・モンテカルロ |
| `da_pf.py` | Particle Filter (SIR) | 逐次型・モンテカルロ |

---

## 対象モデル: Lorenz 63

$$
\dot{x} = \sigma(y - x), \quad \dot{y} = x(\rho - z) - y, \quad \dot{z} = xy - \beta z
$$

パラメータ: $\sigma=10,\ \rho=28,\ \beta=8/3$（標準的なカオス領域）

数値積分には **4次ルンゲ・クッタ法** ($\Delta t = 0.01$) を使用。

---

## 共通の実験設定

| 項目 | 値 |
|---|---|
| 積分時間 | $t \in [0, 10]$ |
| 時間刻み | $\Delta t = 0.01$ |
| 観測変数 | $x, y$（$z$ は未観測） |
| 観測間隔 | 10ステップごと（$\Delta t_\text{obs} = 0.1$） |
| 観測誤差標準偏差 | $\sigma_R = 1.0$ |
| 初期誤差 | 真値から $(+2, -2, +2)$ だけオフセット |

---

## 各手法の解説

### 1. EKF (`da_ekf.py`)

非線形モデルをヤコビアンで**線形化**し、カルマンフィルタを適用します。

**予報ステップ**

$$
\mathbf{x}^f = \mathcal{M}(\mathbf{x}^a), \qquad
\mathbf{P}^f = \mathbf{M} \mathbf{P}^a \mathbf{M}^\top + \mathbf{Q}
$$

**解析ステップ**

$$
\mathbf{K} = \mathbf{P}^f \mathbf{H}^\top \left(\mathbf{H} \mathbf{P}^f \mathbf{H}^\top + \mathbf{R}\right)^{-1}
$$

$$
\mathbf{x}^a = \mathbf{x}^f + \mathbf{K}(\mathbf{y} - \mathbf{H}\mathbf{x}^f), \qquad
\mathbf{P}^a = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}^f
$$

遷移行列 $\mathbf{M}$ はヤコビアンを小刻みに積分して計算します（`compute_transition_matrix`）。

| パラメータ | 値 |
|---|---|
| モデル誤差共分散 $\mathbf{Q}$ | $0.01 \times \mathbf{I}$ |
| 初期誤差共分散 $\mathbf{P}_0$ | $5 \times \mathbf{I}$ |

---

### 2. EnKF (`da_enkf.py`)

$N$ 個のアンサンブルメンバーで誤差共分散を近似します。ヤコビアンが不要で、高次元問題に適しています。

**予報**: 各メンバーを独立に積分しモデルノイズを付加。

**解析**: パーターブ観測（確率的 EnKF, Evensen 2003）でメンバーを更新。

$$
\mathbf{K} = \mathbf{P}^f_e \mathbf{H}^\top \left(\mathbf{H} \mathbf{P}^f_e \mathbf{H}^\top + \mathbf{R}\right)^{-1}, \qquad
\mathbf{P}^f_e = \frac{\mathbf{A}\mathbf{A}^\top}{N-1}
$$

フィルタ崩壊対策として**共分散インフレーション**（係数 1.05）を適用。

| パラメータ | 値 |
|---|---|
| アンサンブルサイズ $N$ | 50 |
| モデルノイズ標準偏差 | 0.1 |
| 共分散インフレーション | 1.05 |

---

### 3. Particle Filter (`da_pf.py`)

ガウス近似を一切行わない**非線形・非ガウス**対応のフィルタです。

**重み更新**: ガウス尤度 $p(\mathbf{y}|\mathbf{x}^k)$ で各粒子の重みを計算。

$$
w^k \propto p(\mathbf{y} | \mathbf{x}^k) = \mathcal{N}(\mathbf{y}; \mathbf{H}\mathbf{x}^k, \mathbf{R})
$$

**粒子縮退対策**:
- **有効サンプルサイズ** $N_\text{eff} = 1/\sum (w^k)^2$ を監視
- $N_\text{eff} < 0.5N$ で**系統的リサンプリング**を実行
- リサンプル後に **jitter**（小ノイズ $\sigma=0.05$）を付与

| パラメータ | 値 |
|---|---|
| 粒子数 $N$ | 500 |
| モデルノイズ標準偏差 | 0.1 |
| リサンプル閾値 | $N_\text{eff} < 0.5N$ |
| Jitter 標準偏差 | 0.05 |

---

## 出力

各スクリプトを実行すると以下が生成されます。

| スクリプト | 画像ファイル | 内容 |
|---|---|---|
| `da_ekf.py` | `ekf_result.png` | 解析値 vs 真値、誤差共分散 tr(Pᵃ) |
| `da_enkf.py` | `enkf_result.png` | アンサンブル平均 vs 真値、スプレッド |
| `da_pf.py` | `pf_result.png` | 加重平均 ±1σ vs 真値、N_eff |

コンソールには各変数の RMSE が出力されます。

```
[EKF]       RMSE  x=0.xxx  y=0.xxx  z=0.xxx  total=0.xxx
[EnKF N=50] RMSE  x=0.xxx  y=0.xxx  z=0.xxx  total=0.xxx
[PF N=500]  RMSE  x=0.xxx  y=0.xxx  z=0.xxx  total=0.xxx
```

---

## 必要環境

```
Python >= 3.8
numpy
matplotlib
```

インストール:

```bash
pip install numpy matplotlib
```

---

## 実行方法

```bash
python da_ekf.py
python da_enkf.py
python da_pf.py
```

---

## 手法の比較

| 観点 | EKF | EnKF | Particle Filter |
|---|---|---|---|
| 非線形対応 | 弱（線形化誤差あり） | 中（モーメント近似） | 強（近似なし） |
| 非ガウス対応 | 不可 | 不可 | 可 |
| 計算コスト | 低（行列演算） | 中（N 回積分） | 高（N 回積分 + 重み計算） |
| 高次元への適用 | 困難（共分散行列が巨大） | 容易（局所化と組み合わせ） | 困難（次元の呪い） |
| 実装難度 | 中（ヤコビアン必要） | 低 | 低〜中 |

---

## 参考文献

- Evensen, G. (2003). The Ensemble Kalman Filter: theoretical formulation and practical implementation. *Ocean Dynamics*, 53, 343–367.
- Gordon, N. J., Salmond, D. J., & Smith, A. F. M. (1993). Novel approach to nonlinear/non-Gaussian Bayesian state estimation. *IEE Proceedings F*, 140(2), 107–113.
- Lorenz, E. N. (1963). Deterministic nonperiodic flow. *Journal of the Atmospheric Sciences*, 20(2), 130–141.
