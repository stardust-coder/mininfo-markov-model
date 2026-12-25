# PPC benchmark

入力は MIMM と共通の `(n, p)` の位相データ（ラジアン、`.npy`）。リポジトリのルートで実行する。

```bash
DATA=data/phase/data.npy
ROOT=results/ppc_benchmark
```

## 実行可能な手法

デフォルト値の列は環境変数・オプションを指定しない場合の値（各手法に実際に使用される推定・検定設定）。実行例は原則としてデフォルト値を使用する。ただし MIMM は汎用モデルのため `run_sparse.sh` と `experiments.sparse_plic` の既定は `var` とし、PPC の実行例では `FEATURES=phase-difference` を明示する。MIMM の `--` で始まる設定は CLI オプションであり、同名の環境変数とは限らない。

| 手法 | ネットワーク選択 | 実行コマンド | デフォルト値（指定を省略した場合） |
|---|---|---|---|
| MIMM (phase difference) | Group Lasso + PLIC (NW) | `FEATURES=phase-difference OUTPUT="$ROOT/mimm" bash scripts/run_sparse.sh "$DATA"` | `FEATURES=var`（PPC では `phase-difference` を明示）, `ORDER=1`, `TARGET_MULTIPLIER=1`, `SOURCE_MULTIPLIER=1`, `GROUP_MODE=edge`, `GROUP_WEIGHTS=unit`, `HAC=nw`, `--bandwidth` 自動、単一系列の ridge: 自己辺 `5e-3`、非自己辺 `5e-7`、refit `5e-5`（複数系列は全て `0` が既定）, `--refit-tol 1e-7`, `--max-iter 5000`, `--refit-max-iter 2000`, `N_ALPHAS=81`, `ALPHA_MIN_RATIO=1e-8`, `TOL=1e-6`, `RELATIVE_TOL=1e-3`, `REFINE_ROUNDS=0`, `REFINE_POINTS=4`, `REFINE_MAX_INTERVALS=8`, `PATH_SOLVER=prox-newton`, `DEVICES=cuda:0,cuda:1,cuda:2,cuda:3`, `PARALLEL_MODE=block-warm`, `DESIGN_MODE=cached`, `CHUNK_SIZE=8192` |
| AR-TG Dense | 全係数 MLE + 閾値 | `METHOD=artg_dense OUTPUT="$ROOT/artg_dense" bash scripts/run_ppc_baseline.sh "$DATA"` | `ORDER=1`, `ARTG_FORM=difference`, `DEVICES=cuda:0,cuda:1,cuda:2,cuda:3`, `ARTG_SOLVER=newton`, `REFIT_RIDGE=0`, `REFIT_TOL=1e-7`, `REFIT_MAX_ITER=2000`, `ARTG_THRESHOLD` 未設定（重みのみ） |
| AR-TG Sparse | Group Lasso + MLE refit + AIC | `METHOD=artg_sparse OUTPUT="$ROOT/artg_sparse" bash scripts/run_ppc_baseline.sh "$DATA"` | `ORDER=1`, `ARTG_FORM=difference`, `DEVICES=cuda:0,cuda:1,cuda:2,cuda:3`, `ARTG_SOLVER=newton`, `GROUP_MODE=edge`, `GROUP_WEIGHTS=unit`, `N_ALPHAS=81`, `ALPHA_MIN_RATIO=1e-8`, `L2=1e-5`, `TOL=1e-6`, `RELATIVE_TOL=1e-3`, `MAX_ITER=5000`, `REFIT_RIDGE=0`, `REFIT_TOL=1e-7`, `REFIT_MAX_ITER=2000` |
| AR-TG Dense TE | Dense MLE + held-out TE + 閾値 | `METHOD=artg_dense_te OUTPUT="$ROOT/artg_dense_te" bash scripts/run_ppc_baseline.sh "$DATA"` | `ORDER=1`, `ARTG_FORM=difference`, `DEVICES=cuda:0,cuda:1,cuda:2,cuda:3`, Newton 固定、`TE_TRAIN_FRACTION=0.7`, `TE_GAP=ORDER`（既定1）、`TEST_DATA` 未設定、`TE_DRAWS=128`, `TE_COV_RIDGE=0.1`, `SEED=0`, `TE_THRESHOLD` 未設定（重みのみ）, `REFIT_RIDGE=0`, `REFIT_TOL=1e-7`, `REFIT_MAX_ITER=2000` |
| AR-TG Sparse TE | Group Lasso + AIC + held-out TE + 閾値 | `METHOD=artg_sparse_te OUTPUT="$ROOT/artg_sparse_te" bash scripts/run_ppc_baseline.sh "$DATA"` | `ORDER=1`, `ARTG_FORM=difference`, `DEVICES=cuda:0,cuda:1,cuda:2,cuda:3`, Newton 固定、`TE_TRAIN_FRACTION=0.7`, `TE_GAP=ORDER`（既定1）、`TEST_DATA` 未設定、`TE_DRAWS=128`, `TE_COV_RIDGE=0.1`, `SEED=0`, `TE_THRESHOLD` 未設定（重みのみ）, `GROUP_MODE=edge`, `GROUP_WEIGHTS=unit`, `N_ALPHAS=81`, `ALPHA_MIN_RATIO=1e-8`, `L2=1e-5`, `TOL=1e-6`, `RELATIVE_TOL=1e-3`, `MAX_ITER=5000`, `REFIT_RIDGE=0`, `REFIT_TOL=1e-7`, `REFIT_MAX_ITER=2000` |
| Fourier VAR | Group Lasso + Gaussian 作業尤度 AIC | `METHOD=fourier_var OUTPUT="$ROOT/fourier_var" bash scripts/run_ppc_baseline.sh "$DATA"` | `ORDER=1`, `DEVICES=cpu`, `GROUP_MODE=edge`, `GROUP_WEIGHTS=unit`, `N_ALPHAS=81`, `ALPHA_MIN_RATIO=1e-8`, `L2=1e-5`, `TOL=1e-6`, `RELATIVE_TOL=1e-3`, `MAX_ITER=5000`, `REFIT_RIDGE=0`, `REFIT_TOL=1e-7`, `REFIT_MAX_ITER=2000` |
| Phase Dynamics | Group Lasso + Gaussian 作業尤度 AIC | `METHOD=phase_dynamics OUTPUT="$ROOT/phase_dynamics" bash scripts/run_ppc_baseline.sh "$DATA"` | `ORDER=1` 固定、`DEVICES=cpu`, `GROUP_MODE=edge`, `GROUP_WEIGHTS=unit`, `N_ALPHAS=81`, `ALPHA_MIN_RATIO=1e-8`, `L2=1e-5`, `TOL=1e-6`, `RELATIVE_TOL=1e-3`, `MAX_ITER=5000`, `REFIT_RIDGE=0`, `REFIT_TOL=1e-7`, `REFIT_MAX_ITER=2000` |
| PLV | Circular shift + BH | `METHOD=plv OUTPUT="$ROOT/plv" bash scripts/run_ppc_baseline.sh "$DATA"` | `DEVICES=cpu`, lag 0、`N_SURROGATES=999`（上限 `n-1`）、`SIGNIFICANCE=0.05`, `SEED=0`, BH 補正（既定） |
| PLI | Circular shift + BH | `METHOD=pli OUTPUT="$ROOT/pli" bash scripts/run_ppc_baseline.sh "$DATA"` | `DEVICES=cpu`, lag 0、`N_SURROGATES=999`（上限 `n-1`）、`SIGNIFICANCE=0.05`, `SEED=0`, BH 補正（既定） |
| Phase TE | Histogram CMI + Circular shift + BH | `METHOD=phase_te OUTPUT="$ROOT/phase_te" bash scripts/run_ppc_baseline.sh "$DATA"` | `ORDER=1` 固定、`DEVICES=cpu`, `BINS=8`, `N_SURROGATES=999`（上限 `n-1`）、`SIGNIFICANCE=0.05`, `SEED=0`, BH 補正（既定） |

`METHOD` は必須。曖昧な旧名 `artg` / `artg_te` は廃止。AR-TG 全4手法は `ARTG_FORM=difference`（既定、2係数/辺/ラグ）または `full`（4係数/辺/ラグ）。AR-TG 全4手法は既定で位相差型。MIMM は PPC 実験で `FEATURES=phase-difference` を指定して揃える。一般型で比較する場合は MIMM に `FEATURES=torus`、AR-TG 全4手法に `ARTG_FORM=full` を指定する。実数データでは MIMM の既定 `var` を使用でき、PAC では `FEATURES=phase-amplitude` を明示する。AR-TG 系は `DEVICES=cuda:0,cuda:1,cuda:2,cuda:3` が既定（PyTorch float64）、その他は `DEVICES=cpu`。`DEVICES=cuda:0` で1 GPU、`DEVICES=cpu` で CPU。各ターゲットを GPU に順番に割り当て、パスの各 λ で GPU ごとに並列に推定・refit する（MIMM の block-warm とは別の並列方式）。旧 `DEVICE` は互換入力として使用可能だが `DEVICES` との併用不可。`ARTG_SOLVER=fista DEVICES=cpu` で従来の位相差型 sparse ソルバーを使用できる。`ARTG_THRESHOLD=0.5` や `TE_THRESHOLD=0.01` は任意の閾値指定例であり、有意性検定ではない。省略時は重みのみ保存する。TE は nats 単位。Dense は閾値処理後の refit を行わない。

## 設定

| 環境変数 | 既定値 |
|---|---|
| `ORDER` | `1` |
| `DEVICES` | AR-TG 系 `cuda:0,cuda:1,cuda:2,cuda:3`、その他 `cpu` |
| `GROUP_MODE` / `GROUP_WEIGHTS` | `edge` / `unit`（疎推定のみ） |
| `N_ALPHAS` / `ALPHA_MIN_RATIO` | `81` / `1e-8` |
| `L2` / `REFIT_RIDGE` | `1e-5` / `0` |
| `TOL` / `RELATIVE_TOL` / `REFIT_TOL` | `1e-6` / `1e-3` / `1e-7` |
| `MAX_ITER` / `REFIT_MAX_ITER` | `5000` / `2000` |
| `ARTG_FORM` | `difference`（全 AR-TG 手法、`full` も選択可） |
| `ARTG_SOLVER` | `newton` |
| `N_SURROGATES` / `BINS` / `SIGNIFICANCE` / `SEED` | `999` / `8` / `0.05` / `0` |
| `TE_TRAIN_FRACTION` / `TE_DRAWS` / `TE_COV_RIDGE` | `.7` / `128` / `.1` |

上表は `run_ppc.sh` の設定（MIMM の `run_sparse.sh` とは別）。`METHOD` は明示必須、`OUTPUT=results/ppc_benchmark/$METHOD` がスクリプトの既定。MIMM は `OUTPUT=results/sparse`、`SAVE_LEVEL=full`、`CHECKPOINT_EVERY=1` が既定。未使用のパラメータは手法一覧から省略した。AR-TG の切片は Group Lasso の対象外。`GROUP_MODE=edge`（既定）は全ラグの同一有向辺（自己辺を含む）を一グループ、`edge-lag` は各有向辺・各ラグを一グループとする。`GROUP_WEIGHTS=unit`（既定）は重み1、`sqrt-size` はグループの係数数の平方根。旧 `GROUP_WEIGHT` は互換入力（両方指定時は一致必須）。CLI は MIMM と同じ `--devices`, `--group-mode`, `--weights`。Dense および周辺指標にはグループ設定は適用されない。`REFIT_RIDGE>0` の AIC は `aic_ridge_approx` として区別する。有限 MLE が存在しない場合や識別不能な場合、AIC の妥当性は保証されない。`phase_te` と `phase_dynamics` は `ORDER=1` のみ。PLV/PLI は同時刻・無向・対角除外。非ゼロ循環シフトを重複なしで最大999個選び、片側順位p値を計算し、全 p(p-1)/2 ペアに BH 補正（既定0.05）。`network.png` は隣接行列・生の指標（0–1）・補正済みp値の3パネル。非有意な重みも保存する。Phase TE は2変量で、surrogate は条件付き独立性に対する厳密な検定ではなく探索的比較用。循環シフト検定は帰無仮説下での相対的な循環シフト不変性を仮定する。

AR-TG TE は Goffinet et al. (2026), [arXiv:2606.00496](https://arxiv.org/abs/2606.00496) の条件付き Gaussian imputation に基づく。prediction model は既定で位相差型、原著の full 型を使用する場合は `ARTG_FORM=full` を指定する。`TEST_DATA=test.npy` で独立な評価データを指定できる。省略時は時系列順に70%学習、残り評価（間に `ORDER` 点の gap、`TE_GAP` で変更可能）。独立性は保証されない。負の TE も保存する。両TE手法は difference / full に対応し、自然パラメータ行列へ変換して同じ TE 推定を行う。Sparse TE は学習データだけで Group Lasso + AIC 選択・refit し、除外辺の TE は0。`prediction_adjacency` は AIC support、`adjacency` は TE 閾値による隣接行列。

## 一括実験

リポジトリ直下から実行する。標準実験はルートREADMEの `configs/representative/` に集約した。

```bash
bash scripts/run_experiment.sh configs/representative/ppc_eeg_all.toml --participant 2 --state 000 --band alpha
bash scripts/run_experiment.sh configs/representative/kuramoto5_all.toml
bash scripts/run_experiment.sh configs/representative/kuramoto19_all.toml
```

EEGは19ch、epoch 0、stride=1、端点除外0秒、2500点が既定。Kuramotoは有向、K=5、dt=0.01、積分25000ステップ（時間長250）、stride=10、2500点、30 seeds。全11手法を比較する。

追加の探索・感度分析：

```bash
bash scripts/run_experiment.sh configs/ppc/kuramoto5_coupling_sweep.toml
bash scripts/run_experiment.sh configs/ppc/kuramoto19_coupling_sweep.toml
bash scripts/run_experiment.sh configs/ppc/kuramoto19_weak_coupling.toml
bash scripts/run_experiment.sh configs/ppc/kuramoto19_max_stat.toml
```

結合強度スイープは5次元または19次元・K=1, 2.5, 5, 7.5, 10・seed 42・8手法（Sparse TE、Phase TE、Dense MIMMを含まない）。弱結合設定はK=1、max-stat設定は補正法だけを変えた19次元30 seedsの全手法比較である。その他の条件は標準設定と同じ。EEGには外部データと `neural` 依存関係が必要。

Selected F1 と Oracle F1、AUROC、AUPRCを有向辺・無向骨格について比較する。Oracleは真のグラフを利用した事後評価であり、実際のモデル選択方法ではない。試行数・手法・閾値はTOMLで設定する。

既存の位相データに対してMIMM以外の9手法を比較する場合：

```bash
bash scripts/run_experiment.sh configs/ppc/baselines.toml --input data.npy
```

## 比較

```bash
python -m benchmarks.ppc.compare \
    --models MIMM="$ROOT/mimm" AR-TG-Dense="$ROOT/artg_dense" AR-TG-Sparse="$ROOT/artg_sparse" AR-TG-Dense-TE="$ROOT/artg_dense_te" AR-TG-Sparse-TE="$ROOT/artg_sparse_te" PLV="$ROOT/plv" \
    --output "$ROOT/comparison"
```

`--truth truth.npy` で真の隣接行列との precision / recall / F1 / Hamming 距離を評価する。対角を除いた無向骨格と有向辺（有向手法のみ）を区別する。入力の電極順序を揃える。二値比較には Dense / TE の閾値指定が必要。異なる手法の AIC / PLIC の絶対値は直接比較しない。

出力：`config.json`, `summary.json`, `best_model.npz`, `figures/network.png`。二値選択時は `n_edges=*.txt`、パス探索手法（Sparse TE の学習用 prediction model を含む）は `path.csv`, `path.npz`, `figures/aic_path.png` も保存する。`path.npz` は `adjacency_lag_path`, `n_groups`, `group_mode`, `group_weights` を含む。Dense・周辺指標の正常実行時には古いパスファイルを削除する。別の METHOD の既存結果がある OUTPUT は再利用不可。Sparse TE の `prediction_adjacency_lag` は学習時のラグ別 support。行列は target × source、図は1始まり。比較出力は `comparison.png`, `comparison.csv`。

## テスト

```bash
python -m pytest benchmarks/ppc/
```

`CORRECTION=bh`（既定）、`by`、`holm`、`max-stat`、`none` を指定可能。TOMLでは `[surrogate]` の `correction` を指定する。詳細な帰無仮説・依存性の注意はルートREADMEを参照。反復評価ではAUROC、AUPRC（average precision）、周辺指標の重み閾値Oracle F1も保存する。

### Stochastic Kuramoto generator

All Kuramoto presets use the same Euler–Maruyama generator. With standard Brownian motions having fixed pairwise correlation $\rho=0.5$ and adjacency $G$ (target × source), the SDE is

$$d\theta_i = [\omega_i + \sum_j K_{ij}\sin(\theta_j-\theta_i)]dt + \sigma dW_i.$$

The discrete increment is drift × `dt` plus Gaussian noise with marginal standard deviation `noise_sigma * sqrt(dt)` and fixed pairwise correlation 0.5. Its covariance is $\sigma^2 dt[(1-\rho)I+\rho\mathbf{1}\mathbf{1}^\top]$. Each step uses independent per-node standard normals and one shared standard normal, all freshly sampled. `noise_correlation=0.5` is recorded in metadata and is not configurable via TOML; phases are wrapped to $[0,2\pi)$. `K_true.npy` stores the effective matrix `base_k * G`, with no dimension normalization. The default is `base_k=5`, `noise_sigma=2.0`, `omega_mean=2π`, `omega_sd=1`, `edge_probability=0.2`, directed, 25000 integration points at `dt=0.01`, stride 10, 5000 additional burn-in steps (50 seconds). Expected incoming coupling is `base_k * edge_probability * (nodes-1)`, which increases with dimension at fixed edge probability. This is a benchmark design choice, not a tuned or uniquely canonical parameter set. The weak-coupling preset uses K=1 and the exploratory sweep uses K=1, 2.5, 5, 7.5, 10. `noise_kappa` / `--noise-kappa` / `NOISE_KAPPA` are replaced by `noise_sigma` / `--noise-sigma` / `NOISE_SIGMA`. Old simulated data and results (including the former independent-noise and 1/N-normalized models) are not comparable as identical settings; use fresh output directories. The initial phases remain uniform; finite burn-in does not guarantee stationarity.
