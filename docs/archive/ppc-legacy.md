> **旧仕様の保存用文書（実行手順として使用しないこと）。** 現行版は [PPCガイド](../ppc/README.md)。

# PPC benchmark

入力は MIMM と共通の `(n, p)` の位相データ（ラジアン、`.npy`）。リポジトリのルートで実行する。

```bash
DATA=data/phase/data.npy
ROOT=results/ppc_benchmark
```

## 実行可能な手法

| 手法 | ネットワーク選択 | 実行コマンド |
|---|---|---|
| MIMM (full PPC) | Group Lasso + PLIC (NW) | `FEATURES=torus ORDER=1 OUTPUT="$ROOT/mimm" bash scripts/run_sparse.sh "$DATA"` |
| AR-TG Dense | 全係数 MLE + 閾値 | `METHOD=artg_dense ARTG_FORM=full ARTG_THRESHOLD=0.5 DEVICE=cuda:0 OUTPUT="$ROOT/artg_dense" bash benchmarks/ppc/run_ppc.sh "$DATA"` |
| AR-TG Sparse | Group Lasso + MLE refit + AIC | `METHOD=artg_sparse ARTG_FORM=full DEVICE=cuda:0 OUTPUT="$ROOT/artg_sparse" bash benchmarks/ppc/run_ppc.sh "$DATA"` |
| AR-TG Dense TE | Dense MLE + held-out TE + 閾値 | `METHOD=artg_dense_te DEVICE=cuda:0 TE_THRESHOLD=0.01 OUTPUT="$ROOT/artg_dense_te" bash benchmarks/ppc/run_ppc.sh "$DATA"` |
| AR-TG Sparse TE | Group Lasso + AIC + held-out TE + 閾値 | `METHOD=artg_sparse_te DEVICE=cuda:0 TE_THRESHOLD=0.01 OUTPUT="$ROOT/artg_sparse_te" bash benchmarks/ppc/run_ppc.sh "$DATA"` |
| Fourier VAR | Group Lasso + Gaussian 作業尤度 AIC | `METHOD=fourier_var OUTPUT="$ROOT/fourier_var" bash benchmarks/ppc/run_ppc.sh "$DATA"` |
| Phase Dynamics | Group Lasso + Gaussian 作業尤度 AIC | `METHOD=phase_dynamics OUTPUT="$ROOT/phase_dynamics" bash benchmarks/ppc/run_ppc.sh "$DATA"` |
| PLV | Circular shift + Holm | `METHOD=plv OUTPUT="$ROOT/plv" bash benchmarks/ppc/run_ppc.sh "$DATA"` |
| PLI | Circular shift + Holm | `METHOD=pli OUTPUT="$ROOT/pli" bash benchmarks/ppc/run_ppc.sh "$DATA"` |
| Phase TE | Histogram CMI + Circular shift + Holm | `METHOD=phase_te OUTPUT="$ROOT/phase_te" bash benchmarks/ppc/run_ppc.sh "$DATA"` |

`artg` は `artg_sparse`、`artg_te` は `artg_dense_te` の互換名。Dense / Sparse は `ARTG_FORM=difference`（既定、2係数/辺/ラグ）または `full`（4係数/辺/ラグ）。MIMMの `torus` と比較する場合は `full` を使用する。`DEVICE=cpu` が既定、CUDA は AR-TG 系のみ対応（PyTorch float64）。`ARTG_SOLVER=fista DEVICE=cpu` で従来の位相差型 sparse ソルバーを使用できる。`ARTG_THRESHOLD` と `TE_THRESHOLD` の値は実行例であり、有意性検定ではない。省略時は重みのみ保存する。TE は nats 単位。Dense は閾値処理後の refit を行わない。

## 設定

| 環境変数 | 既定値 |
|---|---|
| `ORDER` | `1` |
| `N_ALPHAS` / `ALPHA_MIN_RATIO` | `81` / `1e-8` |
| `L2` / `REFIT_RIDGE` | `1e-5` / `0` |
| `TOL` / `RELATIVE_TOL` / `REFIT_TOL` | `1e-6` / `1e-3` / `1e-7` |
| `MAX_ITER` / `REFIT_MAX_ITER` | `5000` / `2000` |
| `ARTG_SOLVER` | `newton` |
| `N_SURROGATES` / `BINS` / `SIGNIFICANCE` / `SEED` | `999` / `8` / `0.05` / `0` |
| `TE_TRAIN_FRACTION` / `TE_DRAWS` / `TE_COV_RIDGE` | `.7` / `128` / `.1` |

上表は `run_ppc.sh` の設定（MIMM の `run_sparse.sh` とは別）。AR-TG の切片は常に自由、全ラグの同一有向辺（自己辺を含む）を一つのグループにする。`REFIT_RIDGE>0` の AIC は `aic_ridge_approx` として区別する。有限 MLE が存在しない場合や識別不能な場合、AIC の妥当性は保証されない。`phase_te` と `phase_dynamics` は `ORDER=1` のみ。PLV/PLI は同時刻・無向・対角除外。非ゼロ循環シフトを重複なしで最大999個選び、片側順位p値を計算し、全 p(p-1)/2 ペアに Holm 補正（既定0.05）。`network.png` は隣接行列・生の指標（0–1）・補正済みp値の3パネル。非有意な重みも保存する。Phase TE は2変量で、surrogate は条件付き独立性に対する厳密な検定ではなく探索的比較用。循環シフト検定は帰無仮説下での相対的な循環シフト不変性を仮定する。

AR-TG TE は Goffinet et al. (2026), [arXiv:2606.00496](https://arxiv.org/abs/2606.00496) の full 型 prediction model と条件付き Gaussian imputation に基づく。`TEST_DATA=test.npy` で独立な評価データを指定できる。省略時は時系列順に70%学習、残り評価（間に `ORDER` 点の gap、`TE_GAP` で変更可能）。独立性は保証されない。負の TE も保存する。両TE手法は full 型。Sparse TE は学習データだけで Group Lasso + AIC 選択・refit し、除外辺の TE は0。`prediction_adjacency` は AIC support、`adjacency` は TE 閾値による隣接行列。

## 比較

```bash
python -m benchmarks.ppc.compare \
    --models MIMM="$ROOT/mimm" AR-TG-Dense="$ROOT/artg_dense" AR-TG-Sparse="$ROOT/artg_sparse" AR-TG-Dense-TE="$ROOT/artg_dense_te" AR-TG-Sparse-TE="$ROOT/artg_sparse_te" PLV="$ROOT/plv" \
    --output "$ROOT/comparison"
```

`--truth truth.npy` で真の隣接行列との precision / recall / F1 / Hamming 距離を評価する。対角を除いた無向骨格と有向辺（有向手法のみ）を区別する。入力の電極順序を揃える。二値比較には Dense / TE の閾値指定が必要。異なる手法の AIC / PLIC の絶対値は直接比較しない。

出力：`config.json`, `summary.json`, `best_model.npz`, `figures/network.png`。二値選択時は `n_edges=*.txt`、パス探索手法は `path.csv`, `path.npz`, `figures/aic_path.png` も保存する。行列は target × source、図は1始まり。比較出力は `comparison.png`, `comparison.csv`。

## テスト

```bash
python -m pytest benchmarks/ppc/
```
