# Minimum Information Markov Model

If you use, please consider citing:
- [preprint for phase-amplitude coupling (not yet)]()
- [preprint for phase-coupling (not yet)]()
- [Sukeda and Sei, JMVA, 2027](https://www.sciencedirect.com/science/article/pii/S0047259X26000977)


## 1. 準備

ZIPを展開し、Python 3.10以上の環境で実行します。

```bash
cd mimm_package
pip install -e '.[torch,figures]'
```

GPUを使う場合は環境に対応するCUDA版PyTorchをインストールしてください。

```bash
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'
```

以下はすべて `mimm_package` から実行します。既定ではGPU 4台（`cuda:0,cuda:1,cuda:2,cuda:3`）を使用し、Sparse推定は `hybrid` 方式で実行します。GPUが4台利用可能であることを確認してください。GPU 1台なら `DEVICES=cuda:0 PARALLEL_MODE=sequential`、CPUなら `DEVICES=cpu PARALLEL_MODE=sequential` を指定してください。計算中はλ探索などの進捗が表示されます。別の端末で `nvidia-smi` を実行するとGPUの使用状況を確認できます。

## 2. 5次元の人工データ

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_phase_chain.sh
```

混合ノイズあり：

```bash
NOISY_FRACTION=0.05 OUTPUT=results/chain_mixture DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_phase_chain.sh
```

短い動作確認：

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 N_STEPS=100 N_ALPHAS=8 ALPHA_MIN_RATIO=0.05 REFINE_ROUNDS=0 KAPPA_NOISE=4 OUTPUT=results/chain_smoke bash scripts/run_phase_chain.sh
```

## 3. 蔵本モデル（ランダムグラフ）

5次元の復元実験（良好な復元結果が得られた設定）：

```bash
NODES=5 BASE_K=3 T=150 DT=0.01 STRIDE=10 OUTPUT=results/kuramoto_stride10 DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_kuramoto.sh
```

積分時間刻みは0.01、観測間隔は0.1、観測数は1500です。`NODES` を変更すれば任意の次元で実行できます。

有向グラフ・辺生成確率を変える場合：

```bash
NODES=10 DIRECTED=1 BASE_K=3 EDGE_PROBABILITY=0.2 T=150 DT=0.01 STRIDE=10 SEED=42 OUTPUT=results/kuramoto_directed DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_kuramoto.sh
```

STRIDEは蔵本モデルの観測間隔の設定です。任意の実データは間引かずに推定します。

人工データの2実験は位相差cos/sin、lag=1を使用します。

## 4. 自分の時系列データからグラフを推定

NumPyの `.npy` 形式で、行が時刻、列が変数の `(n,p)` 配列（nは観測数、pは変数数）を用意します。欠損値は事前に処理してください。

```python
import numpy as np
np.save('data.npy', X)
```

VAR型（現在値と過去値のKronecker積）：

```bash
FEATURES=var ORDER=1 DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_sparse.sh data.npy
```

位相差cos/sin型（入力はラジアン）：

```bash
FEATURES=phase-difference ORDER=1 OUTPUT=results/phase DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_sparse.sh data.npy
```

独自の関数：`experiments/custom_features.py` の `h(w)` を編集します。`w[0]` は現在、`w[1]` は1時点前です。出力は `(lag, target, source, component)` 順に平坦化してください。例は1辺・1ラグあたり2成分です。

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 FEATURES=custom ORDER=1 OUTPUT=results/custom bash scripts/run_sparse.sh data.npy --custom-h experiments.custom_features:h --custom-components 2
```

別のモジュールを使う場合は `--custom-h モジュール名:関数名` を指定します。独自関数の特徴量生成はCPUで行います。グループは同一有向辺の全ラグ・全成分をまとめます。上記の辺ごとの配置に当てはまらない関数・グループ構造はPython APIの `select_plic_parallel(X, h, order, groups=labels)` を利用してください（`labels` は特徴量ごとの整数グループID）。

## 4-2. PAC Analysis

```bash
HAC=nw FEATURES=phase-amplitude ORDER=1 \
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 \
SAVE_LEVEL=full \
OUTPUT=results/pac \
bash scripts/run_sparse.sh pac_eeg/phase_amplitude.npy
```


## 5. PLICのバイアス補正をMonte Carloで検証

標本サイズ別実験を基本とします。各Case・各標本サイズについて、Outer学習系列と独立なInnerテスト系列を生成し、MC-CV（Control Variate付きMonte Carlo）を基準にNW・Politis・IID・Oracle TIC（真のパラメータで評価）を比較します。

予備実験（各標本サイズでOuter=1000、Inner=500）：

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 \
SAMPLE_SIZES="100 250 500 1000 2000 4000" \
OUTER=1000 INNER=500 INNER_MODE=shared \
OUTPUT=results/plic_asymptotic_R1000_M500 \
bash scripts/run_plic_asymptotic.sh
```

本実験（各標本サイズでOuter=10000、Inner=1000）：

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 \
SAMPLE_SIZES="100 250 500 1000 2000 4000" \
OUTER=10000 INNER=1000 INNER_MODE=shared \
OUTPUT=results/plic_asymptotic_R10000_M1000 \
bash scripts/run_plic_asymptotic.sh
```

既定の `shared` は各Case・標本サイズ内でInner系列を全Outer試行に共有します。MC-CVは自動的に計算されます。Inner共有による誤差を含む近似MCSEも保存されます。独立したInner系列をOuter試行ごとに生成する比較実験では `INNER_MODE=nested` を指定します。

短い動作確認（CPU）：

```bash
DEVICES=cpu SAMPLE_SIZES="30 60" OUTER=4 INNER=6 GRID=64 OUTPUT=results/asymptotic_smoke bash scripts/run_plic_asymptotic.sh
```

単一の標本サイズだけを検証する場合：

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 N_STEPS=1000 OUTER=1000 INNER=500 INNER_MODE=shared OUTPUT=results/mc_outer1000 bash scripts/run_plic_mc.sh
```

`run_plic_asymptotic.sh` は内部で `run_plic_mc.sh` を各標本サイズについて実行します。標本サイズ別実験を行う場合、単独で `run_plic_mc.sh` を実行する必要はありません。単独実験の短い確認には `QUICK=1`（n=60、Outer=4、Inner=6、GRID=64）も利用できます。

出力先の各 `n_*/` に個別実験の結果、ルートに `asymptotic.csv` と `asymptotic.png` を保存します。大きな標本サイズ・反復数では計算量と保存容量が増加します。

## 6. 共通設定と出力

Sparse推定では `N_ALPHAS=200`、`ALPHA_MIN_RATIO=1e-8`、`REFINE_ROUNDS=2` が既定です。必要なら点数を増やせます。`REFINE_ROUNDS=0` で固定グリッドになります。辺数による候補の追加は行いません。探索結果の辺数範囲・端点・KKT残差の診断は `summary.json` と `path.csv` に保存します。最小のλでもPLICが最小なら、`ALPHA_MIN_RATIO=1e-9` などに変更して別の出力先で再実行してください。

GPU 2台に変更する場合の例：

```bash
DEVICES=cuda:0,cuda:1 PARALLEL_MODE=hybrid bash scripts/run_phase_chain.sh
```

Monte Carloを複数GPUで実行する場合も `DEVICES=cuda:0,cuda:1` を指定します。

`PARALLEL_MODE` は `sequential`、`cold`、`block-warm`、`hybrid` から選択できます。MCの並列化には `DEVICES` を指定します（`PARALLEL_MODE` は不要）。

出力先は `OUTPUT=results/任意の名前` で指定します（相対パスはパッケージ直下基準）。同じ設定・出力先でチェックポイントから再開する場合は元のコマンドの末尾に `--resume` を追加してください。新規実行では空の出力先を使ってください。標本サイズ別実験を途中で中断した場合、未開始の標本サイズには `--resume` を指定せず、開始済みの標本サイズだけを元の設定で再開してください。

- Sparse推定：`best_model.npz`（隣接行列・係数）、`path.csv`（λ・PLIC・辺数）、`figures/plic_path.png`、`figures/network.png`。人工データではこれらは `fit/` 内にあり、`recovery.json` も出力されます。
- Monte Carlo：`comparison.csv`（MC・NW・Politis・IID・Control variate等）、`summary.json`、各Caseのreplicate CSV。既定で中間統計量も保存します。標本サイズ別実験は常に `full` で保存します。
- `SAVE_LEVEL=full` で中間統計量を保存（Sparse推定の既定は `standard`）。VRAM不足の場合は `CHUNK_SIZE`（MCは `ROW_CHUNK` と `THETA_BATCH`）を小さくしてください。

特徴量の保存方式とチャンクサイズは自動選択（`DESIGN_MODE=auto`）です。必要なら `DESIGN_MODE=cached`（計算デバイスに保持）、`DESIGN_MODE=cpu-cache`（CPUに保持）、`DESIGN_MODE=matrix-free`（逐次生成）で変更できます。λの進捗は実行中に表示されます。旧版のチェックポイントではなく、新しい `OUTPUT` を指定して実行してください。

`plic_path.png` は3×3の9パネル（PLIC全体・空グラフ除外・正則化パス・辺数・構成項）です。既存の `standard` / `full` 保存結果から図だけを更新する場合：

```bash
python -m experiments.replot_sparse results/kuramoto_stride10/fit
```

## 7. HAC推定方法の選択・比較

Sparse推定の既定は従来のNewey–West（`HAC=nw`）です。今回のバイアス検証で良好だったPolitis (2011) に基づく自動バンド幅・台形Flat-top・PSD補正を使う場合：

```bash
HAC=politis FEATURES=phase-difference ORDER=1 DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 OUTPUT=results/sparse_politis bash scripts/run_sparse.sh data.npy
```

`run_phase_chain.sh`、`run_kuramoto.sh` でも `HAC=politis` を指定できます。Python APIでは `select_plic_parallel(..., hac="politis")` または `select_plic(..., hac="politis")`。両方法のPLICを保存し、指定した方法で最適λを選択します。`--bandwidth` はNWだけに作用します。

新規MC実験ではNWとPolitisを自動的に比較するため、HACの指定や再計算は不要です。
保存済みfull結果から再推定・GPU不要で比較する場合：

```bash
bash scripts/run_politis_comparison.sh results/mc_outer1000
```

出力：`politis_comparison/` 内の `politis_comparison.csv`、`politis_replicates.csv`、`politis_comparison.png`。
Politisの実装詳細は `POLITIS.md` を参照してください。

## 8. HACの探索的比較（通常は不要）

NW・Politisの通常比較には不要です。保存済みのMC実験（`SAVE_LEVEL=full`）からHACカーネル・バンド幅を比較（CPUのみ、再推定不要）：

```bash
bash scripts/run_hac_comparison.sh results/mc_outer1000
```

`BANDWIDTHS=2,4,6,10,20,50`、`KERNELS=bartlett,parzen,qs,flat-top,truncated` で変更できます。出力は入力先の `hac_comparison/`（CSVと結合PNG）。Flat-topとTruncatedはPSD補正前後を比較します。QSは全ラグを使用し、q=0は全カーネル共通の中心化ラグ0です。
