# MIMM v1.1.0：共通推定・実験ガイド

## 1. 準備

ZIPを展開し、Python 3.9以上の環境で実行します。

```bash
cd mimm_package
pip install -e '.[torch,figures,graph]'
```

GPUを使う場合は環境に対応するCUDA版PyTorchをインストールしてください。

```bash
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'
```

以下はすべて `mimm_package` から実行します。既定ではGPU 4台（`cuda:0,cuda:1,cuda:2,cuda:3`）を使用し、Sparse推定は `block-warm` 方式で実行します。GPUが4台利用可能であることを確認してください。GPU 1台なら `DEVICES=cuda:0 PARALLEL_MODE=sequential`、CPUなら `DEVICES=cpu PARALLEL_MODE=sequential` を指定してください。計算中はλ探索などの進捗が表示されます。別の端末で `nvidia-smi` を実行するとGPUの使用状況を確認できます。

## 基本ワークフロー

```bash
python examples/phase_chain/make_phase_chain.py
FEATURES=phase-difference OUTPUT=results/chain bash scripts/run_sparse.sh
bash scripts/run_experiment.sh configs/simulation/graph.toml --input results/chain
```

データ生成は `data.npy`、`data_info.json`、人工データでは `true_graph.npy` を作成します。生成ファイルは上書きされるので、必要なら `--output other.npy` を指定してください。推定時は入力のハッシュが一致するメタデータと真のグラフを結果フォルダに保存します。`run_sparse.sh` の入力省略時は `data.npy`、出力省略時は `results/sparse` です。明示的な入力ファイル指定も従来どおり可能です。

蔵本モデル（既定値は5ノード、K=5、時間長T=250、dt=0.01、stride=10（2500観測点））：

```bash
python examples/kuramoto/make_kuramoto.py --directed
FEATURES=phase-difference OUTPUT=results/kuramoto bash scripts/run_sparse.sh
bash scripts/run_experiment.sh configs/simulation/graph.toml --input results/kuramoto -- --include-refit
```

グラフ解析は推定を再実行せず、`best_model.npz` を読み込みます。旧人工データ実験の `fit/` も自動認識します。出力は `graph/` に保存されます（再実行時は `--output` で空の別フォルダを指定）。binary、LASSO重み、オプションのrefit重みについて、有向次数・強度・相互性・クラスタリング・効率・中心性・連結成分・Louvainコミュニティを計算し、CSV、GraphML、PNGを出力します。行はtarget、列はsourceです。経路距離は重みの逆数、到達不能な対の効率は0です。対角成分はネットワーク指標から除外し `diagonal.csv` と元の行列に保存します。PACのグラフはチャネル単位への射影であり、経路を生理学的な伝達経路と解釈しません。重み付き指標の比較には同じ特徴量スケールが必要です。

### 実データの作成例（任意）

```bash
pip install -e '.[neural]'
python examples/human_eeg/make_eeg.py --data-dir ../data/Sedation-RestingState --patient 2 --state 000 --start-epoch 0 --dim 5
FEATURES=phase-amplitude HAC=nw OUTPUT=results/eeg bash scripts/run_sparse.sh
bash scripts/run_experiment.sh configs/simulation/graph.toml --input results/eeg
```

EEGはSlow–Alpha（0.5–1.5 / 8–15 Hz）、端点除外0秒、stride=1、epoch 0のみを既定とします。必要なら `--edge-seconds` を明示してください。実際のデータファイルによる検証は未実施です。状態IDはファイル識別子であり、実験条件はdatainfo.matで別途確認してください。

```bash
python examples/marmoset_ecog/make_ecog.py --data-dir ../data/riken-auditory-ECoG --animal Ji --session 1 --channels 1 2 3 4 5 --start 2000 --stop 6000
FEATURES=phase-amplitude HAC=nw OUTPUT=results/ecog bash scripts/run_sparse.sh
bash scripts/run_experiment.sh configs/simulation/graph.toml --input results/ecog
```

ECoGはJi/Orの連続記録を対象に、Theta–High Gamma（4–8 / 80–160 Hz）を例示します。刺激の非定常性、リファレンス、アーチファクト、端点除外は別途確認してください。自動CMRやイベント解析はこのCLIにはありません。両例とも振幅正規化は既定で行わず、`--normalization mean` で選択できます。仮説検定はデータセットごとの実験計画に応じて別スクリプトに実装します。

## 2. 5次元の人工データ

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_experiment.sh configs/simulation/phase_chain.toml
```

混合ノイズあり：

```bash
NOISY_FRACTION=0.05 OUTPUT=results/chain_mixture DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_experiment.sh configs/simulation/phase_chain.toml
```

短い動作確認：

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 N_STEPS=100 N_ALPHAS=8 ALPHA_MIN_RATIO=0.05 REFINE_ROUNDS=0 KAPPA_NOISE=4 OUTPUT=results/chain_smoke bash scripts/run_experiment.sh configs/simulation/phase_chain.toml
```

## 3. 蔵本モデル（ランダムグラフ）

5次元の復元実験（標準設定）：

```bash
NODES=5 BASE_K=5 T=250 DT=0.01 STRIDE=10 OUTPUT=results/kuramoto_stride10 DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_experiment.sh configs/simulation/kuramoto.toml
```

積分時間刻みは0.01、観測間隔は0.1、観測数は2500です。`NODES` を変更すれば任意の次元で実行できます。

有向グラフ・辺生成確率を変える場合：

```bash
NODES=10 DIRECTED=1 BASE_K=5 EDGE_PROBABILITY=0.2 T=250 DT=0.01 STRIDE=10 SEED=42 OUTPUT=results/kuramoto_directed DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_experiment.sh configs/simulation/kuramoto.toml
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

位相差を整数倍したモデル（例：$2\phi_{t,i}-3\phi_{t-\ell,j}$、全ラグ1〜3）：

```bash
FEATURES=phase-difference ORDER=3 TARGET_MULTIPLIER=2 SOURCE_MULTIPLIER=3 OUTPUT=results/phase_23 DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_sparse.sh data.npy
```

`FEATURES=torus` でも同じ整数倍を指定できます（cos/sinの積4成分）。両倍率の既定値は1です。

PAC型：`phase` と `amplitude` は同じ `(n,p)` 形状で、位相はラジアン、振幅は非負とします。

```python
np.save('pac.npy', np.concatenate([phase, amplitude], axis=1))
```

通常のPAC（振幅×過去位相のcos/sin、例：3倍位相、全ラグ1〜3）：

```bash
FEATURES=phase-amplitude ORDER=3 SOURCE_MULTIPLIER=3 HAC=nw OUTPUT=results/pac_3 DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_sparse.sh pac.npy
```

位相差で振幅を変調する拡張PAC（通常のPACとは異なる特徴関数）：

```bash
FEATURES=phase-amplitude ORDER=3 PAC_PHASE_DIFFERENCE=1 TARGET_MULTIPLIER=2 SOURCE_MULTIPLIER=3 HAC=nw OUTPUT=results/pac_diff23 DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 bash scripts/run_sparse.sh pac.npy
```

`ORDER=d` はラグ1〜dをすべて含みます（単一のラグdのみではありません）。Python APIでは `functools.partial(phase_amplitude_features, source_multiplier=3)` のように指定し、モデルの `order` とグループの `order` を合わせてください。拡張PACでは `phase_difference=True` を指定します。出力係数の形状と辺単位のグループ化は従来と同じです。倍率は正整数で、設定は `config.json` と `best_model.npz` に保存されます。

独自の関数：`experiments/custom_features.py` の `h(w)` を編集します。`w[0]` は現在、`w[1]` は1時点前です。出力は `(lag, target, source, component)` 順に平坦化してください。例は1辺・1ラグあたり2成分です。

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 FEATURES=custom ORDER=1 OUTPUT=results/custom bash scripts/run_sparse.sh data.npy --custom-h experiments.custom_features:h --custom-components 2
```

別のモジュールを使う場合は `--custom-h モジュール名:関数名` を指定します。独自関数の特徴量生成はCPUで行います。グループは既定で同一有向辺の全ラグ・全成分をまとめます。上記の辺ごとの配置に当てはまらない関数・グループ構造はPython APIの `select_plic_parallel(X, h, order, groups=labels)` を利用してください（`labels` は特徴量ごとの整数グループID）。

## 5. PLICのバイアス補正をMonte Carloで検証

標本サイズ別実験を基本とします。各Case・各標本サイズについて、Outer学習系列と独立なInnerテスト系列を生成し、MC-CV（Control Variate付きMonte Carlo）を基準にNW・Politis・IID・Oracle TIC（真のパラメータで評価）を比較します。

予備実験（各標本サイズでOuter=1000、Inner=500）：

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 \
SAMPLE_SIZES="100 250 500 1000 2000 4000" \
OUTER=1000 INNER=500 INNER_MODE=shared \
OUTPUT=results/plic_asymptotic \
bash scripts/run_experiment.sh configs/simulation/plic_asymptotic.toml
```

本実験（各標本サイズでOuter=10000、Inner=1000）：

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 \
SAMPLE_SIZES="100 250 500 1000 2000 4000" \
OUTER=10000 INNER=1000 INNER_MODE=shared \
OUTPUT=results/plic_asymptotic_R10000_M1000 \
bash scripts/run_experiment.sh configs/simulation/plic_asymptotic.toml
```

既定の `shared` は各Case・標本サイズ内でInner系列を全Outer試行に共有します。MC-CVは自動的に計算されます。Inner共有による誤差を含む近似MCSEも保存されます。独立したInner系列をOuter試行ごとに生成する比較実験では `INNER_MODE=nested` を指定します。

短い動作確認（CPU）：

```bash
DEVICES=cpu SAMPLE_SIZES="30 60" OUTER=4 INNER=6 GRID=64 OUTPUT=results/asymptotic_smoke bash scripts/run_experiment.sh configs/simulation/plic_asymptotic.toml
```

単一の標本サイズだけを検証する場合：

```bash
DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 N_STEPS=1000 OUTER=1000 INNER=500 INNER_MODE=shared OUTPUT=results/mc_outer1000 bash scripts/run_experiment.sh configs/simulation/plic_mc.toml
```

`configs/simulation/plic_asymptotic.toml` は内部で `configs/simulation/plic_mc.toml` を各標本サイズについて実行します。標本サイズ別実験を行う場合、単独で `configs/simulation/plic_mc.toml` を実行する必要はありません。単独実験の短い確認には `QUICK=1`（n=60、Outer=4、Inner=6、GRID=64）も利用できます。

出力先の各 `n_*/` に個別実験の結果、ルートに `asymptotic.csv` と `asymptotic.png` を保存します。大きな標本サイズ・反復数では計算量と保存容量が増加します。

## 6. 共通設定と出力

`GROUP_MODE=edge`（既定）は同一有向辺の全ラグを一括選択し、`edge-lag` はラグ別に選択します。`GROUP_WEIGHTS=unit`（既定）または `sqrt-size` を指定できます。詳細は [ラグ別Group Lasso](../theory/LAG_GROUPS.md)。


Sparse推定の既定は固定対数グリッド `N_ALPHAS=81`、`ALPHA_MIN_RATIO=1e-8`、`REFINE_ROUNDS=0` です。最大λからその1億分の1まで、1桁当たり10区間で探索します。適応的な追加探索は `REFINE_ROUNDS=2` などで明示的に有効化できます（各round最大 `REFINE_MAX_INTERVALS=8` 区間、各 `REFINE_POINTS=4` 点）。辺数を指定して候補を生成しません。有限グリッドなので連続的なλ全域の最小値は保証しません。

| 設定 | 既定値（シェルスクリプト） |
|---|---|
| `DEVICES` | `cuda:0,cuda:1,cuda:2,cuda:3` |
| `PARALLEL_MODE` | `block-warm` |
| `DESIGN_MODE` | `cached` |
| `CHUNK_SIZE` | `8192` |
| `N_ALPHAS` | `81` |
| `ALPHA_MIN_RATIO` | `1e-8` |
| `REFINE_ROUNDS` | `0` |
| `PATH_SOLVER` | `prox-newton` |
| `TOL`（`--tol`） | `1e-6` |
| `RELATIVE_TOL` | `1e-3` |
| `GROUP_MODE` | `edge` |
| `GROUP_WEIGHTS` | `unit` |
| `HAC` | `nw` |
| `SAVE_LEVEL` | `full` |
| `CHECKPOINT_EVERY` | `1` |

ridge（単一系列では Group Lasso の自己辺 `5e-3`、非自己辺 `5e-7`、refit `5e-5`、複数系列ではすべて `0` が既定）、refit許容誤差（`1e-7`）、最大反復数（Group Lasso 5000、refit 2000）、float64は従来どおりです。特徴関数、次数、整数倍率は実験に応じて指定します。

位相差モデルの実行例：

```bash
FEATURES=phase-difference ORDER=2 TARGET_MULTIPLIER=1 SOURCE_MULTIPLIER=1 \
OUTPUT=results/phase_m1_n1_d2 bash scripts/run_sparse.sh
```

直接 `python -m experiments.sparse_plic` を使う場合も探索・最適化・キャッシュ・保存設定は同じですが、デバイスはCPU、図とログの保存は明示指定が既定です。Python API `select_plic_parallel` は同じ固定グリッド・KKT設定を使用し、メモリに応じた自動キャッシュ・チャンク選択を維持します。低レベルの `select_plic` は同じグリッド・絶対許容誤差ですが、従来のsolverと絶対KKT基準を維持します。

Group Lassoは既定で `PATH_SOLVER=prox-newton`（Working Set付き近接NewtonとFISTA fallback）を使用します。`RELATIVE_TOL=1e-3` では正のλに対して `min(TOL, RELATIVE_TOL * λ)` で全groupのKKT残差を検証します。未収束は候補から除外されます。比較用の従来方式は `PATH_SOLVER=fista RELATIVE_TOL=0` です。`path.csv` の `path_tolerance`、`path_kkt`、`path_solver`、`path_newton_iterations`、`path_inner_iterations` を確認してください。反復数には近接Newtonの内側の二次問題反復は含まれません。既定値が変わったため、旧版の実験を再開せず、新規出力先を使用してください。

GPU 2台に変更する場合の例：

```bash
DEVICES=cuda:0,cuda:1 PARALLEL_MODE=block-warm bash scripts/run_experiment.sh configs/simulation/phase_chain.toml
```

Monte Carloを複数GPUで実行する場合も `DEVICES=cuda:0,cuda:1` を指定します。

`PARALLEL_MODE` は `sequential`、`cold`、`block-warm`、`hybrid` から選択できます。MCの並列化には `DEVICES` を指定します（`PARALLEL_MODE` は不要）。

出力先は `OUTPUT=results/任意の名前` で指定します（相対パスはパッケージ直下基準）。同じ設定・出力先でチェックポイントから再開する場合は元のコマンドの末尾に `--resume` を追加してください。新規実行では空の出力先を使ってください。標本サイズ別実験を途中で中断した場合、未開始の標本サイズには `--resume` を指定せず、開始済みの標本サイズだけを元の設定で再開してください。

- Sparse推定：`best_model.npz`（隣接行列・係数）、`path.csv`（λ・PLIC・辺数）、`figures/plic_path.png`、`figures/network.png`。人工データで `true_graph.npy` がある場合は `figures/true_adjacency.png` も保存します。人工データではこれらは `fit/` 内にあり、`recovery.json` も出力されます。
- Monte Carlo：`comparison.csv`（MC・NW・Politis・IID・Control variate等）、`summary.json`、各Caseのreplicate CSV。既定で中間統計量も保存します。標本サイズ別実験は常に `full` で保存します。
- Sparse推定は既定で `SAVE_LEVEL=full`（中間統計量を保存）。容量を抑えるには `SAVE_LEVEL=standard` を指定します。VRAM不足の場合は `CHUNK_SIZE`（MCは `ROW_CHUNK` と `THETA_BATCH`）を小さくしてください。

既定の `DESIGN_MODE=cached` は全交換差分行列を各計算デバイスに保持するため、大規模データや少容量GPUではメモリ不足になることがあります。必要なら `DESIGN_MODE=auto`（自動選択）、`DESIGN_MODE=cpu-cache`、`DESIGN_MODE=matrix-free`、または小さい `CHUNK_SIZE` を指定してください。チャンクを小さくしても全行列の保存容量自体は減りません。例えばCPUでは `DEVICES=cpu DESIGN_MODE=auto CHUNK_SIZE=512` を指定できます。λの進捗は実行中に表示されます。

`plic_path.png` は3×3の9パネル（PLIC全体・空グラフ除外・正則化パス・辺数・構成項）です。`PLIC vs model size` と `PLIC vs cross-channel edges` では、見やすさのため empty model（#edges = 0）の点を除外しています。既存の `standard` / `full` 保存結果から図だけを更新する場合：

```bash
python -m experiments.replot_sparse results/kuramoto_stride10/fit
```

## 7. HAC推定方法の選択・比較

Sparse推定の既定は従来のNewey–West（`HAC=nw`）です。今回のバイアス検証で良好だったPolitis (2011) に基づく自動バンド幅・台形Flat-top・PSD補正を使う場合：

```bash
HAC=politis FEATURES=phase-difference ORDER=1 DEVICES=cuda:0,cuda:1,cuda:2,cuda:3 OUTPUT=results/sparse_politis bash scripts/run_sparse.sh data.npy
```

`configs/simulation/phase_chain.toml`、`configs/simulation/kuramoto.toml` でも `HAC=politis` を指定できます。Python APIでは `select_plic_parallel(..., hac="politis")` または `select_plic(..., hac="politis")`。HAC=nw（既定）ではNWとIIDのみ計算し、Politisは省略します。HAC=politisでは従来どおり3方法を計算します。`--bandwidth` はNWだけに作用します。

新規MC実験ではNWとPolitisを自動的に比較するため、HACの指定や再計算は不要です。v0.6.9などの保存済みfull結果から再推定・GPU不要で比較する場合：

```bash
bash scripts/run_experiment.sh configs/simulation/politis_comparison.toml --input results/mc_outer1000
```

出力：`politis_comparison/` 内の `politis_comparison.csv`、`politis_replicates.csv`、`politis_comparison.png`。
詳細は [Politis HAC](../theory/POLITIS.md) を参照してください。

## 8. HACの探索的比較（通常は不要）

NW・Politisの通常比較には不要です。保存済みのMC実験（`SAVE_LEVEL=full`）からHACカーネル・バンド幅を比較（CPUのみ、再推定不要）：

```bash
bash scripts/run_experiment.sh configs/simulation/hac_comparison.toml --input results/mc_outer1000
```

`BANDWIDTHS=2,4,6,10,20,50`、`KERNELS=bartlett,parzen,qs,flat-top,truncated` で変更できます。出力は入力先の `hac_comparison/`（CSVと結合PNG）。Flat-topとTruncatedはPSD補正前後を比較します。QSは全ラグを使用し、q=0は全カーネル共通の中心化ラグ0です。

## 9. 仮説検定（任意・Human EEGの例）

被験者単位で集約したCSV（`subject,condition,density`、各被験者・各条件1行）を用意した場合のみ、反復測定ANOVAの例を実行できます。

```bash
python examples/human_eeg/run_statistics.py results/subject_metrics.csv --metric density --output results/density_anova.json
```

完全な対応デザインを要求します。球面性・残差の仮定を確認し、多重比較補正や事後検定は実験計画に応じて別途行ってください。epochを独立な被験者として扱わないでください。

### 数値計算と診断

Group Lassoは近接Newton法とFISTA fallback、refitは初期Hessianによる固定座標変換付きL-BFGS（利用できない場合はwarm-start L-BFGS）を使用します。`path.csv` に最適化、全ペア集計、NW/IID共分散、線形方程式、統計量保存の時間を記録します。`timing.json` の `_worker_sum` は各workerの処理時間の合計です。NWのみの場合、PolitisのCSV列・共分散行列は省略され、`path.npz` の `plic_politis` は NaN になります。

小さいλ・悪条件なモデルで未収束となる場合があります。未収束候補は採用されません。`path.csv` の `status`、`path_kkt`、`path_tolerance`、`refit_kkt` を確認してください。v1.0は既定設定の変更であり、v0.7.5の最適化アルゴリズム自体は変更していません。

Kuramoto simulations now use Euler–Maruyama with Gaussian diffusion (fixed pairwise correlation 0.5; `NOISE_SIGMA=2.0`, increment SD = `NOISE_SIGMA * sqrt(DT)`) and effective edge coupling `BASE_K` (no dimension normalization). `OMEGA_MEAN` and `OMEGA_SD` specify the normal intrinsic angular-frequency distribution. See [PPC generator details](../ppc/README.md).
