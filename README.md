# Minimum Information Markov Model (MIMM)

MIMMによる時系列ネットワーク推定、PLICによるモデル選択、位相間結合（PPC）・位相振幅結合（PAC）の研究用コード。パッケージバージョンは `1.1.0`（`pyproject.toml`）。PPCベンチマークと実験的PACモデルを統合した `dev` の実行ガイドです。

## インストール

Python 3.9以上。リポジトリのルートで実行します。

```bash
python -m pip install -e '.[torch,figures,graph]'
# EEG / ECoG を扱う場合
python -m pip install -e '.[neural]'
```

GPUを使用する場合は環境に対応するCUDA版PyTorchを用意してください。

```bash
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'
```

`benchmarks` と `experimental` は配布パッケージの対象外なので、Pythonモジュールの直接実行はリポジトリ直下で行います。以下のコマンドも直下を基準とします。

## 代表的な実験コマンド（8種類）

以下は `configs/representative/` に用意した実行可能なプリセットです。リポジトリ直下から実行します。EEG は1 participant・1 stateから、PPC 19chではepoch 0のみ（2500点）、PAC 5chでは連続10 epoch（25000点）を既定で1データセットとし、周波数帯ごとに独立に推定します。Kuramoto の1試行は1乱数seed、30試行はseed 0–29を意味します。

### 実行コマンド

```bash
# 1. Human EEG 19ch: Sparse MIMM PPC（epoch 0のみ、2500点、3帯域）
bash scripts/run_experiment.sh configs/representative/ppc_eeg_sparse.toml --participant 2 --state 000 --trial 0 --n-epochs 1 --stride 1 --band all
# 2. Human EEG 19ch: 全PPC手法（epoch 0のみ、2500点、3帯域）
bash scripts/run_experiment.sh configs/representative/ppc_eeg_all.toml --participant 2 --state 000 --trial 0 --n-epochs 1 --stride 1 --band all
# 3. Kuramoto 5次元: Sparse MIMM PPC（1 seed）
bash scripts/run_experiment.sh configs/representative/kuramoto5_sparse.toml
# 4. Kuramoto 5次元: 全PPC手法（30 seeds、Mean ± SD）
bash scripts/run_experiment.sh configs/representative/kuramoto5_all.toml
# 5. Kuramoto 19次元: Sparse MIMM PPC（1 seed）
bash scripts/run_experiment.sh configs/representative/kuramoto19_sparse.toml
# 6. Kuramoto 19次元: 全PPC手法（30 seeds、Mean ± SD）
bash scripts/run_experiment.sh configs/representative/kuramoto19_all.toml
# 7. Human EEG 5ch: Sparse MIMM PAC（10 epochsを連結、2帯域ペア）
bash scripts/run_experiment.sh configs/representative/pac_eeg_sparse.toml --participant 2 --state 000 --trial 0 --n-epochs 10 --stride 1 --band all
# 8. Human EEG 5ch: 全PAC手法（10 epochsを連結、2帯域ペア）
bash scripts/run_experiment.sh configs/representative/pac_eeg_all.toml --participant 2 --state 000 --trial 0 --n-epochs 10 --stride 1 --band all
```

### 実験条件

| # | データ | 方法（手法数） | データ試行数（EEGは連結後） | 使用epoch数（1試行あたり） | 観測数（1試行・1帯域） | 周波数帯・帯域ペア数 | 総推定回数（試行 × 帯域 × 手法） | 出力（`results/representative/` 以下） |
|---|---|---|---:|---:|---:|---|---:|---|
| 1 | EEG 19ch | Sparse MIMM (1) | 1 | 1 | 2500 | 3 (Alpha/Beta/Gamma) | 1 × 3 × 1 = 3 | `ppc_eeg_sparse/` |
| 2 | EEG 19ch | 全PPC手法 (11) | 1 | 1 | 2500 | 3 (Alpha/Beta/Gamma) | 1 × 3 × 11 = 33 | `ppc_eeg_all/` |
| 3 | 有向 Kuramoto 5次元 | Sparse MIMM (1) | 1 | — | 2500 | 1 (帯域分割なし) | 1 × 1 × 1 = 1 | `kuramoto5_sparse/` |
| 4 | 有向 Kuramoto 5次元 | 全PPC手法 (11) | 30 | — | 2500 | 1 (帯域分割なし) | 30 × 1 × 11 = 330 | `kuramoto5_all/` |
| 5 | 有向 Kuramoto 19次元 | Sparse MIMM (1) | 1 | — | 2500 | 1 (帯域分割なし) | 1 × 1 × 1 = 1 | `kuramoto19_sparse/` |
| 6 | 有向 Kuramoto 19次元 | 全PPC手法 (11) | 30 | — | 2500 | 1 (帯域分割なし) | 30 × 1 × 11 = 330 | `kuramoto19_all/` |
| 7 | EEG 5ch | Sparse MIMM (1) | 1 | 10 | 25000 | 2 (Slow–Alpha/Theta–Gamma) | 1 × 2 × 1 = 2 | `pac_eeg_sparse/` |
| 8 | EEG 5ch | 全PAC手法 (9) | 1 | 10 | 25000 | 2 (Slow–Alpha/Theta–Gamma) | 1 × 2 × 9 = 18 | `pac_eeg_all/` |

**データ試行数と総推定回数は異なる。** EEGの1試行は1 participant・1 stateから選んだepoch（PPCは1、PACは10が既定）を連結した1データセットであり、各帯域を別々に推定する。epoch数は推定回数の乗数ではない。例えば実験1は1試行から3ネットワーク、実験7は1試行から2ネットワークを推定する。Kuramotoでは1乱数seedを1試行とし、帯域分割を行わない（回数の計算上は1とする）。総推定回数は予定される試行 × 帯域 × 手法の組み合わせ数であり、正則化パス上の個別fitやsurrogateの内部計算は含まない。

**EEGの選択：** `--participant` はデータのpatient ID、`--state` は3桁の記録state、`--trial` は開始epochの0始まりのEEGLAB index、`--n-epochs` はそこから使う連続epoch数、`--stride` は連結後の間引き間隔。既定はPPCが `2 / 000 / 0 / 1 / 1`（epoch 0のみ）、PACが `2 / 000 / 0 / 10 / 1`（epoch 0–9）。不足するepochは暗黙に補わずエラーとする。1 epochだけなら `--n-epochs 1`。participantを変更するときは、そのparticipantに存在するstateも指定する（例えば `--participant 3 --state 003 --trial 0`）。TOMLの `[data]` の `patient`、`state`、`trial`、`n_epochs`、`stride` を編集してもよい。利用可能なID・stateは `examples/neural_data.py` の `HUMAN_EEG_RECORDINGS` の記録定義を参照（下記コマンドでも確認可能）。データルートは `[data].data_dir`（既定 `../data/Sedation-RestingState`、リポジトリ直下からの相対パス）。異なるparticipant、state、開始epoch、epoch数、strideは別の出力フォルダとなる。

```bash
# 利用可能な participant と state の一覧
python -c 'from examples.neural_data import HUMAN_EEG_RECORDINGS as r; print("\n".join("%02d: %s" % (i, " ".join(v.state_ids)) for i,v in r.items()))'
# 例: Participant 03、state 003、2番目のepochから10個、Alphaのみ、間引きなし（実行計画のみ）
bash scripts/run_experiment.sh configs/representative/ppc_eeg_all.toml --participant 3 --state 003 --trial 1 --n-epochs 10 --band alpha --stride 1 --dry-run
```

| EEGの帯域 | 位相（Hz） | 振幅（Hz） |
|---|---:|---:|
| PPC Alpha | 8–13 | — |
| PPC Beta | 13–30 | — |
| PPC Gamma | 30–45 | — |
| PAC Slow–Alpha | 0.5–1.5 | 8–15 |
| PAC Theta–Gamma | 4–8 | 30–45 |

`--band all`（既定）は全帯域を実行する。PPCは `--band alpha` / `beta` / `gamma`、PACは `--band slow-alpha` / `theta-gamma`（アンダースコアも可）で1帯域に限定できる。TOMLのトップレベル `band` でも選択でき、CLIが優先する。帯域境界は `[bands.*]` で編集する。

PPC・PACとも、各epochを元の250 Hzで独立にバンドパスフィルタ・Hilbert変換し、PPCは位相、PACは位相と振幅包絡を抽出する。PPC・PACとも端の除外は既定0秒（TOML `[data].edge_seconds` で変更可）。PACの固定スケーリング（振幅を `1e-6` で除算）は維持する。端点付近のフィルタ/Hilbertの過渡応答に注意し、必要に応じて端点除外の感度分析を行う。その後、epoch順に連結して全体を `x[::stride]` で間引く（既定1、250 Hz、間引きなし）。`--stride 10` を明示すると25 Hzになる。Beta・Gammaなど高速な位相の時間変化を扱う場合は、間引きによる時間分解能の低下に注意する。これは抽出済み特徴量の間引きで、アンチエイリアスフィルタを追加しない。**現在の時系列推定器はepoch境界を通常の遷移として扱うため、境界由来の人工的な遷移が含まれる。** 境界位置は `data_info.json` の `trial_offsets` に保存されるが、推定器での除外は未実装。PPC 19chは既存の19chセット、PAC 5chは F3/Fz/F4/O1/O2。表の観測数は1 epochが2500点の場合の値。実データのepoch長は読み込んだ記録に依存し、必要に応じstrideを調整する。端点除外を変える場合も `output` を変更する。

**Kuramotoの共通条件：** 有向 Erdős–Rényi グラフ（辺確率0.2）、Euler–Maruyama 離散化、非ゼロ辺の結合係数 `base_k=5.0`（次元数による正規化なし）、固有角周波数は独立な正規分布（平均2π rad/s、標準偏差1 rad/s）、等相関Brownianノイズ（振動子間相関0.5固定）の拡散振幅 `noise_sigma=2.0` rad/√s。dt=0.01、積分25000ステップ（コードの時間長 `T=250`）、stride=10、2500観測点、burn-in 5000ステップ（50秒、観測区間とは別）。1試行はseed=42、30試行はseed=0–29。`[data]` の `nodes`、`base_k`、`noise_sigma`、`omega_mean`、`omega_sd`、`stride`、`n_samples`（間引き後の観測数）等を変更できる。独立seedから生成したグラフは重複を許容する。旧von Misesノイズの `noise_kappa` は廃止し、独立ノイズを用いた旧実験とも異なるデータ生成条件なので結果を混在させない。詳細は [PPC実験](docs/ppc/README.md) を参照。

**推定条件・全手法の範囲：**

- MIMM: PPCは位相差特徴量、PACはphase-amplitude特徴量（いずれも次数1・基本波）。SparseはGroup Lasso、81点、最小正則化比1e-8、PLIC（NW HAC、既定）、unit weight。PPCはedge、PACはedge-lag。DenseはGroup Lassoなし、ridge=1e-5（既定）。
- 全PPC（11手法）: Sparse/Dense MIMM、AR-TG Dense/Sparse/Dense TE/Sparse TE、Fourier VAR、Phase Dynamics、PLV、PLI、Phase TE。AR-TGはdifference型、TEは時系列順70%を学習に用いる既定のheld-out方式。Dense MIMMとAR-TG Denseは重みの閾値0.5、AR-TG TEは0.01 nats（記述的閾値であり統計的検定ではない）。Sparse AR-TG等はAIC選択。
- 全PAC（9手法）: Sparse/Dense MIMM、Experimental PAC Model 1–5、Tort MI、Gamma GLM-CFC。Dense MIMMの暫定閾値0.5。Tort MIは18 bins、GLM-CFCは10 control points、999 circular-shift surrogates、BH、有意水準0.05、seed=0。i.i.d.ベースラインはlag 0、MIMM/experimentalはlag 1なので、同一の統計的推定対象ではない。
- PPCのPLV/PLI/Phase TEとPACのTort MI/GLM-CFCは既定999個の非ゼロ円環シフト（非復元、上限 n−1）、BH FDR 0.05、seed=0。Phase TEは8 bins。19次元のHolmでは n=2500 で棄却不能だが、BHは複数の小さいp値があれば棄却可能（検出保証ではない）。BHのFDR保証は独立性またはPRDS等を仮定する。任意の依存性を考慮する場合はBY（保守的）を選べる。

共通のTOML設定（`configs/representative/kuramoto5_all.toml`、19次元は継承、EEG全手法・PAC baselineにも同様）：

```toml
[surrogate]
method = "circular_shift"
n_surrogates = 999
seed = 0
alpha = 0.05
correction = "bh"  # bh / by / holm / max-stat / none
```

単体推定では `CORRECTION=holm METHOD=plv bash scripts/run_ppc_baseline.sh data.npy` または `CORRECTION=by METHOD=tort_mi bash scripts/run_pac_baseline.sh pac.npy`。`none` は未補正の感度分析専用。`max-stat` は各surrogateでネットワーク全体の最大統計量を使用する。PPCでは全ノード、PACでは位相ブロックを固定し振幅チャンネルごとに独立な一様円環シフトを生成する（共同変換を復元抽出、identityも含む）。個別p値は従来の非復元シフト。max-statは共同完全帰無の下での検定であり、部分帰無での強いFWER制御には追加仮定が必要。辺ごとの生統計量の帰無分布の違いにも注意する。全方式で帰無下のシフト不変性が必要。

**出力：** EEGは `patientXX/stateYYY/trialZZ/epochs1_stride1/帯域/`（PPC既定、PAC既定は `epochs10_stride1`） 以下に入力データ、各手法の結果、ログ、全手法比較時の `comparison/comparison.csv` と `comparison.png` を保存。PACは対角も含め、未定義な検定をNaNとして区別する。実EEGの真のグラフは不明なのでF1は計算しない。Kuramoto 1試行は `seed42/` 以下に真のグラフ・MIMM結果・比較図を保存。30試行は `per_seed.csv`、`summary.csv`、`config.json` に各手法のPrecision/Recall/F1/Hamming/SpecificityとMean ± sample SD（ddof=1）、成功・失敗件数を記録。PLV/PLIは無向骨格のみ、他は有向・骨格双方を評価し、自己辺は除く。Oracle F1は疎推定の有効な正則化パス、Denseと周辺指標の重み閾値候補から計算する。AUROCとAUPRC（average precision、同値は一括処理）も各手法の保存済み重みから計算し、無向骨格では両方向の最大重みを使う。クラスが存在せず定義できない指標は集計対象外とする。反復実験では一時推定ファイルを削除し、集計を保存する。失敗試行は平均から除外されるため `n_ok` を必ず確認する。

**計算環境：** 既定はSparse MIMM・AR-TGが4 GPU、Dense MIMMがCPU、Experimental PACがcuda:0、その他ベースラインがCPU。CPUで試す場合はコマンドの前に `DEVICES=cpu PARALLEL_MODE=sequential MIMM_DENSE_DEVICE=cpu PAC_DEVICE=cpu` を付ける。19次元はswap designのメモリ消費が大きいため、必要なら `DESIGN_MODE=matrix-free` を指定する（計算時間は増える）。すべてのコマンドに `--dry-run` を付けると実行計画を確認できる。再実行時はTOMLの `output` を変更して空の出力先を使う。

### 既存データに対するPPCベースライン（9手法）

```bash
bash scripts/run_experiment.sh configs/ppc/baselines.toml --input data.npy
```

MIMMを含まない9手法を実行し、`results/ppc_baseline/` に各推定結果と比較図を保存する。入力は位相行列 `(n, p)`。BH補正、999 surrogates、Markov次数1、AR-TG重み閾値0.5、TE閾値0.01。Kuramotoの `burn_in=5000` は観測用25000ステップの前に追加するステップ数であり、`burn_in=0` で無効化できる。有限のburn-inは定常性を保証しない。旧データとは別の出力先を使う。

### 追加の感度分析・軽量実験

```bash
# 5次元、K=1/2.5/5/7.5/10、各1 seed、stride=10、2500点（探索的8手法）
bash scripts/run_experiment.sh configs/ppc/kuramoto5_coupling_sweep.toml
# 19次元、同じ条件
bash scripts/run_experiment.sh configs/ppc/kuramoto19_coupling_sweep.toml
# 19次元、K=1、30 seeds、全11手法（結合強度の影響）
bash scripts/run_experiment.sh configs/ppc/kuramoto19_weak_coupling.toml
# 19次元、K=5、30 seeds、全11手法（max-statと標準BHの比較）
bash scripts/run_experiment.sh configs/ppc/kuramoto19_max_stat.toml
# PAC 5ch、epoch 0、2500点、全9手法（帯域ペアを1つ指定）
bash scripts/run_experiment.sh configs/representative/pac_eeg_all.toml --n-epochs 1 --participant 2 --state 000 --band slow-alpha
```

弱結合・max-statは標準19次元比較と同じseed、観測数、他の設定を継承する。max-statは完全帰無下の検定であり、強いFWER制御は保証しない。5ch PACの標準10 epochは25000点になり、計算負荷が高いため、先に1 epoch設定を試すことを推奨する。異なる設定の結果を混同しないよう出力先を分ける。

## クイックスタート（CPU）

```bash
python examples/phase_chain/make_phase_chain.py --n-steps 100
DEVICES=cpu PARALLEL_MODE=sequential FEATURES=phase-difference \
  N_ALPHAS=8 ALPHA_MIN_RATIO=0.05 OUTPUT=results/chain_smoke \
  bash scripts/run_sparse.sh data.npy
bash scripts/run_experiment.sh configs/simulation/graph.toml --input results/chain_smoke
```

これは短い探索グリッドでの実行例であり、正式な実験設定ではありません。入力は `(n,p)` の NumPy `.npy` 配列（位相はラジアン）。PACの場合は `(n,2p)` の位相列・非負振幅列の順とします。新規実験では空の出力先を指定してください。

## PPC：位相間結合

```bash
FEATURES=phase-difference OUTPUT=results/ppc_mimm \
  bash scripts/run_sparse.sh data.npy
METHOD=artg_sparse OUTPUT=results/ppc_artg \
  bash scripts/run_ppc_baseline.sh data.npy
```

MIMMはGroup Lasso + PLIC、比較手法はAR-TG Dense / Sparse / Dense TE / Sparse TE、Fourier VAR、Phase Dynamics、PLV、PLI、Phase TE。位相差型で揃えるのが既定の比較方針で、full型ではMIMMに `FEATURES=torus`、AR-TGに `ARTG_FORM=full` を指定します。

## PAC：位相振幅結合

通常のMIMM PACと実験的PACは別の推定経路です。

```bash
FEATURES=phase-amplitude OUTPUT=results/pac_mimm \
  bash scripts/run_sparse.sh pac.npy
MODEL=2 DEVICE=cuda:0 OUTPUT=results/pac_model2 \
  bash scripts/run_pac_experimental.sh pac.npy
```

実験的PACは次数1・NW補正・基本波のみで、PACにPPC/AACを加える5モデルを選択できます。PACだけをGroup Lassoで選択し、PPC/AACは常時推定します。通常のMIMM PACは複数ラグ・整数倍位相にも対応します。

## 実験の実行

単体推定の入口は `scripts/run_sparse.sh`（MIMM）、`scripts/run_ppc_baseline.sh`（PPC比較手法）、`scripts/run_pac_experimental.sh`（実験的PAC）。一括実験・データ生成・評価は `scripts/run_experiment.sh` とTOMLで実行します。

```bash
# 実行計画だけ表示（データ生成・推定・ファイル書き込みなし）
bash scripts/run_experiment.sh configs/representative/kuramoto5_sparse.toml --dry-run
# 実行
bash scripts/run_experiment.sh configs/representative/kuramoto5_sparse.toml
# 入力が必要な実験
bash scripts/run_experiment.sh configs/pac/ridge_sweep.toml --input data.npy
```

| 用途 | `configs/` 以下の設定ファイル |
|---|---|
| 人工位相系列 / 蔵本モデル | `simulation/phase_chain.toml` / `simulation/kuramoto.toml` |
| PLIC Monte Carlo・漸近評価 | `simulation/plic_mc.toml` / `simulation/plic_asymptotic.toml` |
| グラフ解析・HAC比較 | `simulation/graph.toml` / `simulation/hac_comparison.toml` / `simulation/politis_comparison.toml`（`--input` 必須） |
| 代表PPC・PAC（8種類） | `representative/*.toml`（上記） |
| PPC結合強度スイープ（5次元・1 seed・8手法） | `ppc/kuramoto5_coupling_sweep.toml` |
| PPC結合強度スイープ（19次元・1 seed・8手法） | `ppc/kuramoto19_coupling_sweep.toml` |
| PPC弱結合・補正法の感度分析（19次元・30 seeds・全手法） | `ppc/kuramoto19_weak_coupling.toml` / `ppc/kuramoto19_max_stat.toml` |
| PPCベースライン（既存入力、9手法） | `ppc/baselines.toml` |
| PPC高調波 | `ppc/double-angle.toml` |
| PAC既存データのi.i.d.比較 | `pac/baselines.toml`（`--input` 必須） |
| PAC ridge感度分析 | `pac/ridge_sweep.toml`（`--input` 必須） |

標準条件は `representative/` に集約し、配布TOMLはすべて独立した設定として書き下します（`extends` は既存のユーザー設定との互換性のためランナーで引き続きサポートします）。`ppc/` と `pac/` は標準実験とは異なる感度分析・一括処理・既存入力用の設定だけを置きます。旧 `ppc/eeg.toml` と `ppc/kuramoto_accuracy.toml` は代表設定に置き換え、旧 `ppc/kuramoto.toml` は `ppc/kuramoto5_coupling_sweep.toml` と `ppc/kuramoto19_coupling_sweep.toml` に整理しました。旧 `pac/eeg.toml` と `pac/mimm_eeg.toml` は代表設定または `examples/human_eeg/make_eeg.py` で代替します。旧共通TOMLは廃止しました。実験条件はTOMLで変更し、単体推定の環境変数は従来通り指定できます。simulationの `[options]` は `CLIフラグ = [環境変数名, 既定値]` で、環境変数が優先されます。simulation / 漸近評価 / 高調波では `--` の後に追加CLI引数を指定できます。設定ファイルのパスは呼び出し元、`--input` および設定内のパスはリポジトリルート基準です。Python 3.9/3.10ではインストール時に `tomli` が追加されます。

共通MIMMの既定は4 GPU、`PARALLEL_MODE=block-warm`、81点の正則化パス、`HAC=nw`、`GROUP_MODE=edge`、`GROUP_WEIGHTS=unit`。CPUでは `DEVICES=cpu PARALLEL_MODE=sequential`、1 GPUでは `DEVICES=cuda:0 PARALLEL_MODE=sequential` を指定します。PPC比較手法はAR-TG系が既定4 GPU、その他はCPU。実験的PACは1実験1デバイスで `DEVICE` を使用します。一括実験には4 GPU固定の設定があるため、実行前に確認してください。

## ディレクトリ構成

```text
mimm/              共通モデル・推定・モデル選択
experiments/       MIMM実験・評価・可視化
benchmarks/ppc/    PPC比較手法とテスト
experimental/pac/  実験的PACモデルとテスト
examples/          人工データ生成・神経データ前処理
scripts/           MIMM・PPC/PACベースライン・実験的PAC・実験ランナー
configs/           実験条件（ppc / pac / simulation）
docs/              実行ガイド・数理的説明・旧文書
tests/             共通テスト
results/           実験結果（原則Git管理外）
```

## 詳細ドキュメント

- [共通MIMM・PLIC・HAC・グラフ解析](docs/mimm/README.md)
- [PPCベンチマーク](docs/ppc/README.md)
- [実験的PAC・5モデル・ridge感度分析・Tort MI](docs/pac/README.md)
- [ラグ別Group Lasso](docs/theory/LAG_GROUPS.md)
- [Politis HAC](docs/theory/POLITIS.md)
- [旧PPC仕様（保存用）](docs/archive/ppc-legacy.md)

## テスト

```bash
python -m pip install pytest
python -m pytest tests/ benchmarks/ppc/ experimental/pac/
```

実データを用いる実験は外部データセットが必要です。EEGのstate ID、周波数帯、前処理、正規化、GPU割り当ては個別のTOMLを確認してください。

## Dense MIMM と PAC ベースライン

`run_mimm.sh` は `ESTIMATOR=sparse`（既定）または `dense` を選択します。
既存の `run_sparse.sh` は sparse 固定の互換入口です。
Dense は単一デバイスで全係数を擬似尤度最大化（ridge は `L2`、既定 1e-5）し、
Group Lasso や PLIC 選択を行いません。PyTorch が必要です。

```bash
ESTIMATOR=dense DEVICE=cpu FEATURES=phase-difference \
  OUTPUT=results/mimm_dense bash scripts/run_mimm.sh data.npy
# 任意の閾値によるネットワーク抽出（別の空の出力先を指定）
ESTIMATOR=dense DEVICE=cpu FEATURES=phase-difference \
  OUTPUT=results/mimm_dense_threshold bash scripts/run_mimm.sh data.npy --threshold 0.5
```

Dense の `best_model.npz` には `theta`、`weights`、`weights_lag` を保存します。
`adjacency` は明示的な `--threshold` の場合のみ保存します。Sparse のパス出力や
既存の PPC 一括比較には既定では追加しません。`methods` に
`mimm_dense` / `mimm_sparse` を指定できます（従来の `mimm` は sparse の別名）。
`methods` の記載順を実行順・比較出力順として共通に使用します。
旧設定の `comparison_order` は使用されません。
Dense の二値比較には `mimm_threshold` を明示してください。反復精度評価の手法は従来通りです。

```bash
METHOD=tort_mi OUTPUT=results/pac_mi bash scripts/run_pac_baseline.sh pac.npy
METHOD=glm_cfc OUTPUT=results/pac_glm bash scripts/run_pac_baseline.sh pac.npy
```

両 PAC 手法を同じ入力で実行するには `bash scripts/run_experiment.sh configs/pac/baselines.toml --input pac.npy`。

詳細は [PAC 実験ガイド](docs/pac/README.md) を参照してください。
`run_ppc.sh` と `run_pac.sh` は従来の互換入口として残しています。
