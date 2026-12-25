# PAC実験（d=1）

既存の `mimm/` は変更しない。入力は位相 p 列、振幅 p 列の順の既存 data.npy。

```bash
MODEL=2 DEVICE=cuda:0 OUTPUT=results/pac_experimental/model2/000 bash scripts/run_pac_experimental.sh data/eeg_pac/patient02/epoch00/epochs1/000/data.npy
```

MODEL=1: PACのみ、MODEL=2: PAC + 対角PPC/AAC、MODEL=3: PAC + 全PPC/AAC、MODEL=4: PAC + 対角PPC、MODEL=5: PAC + 対角AAC。
PPCは位相差cos/sin、AACは振幅積。PACのみGroup Lasso（重み1）、PPC/AACは重み0、全係数に同じridgeを適用。
係数の順序は PAC(2p²), PPC(2p または2p²), AAC(p またはp²)。存在しないブロックは省略。PACの順序は target, source, cos/sin。
出力の `theta` と `theta_refit` はPACのみ、`theta_full` と `theta_refit_full` は全係数。
`path.npz` のパスは全係数。`plic_statistics/` の columns は全係数のインデックス。
`n_edges` は対角PACを含む。PLICは常時推定する係数も含むNW補正。
既存のgraph_analysisに渡す行列はPACだけ（行=振幅target、列=位相source）。

初版は1実験1デバイス、d=1、NW、基本波PACのみ。複数GPUは独立した実験を別々のDEVICEで起動する。
既存のパス並列化、resume、refinementは未対応。出力先は空のディレクトリを指定する。
`path.csv` は候補ごとに更新される。失敗候補は選択対象から除外する。全候補成功かは summary.json の n_ok と n_candidates で確認。

設定: MODEL, DEVICE, OUTPUT, N_ALPHAS, ALPHA_MIN_RATIO, RELATIVE_TOL, TOL, DESIGN_MODE, CHUNK_SIZE, PATH_SOLVER。
追加のCLI設定は `python -m experimental.pac.run --help`。

```bash
python -m pytest experimental/pac/test_design.py
```

既存の出力を再描画（再推定不要）:

```bash
python -m experimental.pac.reporting results/pac_experimental/model2/000
```

### Model 2: ridge感度分析・情報量診断

```bash
DEVICES='cuda:0 cuda:1 cuda:2 cuda:3' OUTPUT=results/pac_ridge_sweep bash scripts/run_experiment.sh configs/pac/ridge_sweep.toml --input data.npy
python -m experimental.pac.information results/pac_ridge_sweep/ridge=1e-5 --device cuda:0
```

各ridgeで選択と情報量診断を実行。診断はPACなし、全65係数、選択supportの各推定値で全65方向のJとNW共分散を計算する。全係数のRefitは診断専用で候補パスには追加しない。selectedの全方向分散は探索的曲率診断であり選択後の標準誤差ではない。baselineもPACを0に固定した評価点である。rank不足の逆行列はNaNとし、収束失敗は明示する。MLE Fisher informationではない。出力先は新規ディレクトリを使用する。

## 同時刻 Tort modulation index

図の保存を有効にした experimental PAC の実行（シェルの既定）では、同時刻の位相・振幅に対する Tort MI も計算する。既定18ビン、全非ゼロ循環シフトによる片側順位検定と全 p² ペアの Holm 補正（0.05）。位相ビンに欠測がある場合や振幅が全て0の場合は未定義となる。循環シフト不変性を帰無仮説下で仮定する。ラグ付き MIMM の PAC 推定とは異なる比較指標である。

## EEG 一括実験

```bash
bash scripts/run_experiment.sh configs/representative/pac_eeg_sparse.toml --participant 2 --state 000 --band slow-alpha
bash scripts/run_experiment.sh configs/representative/pac_eeg_all.toml --participant 2 --state 000 --band all
bash scripts/run_experiment.sh configs/representative/pac_eeg_all.toml --n-epochs 1 --participant 2 --state 000 --band slow-alpha
```

標準の5ch PACは全epochを独立にHilbert変換して独立系列として保持、stride=1、端点除外0秒、固定スケーリング。`--n-epochs 1 --start-epoch 0` で同じ全9手法をepoch 0のみ（2500点）で比較できる。既存データのみを生成する場合は `examples/human_eeg/make_eeg.py` を利用する。詳細はルートREADMEを参照。

## i.i.d.（lag 0）PAC ベースライン

`benchmarks.pac.run` / `scripts/run_pac_baseline.sh` は、入力 `(n, 2p)` の
位相（radian）・振幅ブロックに対する周辺結合を推定します。
行は振幅 target、列は位相 source。対角も含む全 p² 組が検定対象です。

- `METHOD=tort_mi`: Tort MI（既定18ビン）。既存FFT実装を再利用。
- `METHOD=glm_cfc`: Kramer & Eden (2013), doi:10.1016/j.jneumeth.2013.08.006。
  Gamma log-link、周期的 cardinal cubic spline（tension 0.5、既定10 knots）、
  定数モデル（平均振幅）に対する100位相点上の最大絶対相対変化 r。
  r は百分率ではなく比率。knots は固定で、原論文の AIC 探索・信頼区間は未実装。
  振幅は厳密に正である必要があります。自動クリップはしません。

```bash
METHOD=glm_cfc KNOTS=10 N_SURROGATES=999 SEED=0 SIGNIFICANCE=0.05 \
  OUTPUT=results/pac_glm bash scripts/run_pac_baseline.sh pac.npy
METHOD=tort_mi BINS=18 OUTPUT=results/pac_mi bash scripts/run_pac_baseline.sh pac.npy
```

PPC と同様に非ゼロ円環シフトを非復元抽出し（要求数が n-1 以上なら全シフト）、
振幅をシフトして統計量を再計算します。上側順位 p=(1+超過数)/(1+シフト数)
（同値を含む）を使い、全 p² 組に BH FDR 補正（既定）。未定義のペアは NaN。
円環シフトの帰無分布の妥当性には相対シフト不変性が必要です。
時系列依存を直接モデル化せず、因果方向や条件付き結合を推定するものではありません。
`best_model.npz` に `weights`, `adjacency`, `pvalues`, `pvalues_adjusted`、
`config.json`, `summary.json` と既定で `figures/network.png` を保存します。
空の出力ディレクトリを指定してください。`SAVE_FIGURES=0` で図を省略できます。
既存 experimental PAC の MI 図（全シフト）と一括実験の条件は変更していません。

両手法を一括実行する場合: `bash scripts/run_experiment.sh configs/pac/baselines.toml --input pac.npy`。

`CORRECTION=bh`（既定）、`by`、`holm`、`max-stat`、`none` を指定可能。TOMLでは `[surrogate]` の `correction` を指定する。Experimental PACに付随する旧Tort MI図は従来のHolmを維持する。max-statの仮定はルートREADME参照。
