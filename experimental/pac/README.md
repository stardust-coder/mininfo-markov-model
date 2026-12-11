# PAC実験（d=1）

既存の `mimm/` は変更しない。入力は位相 p 列、振幅 p 列の順の既存 data.npy。

```bash
MODEL=2 DEVICE=cuda:0 OUTPUT=results/pac_experimental/model2/000 bash experimental/pac/run_pac.sh data/eeg_pac/patient02/trial00/000/data.npy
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
DEVICES='cuda:0 cuda:1 cuda:2 cuda:3' OUTPUT=results/pac_ridge_sweep bash experimental/pac/run_ridge_sweep.sh data.npy
python -m experimental.pac.information results/pac_ridge_sweep/ridge=1e-5 --device cuda:0
```

各ridgeで選択と情報量診断を実行。診断はPACなし、全65係数、選択supportの各推定値で全65方向のJとNW共分散を計算する。全係数のRefitは診断専用で候補パスには追加しない。selectedの全方向分散は探索的曲率診断であり選択後の標準誤差ではない。baselineもPACを0に固定した評価点である。rank不足の逆行列はNaNとし、収束失敗は明示する。MLE Fisher informationではない。出力先は新規ディレクトリを使用する。
