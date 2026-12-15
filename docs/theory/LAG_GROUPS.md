# v1.1：ラグ別Group Lassoと可視化

従来の実行方法はそのまま利用できます。`GROUP_MODE=edge`（既定値）は、全ラグをノード対ごとに一括選択します。`GROUP_MODE=edge-lag` は各ラグ・ノード対を別グループとして選択します。

```bash
pip install -e .

# 従来方式
FEATURES=phase-amplitude ORDER=3 GROUP_MODE=edge \
OUTPUT=results/pac_edge_d3 bash scripts/run_sparse.sh data.npy

# ラグ別方式
FEATURES=phase-amplitude ORDER=3 GROUP_MODE=edge-lag \
OUTPUT=results/pac_edge_lag_d3 bash scripts/run_sparse.sh data.npy
```

グループ重みは `GROUP_WEIGHTS=unit`（既定値）または `GROUP_WEIGHTS=sqrt-size`。直接CLIでは `--group-mode edge-lag --weights sqrt-size` を指定します。Python APIのグループ生成関数（`var_groups`, `torus_groups`, `phase_difference_groups`, `phase_amplitude_groups`）は `mode='edge-lag'` を受け付けます。従来からの `mode='lag'`（ラグ全体を1グループとする）とは異なります。Python APIの `weights=None` は従来どおり平方根サイズ重みです。

## 保存結果

- `figures/network.png`: ラグ集約隣接行列・GL重み・Refit重み。
- `figures/network_lagwise.png`: ラグ別のsupport・GL重み・Refit重み。各列で全ラグ共通のカラースケール。
- `figures/lag_strength.png`: ラグ別の重み行列のFrobeniusノルム。
- `figures/plic_path.png`: `edge` ではノード対数、`edge-lag` ではラグ付きノード対数でモデルサイズを表示。PACの右列はパラメータ数。
- `path.csv`: `n_edges` と `n_cross_channel_edges` は集約ノード対数、`n_lag_edges` と `n_cross_channel_lag_edges` は自由なラグブロック数、`n_active_groups` は選択グループ数。`edge` モードでは選択されたノード対の全ラグが自由になるため、ラグブロック数は個別に非ゼロと判定された辺数ではありません。
- `best_model.npz`: 従来の `adjacency`, `weights`, `weights_refit` に加え、`adjacency_lag`, `weights_lag`, `weights_refit_lag`（lag, target, source）と `group_mode` を保存。`adjacency_lag` は自由な係数ブロックのsupport。集約隣接行列はラグ方向のOR、集約重みはラグ方向のL2ノルム。
- `graph/lagwise_weights.csv`: 全ラグ・ノード対のsupport、GL重み、Refit重み（対角を含む）。従来のグラフ指標は集約ノード対グラフで計算し、対角を除外。

```bash
# 保存済みstandard/fullの結果から再描画（v1.0の結果も可）
python -m experiments.replot_sparse results/pac_edge_d3

# グラフ解析（既存graphディレクトリがある場合は新しい出力先を指定）
bash scripts/run_experiment.sh configs/simulation/graph.toml --input results/pac_edge_lag_d3 -- --include-refit
```

既存のv1.0チェックポイントの再開ではなく、新しい出力先を利用してください。データ前処理、PLICの計算式、最適化の既定値は変更していません。
