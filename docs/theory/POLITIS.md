# Politis (2011) に基づく長期分散推定

Reference: D. N. Politis (2011), Higher-order accurate, positive semidefinite estimation of large-sample covariance and spectral density matrices, Econometric Theory 27, 703–744. https://doi.org/10.1017/S0266466610000484

確認した著者公開改訂稿（2009年）：https://escholarship.org/uc/item/66w826hz （Section 6 empirical rule, Section 4 eq. (22)）。

- 経験的endpoint scoreを標本平均で中心化し、自己共分散の分母はNとする。これまでのNWと共通。
- 台形カーネルの平坦部分 c=0.5、実効幅の許容差 epsilon=0.01、c_eff=0.505。C0=2、K=ceil(max(5,sqrt(log10(N))))。
- 各方向の相関で、lag 0から探索し、K+1個の連続した相関の絶対値が 2 sqrt(log10(N)/N) 未満となる最初のlag mを取得。公開改訂稿の記載通り、最初の小さいlagを使用し、m-1には置換しない。両方向のmの最大値から対称な行列 S=max(ceil(max(m_ab,m_ba)/0.505),1) を作る。Sはカーネルの尺度で、旧固定qでは S=q+1 に対応する。
- 成分ごとに w=clip(2(1-h/S_ab),0,1) で重み付けし、lag 0と正負ラグの和を4倍。固有値の負部分を0に置換する。
- 有限標本の例外処理：短系列は連続数をNに制限。探索失敗の成分は m=N-1 とし S<=N に制限。分散0の成分はS=1。探索失敗回数・PSD補正はMCで保存する。これらは数値実装上の選択である。
- バンド幅の選択にMC-CVや真のパラメータは使わない。経験的endpoint scoreへの適用の一致性は別途検証が必要。成分別帯域幅選択は一般の線形座標変換に対して不変ではない（著者稿 Remark 6.1）。
- `bias_politis` は (K_d/N_d) tr[(J+ridge I)^(-1) I_POLITIS]、`plic_politis` は -2 loglik + 2 bias_politis。NW、IID、Ridge、最適化は従来通り。`bandwidth` は従来NWのq、`politis_bandwidth` はSの行列。`politis_bandwidth_mean` は行列成分の平均（MC summaryではさらに試行平均）。
- `politis_comparison.csv` のRMSEはMC-CV平均を固定基準としたプラグイン量、差の区間は近似MCSE。旧版チェックポイントの再開は不可。保存済みfull統計量の再解析は可能。
