"""Directed channel-level network summaries of a saved sparse fit (no refitting)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import networkx as nx


def make_graph(A,W,labels):
    G=nx.DiGraph(); G.add_nodes_from(labels)
    for i,j in zip(*np.nonzero(A)):
        w=float(W[i,j])
        if w<=0: raise ValueError('Selected edge has nonpositive weight')
        G.add_edge(labels[j],labels[i],weight=w,distance=1/w)
    return G


def analyze(G,seed=42):
    n=len(G); m=G.number_of_edges(); denom=n*(n-1)
    lengths=dict(nx.all_pairs_dijkstra_path_length(G,weight='distance'))
    efficiency=sum(1/v for u,ds in lengths.items() for t,v in ds.items() if t!=u)/denom if denom else 0.
    clustering=nx.clustering(G,weight='weight')
    reciprocal=sum(1 for u,v in G.edges if G.has_edge(v,u))
    total=sum(d['weight'] for _,_,d in G.edges(data=True))
    weighted_recip=sum(min(d['weight'],G[v][u]['weight']) for u,v,d in G.edges(data=True) if G.has_edge(v,u))
    communities=nx.community.louvain_communities(G,weight='weight',seed=seed) if m else [{u} for u in G]
    mod=nx.community.modularity(G,communities,weight='weight') if m else None
    membership={u:i for i,c in enumerate(communities) for u in c}
    btw=nx.betweenness_centrality(G,weight='distance'); close_in=nx.closeness_centrality(G,distance='distance'); close_out=nx.closeness_centrality(G.reverse(copy=False),distance='distance'); pr=nx.pagerank(G,weight='weight',max_iter=1000)
    global_row=dict(n_nodes=n,n_edges=m,density=m/denom if denom else 0.,total_strength=total,mean_edge_strength=total/m if m else None,reciprocity=reciprocal/m if m else None,weighted_reciprocity=weighted_recip/total if total else None,mean_directed_clustering=float(np.mean(list(clustering.values()))),global_efficiency=efficiency,strong_components=nx.number_strongly_connected_components(G),weak_components=nx.number_weakly_connected_components(G),modularity=mod,n_communities=len(communities))
    nodes=[dict(node=u,in_degree=G.in_degree(u),out_degree=G.out_degree(u),in_strength=G.in_degree(u,weight='weight'),out_strength=G.out_degree(u,weight='weight'),clustering=clustering[u],betweenness=btw[u],closeness_in=close_in[u],closeness_out=close_out[u],pagerank=pr[u],community=membership[u]) for u in G]
    return global_row,nodes


def write_csv(path,rows,fields=None):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)


def run(root,output=None,include_refit=False,seed=42,figures=True):
    root=Path(root)
    if not (root/'best_model.npz').is_file() and (root/'fit'/'best_model.npz').is_file(): root=root/'fit'
    out=Path(output) if output else root/'graph'
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Use empty graph output: {out}')
    with np.load(root/'best_model.npz',allow_pickle=False) as f:
        A=f['adjacency']; W=f['weights']; Wr=f['weights_refit']
        mode=str(f['group_mode'].item()) if 'group_mode' in f else 'edge'
        lag_data=None
        if 'theta' in f and 'theta_refit' in f:
            L=np.linalg.norm(f['theta'],axis=-1); Lr=np.linalg.norm(f['theta_refit'],axis=-1)
            S=f['adjacency_lag'] if 'adjacency_lag' in f else np.broadcast_to(A,L.shape)
            if S.shape!=L.shape or Lr.shape!=L.shape or not np.array_equal(S.any(axis=0),A.astype(bool)):
                raise ValueError('Inconsistent lag support/weights')
            lag_data=(S,L,Lr)
    if A.ndim!=2 or A.shape[0]!=A.shape[1] or not len(A) or not np.isin(A,[0,1]).all(): raise ValueError('Invalid binary adjacency')
    for w in (W,Wr):
        if w.shape!=A.shape or not np.isfinite(w).all() or np.any(w<0): raise ValueError('Invalid weight matrix')
    meta=json.loads((root/'data_info.json').read_text()) if (root/'data_info.json').is_file() else {}
    config=json.loads((root/'config.json').read_text()) if (root/'config.json').is_file() else {}
    labels=list(map(str,meta.get('channel_names',range(len(A)))))
    if len(labels)!=len(A) or len(set(labels))!=len(A): raise ValueError('Channel labels do not match adjacency')
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'binary_adjacency.npy',A); np.save(out/'lasso_weights.npy',W); np.save(out/'refit_weights.npy',Wr)
    write_csv(out/'diagonal.csv',[dict(node=u,selected=int(A[i,i]),lasso=float(W[i,i]),refit=float(Wr[i,i])) for i,u in enumerate(labels)])
    if lag_data is not None:
        S,L,Lr=lag_data
        write_csv(out/'lagwise_weights.csv',[
            dict(lag=l+1,source=labels[j],target=labels[i],included=int(S[l,i,j]),
                 lasso=float(L[l,i,j]),refit=float(Lr[l,i,j]))
            for l in range(len(S)) for i in range(len(A)) for j in range(len(A))])
    support=A.astype(bool).copy(); np.fill_diagonal(support,False)
    global_rows=[]; node_rows=[]; edge_rows=[]; graphs={}
    for name,w in [('binary',A),('lasso',W)]+([('refit',Wr)] if include_refit else []):
        # Refit coefficients can be zero on selected groups; omit zero-strength edges.
        G=make_graph(support & (w>0),w,labels); graphs[name]=G
        summary,nodes=analyze(G,seed); global_rows.append(dict(graph=name,**summary)); node_rows.extend(dict(graph=name,**r) for r in nodes)
        edge_rows.extend(dict(graph=name,source=u,target=v,**d) for u,v,d in G.edges(data=True))
        nx.write_graphml(G,out/f'{name}_graph.graphml')
    write_csv(out/'global_metrics.csv',global_rows); write_csv(out/'node_metrics.csv',node_rows); write_csv(out/'edge_metrics.csv',edge_rows,['graph','source','target','weight','distance']); write_csv(out/'communities.csv',[{k:r[k] for k in ('graph','node','community')} for r in node_rows])
    (out/'graph_metadata.json').write_text(json.dumps(dict(source=str(root.resolve()),features=config.get('features'),matrix_orientation='target,source',group_mode=mode,lag_support='included free coefficient blocks; edge mode does not select individual lags',self_edges='excluded from network metrics, retained in matrices and diagonal.csv',pac='channel projection; paths are not physical phase-to-amplitude chains',distance='1/weight',efficiency='ordered pairs; unreachable contributes zero',clustering='NetworkX directed weighted clustering; weights normalized by maximum',reciprocity='reciprocal directed edges / edges; weighted sum of pairwise minima / total weight',community='directed Louvain',seed=seed,networkx=nx.__version__,channel_names=labels),indent=2))
    if (root/'true_graph.npy').is_file():
        from .kuramoto_sparse import evaluate
        truth=np.load(root/'true_graph.npy',allow_pickle=False)
        if truth.shape!=A.shape: raise ValueError('Truth shape mismatch')
        (out/'recovery.json').write_text(json.dumps(evaluate(truth,A),indent=2))
    if figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        pos=nx.circular_layout(graphs['binary'])
        for name,G in graphs.items():
            fig,ax=plt.subplots(figsize=(7,7)); weights=[d['weight'] for _,_,d in G.edges(data=True)]; mx=max(weights,default=1)
            nx.draw_networkx(G,pos,ax=ax,node_size=500,font_size=8,width=[.5+3*w/mx for w in weights],arrows=True,connectionstyle='arc3,rad=0.12'); ax.set_title(f'{name} directed graph (off-diagonal)'); ax.axis('off'); fig.tight_layout(); fig.savefig(out/f'{name}_graph.png',dpi=150); plt.close(fig)
        fig,axs=plt.subplots(1,len(graphs),figsize=(5*len(graphs),4),squeeze=False)
        for ax,(name,G) in zip(axs[0],graphs.items()):
            m=nx.to_numpy_array(G,nodelist=labels,weight='weight').T; im=ax.imshow(m); ax.set(title=name,xlabel='Source',ylabel='Target'); fig.colorbar(im,ax=ax)
        fig.tight_layout(); fig.savefig(out/'network_metrics.png',dpi=150); plt.close(fig)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('result',type=Path,nargs='?',default=Path('results/sparse')); p.add_argument('--output',type=Path); p.add_argument('--include-refit',action='store_true'); p.add_argument('--seed',type=int,default=42); p.add_argument('--no-figures',action='store_true'); a=p.parse_args(); print(run(a.result,a.output,a.include_refit,a.seed,not a.no_figures))
if __name__=='__main__': main()
