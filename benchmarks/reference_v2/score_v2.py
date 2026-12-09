#!/usr/bin/env python
"""score_v2.py - interface types of the expanded crystal benchmark, labelled biological/lattice.

Same grouping and labelling as score.py (avidity crystal benchmark): two chain pairs of a cluster are one
TYPE when they join the same pair of asymmetric-unit chains by the same relative transform (reference
atoms within 1.5 A); only types with a copy touching the central asymmetric unit are kept; a type's truth
is the majority label of its central copies (author-defined assembly, from build_clusters.py).
Differences from score.py: class comes from selection.csv (monomer / homo / hetero), not a fixed list;
each type also keeps one central representative copy (rep_c1, rep_c2) for the shape-complementarity job.

usage: python score_v2.py BENCH_DIR     writes BENCH_DIR/types_v2.csv
"""
import os, sys, json, glob
import numpy as np, pandas as pd, gemmi

B = sys.argv[1]


def ca_coords(ch):
    return np.array([r['CA'][0].pos.tolist() for r in ch if r.find_atom('CA', '*')])


def kabsch_T(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0); H = (P - Pc).T @ (Q - Qc); U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = Qc - R @ Pc; return T


def apply(T, X): return X @ T[:3, :3].T + T[:3, 3]


def crystal(pid, man, truth, cls):
    st = gemmi.read_structure(f'{B}/clusters/{pid}/{pid}_cluster.cif')
    ca = {ch.name: ca_coords(ch) for ch in st[0]}
    central_of = {v['asu']: k for k, v in man['chains'].items() if v['op'].startswith('x,y,z+(0, 0, 0)')}
    M = {c: kabsch_T(ca[central_of[v['asu']]], ca[c]) for c, v in man['chains'].items()}
    ref = {}
    for a, k in central_of.items():
        X = ca[k]; ref[a] = X[[0, len(X) // 2, -1]]
    reps = []

    def key(p, q):
        a, b = man['chains'][p]['asu'], man['chains'][q]['asu']
        cands = [(a, b, apply(np.linalg.inv(M[p]) @ M[q], ref[b])), (b, a, apply(np.linalg.inv(M[q]) @ M[p], ref[a]))]
        for i, (ra, rb, P) in enumerate(reps):
            for (x, y, Q) in cands:
                if (x, y) == (ra, rb) and np.sqrt(((P - Q) ** 2).sum(1).mean()) < 1.5:
                    return i
        reps.append(cands[0]); return len(reps) - 1

    S = pd.read_csv(f'{B}/runs/{pid}/interfaces_summary.csv')
    ss = {}
    lk = f'{B}/runs/{pid}/interface_links.csv'
    if os.path.exists(lk):
        L = pd.read_csv(lk)
        if len(L) and 'kind' in L:
            for r in L.itertuples():
                if str(r.kind) == 'disulfide' and bool(getattr(r, 'bonded', True)):
                    ss[frozenset((r.c1, r.c2))] = ss.get(frozenset((r.c1, r.c2)), 0) + 1
    T = truth[truth.pdb == pid]; tl = {frozenset((r.c1, r.c2)): r.truth for r in T.itertuples()}
    central = set(central_of.values())
    rows = []
    for r in S.itertuples():
        rows.append(dict(pdb=pid, c1=r.c1, c2=r.c2, type=key(r.c1, r.c2), central=bool({r.c1, r.c2} & central),
                         truth=tl.get(frozenset((r.c1, r.c2)), 'lattice'), area=r.area, gain=-r.dg_solv,
                         n_hbond=r.n_hbond, n_salt=r.n_saltbridge, n_ss=ss.get(frozenset((r.c1, r.c2)), 0)))
    I = pd.DataFrame(rows)
    I = I[I.type.isin(I[I.central].type.unique())]
    C = I[I.central].sort_values('area', ascending=False)
    G = C.groupby('type').agg(pdb=('pdb', 'first'), rep_c1=('c1', 'first'), rep_c2=('c2', 'first'),
                              truth=('truth', lambda s: s.mode().iloc[0]), label_agree=('truth', lambda s: s.nunique() == 1),
                              copies=('c1', 'size'), area=('area', 'mean'), gain=('gain', 'mean'),
                              n_hbond=('n_hbond', 'mean'), n_salt=('n_salt', 'mean'), n_ss=('n_ss', 'mean')).reset_index()
    G['bonds'] = G.n_hbond + G.n_salt + G.n_ss
    G['bond_density'] = 1000 * (G.n_hbond + G.n_salt) / G.area
    G['cls'] = cls
    return G


if __name__ == '__main__':
    sel = pd.read_csv(f'{B}/selection.csv', keep_default_na=False).set_index('pdb')
    out, miss = [], []
    for f in sorted(glob.glob(f'{B}/clusters/*/cluster_manifest.json')):
        man = json.load(open(f))[0]; pid = man['pdb']
        if not os.path.exists(f'{B}/runs/{pid}/interfaces_summary.csv'):
            miss.append(pid); continue
        truth = pd.read_csv(os.path.join(os.path.dirname(f), 'truth_pairs.csv'))
        out.append(crystal(pid, man, truth, sel.loc[pid, 'cls']))
    G = pd.concat(out, ignore_index=True); G.to_csv(f'{B}/types_v2.csv', index=False)
    print(f'{len(G)} interface types in {G.pdb.nunique()} crystals: {(G.truth == "biological").sum()} biological, '
          f'{(G.truth == "lattice").sum()} lattice; label disagreement within a type: {(~G.label_agree).sum()}; '
          f'not yet run: {len(miss)}')
