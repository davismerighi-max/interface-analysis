#!/usr/bin/env python
"""build_clusters.py - crystal-lattice clusters with biological/lattice truth labels.

For each PDB entry: the asymmetric unit (polymer chains, heavy atoms, first altloc) plus every
symmetry image chain (all space-group operators x lattice translations -2..2) with a heavy atom
within CUT of the central asymmetric unit, written as one mmCIF with unique chain IDs.
A chain pair is BIOLOGICAL when its relative placement reproduces a chain pair of any PDB-defined
AUTHOR-defined assembly (pdbx_struct_assembly; software-defined ones only if no author assembly exists; relative transform matched on 3 reference atoms within 2 A),
otherwise LATTICE.  usage: build_clusters.py PDB_DIR OUT_DIR ID [ID ...]
"""
import sys, os, json, itertools, string
import numpy as np, gemmi
from scipy.spatial import cKDTree
CUT = 4.5
def tf4(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M
def gtf(T):  # gemmi.Transform -> 4x4
    return tf4(np.array(T.mat.tolist()), np.array(T.vec.tolist()))
def apply(M, X): return X @ M[:3, :3].T + M[:3, 3]
def names_gen():
    for c in string.ascii_uppercase + string.ascii_lowercase + string.digits: yield c
    for a in string.ascii_uppercase:
        for b in string.ascii_uppercase + string.digits: yield a + b
    for a in string.ascii_uppercase:
        for b in string.ascii_uppercase:
            for c in string.digits: yield a + b + c
def build(pid, pdb_dir, out_dir):
    st = gemmi.read_structure(os.path.join(pdb_dir, f'{pid}.cif'))
    st.setup_entities(); st.remove_alternative_conformations(); st.remove_hydrogens()
    st.remove_ligands_and_waters(); st.remove_empty_chains()
    m = st[0]
    chains = {ch.name: ch for ch in m if len(ch) > 0 and ch.get_polymer().check_polymer_type() in
              (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD)}
    X = {c: np.array([a.pos.tolist() for r in ch for a in r]) for c, ch in chains.items()}
    ref = {}   # 3 reference atoms per chain for transform matching
    for c, ch in chains.items():
        ca = [r['CA'][0].pos.tolist() for r in ch if r.find_atom('CA', '*')]
        ref[c] = np.array([ca[0], ca[len(ca) // 2], ca[-1]])
    cen = {c: X[c].mean(0) for c in chains}; rad = {c: np.linalg.norm(X[c] - cen[c], axis=1).max() for c in chains}
    allX = np.vstack(list(X.values())); tree = cKDTree(allX); Ccen = allX.mean(0); Crad = np.linalg.norm(allX - Ccen, axis=1).max()
    cell = st.cell; F = np.array(cell.frac.mat.tolist()); O = np.array(cell.orth.mat.tolist())
    sg = st.find_spacegroup()
    images = []   # (asu_chain, op_label, M)
    for k, op in enumerate(sg.operations()):
        S = np.array(op.float_seitz()); Rf, tf = S[:3, :3], S[:3, 3]
        for t in itertools.product(range(-2, 3), repeat=3):
            if k == 0 and t == (0, 0, 0): continue
            M = tf4(O @ Rf @ F, O @ (tf + np.array(t)))
            for c in chains:
                cc = apply(M, cen[c][None])[0]
                if np.linalg.norm(cc - Ccen) > Crad + rad[c] + CUT: continue
                Y = apply(M, X[c])
                if tree.query(Y, k=1, distance_upper_bound=CUT)[0].min() < CUT:
                    images.append((c, f'{op.triplet()}+{t}', M))
    # assemble cluster
    gen = names_gen(); members = []   # (new_name, asu_chain, op_label, M)
    for c in chains: members.append((next(gen), c, 'x,y,z+(0, 0, 0)', np.eye(4)))
    for c, lab, M in images: members.append((next(gen), c, lab, M))
    ns = gemmi.Structure(); ns.name = pid + '_cluster'; nm = gemmi.Model('1')
    for new, c, lab, M in members:
        ch = chains[c].clone(); ch.name = new
        for r in ch:
            for a in r:
                p = apply(M, np.array([a.pos.tolist()]))[0]; a.pos = gemmi.Position(*p)
        nm.add_chain(ch)
    ns.add_model(nm); ns.setup_entities()
    ns.make_mmcif_document().write_file(os.path.join(out_dir, f'{pid}_cluster.cif'))
    # assemblies
    asm = []
    for A in st.assemblies:
        G = []
        for g in A.generators:
            cl = list(g.chains) or []
            if not cl:   # subchain names -> auth chains
                sub = set(g.subchains); cl = sorted({ch.name for ch in m if any(r.subchain in sub for r in ch)})
            for oper in g.operators:
                for c in cl:
                    if c in chains: G.append((c, gtf(oper.transform)))
        kind = 'author' if A.author_determined else ('software' if A.software_determined else 'unknown')
        asm.append(dict(name=A.name, kind=kind, details=A.oligomeric_details, G=G))
    if any(A['kind'] == 'author' for A in asm):          # author-defined only; software (PISA) assemblies
        asm_used = [A for A in asm if A['kind'] == 'author']   # are used only when no author assembly exists
    else:
        asm_used = asm
    def is_bio(a, Ma, b, Mb):
        Trel = np.linalg.inv(Ma) @ Mb; P = apply(Trel, ref[b])
        for A in asm_used:
            for (ca, Ta) in A['G']:
                if ca != a: continue
                Tai = np.linalg.inv(Ta)
                for (cb, Tb) in A['G']:
                    if cb != b or (cb == ca and np.allclose(Tb, Ta)): continue
                    Q = apply(Tai @ Tb, ref[b])
                    if np.sqrt(((P - Q) ** 2).sum(1).mean()) < 2.0: return A['name']
        return ''
    # contacting pairs in the cluster (any heavy atom < 5 A), labelled
    MX = {new: apply(M, X[c]) for new, c, lab, M in members}
    trees = {k: cKDTree(v) for k, v in MX.items()}
    cen2 = {k: v.mean(0) for k, v in MX.items()}; rad2 = {k: np.linalg.norm(v - cen2[k], axis=1).max() for k, v in MX.items()}
    info = {new: (c, lab, M) for new, c, lab, M in members}
    central = {new for new, c, lab, M in members if lab.startswith('x,y,z+(0, 0, 0)')}
    pairs = []
    keys = list(MX)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            p, q = keys[i], keys[j]
            if np.linalg.norm(cen2[p] - cen2[q]) > rad2[p] + rad2[q] + 5: continue
            d = trees[p].query(MX[q], k=1, distance_upper_bound=5.0)[0]
            nat = int((d < 5.0).sum())
            if nat == 0: continue
            a, _, Ma = info[p]; b, _, Mb = info[q]
            pairs.append(dict(pdb=pid, c1=p, c2=q, asu1=a, asu2=b, op1=info[p][1], op2=info[q][1],
                              n_atoms_lt5=nat, involves_central=bool({p, q} & central),
                              truth='biological' if is_bio(a, Ma, b, Mb) else 'lattice', assembly=is_bio(a, Ma, b, Mb)))
    man = dict(pdb=pid, spacegroup=st.spacegroup_hm, n_asu_chains=len(chains),
               n_images=len(images), n_chains=len(members), n_residues=int(sum(len(chains[c]) for _, c, _, _ in members)),
               chains={new: dict(asu=c, op=lab) for new, c, lab, M in members},
               entities={c: (st.get_entity_of(chains[c].get_polymer()).name if st.get_entity_of(chains[c].get_polymer()) else '') for c in chains},
               assemblies=[dict(name=A['name'], kind=A['kind'], details=A['details'], n_chains=len(A['G']), used=A in asm_used) for A in asm])
    return man, pairs
if __name__ == '__main__':
    pdb_dir, out_dir = sys.argv[1:3]; os.makedirs(out_dir, exist_ok=True)
    import csv
    allp = []; mans = []
    for pid in sys.argv[3:]:
        man, pairs = build(pid, pdb_dir, out_dir); mans.append(man); allp += pairs
        nb = sum(p['truth'] == 'biological' for p in pairs)
        print(f"{pid}: {man['n_asu_chains']} ASU chains + {man['n_images']} images = {man['n_chains']} chains, {man['n_residues']} res; "
              f"{len(pairs)} contacting pairs ({nb} biological); assemblies {[(a['name'], a['kind'], a['details']) for a in man['assemblies']]}", flush=True)
    json.dump(mans, open(os.path.join(out_dir, 'cluster_manifest.json'), 'w'), indent=1)
    with open(os.path.join(out_dir, 'truth_pairs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allp[0])); w.writeheader(); w.writerows(allp)
