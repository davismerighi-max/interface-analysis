"""Shape-complementarity calibration benchmark for InterACCT.

Computes buried area (Shrake-Rupley, 1.4 A probe, 100 points, half the total buried) and
Sc / gap index (interface_shape.sc_and_gap, 0.5 A grid, heavy atoms, the radii of step 01)
for 31 interfaces of known biology and the 20 unique lattice contacts of 7 monomeric crystals.
The class edges of fig_packing (tight >= 0.60, typical complex 0.50-0.60, loose < 0.50)
were set from this table (sc_calibration.csv).

usage:  python sc_benchmark.py            # all entries (~11 min on 16 cores)
        python sc_benchmark.py 2PTC 1UBQ  # a subset
Structures are downloaded from RCSB into ./pdb on first use.
"""

import sys, os, json, itertools, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
PDB_DIR = os.path.join(HERE, 'pdb')
if not os.path.isdir(PDB_DIR):
    os.makedirs(PDB_DIR)
import interface_shape as ish
from Bio.PDB import MMCIFParser
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model as BModel
from Bio.PDB.Chain import Chain
from Bio.PDB.SASA import ShrakeRupley
import gemmi

WATERS = {'HOH','WAT','DOD','H2O','TIP','SOL'}
RAD = {'C':1.70,'N':1.55,'O':1.52,'S':1.80,'P':1.80,'SE':1.90,'F':1.47}
sr = ShrakeRupley(probe_radius=1.40, n_points=100)

def clean(model):
    for ch in model:
        for r in list(ch):
            nm = r.get_resname().strip().upper()
            if r.id[0] != ' ':
                heavy = [a for a in r if a.element != 'H']
                if nm in WATERS or len(heavy) < 5:
                    ch.detach_child(r.id); continue
            for a in list(r):
                if a.is_disordered():
                    keep = a.selected_child; r.detach_child(a.get_id())
                    keep.disordered_flag = 0; keep.altloc = ' '; keep.parent = None
                    r.add(keep)
            r.disordered = 0
            for a in [a for a in r if a.element in ('H','D')]:
                r.detach_child(a.get_id())
    return model

def group_struct(chains, sid='s'):
    s = Structure(sid); m = BModel(0); s.add(m)
    for i, c in enumerate(chains):
        cc = c.copy(); cc.id = f'{c.id}_{i}' if False else cc.id
        try: m.add(cc)
        except Exception:
            cc.id = cc.id + str(i); m.add(cc)
    return s

def sasa(chains):
    s = group_struct(chains); sr.compute(s, level='S'); return s.sasa

def xyzr(chains):
    xs, rs = [], []
    for c in chains:
        for a in c.get_atoms():
            xs.append(a.coord); rs.append(RAD.get((a.element or a.get_id()[0]).upper(), 1.80))
    return np.array(xs, float), np.array(rs, float)

def measure(cA, cB):
    a, b = sasa(cA), sasa(cB)
    ab = sasa([*cA, *cB])
    area = (a + b - ab) / 2
    XA, RA = xyzr(cA); XB, RB = xyzr(cB)
    out = ish.sc_and_gap(XA, RA, XB, RB, area=area, spacing=0.5)
    return dict(area=float(area), sc=out['sc'], n_dots=out['sc_n_dots'],
                gap_volume=out['gap_volume'], gap_index=out['gap_index'])

def contact(cA, cB, cut=4.0):
    from scipy.spatial import cKDTree
    XA, _ = xyzr(cA); XB, _ = xyzr(cB)
    return int(sum(len(x) > 0 for x in cKDTree(XB).query_ball_point(XA, cut)))

P = MMCIFParser(QUIET=True)
def fetch(pid):
    f = os.path.join(PDB_DIR, f'{pid}.cif')
    if not os.path.exists(f):
        import urllib.request
        urllib.request.urlretrieve(f'https://files.rcsb.org/download/{pid}.cif', f)
def load(pid):
    fetch(pid)
    return clean(P.get_structure(pid, os.path.join(PDB_DIR, f'{pid}.cif'))[0])

# candidate pairings: list of (groupA, groupB); best (largest area) kept per label
SETS = [
 ('obligate','4HHB','haemoglobin a1b1',[('A','B'),('C','D')]),
 ('obligate','4HHB','haemoglobin a1b2',[('A','D'),('C','B')]),
 ('obligate','1KX5','histone H3-H4',[('A','B'),('E','F')]),
 ('obligate','1KX5','histone H2A-H2B',[('C','D'),('G','H')]),
 ('obligate','1KX5','histone H3-H3',[('A','E')]),
 ('obligate','1KX5','histone H4-H2B',[('B','D'),('B','H'),('F','D'),('F','H')]),
 ('obligate','7TIM','TIM dimer',[('A','B')]),
 ('obligate','1LUC','luciferase alpha-beta',[('A','B')]),
 ('obligate','1GSE','GST A1-1 dimer',[('A','B')]),
 ('obligate','1VFB','Fv VH-VL (D1.3)',[('A','B')]),
 ('obligate','1YQV','Fab VH-VL (HyHEL-5)',[('L','H')]),
 ('enzyme-inhibitor','2PTC','trypsin-BPTI',[('E','I')]),
 ('enzyme-inhibitor','1BRS','barnase-barstar',[('A','D'),('B','E'),('C','F')]),
 ('enzyme-inhibitor','1CHO','chymotrypsin-OMTKY3',[('E','I'),('F','I'),('G','I')]),
 ('enzyme-inhibitor','1CSE','subtilisin-eglin c',[('E','I')]),
 ('enzyme-inhibitor','1ACB','chymotrypsin-eglin c',[('E','I')]),
 ('enzyme-inhibitor','3SGB','SGPB-OMTKY3',[('E','I')]),
 ('enzyme-inhibitor','1EMV','colicin E9 DNase-Im9',[('B','A')]),
 ('antibody-antigen','3HFM','HyHEL-10-lysozyme',[('LH','Y')]),
 ('antibody-antigen','1VFB','D1.3 Fv-lysozyme',[('AB','C')]),
 ('antibody-antigen','1MLC','D44.1-lysozyme',[('AB','E'),('AB','F'),('CD','E'),('CD','F')]),
 ('antibody-antigen','1FDL','D1.3 Fab-lysozyme',[('LH','Y')]),
 ('antibody-antigen','1YQV','HyHEL-5-lysozyme',[('LH','Y')]),
 ('weak/transient','2PCC','CCP-cyt c',[('A','B'),('A','D'),('C','B'),('C','D')]),
 ('weak/transient','2MTA','MADH-amicyanin',[('HL','A')]),
 ('weak/transient','2MTA','amicyanin-cyt c551i',[('A','C')]),
 ('weak/transient','1QA9','CD2-CD58',[('A','B'),('A','D'),('C','B'),('C','D')]),
 ('weak/transient','1AO7','A6 TCR-Tax/HLA-A2',[('DE','ABC')]),
 ('weak/transient','2BTF','actin-profilin',[('A','P')]),
 ('weak/transient','1EWY','FNR-ferredoxin',[('A','C'),('B','C')]),
 ('weak/transient','1A0O','CheY-CheA P2',[(a,b) for a in 'ACEG' for b in 'BDFH']),
]
CRYST = ['193L','1UBQ','4PTI','7RSA','1HRC','2CI2','1CRN']

def sym_mates(pid, model):
    st = gemmi.read_structure(os.path.join(PDB_DIR, f'{pid}.cif'))
    cell = st.cell
    F = np.array(cell.frac.mat.tolist()); O = np.array(cell.orth.mat.tolist())
    sg = gemmi.find_spacegroup_by_name(st.spacegroup_hm)
    chs = list(model)
    X, _ = xyzr(chs); cen = X.mean(0); rad = np.linalg.norm(X - cen, axis=1).max()
    fc = F @ cen
    mates = []
    for op in sg.operations():
        S = np.array(op.float_seitz())
        Rf, tf = S[:3, :3], S[:3, 3]
        for t in itertools.product(range(-2, 3), repeat=3):
            if np.allclose(Rf, np.eye(3)) and np.allclose(tf, 0) and t == (0, 0, 0):
                continue
            fcn = Rf @ fc + tf + np.array(t)
            if np.linalg.norm(O @ fcn - cen) > 2 * rad + 8: continue
            M = O @ Rf @ F; v = O @ (tf + np.array(t))
            mates.append((op.triplet() + f' +{t}', M, v))
    return mates

def transformed(chs, M, v, tag):
    out = []
    for c in chs:
        cc = c.copy(); cc.id = c.id + tag
        for a in cc.get_atoms():
            a.set_coord(M @ a.coord + v)
        out.append(cc)
    return out

rows = []
only = set(sys.argv[1:])
for cat, pid, label, cands in SETS:
    if only and pid not in only: continue
    m = load(pid); best = None
    for ga, gb in cands:
        cA = [m[c] for c in ga]; cB = [m[c] for c in gb]
        if contact(cA, cB) < 10: continue
        t0 = time.time(); r = measure(cA, cB)
        r.update(category=cat, pdb=pid, label=label, chains=f'{ga}|{gb}', secs=round(time.time()-t0, 1))
        print(json.dumps(r), flush=True)
        rows.append(r)
for pid in CRYST:
    if only and pid not in only: continue
    m = load(pid); chs = list(m); kept = []
    for name, M, v in sym_mates(pid, m):
        # the contact made through an operator and through its inverse is ONE interface
        Mi = np.linalg.inv(M); vi = -Mi @ v
        if any(np.allclose(Mi, K, atol=1e-3) and np.allclose(vi, w, atol=1e-2) for K, w in kept):
            continue
        mate = transformed(chs, M, v, 'x')
        if contact(chs, mate) < 10: continue
        kept.append((M, v))
        t0 = time.time(); r = measure(chs, mate)
        r.update(category='crystal contact', pdb=pid, label=f'{pid} lattice', chains=name, secs=round(time.time()-t0, 1))
        print(json.dumps(r), flush=True); rows.append(r)
json.dump(rows, open(os.path.join(HERE, 'results' + ('_' + '_'.join(sorted(only)) if only else '') + '.json'), 'w'), indent=1)
print('DONE', len(rows))
