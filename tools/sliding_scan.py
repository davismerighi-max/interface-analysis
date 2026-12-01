"""Rigid-body sliding scan of one part of an assembly against another (InterACCT side analysis).

Question: can part MOVE (e.g. the belt+fibre shell) slide along / rotate about the symmetry
axis of part FIXED (e.g. the tube) without running into it?

Method
1. The symmetry axis is the rotation axis of the C_n operator that maps one chain of a
   ring onto the next (Kabsch superposition of their CA atoms, here D -> E, 120 deg).
   All heavy atoms are expressed in a frame whose z axis is that axis.
2. The MOVE part is rotated about z by dtheta and translated along z by dz on a grid
   (dz -12..+12 A in 0.5 A steps, dtheta -24..+24 deg in 1 deg steps = 49 x 49 poses).
3. For every pose, each moved heavy atom is queried against a KD-tree of the fixed heavy
   atoms. A CLASH is a moved atom closer than 2.5 A to any fixed atom (well inside the sum
   of two van der Waals radii, ~3.2-3.4 A); CONTACT atoms (< 4.0 A) are also counted.
4. Control: the same scan for a part that is known to be locked (one tube ring D/E/F
   against the rest of the tube), so 'easy' and 'blocked' have a reference.
Everything is rigid: side chains and backbone do not relax, so the clash counts are an
UPPER bound on the barrier. A low-clash path says sliding is geometrically possible, not
that it happens; MD or 3D-variability analysis of the map is needed for that.

usage: python tail_sliding_scan.py model.pdb --fixed DEFGHIJKL --move ABCSTUVWXYZdabcghipqr \
           --axis-from D --axis-to E --control-move DEF --control-fixed GHIJKL
"""
import argparse
import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB import PDBParser, MMCIFParser

ap = argparse.ArgumentParser()
ap.add_argument('model')
ap.add_argument('--fixed', required=True, help='chain IDs of the fixed part')
ap.add_argument('--move', required=True, help='chain IDs of the part that is moved')
ap.add_argument('--axis-from', required=True, help='chain mapped by the C_n operator ...')
ap.add_argument('--axis-to', required=True, help='... onto this chain')
ap.add_argument('--control-move', default=None)
ap.add_argument('--control-fixed', default=None)
ap.add_argument('--clash', type=float, default=2.5)
ap.add_argument('--contact', type=float, default=4.0)
ap.add_argument('--dz', type=float, nargs=3, default=[-12, 12, 0.5], metavar=('MIN', 'MAX', 'STEP'))
ap.add_argument('--dtheta', type=float, nargs=3, default=[-24, 24, 1.0], metavar=('MIN', 'MAX', 'STEP'))
ap.add_argument('--out', default='sliding_scan.npz')
a = ap.parse_args()

P = MMCIFParser(QUIET=True) if a.model.lower().endswith(('.cif', '.mmcif')) else PDBParser(QUIET=True)
st = P.get_structure('m', a.model)[0]


def heavy(chs):
    return np.array([x.coord for c in chs for x in st[c].get_atoms() if x.element != 'H'], float)


def ca(ch):
    return np.array([r['CA'].coord for r in st[ch] if 'CA' in r], float)


def kabsch(Pm, Qm):
    pc, qc = Pm.mean(0), Qm.mean(0)
    U, _, Vt = np.linalg.svd((Pm - pc).T @ (Qm - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


R, t = kabsch(ca(a.axis_from), ca(a.axis_to))
w, v = np.linalg.eig(R)
ax = np.real(v[:, np.argmin(abs(w - 1))]); ax /= np.linalg.norm(ax)
p0 = np.linalg.lstsq(np.eye(3) - R, t - np.dot(t, ax) * ax, rcond=None)[0]
e1 = np.cross(ax, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
F = np.vstack([e1, e2, ax])
print(f'axis from {a.axis_from}->{a.axis_to}: rotation '
      f'{np.degrees(np.arccos((np.trace(R) - 1) / 2)):.2f} deg')

dzs = np.arange(a.dz[0], a.dz[1] + 1e-9, a.dz[2])
dths = np.arange(a.dtheta[0], a.dtheta[1] + 1e-9, a.dtheta[2])


def scan(move, fixed):
    M = (heavy(move) - p0) @ F.T
    tree = cKDTree((heavy(fixed) - p0) @ F.T)
    out = np.zeros((len(dths), len(dzs), 2), int)
    for i, th in enumerate(np.radians(dths)):
        c, s = np.cos(th), np.sin(th)
        Mr = M @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        for j, dz in enumerate(dzs):
            d, _ = tree.query(Mr + [0, 0, dz], distance_upper_bound=a.contact + 0.5)
            out[i, j] = (d < a.clash).sum(), (d < a.contact).sum()
    return out


res = {'dz': dzs, 'dtheta': dths, 'scan': scan(list(a.move), list(a.fixed))}
if a.control_move and a.control_fixed:
    res['control'] = scan(list(a.control_move), list(a.control_fixed))
np.savez(a.out, **res)
i0, j0 = list(dths).index(0), list(dzs).index(0)
for k in [k for k in ('scan', 'control') if k in res]:
    S = res[k][:, :, 0]
    print(f'{k}: native clashes {S[i0, j0]}, contacts {res[k][i0, j0, 1]}')
    print('  best rotation per axial shift:',
          ', '.join(f'{dz:+.0f}A:{S[:, j].min()}' for j, dz in enumerate(dzs) if dz % 2 == 0))
print('written', a.out)
