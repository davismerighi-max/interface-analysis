#!/usr/bin/env python
"""Shape complementarity (Sc) for the expanded reference benchmark.

For each row of sc_todo.csv (pdb, c1, c2, truth, type_id) it reads clusters/<pdb>_cluster.cif,
takes chains c1 and c2 (one representative copy of that interface type), and computes buried
area and Sc exactly as benchmarks/sc_calibration/sc_benchmark.py does: Shrake-Rupley SASA
(1.4 A probe, 100 points, heavy atoms, first altloc), area = half the total buried, and
interface_shape.sc_and_gap(..., spacing=0.5) with the radii of step 01.

usage:  python sc_job.py REPO_DIR [N_WORKERS]      (run inside the unzipped bundle folder)
writes: sc_results.csv (appended row by row, so a re-run skips finished rows)
"""
import os, sys, csv, time
import numpy as np
from multiprocessing import Pool

REPO = os.path.abspath(sys.argv[1])
NW = int(sys.argv[2]) if len(sys.argv) > 2 else (os.cpu_count() or 1)
sys.path.insert(0, REPO)
import interface_shape as ish                       # noqa: E402
from Bio.PDB import MMCIFParser                     # noqa: E402
from Bio.PDB.Structure import Structure             # noqa: E402
from Bio.PDB.Model import Model as BModel           # noqa: E402
from Bio.PDB.SASA import ShrakeRupley               # noqa: E402

RAD = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'P': 1.80, 'SE': 1.90, 'F': 1.47}
P = MMCIFParser(QUIET=True)


def chain(model, cid):
    c = model[cid].copy()
    for r in list(c):
        for a in list(r):
            if (a.element or '').upper() in ('H', 'D'):
                r.detach_child(a.get_id())
    return c


def sasa(chains):
    s = Structure('s'); m = BModel(0); s.add(m)
    for i, c in enumerate(chains):
        cc = c.copy(); cc.id = f'X{i}'; m.add(cc)
    ShrakeRupley(probe_radius=1.40, n_points=100).compute(s, level='S')
    return s.sasa


def xyzr(c):
    xs, rs = [], []
    for a in c.get_atoms():
        xs.append(a.coord); rs.append(RAD.get((a.element or a.get_id()[0]).upper(), 1.80))
    return np.array(xs, float), np.array(rs, float)


def work(row):
    t = time.time()
    try:
        m = P.get_structure(row['pdb'], f"clusters/{row['pdb']}_cluster.cif")[0]
        A, Bc = chain(m, row['c1']), chain(m, row['c2'])
        area = (sasa([A]) + sasa([Bc]) - sasa([A, Bc])) / 2
        XA, RA = xyzr(A); XB, RB = xyzr(Bc)
        out = ish.sc_and_gap(XA, RA, XB, RB, area=area, spacing=0.5)
        return {**row, 'area': round(float(area), 1), 'sc': out['sc'], 'n_dots': out['sc_n_dots'],
                'seconds': round(time.time() - t), 'error': ''}
    except Exception as e:
        return {**row, 'area': '', 'sc': '', 'n_dots': '', 'seconds': round(time.time() - t), 'error': repr(e)[:200]}


if __name__ == '__main__':
    todo = list(csv.DictReader(open('sc_todo.csv')))
    done = set()
    if os.path.exists('sc_results.csv'):
        done = {(r['pdb'], r['c1'], r['c2']) for r in csv.DictReader(open('sc_results.csv')) if not r['error']}
    todo = [r for r in todo if (r['pdb'], r['c1'], r['c2']) not in done]
    print(f'{len(todo)} interfaces to compute on {NW} workers', flush=True)
    fields = list(todo[0]) + ['area', 'sc', 'n_dots', 'seconds', 'error'] if todo else []
    new = not os.path.exists('sc_results.csv')
    with open('sc_results.csv', 'a', newline='') as f, Pool(NW) as pool:
        w = csv.DictWriter(f, fieldnames=fields)
        if new and fields:
            w.writeheader()
        for k, res in enumerate(pool.imap_unordered(work, todo), 1):
            w.writerow(res); f.flush()
            print(f"{k}/{len(todo)} {res['pdb']} {res['c1']}-{res['c2']} sc={res['sc']} "
                  f"{res['seconds']}s {res['error']}", flush=True)
