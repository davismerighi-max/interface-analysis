"""Run InterACCT step 01 (--no-shape) on every lattice cluster, 2 at a time, resumable.
usage: python run_step01.py BENCH_DIR REPO_DIR"""
import os, sys, json, glob, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor

B, REPO = sys.argv[1], sys.argv[2]
pids = sorted(os.path.basename(d) for d in glob.glob(f"{B}/clusters/*") if os.path.exists(f"{d}/truth_pairs.csv"))


def one(pid):
    run = f"{B}/runs/{pid}"
    if os.path.exists(f"{run}/interfaces_summary.csv"):
        return pid, "done before", 0
    os.makedirs(run, exist_ok=True)
    shutil.copy(f"{B}/clusters/{pid}/{pid}_cluster.cif", f"{run}/{pid}_cluster.cif")
    t = time.time()
    p = subprocess.run([sys.executable, f"{REPO}/01_interface_analysis.py", f"{pid}_cluster.cif", "--no-shape"],
                       cwd=run, capture_output=True, text=True)
    open(f"{B}/logs/{pid}_step01.log", "w").write(p.stdout + p.stderr)
    ok = p.returncode == 0 and os.path.exists(f"{run}/interfaces_summary.csv")
    return pid, "ok" if ok else f"FAILED rc={p.returncode}", time.time() - t


t0 = time.time()
with ThreadPoolExecutor(2) as ex:
    for k, (pid, st, dt) in enumerate(ex.map(one, pids), 1):
        print(f"{k}/{len(pids)} {pid} {st} {dt:.0f}s  (elapsed {time.time() - t0:.0f}s)", flush=True)
