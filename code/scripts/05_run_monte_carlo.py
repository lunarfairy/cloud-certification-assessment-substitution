"""Study 3: run the Monte Carlo study on any OS with N worker processes.

Usage (from code/): python scripts/05_run_monte_carlo.py <cells.json> <out_dir> <n_workers>
Run it once per cell file (cells/cells_main.json, cells_mech.json, cells_iv.json, cells_lee.json into one
raw directory; cells_hgb.json into a second). Seeds depend only on (cell, replicate), so results are
identical for any number of workers. Then summarise:
    python -m certsub.summarize_mc cells <raw_dir> <out_dir> <hgb_raw_dir>
Set OMP_NUM_THREADS=1 (boosted learners can deadlock under nested threading on some platforms).
"""
import os, sys, subprocess

if __name__ == "__main__":
    cells, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    mode = sys.argv[4:] if len(sys.argv) > 4 else []
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    procs = [subprocess.Popen([sys.executable, "-m", "certsub.sim_worker", cells, str(i), str(n), out] + mode, env=env)
             for i in range(n)]
    print("exit codes:", [p.wait() for p in procs])
