"""
run_original.py -- replicate the authors' supplied example WITHOUT editing their code.
"""
import sys, os, types, io, json, time, contextlib
import numpy as np
import matplotlib

SAVE = "--save" in sys.argv
if SAVE or os.environ.get("SHOW_HEADLESS"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(ROOT, "original_repo")
OUT  = os.path.join(ROOT, "results", "original")
if SAVE:
    os.makedirs(OUT, exist_ok=True)

# FIX 2: stand-in for torch while importing edge_utils and graph_utils
import sklearn.neighbors, scipy.stats, pandas
torch_stub = types.ModuleType("torch")
torch_stub.manual_seed = lambda s: None
sys.modules["torch"] = torch_stub
sys.path.insert(0, REPO)

import src.edge_utils, src.graph_utils #Type: ignore  (authors' code, unchanged)


del sys.modules["torch"]

src = open(os.path.join(REPO, "main.py")).read()
# FIX 1: correct data path
assert "get_data()" in src
src = src.replace("get_data()", f"get_data(base_path={os.path.join(REPO, 'toy-data') + os.sep!r})")


_real_show = plt.show
def _positioned_show(*args, **kwargs):
    if SAVE or os.environ.get("SHOW_HEADLESS"):
        return
    for idx, num in enumerate(plt.get_fignums()):
        mgr = plt.figure(num).canvas.manager
        win = getattr(mgr, "window", None)
        if win is not None:
            if hasattr(win, "wm_geometry"):         
                win.wm_geometry(f"+{60 + idx * 620}+80")
            elif hasattr(win, "move"):              
                win.move(60 + idx * 620, 80)

plt.show = _positioned_show

ns = {"__name__": "__main__"}
buf = io.StringIO()
t0 = time.perf_counter()
with contextlib.redirect_stdout(buf):
    exec(compile(src, "main.py", "exec"), ns)
elapsed = time.perf_counter() - t0
log = buf.getvalue()
print(log)

if SAVE:
    open(os.path.join(OUT, "original_run_log.txt"), "w").write(
        log + f"\nTotal wall time of main.py (incl. graph build): {elapsed:.2f} s\n"
    )

# save original figures
names = ["original_fig1_shape_sequence_3D.png", "original_fig2_activations.png"]
if SAVE:
    for k, num in enumerate(plt.get_fignums()):
        plt.figure(num).savefig(
            os.path.join(OUT, names[k] if k < len(names) else f"original_fig{k+1}.png"),
            dpi=200,
        )

# save numerical results
wp = [int(i) for i in ns["wp_indices"]]
m = ns["metrics"](wp, ns["params"])
res = {
    "waypoint_indices": [int(i) for i in ns["waypoint_indices"]],
    "route_ids": wp,
    "gamma_along_route": ns["gamma_seq"].tolist(),
    "metrics": {k: float(v) for k, v in m.items()},
    "graph_build_and_search_wall_time_s": elapsed,
    "n_valid_nodes": int(ns["valid_mask"].sum()),
    "N": int(ns["N"]),
    "P": int(ns["P"]),
    "n_directed_edges": int(sum(len(a) for a in ns["adj"])),
    "n_self_loops": int(sum(1 for i, a in enumerate(ns["adj"]) for j, _ in a if j == i)),
    "min_node_clearance_m": float(ns["node_clearance"].min()),
}
if SAVE:
    json.dump(res, open(os.path.join(OUT, "original_results.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "gamma_along_route"}, indent=1))
print(f"Open figure numbers: {plt.get_fignums()}")

if not SAVE and not os.environ.get("SHOW_HEADLESS"):
    print("\nShowing the original figures now (close the windows to finish). Use --save to write PNG/JSON files instead.")
    _real_show()