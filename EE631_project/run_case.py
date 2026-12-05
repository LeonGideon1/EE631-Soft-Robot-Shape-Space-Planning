import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import networkx as nx
from planner import *


def run_case(case, repeats=5, verbose=True, save=False):
    sid, start, goal, cmm, lam0 = CASES[case]
    centre = np.array(cmm, float) / 1000.0
    out = os.path.join(ROOT, "results", f"case{case}")
    if save: os.makedirs(out, exist_ok=True)

    r, gamma = load_data()
    N = r.shape[0]
    # Print inputs and tip (x, y, z) in mm for inspected shapes
    print("\nID   | gamma (r1, r2, r3)        | tip (x, y, z) mm")
    for idx in (3, 66, start, goal):
        tip = r[idx, -1] * 1000.0
        g_val = gamma[idx]
        print(f"{idx:<4d} | ({g_val[0]:6.3f}, {g_val[1]:6.3f}, {g_val[2]:6.3f}) | ({tip[0]:5.1f}, {tip[1]:5.1f}, {tip[2]:5.1f})")

    # ---- build graph (timed separately from search)
    t0 = time.perf_counter()
    I, J = knn_edges(r)
    c = edge_gaps(r, I, J, centre)                    # smallest checked gap per candidate edge (m)
    base = base_costs(r, gamma, I, J)
    t_build = time.perf_counter() - t0
    c_lookup = {(int(i), int(j)): float(cc) for i, j, cc in zip(I, J, c)}

    node_gap = point_gap(r.reshape(-1, 3), centre).reshape(N, -1).min(axis=1)     # c_i of every stored shape
    summary = dict(case=case, student_id=sid, start=start, goal=goal, box_centre_mm=list(cmm), lambda_assigned=lam0,
                   N=N, candidate_edges=int(len(I)), rejected_edges=int((c <= 0).sum()), allowed_edges=int((c > 0).sum()),
                   edges_with_penalty=int(((c > 0) & (c < SAFE_GAP)).sum()),
                   nodes_with_gap_le_0=int((node_gap <= 0).sum()),
                   start_gap_mm=float(node_gap[start] * 1e3), goal_gap_mm=float(node_gap[goal] * 1e3),
                   build_time_s=t_build)
    if verbose:
        print(f"\n=== case {case} (ID {sid}) start {start} goal {goal} box {cmm} mm lambda {lam0} ===")
        print(json.dumps(summary))

    rows, routes = [], {}
    for lam in (0.0, lam0, 2 * lam0):
        adj = build_adjacency(I, J, base, c, lam)
        # independent reference (networkx) for the optimal cost
        G = nx.Graph()
        for i, nb in enumerate(adj):
            for j, w in nb:
                G.add_edge(i, j, weight=w)
        try:
            ref = nx.dijkstra_path_length(G, start, goal) if start in G and goal in G else np.inf
        except nx.NetworkXNoPath:
            ref = np.inf
        for method in ("Dijkstra", "A*"):
            if method == "Dijkstra":
                fn = lambda: dijkstra(adj, start, goal)
            else:
                fn = lambda: astar(adj, start, goal, make_heuristic(r, gamma, goal))   # heuristic evaluated inside timing
            res, tmed, ts = timed(fn, repeats)
            ok = res["success"]
            p = res["path"] if ok else []
            route_str = " -> ".join(str(x) for x in p) if ok else "none"
            row = dict(method=method, penalty_lambda=lam, success="success" if ok else "failure",
                       route_cost=res["cost"] if ok else np.nan, explored_nodes=res["explored"], pushes=res["pushes"],
                       route_steps=len(p) - 1 if ok else np.nan,
                       tip_travel_mm=np.nan, smallest_checked_gap_mm=np.nan, median_search_time_ms=tmed * 1e3,
                       route=route_str,
                       reference_cost_networkx=ref)
            if ok:
                # validation: begins/ends correctly, uses only allowed edges, cost matches the edge sum
                assert p[0] == start and p[-1] == goal
                gaps = []
                for a, b in zip(p[:-1], p[1:]):
                    cc = c_lookup[(min(a, b), max(a, b))]; assert cc > 0, "route uses a rejected edge"; gaps.append(cc)
                s = sum(dict(adj[a])[b] for a, b in zip(p[:-1], p[1:]))
                assert abs(s - res["cost"]) < 1e-9
                assert abs(res["cost"] - ref) < 1e-9, "search cost disagrees with independent reference"
                tip, _ = route_metrics(p, r, gamma, c_lookup)
                row.update(tip_travel_mm=tip * 1e3, smallest_checked_gap_mm=min(gaps) * 1e3)
                routes[f"{method}|{lam}"] = dict(path=[int(x) for x in p], gaps_mm=[g * 1e3 for g in gaps],
                                                  gamma=gamma[p].tolist(), all_times_ms=[t * 1e3 for t in ts])
            else:
                routes[f"{method}|{lam}"] = dict(path=[], gaps_mm=[], gamma=[], all_times_ms=[t * 1e3 for t in ts])
            rows.append(row)

    df = pd.DataFrame(rows)
    # A* must match Dijkstra's cost for each lambda
    for lam, g in df.groupby("penalty_lambda"):
        a, d = g[g.method == "A*"].iloc[0], g[g.method == "Dijkstra"].iloc[0]
        if a.success == "success":
            assert abs(a.route_cost - d.route_cost) < 1e-9, "A* and Dijkstra costs disagree"
    if save:
        df.drop(columns=["route"]).to_csv(os.path.join(out, "results_table.csv"), index=False)
        json.dump(routes, open(os.path.join(out, "routes.json"), "w"))
        json.dump(summary, open(os.path.join(out, "graph_summary.json"), "w"), indent=1)
        np.savez_compressed(os.path.join(out, "edges.npz"), I=I, J=J, c=c, base=base, node_gap=node_gap)
    if verbose:
        pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
        print(df.drop(columns=["pushes", "reference_cost_networkx"]).round(4).to_string(index=False))
    return df, summary, routes


def show_figures(case, df, routes):
    import make_figures
    make_figures.show_all(case, df, routes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=9); ap.add_argument("--all", action="store_true")
    ap.add_argument("--save", action="store_true", help="write results/case<N>/ files")
    a = ap.parse_args()
    if a.all:
        for cs in CASES: run_case(cs, save=True)         
    else:
        df, summary, routes = run_case(a.case, save=a.save)
        show_figures(a.case, df, routes)