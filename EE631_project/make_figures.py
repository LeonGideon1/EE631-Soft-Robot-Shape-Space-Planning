"""
make_figures.py -- all report figures.   usage: python3 make_figures.py --case N
Case independent: fig_robot, fig_pipeline, fig_penalty.   Case dependent: fig_tipcloud, fig_shapes, fig_routes3d, fig_gamma_gap, fig_bars.
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from planner import *

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7,
                     "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.titlesize": 7, "figure.dpi": 150, "savefig.dpi": 300})
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
C_METHOD = {"Dijkstra": "#1f4e79", "A*": "#c55a11"}
C_FIBER = {"long": "#9d2235", "h1": "#006a52", "h2": "#4298b5"}


def draw_box(ax, centre, half=BOX_HALF, color="gray", alpha=0.25):
    cx, cy, cz = np.array(centre) * 1e3; hx, hy, hz = half * 1e3
    co = np.array([[cx-hx, cy-hy, cz-hz], [cx+hx, cy-hy, cz-hz], [cx+hx, cy+hy, cz-hz], [cx-hx, cy+hy, cz-hz],
                   [cx-hx, cy-hy, cz+hz], [cx+hx, cy-hy, cz+hz], [cx+hx, cy+hy, cz+hz], [cx-hx, cy+hy, cz+hz]])
    faces = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[0,3,7,4]]
    ax.add_collection3d(Poly3DCollection([co[f] for f in faces], facecolors=color, edgecolors="k", linewidths=0.3, alpha=alpha))


def style3d(ax, elev=18, azim=-62):
    ax.set_xlabel("x (mm)", labelpad=-8); ax.set_ylabel("y (mm)", labelpad=-8); ax.set_zlabel("z (mm)", labelpad=-8)
    ax.tick_params(pad=-3)
    ax.set_xlim(-60, 40); ax.set_ylim(-50, 50); ax.set_zlim(0, 100); ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev, azim)


# ------------------------------------------------------------------ case independent
def fig_robot():
    """Labelled 2D sketch: (a) side view with the three fibres, (b) cross-section. Geometry from data-generation/active-filament-trunk.jl"""
    L = 90.0; Rr = 4.5; Ri = Rr * 5 / 6; om = np.deg2rad(108)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.5, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
    z = np.linspace(0, L, 200)
    ax.add_patch(plt.Rectangle((-Rr, 0), 2 * Rr, L, fc="#e6e6e6", ec="k", lw=0.8))
    ax.add_patch(plt.Rectangle((-Ri, 0), 2 * Ri, L, fc="#bdd7ee", ec="none", alpha=0.7))
    rf = 0.5 * (Ri + Rr)
    ax.plot(np.full_like(z, 0.0) + rf * np.cos(np.deg2rad(270)) * 0, z, alpha=0)
    ax.plot(np.full_like(z, 0.0), z, color=C_FIBER["long"], lw=2.2)                       # longitudinal (seen at lower side, drawn on axis)
    ax.plot(rf * np.cos(np.deg2rad(90) + om * z / L), z, color=C_FIBER["h1"], lw=1.6)      # helical 1, projected
    ax.plot(rf * np.cos(np.deg2rad(90) - om * z / L), z, color=C_FIBER["h2"], lw=1.6, ls="--")  # helical 2, projected
    ax.add_patch(plt.Rectangle((-8, -6), 16, 6, fc="k")); ax.text(0, -12, "clamped base (z = 0)", ha="center", fontsize=6)
    ax.text(0, L + 4, "free tip (z = L = 90 mm)", ha="center", fontsize=6)
    ax.annotate(r"longitudinal fibre ($\gamma_3$, $\Omega$=0°)", (0, 25), (9, 14), color=C_FIBER["long"], fontsize=5.5, arrowprops=dict(arrowstyle="-", color=C_FIBER["long"], lw=0.5))
    ax.annotate(r"helical fibre 1 ($\gamma_1$, $\Omega$=−108°)", (rf * np.cos(np.deg2rad(90) + om * 0.6), 54), (9, 62), color=C_FIBER["h1"], fontsize=5.5, arrowprops=dict(arrowstyle="-", color=C_FIBER["h1"], lw=0.5))
    ax.annotate(r"helical fibre 2 ($\gamma_2$, $\Omega$=+108°)", (rf * np.cos(np.deg2rad(90) - om * 0.8), 72), (9, 80), color=C_FIBER["h2"], fontsize=5.5, arrowprops=dict(arrowstyle="-", color=C_FIBER["h2"], lw=0.5))
    ax.annotate("", (Rr + 1, 0), (Rr + 1, L), arrowprops=dict(arrowstyle="<->", lw=0.5)); ax.text(Rr + 2.5, 45, "L", fontsize=6)
    ax.set_xlim(-14, 62); ax.set_ylim(-16, 98); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a) side view (not to scale in x)", fontsize=6.5)
    # cross-section
    th = np.linspace(0, 2 * np.pi, 200)
    bx.plot(Rr * np.cos(th), Rr * np.sin(th), "k", lw=0.8); bx.fill(Ri * np.cos(th), Ri * np.sin(th), color="#bdd7ee")
    for cen, col, nm in ((66, C_FIBER["h1"], r"$\gamma_1$"), (114, C_FIBER["h2"], r"$\gamma_2$"), (270, C_FIBER["long"], r"$\gamma_3$")):
        t2 = np.deg2rad(np.linspace(cen - 24, cen + 24, 30)) if cen != 270 else np.deg2rad(np.linspace(246, 294, 30))
        bx.plot(rf * np.cos(t2), rf * np.sin(t2), color=col, lw=3); bx.text(1.55 * Rr * np.cos(np.deg2rad(cen)), 1.55 * Rr * np.sin(np.deg2rad(cen)), nm, ha="center", va="center", color=col, fontsize=7)
    bx.text(0, 0, "acrylate\ncore", ha="center", va="center", fontsize=5.5)
    bx.annotate("LCE fibre ring\n(48° sectors)", (rf * np.cos(np.deg2rad(0)), 0), (6.2, -3.5), fontsize=5.5, ha="center", arrowprops=dict(arrowstyle="-", lw=0.4))
    bx.set_xlim(-9, 9); bx.set_ylim(-11, 9); bx.set_aspect("equal"); bx.axis("off"); bx.set_title("(b) cross-section, R$_2$=4.5 mm", fontsize=6.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_robot.png")); plt.close(fig)


def fig_pipeline():
    steps = ["1 Active-filament\nmodel (BVP, gravity)\nEq.(1)-(4)", "2 Shape library\n(gamma, R) pairs\nEq.(5)", "3 k-NN graph on RMS\nshape distance\nEq.(6)-(7)", "4 Collision check\nSDF clearance\nEq.(8)-(10)",
             "5 Edge costs\nD + mag + smooth\n+ penalty", "6 Search\nDijkstra / A*\nEq.(14)", "7 Route + metrics\nshape IDs\nEq.(15)-(17)"]
    pos = [(0, 1), (1, 1), (2, 1), (3, 1), (0.5, 0), (1.5, 0), (2.5, 0)]
    fig, ax = plt.subplots(figsize=(3.5, 1.9)); ax.axis("off"); ax.set_xlim(-0.1, 4.0); ax.set_ylim(-0.1, 2.0)
    for k, (s_, (x, y)) in enumerate(zip(steps, pos)):
        ax.add_patch(FancyBboxPatch((x + 0.02, y * 1.0 + 0.05), 0.86, 0.8, boxstyle="round,pad=0.02", fc="#e8eef6" if k < 2 else "#fdf0e6", ec="k", lw=0.6))
        ax.text(x + 0.45, y + 0.45, s_, ha="center", va="center", fontsize=4.6)
        if k < 3 or k in (4, 5):
            ax.add_patch(FancyArrowPatch((x + 0.9, y + 0.45), (x + 1.02, y + 0.45), arrowstyle="-|>", mutation_scale=5, lw=0.6))
    ax.add_patch(FancyArrowPatch((3.45, 0.95), (0.95, 0.9), connectionstyle="arc3,rad=0.0", arrowstyle="-|>", mutation_scale=5, lw=0.6, alpha=0))
    ax.annotate("", xy=(0.95, 0.95), xytext=(3.45, 0.95), arrowprops=dict(arrowstyle="-|>", lw=0.6, connectionstyle="angle,angleA=0,angleB=90,rad=0", alpha=0))
    ax.text(0.9, 1.93, "offline (paper, Julia): steps 1-2", fontsize=4.8, color="#1f4e79", ha="center")
    ax.text(2.6, 1.93, "this project (Python): steps 3-7", fontsize=4.8, color="#c55a11", ha="center")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0); fig.savefig(os.path.join(FIG, "fig_pipeline.png")); plt.close(fig)


def fig_penalty(lam):
    c = np.linspace(0, 8, 400)
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for l, ls in ((lam, "-"), (2 * lam, "--")):
        ax.plot(c, penalty(c * 1e-3, l), ls, label=rf"$\lambda$={l:g}")
    ax.axvline(5, color="gray", lw=0.5, ls=":"); ax.set_xlabel("smallest checked gap c (mm)"); ax.set_ylabel("extra edge cost")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_penalty.png")); plt.close(fig)


# ------------------------------------------------------------------ case dependent
def fig_data(case, r, gamma):
    sid, start, goal, cmm, lam = CASES[case]; centre = np.array(cmm) / 1e3
    tips = r[:, -1, :] * 1e3
    # (a) tip cloud
    fig = plt.figure(figsize=(3.5, 3.0)); ax = fig.add_subplot(111, projection="3d")
    ax.scatter(tips[:, 0], tips[:, 1], tips[:, 2], s=2, c=tips[:, 2], cmap="viridis", alpha=0.8, label="saved tips (1002)")
    for k, (name, col) in {start: ("start", "#c00000"), goal: ("goal", "#0070c0")}.items() if False else []: pass
    ax.scatter(*tips[start], s=25, c="#c00000", marker="^", label=f"start ID {start}")
    ax.scatter(*tips[goal], s=25, c="#0070c0", marker="s", label=f"goal ID {goal}")
    draw_box(ax, centre); style3d(ax); ax.legend(loc="upper left", markerscale=1.5)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0); fig.savefig(os.path.join(FIG, "fig_tipcloud.png")); plt.close(fig)
    # (b) complete shapes: 3, 66, start, goal + box
    fig = plt.figure(figsize=(3.5, 3.1)); ax = fig.add_subplot(111, projection="3d")
    sel = [(3, "#7f7f7f", "-"), (66, "#2ca02c", "-"), (start, "#c00000", "-"), (goal, "#0070c0", "-")]
    for sid_, col, ls in sel:
        g = gamma[sid_]; lab = f"ID {sid_}: γ=({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f})"
        p = r[sid_] * 1e3; ax.plot(p[:, 0], p[:, 1], p[:, 2], color=col, lw=1.6, ls=ls, label=lab)
        ax.scatter(*p[-1], color=col, s=10)
    ax.scatter(0, 0, 0, color="k", s=14, marker="o"); ax.text(2, 2, 2, "base", fontsize=6)
    draw_box(ax, centre); style3d(ax); ax.legend(loc="upper left", fontsize=5.2)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0); fig.savefig(os.path.join(FIG, "fig_shapes.png")); plt.close(fig)


def fig_routes(case, r, gamma, df, routes):
    sid, start, goal, cmm, lam0 = CASES[case]; centre = np.array(cmm) / 1e3
    lams = [0.0, lam0, 2 * lam0]
    fig = plt.figure(figsize=(7.16, 2.7))
    cm = plt.get_cmap("viridis")
    for k, lam in enumerate(lams):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        rd, ra = routes[f"Dijkstra|{lam}"], routes[f"A*|{lam}"]
        p = ra["path"]
        for s, idx in enumerate(p):
            q = r[idx] * 1e3; ax.plot(q[:, 0], q[:, 1], q[:, 2], color=cm(s / max(1, len(p) - 1)), lw=1.2)
        tip = r[p, -1, :] * 1e3; ax.plot(tip[:, 0], tip[:, 1], tip[:, 2], "k--", lw=0.7)
        draw_box(ax, centre); style3d(ax)
        same = "same route" if rd["path"] == ra["path"] else "different equal-cost routes"
        cost = df[(df.penalty_lambda == lam) & (df.method == "A*")].route_cost.iloc[0]
        ax.set_title(rf"$\lambda$={lam:g}: cost {cost:.3f}, {len(p)-1} steps ({same})", fontsize=6.5, pad=-6)
    fig.subplots_adjust(left=0, right=1, top=0.98, bottom=0, wspace=0)
    fig.savefig(os.path.join(FIG, "fig_routes3d.png")); plt.close(fig)


def fig_gamma_gap(case, routes):
    sid, start, goal, cmm, lam0 = CASES[case]; lams = [0.0, lam0, 2 * lam0]
    fig, axs = plt.subplots(2, 3, figsize=(7.16, 3.0), sharey="row")
    cols = ["#006a52", "#4298b5", "#620059"]
    for k, lam in enumerate(lams):
        rt = routes[f"A*|{lam}"]; g = np.array(rt["gamma"]); steps = np.arange(len(g))
        for j in range(3):
            axs[0, k].plot(steps, g[:, j], marker=".", ms=3, lw=0.9, color=cols[j], label=rf"$\gamma_{j+1}$")
        axs[0, k].set_title(rf"$\lambda$={lam:g}"); axs[0, k].grid(alpha=0.3)
        gaps = np.array(rt["gaps_mm"]); axs[1, k].step(np.arange(1, len(gaps) + 1), gaps, where="mid", marker="o", ms=3, color="#c55a11", lw=0.9)
        axs[1, k].axhline(5, color="gray", ls=":", lw=0.7); axs[1, k].axhline(0, color="r", lw=0.7)
        axs[1, k].set_xlabel("path step (edge number)"); axs[1, k].grid(alpha=0.3)
    axs[0, 0].set_ylabel("activation γ (normalised)"); axs[1, 0].set_ylabel("checked gap of edge (mm)")
    axs[0, 0].legend(ncol=3, loc="lower left"); axs[1, 0].text(0.6, 5.2, "5 mm: penalty starts", fontsize=5.5, color="gray")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_gamma_gap.png")); plt.close(fig)


def fig_bars(case, df):
    sid, start, goal, cmm, lam0 = CASES[case]; lams = [0.0, lam0, 2 * lam0]
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.9))
    for ax, col, lab in zip(axs, ["route_cost", "explored_nodes", "median_search_time_ms"],
                            ["route cost (dimensionless)", "explored nodes", "median search time (ms)"]):
        w = 0.36
        for m, off in (("Dijkstra", -w / 2), ("A*", w / 2)):
            v = [df[(df.method == m) & (df.penalty_lambda == l)][col].iloc[0] for l in lams]
            b = ax.bar(np.arange(3) + off, v, w, color=C_METHOD[m], label=m)
            for x, y in zip(np.arange(3) + off, v):
                ax.text(x, y, f"{y:.2f}" if col != "explored_nodes" else f"{int(y)}", ha="center", va="bottom", fontsize=5)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{l:g}" for l in lams]); ax.set_xlabel("penalty weight λ"); ax.set_ylabel(lab)
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_bars.png")); plt.close(fig)


TITLES = [
    "Fig 1 - Penalty curve",
    "Fig 2 - Tip cloud + box",
    "Fig 3 - Complete shapes 3, 66, start, goal",
    "Fig 4 - 3D routes (lambda 0, L, 2L)",
    "Fig 5 - Activations and checked gaps",
    "Fig 6 - Cost / explored nodes / time bars",
]

def show_all(case, df, routes):
    """Open case-dependent figures in windows (starting from Penalty curve as Fig 1)."""
    import matplotlib.figure
    if not os.environ.get("SHOW_HEADLESS"):
        for be in ("TkAgg", "QtAgg", "MacOSX"):
            try:
                plt.switch_backend(be)
                break
            except Exception:
                continue
    matplotlib.figure.Figure.savefig = lambda *a, **k: None      # do not save
    plt.close = lambda *a, **k: None                              # keep windows open
    r, gamma = load_data()
    lam = CASES[case][4]
    fig_penalty(lam)
    fig_data(case, r, gamma)
    fig_routes(case, r, gamma, df, routes)
    fig_gamma_gap(case, routes)
    fig_bars(case, df)
    for num, name in zip(plt.get_fignums(), TITLES):
        try:
            plt.figure(num).canvas.manager.set_window_title(name)
        except Exception:
            pass
    print(f"\nShowing {len(plt.get_fignums())} figures: " + "; ".join(TITLES) + "\n(close the windows to finish)")
    if not os.environ.get("SHOW_HEADLESS"):
        plt.show()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--case", type=int, default=9)
    ap.add_argument("--save", action="store_true", help="write PNG files to figures/ instead of showing windows")
    a = ap.parse_args(); case = a.case
    if a.save:
        lam = CASES[case][4]; r, gamma = load_data()
        df = pd.read_csv(os.path.join(ROOT, "results", f"case{case}", "results_table.csv"))
        routes = json.load(open(os.path.join(ROOT, "results", f"case{case}", "routes.json")))
        fig_robot(); fig_pipeline(); fig_penalty(lam)
        fig_data(case, r, gamma); fig_routes(case, r, gamma, df, routes); fig_gamma_gap(case, routes); fig_bars(case, df)
        print("figures written to", FIG)
    else:
        from run_case import run_case
        df, _, routes = run_case(case, verbose=True, save=False)
        show_all(case, df, routes)
