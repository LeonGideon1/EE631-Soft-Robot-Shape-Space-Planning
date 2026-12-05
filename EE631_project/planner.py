
import os, sys, time, heapq, types, pickle
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(ROOT, "original_repo")
sys.path.insert(0, os.path.join(REPO, "src"))
from sdf_utils import sdf_box_aabb, sdf_scene          # noqa  (authors' code, unchanged)
from sklearn.neighbors import KNeighborsTransformer

# ---------------------------------------------------------------- constants from the brief
BOX_HALF   = np.array([0.015, 0.010, 0.015])   
ARM_RADIUS = 0.0045                              
K_NEIGH    = 20
T_SAMPLES  = np.linspace(0.0, 1.0, 21)            
SAFE_GAP   = 0.005                                
W_GEOM = W_MAG = W_SMO = 1.0

CASES = {  # case: (student id, start, goal, box centre in mm, lambda)
    9: (25256064,  87, 262, (-21, -2, 58), 1.7),
}


# ---------------------------------------------------------------- data
def load_data(base=os.path.join(REPO, "toy-data")):
    """Same as the repo's get_data(): load shapes + activations and append one straight shape (zero activation).
    NOTE: the pickle in the repo already ends with a straight shape (ID 1000), so after appending there are 1002
    shapes and IDs 1000 and 1001 are both straight. IDs 0..999 are unchanged."""
    r = pickle.load(open(os.path.join(base, "shapes.pickle"), "rb"))
    gamma = pickle.load(open(os.path.join(base, "activations.pickle"), "rb"))
    z = np.linspace(0, 0.09, 100)
    r0 = np.zeros((r.shape[1], 3)); r0[:, 2] = z
    r = np.vstack([r, r0[None]]); gamma = np.vstack([gamma, np.zeros((1, gamma.shape[1]))])
    return r, gamma


def rms_dist(a, b):
    """RMS shape distance, Eq.: sqrt(mean over points of squared Euclidean point distance)."""
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1), axis=-1)))


# ---------------------------------------------------------------- graph (topology + base costs + checked gaps)
def knn_edges(r, k=K_NEIGH):
    """Unordered edge list (i<j) of the symmetrised k-NN graph, exactly as in the repo's build_knn_graph().
    sklearn counts the sample itself as one of the k neighbours, so each node gets itself + 19 others (self loops dropped)."""
    N = r.shape[0]
    R = r.reshape(N, -1)
    knn = KNeighborsTransformer(n_neighbors=k, mode="connectivity", algorithm="auto").fit_transform(R)
    sym = knn.maximum(knn.T).tocoo()
    m = sym.row < sym.col
    return sym.row[m].astype(int), sym.col[m].astype(int)


def point_gap(points, centre):
    """Gap from every point to the box surface minus the arm radius (m). >0 = clear of the box."""
    box = lambda X: sdf_box_aabb(X, center=centre, half_sizes=BOX_HALF)
    return sdf_scene(points, [box], margin=ARM_RADIUS)


def edge_gaps(r, I, J, centre, chunk=500):
    """Smallest checked gap c for every edge: min over 21 shapes (1-t)*r_i + t*r_j and over all 100 points of each."""
    c = np.empty(len(I))
    t = T_SAMPLES[None, :, None, None]
    for s in range(0, len(I), chunk):
        a = r[I[s:s + chunk]][:, None]; b = r[J[s:s + chunk]][:, None]      # (m,1,P,3)
        shapes = (1 - t) * a + t * b                                          # (m,21,P,3)
        g = point_gap(shapes.reshape(-1, 3), centre).reshape(shapes.shape[:3])
        c[s:s + chunk] = g.reshape(len(g), -1).min(axis=1)
    return c


def base_costs(r, gamma, I, J):
    """Code version of the base edge cost: D + 0.5(|g_i|^2+|g_j|^2) + ||g_j-g_i||   (weights 1,1,1)."""
    D = np.sqrt(np.mean(np.sum((r[I] - r[J]) ** 2, axis=2), axis=1))
    mag = 0.5 * (np.sum(gamma[I] ** 2, 1) + np.sum(gamma[J] ** 2, 1))
    smo = np.linalg.norm(gamma[J] - gamma[I], axis=1)
    return W_GEOM * D + W_MAG * mag + W_SMO * smo


def penalty(c, lam):
    """Extra cost for an allowed edge: lam*(1-c/5mm)^2 if 0<c<5mm, else 0 (c<=0 is rejected before this is called)."""
    c = np.asarray(c)
    return np.where(c < SAFE_GAP, lam * (1.0 - c / SAFE_GAP) ** 2, 0.0)


def build_adjacency(I, J, base, c, lam):
    """Undirected adjacency list with final cost = base + penalty; edges with c <= 0 are rejected."""
    N = int(max(I.max(), J.max())) + 1
    ok = c > 0.0
    w = base + penalty(c, lam)
    adj = [[] for _ in range(N)]
    for i, j, ww in zip(I[ok], J[ok], w[ok]):
        adj[i].append((int(j), float(ww))); adj[j].append((int(i), float(ww)))
    return adj


# ---------------------------------------------------------------- searches
def dijkstra(adj, start, goal):
    """Dijkstra with a priority queue ordered by g. Returns dict(path, cost, explored, pushes).
    explored = number of nodes removed from the queue and expanded (stale entries skipped; goal counted when removed)."""
    N = len(adj)
    g = [np.inf] * N; prev = [-1] * N; g[start] = 0.0
    pq = [(0.0, start)]; explored = 0; pushes = 1
    while pq:
        d, i = heapq.heappop(pq)
        if d > g[i]:
            continue                                   # stale entry
        explored += 1
        if i == goal:                                  # stop when the goal is REMOVED, not when discovered
            return _result(prev, g, start, goal, explored, pushes)
        for j, w in adj[i]:
            nd = d + w
            if nd < g[j]:
                g[j] = nd; prev[j] = i
                heapq.heappush(pq, (nd, j)); pushes += 1
    return dict(path=[], cost=np.inf, explored=explored, pushes=pushes, success=False)


def make_heuristic(r, gamma, goal):
    """h(n) = RMS distance(shape n, goal shape) + ||gamma_n - gamma_goal||   (computed lazily, cached)."""
    rg, gg = r[goal], gamma[goal]; cache = {}
    def h(n):
        v = cache.get(n)
        if v is None:
            v = rms_dist(r[n], rg) + float(np.linalg.norm(gamma[n] - gg)); cache[n] = v
        return v
    return h


def astar(adj, start, goal, h):
    """A*: priority queue ordered by f = g + h (heuristic weight 1). Same bookkeeping/stop rule as dijkstra()."""
    N = len(adj)
    g = [np.inf] * N; prev = [-1] * N; g[start] = 0.0
    pq = [(h(start), 0.0, start)]; explored = 0; pushes = 1
    while pq:
        f, gi, i = heapq.heappop(pq)
        if gi > g[i]:
            continue                                   # stale entry: a cheaper route to i was already stored
        explored += 1
        if i == goal:
            return _result(prev, g, start, goal, explored, pushes)
        for j, w in adj[i]:
            ng = gi + w
            if ng < g[j]:
                g[j] = ng; prev[j] = i
                heapq.heappush(pq, (ng + h(j), ng, j)); pushes += 1
    return dict(path=[], cost=np.inf, explored=explored, pushes=pushes, success=False)


def _result(prev, g, start, goal, explored, pushes):
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return dict(path=path[::-1], cost=g[goal], explored=explored, pushes=pushes, success=True)


def timed(fn, repeats=5):
    """Run fn() `repeats` times; return (result, median wall time in seconds)."""
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); res = fn(); ts.append(time.perf_counter() - t0)
    return res, float(np.median(ts)), ts


# ---------------------------------------------------------------- route metrics
def route_metrics(path, r, gamma, edge_c_lookup):
    tips = r[path, -1, :]
    tip_len = float(np.sum(np.linalg.norm(np.diff(tips, axis=0), axis=1)))
    gaps = [edge_c_lookup[(min(a, b), max(a, b))] for a, b in zip(path[:-1], path[1:])]
    return tip_len, gaps