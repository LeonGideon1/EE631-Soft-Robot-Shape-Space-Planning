"""extras.py -- (1) failure-handling demo, (2) lambda sweep for route change, (3) A* timing with pre-computed heuristic. Case 9."""
import json, numpy as np, time
from planner import *
case=9; sid,start,goal,cmm,lam0=CASES[case]; centre=np.array(cmm)/1e3
r,gamma=load_data(); I,J=knn_edges(r); c=edge_gaps(r,I,J,centre); base=base_costs(r,gamma,I,J)
out={}
# (1) failure: put the box on the start shape's tip region so the start shape collides -> every incident edge rejected
bad=r[start,60]            # a point on the start arm
cE=edge_gaps(r,I,J,bad)
adj=build_adjacency(I,J,base,cE,lam0)
d=dijkstra(adj,start,goal); a=astar(adj,start,goal,make_heuristic(r,gamma,goal))
out['failure_demo']=dict(box_centre_mm=(bad*1e3).tolist(),start_degree=len(adj[start]),dijkstra_success=d['success'],astar_success=a['success'],
   dijkstra_explored=d['explored'],astar_explored=a['explored'])
# original repo function on the same graph returns [goal] instead of []
import importlib, types
sys.modules['torch']=types.SimpleNamespace(manual_seed=lambda s:None)
sys.path.insert(0, REPO); import src.graph_utils as graph_utils
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): orig=graph_utils.dijkstra_shortest_path(start,goal,adj)
out['failure_demo']['original_repo_returns']=orig
# (2) lambda sweep
adj0=build_adjacency(I,J,base,c,0.0); ref=dijkstra(adj0,start,goal)['path']; sweep=[]; prev=ref
for lam in np.arange(0,40.01,0.1):
    p=dijkstra(build_adjacency(I,J,base,c,lam),start,goal)
    if p['path']!=prev: sweep.append(dict(lam=round(float(lam),2),path=p['path'],cost=p['cost'],min_gap=min(c[(I==min(a,b))&(J==max(a,b))][0] for a,b in zip(p['path'][:-1],p['path'][1:]))*1e3)); prev=p['path']
out['route_changes']=sweep
# (3) A* with pre-computed vectorised heuristic
adj1=build_adjacency(I,J,base,c,lam0)
def pre():
    D=np.sqrt(np.mean(np.sum((r-r[goal])**2,axis=2),axis=1))+np.linalg.norm(gamma-gamma[goal],axis=1); return D
_,t_pre,_=timed(pre,5); H=pre()
_,t_a,_=timed(lambda: astar(adj1,start,goal,lambda n:H[n]),5); _,t_d,_=timed(lambda: dijkstra(adj1,start,goal),5)
out['precomputed_h']=dict(h_precompute_ms=t_pre*1e3,astar_search_ms=t_a*1e3,dijkstra_ms=t_d*1e3)
import sys
if '--save' in sys.argv: json.dump(out,open('results/case9/extras.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
