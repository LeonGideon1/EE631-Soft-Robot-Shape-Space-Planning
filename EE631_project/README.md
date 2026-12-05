## Setup & Run Instructions

### 1. Environment & Dependencies
Ensure Python 3.10+ is installed along with the required scientific packages (PyTorch is **not** required):

```bash
pip install numpy scipy pandas scikit-learn matplotlib networkx

# EE631 Course Project – Case 9 (Student ID 25256064)
Start 87, goal 262, box centre (-21,-2,58) mm, lambda 1.7.

## Run (Python 3.10+; pip install numpy scipy scikit-learn pandas matplotlib networkx python-docx)

python run_original.py     # original example only
python run_case.py         # Case 9 only: results table + 6 figures (penalty, tip cloud, shapes, 3D routes, activations/gaps, bars)
python make_figures.py     # same 8 figures (runs the case first)
python extras.py           # failure demo, lambda sweep (route changes ~6.1), precomputed-heuristic timing
Add --save to write files instead (run_original.py --save -> results/original, run_case.py --save -> results/case9, extras.py --save).

planner.py (graph, 21-sample collision check, penalty, Dijkstra, A*), run_case.py, run_original.py, extras.py.
Reused from the authors (cite): original_repo/src/sdf_utils.py and the k-NN call of graph_utils.build_knn_graph.
Setup fixes for the original run: data path '/toy-data/' -> real folder; torch (only used for an unused seed) replaced by a stub. No repo file edited.
