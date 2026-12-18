# NET 4103/7431 Homework — Facebook100

Code for the homework of the course *Network Science and Graph Learning* (Télécom SudParis), using the Facebook100 dataset.

Author: Jiayin LI

## Structure

```
code/
  fbload.py                      load a network from a .gml file (largest connected component)
  q2_basic_analysis.py           Q2: degree distribution, clustering, density, degree vs clustering
  q3_assortativity.py            Q3: assortativity of 5 attributes on all FB100 networks
  linkpred.py                    Q4: LinkPrediction base class, Common Neighbors, Jaccard, Adamic/Adar (own implementation)
  q4_link_prediction.py          Q4 (c, d): evaluation with removed edges, precision@k / recall@k / AUC
  gnn_lp.py                      Q4 (e): GraphSAGE-style GNN link predictor in PyTorch
  q4e_gnn_link_prediction.py     Q4 (e): GNN vs topological metrics
  q5_semi_supervised.py          Q5: GCN (Kipf & Welling) and label propagation, attribute recovery
  q5_report.py                   Q5: tables and figure from the saved results
  q6_communities.py              Q6: community detection (Louvain, label propagation) vs student attributes
notebooks/
  run_all_colab.ipynb            runs everything in Google Colab
figures/                         all figures used in the report
results/                         CSV files with all the numbers
```

## Data

The dataset is not included (207 MB). Download `fb100_gml.zip` from the course page, unzip it, and put the `.gml` files in a folder `data/` next to `code/`, or set the environment variable `FB100_DIR` to the folder.

## Run

```
pip install networkx numpy scipy pandas matplotlib scikit-learn torch
cd code
python q2_basic_analysis.py
python q3_assortativity.py
python q4_link_prediction.py
python q4e_gnn_link_prediction.py
python q5_semi_supervised.py Caltech36 "Johns Hopkins55"
python q5_report.py
python q6_communities.py
```

The link prediction metrics are implemented from scratch (no NetworkX link prediction functions). The GNN models use plain PyTorch with sparse matrices (no PyTorch Geometric).
