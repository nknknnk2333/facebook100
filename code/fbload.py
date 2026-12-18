import os, pickle
import networkx as nx

DATA_DIR = os.environ.get("FB100_DIR", "../data")
ATTRS = ["student_fac", "gender", "major_index", "second_major", "dorm", "year", "high_school"]


def load(name, lcc=True, data_dir=None):
    data_dir = data_dir or DATA_DIR
    cache = os.path.join(data_dir, name + ".pkl")
    if os.path.exists(cache):
        G = pickle.load(open(cache, "rb"))
    else:
        G = nx.read_gml(os.path.join(data_dir, name + ".gml"), label="id")
        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        try:
            pickle.dump(G, open(cache, "wb"))
        except OSError:
            pass
    if lcc:
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return G


def list_networks(data_dir=None):
    data_dir = data_dir or DATA_DIR
    return sorted(f[:-4] for f in os.listdir(data_dir) if f.endswith(".gml"))


SELECTED = ["Caltech36", "Reed98", "Haverford76", "Simmons81", "Swarthmore42", "Amherst41", "Bowdoin47",
            "Hamilton46", "Trinity100", "USFCA72", "Johns Hopkins55", "MIT8", "William77"]
