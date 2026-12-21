import sys
if len(sys.argv) < 2:
    sys.argv.append('acm')

import os
import pickle
import numpy as np
import scipy.sparse as sp
import torch
from utils.load_data import load_acm, load_imdb, load_yelp, load_dblp

def sparse_tensor_to_scipy(sp_tensor):
    """将 torch 稀疏张量转换为 scipy.coo_matrix"""
    sp_tensor = sp_tensor.coalesce()
    indices = sp_tensor.indices().cpu().numpy()
    values = sp_tensor.values().cpu().numpy()
    shape = sp_tensor.shape
    return sp.coo_matrix((values, (indices[0], indices[1])), shape=shape)

def generate_acm_standard(root="./data/acm_standard"):
    os.makedirs(root, exist_ok=True)
    ratio = [20,40,60]
    type_num = [4019, 7167, 60]
    nei_index, feats, adjs, label, train, val, test = load_acm(ratio, type_num)
    # nei_index[0] 是 paper -> author 的稀疏张量
    # nei_index[1] 是 paper -> subject 的稀疏张量
    edge_pa = sparse_tensor_to_scipy(nei_index[0])
    edge_ap = edge_pa.T
    edge_ps = sparse_tensor_to_scipy(nei_index[1])
    edge_sp = edge_ps.T
    edges_dict = {"pa": edge_pa, "ap": edge_ap, "ps": edge_ps, "sp": edge_sp}
    num_paper = feats[1].shape[0]
    num_author = feats[0].shape[0]
    num_subject = feats[2].shape[0]
    meta = {
        "node_types": ["paper", "author", "subject"],
        "num_nodes": [num_paper, num_author, num_subject],
        "main_type": "paper",
        "metapath_defs": [("pa", "ap"), ("ps", "sp")],
    }
    with open(os.path.join(root, "edges.pkl"), "wb") as f:
        pickle.dump(edges_dict, f)
    with open(os.path.join(root, "meta_data.pkl"), "wb") as f:
        pickle.dump(meta, f)
    print("ACM standard files generated.")

def generate_imdb_standard(root="./data/imdb_standard"):
    os.makedirs(root, exist_ok=True)
    ratio = [20,40,60]
    type_num = [4275, 5432, 2083, 7313]
    nei_index, feats, adjs, label, train, val, test = load_imdb(ratio, type_num)
    # nei_index 顺序: [nei_a, nei_d, nei_k]  movie->actor, movie->director, movie->keyword
    edge_ma = sparse_tensor_to_scipy(nei_index[0])
    edge_am = edge_ma.T
    edge_md = sparse_tensor_to_scipy(nei_index[1])
    edge_dm = edge_md.T
    edge_mk = sparse_tensor_to_scipy(nei_index[2])
    edge_km = edge_mk.T
    edges_dict = {
        "ma": edge_ma, "am": edge_am,
        "md": edge_md, "dm": edge_dm,
        "mk": edge_mk, "km": edge_km,
    }
    num_movie = feats[0].shape[0]
    num_actor = feats[1].shape[0]
    num_director = feats[2].shape[0]
    num_keyword = feats[3].shape[0]
    meta = {
        "node_types": ["movie", "actor", "director", "keyword"],
        "num_nodes": [num_movie, num_actor, num_director, num_keyword],
        "main_type": "movie",
        "metapath_defs": [("ma", "am"), ("md", "dm"), ("mk", "km")],
    }
    with open(os.path.join(root, "edges.pkl"), "wb") as f:
        pickle.dump(edges_dict, f)
    with open(os.path.join(root, "meta_data.pkl"), "wb") as f:
        pickle.dump(meta, f)
    print("IMDB standard files generated.")

def generate_yelp_standard(root="./data/yelp_standard"):
    # Yelp 保持不变，从原始 edges.pkl 读取
    os.makedirs(root, exist_ok=True)
    ratio = [20,40,60]
    type_num = [0,0,0,0]
    nei_index, feats, adjs, label, train, val, test = load_yelp(ratio, type_num)
    import pickle as pkl
    data_path = "../data/yelp/"
    with open(data_path + "edges.pkl", "rb") as f:
        raw_edges = pkl.load(f)
    mapping = {'b-s': 'bs', 's-b': 'sb', 'b-l': 'bl', 'l-b': 'lb', 'b-u': 'bu', 'u-b': 'ub'}
    edges_dict = {}
    for old, new in mapping.items():
        if old in raw_edges:
            edges_dict[new] = raw_edges[old].tocoo()
    num_business = feats[0].shape[0]
    num_user = feats[1].shape[0]
    num_service = feats[2].shape[0]
    num_level = feats[3].shape[0]
    meta = {
        "node_types": ["business", "user", "service", "level"],
        "num_nodes": [num_business, num_user, num_service, num_level],
        "main_type": "business",
        "metapath_defs": [("bu", "ub"), ("bs", "sb"), ("bl", "lb")],
    }
    with open(os.path.join(root, "edges.pkl"), "wb") as f:
        pickle.dump(edges_dict, f)
    with open(os.path.join(root, "meta_data.pkl"), "wb") as f:
        pickle.dump(meta, f)
    print("Yelp standard files generated.")

def generate_dblp_standard(root="./data/dblp_standard"):
    os.makedirs(root, exist_ok=True)
    data_path = "../data/dblp/"

    # 1. 读取原始边文件 (假设格式: 每行 "src dst"，编号从0开始)
    def load_edges(filename, src_type, dst_type):
        edges = []
        with open(filename, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    src, dst = int(parts[0]), int(parts[1])
                    edges.append((src, dst))
        if not edges:
            return None
        src_max = max(e[0] for e in edges) + 1
        dst_max = max(e[1] for e in edges) + 1
        rows, cols = zip(*edges)
        return sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(src_max, dst_max))

    # 加载边
    edge_ap = load_edges(data_path + "pa.txt", "author", "paper")   # author -> paper
    edge_pa = edge_ap.T if edge_ap is not None else None            # paper -> author
    edge_pc = load_edges(data_path + "pc.txt", "paper", "conference")
    edge_cp = edge_pc.T if edge_pc is not None else None
    edge_pt = load_edges(data_path + "pt.txt", "paper", "term")
    edge_tp = edge_pt.T if edge_pt is not None else None

    if edge_ap is None or edge_pc is None or edge_pt is None:
        raise FileNotFoundError("Missing required edge files (pa.txt, pc.txt, pt.txt)")

    # 2. 获取节点数量
    # 从特征文件中读取节点数量（或者从边矩阵推断）
    # 加载特征以获取节点数
    a_feat = np.load(data_path + "a_feat.npz")
    p_feat = np.load(data_path + "p_feat.npz")
    t_feat = np.load(data_path + "t_feat.npz")
    # conference 特征通常没有，从 pc.txt 的最大索引推断
    if edge_pc is not None:
        num_conference = edge_pc.shape[1] if edge_pc.shape[1] > 0 else edge_cp.shape[0]
    else:
        num_conference = 0

    num_author = a_feat['arr_0'].shape[0] if 'arr_0' in a_feat else a_feat.shape[0]
    num_paper = p_feat['arr_0'].shape[0] if 'arr_0' in p_feat else p_feat.shape[0]
    num_term = t_feat['arr_0'].shape[0] if 'arr_0' in t_feat else t_feat.shape[0]

    # 3. 构建 edges_dict
    edges_dict = {
        "ap": edge_ap,
        "pa": edge_pa,
        "pc": edge_pc,
        "cp": edge_cp,
        "pt": edge_pt,
        "tp": edge_tp,
    }

    # 4. 构建 meta 信息
    meta = {
        "node_types": ["author", "paper", "conference", "term"],
        "num_nodes": [num_author, num_paper, num_conference, num_term],
        "main_type": "author",
        "metapath_defs": [
            ("ap", "pa"),                           # apa
            ("ap", "pc", "cp", "pa"),               # apcpa
            ("ap", "pt", "tp", "pa")                # aptpa
        ],
    }

    # 5. 保存文件
    with open(os.path.join(root, "edges.pkl"), "wb") as f:
        pickle.dump(edges_dict, f)
    with open(os.path.join(root, "meta_data.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print("DBLP standard files generated.")

if __name__ == "__main__":
    generate_acm_standard()
    generate_imdb_standard()
    generate_yelp_standard()
    generate_dblp_standard()   # 新增
    print("All standard files generated.")