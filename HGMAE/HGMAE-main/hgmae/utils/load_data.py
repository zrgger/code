import os
import pickle
import numpy as np
from collections import defaultdict
import scipy.sparse as sp
import torch as th
from sklearn.preprocessing import OneHotEncoder
from torch_geometric.data import HeteroData

data_folder = "data/"


def encode_onehot(labels):
    labels = labels.reshape(-1, 1)
    enc = OneHotEncoder()
    enc.fit(labels)
    labels_onehot = enc.transform(labels).toarray()
    return labels_onehot


def preprocess_features(features):
    """Row-normalize feature matrix and convert to tuple representation"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    if isinstance(features, np.ndarray):
        return features
    else:
        return features.todense()


def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = th.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = th.from_numpy(sparse_mx.data)
    shape = th.Size(sparse_mx.shape)
    return th.sparse.FloatTensor(indices, values, shape)


def process_data_in_pyg(neigs):
    d = defaultdict(dict)
    metapaths = []
    for mp_i, nei1 in enumerate(neigs):
        dst_array_concat = np.concatenate(nei1)
        src_array_concat = []
        for src_id, dst_array in enumerate(nei1):
            src_array_concat.extend([src_id] * len(dst_array))
        src_array_concat = np.array(src_array_concat)
        src_name = f"target"
        dst_name = f"dst_{mp_i}"
        relation = f"relation_{mp_i}"
        d[(src_name, relation + "-->", dst_name)]["edge_index"] = th.LongTensor(np.vstack([src_array_concat, dst_array_concat]))
        metapaths.append((src_name, relation + "-->", dst_name))
        d[(dst_name, "<--" + relation, src_name)]["edge_index"] = th.LongTensor(np.vstack([dst_array_concat, src_array_concat]))
        metapaths.append((dst_name, "<--" + relation, src_name))
    g = HeteroData(d)
    return g, metapaths


def load_acm(ratio, type_num):
    # The order of node types: 0 p 1 a 2 s
    path = data_folder + "acm/"
    label = np.load(path + "labels.npy").astype('int32')
    label = encode_onehot(label)
    nei_a = np.load(path + "nei_a.npy", allow_pickle=True)
    nei_s = np.load(path + "nei_s.npy", allow_pickle=True)
    feat_p = sp.load_npz(path + "p_feat.npz")
    feat_a = sp.eye(type_num[1])
    feat_s = sp.eye(type_num[2])
    pap = sp.load_npz(path + "pap.npz")
    psp = sp.load_npz(path + "psp.npz")
    pos = sp.load_npz(path + "pos.npz")
    train = [np.load(path + "train_" + str(i) + ".npy") for i in ratio]
    test = [np.load(path + "test_" + str(i) + ".npy") for i in ratio]
    val = [np.load(path + "val_" + str(i) + ".npy") for i in ratio]

    label = th.FloatTensor(label)
    nei_a = [th.LongTensor(i) for i in nei_a]
    nei_s = [th.LongTensor(i) for i in nei_s]
    feat_p = th.FloatTensor(preprocess_features(feat_p))
    feat_a = th.FloatTensor(preprocess_features(feat_a))
    feat_s = th.FloatTensor(preprocess_features(feat_s))
    pap = sparse_mx_to_torch_sparse_tensor(normalize_adj(pap))
    psp = sparse_mx_to_torch_sparse_tensor(normalize_adj(psp))
    pos = sparse_mx_to_torch_sparse_tensor(pos)
    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]
    return [nei_a, nei_s], [feat_p, feat_a, feat_s], [pap, psp], pos, label, train, val, test


def load_dblp(ratio, type_num):
    # The order of node types: 0 a 1 p 2 c 3 t
    path = data_folder + "dblp/"
    label = np.load(path + "labels.npy").astype('int32')
    label = encode_onehot(label)
    nei_p = np.load(path + "nei_p.npy", allow_pickle=True)
    feat_a = sp.load_npz(path + "a_feat.npz").astype("float32")
    feat_p = sp.eye(type_num[1])
    apa = sp.load_npz(path + "apa.npz")
    apcpa = sp.load_npz(path + "apcpa.npz")
    aptpa = sp.load_npz(path + "aptpa.npz")
    pos = sp.load_npz(path + "pos.npz")
    train = [np.load(path + "train_" + str(i) + ".npy") for i in ratio]
    test = [np.load(path + "test_" + str(i) + ".npy") for i in ratio]
    val = [np.load(path + "val_" + str(i) + ".npy") for i in ratio]

    label = th.FloatTensor(label)
    nei_p = [th.LongTensor(i) for i in nei_p]
    feat_p = th.FloatTensor(preprocess_features(feat_p))
    feat_a = th.FloatTensor(preprocess_features(feat_a))
    apa = sparse_mx_to_torch_sparse_tensor(normalize_adj(apa))
    apcpa = sparse_mx_to_torch_sparse_tensor(normalize_adj(apcpa))
    aptpa = sparse_mx_to_torch_sparse_tensor(normalize_adj(aptpa))
    pos = sparse_mx_to_torch_sparse_tensor(pos)
    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]
    return [nei_p], [feat_a, feat_p], [apa, apcpa, aptpa], pos, label, train, val, test


def load_aminer(ratio, type_num):
    # The order of node types: 0 p 1 a 2 r
    path = data_folder + "aminer/"
    label = np.load(path + "labels.npy").astype('int32')
    label = encode_onehot(label)
    nei_a = np.load(path + "nei_a.npy", allow_pickle=True)
    nei_r = np.load(path + "nei_r.npy", allow_pickle=True)
    # Because none of P, A or R has features, we assign one-hot encodings to all of them.
    feat_p = sp.eye(type_num[0])
    feat_a = sp.eye(type_num[1])
    feat_r = sp.eye(type_num[2])
    pap = sp.load_npz(path + "pap.npz")
    prp = sp.load_npz(path + "prp.npz")
    pos = sp.load_npz(path + "pos.npz")
    train = [np.load(path + "train_" + str(i) + ".npy") for i in ratio]
    test = [np.load(path + "test_" + str(i) + ".npy") for i in ratio]
    val = [np.load(path + "val_" + str(i) + ".npy") for i in ratio]

    label = th.FloatTensor(label)
    nei_a = [th.LongTensor(i) for i in nei_a]
    nei_r = [th.LongTensor(i) for i in nei_r]
    feat_p = th.FloatTensor(preprocess_features(feat_p))
    feat_a = th.FloatTensor(preprocess_features(feat_a))
    feat_r = th.FloatTensor(preprocess_features(feat_r))
    pap = sparse_mx_to_torch_sparse_tensor(normalize_adj(pap))
    prp = sparse_mx_to_torch_sparse_tensor(normalize_adj(prp))
    pos = sparse_mx_to_torch_sparse_tensor(pos)
    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]
    return [nei_a, nei_r], [feat_p, feat_a, feat_r], [pap, prp], pos, label, train, val, test


def load_freebase(ratio, type_num):
    # The order of node types: 0 m 1 d 2 a 3 w
    path = data_folder + "freebase/"
    label = np.load(path + "labels.npy").astype('int32')
    label = encode_onehot(label)
    nei_d = np.load(path + "nei_d.npy", allow_pickle=True)
    nei_a = np.load(path + "nei_a.npy", allow_pickle=True)
    nei_w = np.load(path + "nei_w.npy", allow_pickle=True)
    feat_m = sp.eye(type_num[0])
    feat_d = sp.eye(type_num[1])
    feat_a = sp.eye(type_num[2])
    feat_w = sp.eye(type_num[3])
    # Because none of M, D, A or W has features, we assign one-hot encodings to all of them.
    mam = sp.load_npz(path + "mam.npz")
    mdm = sp.load_npz(path + "mdm.npz")
    mwm = sp.load_npz(path + "mwm.npz")
    pos = sp.load_npz(path + "pos.npz")
    train = [np.load(path + "train_" + str(i) + ".npy") for i in ratio]
    test = [np.load(path + "test_" + str(i) + ".npy") for i in ratio]
    val = [np.load(path + "val_" + str(i) + ".npy") for i in ratio]

    label = th.FloatTensor(label)
    nei_d = [th.LongTensor(i) for i in nei_d]
    nei_a = [th.LongTensor(i) for i in nei_a]
    nei_w = [th.LongTensor(i) for i in nei_w]
    feat_m = th.FloatTensor(preprocess_features(feat_m))
    feat_d = th.FloatTensor(preprocess_features(feat_d))
    feat_a = th.FloatTensor(preprocess_features(feat_a))
    feat_w = th.FloatTensor(preprocess_features(feat_w))
    mam = sparse_mx_to_torch_sparse_tensor(normalize_adj(mam))
    mdm = sparse_mx_to_torch_sparse_tensor(normalize_adj(mdm))
    mwm = sparse_mx_to_torch_sparse_tensor(normalize_adj(mwm))
    pos = sparse_mx_to_torch_sparse_tensor(pos)
    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]
    return [nei_d, nei_a, nei_w], [feat_m, feat_d, feat_a, feat_w], [mdm, mam, mwm], pos, label, train, val, test



# ============================================================
# Extended loaders for IMDB / Yelp
# ============================================================
def _load_npz_or_npy(path):
    """Robustly load scipy sparse npz, normal npz, object npz/npy, or dense npy."""
    if path.endswith(".npz"):
        try:
            return sp.load_npz(path)
        except Exception:
            obj = np.load(path, allow_pickle=True)

            if isinstance(obj, np.ndarray):
                if obj.dtype == object:
                    try:
                        item = obj.item()
                        if sp.issparse(item):
                            return item
                        return np.asarray(item)
                    except Exception:
                        return obj
                return obj

            if hasattr(obj, "files"):
                try:
                    keys = obj.files

                    # scipy.sparse.save_npz format
                    if "format" in keys and "shape" in keys and "data" in keys:
                        fmt = obj["format"]
                        if isinstance(fmt, np.ndarray):
                            fmt = fmt.item()
                        if isinstance(fmt, bytes):
                            fmt = fmt.decode("utf-8")

                        shape = tuple(obj["shape"])

                        if fmt == "csr":
                            return sp.csr_matrix((obj["data"], obj["indices"], obj["indptr"]), shape=shape)
                        if fmt == "csc":
                            return sp.csc_matrix((obj["data"], obj["indices"], obj["indptr"]), shape=shape)
                        if fmt == "coo":
                            return sp.coo_matrix((obj["data"], (obj["row"], obj["col"])), shape=shape)
                        raise ValueError(f"Unsupported sparse format: {fmt}")

                    if "arr_0" in keys:
                        arr = obj["arr_0"]
                    else:
                        arr = obj[keys[0]]

                    if isinstance(arr, np.ndarray) and arr.dtype == object:
                        try:
                            item = arr.item()
                            if sp.issparse(item):
                                return item
                            return np.asarray(item)
                        except Exception:
                            return arr

                    return arr
                finally:
                    try:
                        obj.close()
                    except Exception:
                        pass

            return obj

    if path.endswith(".npy"):
        return np.load(path, allow_pickle=True)

    raise ValueError(f"Unsupported file type: {path}")


def _load_feature_by_candidates(path, candidates, fallback_num=None):
    """Load node features from several possible file names; fallback to identity features."""
    for name in candidates:
        fpath = os.path.join(path, name)
        if not os.path.exists(fpath):
            continue

        feat = _load_npz_or_npy(fpath)

        if sp.issparse(feat):
            feat = feat.astype("float32")
            return th.FloatTensor(preprocess_features(feat))

        if isinstance(feat, np.ndarray) and feat.dtype == object:
            try:
                item = feat.item()
                if sp.issparse(item):
                    return th.FloatTensor(preprocess_features(item.astype("float32")))
                feat = np.asarray(item)
            except Exception:
                pass

        feat = np.asarray(feat, dtype=np.float32)
        if feat.ndim == 1:
            feat = feat.reshape(-1, 1)
        return th.FloatTensor(preprocess_features(feat))

    if fallback_num is not None:
        print(f"[WARN] Feature file not found in {path}; use identity features with {fallback_num} nodes.")
        return th.FloatTensor(preprocess_features(sp.eye(fallback_num)))

    raise FileNotFoundError(f"Cannot find feature file in {path}, candidates={candidates}")


def _load_label(path):
    for name in ["labels.npy", "label.npy"]:
        fpath = os.path.join(path, name)
        if os.path.exists(fpath):
            label = np.load(fpath, allow_pickle=True).astype("int32")
            return label.squeeze()
    raise FileNotFoundError(f"Cannot find labels.npy or label.npy in {path}")


def _load_split_or_generate(path, ratio, label):
    """Load fixed train/val/test indices; generate splits if fixed files do not exist."""
    train_list, val_list, test_list = [], [], []

    def _to_index(arr):
        arr = np.asarray(arr)
        if arr.dtype == bool:
            return np.where(arr)[0].astype(np.int64)
        return arr.squeeze().astype(np.int64)

    all_exist = True
    for r in ratio:
        if not (
            os.path.exists(os.path.join(path, f"train_{r}.npy")) and
            os.path.exists(os.path.join(path, f"val_{r}.npy")) and
            os.path.exists(os.path.join(path, f"test_{r}.npy"))
        ):
            all_exist = False
            break

    if all_exist:
        for r in ratio:
            train = _to_index(np.load(os.path.join(path, f"train_{r}.npy"), allow_pickle=True))
            val = _to_index(np.load(os.path.join(path, f"val_{r}.npy"), allow_pickle=True))
            test = _to_index(np.load(os.path.join(path, f"test_{r}.npy"), allow_pickle=True))
            train_list.append(th.LongTensor(train))
            val_list.append(th.LongTensor(val))
            test_list.append(th.LongTensor(test))
        return train_list, val_list, test_list

    print("[WARN] Fixed split files not found. Generate train/val/test splits automatically.")
    rng = np.random.RandomState(0)
    num_nodes = label.shape[0]
    classes = np.unique(label)

    for r in ratio:
        train_idx = []
        for c in classes:
            cls_idx = np.where(label == c)[0]
            if len(cls_idx) < r:
                raise ValueError(f"Class {c} has only {len(cls_idx)} nodes, cannot sample {r} training nodes.")
            sampled = rng.choice(cls_idx, r, replace=False)
            train_idx.extend(sampled.tolist())

        train_idx = np.array(train_idx, dtype=np.int64)
        remain = np.setdiff1d(np.arange(num_nodes), train_idx)
        val_size = min(1000, max(1, len(remain) // 2))
        val_idx = rng.choice(remain, val_size, replace=False)
        test_idx = np.setdiff1d(remain, val_idx)

        train_list.append(th.LongTensor(train_idx))
        val_list.append(th.LongTensor(val_idx))
        test_list.append(th.LongTensor(test_idx))

    return train_list, val_list, test_list


def _nei_to_bipartite(nei, src_num, dst_num):
    rows, cols = [], []
    for src, dsts in enumerate(nei):
        dsts = np.asarray(dsts).reshape(-1)
        for dst in dsts:
            dst = int(dst)
            if 0 <= src < src_num and 0 <= dst < dst_num:
                rows.append(src)
                cols.append(dst)
    data = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(src_num, dst_num))


def _bipartite_to_nei(mat):
    mat = mat.tocsr()
    nei = []
    for i in range(mat.shape[0]):
        start, end = mat.indptr[i], mat.indptr[i + 1]
        nei.append(th.LongTensor(mat.indices[start:end]))
    return nei


def _load_nei_or_mat(path, nei_names, mat_names, src_num, dst_num):
    for name in nei_names:
        fpath = os.path.join(path, name)
        if os.path.exists(fpath):
            nei = np.load(fpath, allow_pickle=True)
            mat = _nei_to_bipartite(nei, src_num, dst_num)
            return mat, _bipartite_to_nei(mat)

    for name in mat_names:
        fpath = os.path.join(path, name)
        if not os.path.exists(fpath):
            continue

        raw = _load_npz_or_npy(fpath)
        if sp.issparse(raw):
            mat = raw.tocsr()
        else:
            raw = np.asarray(raw)
            if raw.ndim == 2 and raw.shape[1] == 2:
                rows = raw[:, 0].astype(np.int64)
                cols = raw[:, 1].astype(np.int64)
                data = np.ones(len(rows), dtype=np.float32)
                mat = sp.csr_matrix((data, (rows, cols)), shape=(src_num, dst_num))
            else:
                mat = sp.csr_matrix(raw)

        if mat.shape == (dst_num, src_num):
            mat = mat.T
        if mat.shape != (src_num, dst_num):
            raise ValueError(f"{name} shape={mat.shape}, expected {(src_num, dst_num)}")

        mat = mat.tocsr()
        return mat, _bipartite_to_nei(mat)

    raise FileNotFoundError(f"Cannot find neighbor or matrix file in {path}")


def _make_pos_from_mps(mps):
    pos = None
    for mp in mps:
        cur = mp.copy().astype(np.float32)
        cur.data[:] = 1.0
        pos = cur if pos is None else pos + cur
    pos.data[:] = 1.0
    pos.setdiag(0)
    pos.eliminate_zeros()
    return pos


def load_imdb(ratio, type_num):
    # The order of node types: 0 movie, 1 actor, 2 director
    path = data_folder + "imdb/"

    label_raw = _load_label(path)
    label = encode_onehot(label_raw)

    num_movie = len(label_raw)
    num_actor = type_num[1]
    num_director = type_num[2]

    feat_m = _load_feature_by_candidates(
        path,
        ["features_movie.npy", "m_feat.npz", "m_feat.npy", "movie_feat.npy", "features_0.npz", "features_0.npy"],
        fallback_num=num_movie,
    )
    feat_a = _load_feature_by_candidates(
        path,
        ["features_1.npz", "features_1.npy", "a_feat.npz", "a_feat.npy", "actor_feat.npz", "actor_feat.npy"],
        fallback_num=num_actor,
    )
    feat_d = _load_feature_by_candidates(
        path,
        ["features_2.npz", "features_2.npy", "d_feat.npz", "d_feat.npy", "director_feat.npz", "director_feat.npy"],
        fallback_num=num_director,
    )

    num_movie = feat_m.shape[0]
    num_actor = feat_a.shape[0]
    num_director = feat_d.shape[0]

    ma_mat, nei_a = _load_nei_or_mat(
        path,
        nei_names=["nei_a.npy", "nei_actor.npy"],
        mat_names=["ma.npz", "m_a.npz", "movie_actor.npz", "movie-actor.npz"],
        src_num=num_movie,
        dst_num=num_actor,
    )

    md_mat, nei_d = _load_nei_or_mat(
        path,
        nei_names=["nei_d.npy", "nei_director.npy"],
        mat_names=["md.npz", "m_d.npz", "movie_director.npz", "movie-director.npz"],
        src_num=num_movie,
        dst_num=num_director,
    )

    mam_path = os.path.join(path, "mam.npz")
    mdm_path = os.path.join(path, "mdm.npz")

    if os.path.exists(mam_path):
        mam = _load_npz_or_npy(mam_path)
        if not sp.issparse(mam):
            mam = sp.csr_matrix(mam)
    else:
        mam = ma_mat @ ma_mat.T

    if os.path.exists(mdm_path):
        mdm = _load_npz_or_npy(mdm_path)
        if not sp.issparse(mdm):
            mdm = sp.csr_matrix(mdm)
    else:
        mdm = md_mat @ md_mat.T

    pos_path = os.path.join(path, "pos.npz")
    if os.path.exists(pos_path):
        pos = _load_npz_or_npy(pos_path)
        if not sp.issparse(pos):
            pos = sp.csr_matrix(pos)
    else:
        pos = _make_pos_from_mps([mam, mdm])

    train, val, test = _load_split_or_generate(path, ratio, label_raw)

    label = th.FloatTensor(label)
    mam = sparse_mx_to_torch_sparse_tensor(normalize_adj(mam))
    mdm = sparse_mx_to_torch_sparse_tensor(normalize_adj(mdm))
    pos = sparse_mx_to_torch_sparse_tensor(pos)

    print("IMDB loaded.")
    print("movie feature:", feat_m.shape)
    print("actor feature:", feat_a.shape)
    print("director feature:", feat_d.shape)
    print("movie-actor edges:", ma_mat.nnz)
    print("movie-director edges:", md_mat.nnz)

    return [nei_a, nei_d], [feat_m, feat_a, feat_d], [mam, mdm], pos, label, train, val, test


def load_yelp(ratio, type_num):
    # The order of node types: 0 business, 1 user, 2 service, 3 location.
    # This loader uses business-user and business-service relations.
    path = data_folder + "yelp/"

    label_raw = _load_label(path)
    label = encode_onehot(label_raw)

    feat_b = _load_feature_by_candidates(
        path,
        ["features_0.npz", "features_0.npy", "b_feat.npz", "b_feat.npy", "business_feat.npz"],
        fallback_num=type_num[0],
    )
    feat_u = _load_feature_by_candidates(
        path,
        ["features_1.npz", "features_1.npy", "u_feat.npz", "u_feat.npy", "user_feat.npz"],
        fallback_num=type_num[1],
    )
    feat_s = _load_feature_by_candidates(
        path,
        ["features_2.npz", "features_2.npy", "s_feat.npz", "s_feat.npy", "service_feat.npz"],
        fallback_num=type_num[2],
    )

    num_b = feat_b.shape[0]
    num_u = feat_u.shape[0]
    num_s = feat_s.shape[0]

    edges_path = os.path.join(path, "edges.pkl")
    if not os.path.exists(edges_path):
        raise FileNotFoundError(f"Yelp needs edges.pkl, but not found: {edges_path}")

    with open(edges_path, "rb") as f:
        edges = pickle.load(f)

    meta_path = os.path.join(path, "meta_data.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        node_types = meta["types"]
    else:
        node_types = ["b", "u", "s", "l"]

    node_counts = {"b": num_b, "u": num_u, "s": num_s}
    node_counts["l"] = type_num[3] if len(type_num) >= 4 else 0

    offsets = {}
    cur = 0
    for t in node_types:
        offsets[t] = cur
        cur += node_counts.get(t, 0)
    total_nodes = cur

    print("Yelp node types:", node_types)
    print("Yelp offsets:", offsets)
    print("Yelp total nodes:", total_nodes)
    print("Yelp edge keys:", list(edges.keys()))

    def _extract_global_or_local(mat, src_name, dst_name):
        if not sp.issparse(mat):
            mat = sp.csr_matrix(mat)

        src_num = node_counts[src_name]
        dst_num = node_counts[dst_name]

        # Global adjacency matrix, e.g. 3913 x 3913.
        if mat.shape == (total_nodes, total_nodes):
            rows, cols = mat.nonzero()
            src_start, src_end = offsets[src_name], offsets[src_name] + src_num
            dst_start, dst_end = offsets[dst_name], offsets[dst_name] + dst_num

            valid = (
                (rows >= src_start) & (rows < src_end) &
                (cols >= dst_start) & (cols < dst_end)
            )

            rows = rows[valid] - src_start
            cols = cols[valid] - dst_start
            data = np.ones(len(rows), dtype=np.float32)
            return sp.csr_matrix((data, (rows, cols)), shape=(src_num, dst_num))

        # Local matrix: src x dst.
        if mat.shape == (src_num, dst_num):
            return mat.tocsr()

        # Local matrix: dst x src.
        if mat.shape == (dst_num, src_num):
            return mat.T.tocsr()

        raise ValueError(
            f"Cannot parse edge matrix {src_name}->{dst_name}, "
            f"shape={mat.shape}, expected global {(total_nodes, total_nodes)} or local {(src_num, dst_num)}"
        )

    def _get_relation(src_name, dst_name):
        direct_key = f"{src_name}-{dst_name}"
        reverse_key = f"{dst_name}-{src_name}"

        if direct_key in edges:
            mat = _extract_global_or_local(edges[direct_key], src_name, dst_name)
            if mat.nnz > 0:
                return mat

        if reverse_key in edges:
            mat = _extract_global_or_local(edges[reverse_key], dst_name, src_name)
            if mat.nnz > 0:
                return mat.T.tocsr()

        raise FileNotFoundError(f"Cannot find relation {src_name}-{dst_name} or {dst_name}-{src_name} in edges.pkl")

    bu_mat = _get_relation("b", "u")
    bs_mat = _get_relation("b", "s")

    nei_u = _bipartite_to_nei(bu_mat)
    nei_s = _bipartite_to_nei(bs_mat)

    bub_path = os.path.join(path, "bub.npz")
    bsb_path = os.path.join(path, "bsb.npz")

    if os.path.exists(bub_path):
        bub = _load_npz_or_npy(bub_path)
        if not sp.issparse(bub):
            bub = sp.csr_matrix(bub)
    else:
        bub = bu_mat @ bu_mat.T

    if os.path.exists(bsb_path):
        bsb = _load_npz_or_npy(bsb_path)
        if not sp.issparse(bsb):
            bsb = sp.csr_matrix(bsb)
    else:
        bsb = bs_mat @ bs_mat.T

    pos_path = os.path.join(path, "pos.npz")
    if os.path.exists(pos_path):
        pos = _load_npz_or_npy(pos_path)
        if not sp.issparse(pos):
            pos = sp.csr_matrix(pos)
    else:
        pos = _make_pos_from_mps([bub, bsb])

    train, val, test = _load_split_or_generate(path, ratio, label_raw)

    label = th.FloatTensor(label)
    bub = sparse_mx_to_torch_sparse_tensor(normalize_adj(bub))
    bsb = sparse_mx_to_torch_sparse_tensor(normalize_adj(bsb))
    pos = sparse_mx_to_torch_sparse_tensor(pos)

    print("Yelp loaded.")
    print("business feature:", feat_b.shape)
    print("user feature:", feat_u.shape)
    print("service feature:", feat_s.shape)
    print("business-user edges:", bu_mat.nnz)
    print("business-service edges:", bs_mat.nnz)

    return [nei_u, nei_s], [feat_b, feat_u, feat_s], [bub, bsb], pos, label, train, val, test


def load_data(dataset, ratio, type_num):
    if dataset == "acm":
        data = load_acm(ratio, type_num)
    elif dataset == "dblp":
        data = load_dblp(ratio, type_num)
    elif dataset == "aminer":
        data = load_aminer(ratio, type_num)
    elif dataset == "freebase":
        data = load_freebase(ratio, type_num)
    elif dataset == "imdb":
        data = load_imdb(ratio, type_num)
    elif dataset == "yelp":
        data = load_yelp(ratio, type_num)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    g, metapaths = process_data_in_pyg(data[0])
    return data, g, metapaths
