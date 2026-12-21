import numpy as np
import scipy.sparse as sp
import torch as th
from sklearn.preprocessing import OneHotEncoder
 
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
    return features.todense()

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = th.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = th.from_numpy(sparse_mx.data)
    shape = th.Size(sparse_mx.shape)
    return th.sparse.FloatTensor(indices, values, shape)


def load_acm(ratio, type_num):
    path = "../data/acm/"
    label = np.load(path + "labels.npy").astype('int32')
    label = encode_onehot(label)
    
    nei_a  = sp.load_npz(path + "nei_a.npz")
    nei_s = sp.load_npz(path + "nei_s.npz")
    feat_p = sp.load_npz(path + "p_feat.npz")
    feat_a = sp.load_npz(path + "a_feat.npz")
    feat_s = sp.eye(type_num[2])
    pap = sp.load_npz(path + "pap.npz")
    psp = sp.load_npz(path + "psp.npz")
    train = [np.load(path + "train_" + str(i) + ".npy") for i in ratio]
    test = [np.load(path + "test_" + str(i) + ".npy") for i in ratio]
    val = [np.load(path + "val_" + str(i) + ".npy") for i in ratio]

    label = th.FloatTensor(label)
    nei_a = sparse_mx_to_torch_sparse_tensor(nei_a)
    nei_s = sparse_mx_to_torch_sparse_tensor(nei_s)
    feat_p = th.FloatTensor(preprocess_features(feat_p))
    feat_a = th.FloatTensor(preprocess_features(feat_a))
    feat_s = th.FloatTensor(preprocess_features(feat_s))

    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]

    return [nei_a, nei_s], [feat_p, feat_a, feat_s], [pap, psp], label, train, val, test


def load_dblp(ratio, type_num):
    path = "../data/dblp/"
    label = np.load(path + "labels.npy").astype('int32')
    label = encode_onehot(label)
    feat_a = sp.load_npz(path + "a_feat.npz").astype("float32")
    feat_p = sp.load_npz(path + "p_feat.npz").astype("float32")
    feat_c = sp.eye(type_num[3])
    feat_t = np.load(path+"t_feat.npz")

    nei_ap = sp.load_npz(path + "nei_ap.npz")
    nei_apc = sp.load_npz(path + "nei_apc.npz")
    nei_apcp = sp.load_npz(path + "nei_apcp.npz")
    nei_apt = sp.load_npz(path + "nei_apt.npz")
    nei_aptp = sp.load_npz(path + "nei_aptp.npz")

    apa = sp.load_npz(path + "apa.npz")  
    apcpa = sp.load_npz(path + "apcpa.npz")
    aptpa = sp.load_npz(path + "aptpa.npz") 

    train = [np.load(path + "train_" + str(i) + ".npy") for i in ratio]
    test = [np.load(path + "test_" + str(i) + ".npy") for i in ratio]
    val = [np.load(path + "val_" + str(i) + ".npy") for i in ratio]
    
    label = th.FloatTensor(label)

    nei_ap = sparse_mx_to_torch_sparse_tensor(nei_ap)
    nei_apc = sparse_mx_to_torch_sparse_tensor(nei_apc)
    nei_apcp = sparse_mx_to_torch_sparse_tensor(nei_apcp)
    nei_apt = sparse_mx_to_torch_sparse_tensor(nei_apt)
    nei_aptp = sparse_mx_to_torch_sparse_tensor(nei_aptp)
        
    feat_p = th.FloatTensor(preprocess_features(feat_p))
    feat_a = th.FloatTensor(preprocess_features(feat_a))
    feat_t = th.FloatTensor(feat_t)
    feat_c = th.FloatTensor(preprocess_features(feat_c))

    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]

    return [nei_ap, nei_apc, nei_apcp, nei_apt, nei_aptp], [feat_a, feat_p, feat_t, feat_c], [apa, apcpa, aptpa], label, train, val, test


def load_aminer(ratio, type_num):
    path = "../data/aminer/"
    label = np.load(path + "labels.npy").astype('int32')
    label = encode_onehot(label)
    nei_a = sp.load_npz(path + "nei_a.npz")
    nei_r = sp.load_npz(path+ "nei_r.npz")
 
    feat_p_pap = np.load(path + "feat_p_pap.w1000.l100.npy").astype('float')
    feat_p_prp = np.load(path + "feat_p_prp.w1000.l100.npy").astype('float')
    feat_a = np.load(path + "feat_a.w1000.l100.npy").astype('float')
    feat_r = np.load(path + "feat_r.w1000.l100.npy").astype('float')

    feat_p = th.stack((th.FloatTensor(feat_p_pap),th.FloatTensor(feat_p_prp)))
    feat_a = th.FloatTensor(feat_a)
    feat_r = th.FloatTensor(feat_r)

    pap = sp.load_npz(path + "pap.npz")
    prp = sp.load_npz(path + "prp.npz")
    train = [np.load(path + "train_" + str(i) + ".npy") for i in ratio]
    test = [np.load(path + "test_" + str(i) + ".npy") for i in ratio]
    val = [np.load(path + "val_" + str(i) + ".npy") for i in ratio]

    label = th.FloatTensor(label)
    nei_a = sparse_mx_to_torch_sparse_tensor(nei_a)
    nei_r = sparse_mx_to_torch_sparse_tensor(nei_r)

    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]
    return [nei_a, nei_r], [feat_p, feat_a, feat_r], [pap, prp], label, train, val, test



def load_imdb(ratio, type_num):
    # m a d k
    # 4275 5432 2083 7313
    path = "../data/imdb/"    
    label = np.load(path + "labels.npy").astype('int32')
    label = encode_onehot(label)
    label = th.FloatTensor(label)

    feat_m = sp.load_npz(path + "m_feat.npz").astype("float32")
    feat_a = sp.eye(type_num[1])
    feat_d = sp.eye(type_num[2])
    feat_k = sp.eye(type_num[3])

    nei_a = sp.load_npz(path + "nei_a.npz")
    nei_d = sp.load_npz(path + "nei_d.npz")
    nei_k = sp.load_npz(path + "nei_k.npz")
    nei_a = sparse_mx_to_torch_sparse_tensor(nei_a)
    nei_d = sparse_mx_to_torch_sparse_tensor(nei_d)
    nei_k = sparse_mx_to_torch_sparse_tensor(nei_k)

    mam = sp.load_npz(path + 'mam.npz')
    mdm = sp.load_npz(path + 'mdm.npz')
    mkm = sp.load_npz(path + 'mkm.npz')


    train = [np.load(path + "train_" + str(i) + ".npy") for i in ratio]
    test = [np.load(path + "test_" + str(i) + ".npy") for i in ratio]
    val = [np.load(path + "val_" + str(i) + ".npy") for i in ratio]

    feat_m = th.FloatTensor(preprocess_features(feat_m))
    feat_a = th.FloatTensor(preprocess_features(feat_a))
    feat_d = th.FloatTensor(preprocess_features(feat_d))
    feat_k = th.FloatTensor(preprocess_features(feat_k))

    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]
    return [nei_a, nei_d, nei_k], [feat_m, feat_a, feat_d, feat_k], [mam, mdm, mkm], label, train, val, test

def load_yelp(ratio, type_num):
    import pickle
    import scipy.sparse as sp
    import numpy as np
    import torch as th
    from sklearn.preprocessing import OneHotEncoder
    from utils.load_data import sparse_mx_to_torch_sparse_tensor

    path = "../data/yelp/"

    # 1. 标签
    label = np.load(path + "labels.npy").astype('int32')
    if label.ndim == 1:
        enc = OneHotEncoder()
        label = enc.fit_transform(label.reshape(-1, 1)).toarray()
    label = th.FloatTensor(label)

    # 2. 特征
    feats = []
    for i in range(4):
        feat = sp.load_npz(path + f"features_{i}.npz").astype("float32")
        rowsum = np.array(feat.sum(1)).flatten()
        r_inv = np.power(rowsum, -1)
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        feat = r_mat_inv.dot(feat).todense()
        feats.append(th.FloatTensor(feat))
    feat_b, feat_u, feat_s, feat_l = feats
    num_b = feat_b.shape[0]
    num_u = feat_u.shape[0]
    num_s = feat_s.shape[0]
    num_l = feat_l.shape[0]

    # 3. 元数据
    with open(path + "meta_data.pkl", "rb") as f:
        meta = pickle.load(f)
    gid2node = meta['gid2node']

    type_gids = {'business': [], 'user': [], 'service': [], 'level': []}
    for gid, nt in gid2node.items():
        if nt in type_gids:
            type_gids[nt].append(gid)
    global_to_local = {}
    for nt, gids in type_gids.items():
        for local_idx, gid in enumerate(gids):
            global_to_local[gid] = (nt, local_idx)

    # 4. 边
    with open(path + "edges.pkl", "rb") as f:
        edges = pickle.load(f)

    def extract_submatrix(sp_mat, src_type, dst_type):
        if sp_mat is None:
            return sp.coo_matrix((0,0))
        sp_mat = sp_mat.tocoo()
        rows, cols = sp_mat.row, sp_mat.col
        src_list, dst_list = [], []
        for r, c in zip(rows, cols):
            if r not in global_to_local or c not in global_to_local:
                continue
            src_nt, src_local = global_to_local[r]
            dst_nt, dst_local = global_to_local[c]
            if src_nt == src_type and dst_nt == dst_type:
                src_list.append(src_local)
                dst_list.append(dst_local)
        if len(src_list) == 0:
            return sp.coo_matrix((len(type_gids[src_type]), len(type_gids[dst_type])))
        return sp.coo_matrix((np.ones(len(src_list)), (src_list, dst_list)),
                             shape=(len(type_gids[src_type]), len(type_gids[dst_type])))

    bu = extract_submatrix(edges.get('b-u', None), 'business', 'user')
    ub = extract_submatrix(edges.get('u-b', None), 'user', 'business')
    bs = extract_submatrix(edges.get('b-s', None), 'business', 'service')
    sb = extract_submatrix(edges.get('s-b', None), 'service', 'business')
    bl = extract_submatrix(edges.get('b-l', None), 'business', 'level')
    lb = extract_submatrix(edges.get('l-b', None), 'level', 'business')

    if bu.shape != (num_b, num_u):
        bu = sp.coo_matrix((num_b, num_u))
    if bs.shape != (num_b, num_s):
        bs = sp.coo_matrix((num_b, num_s))
    if bl.shape != (num_b, num_l):
        bl = sp.coo_matrix((num_b, num_l))

    def metapath_product(mat1, mat2, shape):
        if mat1.nnz == 0 or mat2.nnz == 0:
            return sp.coo_matrix(shape)
        prod = mat1.dot(mat2).tocoo()
        prod.setdiag(0)
        prod.eliminate_zeros()
        return prod

    bub = metapath_product(bu, ub, (num_b, num_b))
    bsb = metapath_product(bs, sb, (num_b, num_b))
    blb = metapath_product(bl, lb, (num_b, num_b))

    def to_torch_sparse(mat):
        if mat.nnz == 0:
            indices = th.LongTensor([[0], [0]])
            values = th.FloatTensor([0.0])
            return th.sparse_coo_tensor(indices, values, mat.shape)
        mat = mat.tocoo()
        indices = th.LongTensor(np.vstack((mat.row, mat.col)))
        values = th.FloatTensor(mat.data)
        return th.sparse_coo_tensor(indices, values, mat.shape)

    nei_index = [to_torch_sparse(bu), to_torch_sparse(bs), to_torch_sparse(bl)]
    adjs = [bub, bsb, blb]

    # 5. 划分
    train = [np.load(path + f"train_{i}.npy") for i in ratio]
    test = [np.load(path + f"test_{i}.npy") for i in ratio]
    val = [np.load(path + f"val_{i}.npy") for i in ratio]
    train = [th.LongTensor(i) for i in train]
    val = [th.LongTensor(i) for i in val]
    test = [th.LongTensor(i) for i in test]

    feats = [feat_b, feat_u, feat_s, feat_l]
    return nei_index, feats, adjs, label, train, val, test
def load_data(dataset, ratio, type_num):
    if dataset == "acm":
        data = load_acm(ratio, type_num)
    elif dataset == "dblp":
        data = load_dblp(ratio, type_num)
    elif dataset == "aminer":
        data = load_aminer(ratio, type_num)
    elif dataset == "imdb":
        data = load_imdb(ratio, type_num)
    elif dataset == "yelp":          # 新增
        data = load_yelp(ratio, type_num)
    return data