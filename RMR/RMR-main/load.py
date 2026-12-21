import torch
import numpy as np
import scipy.sparse as sp
from torch_geometric.datasets import IMDB
from torch_geometric.data import HeteroData
import pickle


def sample_per_class(random_state, labels, num_examples_per_class, forbidden_indices=None):
    num_samples = labels.shape[0]
    num_classes = labels.max() + 1
    sample_indices_per_class = {index: [] for index in range(num_classes)}

    # get indices sorted by class
    for class_index in range(num_classes):
        for sample_index in range(num_samples):
            if labels[sample_index] == class_index:
                if forbidden_indices is None or sample_index not in forbidden_indices:
                    sample_indices_per_class[class_index].append(sample_index)

    # get specified number of indices for each class
    return np.concatenate(
        [random_state.choice(sample_indices_per_class[class_index], num_examples_per_class, replace=False)
         for class_index in range(len(sample_indices_per_class))
         ])


def get_train_val_test_split(random_state,
                             labels,
                             train_examples_per_class=None, val_examples_per_class=None,
                             test_examples_per_class=None,
                             train_size=None, val_size=None, test_size=None):
    num_samples = labels.shape[0]
    num_classes = labels.max() + 1
    remaining_indices = list(range(num_samples))

    if train_examples_per_class is not None:
        train_indices = sample_per_class(
            random_state, labels, train_examples_per_class)
    else:
        # select train examples with no respect to class distribution
        train_indices = random_state.choice(
            remaining_indices, train_size, replace=False)

    if val_examples_per_class is not None:
        val_indices = sample_per_class(
            random_state, labels, val_examples_per_class, forbidden_indices=train_indices)
    else:
        remaining_indices = np.setdiff1d(remaining_indices, train_indices)
        val_indices = random_state.choice(
            remaining_indices, val_size, replace=False)

    forbidden_indices = np.concatenate((train_indices, val_indices))
    if test_examples_per_class is not None:
        test_indices = sample_per_class(random_state, labels, test_examples_per_class,
                                        forbidden_indices=forbidden_indices)
    elif test_size is not None:
        remaining_indices = np.setdiff1d(remaining_indices, forbidden_indices)
        test_indices = random_state.choice(
            remaining_indices, test_size, replace=False)
    else:
        test_indices = np.setdiff1d(remaining_indices, forbidden_indices)

    # assert that there are no duplicates in sets
    assert len(set(train_indices)) == len(train_indices)
    assert len(set(val_indices)) == len(val_indices)
    assert len(set(test_indices)) == len(test_indices)
    # assert sets are mutually exclusive
    assert len(set(train_indices) - set(val_indices)
               ) == len(set(train_indices))
    assert len(set(train_indices) - set(test_indices)
               ) == len(set(train_indices))
    assert len(set(val_indices) - set(test_indices)) == len(set(val_indices))
    if test_size is None and test_examples_per_class is None:
        # all indices must be part of the split
        assert len(np.concatenate(
            (train_indices, val_indices, test_indices))) == num_samples

    if train_examples_per_class is not None:
        train_labels = labels[train_indices]
        train_sum = np.sum(train_labels, axis=0)
        # assert all classes have equal cardinality
        assert np.unique(train_sum).size == 1

    if val_examples_per_class is not None:
        val_labels = labels[val_indices]
        val_sum = np.sum(val_labels, axis=0)
        # assert all classes have equal cardinality
        assert np.unique(val_sum).size == 1

    if test_examples_per_class is not None:
        test_labels = labels[test_indices]
        test_sum = np.sum(test_labels, axis=0)
        # assert all classes have equal cardinality
        assert np.unique(test_sum).size == 1

    return train_indices, val_indices, test_indices


def train_test_split(labels, seed, train_examples_per_class=None, val_examples_per_class=None,
                     test_examples_per_class=None, train_size=None, val_size=None, test_size=None):
    random_state = np.random.RandomState(seed=0)
    train_indices, val_indices, test_indices = get_train_val_test_split(
        random_state, labels, train_examples_per_class, val_examples_per_class, test_examples_per_class, train_size,
        val_size, test_size)

    # print('number of training: {}'.format(len(train_indices)))
    # print('number of validation: {}'.format(len(val_indices)))
    # print('number of testing: {}'.format(len(test_indices)))

    train_mask = np.zeros((labels.shape[0], 1), dtype=int)
    train_mask[train_indices, 0] = 1
    train_mask = np.squeeze(train_mask, 1)
    val_mask = np.zeros((labels.shape[0], 1), dtype=int)
    val_mask[val_indices, 0] = 1
    val_mask = np.squeeze(val_mask, 1)
    test_mask = np.zeros((labels.shape[0], 1), dtype=int)
    test_mask[test_indices, 0] = 1
    test_mask = np.squeeze(test_mask, 1)
    mask = {}
    mask['train'] = train_mask
    mask['val'] = val_mask
    mask['test'] = test_mask
    return mask


def preprocess_sp_features(features):
    features = features.tocoo()
    row = torch.from_numpy(features.row)
    col = torch.from_numpy(features.col)
    e = torch.stack((row, col))
    v = torch.from_numpy(features.data)
    x = torch.sparse_coo_tensor(e, v, features.shape).to_dense()
    x.div_(x.sum(dim=-1, keepdim=True).clamp_(min=1.))
    return x


def preprocess_th_features(features):
    x = features.to_dense()
    x.div_(x.sum(dim=-1, keepdim=True).clamp_(min=1.))
    return x


def nei_to_edge_index(nei, reverse=False):
    edge_indexes = []

    for src, dst in enumerate(nei):
        src = torch.tensor([src], dtype=dst.dtype, device=dst.device)
        src = src.repeat(dst.shape[0])
        if reverse:
            edge_index = torch.stack((dst, src))
        else:
            edge_index = torch.stack((src, dst))

        edge_indexes.append(edge_index)

    return torch.cat(edge_indexes, dim=1)


def sp_feat_to_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)


def sp_adj_to_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    return indices


def make_sparse_eye(N):
    e = torch.arange(N, dtype=torch.long)
    e = torch.stack([e, e])
    o = torch.ones(N, dtype=torch.float32)
    return torch.sparse_coo_tensor(e, o, size=(N, N))


def make_sparse_tensor(x):
    row, col = torch.where(x == 1)
    e = torch.stack([row, col])
    o = torch.ones(e.shape[1], dtype=torch.float32)
    return torch.sparse_coo_tensor(e, o, size=x.shape)


def load_acm():
    path = "./data/acm/"
    ratio = [1, 5, 10, 20]
    label = np.load(path + "labels.npy").astype('int32')
    nei_a = np.load(path + "nei_a.npy", allow_pickle=True)
    nei_s = np.load(path + "nei_s.npy", allow_pickle=True)
    feat_p = sp.load_npz(path + "p_feat.npz").astype("float32")
    feat_a = sp.load_npz(path + "a_feat.npz").astype("float32")
    feat_s = make_sparse_eye(60)

    label = torch.LongTensor(label)
    nei_a = nei_to_edge_index([torch.LongTensor(i) for i in nei_a])
    nei_s = nei_to_edge_index([torch.LongTensor(i) for i in nei_s])
    feat_p = preprocess_sp_features(feat_p)
    feat_a = preprocess_sp_features(feat_a)
    feat_s = preprocess_th_features(feat_s)

    data = HeteroData()
    data['p'].x = feat_p
    data['a'].x = feat_a
    data['s'].x = feat_s

    data['a', 'p'].edge_index = nei_a.flip([0])
    data['s', 'p'].edge_index = nei_s.flip([0])
    data['p', 'a'].edge_index = nei_a
    data['p', 's'].edge_index = nei_s

    data['p'].y = label
    for r in ratio:
        mask = train_test_split(
            data['p'].y.detach().cpu().numpy(), seed=np.random.randint(0, 35456, size=1),
            train_examples_per_class=r,
            val_size=1000, test_size=None)
        train_mask_l = f"{r}_train_mask"
        train_mask = mask['train'].astype(bool)
        val_mask_l = f"{r}_val_mask"
        val_mask = mask['val'].astype(bool)

        test_mask_l = f"{r}_test_mask"
        test_mask = mask['test'].astype(bool)

        data['p'][train_mask_l] = train_mask
        data['p'][val_mask_l] = val_mask
        data['p'][test_mask_l] = test_mask

    metapath_dict = {
        ('p', 'a', 'p'): None,
        ('p', 's', 'p'): None
    }

    schema_dict = {
        ('a', 'p'): None,
        ('s', 'p'): None
    }
    data['mp'] = {
        ('p', 'a'): None,
        ('p', 's'): None
    }
    data['metapath_dict'] = metapath_dict
    data['schema_dict'] = schema_dict
    data['schema_dict1'] = {
        # ('a', 'p'): None,
        ('s', 'p'): None
    }
    data['schema_dict2'] = {
        ('a', 'p'): None,
        # ('s', 'p'): None
    }
    data['main_node'] = 'p'
    data['use_nodes'] = ('p', 'a', 's')

    return data
def load_imdb():
    import numpy as np
    import torch
    from torch_geometric.data import HeteroData
    import os

    base_path = './data/imdb/'

    # 节点特征
    movie_feat = np.load(os.path.join(base_path, 'features_movie.npy'))
    movie_feat = torch.from_numpy(movie_feat).float()
    num_movies = movie_feat.size(0)

    try:
        from scipy.sparse import load_npz
        actor_feat = load_npz(os.path.join(base_path, 'features_1.npz')).toarray()
    except:
        actor_feat = np.load(os.path.join(base_path, 'features_1.npz'))
        if hasattr(actor_feat, 'keys'):
            actor_feat = actor_feat[list(actor_feat.keys())[0]]
    actor_feat = torch.from_numpy(actor_feat).float()
    num_actors = actor_feat.size(0)

    try:
        director_feat = load_npz(os.path.join(base_path, 'features_2.npz')).toarray()
    except:
        director_feat = np.load(os.path.join(base_path, 'features_2.npz'))
        if hasattr(director_feat, 'keys'):
            director_feat = director_feat[list(director_feat.keys())[0]]
    director_feat = torch.from_numpy(director_feat).float()
    num_directors = director_feat.size(0)

    print(f"节点统计: 电影={num_movies}, 演员={num_actors}, 导演={num_directors}")

    labels = np.load(os.path.join(base_path, 'label.npy'))
    labels = torch.from_numpy(labels).long().squeeze()
    assert len(labels) == num_movies

    nei_a = np.load(os.path.join(base_path, 'nei_a.npy'), allow_pickle=True)
    nei_d = np.load(os.path.join(base_path, 'nei_d.npy'), allow_pickle=True)

    def build_edge_index(nei_list, src_max, dst_max, src_name, dst_name):
        src_list = []
        dst_list = []
        for src, dsts in enumerate(nei_list):
            for dst in dsts:
                src_list.append(src)
                dst_list.append(dst)
        if len(src_list) == 0:
            raise ValueError(f"没有边 ({src_name}->{dst_name})")
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        if edge_index.min() >= 1:
            print(f"检测到 {src_name}->{dst_name} 索引从1开始，自动减1")
            edge_index = edge_index - 1
        src_mask = (edge_index[0] >= 0) & (edge_index[0] < src_max)
        dst_mask = (edge_index[1] >= 0) & (edge_index[1] < dst_max)
        valid_mask = src_mask & dst_mask
        invalid_count = (~valid_mask).sum().item()
        if invalid_count > 0:
            print(f"跳过 {invalid_count} 条越界边 ({src_name}->{dst_name})")
            edge_index = edge_index[:, valid_mask]
        if edge_index.size(1) == 0:
            raise ValueError(f"所有边都越界 ({src_name}->{dst_name})")
        return edge_index

    edge_actor_movie = build_edge_index(nei_a, num_actors, num_movies, 'actor', 'movie')
    edge_director_movie = build_edge_index(nei_d, num_directors, num_movies, 'director', 'movie')
    edge_movie_actor = edge_actor_movie[[1, 0]]
    edge_movie_director = edge_director_movie[[1, 0]]

    # 构建原始数据
    data_orig = HeteroData()
    data_orig['movie'].x = movie_feat
    data_orig['actor'].x = actor_feat
    data_orig['director'].x = director_feat
    data_orig['movie'].y = labels
    data_orig['actor', 'movie'].edge_index = edge_actor_movie
    data_orig['movie', 'actor'].edge_index = edge_movie_actor
    data_orig['director', 'movie'].edge_index = edge_director_movie
    data_orig['movie', 'director'].edge_index = edge_movie_director

    # 生成掩码
    required_ratios = [1, 5, 10, 20]
    for r in required_ratios:
        print(f"生成比例 {r} 的掩码")
        mask = train_test_split(
            data_orig['movie'].y.detach().cpu().numpy(),
            seed=np.random.randint(0, 35456, size=1),
            train_examples_per_class=r,
            val_size=1000,
            test_size=None
        )
        train_mask = mask['train'].astype(bool)
        val_mask = mask['val'].astype(bool)
        test_mask = mask['test'].astype(bool)
        data_orig['movie'][f'{r}_train_mask'] = torch.from_numpy(train_mask).bool()
        data_orig['movie'][f'{r}_val_mask'] = torch.from_numpy(val_mask).bool()
        data_orig['movie'][f'{r}_test_mask'] = torch.from_numpy(test_mask).bool()

    # 重命名为模型期望的小写 'p','a','s'
    data = HeteroData()
    rename = {'movie': 'p', 'actor': 'a', 'director': 's'}
    for old, new in rename.items():
        data[new].x = data_orig[old].x
        if old == 'movie':
            data[new].y = data_orig[old].y
            for r in required_ratios:
                data[new][f'{r}_train_mask'] = data_orig[old][f'{r}_train_mask']
                data[new][f'{r}_val_mask'] = data_orig[old][f'{r}_val_mask']
                data[new][f'{r}_test_mask'] = data_orig[old][f'{r}_test_mask']

    # 边重命名
    data['a', 'p'].edge_index = data_orig['actor', 'movie'].edge_index
    data['p', 'a'].edge_index = data_orig['movie', 'actor'].edge_index
    data['s', 'p'].edge_index = data_orig['director', 'movie'].edge_index
    data['p', 's'].edge_index = data_orig['movie', 'director'].edge_index

    # 设置辅助属性（与 ACM 一致）
    schema_dict = {('a', 'p'): None, ('s', 'p'): None}
    data['schema_dict'] = schema_dict
    data['schema_dict1'] = {('s', 'p'): None}
    data['schema_dict2'] = {('a', 'p'): None}
    data['main_node'] = 'p'
    data['use_nodes'] = ('p', 'a', 's')

    # 添加 mp
    data['mp'] = {('p', 'a'): None, ('p', 's'): None}

    return data

def load_yelp():
    import pickle
    import numpy as np
    import torch
    import os
    import scipy.sparse as sp
    from scipy.sparse import load_npz
    from torch_geometric.data import HeteroData

    base_path = './data/yelp/'

    # ============================================================
    # 1. 加载节点特征
    # ============================================================
    node_feats = []
    for i in range(4):
        npz_path = os.path.join(base_path, f'features_{i}.npz')
        npy_path = os.path.join(base_path, f'features_{i}.npy')

        if os.path.exists(npz_path):
            feat = load_npz(npz_path).toarray()
        elif os.path.exists(npy_path):
            feat = np.load(npy_path, allow_pickle=True)
            if hasattr(feat, 'files'):
                feat = feat[feat.files[0]]
        else:
            raise FileNotFoundError(f"找不到 features_{i}.npz 或 features_{i}.npy")

        feat = torch.from_numpy(feat).float()
        node_feats.append(feat)
        print(f"节点类型 {i}: 特征维度 {feat.shape}")

    # ============================================================
    # 2. 读取元数据
    # ============================================================
    with open(os.path.join(base_path, 'meta_data.pkl'), 'rb') as f:
        meta = pickle.load(f)

    node_types_list = meta['types']
    print("节点类型列表:", node_types_list)

    type2id = {t: idx for idx, t in enumerate(node_types_list)}

    # Yelp:
    # b: business, 主节点，带标签
    # u: user
    # s: service / star 等小类型
    # l: location
    #
    # 这里保持和 RMR 原代码兼容，只使用 b/u/s 三类：
    # b -> p
    # u -> a
    # s -> s
    main_id = 0
    aux1_id = 1
    aux2_id = 2

    main_name = node_types_list[main_id]
    aux1_name = node_types_list[aux1_id]
    aux2_name = node_types_list[aux2_id]

    print(
        f"主节点: {main_name} (ID {main_id}), "
        f"辅助节点1: {aux1_name} (ID {aux1_id}), "
        f"辅助节点2: {aux2_name} (ID {aux2_id})"
    )

    main_node_feat = node_feats[main_id]
    aux1_feat = node_feats[aux1_id]
    aux2_feat = node_feats[aux2_id]

    num_main = main_node_feat.size(0)
    num_aux1 = aux1_feat.size(0)
    num_aux2 = aux2_feat.size(0)

    # ============================================================
    # 3. 计算全局节点 offset
    # ============================================================
    # 你的日志显示：
    # b = 2614, u = 1286, s = 4, l = 9
    # 总数 = 3913
    #
    # edges.pkl 里的矩阵是 3913 x 3913 的全局邻接矩阵。
    # 所以必须先把全局编号转成本地编号。
    node_offsets = {}
    node_counts = {}

    cur = 0
    for tid, tname in enumerate(node_types_list):
        node_offsets[tname] = cur
        node_counts[tname] = node_feats[tid].size(0)
        cur += node_feats[tid].size(0)

    total_nodes = cur

    print("全局节点 offset:", node_offsets)
    print("节点数量:", node_counts)
    print("全局节点总数:", total_nodes)

    # ============================================================
    # 4. 加载标签
    # ============================================================
    labels = np.load(os.path.join(base_path, 'labels.npy'))
    labels = torch.from_numpy(labels).long().squeeze()

    assert len(labels) == num_main, \
        f"标签数量 {len(labels)} 与主节点数量 {num_main} 不一致"

    # ============================================================
    # 5. 加载边
    # ============================================================
    with open(os.path.join(base_path, 'edges.pkl'), 'rb') as f:
        edges = pickle.load(f)

    print("edges.pkl 中的键:", list(edges.keys()))

    first_key = list(edges.keys())[0]
    first_val = edges[first_key]
    print(f"键 '{first_key}' 的值的类型: {type(first_val)}")
    if sp.issparse(first_val):
        print(f"稀疏矩阵形状: {first_val.shape}")

    # ============================================================
    # 6. 工具函数：从矩阵中提取 src -> dst 的局部 edge_index
    # ============================================================
    def matrix_to_local_edge_index(mat, src_name, dst_name):
        """
        支持两类矩阵：

        1. 全局邻接矩阵：
           shape = (total_nodes, total_nodes)，例如 Yelp 的 3913 x 3913。
           此时 row/col 都是全局节点编号，需要根据 offset 转成本地编号。

        2. 局部二部图矩阵：
           shape = (num_src, num_dst)。
           此时 row/col 已经是局部编号。
        """
        if not sp.issparse(mat):
            mat = sp.csr_matrix(mat)

        if mat.nnz == 0:
            return None

        rows_np, cols_np = mat.nonzero()
        rows = torch.from_numpy(rows_np).long()
        cols = torch.from_numpy(cols_np).long()

        src_num = node_counts[src_name]
        dst_num = node_counts[dst_name]

        src_start = node_offsets[src_name]
        src_end = src_start + src_num
        dst_start = node_offsets[dst_name]
        dst_end = dst_start + dst_num

        # --------------------------------------------------------
        # 情况 A：全局邻接矩阵
        # --------------------------------------------------------
        if mat.shape[0] == total_nodes and mat.shape[1] == total_nodes:
            valid = (
                (rows >= src_start) & (rows < src_end) &
                (cols >= dst_start) & (cols < dst_end)
            )

            # 兼容极少数 1-based 全局编号情况
            if valid.sum().item() == 0 and rows.numel() > 0:
                rows_1 = rows - 1
                cols_1 = cols - 1
                valid_1 = (
                    (rows_1 >= src_start) & (rows_1 < src_end) &
                    (cols_1 >= dst_start) & (cols_1 < dst_end)
                )
                if valid_1.sum().item() > 0:
                    print(f"检测到 {src_name}->{dst_name} 可能是 1-based 全局编号，自动减 1")
                    rows = rows_1
                    cols = cols_1
                    valid = valid_1

            if valid.sum().item() == 0:
                print(f"[警告] 从全局矩阵中没有找到 {src_name}->{dst_name} 边")
                print(f"[DEBUG] mat.shape = {mat.shape}")
                print(f"[DEBUG] {src_name} 全局范围: [{src_start}, {src_end})")
                print(f"[DEBUG] {dst_name} 全局范围: [{dst_start}, {dst_end})")
                print(f"[DEBUG] rows min/max: {rows.min().item()} / {rows.max().item()}")
                print(f"[DEBUG] cols min/max: {cols.min().item()} / {cols.max().item()}")
                return None

            src_local = rows[valid] - src_start
            dst_local = cols[valid] - dst_start

            edge_index = torch.stack([src_local, dst_local], dim=0)

            print(
                f"{src_name}->{dst_name}: "
                f"edge_num={edge_index.size(1)}, "
                f"src_local_max={edge_index[0].max().item()}, "
                f"dst_local_max={edge_index[1].max().item()}"
            )

            return edge_index

        # --------------------------------------------------------
        # 情况 B：局部二部图矩阵
        # --------------------------------------------------------
        edge_index = torch.stack([rows, cols], dim=0)

        valid = (
            (edge_index[0] >= 0) & (edge_index[0] < src_num) &
            (edge_index[1] >= 0) & (edge_index[1] < dst_num)
        )

        # 兼容 1-based 局部编号
        if valid.sum().item() == 0 and edge_index.numel() > 0 and edge_index.min().item() >= 1:
            print(f"检测到 {src_name}->{dst_name} 可能是 1-based 局部编号，自动减 1")
            edge_index = edge_index - 1
            valid = (
                (edge_index[0] >= 0) & (edge_index[0] < src_num) &
                (edge_index[1] >= 0) & (edge_index[1] < dst_num)
            )

        if valid.sum().item() == 0:
            print(f"[警告] 从局部矩阵中没有找到 {src_name}->{dst_name} 边")
            print(f"[DEBUG] mat.shape = {mat.shape}")
            print(f"[DEBUG] src_num={src_num}, dst_num={dst_num}")
            return None

        edge_index = edge_index[:, valid]

        print(
            f"{src_name}->{dst_name}: "
            f"edge_num={edge_index.size(1)}, "
            f"src_local_max={edge_index[0].max().item()}, "
            f"dst_local_max={edge_index[1].max().item()}"
        )

        return edge_index

    # ============================================================
    # 7. 根据 edges.pkl 自动构造 aux -> main 边
    # ============================================================
    def get_aux_to_main_edge(aux_name, main_name):
        """
        优先使用 aux-main；
        如果没有，再使用 main-aux 并翻转成 aux->main。
        """

        # 1. 直接方向：aux -> main
        direct_key = f"{aux_name}-{main_name}"
        if direct_key in edges:
            print(f"尝试读取直接边: {direct_key}")
            edge = matrix_to_local_edge_index(edges[direct_key], aux_name, main_name)
            if edge is not None and edge.size(1) > 0:
                return edge

        # 2. 反向方向：main -> aux，然后翻转
        reverse_key = f"{main_name}-{aux_name}"
        if reverse_key in edges:
            print(f"尝试读取反向边: {reverse_key}，之后翻转为 {aux_name}->{main_name}")
            edge_reverse = matrix_to_local_edge_index(edges[reverse_key], main_name, aux_name)
            if edge_reverse is not None and edge_reverse.size(1) > 0:
                return edge_reverse[[1, 0]]

        # 3. 兜底：遍历所有 key
        for key, mat in edges.items():
            if '-' not in key:
                continue

            src_key, dst_key = key.split('-')

            if src_key == aux_name and dst_key == main_name:
                print(f"兜底读取直接边: {key}")
                edge = matrix_to_local_edge_index(mat, aux_name, main_name)
                if edge is not None and edge.size(1) > 0:
                    return edge

            if src_key == main_name and dst_key == aux_name:
                print(f"兜底读取反向边: {key}，之后翻转为 {aux_name}->{main_name}")
                edge_reverse = matrix_to_local_edge_index(mat, main_name, aux_name)
                if edge_reverse is not None and edge_reverse.size(1) > 0:
                    return edge_reverse[[1, 0]]

        raise RuntimeError(
            f"未找到 {aux_name}->{main_name} 或 {main_name}->{aux_name} 的有效边。"
            f"可用键: {list(edges.keys())}"
        )

    edge_aux1_main = get_aux_to_main_edge(aux1_name, main_name)
    edge_aux2_main = get_aux_to_main_edge(aux2_name, main_name)

    edge_main_aux1 = edge_aux1_main[[1, 0]]
    edge_main_aux2 = edge_aux2_main[[1, 0]]

    # 再做一次安全检查
    assert edge_aux1_main[0].max().item() < num_aux1
    assert edge_aux1_main[1].max().item() < num_main
    assert edge_aux2_main[0].max().item() < num_aux2
    assert edge_aux2_main[1].max().item() < num_main

    # ============================================================
    # 8. 构建原始 HeteroData
    # ============================================================
    data_raw = HeteroData()

    data_raw['main'].x = main_node_feat
    data_raw['aux1'].x = aux1_feat
    data_raw['aux2'].x = aux2_feat

    data_raw['main'].y = labels

    data_raw['aux1', 'main'].edge_index = edge_aux1_main
    data_raw['main', 'aux1'].edge_index = edge_main_aux1

    data_raw['aux2', 'main'].edge_index = edge_aux2_main
    data_raw['main', 'aux2'].edge_index = edge_main_aux2

    # ============================================================
    # 9. 生成 train / val / test mask
    # ============================================================
    required_ratios = [1, 5, 10, 20]

    for r in required_ratios:
        print(f"生成比例 {r} 的掩码")

        mask = train_test_split(
            data_raw['main'].y.detach().cpu().numpy(),
            seed=np.random.randint(0, 35456, size=1),
            train_examples_per_class=r,
            val_size=1000,
            test_size=None
        )

        data_raw['main'][f'{r}_train_mask'] = torch.from_numpy(mask['train'].astype(bool)).bool()
        data_raw['main'][f'{r}_val_mask'] = torch.from_numpy(mask['val'].astype(bool)).bool()
        data_raw['main'][f'{r}_test_mask'] = torch.from_numpy(mask['test'].astype(bool)).bool()

    # ============================================================
    # 10. 重命名成 RMR 模型期望的 p / a / s
    # ============================================================
    data = HeteroData()

    # 主节点 b -> p
    data['p'].x = data_raw['main'].x
    data['p'].y = data_raw['main'].y

    for r in required_ratios:
        data['p'][f'{r}_train_mask'] = data_raw['main'][f'{r}_train_mask']
        data['p'][f'{r}_val_mask'] = data_raw['main'][f'{r}_val_mask']
        data['p'][f'{r}_test_mask'] = data_raw['main'][f'{r}_test_mask']

    # 辅助节点
    # u -> a
    # s -> s
    data['a'].x = data_raw['aux1'].x
    data['s'].x = data_raw['aux2'].x

    # 边
    data['a', 'p'].edge_index = data_raw['aux1', 'main'].edge_index
    data['p', 'a'].edge_index = data_raw['main', 'aux1'].edge_index

    data['s', 'p'].edge_index = data_raw['aux2', 'main'].edge_index
    data['p', 's'].edge_index = data_raw['main', 'aux2'].edge_index

    # ============================================================
    # 11. RMR 需要的辅助字段
    # ============================================================
    data['schema_dict'] = {
        ('a', 'p'): None,
        ('s', 'p'): None
    }

    data['schema_dict1'] = {
        ('s', 'p'): None
    }

    data['schema_dict2'] = {
        ('a', 'p'): None
    }

    data['main_node'] = 'p'
    data['use_nodes'] = ('p', 'a', 's')

    data['mp'] = {
        ('p', 'a'): None,
        ('p', 's'): None
    }

    data['metapath_dict'] = {
        ('p', 'a', 'p'): None,
        ('p', 's', 'p'): None
    }

    data['num_nodes_dict'] = {
        'p': data['p'].x.size(0),
        'a': data['a'].x.size(0),
        's': data['s'].x.size(0)
    }

    print("Yelp 数据加载完成:")
    print(data)
    print("节点类型:", data.node_types)
    print("边类型:", data.edge_types)

    return data
def load_dblp():
    import os
    import pickle
    import numpy as np
    import torch
    import scipy.sparse as sp
    from torch_geometric.data import HeteroData

    base_path = './data/dblp/'
    ratio = [20, 40, 60]

    # ============================================================
    # 1. 兼容读取 npz / npy
    # ============================================================
    def safe_load_npz(path):
        loaded = np.load(path, allow_pickle=True)

        # 情况 1：np.load 直接返回 ndarray
        if isinstance(loaded, np.ndarray):
            if loaded.dtype == object:
                try:
                    obj = loaded.item()
                    if sp.issparse(obj):
                        return obj
                    return np.asarray(obj)
                except Exception:
                    return loaded
            return loaded

        # 情况 2：标准 NpzFile
        if hasattr(loaded, "files"):
            try:
                keys = loaded.files

                # scipy.sparse.save_npz 的格式
                if 'format' in keys and 'shape' in keys and 'data' in keys:
                    fmt = loaded['format']
                    if isinstance(fmt, np.ndarray):
                        fmt = fmt.item()
                    if isinstance(fmt, bytes):
                        fmt = fmt.decode('utf-8')

                    shape = tuple(loaded['shape'])

                    if fmt == 'csr':
                        return sp.csr_matrix(
                            (loaded['data'], loaded['indices'], loaded['indptr']),
                            shape=shape
                        )
                    elif fmt == 'csc':
                        return sp.csc_matrix(
                            (loaded['data'], loaded['indices'], loaded['indptr']),
                            shape=shape
                        )
                    elif fmt == 'coo':
                        return sp.coo_matrix(
                            (loaded['data'], (loaded['row'], loaded['col'])),
                            shape=shape
                        )
                    else:
                        raise ValueError(f"不支持的 sparse npz format: {fmt}")

                # 普通 np.savez
                if 'arr_0' in keys:
                    arr = loaded['arr_0']
                else:
                    arr = loaded[keys[0]]

                if isinstance(arr, np.ndarray) and arr.dtype == object:
                    try:
                        obj = arr.item()
                        if sp.issparse(obj):
                            return obj
                        return np.asarray(obj)
                    except Exception:
                        return arr

                return arr

            finally:
                try:
                    loaded.close()
                except Exception:
                    pass

        raise TypeError(f"无法识别的 npz 文件格式: {path}, type={type(loaded)}")

    # ============================================================
    # 2. 读取特征
    # ============================================================
    def load_feature(name):
        npz_path = os.path.join(base_path, f'{name}_feat.npz')
        npy_path = os.path.join(base_path, f'{name}_feat.npy')

        if os.path.exists(npz_path):
            feat = safe_load_npz(npz_path)

            if sp.issparse(feat):
                feat = feat.astype('float32')
                feat = preprocess_sp_features(feat)
            else:
                feat = np.asarray(feat, dtype=np.float32)
                if feat.ndim == 1:
                    feat = feat.reshape(-1, 1)
                feat = torch.from_numpy(feat).float()
                feat.div_(feat.sum(dim=-1, keepdim=True).clamp_(min=1.0))

        elif os.path.exists(npy_path):
            feat = np.load(npy_path, allow_pickle=True)

            if isinstance(feat, np.ndarray) and feat.dtype == object:
                try:
                    obj = feat.item()
                    if sp.issparse(obj):
                        feat = preprocess_sp_features(obj.astype('float32'))
                        return feat
                    feat = np.asarray(obj, dtype=np.float32)
                except Exception:
                    feat = np.asarray(feat, dtype=np.float32)
            else:
                feat = np.asarray(feat, dtype=np.float32)

            if feat.ndim == 1:
                feat = feat.reshape(-1, 1)

            feat = torch.from_numpy(feat).float()
            feat.div_(feat.sum(dim=-1, keepdim=True).clamp_(min=1.0))

        else:
            raise FileNotFoundError(
                f"找不到 {name}_feat.npz 或 {name}_feat.npy，路径: {base_path}"
            )

        print(f"{name}_feat loaded:", feat.shape)
        return feat

    # ============================================================
    # 3. 读取节点特征
    # ============================================================
    # 原始 DBLP:
    # a: author，主节点
    # p: paper
    # t: term
    feat_author = load_feature('a')
    feat_paper = load_feature('p')
    feat_term = load_feature('t')

    print("DBLP author feature:", feat_author.shape)
    print("DBLP paper feature:", feat_paper.shape)
    print("DBLP term feature:", feat_term.shape)

    num_author = feat_author.size(0)
    num_paper = feat_paper.size(0)
    num_term = feat_term.size(0)

    # ============================================================
    # 4. 读取标签
    # ============================================================
    labels_path_1 = os.path.join(base_path, 'labels.npy')
    labels_path_2 = os.path.join(base_path, 'label.npy')

    if os.path.exists(labels_path_1):
        labels = np.load(labels_path_1)
    elif os.path.exists(labels_path_2):
        labels = np.load(labels_path_2)
    else:
        raise FileNotFoundError(
            f"找不到 labels.npy 或 label.npy，路径: {base_path}"
        )

    labels = torch.from_numpy(labels).long().squeeze()

    assert labels.shape[0] == num_author, \
        f"标签数量 {labels.shape[0]} 和 author 数量 {num_author} 不一致"

    print("DBLP labels:", labels.shape)
    print("DBLP classes:", torch.unique(labels))

    # ============================================================
    # 5. 边转换工具
    # ============================================================
    def edge_valid(edge_index, src_num, dst_num):
        if edge_index is None or edge_index.numel() == 0:
            return False
        return (
            edge_index[0].min().item() >= 0 and
            edge_index[1].min().item() >= 0 and
            edge_index[0].max().item() < src_num and
            edge_index[1].max().item() < dst_num
        )

    def filter_edge(edge_index, src_num, dst_num, src_name, dst_name):
        valid = (
            (edge_index[0] >= 0) & (edge_index[0] < src_num) &
            (edge_index[1] >= 0) & (edge_index[1] < dst_num)
        )

        invalid = (~valid).sum().item()
        if invalid > 0:
            print(f"跳过 {invalid} 条越界边 ({src_name}->{dst_name})")

        edge_index = edge_index[:, valid]

        if edge_index.size(1) == 0:
            return None

        return edge_index

    def pairs_to_edge(arr, src_num, dst_num, src_name, dst_name):
        arr = np.asarray(arr)

        if arr.ndim != 2:
            return None

        # 如果是 E x 3，取前两列
        if arr.shape[1] >= 2 and arr.shape[0] != 2:
            pairs = arr[:, :2]
        elif arr.shape[0] == 2:
            pairs = arr.T
        elif arr.shape[1] == 2:
            pairs = arr
        else:
            return None

        pairs = pairs.astype(np.int64)
        edge_index = torch.from_numpy(pairs.T).long()

        # 先按 0-based 检查
        edge_index = filter_edge(edge_index, src_num, dst_num, src_name, dst_name)

        # 如果 0-based 不成功，再尝试 1-based
        if edge_index is None:
            edge_try = torch.from_numpy(pairs.T).long()
            if edge_try.min().item() >= 1:
                edge_try = edge_try - 1
                edge_try = filter_edge(edge_try, src_num, dst_num, src_name, dst_name)
                if edge_try is not None:
                    print(f"检测到 {src_name}->{dst_name} 是 1-based 编号，已自动减 1")
                    edge_index = edge_try

        return edge_index

    def neighbor_list_to_edge(nei, src_num, dst_num, src_name, dst_name):
        if len(nei) != src_num:
            return None

        src_list = []
        dst_list = []

        for src, dsts in enumerate(nei):
            if dsts is None:
                continue

            dsts = np.asarray(dsts).reshape(-1)
            for dst in dsts:
                src_list.append(src)
                dst_list.append(int(dst))

        if len(src_list) == 0:
            return None

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_index = filter_edge(edge_index, src_num, dst_num, src_name, dst_name)

        return edge_index

    def matrix_to_edge(mat, src_num, dst_num, src_name, dst_name):
        """
        支持：
        1. shape = src_num x dst_num
        2. shape = dst_num x src_num
        3. dense matrix
        """
        if sp.issparse(mat):
            shape = mat.shape
        else:
            mat = np.asarray(mat)
            shape = mat.shape

        # src x dst
        if shape == (src_num, dst_num):
            if sp.issparse(mat):
                rows, cols = mat.nonzero()
            else:
                rows, cols = np.nonzero(mat)

            edge_index = torch.tensor([rows, cols], dtype=torch.long)
            return filter_edge(edge_index, src_num, dst_num, src_name, dst_name)

        # dst x src，需要翻转
        if shape == (dst_num, src_num):
            if sp.issparse(mat):
                rows, cols = mat.nonzero()
            else:
                rows, cols = np.nonzero(mat)

            edge_index = torch.tensor([cols, rows], dtype=torch.long)
            return filter_edge(edge_index, src_num, dst_num, src_name, dst_name)

        # 可能是 pair list
        if not sp.issparse(mat):
            return pairs_to_edge(mat, src_num, dst_num, src_name, dst_name)

        return None

    def edge_to_sparse(edge_index, src_num, dst_num):
        rows = edge_index[0].cpu().numpy()
        cols = edge_index[1].cpu().numpy()
        data = np.ones(edge_index.size(1), dtype=np.float32)
        return sp.csr_matrix((data, (rows, cols)), shape=(src_num, dst_num))

    def sparse_to_edge(mat, src_name, dst_name):
        rows, cols = mat.nonzero()
        edge_index = torch.tensor([rows, cols], dtype=torch.long)
        print(
            f"{src_name}->{dst_name}: edge_num={edge_index.size(1)}, "
            f"src_max={edge_index[0].max().item()}, "
            f"dst_max={edge_index[1].max().item()}"
        )
        return edge_index

    # ============================================================
    # 6. 文件读取工具
    # ============================================================
    def load_raw_edge_file(path):
        ext = os.path.splitext(path)[1].lower()

        if ext == '.npz':
            return safe_load_npz(path)

        if ext == '.npy':
            return np.load(path, allow_pickle=True)

        if ext == '.pkl':
            with open(path, 'rb') as f:
                return pickle.load(f)

        if ext == '.txt':
            try:
                return np.loadtxt(path, dtype=np.int64)
            except Exception:
                return np.loadtxt(path, dtype=np.int64, delimiter=',')

        if ext == '.csv':
            return np.loadtxt(path, dtype=np.int64, delimiter=',')

        return None

    def load_edge_from_file(path, src_num, dst_num, src_name, dst_name):
        raw = load_raw_edge_file(path)

        if raw is None:
            return None

        # 稀疏矩阵 / dense 矩阵 / pair list
        if sp.issparse(raw):
            edge = matrix_to_edge(raw, src_num, dst_num, src_name, dst_name)
        elif isinstance(raw, np.ndarray):
            if raw.dtype == object:
                edge = neighbor_list_to_edge(raw, src_num, dst_num, src_name, dst_name)
                if edge is None:
                    try:
                        obj = raw.item()
                        if sp.issparse(obj):
                            edge = matrix_to_edge(obj, src_num, dst_num, src_name, dst_name)
                        else:
                            edge = pairs_to_edge(obj, src_num, dst_num, src_name, dst_name)
                    except Exception:
                        edge = None
            else:
                edge = matrix_to_edge(raw, src_num, dst_num, src_name, dst_name)
        else:
            edge = None

        if edge is not None and edge.size(1) > 0:
            print(f"读取边文件成功: {os.path.basename(path)}")
            print(
                f"{src_name}->{dst_name}: edge_num={edge.size(1)}, "
                f"src_max={edge[0].max().item()}, dst_max={edge[1].max().item()}"
            )

        return edge

    # ============================================================
    # 7. edges.pkl 读取
    # ============================================================
    def try_edges_pkl(src_tag, dst_tag, src_num, dst_num, src_name, dst_name):
        pkl_path = os.path.join(base_path, 'edges.pkl')
        if not os.path.exists(pkl_path):
            return None

        with open(pkl_path, 'rb') as f:
            edges = pickle.load(f)

        if not isinstance(edges, dict):
            return None

        print("edges.pkl keys:", list(edges.keys()))

        direct_keys = [
            f'{src_tag}-{dst_tag}', f'{src_tag}_{dst_tag}',
            f'{src_tag}{dst_tag}',
            f'{src_name}-{dst_name}', f'{src_name}_{dst_name}',
        ]

        reverse_keys = [
            f'{dst_tag}-{src_tag}', f'{dst_tag}_{src_tag}',
            f'{dst_tag}{src_tag}',
            f'{dst_name}-{src_name}', f'{dst_name}_{src_name}',
        ]

        for key in direct_keys:
            if key in edges:
                print(f"尝试从 edges.pkl 读取直接边: {key}")
                edge = matrix_to_edge(edges[key], src_num, dst_num, src_name, dst_name)
                if edge is not None:
                    return edge

        for key in reverse_keys:
            if key in edges:
                print(f"尝试从 edges.pkl 读取反向边: {key}")
                edge_rev = matrix_to_edge(edges[key], dst_num, src_num, dst_name, src_name)
                if edge_rev is not None:
                    return edge_rev[[1, 0]]

        return None

    # ============================================================
    # 8. 全局邻接矩阵读取
    # ============================================================
    type_offsets = {
        'a': 0,
        'p': num_author,
        't': num_author + num_paper,
    }

    type_counts = {
        'a': num_author,
        'p': num_paper,
        't': num_term,
    }

    total_nodes = num_author + num_paper + num_term

    def edge_from_global_adj(mat, src_tag, dst_tag, src_name, dst_name):
        if not sp.issparse(mat):
            mat = sp.csr_matrix(mat)

        if mat.shape != (total_nodes, total_nodes):
            return None

        rows, cols = mat.nonzero()

        src_start = type_offsets[src_tag]
        src_end = src_start + type_counts[src_tag]

        dst_start = type_offsets[dst_tag]
        dst_end = dst_start + type_counts[dst_tag]

        valid = (
            (rows >= src_start) & (rows < src_end) &
            (cols >= dst_start) & (cols < dst_end)
        )

        if valid.sum() == 0:
            return None

        src_local = rows[valid] - src_start
        dst_local = cols[valid] - dst_start

        edge_index = torch.tensor([src_local, dst_local], dtype=torch.long)

        print(
            f"从全局邻接矩阵读取 {src_name}->{dst_name}: "
            f"edge_num={edge_index.size(1)}"
        )

        return edge_index

    def try_global_adj(src_tag, dst_tag, src_name, dst_name):
        global_files = [
            'adjM.npz',
            'adjm.npz',
            'adj.npz',
            'adjacency.npz',
            'edges.npz'
        ]

        for fname in global_files:
            path = os.path.join(base_path, fname)
            if not os.path.exists(path):
                continue

            print(f"尝试全局邻接矩阵: {fname}")
            mat = safe_load_npz(path)
            edge = edge_from_global_adj(mat, src_tag, dst_tag, src_name, dst_name)

            if edge is not None:
                return edge

            # 如果只有反向边，也尝试反向后翻转
            edge_rev = edge_from_global_adj(mat, dst_tag, src_tag, dst_name, src_name)
            if edge_rev is not None:
                return edge_rev[[1, 0]]

        return None

    # ============================================================
    # 9. 自动寻找普通边文件
    # ============================================================
    def try_named_edge_files(
        direct_stems,
        reverse_stems,
        src_num,
        dst_num,
        src_name,
        dst_name
    ):
        exts = ['.npz', '.npy', '.pkl', '.txt', '.csv']

        # 直接方向
        for stem in direct_stems:
            for ext in exts:
                path = os.path.join(base_path, stem + ext)
                if not os.path.exists(path):
                    continue

                print(f"尝试直接边文件: {stem + ext}")
                edge = load_edge_from_file(path, src_num, dst_num, src_name, dst_name)

                if edge is not None:
                    return edge

        # 反向方向
        for stem in reverse_stems:
            for ext in exts:
                path = os.path.join(base_path, stem + ext)
                if not os.path.exists(path):
                    continue

                print(f"尝试反向边文件: {stem + ext}")
                edge_rev = load_edge_from_file(path, dst_num, src_num, dst_name, src_name)

                if edge_rev is not None:
                    return edge_rev[[1, 0]]

        return None

    def find_relation(src_tag, dst_tag, src_num, dst_num, src_name, dst_name):
        # 1. edges.pkl
        edge = try_edges_pkl(src_tag, dst_tag, src_num, dst_num, src_name, dst_name)
        if edge is not None:
            return edge

        # 2. 单独边文件
        if src_tag == 'a' and dst_tag == 'p':
            direct_stems = [
                'a_p', 'ap', 'a-p',
                'author_paper', 'author-paper',
                'author2paper', 'a2p'
            ]
            reverse_stems = [
                'p_a', 'pa', 'p-a',
                'paper_author', 'paper-author',
                'paper2author', 'p2a'
            ]

        elif src_tag == 'p' and dst_tag == 't':
            direct_stems = [
                'p_t', 'pt', 'p-t',
                'paper_term', 'paper-term',
                'paper2term', 'p2t'
            ]
            reverse_stems = [
                't_p', 'tp', 't-p',
                'term_paper', 'term-paper',
                'term2paper', 't2p'
            ]

        elif src_tag == 'a' and dst_tag == 't':
            direct_stems = [
                'a_t', 'at', 'a-t',
                'author_term', 'author-term',
                'author2term', 'a2t'
            ]
            reverse_stems = [
                't_a', 'ta', 't-a',
                'term_author', 'term-author',
                'term2author', 't2a'
            ]

        else:
            direct_stems = [f'{src_tag}_{dst_tag}', f'{src_tag}{dst_tag}', f'{src_tag}-{dst_tag}']
            reverse_stems = [f'{dst_tag}_{src_tag}', f'{dst_tag}{src_tag}', f'{dst_tag}-{src_tag}']

        edge = try_named_edge_files(
            direct_stems,
            reverse_stems,
            src_num,
            dst_num,
            src_name,
            dst_name
        )

        if edge is not None:
            return edge

        # 3. 全局邻接矩阵
        edge = try_global_adj(src_tag, dst_tag, src_name, dst_name)

        return edge

    # ============================================================
    # 10. 读取 / 构造 DBLP 边
    # ============================================================
    print("data/dblp 文件列表:", os.listdir(base_path))

    # author -> paper
    edge_author_paper = find_relation(
        src_tag='a',
        dst_tag='p',
        src_num=num_author,
        dst_num=num_paper,
        src_name='author',
        dst_name='paper'
    )

    if edge_author_paper is None:
        raise FileNotFoundError(
            "没有找到 author-paper 边文件。请检查 data/dblp/ 是否包含 "
            "a_p / p_a / ap / pa / author_paper / paper_author / edges.pkl / adjM.npz 等文件。"
        )

    # author -> term，优先直接读取
    edge_author_term = find_relation(
        src_tag='a',
        dst_tag='t',
        src_num=num_author,
        dst_num=num_term,
        src_name='author',
        dst_name='term'
    )

    # 如果没有 author-term，尝试 paper-term，然后由 A-P × P-T 得到 A-T
    if edge_author_term is None:
        print("没有直接找到 author-term 边，尝试读取 paper-term 边并构造 author-term。")

        edge_paper_term = find_relation(
            src_tag='p',
            dst_tag='t',
            src_num=num_paper,
            dst_num=num_term,
            src_name='paper',
            dst_name='term'
        )

        if edge_paper_term is None:
            raise FileNotFoundError(
                "没有找到 author-term，也没有找到 paper-term，无法构造 DBLP 第二类关系。"
            )

        ap_mat = edge_to_sparse(edge_author_paper, num_author, num_paper)
        pt_mat = edge_to_sparse(edge_paper_term, num_paper, num_term)

        at_mat = ap_mat @ pt_mat
        at_mat.data[:] = 1.0
        at_mat.eliminate_zeros()

        edge_author_term = sparse_to_edge(at_mat, 'author', 'term')

        print(
            "通过 author-paper × paper-term 构造 author-term 完成，"
            f"edge_num={edge_author_term.size(1)}"
        )

    # 反向边
    edge_paper_author = edge_author_paper[[1, 0]]
    edge_term_author = edge_author_term[[1, 0]]

    # ============================================================
    # 11. 构建 HeteroData
    # ============================================================
    data = HeteroData()

    # 为了兼容 RMR：
    # author -> p，主节点
    # paper  -> a，辅助节点 1
    # term   -> s，辅助节点 2
    data['p'].x = feat_author
    data['a'].x = feat_paper
    data['s'].x = feat_term

    data['p'].y = labels

    data['p', 'a'].edge_index = edge_author_paper
    data['a', 'p'].edge_index = edge_paper_author

    data['p', 's'].edge_index = edge_author_term
    data['s', 'p'].edge_index = edge_term_author

    # ============================================================
    # 12. 生成 train / val / test mask
    # ============================================================
    for r in ratio:
        print(f"生成 DBLP split: {r}")

        mask = train_test_split(
            data['p'].y.detach().cpu().numpy(),
            seed=np.random.randint(0, 35456, size=1),
            train_examples_per_class=r,
            val_size=1000,
            test_size=None
        )

        data['p'][f'{r}_train_mask'] = torch.from_numpy(mask['train'].astype(bool)).bool()
        data['p'][f'{r}_val_mask'] = torch.from_numpy(mask['val'].astype(bool)).bool()
        data['p'][f'{r}_test_mask'] = torch.from_numpy(mask['test'].astype(bool)).bool()

    # ============================================================
    # 13. RMR 需要的辅助字段
    # ============================================================
    data['schema_dict'] = {
        ('a', 'p'): None,
        ('s', 'p'): None
    }

    data['schema_dict1'] = {
        ('s', 'p'): None
    }

    data['schema_dict2'] = {
        ('a', 'p'): None
    }

    data['main_node'] = 'p'
    data['use_nodes'] = ('p', 'a', 's')

    data['mp'] = {
        ('p', 'a'): None,
        ('p', 's'): None
    }

    data['metapath_dict'] = {
        ('p', 'a', 'p'): None,
        ('p', 's', 'p'): None
    }

    data['num_nodes_dict'] = {
        'p': data['p'].x.size(0),
        'a': data['a'].x.size(0),
        's': data['s'].x.size(0)
    }

    print("DBLP 数据加载完成:")
    print(data)
    print("节点类型:", data.node_types)
    print("边类型:", data.edge_types)

    return data
def load_Aminer_Large():
    path = "./data/Aminer/"
    ratio = [1, 5, 10, 20]
    data = HeteroData()
    label = np.loadtxt(path + "paper_label.txt").astype("int64")
    PA = np.loadtxt(path + "paper_author.txt").astype("int64")
    PC = np.loadtxt(path + "paper_conference.txt").astype("int64")
    PR = np.loadtxt(path + "paper_type.txt").astype("int64")

    data[('P', 'A')].edge_index = torch.from_numpy(PA).t().contiguous()
    data[('A', 'P')].edge_index = torch.from_numpy(PA).t().contiguous()[[1, 0]]
    data[('P', 'C')].edge_index = torch.from_numpy(PC).t().contiguous()
    data[('C', 'P')].edge_index = torch.from_numpy(PC).t().contiguous()[[1, 0]]
    data[('P', 'R')].edge_index = torch.from_numpy(PR).t().contiguous()
    data[('R', 'P')].edge_index = torch.from_numpy(PR).t().contiguous()[[1, 0]]
    data['P'].y = torch.from_numpy(label[:, -1])
    ################################################################################
    data['P'].x = make_sparse_eye(127623)
    data['A'].x = make_sparse_eye(164473)
    data['R'].x = make_sparse_eye(147251)
    data['C'].x = make_sparse_eye(101)
    schema_dict = {
        ('A', 'P'): None,
        ('R', 'P'): None,
        ('C', 'P'): None
    }
    data['schema_dict'] = schema_dict
    data['schema_dict1'] = {
        ('A', 'P'): None,
        ('R', 'P'): None
    }
    data['schema_dict2'] = {
        ('A', 'P'): None,
        ('C', 'P'): None
    }
    data['schema_dict3'] = {
        ('R', 'P'): None,
        ('C', 'P'): None
    }
    data['main_node'] = 'P'
    data['use_nodes'] = ('P', 'A', 'R', 'C')
    data['label'] = torch.from_numpy(label)
    data['mp'] = {
        ('P', 'A'): None,
        ('P', 'R'): None,
        ('P', 'C'): None
    }
    data['num_nodes_dict'] = {
        'P': 127623,
        'R': 147251,
        'C': 101,
        'A': 164473
    }
    for r in ratio:
        mask = train_test_split(
            data['P'].y.detach().cpu().numpy(), seed=np.random.randint(0, 35456, size=1),
            train_examples_per_class=r,
            val_size=1000, test_size=None)
        train_mask_l = f"{r}_train_mask"
        train_mask = mask['train'].astype(bool)
        val_mask_l = f"{r}_val_mask"
        val_mask = mask['val'].astype(bool)

        test_mask_l = f"{r}_test_mask"
        test_mask = mask['test'].astype(bool)

        data['P'][train_mask_l] = train_mask
        data['P'][val_mask_l] = val_mask
        data['P'][test_mask_l] = test_mask
    return data


def sample_edge_index(sample_size, edge_index):
    # [2, num_edges] -> [num_edges, 2]. index 1 is dst.
    num_nodes = int(edge_index[1].max() + 1)
    e = edge_index.clone().T
    buc = torch.zeros(num_nodes, dtype=torch.long, device=e.device)
    r = torch.randperm(e.shape[0], dtype=torch.long, device=e.device)
    e = e[r]

    edge_list = []
    for edge in e:
        _, dst = edge
        if buc[dst] < sample_size:
            edge_list.append(edge)
            buc[dst] += 1

    edge_index = torch.stack(edge_list)
    return edge_index.T

def build_pubmed(n_label=300, n_conf=5000, n_author=800000, n_cite=800000, glove=False):
    """
    This is Implementation of Large Heterogeneous Graph Construction (Multi-Label)
    Because Original Graph too Sparse, therefore sample a part data.
    n_label represents sample label numbers
    n_conf represents sample conference numbers
    n_author represents sample author numbers
    n_cite represents sample citation numbers
    glove represents use Glove features for Paper if True.
    """
    term = {}
    cite = {}
    re_cite = {}
    author = {}
    conf = {}
    conf_feat = []
    model = KeyedVectors.load_word2vec_format('./data/glove.6B.100ff.txt', binary=False)
    paths = "./data/PGB"
    dirs = os.listdir(paths)
    for index, name in enumerate(dirs):
        path = os.path.join(paths, name)
        file = open(path, 'r', encoding='utf-8')

        for i in file.readlines():
            da = json.loads(i)

            if da["mesh"] != []:
                for ter in da["mesh"]:
                    if ter['term'] not in term:
                        term[ter['term']] = 0
                    else:
                        term[ter['term']] += 1

            if da["outbound_citations"] != []:
                for ci in da["outbound_citations"]:
                    if int(ci) not in cite:
                        cite[int(ci)] = 0
                    else:
                        cite[int(ci)] += 1

            # if da["inbound_citations"] != []:
            #     for ci in da["inbound_citations"]:
            #         if int(ci) not in re_cite:
            #             re_cite[int(ci)] = 0
            #         else:
            #             re_cite[int(ci)] += 1

            # Not evaluate Author Disambiguation Task. Therefore, simple cat author name.
            for au in da["authors"]:
                if au["middle"] != [] and au["first"].strip() + au["middle"][0].strip() + au[
                    "last"].strip() not in author:
                    author[au["first"].strip() + au["middle"][0].strip() + au["last"].strip()] = 0
                if au["middle"] != [] and au["first"].strip() + au["middle"][0].strip() + au["last"].strip() in author:
                    author[au["first"].strip() + au["middle"][0].strip() + au["last"].strip()] += 1
                if au["middle"] == [] and au["first"].strip() + au["last"].strip() not in author:
                    author[au["first"].strip() + au["last"].strip()] = 0
                if au["middle"] == [] and au["first"].strip() + au["last"].strip() in author:
                    author[au["first"].strip() + au["last"].strip()] += 1

            ############################################################################
            #         if da["outbound_citations"] != []:
            #             for ci in da["outbound_citations"]:
            #                 if int(ci) not in cite:
            #                     cite[int(ci)] = len(cite.keys())
            # if da["inbound_citations"] != []:
            #     for ci in da["inbound_citations"]:
            #         if int(ci) not in cite:
            #             cite[int(ci)] = len(cite.keys())
            #         for au in da["authors"]:
            #             if au["middle"] != [] and au["first"].strip() + au["middle"][0].strip() + au["last"].strip() not in author:
            #                 author[au["first"].strip() + au["middle"][0].strip() + au["last"].strip()] = len(author.keys())
            #             elif au["first"].strip() + au["last"].strip() not in author:
            #                 author[au["first"].strip() + au["last"].strip()] = len(author.keys())
            #############################################################################

            if da["journal"] not in conf:
                conf[da["journal"]] = 0
            else:
                conf[da["journal"]] += 1
                # word_vectors = [model[word] for word in da["journal"].split() if word in model]
                # conf_feat.append([np.mean(word_vectors, axis=0)])
        file.close()

    paper_ref = []
    paper_conf = []
    paper_label = []
    paper_author = []
    term_dict = {}
    term_label = {}
    conf_dict = {}
    conf_label = {}
    author_dict = {}
    author_label = {}
    cite_dict = {}
    cite_label = {}
    abstract = []
    year = []
    label = {}

    term2 = sorted(term.items(), key=lambda a: a[1], reverse=False)[-n_label:]
    for index, t in enumerate(term2):
        term_dict[t[0]] = len(term_dict.keys())
        term_label[t[0]] = index

    conf2 = sorted(conf.items(), key=lambda a: a[1], reverse=False)[-n_conf:-1]
    for index, t in enumerate(conf2):
        conf_dict[t[0]] = len(conf_dict.keys())
        conf_label[t[0]] = index

    author2 = sorted(author.items(), key=lambda a: a[1], reverse=False)[-n_author:-1]
    for index, t in enumerate(author2):
        author_dict[t[0]] = len(author_dict.keys())
        author_label[t[0]] = index

    cite2 = sorted(cite.items(), key=lambda a: a[1], reverse=False)[-n_cite:]
    for index, t in enumerate(cite2):
        cite_dict[t[0]] = len(cite_dict.keys())
        cite_label[t[0]] = index

    index = 0
    idd = 0
    for _, name in enumerate(dirs):
        path = os.path.join(paths, name)
        file = open(path, 'r', encoding='utf-8')
        print(path)
        for i in file.readlines():
            # print(index)
            paper = json.loads(i)
            if int(paper['pmid']) in cite_dict:
                idd += 1
            if paper["abstract"] == None:
                ab = paper["title"]
            else:
                ab = paper["abstract"]

            word_vectors = [model[word] for word in ab.split() if word in model]
            if paper["authors"] == [] or paper["mesh"] == [] \
                    or paper["year"] == None or paper["title"] == None or \
                    paper["abstract"] == None or word_vectors == []:
                continue
            l = []
            for ter in paper["mesh"]:
                if ter['term'] in term_dict:
                    l.append(term_label[ter['term']])
            if l == [] or paper["journal"] not in conf_dict:
                continue
            abstract.append([np.mean(word_vectors, axis=0)])

            for ci in paper["outbound_citations"]:
                if int(ci) in cite_dict:
                    paper_ref.append([index, cite_label[int(ci)]])
            # for ci in paper["inbound_citations"]:
            #     if int(ci) in cite:
            #         paper_ref.append([cite[int(ci)], index])

            label = np.zeros(n_label)
            label[l] = 1
            paper_label.append(label)
            year.append([index, paper["year"]])
            # if term[paper["mesh"][0]['term']] in ll:
            #     paper_label.append([index, label[term[paper["mesh"][0]['term']]]])
            #     year.append([index, paper["year"]])
            # paper_label.append([index, term[paper["mesh"][0]['term']]])
            paper_conf.append([index, conf_label[paper["journal"]]])
            for auth in paper["authors"]:
                if auth["middle"] != [] and auth["first"].strip() + auth["middle"][0].strip() + auth[
                    "last"].strip() in author_dict:
                    paper_author.append(
                        [index, author_label[auth["first"].strip() + auth["middle"][0].strip() + auth["last"].strip()]])
                elif auth["first"].strip() + auth["last"].strip() in author_dict:
                    paper_author.append([index, author_label[auth["first"].strip() + auth["last"].strip()]])
            index += 1
        file.close()
    print(idd)
    data = HeteroData()
    if glove:
        data['P'].x = torch.from_numpy(np.array(abstract))
        data['P'].x = torch.squeeze(data['P'].x)
    else:
        data['P'].x = make_sparse_eye(index)
    data['A'].x = make_sparse_eye(n_author)
    data['R'].x = make_sparse_eye(n_cite)
    data['C'].x = make_sparse_eye(n_conf)
    data[('P', 'A')].edge_index = torch.from_numpy(np.array(paper_author)).t().contiguous().long()
    data[('P', 'R')].edge_index = torch.from_numpy(np.array(paper_ref)).t().contiguous().long()
    data[('P', 'C')].edge_index = torch.from_numpy(np.array(paper_conf)).t().contiguous().long()
    data[('A', 'P')].edge_index = data[('P', 'A')].edge_index[[1, 0]]
    data[('R', 'P')].edge_index = data[('P', 'R')].edge_index[[1, 0]]
    data[('C', 'P')].edge_index = data[('P', 'C')].edge_index[[1, 0]]
    data['P'].y = torch.from_numpy(np.array(paper_label))
    data['year'] = torch.from_numpy(np.array(year))
    n = data['P'].y.size(0)
    mask = torch.zeros(n)
    mask[torch.nonzero(data['year'][:, 1] <= 2017)] = 1
    print(torch.count_nonzero(mask == 1))
    data['P']["train"] = mask.bool()
    mask = torch.zeros(n)
    mask[torch.nonzero(data['year'][:, 1] == 2018)] = 1
    print(torch.count_nonzero(mask == 1))
    data['P']["val"] = mask.bool()
    mask = torch.zeros(n)
    mask[torch.nonzero(data['year'][:, 1] >= 2019)] = 1
    print(torch.count_nonzero(mask == 1))
    data['P']["test"] = mask.bool()
    schema_dict = {
        ('A', 'P'): None,
        ('R', 'P'): None,
        ('C', 'P'): None
    }
    data['schema_dict'] = schema_dict
    data['schema_dict1'] = {
        ('A', 'P'): None,
        ('R', 'P'): None
    }
    data['schema_dict2'] = {
        ('A', 'P'): None,
        ('C', 'P'): None
    }
    data['schema_dict3'] = {
        ('R', 'P'): None,
        ('C', 'P'): None
    }
    data['main_node'] = 'P'
    data['use_nodes'] = ('P', 'A', 'R', 'C')
    data['mp'] = {
        ('P', 'A'): None,
        ('P', 'R'): None,
        ('P', 'C'): None
    }
    print(data['year'][:, 1].max())
    print(data)
    pickle.dump(data, open("PubMed.pk", "wb"))
    return data

def load_pubmed():
    path = "./PubMed.pk"
    with open(path, "rb") as f:
        data = pickle.load(f)

    return data
