import torch
import torch.nn.functional as F
from hetero2net.models import HeteroGNN
from hetero2net.dataset import load_dataset
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.cluster import KMeans
from collections import defaultdict

# ========== 配置 ==========
dataset_name = 'Yelp'          # 可选: ACM, IMDB, Yelp
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
hidden_channels = 256
dropout = 0.3
epochs = 200
ratio_list = [20, 40, 60]      # 每类样本数
metrics_list = ['micro-f1', 'macro-f1', 'auc']
cluster_metrics = ['nmi', 'ari']

# 聚类辅助损失参数
use_cluster_loss = True         # 是否启用聚类损失
cluster_loss_weight = 0.5       # 聚类损失权重
cluster_update_interval = 20    # 每多少 epoch 更新一次伪标签和中心

# ========== 加载数据 ==========
data, metadata = load_dataset(dataset_name)

# 自动检测主节点
potential_main = [nt for nt in data.node_types if hasattr(data[nt], 'y') or hasattr(data[nt], 'labels')]
if not potential_main:
    raise ValueError("未找到带标签的节点类型")
node_type = potential_main[0]
label_attr = 'y' if hasattr(data[node_type], 'y') else 'labels'
y_all = getattr(data[node_type], label_attr)

if y_all.dim() == 1:
    num_classes = len(torch.unique(y_all))
    is_multilabel = False
else:
    num_classes = y_all.shape[1]
    is_multilabel = True
print(f"主节点: {node_type}, 标签形状: {y_all.shape}, 类别数: {num_classes}, 多标签: {is_multilabel}")

# 移动到设备
for k, v in data.x_dict.items():
    data.x_dict[k] = v.to(device)
for k, v in data.edge_index_dict.items():
    data.edge_index_dict[k] = v.to(device)
setattr(data[node_type], label_attr, getattr(data[node_type], label_attr).to(device))

in_channels_dict = {nt: data.x_dict[nt].shape[1] for nt in data.node_types}

# ========== 辅助函数：生成按类样本数的掩码 ==========
def generate_masks_by_class(labels, num_train_per_class, val_size=1000, seed=0):
    np.random.seed(seed)
    labels = labels.cpu().numpy() if torch.is_tensor(labels) else labels
    num_nodes = len(labels)
    if is_multilabel:
        train_idx = np.random.choice(num_nodes, num_train_per_class, replace=False)
        remaining = np.setdiff1d(np.arange(num_nodes), train_idx)
        val_idx = np.random.choice(remaining, min(val_size, len(remaining)), replace=False)
        test_idx = np.setdiff1d(remaining, val_idx)
    else:
        unique_classes = np.unique(labels)
        train_idx = []
        for c in unique_classes:
            c_idx = np.where(labels == c)[0]
            sample = np.random.choice(c_idx, num_train_per_class, replace=len(c_idx) < num_train_per_class)
            train_idx.extend(sample)
        train_idx = np.array(train_idx)
        remaining = np.setdiff1d(np.arange(num_nodes), train_idx)
        val_idx = np.random.choice(remaining, min(val_size, len(remaining)), replace=False)
        test_idx = np.setdiff1d(remaining, val_idx)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    return train_mask, val_mask, test_mask

# 准备掩码
for ratio in ratio_list:
    if not hasattr(data[node_type], f'{ratio}_train_mask'):
        y = getattr(data[node_type], label_attr).cpu()
        train, val, test = generate_masks_by_class(y, ratio, val_size=1000)
        setattr(data[node_type], f'{ratio}_train_mask', train)
        setattr(data[node_type], f'{ratio}_val_mask', val)
        setattr(data[node_type], f'{ratio}_test_mask', test)

# ========== DEC 聚类损失函数 ==========
def kl_cluster_loss(embeddings, n_clusters):
    """
    基于学生 t 分布的 KL 散度聚类损失 (DEC)
    embeddings: (N, hidden_channels)
    n_clusters: 聚类数
    """
    # 1. 初始化簇中心（可使用 KMeans 离线计算，这里简化：前几轮随机）
    if not hasattr(kl_cluster_loss, 'centers'):
        # 第一次随机初始化
        kl_cluster_loss.centers = torch.randn(n_clusters, embeddings.size(1), device=embeddings.device)
        kl_cluster_loss.centers = F.normalize(kl_cluster_loss.centers, p=2, dim=1)
    # 2. 计算学生 t 分布 (q)
    emb_norm = F.normalize(embeddings, p=2, dim=1)
    centers_norm = F.normalize(kl_cluster_loss.centers, p=2, dim=1)
    dist = torch.cdist(emb_norm, centers_norm) ** 2
    q = 1.0 / (1.0 + dist)
    q = q / q.sum(dim=1, keepdim=True)
    # 3. 目标分布 p (将 q 平方然后归一化)
    p = q ** 2 / q.sum(dim=0, keepdim=True)
    p = p / p.sum(dim=1, keepdim=True)
    # 4. KL 散度
    loss = (p * torch.log(p / (q + 1e-10))).sum() / embeddings.size(0)
    return loss

# ========== 评估函数 ==========
def evaluate_classification(y_true, y_pred, metric='micro-f1'):
    if y_true.ndim == 1:
        unique = np.unique(y_true)
        if len(unique) == 2:
            if metric == 'auc':
                return roc_auc_score(y_true, y_pred.ravel())
            y_pred_class = (y_pred.ravel() > 0.5).astype(int)
            return f1_score(y_true, y_pred_class, average='binary')
        else:
            y_pred_class = np.argmax(y_pred, axis=1) if y_pred.ndim > 1 else (y_pred > 0.5).astype(int)
            if metric == 'auc':
                return roc_auc_score(y_true, y_pred, multi_class='ovr', average='macro')
            return f1_score(y_true, y_pred_class, average='micro' if metric=='micro-f1' else 'macro')
    else:
        y_pred_bin = (y_pred > 0.5).astype(int)
        if metric == 'auc':
            return roc_auc_score(y_true, y_pred, average='macro')
        return f1_score(y_true, y_pred_bin, average='micro' if metric=='micro-f1' else 'macro')

def evaluate_clustering(y_true, embeddings, metric='nmi', n_clusters=None):
    if n_clusters is None:
        n_clusters = num_classes if is_multilabel else len(np.unique(y_true))
    n_clusters = min(n_clusters, len(embeddings))
    if n_clusters <= 1:
        return np.nan
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init='auto')
    y_pred = kmeans.fit_predict(embeddings)
    if is_multilabel:
        scores = []
        for i in range(y_true.shape[1]):
            y_true_i = y_true[:, i]
            if len(np.unique(y_true_i)) < 2:
                continue
            if metric == 'nmi':
                s = normalized_mutual_info_score(y_true_i, y_pred)
            else:
                s = adjusted_rand_score(y_true_i, y_pred)
            scores.append(s)
        return np.mean(scores) if scores else np.nan
    else:
        if metric == 'nmi':
            return normalized_mutual_info_score(y_true, y_pred)
        else:
            return adjusted_rand_score(y_true, y_pred)

# ========== 训练与测试 ==========
for ratio in ratio_list:
    print(f"\n===== 每类训练样本数: {ratio} =====")
    train_mask = data[node_type][f'{ratio}_train_mask'].to(device)
    val_mask   = data[node_type][f'{ratio}_val_mask'].to(device)
    test_mask  = data[node_type][f'{ratio}_test_mask'].to(device)

    # 重新初始化模型
    model = HeteroGNN(metadata, in_channels_dict, hidden_channels, num_classes, dropout, True, device).to(device)
    model.node_type = node_type
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)

    best_val_f1 = 0
    best_state = None

    # 用于聚类辅助损失的迭代变量
    if use_cluster_loss:
        n_clusters = num_classes if not is_multilabel else num_classes  # 多标签时仍用类别数作为簇数

    for epoch in range(1, epochs+1):
        model.train()
        optimizer.zero_grad()
        logits, embeddings, _ = model(data.x_dict, data.edge_index_dict)
        y_true = getattr(data[node_type], label_attr)[train_mask]

        # 形状适配
        if y_true.dim() == 1:
            if is_multilabel:
                y_true = F.one_hot(y_true, num_classes).float()
            elif num_classes == 2:
                y_true = y_true.float().unsqueeze(-1)
            else:
                y_true = y_true.long()
        else:
            y_true = y_true.float()

        # 分类损失
        if is_multilabel or num_classes == 2:
            cls_loss = F.binary_cross_entropy_with_logits(logits[train_mask], y_true)
        else:
            cls_loss = F.cross_entropy(logits[train_mask], y_true)

        # 聚类辅助损失
        if use_cluster_loss and epoch % cluster_update_interval == 0:
            with torch.no_grad():
                # 用当前嵌入重新初始化簇中心（更好适应）
                emb_np = embeddings.detach().cpu().numpy()
                kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init='auto')
                kmeans.fit(emb_np)
                centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float, device=device)
                # 更新 DEC 中的中心
                kl_cluster_loss.centers = centers
        cluster_loss = kl_cluster_loss(embeddings, n_clusters) if use_cluster_loss else torch.tensor(0.0).to(device)
        loss = cls_loss + cluster_loss_weight * cluster_loss

        loss.backward()
        optimizer.step()

        # 验证集评估
        model.eval()
        with torch.no_grad():
            logits_val = logits[val_mask]
            y_true_val = getattr(data[node_type], label_attr)[val_mask].cpu().numpy()
            if is_multilabel or num_classes == 2:
                y_pred_val = torch.sigmoid(logits_val).cpu().numpy()
            else:
                y_pred_val = torch.softmax(logits_val, dim=-1).cpu().numpy()
            val_cls = {m: evaluate_classification(y_true_val, y_pred_val, m) for m in metrics_list}
            embeds_val = embeddings[val_mask].cpu().numpy()
            val_cluster = {m: evaluate_clustering(y_true_val, embeds_val, m) for m in cluster_metrics}
            val_metrics = {**val_cls, **val_cluster}

        if epoch % 20 == 0 or epoch == 1:
            print(f'Epoch {epoch:03d}, Loss: {loss.item():.4f} (cls: {cls_loss.item():.4f}, clust: {cluster_loss.item():.4f}), Val: {val_metrics}')

        # 保存最佳模型
        current_f1 = val_cls.get('macro-f1', val_cls.get('micro-f1', 0))
        if current_f1 > best_val_f1:
            best_val_f1 = current_f1
            best_state = model.state_dict()

    # 测试
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, embeddings, _ = model(data.x_dict, data.edge_index_dict)
        logits_test = logits[test_mask]
        y_true_test = getattr(data[node_type], label_attr)[test_mask].cpu().numpy()
        if is_multilabel or num_classes == 2:
            y_pred_test = torch.sigmoid(logits_test).cpu().numpy()
        else:
            y_pred_test = torch.softmax(logits_test, dim=-1).cpu().numpy()
        test_cls = {m: evaluate_classification(y_true_test, y_pred_test, m) for m in metrics_list}
        embeds_test = embeddings[test_mask].cpu().numpy()
        test_cluster = {m: evaluate_clustering(y_true_test, embeds_test, m) for m in cluster_metrics}
        test_metrics = {**test_cls, **test_cluster}
    print(f'最终测试结果 (ratio={ratio}): {test_metrics}')