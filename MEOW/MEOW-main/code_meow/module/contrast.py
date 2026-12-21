import torch
import torch.nn.functional as F

from .cluster import run_kmeans


def InfoNce(z_anchor, z, cluster_result, num_clusters, tau):
    # ==========================
    # 修复：num_clusters 可能是 int
    # 统一转成 list，避免 len(num_clusters) 报错
    # ==========================
    if isinstance(num_clusters, int):
        num_clusters = [num_clusters]

    k_times = len(num_clusters)

    loss_info = 0.0

    for k in range(k_times):
        im2cluster = cluster_result['im2cluster'][k]
        centroids = cluster_result['centroids'][k]
        density = cluster_result['density'][k]

        pos_proto_id = im2cluster

        pos_prototypes = centroids[pos_proto_id]

        logits_proto = torch.mm(z_anchor, centroids.t())

        logits_proto /= density.unsqueeze(0)

        labels_proto = pos_proto_id

        loss_proto = F.cross_entropy(logits_proto, labels_proto)

        pos_sim = torch.sum(z_anchor * z, dim=1) / tau

        logits_info = torch.mm(z_anchor, z.t()) / tau

        labels_info = torch.arange(
            z_anchor.shape[0],
            device=z_anchor.device
        )

        loss_ins = F.cross_entropy(logits_info, labels_info)

        loss_info = loss_info + loss_ins + loss_proto

    loss_info = loss_info / k_times

    return loss_info


def Info_and_Proto(z_anchor, z, num_clusters, tau):
    # ==========================
    # 修复：num_clusters 可能是 int
    # 统一转成 list
    # ==========================
    if isinstance(num_clusters, int):
        num_clusters = [num_clusters]

    cluster_result = run_kmeans(z, num_clusters, tau)

    loss_info = InfoNce(
        z_anchor,
        z,
        cluster_result,
        num_clusters,
        tau
    )

    loss_proto = 0.0

    k_times = len(num_clusters)

    for k in range(k_times):
        im2cluster = cluster_result['im2cluster'][k]
        centroids = cluster_result['centroids'][k]
        density = cluster_result['density'][k]

        pos_proto_id = im2cluster
        pos_prototypes = centroids[pos_proto_id]

        logits = torch.mm(z, centroids.t())
        logits /= density.unsqueeze(0)

        labels = pos_proto_id

        loss_proto = loss_proto + F.cross_entropy(logits, labels)

    loss_proto = loss_proto / k_times

    return loss_info, loss_proto