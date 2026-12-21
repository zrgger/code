from sklearn.cluster import KMeans
import numpy as np
import torch
import torch.nn.functional as F


def run_kmeans(x, clusters, tau):
    if isinstance(clusters, int):
        clusters = [clusters]

    x_np = x.cpu().detach().numpy()
    results = {
        'im2cluster': [],
        'centroids': [],
        'density': []
    }

    for seed, num_cluster in enumerate(clusters):
        kmeans = KMeans(
            n_clusters=num_cluster,
            random_state=seed,
            n_init=10,
            max_iter=300
        )

        im2cluster_np = kmeans.fit_predict(x_np)
        centroids_np = kmeans.cluster_centers_

        # 计算样本到所属聚类中心的距离
        distances = np.linalg.norm(
            x_np - centroids_np[im2cluster_np],
            axis=1
        )

        density_np = np.zeros(num_cluster)

        for c in range(num_cluster):
            cluster_dist = distances[im2cluster_np == c]

            if len(cluster_dist) > 1:
                density_np[c] = cluster_dist.mean() / np.log(len(cluster_dist) + 5)

        dmax = density_np.max()

        for c in range(num_cluster):
            if density_np[c] == 0:
                density_np[c] = dmax

        density_np = np.clip(
            density_np,
            np.percentile(density_np, 10),
            np.percentile(density_np, 90)
        )

        if density_np.mean() > 0:
            density_np = tau * density_np / density_np.mean()
        else:
            density_np = np.ones(num_cluster) * tau

        centroids = torch.FloatTensor(centroids_np).cuda()
        centroids = F.normalize(centroids, p=2, dim=1)

        im2cluster = torch.LongTensor(im2cluster_np).cuda()
        density = torch.FloatTensor(density_np).cuda()

        results['centroids'].append(centroids)
        results['density'].append(density)
        results['im2cluster'].append(im2cluster)

    return results