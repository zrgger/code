import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv

class HeteroGNN(nn.Module):
    def __init__(self, metadata, in_channels_dict, hidden_channels, out_channels, dropout=0.0, project=True, device='cpu'):
        super(HeteroGNN, self).__init__()
        self.device = device
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.dropout = dropout

        node_types, edge_types = metadata
        # 统一边类型为三元组
        self.edge_triplets = []
        for et in edge_types:
            if len(et) == 2:
                src, dst = et
                self.edge_triplets.append((src, 'to', dst))
            elif len(et) == 3:
                self.edge_triplets.append(et)

        # 收集出现在边中的节点类型
        nodes_in_edges = set()
        for src, rel, dst in self.edge_triplets:
            nodes_in_edges.add(src)
            nodes_in_edges.add(dst)

        # 输入投影层
        self.lin_in = nn.ModuleDict()
        for ntype in nodes_in_edges:
            if ntype in in_channels_dict:
                self.lin_in[ntype] = nn.Linear(in_channels_dict[ntype], hidden_channels).to(device)

        # 两层 HeteroConv
        self.convs = nn.ModuleList()
        for _ in range(2):
            conv_dict = {}
            for et in self.edge_triplets:
                src, rel, dst = et
                conv_dict[(src, rel, dst)] = SAGEConv(hidden_channels, hidden_channels).to(device)
            self.convs.append(HeteroConv(conv_dict, aggr='max'))

        # 输出层动态创建
        self.lin_out = nn.ModuleDict()
        self.to(device)

    def forward(self, x_dict, edge_index_dict):
        # 设备统一
        for ntype in x_dict:
            x_dict[ntype] = x_dict[ntype].to(self.device)
        for key in edge_index_dict:
            edge_index_dict[key] = edge_index_dict[key].to(self.device)

        # 输入投影
        for ntype, lin in self.lin_in.items():
            if ntype in x_dict:
                x_dict[ntype] = lin(x_dict[ntype])

        # 边键转换为三元组
        new_edge_index_dict = {}
        for key, val in edge_index_dict.items():
            if len(key) == 2:
                src, dst = key
                rel = None
                for (s, r, d) in self.edge_triplets:
                    if s == src and d == dst:
                        rel = r
                        break
                if rel is None:
                    rel = 'to'
                new_edge_index_dict[(src, rel, dst)] = val
            else:
                new_edge_index_dict[key] = val

        # 异构图卷积
        for conv in self.convs:
            x_dict = conv(x_dict, new_edge_index_dict)
            for k in x_dict:
                x_dict[k] = F.relu(x_dict[k])
                x_dict[k] = F.dropout(x_dict[k], p=self.dropout, training=self.training)

        # 动态创建输出层
        for ntype in x_dict.keys():
            if ntype not in self.lin_out:
                self.lin_out[ntype] = nn.Linear(self.hidden_channels, self.out_channels).to(self.device)

        # 输出预测
        out_dict = {ntype: self.lin_out[ntype](x_dict[ntype]) for ntype in x_dict if ntype in self.lin_out}

        # 确定主节点类型
        main_ntype = getattr(self, 'node_type', None)
        if main_ntype is None:
            main_ntype = list(out_dict.keys())[0] if out_dict else list(x_dict.keys())[0]

        # 返回 logits 和 节点嵌入（最后一层卷积后的表示）
        embeddings = x_dict[main_ntype]   # (N, hidden_channels)
        logits = out_dict[main_ntype]     # (N, out_channels)

        # 确保输出二维
        if logits.dim() == 1:
            logits = logits.unsqueeze(-1)
        return logits, embeddings, None