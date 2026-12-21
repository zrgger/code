from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import get_laplacian
from torch_geometric.data import Data, HeteroData
from torch_geometric.nn import Linear
from .contrast import *


class SGC(nn.Module):
    def __init__(self, nlayers, in_dim, emb_dim, dropout):
        super(SGC, self).__init__()
        self.dropout = dropout
        self.linear = Linear(in_dim, emb_dim, bias=True, weight_initializer='glorot')
        self.k = nlayers

    def forward(self, x, g):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = torch.relu(self.linear(x))
        for _ in range(self.k):
            x = g.matmul(x)
        return x


class CSR(nn.Module):
    def __init__(
        self,
        args,
        encoder,
        encoder2,
        HR_encoder,
        slove_node=None,
        target_feat_dim=None,
    ):
        super().__init__()
        self.encoder = encoder
        self.encoder2 = encoder2
        self.hr_encoder = HR_encoder
        self.args = args
        self.node_type = slove_node
        self.tau = args.tau

        self.gcn_Encoder = nn.ModuleDict()
        self.heter_Encoder = nn.ModuleDict()
        self.project = nn.ModuleDict()
        self.CL_loss = nn.ModuleDict()
        self.homo_proj = nn.ModuleDict()
        self.heter_proj = nn.ModuleDict()

        g_type = args.g_type

        # ==========================================================
        # Recoverability-guided relation calibration.
        # beta^r: learnable relation calibration weight.
        # alpha^r: counterfactual semantic recoverability target.
        # ==========================================================
        self.rel_g_types = [str(i) for i in g_type]
        self.rel_logits = nn.ParameterDict({
            str(rel): nn.Parameter(torch.zeros(1))
            for rel in self.rel_g_types
        })
        self.cached_alpha = None
        self.cached_alpha_epoch = -1

        self.homo_layer = self.heter_layer = args.homo_layer
        for i in g_type:
            i = str(i)
            self.gcn_Encoder[i] = Linear(
                -1, self.encoder.out_channels, bias=False, weight_initializer='kaiming_uniform'
            )
            self.heter_Encoder[i] = Linear(
                -1, self.encoder.out_channels, bias=False, weight_initializer='kaiming_uniform'
            )

            self.homo_proj[i] = nn.Sequential(
                nn.Linear(self.encoder.out_channels, self.encoder.out_channels, bias=True),
                nn.BatchNorm1d(self.encoder.out_channels),
                nn.ReLU(),
                nn.Linear(self.encoder.out_channels, self.encoder.out_channels, bias=True),
            )
            self.heter_proj[i] = nn.Sequential(
                nn.Linear(self.encoder.out_channels, self.encoder.out_channels, bias=True),
                nn.BatchNorm1d(self.encoder.out_channels),
                nn.ReLU(),
                nn.Linear(self.encoder.out_channels, self.encoder.out_channels, bias=True),
            )

        self.contrast_l = Contrast2(self.encoder.out_channels, self.encoder.out_channels, 0, self.tau)

        self.act = nn.ReLU()
        self.bn = nn.BatchNorm1d(self.encoder.out_channels)
        self.pos = args.n_pos
        self.homo_drop = nn.Dropout(args.homo_drop)
        self.target_proj = nn.Sequential(
            nn.Linear(self.encoder.out_channels, self.encoder.out_channels, bias=True),
            nn.BatchNorm1d(self.encoder.out_channels),
            nn.ReLU(),
            nn.Linear(self.encoder.out_channels, self.encoder.out_channels, bias=True),
        )

        # ==========================================================
        # MAE branch: target-node masked feature reconstruction.
        # ==========================================================
        self.target_feat_dim = target_feat_dim
        if target_feat_dim is not None:
            self.mae_mask_token = nn.Parameter(torch.zeros(1, target_feat_dim))
            nn.init.xavier_uniform_(self.mae_mask_token)

            self.mae_decoder = nn.Sequential(
                nn.Linear(self.encoder.out_channels, self.encoder.out_channels, bias=True),
                nn.BatchNorm1d(self.encoder.out_channels),
                nn.ReLU(),
                nn.Dropout(getattr(args, 'decoder_dropout', getattr(args, 'encoder_dropout', 0.2))),
                nn.Linear(self.encoder.out_channels, target_feat_dim, bias=True),
            )
        else:
            self.mae_mask_token = None
            self.mae_decoder = None

        self.last_loss_dict = {
            'cl': 0.0,
            'mae': 0.0,
            'cal': 0.0,
            'total': 0.0,
            'alpha': {},
            'beta': {},
        }

    def reset_parameters(self):
        self.encoder.reset_parameters()

    def forward(self, x_dict, edge_index_dict, graph, **kwargs):
        z = self.encoder(x_dict, edge_index_dict, **kwargs)
        return z

    def train_step(self, args, cur_epoch, graph: Union[Data, HeteroData], alpha: float = 0.) -> torch.Tensor:
        return self.train_step_hetero(args, cur_epoch, graph)

    def _clone_x_dict(self, x_dict):
        return {k: v.clone() for k, v in x_dict.items()}

    def _mask_target_features(self, x_dict, target_type, mask_rate, mask_idx=None):
        """
        Mask target node features.
        If mask_idx is provided, use the same masked nodes for original and counterfactual graphs.
        """
        out_x_dict = self._clone_x_dict(x_dict)
        x_ori = x_dict[target_type].clone()
        num_nodes = x_ori.size(0)

        if mask_idx is None:
            num_mask = max(1, int(num_nodes * mask_rate))
            mask_idx = torch.randperm(num_nodes, device=x_ori.device)[:num_mask]
        else:
            mask_idx = mask_idx.to(x_ori.device)

        num_mask = mask_idx.numel()
        if self.mae_mask_token is not None and self.mae_mask_token.size(1) == x_ori.size(1):
            out_x_dict[target_type][mask_idx] = self.mae_mask_token.to(x_ori.dtype).expand(num_mask, -1)
        else:
            out_x_dict[target_type][mask_idx] = 0.0

        return out_x_dict, x_ori, mask_idx

    def _mae_reconstruction_loss(self, z_target_masked, x_ori, mask_idx):
        if self.mae_decoder is None:
            return z_target_masked.new_tensor(0.0)
        x_rec = self.mae_decoder(z_target_masked)
        return F.mse_loss(x_rec[mask_idx], x_ori[mask_idx])

    # ==========================================================
    # Relation calibration utilities.
    # ==========================================================
    def _uniform_relation_alpha(self, active_g_types, device):
        active_g_types = [str(g) for g in active_g_types]
        n = max(1, len(active_g_types))
        return {
            g: torch.tensor(1.0 / n, device=device)
            for g in active_g_types
        }

    def _get_beta_dict(self, active_g_types, device):
        """
        beta^r: learnable relation calibration weights.
        """
        active_g_types = [str(g) for g in active_g_types]
        valid_g_types = [g for g in active_g_types if g in self.rel_logits]

        if len(valid_g_types) == 0:
            return self._uniform_relation_alpha(active_g_types, device)

        logits = torch.cat([self.rel_logits[g] for g in valid_g_types], dim=0).to(device)
        beta = F.softmax(logits, dim=0)

        beta_dict = {}
        for idx, g in enumerate(valid_g_types):
            beta_dict[g] = beta[idx]

        # Fallback for unseen relation types.
        for g in active_g_types:
            if g not in beta_dict:
                beta_dict[g] = torch.tensor(1.0 / max(1, len(active_g_types)), device=device)

        return beta_dict

    def _match_edge_types_for_gtype(self, edge_index_dict, g_type, target_type):
        """
        Match direct heterogeneous edge types corresponding to a meta relation g_type.

        Example:
            target_type = 'b'
            g_type = 'bsb'
            matched edge types: ('b','to','s') and ('s','to','b')
        """
        g_type = str(g_type)
        target_type = str(target_type)
        matched = []

        for edge_type in edge_index_dict:
            src, rel, dst = edge_type
            src, dst = str(src), str(dst)

            if src == target_type:
                candidate = src + dst + src
            elif dst == target_type:
                candidate = dst + src + dst
            else:
                continue

            if candidate == g_type:
                matched.append(edge_type)

        return matched

    def _intervene_one_edge_index(self, edge_index, mode='remove', drop_ratio=0.5):
        """Apply relation-level intervention to one edge_index."""
        device = edge_index.device
        num_edges = edge_index.size(1)

        if mode == 'remove':
            return torch.empty((2, 0), dtype=edge_index.dtype, device=device)

        if num_edges == 0:
            return edge_index

        if mode == 'permute':
            # Permute source-side nodes while preserving target-side nodes.
            perm = torch.randperm(num_edges, device=device)
            new_edge_index = edge_index.clone()
            new_edge_index[0] = edge_index[0, perm]
            return new_edge_index

        if mode == 'drop':
            keep_num = max(1, int(num_edges * (1.0 - drop_ratio)))
            perm = torch.randperm(num_edges, device=device)[:keep_num]
            return edge_index[:, perm]

        raise ValueError(f"Unknown counterfactual mode: {mode}")

    def _make_counterfactual_edge_index_dict(
        self,
        edge_index_dict,
        g_type,
        target_type,
        mode='remove',
        drop_ratio=0.5,
    ):
        """Construct a counterfactual edge_index_dict for a given meta relation g_type."""
        cf_edge_index_dict = {k: v.clone() for k, v in edge_index_dict.items()}

        matched_edge_types = self._match_edge_types_for_gtype(
            edge_index_dict=edge_index_dict,
            g_type=g_type,
            target_type=target_type,
        )

        for edge_type in matched_edge_types:
            cf_edge_index_dict[edge_type] = self._intervene_one_edge_index(
                cf_edge_index_dict[edge_type],
                mode=mode,
                drop_ratio=drop_ratio,
            )

        return cf_edge_index_dict

    def _compute_mae_error_with_edges(
        self,
        x_dict,
        edge_index_dict,
        target_type,
        mask_rate,
        mask_idx=None,
    ):
        """Compute target-node MAE reconstruction error under a given edge_index_dict."""
        masked_x_dict, x_ori, mask_idx = self._mask_target_features(
            x_dict,
            target_type,
            mask_rate,
            mask_idx=mask_idx,
        )

        z_masked = self.encoder(masked_x_dict, edge_index_dict)
        z_target_masked = z_masked[-1][target_type]

        loss_rec = self._mae_reconstruction_loss(
            z_target_masked,
            x_ori,
            mask_idx,
        )

        return loss_rec, mask_idx

    def _compute_relation_alpha(
        self,
        args,
        graph,
        x_dict,
        edge_index_dict,
        target_type,
        active_g_types,
    ):
        """
        Compute alpha^r from relation-counterfactual MAE recoverability.

        alpha^r = softmax(Delta^r / tau)
        Delta^r = Rec(G^{cf(r)}) - Rec(G)
        """
        device = x_dict[target_type].device
        active_g_types = [str(g) for g in active_g_types]

        if self.mae_decoder is None or len(active_g_types) == 0:
            return self._uniform_relation_alpha(active_g_types, device)

        mask_rate = float(getattr(args, 'mask_rate', 0.1))
        cf_mode = str(getattr(args, 'rel_cal_mode', 'remove'))
        drop_ratio = float(getattr(args, 'rel_cal_drop_ratio', 0.5))
        rel_cal_tau = float(getattr(args, 'rel_cal_tau', 1.0))

        was_training = self.training
        self.eval()

        with torch.no_grad():
            base_rec, mask_idx = self._compute_mae_error_with_edges(
                x_dict=x_dict,
                edge_index_dict=edge_index_dict,
                target_type=target_type,
                mask_rate=mask_rate,
                mask_idx=None,
            )

            delta_list = []
            for g_type in active_g_types:
                cf_edge_index_dict = self._make_counterfactual_edge_index_dict(
                    edge_index_dict=edge_index_dict,
                    g_type=g_type,
                    target_type=target_type,
                    mode=cf_mode,
                    drop_ratio=drop_ratio,
                )

                cf_rec, _ = self._compute_mae_error_with_edges(
                    x_dict=x_dict,
                    edge_index_dict=cf_edge_index_dict,
                    target_type=target_type,
                    mask_rate=mask_rate,
                    mask_idx=mask_idx,
                )

                delta = cf_rec - base_rec
                delta_list.append(delta)

            delta_tensor = torch.stack(delta_list)
            alpha = F.softmax(delta_tensor / max(rel_cal_tau, 1e-6), dim=0)

            alpha_dict = {
                g: alpha[idx].detach()
                for idx, g in enumerate(active_g_types)
            }

        if was_training:
            self.train()

        return alpha_dict

    def train_step_hetero(self, args, cur_epoch, graph: HeteroData) -> torch.Tensor:
        x_dict, edge_index_dict = graph.x_dict, graph.edge_index_dict
        init_x_dict = self._clone_x_dict(x_dict)
        target_type = [t for t in graph.node_types if graph[t].get('y') is not None][0]

        # =========================
        # Original RASH contrastive branch.
        # =========================
        multip_g = self.hr_encoder(init_x_dict, edge_index_dict, graph, self.encoder2, target_type)
        z = self.encoder(init_x_dict, edge_index_dict)
        z1 = z[-1]

        homo_mg, heter_mg = multip_g[0], multip_g[1]
        target_feat = init_x_dict[target_type]
        device = target_feat.device

        active_g_types = [
            str(g_type)
            for g_type in heter_mg
            if str(g_type).startswith(str(target_type))
        ]

        # =========================
        # Recoverability-guided relation calibration.
        # =========================
        use_rel_cal = bool(getattr(args, 'use_rel_cal', 0))
        rel_cal_warmup = int(getattr(args, 'rel_cal_warmup', 20))
        rel_cal_interval = int(getattr(args, 'rel_cal_interval', 5))
        rel_weight_source = str(getattr(args, 'rel_weight_source', 'beta'))

        if use_rel_cal and cur_epoch >= rel_cal_warmup:
            need_update_alpha = (
                self.cached_alpha is None
                or self.cached_alpha_epoch < 0
                or (cur_epoch - self.cached_alpha_epoch) >= rel_cal_interval
            )

            if need_update_alpha:
                alpha_dict = self._compute_relation_alpha(
                    args=args,
                    graph=graph,
                    x_dict=init_x_dict,
                    edge_index_dict=edge_index_dict,
                    target_type=target_type,
                    active_g_types=active_g_types,
                )
                self.cached_alpha = {str(k): v.detach() for k, v in alpha_dict.items()}
                self.cached_alpha_epoch = cur_epoch
            else:
                alpha_dict = self.cached_alpha
        else:
            alpha_dict = self._uniform_relation_alpha(active_g_types, device)

        beta_dict = self._get_beta_dict(active_g_types, device)

        # L_cal: align learnable beta^r with counterfactual alpha^r.
        loss_cal = target_feat.new_tensor(0.0)
        if use_rel_cal and cur_epoch >= rel_cal_warmup and len(active_g_types) > 0:
            for g_type in active_g_types:
                if g_type in alpha_dict and g_type in beta_dict:
                    loss_cal = loss_cal + (beta_dict[g_type] - alpha_dict[g_type].detach()).pow(2)
            loss_cal = loss_cal / max(1, len(active_g_types))

        # =========================
        # Relation-weighted contrastive loss.
        # =========================
        cl_loss = target_feat.new_tensor(0.0)
        relation_loss_log = {}

        for _, g_type in enumerate(heter_mg):
            g_type = str(g_type)
            if not g_type.startswith(str(target_type)):
                continue

            # Homophilic view / low-pass branch.
            homo = target_feat.clone()
            for _ in range(self.homo_layer):
                homo = homo_mg[g_type].matmul(self.homo_drop(homo))

            homo = self.gcn_Encoder[g_type](homo)
            homo = self.act(homo)
            homo = self.bn(homo)

            sim_l = homo_mg[g_type].to_dense()
            pos = graph_construction(homo, sim_l, k_pos=self.pos)
            homo = self.homo_proj[g_type](homo)
            homo_cl = self.contrast_l(z1[target_type], homo, pos)

            # Heterophilic view / high-pass branch.
            edge_index = heter_mg[g_type].coalesce().indices()
            edge_weight = heter_mg[g_type].coalesce().values()
            edge_index, edge_weight = get_laplacian(
                edge_index=edge_index,
                edge_weight=edge_weight,
                normalization='sym',
            )

            heterg = torch.sparse_coo_tensor(
                edge_index,
                edge_weight,
                size=(x_dict[target_type].shape[0], x_dict[target_type].shape[0]),
                device=x_dict[target_type].device,
            )

            heter = target_feat.clone()
            for _ in range(self.heter_layer):
                heter = heterg.matmul(self.homo_drop(heter))

            heter = self.heter_Encoder[g_type](heter)
            heter = self.act(heter)
            heter = self.bn(heter)

            pos = graph_construction(heter, sim_l, k_pos=self.pos)
            heter = self.heter_proj[g_type](heter)
            heter_cl = self.contrast_l(z1[target_type], heter, pos)

            rel_cl = homo_cl + heter_cl

            # Choose relation weight.
            if use_rel_cal and cur_epoch >= rel_cal_warmup:
                uniform = torch.tensor(1.0 / max(1, len(active_g_types)), device=device)
                if rel_weight_source == 'alpha':
                    rel_weight = alpha_dict.get(g_type, uniform)
                elif rel_weight_source == 'beta':
                    rel_weight = beta_dict.get(g_type, uniform)
                elif rel_weight_source == 'mix':
                    rel_weight = 0.5 * alpha_dict.get(g_type, uniform) + 0.5 * beta_dict.get(g_type, uniform)
                else:
                    rel_weight = uniform

                # Keep the loss scale close to the original unweighted sum.
                rel_weight = rel_weight * max(1, len(active_g_types))
            else:
                rel_weight = torch.tensor(1.0, device=device)

            cl_loss = cl_loss + rel_weight * rel_cl

            relation_loss_log[g_type] = {
                'weight': float(rel_weight.detach().cpu()),
                'homo_cl': float(homo_cl.detach().cpu()),
                'heter_cl': float(heter_cl.detach().cpu()),
                'rel_cl': float(rel_cl.detach().cpu()),
            }

        # =========================
        # MAE reconstruction branch.
        # =========================
        use_mae = bool(getattr(args, 'use_mae', 0))
        mae_weight = float(getattr(args, 'mae_weight', 0.001))
        mask_rate = float(getattr(args, 'mask_rate', 0.1))

        loss_mae = cl_loss.new_tensor(0.0)
        if use_mae and self.mae_decoder is not None and mae_weight > 0:
            masked_x_dict, x_ori, mask_idx = self._mask_target_features(
                x_dict,
                target_type,
                mask_rate,
            )
            z_masked = self.encoder(masked_x_dict, edge_index_dict)
            z_target_masked = z_masked[-1][target_type]
            loss_mae = self._mae_reconstruction_loss(z_target_masked, x_ori, mask_idx)

        # =========================
        # Total loss.
        # =========================
        cal_weight = float(getattr(args, 'cal_weight', 0.0))
        total = cl_loss + mae_weight * loss_mae

        if use_rel_cal and cur_epoch >= rel_cal_warmup and cal_weight > 0:
            total = total + cal_weight * loss_cal

        self.last_loss_dict = {
            'cl': float(cl_loss.detach().cpu()),
            'mae': float(loss_mae.detach().cpu()),
            'cal': float(loss_cal.detach().cpu()),
            'total': float(total.detach().cpu()),
            'alpha': {str(k): float(v.detach().cpu()) for k, v in alpha_dict.items()} if isinstance(alpha_dict, dict) else {},
            'beta': {str(k): float(v.detach().cpu()) for k, v in beta_dict.items()} if isinstance(beta_dict, dict) else {},
            'relation_loss': relation_loss_log,
        }
        return total
