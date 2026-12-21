import argparse
import os
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch_geometric.transforms as T
import datetime
import torch.nn.functional as F

# custom modules
from module.hete_dataset import load_hetero_dataset
from module.encoder import HeteroGNNEncoder, HR_encoder
from module.csr import CSR
from module.utils import set_seed
from evaluate import evaluate, evaluate_cluster, run_kmeans
from params import set_params
import numpy as np


def build_checkpoint_path(args):
    ckpt_dir = os.path.join('./checkpoint', args.dataset)
    os.makedirs(ckpt_dir, exist_ok=True)

    # 加入关键参数，避免原版 RASH 和 MAE 版互相覆盖
    ckpt_name = (
        f"best_seed{args.seed}_dev{args.device}"
        f"_dim{args.encoder_channels}_tau{args.tau}"
        f"_mae{getattr(args, 'use_mae', 0)}"
        f"_mw{getattr(args, 'mae_weight', 0)}"
        f"_mr{getattr(args, 'mask_rate', 0)}.pth"
    )
    return os.path.join(ckpt_dir, ckpt_name)


def ensure_mae_args(args):
    # 防止某个数据集参数函数忘记添加 MAE 参数
    if not hasattr(args, 'use_mae'):
        args.use_mae = 0
    if not hasattr(args, 'mae_weight'):
        args.mae_weight = 0.001
    if not hasattr(args, 'mask_rate'):
        args.mask_rate = 0.1
    return args


def train(args, device):
    args = ensure_mae_args(args)
    set_seed(args.seed)

    data = load_hetero_dataset(args.dataset).to(device)

    edge_type_list = []
    for edge_type in data.edge_index_dict:
        src, rel, dst = edge_type
        edge_type_list.append(src + dst)
    print(edge_type_list)

    target_type = [t for t in data.node_types if data[t].get('y') is not None][0]
    target_feat_dim = data.x_dict[target_type].shape[1]

    encoder = HeteroGNNEncoder(
        data.metadata(),
        hidden_channels=args.hidden_channels,
        out_channels=args.encoder_channels,
        num_layers=args.encoder_layers,
        dropout=args.encoder_dropout,
        norm=args.encoder_norm,
        layer=args.encode_layer,
        activation=args.encoder_activation,
    )

    import copy
    encoder2 = copy.deepcopy(encoder)

    slove_node = []
    for k in data.x_dict:
        slove_node.append(k)

    adj_dict = {}
    for k in data.x_dict:
        adj_dict[k] = {}
    for edge_type, cur_edge_index in data.edge_index_dict.items():
        src, _, dst = edge_type
        adj_dict[src][dst] = None

    hr_encoder = HR_encoder(
        node_type=data.node_types,
        edge_type_dict=edge_type_list,
        num_edge_features=args.encoder_channels * 2,
        ehid=args.encoder_channels,
        dropout=args.hyper_dropout,
    )

    model = CSR(
        args,
        encoder,
        encoder2,
        hr_encoder,
        slove_node=slove_node,
        target_feat_dim=target_feat_dim,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler_lambda = lambda epoch: (1 + np.cos((epoch) * np.pi / args.epochs)) * 0.5
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=scheduler_lambda)

    ckpt_path = build_checkpoint_path(args)
    print(f"Checkpoint path: {ckpt_path}")

    pbar = tqdm(range(1, 1 + args.epochs))

    cnt_wait = 0
    best = 1e9
    best_epoch = 0
    starttime = datetime.datetime.now()
    ratio = [20, 40, 60]

    for epoch in pbar:
        model = model.to(device)
        data = data.to(device)

        optimizer.zero_grad()
        model.train()
        loss = model.train_step(args, epoch, data)
        loss.backward()

        if args.grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)

        optimizer.step()
        scheduler.step()

        if hasattr(model, 'last_loss_dict'):
            pbar.set_description(
                f"Loss: {loss.item():.4f} | "
                f"CL: {model.last_loss_dict.get('cl', 0):.4f} | "
                f"MAE: {model.last_loss_dict.get('mae', 0):.4f}"
            )
        else:
            pbar.set_description(f'Loss: {loss.item():.4f}')

        if best > loss.item():
            best = loss.item()
            cnt_wait = 0
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
        else:
            cnt_wait += 1

        if cnt_wait >= args.patience:
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model = model.to(device)
    epoch = best_epoch
    print("---------------------------------------------------")

    model.eval()
    embedding_dict = model(data.x_dict, data.edge_index_dict, data)[-1]

    embeddings = embedding_dict[target_type].detach()
    label = data[target_type].y.squeeze()

    nmi, ari = evaluate_cluster(
        F.normalize(embeddings.cpu(), p=2, dim=1),
        label.cpu(),
        int(data.num_classes.cpu().numpy()),
        0,
    )
    print(nmi, ari)

    nmi, ari = run_kmeans(
        F.normalize(embeddings.cpu(), p=2, dim=1),
        label.cpu(),
        int(data.num_classes.cpu().numpy()),
        starttime,
        args.dataset,
        epoch + 1,
    )

    for i in range(len(data[target_type].train_mask)):
        evaluate(
            F.normalize(embeddings, p=2, dim=1),
            data[target_type].train_mask[i],
            data[target_type].val_mask[i],
            data[target_type].test_mask[i],
            data[target_type].y.squeeze().to(embeddings.device),
            data.num_classes,
            device,
            args.nodeclas_lr,
            args.nodeclas_weight_decay,
            args.dataset,
            ratio[i],
            epoch,
            isTest=True,
        )

    for i in range(len(ratio)):
        with open("result_" + args.dataset + str(ratio[i]) + ".txt", "a") as f:
            f.write(str(args) + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Yelp", choices=["ACM", "DBLP", "Aminer", "IMDB", "Yelp"])
    cmd_args = parser.parse_args()

    args = set_params(cmd_args.dataset)
    args = ensure_mae_args(args)

    print(args)

    if args.device < 0:
        device = "cpu"
    else:
        device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"

    train(args, device)
