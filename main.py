import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import HGBDataset
from torch_geometric.nn import GCNConv, HANConv, RGCNConv
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score, precision_score, precision_recall_curve
import numpy as np
import time
import json
from copy import deepcopy
import os
import math
import contextlib
import random
import torch.backends.cudnn as cudnn
import pandas as pd
from torch_geometric.data import HeteroData
from torch_geometric.nn import GINEConv

def load_bio_dataset(dataset) -> HeteroData:
    path = f'./data/{dataset}'
    df_dis = pd.read_csv(os.path.join(path, "DiseaseFeature.csv"), header=None)
    dis_name_col = df_dis.columns[0]
    x_disease = torch.from_numpy(
        df_dis.drop(columns=[dis_name_col]).to_numpy(dtype=np.float32)
    )
    num_disease = int(x_disease.shape[0])

    df_drug = pd.read_csv(os.path.join(path, "Drug_mol2vec.csv"), header=None)
    drug_id_col = df_drug.columns[0]
    drug_ids = df_drug[drug_id_col].to_numpy()

    if drug_ids.min() != 0 or sorted(drug_ids.tolist()) != list(range(int(drug_ids.max()) + 1)):
        raise ValueError("Drug_mol2vec.csv 首列必须是 0 起连续的 drug_id。")
    x_drug = torch.from_numpy(
        df_drug.drop(columns=[drug_id_col]).to_numpy(dtype=np.float32)
    )
    num_drug = int(drug_ids.max()) + 1

    # Protein：同上
    df_pro = pd.read_csv(os.path.join(path, "Protein_ESM.csv"), header=None)
    pro_id_col = df_pro.columns[0]
    pro_ids = df_pro[pro_id_col].to_numpy()
    if pro_ids.min() != 0 or sorted(pro_ids.tolist()) != list(range(int(pro_ids.max()) + 1)):
        raise ValueError("Protein_ESM.csv 首列必须是 0 起连续的 protein_id。")
    x_protein = torch.from_numpy(
        df_pro.drop(columns=[pro_id_col]).to_numpy(dtype=np.float32)
    )
    num_protein = int(pro_ids.max()) + 1

    data = HeteroData()
    data['Drug'].x = x_drug;       data['Drug'].num_nodes = num_drug
    data['Protein'].x = x_protein; data['Protein'].num_nodes = num_protein
    data['Disease'].x = x_disease; data['Disease'].num_nodes = num_disease

    df_pd = pd.read_csv(os.path.join(path, "ProteinDiseaseAssociationNumber.csv"))
    col_d = 'disease' if 'disease' in df_pd.columns else df_pd.columns[0]
    col_p = 'protein' if 'protein' in df_pd.columns else df_pd.columns[1]
    pd_d = torch.as_tensor(df_pd[col_d].to_numpy(dtype=np.int64))
    pd_p = torch.as_tensor(df_pd[col_p].to_numpy(dtype=np.int64))
    ei_pd = torch.stack([pd_p, pd_d], dim=0)  # Protein -> Disease
    mask_pd = (ei_pd[0] >= 0) & (ei_pd[0] < num_protein) & (ei_pd[1] >= 0) & (ei_pd[1] < num_disease)
    ei_pd = ei_pd[:, mask_pd]
    data[('Protein', 'protein_disease', 'Disease')].edge_index = ei_pd

    # Drug–Protein（文件列名：drug, protein）
    df_dp = pd.read_csv(os.path.join(path, "DrugProteinAssociationNumber.csv"))
    col_dr = 'drug' if 'drug' in df_dp.columns else df_dp.columns[0]
    col_pr = 'protein' if 'protein' in df_dp.columns else df_dp.columns[1]
    dp_dr = torch.as_tensor(df_dp[col_dr].to_numpy(dtype=np.int64))
    dp_pr = torch.as_tensor(df_dp[col_pr].to_numpy(dtype=np.int64))
    ei_dp = torch.stack([dp_dr, dp_pr], dim=0)  # Drug -> Protein
    mask_dp = (ei_dp[0] >= 0) & (ei_dp[0] < num_drug) & (ei_dp[1] >= 0) & (ei_dp[1] < num_protein)
    ei_dp = ei_dp[:, mask_dp]
    data[('Drug', 'drug_protein', 'Protein')].edge_index = ei_dp

    df_dd = pd.read_csv(os.path.join(path, "DrugDiseaseAssociationNumber.csv"))
    col_dr2 = 'drug' if 'drug' in df_dd.columns else df_dd.columns[0]
    col_di2 = 'disease' if 'disease' in df_dd.columns else df_dd.columns[1]
    dd_dr = torch.as_tensor(df_dd[col_dr2].to_numpy(dtype=np.int64))
    dd_di = torch.as_tensor(df_dd[col_di2].to_numpy(dtype=np.int64))
    ei_dd = torch.stack([dd_dr, dd_di], dim=0)  # Drug -> Disease
    mask_dd = (ei_dd[0] >= 0) & (ei_dd[0] < num_drug) & (ei_dd[1] >= 0) & (ei_dd[1] < num_disease)
    ei_dd = ei_dd[:, mask_dd]
    data[('Drug', 'drug_disease', 'Disease')].edge_index = ei_dd
    # data[('Disease', 'disease_drug', 'Drug')].edge_index = ei_dd.flip(0)

    # 可选一致性检查
    if ei_pd.numel() > 0 and ei_pd[1].max().item() >= num_disease:
        raise ValueError("ProteinDiseaseAssociationNumber.csv 中 disease_id 超出范围。")
    if ei_dd.numel() > 0 and ei_dd[1].max().item() >= num_disease:
        raise ValueError("DrugDiseaseAssociationNumber.csv 中 disease_id 超出范围。")

    # 日志
    print(f"[{dataset}] | Drugs: {num_drug} x {data['Drug'].x.size(1)} | "
          f"Proteins: {num_protein} x {data['Protein'].x.size(1)} | "
          f"Diseases: {num_disease} x {data['Disease'].x.size(1)}")
    for et in data.edge_types:
        print(f"  edge {et}: {data[et].edge_index.size(1)}")
    return data

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 更强的确定性
    cudnn.benchmark = False
    cudnn.deterministic = True

device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')

class FeatureAligner(nn.Module):
    def __init__(self, data, out_dim):
        super().__init__()
        self.align_layers = nn.ModuleDict()
        for ntype in data.node_types:
            if hasattr(data[ntype], 'x'):
                in_dim = data[ntype].x.size(1)
                self.align_layers[ntype] = nn.Linear(in_dim, out_dim)
            elif hasattr(data[ntype], 'num_nodes'):
                self.align_layers[ntype] = nn.Embedding(data[ntype].num_nodes, out_dim)
            else:
                raise ValueError(f"Node type {ntype} missing x and num_nodes!")

    def forward(self, data):
        x_dict = {}
        dev = next(self.parameters()).device
        for ntype in data.node_types:
            if hasattr(data[ntype], 'x'):
                x = data[ntype].x.to(dev)
                x_proj = self.align_layers[ntype].to(dev)(x)
                x_dict[ntype] = x_proj
            elif hasattr(data[ntype], 'num_nodes'):
                indices = torch.arange(data[ntype].num_nodes, device=dev)
                x_dict[ntype] = self.align_layers[ntype].to(dev)(indices)
            else:
                raise ValueError(f"Node type {ntype} missing x and num_nodes!")
        return x_dict

def build_global_rel2id(all_edge_types):
    return {rel: i for i, rel in enumerate(all_edge_types)}

def to_homogeneous_manual_aligned(data, aligner, rel2id):

    x_dict = aligner(data)
    x_all, node_offset, start = [], {}, 0
    for ntype in data.node_types:
        x_all.append(x_dict[ntype])
        node_offset[ntype] = start
        start += x_dict[ntype].size(0)
    x_homo = torch.cat(x_all, dim=0)

    edge_indices, edge_types = [], []
    for rel in data.edge_types:
        src_type, _, dst_type = rel
        eidx = data[rel].edge_index.clone()
        eidx[0] += node_offset[src_type]
        eidx[1] += node_offset[dst_type]
        edge_indices.append(eidx)
        et = torch.full((eidx.size(1),), rel2id[rel], dtype=torch.long, device=eidx.device)
        edge_types.append(et)

    edge_index = torch.cat(edge_indices, dim=1) if edge_indices else torch.empty((2,0), dtype=torch.long)
    edge_type  = torch.cat(edge_types,  dim=0)  if edge_types  else torch.empty((0,),   dtype=torch.long)
    return x_homo, edge_index, edge_type, node_offset

class AttributeExpert(nn.Module):
    def __init__(self, data, out_dim):
        super().__init__()
        self.valid_types = [nt for nt in data.node_types if hasattr(data[nt], 'x')]
        self.in_channels = {nt: data[nt].x.size(1) for nt in self.valid_types}

        metapaths = []
        for (s1, r1, t1) in data.edge_types:
            if s1 not in self.valid_types or t1 not in self.valid_types:
                continue
            for (s2, r2, t2) in data.edge_types:
                if s2 == t1 and t2 == s1 and t2 in self.valid_types:
                    metapaths.append([(s1, r1, t1), (s2, r2, t2)])
        if not metapaths:
            metapaths = [[et] for et in data.edge_types if et[0] in self.valid_types and et[2] in self.valid_types]
        self.metapaths = metapaths

        self.han = HANConv(
            in_channels=self.in_channels,
            out_channels=out_dim,
            metadata=data.metadata()
        )

    def forward(self, data):
        x_dict = {nt: data[nt].x for nt in self.valid_types}
        edge_index_dict = {
            et: data[et].edge_index
            for et in data.edge_types
            if et[0] in x_dict and et[2] in x_dict
        }

        h_dict = self.han(x_dict, edge_index_dict, self.metapaths)

        device_ = next(self.parameters()).device
        out_list = []
        for ntype in data.node_types:
            if ntype in h_dict:
                out_list.append(h_dict[ntype])
            else:
                out_list.append(torch.zeros((data[ntype].num_nodes, self.han.out_channels), device=device_))
        return torch.cat(out_list, dim=0)

class StructureExpert(nn.Module):
    def __init__(self, data, embedding_dim):
        super().__init__()
        self.node_types = data.node_types
        self.embedding_dim = embedding_dim
        self.tables = nn.ModuleDict({
            ntype: nn.Embedding(data[ntype].num_nodes, embedding_dim)
            for ntype in self.node_types
        })

    def forward(self, data):
        device_ = next(self.parameters()).device
        out = []
        for ntype in self.node_types:
            idx = torch.arange(data[ntype].num_nodes, device=device_)
            out.append(self.tables[ntype](idx))
        return torch.cat(out, dim=0)

class CoarseGrainedExpert(nn.Module):

    def __init__(self, in_dim, out_dim, shared_aligner, rel2id, known_edge_types, unknown_edge_types):
        super().__init__()
        self.aligner = shared_aligner
        self.rel2id = rel2id
        self.known_rel_ids = torch.tensor([rel2id[et] for et in known_edge_types], dtype=torch.long)
        self.unknown_rel_ids = torch.tensor([rel2id[et] for et in unknown_edge_types], dtype=torch.long)

        self.gcn_known_1 = GCNConv(in_dim, out_dim)
        self.gcn_known_2 = GCNConv(out_dim, out_dim)
        self.gcn_unknown_1 = GCNConv(in_dim, out_dim)
        self.gcn_unknown_2 = GCNConv(out_dim, out_dim)

        self.norm = nn.LayerNorm(out_dim)

    def _subgraph_run(self, x, edge_index_homo, edge_type_homo, keep_rel_ids, g1, g2):
        mask = torch.isin(edge_type_homo, keep_rel_ids.to(edge_type_homo.device))
        if mask.sum() == 0:
            h = g1(x, edge_index_homo) * 0.0
            return h
        ei = edge_index_homo[:, mask]
        h = F.relu(g1(x, ei))
        h = g2(h, ei)
        return h

    def forward(self, data, x_homo, edge_index_homo, edge_type_homo):

        h_known = self._subgraph_run(x_homo, edge_index_homo, edge_type_homo,
                                     self.known_rel_ids, self.gcn_known_1, self.gcn_known_2)
        h_unknown = self._subgraph_run(x_homo, edge_index_homo, edge_type_homo,
                                       self.unknown_rel_ids, self.gcn_unknown_1, self.gcn_unknown_2)

        # 二类对比学习（把同类拉近、异类推远）
        H_pair = torch.cat([h_known, h_unknown], dim=0)
        labels = torch.cat([
            torch.zeros(h_known.size(0), device=H_pair.device, dtype=torch.long),
            torch.ones(h_unknown.size(0), device=H_pair.device, dtype=torch.long)
        ], dim=0)
        loss_contrast = nt_xent_loss(H_pair, labels, batch_size=min(4096, H_pair.size(0)))

        h_coarse = self.norm(0.5 * (h_known + h_unknown))
        return h_coarse, loss_contrast


def nt_xent_loss(h, labels, batch_size=1024, temperature=0.5):
    N = h.size(0)
    idx = torch.randperm(N, device=h.device)[:min(batch_size, N)]
    h = h[idx]
    labels = labels[idx]
    h = F.normalize(h, dim=1)
    sim = torch.matmul(h, h.t()) / temperature
    eye = torch.eye(h.size(0), device=h.device)
    mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float() * (1 - eye)
    exp_sim = torch.exp(sim) * (1 - eye)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    loss = - (mask * log_prob).sum() / (mask.sum() + 1e-8)
    return loss

class FineGrainedExpert(nn.Module):
    def __init__(self, data, in_dim, out_dim, shared_aligner, num_relations, agg="mean"):
        super().__init__()
        self.ntypes = data.node_types
        self.aligner = shared_aligner
        self.num_relations = num_relations
        self.agg = agg

        self.per_rel = nn.ModuleList([
            RGCNConv(in_dim, out_dim, num_relations=1) for _ in range(num_relations)
        ])

        self.norm = nn.LayerNorm(out_dim)

    def forward(self, data, edge_index_homo, edge_type_homo, node_offset):
        x_dict = self.aligner(data)
        x = torch.cat([x_dict[nt] for nt in self.ntypes], dim=0)

        N = x.size(0)
        device = x.device
        per_rel_feats = []


        for r, conv in enumerate(self.per_rel):
            mask = (edge_type_homo == r)
            if mask.sum() == 0:
                per_rel_feats.append(torch.zeros(N, conv.out_channels, device=device))
                continue

            ei_r = edge_index_homo[:, mask]
            et_r = torch.zeros(ei_r.size(1), dtype=torch.long, device=device)
            h_r = conv(x, ei_r, et_r)
            per_rel_feats.append(h_r)

        per_rel_feats = torch.stack(per_rel_feats, dim=0)   # [R, N, D]

        # 聚合（默认 mean，你也可以换成 max / attention）
        if self.agg == "mean":
            h_fine_agg = per_rel_feats.mean(dim=0)          # [N, D]
        elif self.agg == "max":
            h_fine_agg, _ = per_rel_feats.max(dim=0)
        else:
            h_fine_agg = per_rel_feats.mean(dim=0)

        h_fine_agg = self.norm(h_fine_agg)

        masks = {}
        for ntype in self.ntypes:
            start = node_offset[ntype]
            end = start + data[ntype].num_nodes
            masks[ntype] = torch.arange(start, end, device=device)

        return h_fine_agg, masks, per_rel_feats

def center_separation_loss(h, masks):
    centers = []
    for ids in masks.values():
        centers.append(h[ids].mean(dim=0, keepdim=True))
    centers = torch.cat(centers, dim=0)
    loss = 0.0
    num = centers.size(0)
    for i in range(num):
        for j in range(i + 1, num):
            loss += 1.0 / (torch.norm(centers[i] - centers[j]) + 1e-6)
    return loss

class GatingModule(nn.Module):
    def __init__(self, data, feat_dim, shared_aligner):
        super().__init__()
        self.align = shared_aligner
        self.gate = nn.Sequential(nn.Linear(feat_dim, 4), nn.Softmax(dim=-1))

    def forward(self, data):
        x_dict = self.align(data)
        h_avg = torch.cat([x for x in x_dict.values()], dim=0).mean(dim=0)
        return self.gate(h_avg)

class MoE_HeteroEncoder(nn.Module):
    def __init__(self, full_data, data, feat_dim, num_relations, shared_aligner,
                 known_edge_types=None, unknown_edge_types=None, rel2id=None):
        super().__init__()
        self.attr_expert = AttributeExpert(full_data, feat_dim)
        # 粗粒度专家：已知 vs 未知 的对比学习
        self.coarse_expert = CoarseGrainedExpert(
            feat_dim, feat_dim, shared_aligner, rel2id, known_edge_types, unknown_edge_types
        )
        # 细粒度专家：每关系一份 RGCN
        self.fine_expert = FineGrainedExpert(data, feat_dim, feat_dim, shared_aligner, num_relations)
        self.struct_expert = StructureExpert(data, feat_dim)

        self.gating = GatingModule(data, feat_dim, shared_aligner)
        self.ln = nn.LayerNorm(feat_dim)
        self.scale_attr   = nn.Parameter(torch.tensor(1.0))
        self.scale_struct = nn.Parameter(torch.tensor(1.0))
        self.scale_coarse = nn.Parameter(torch.tensor(1.0))
        self.scale_fine   = nn.Parameter(torch.tensor(1.0))

    def forward(self, data, x_homo, edge_index_homo, edge_type_homo, node_offset):
        h_attr   = self.attr_expert(data)
        h_struct = self.struct_expert(data)

        h_coarse, loss_coarse = self.coarse_expert(data, x_homo, edge_index_homo, edge_type_homo)

        h_fine, masks, per_rel_feats = self.fine_expert(data, edge_index_homo, edge_type_homo, node_offset)

        weights = self.gating(data).to(h_attr.device)

        # 规范化后再加权求和
        h = (weights[0] * self.scale_attr)   * self.ln(h_attr)   + \
            (weights[1] * self.scale_struct) * self.ln(h_struct) + \
            (weights[2] * self.scale_coarse) * self.ln(h_coarse) + \
            (weights[3] * self.scale_fine)   * self.ln(h_fine)

        return h, h_coarse, h_fine, masks, weights, loss_coarse, per_rel_feats

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, t, device):
        half = self.dim // 2
        freq = math.log(10000) / max(half - 1, 1)
        inv_freq = torch.exp(torch.arange(half, device=device) * -freq)
        emb = t.view(-1, 1).float() * inv_freq.view(1, -1)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1).squeeze(0)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(1, device=device)], dim=-1)
        return self.mlp(emb)

class EpsilonGINE(nn.Module):

    def __init__(self, dim, num_relations, hidden=128, num_layers=2,
                 use_checkpoint=True, use_amp=True, amp_dtype='bf16', dropout=0.0):
        super().__init__()
        self.time_proj = nn.Linear(dim, dim)
        self.in_lin = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.do = nn.Dropout(dropout)

        self.edge_emb = nn.Embedding(num_relations, dim)

        def mlp():
            return nn.Sequential(
                nn.Linear(dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, dim)
            )

        self.layers = nn.ModuleList([GINEConv(mlp())])
        for _ in range(max(0, num_layers - 1)):
            self.layers.append(GINEConv(mlp()))

        # 运行时策略（与你原先保持一致）
        self.use_checkpoint = use_checkpoint
        self.use_amp = use_amp and torch.cuda.is_available()
        if self.use_amp:
            self.amp_dtype = torch.bfloat16 if amp_dtype.lower() in ('bf16', 'bfloat16') else torch.float16
        else:
            self.amp_dtype = None

    def _conv_forward(self, conv, h, edge_index, edge_attr, apply_act):
        def fn(x):
            out = conv(x, edge_index, edge_attr)
            if apply_act:
                out = self.act(out)
                out = self.do(out)
            return out
        if self.use_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(fn, h, use_reentrant=False)
        else:
            return fn(h)

    def forward(self, x_t, edge_index, edge_type, t_emb):
        # 时间注入
        te = self.time_proj(t_emb).unsqueeze(0).expand(x_t.size(0), -1)
        h = self.in_lin(x_t) + te

        # 关系类型 → 边特征
        edge_attr = self.edge_emb(edge_type)  # [E, dim], 维度需与节点特征一致

        amp_ctx = (
            torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype)
            if self.use_amp else contextlib.nullcontext()
        )
        with amp_ctx:
            for i, conv in enumerate(self.layers):
                h = self._conv_forward(conv, h, edge_index, edge_attr,
                                       apply_act=(i < len(self.layers) - 1))
        return h  # 预测 ε̂

class DDPMGraphEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_relations, T=100, beta_schedule='cosine', num_layers=3, **kwargs):
        super().__init__()
        self.T = T
        self.in_lin = nn.Linear(in_channels, hidden_channels)
        self.out_lin = nn.Linear(hidden_channels, out_channels)
        self.act = nn.SiLU()

        # ---- 噪声日程 ----
        betas = self.make_beta_schedule(T, beta_schedule)
        self.register_buffer('betas', betas, persistent=False)
        alphas = 1.0 - betas
        self.register_buffer('alphas_cumprod', torch.cumprod(alphas, dim=0), persistent=False)

        # ---- 仅在 DDPM 内生效的省显存配置（不改变你外部接口）----
        num_bases = kwargs.get('num_bases', 16)
        use_checkpoint = kwargs.get('use_checkpoint', True)
        use_amp = kwargs.get('use_amp', torch.cuda.is_available())
        amp_dtype = kwargs.get('amp_dtype', 'bf16')  # 'bf16' or 'fp16'
        dropout = kwargs.get('dropout', 0.0)

        self.t_embed = SinusoidalTimeEmbedding(out_channels)
        self.eps_net = EpsilonGINE(out_channels, num_relations,
                                   hidden=2 * out_channels, num_layers=num_layers,
                                   use_checkpoint=use_checkpoint,
                                   use_amp=use_amp, amp_dtype=amp_dtype, dropout=dropout)

    @staticmethod
    def make_beta_schedule(T, schedule='cosine', eps=1e-5):
        if schedule == 'linear':
            return torch.linspace(1e-4, 0.02, T, dtype=torch.float32)
        elif schedule == 'cosine':
            s = 0.008
            steps = torch.arange(T + 1, dtype=torch.float32)
            f = torch.cos(((steps / T) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_bar = f / f[0]
            betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
            return torch.clamp(betas, min=eps, max=0.999).to(torch.float32)
        else:
            raise ValueError(f"Unknown beta schedule: {schedule}")

    def q_sample(self, x0, t, noise):
        a_bar_t = self.alphas_cumprod[t-1]  # t ∈ [1..T]
        return (a_bar_t.sqrt() * x0) + ((1 - a_bar_t).sqrt() * noise)

    def predict_x0(self, x_t, t, eps_pred):
        a_bar_t = self.alphas_cumprod[t-1]
        return (x_t - (1 - a_bar_t).sqrt() * eps_pred) / a_bar_t.sqrt()

    def forward(self, x, edge_index, edge_type, training=True, t_frac=0.8, generator=None, t_override: torch.Tensor = None):
        device = x.device
        h = self.act(self.in_lin(x))
        h = self.act(self.out_lin(h))  # [N, out_channels]

        if training:
            if t_override is not None:
                t = t_override.to(device).long().view(1)
            else:
                t = torch.randint(1, self.T + 1, (1,), device=device, dtype=torch.long, generator=generator)

            eps = torch.randn_like(h)
            x_t = self.q_sample(h, t, eps)
            t_emb = self.t_embed(t.float(), device)  # [out_channels]
            eps_pred = self.eps_net(x_t, edge_index, edge_type, t_emb)
            loss_diff = F.mse_loss(eps_pred, eps)

            x0_hat = self.predict_x0(x_t, t, eps_pred)
            return x0_hat, loss_diff
        else:

            t = max(1, int(self.T * float(t_frac)))
            t_long = torch.tensor([t], device=device, dtype=torch.long)
            t_emb = self.t_embed(t_long.float(), device)

            a_bar_t = self.alphas_cumprod[t-1]
            x_t = a_bar_t.sqrt() * h

            eps_pred = self.eps_net(x_t, edge_index, edge_type, t_emb)
            x0_hat = self.predict_x0(x_t, t_long, eps_pred)
            return x0_hat

class LinkPredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Linear(dim, 1)
        )
    def forward(self, h, src, dst):
        z = torch.cat([self.norm(h[src]), self.norm(h[dst])], dim=1)
        return self.mlp(z).squeeze(-1)

def sample_pos_neg_edges(edge_index, src_offset, dst_offset, num_src, num_dst, num_samples, generator=None):
    device_ = edge_index.device
    perm = torch.randperm(edge_index.size(1), generator=generator, device=device_)
    pos_edges = edge_index[:, perm[:num_samples]].clone()
    pos_edges[0] += src_offset
    pos_edges[1] += dst_offset
    neg_src = torch.randint(src_offset, src_offset + num_src, (num_samples,), generator=generator, device=device_)
    neg_dst = torch.randint(dst_offset, dst_offset + num_dst, (num_samples,), generator=generator, device=device_)
    return pos_edges, torch.stack([neg_src, neg_dst], dim=0)

@torch.no_grad()
def ranking_metrics_by_tail_corruption(h, pos_edges, predictor, dst_range, num_neg=100, hits=(1, 5, 10), generator=None, fixed_candidates=None):

    src = pos_edges[0]
    pos_dst = pos_edges[1]
    N = src.size(0)

    ranks = []
    for i in range(N):
        all_dst = torch.arange(dst_range[0], dst_range[1], device=h.device)
        allowed = all_dst[all_dst != pos_dst[i]]

        if allowed.numel() == 0:
            candidates = pos_dst[i:i+1]
            u = src[i].repeat(1)
            scores = predictor(h, u, candidates)
            rank = 1
            ranks.append(rank)
            continue

        num_neg_eff = max(1, num_neg)
        if fixed_candidates is not None:
            neg_vs = fixed_candidates[:num_neg_eff]
        else:
            idx = torch.randint(0, allowed.numel(), (num_neg_eff,), generator=generator, device=h.device)
            neg_vs = allowed[idx]

        candidates = torch.cat([pos_dst[i:i+1], neg_vs], dim=0)
        u = src[i].repeat(candidates.size(0))

        scores = predictor(h, u, candidates)
        rank = (scores > scores[0]).sum().item() + 1
        ranks.append(rank)

    ranks = torch.tensor(ranks, dtype=torch.float32, device=h.device)
    out = {'MRR': (1.0 / ranks).mean().item()}
    for k in hits:
        out[f'Hits@{k}'] = (ranks <= k).float().mean().item()
    return out


def compute_metrics(pos_prob, neg_prob):
    pos_prob = pos_prob.detach().cpu().numpy()
    neg_prob = neg_prob.detach().cpu().numpy()

    y_true = np.concatenate([np.ones_like(pos_prob), np.zeros_like(neg_prob)])
    y_score = np.concatenate([pos_prob, neg_prob])

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1s = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_idx = int(np.argmax(f1s))

    best_thresh = thresholds[max(best_idx - 1, 0)] if len(thresholds) > 0 else 0.5

    y_pred = (y_score >= best_thresh).astype(int)
    acc = (y_pred == y_true).mean()

    return {
        'AUC': roc_auc_score(y_true, y_score),
        'AUPR': average_precision_score(y_true, y_score),
        'F1': f1_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'ACC': float(acc),
    }

def split_edge_types(data, test_ratio=0.25, seed=42):
    np.random.seed(seed)
    edge_types = list(data.edge_types)
    n = len(edge_types)
    if n <= 1:
        return [], edge_types
    np.random.shuffle(edge_types)

    n_test = max(1, int(round(n * float(test_ratio))))
    n_test = min(n_test, n - 1)

    test_edge_types = edge_types[:n_test]
    train_edge_types = edge_types[n_test:]
    return train_edge_types, test_edge_types

def split_edge_types_kfold(data, num_folds=5, test_fold_idx=0, seed=42):
    rng = np.random.RandomState(seed)
    edge_types = list(data.edge_types)
    n = len(edge_types)

    if n <= 1:
        return [], edge_types

    rng.shuffle(edge_types)
    fold_size = max(1, n // num_folds)
    folds = [edge_types[i:i+fold_size] for i in range(0, n, fold_size)]

    # 防止 test_fold_idx 超出范围
    test_fold_idx = min(max(test_fold_idx, 0), len(folds)-1)
    test_edge_types = folds[test_fold_idx]
    train_edge_types = [et for i, f in enumerate(folds) if i != test_fold_idx for et in f]
    return train_edge_types, test_edge_types

def filter_data_by_edge_types(data, keep_edge_types):
    data_new = deepcopy(data)
    for et in list(data_new.edge_types):
        if et not in keep_edge_types:
            del data_new[et]
    data_new.edge_index_dict = {et: data_new[et].edge_index for et in data_new.edge_types}
    return data_new

def zero_shot_train_and_eval(args, seed=None):
    if seed is not None:
        set_seed(seed)
    g = torch.Generator(device=device)
    g.manual_seed(seed if seed is not None else 42)

    if args.dataset == 'B-dataset' or args.dataset == 'C-dataset' or args.dataset == 'F-dataset':

        data = load_bio_dataset(args.dataset)
        print(f'Input dataset: {args.dataset} | Data shape: {data}')
    else:
        dataset = HGBDataset(root='./data/HGBDataset', name=args.dataset)
        data = dataset[0]
        print(f'Input dataset: {args.dataset} | Data shape: {data}')

    total_edges = sum(data[et].edge_index.size(1) for et in data.edge_types)
    print(f"Total number of edges: {total_edges}")

    total_nodes = sum(data[ntype].num_nodes for ntype in data.node_types)
    print(f"Total number of nodes: {total_nodes}")

    # 划分训练/测试 edge types
    # === 划分训练/测试 edge types ===
    if args.num_folds > 1:
        train_edge_types, test_edge_types = split_edge_types_kfold(
            data, num_folds=args.num_folds, test_fold_idx=args.test_fold_idx, seed=seed or 42
        )
    else:
        train_edge_types, test_edge_types = split_edge_types(
            data, test_ratio=args.predict_type_ratio, seed=seed or 42
        )

    print('Train edge types:', train_edge_types)
    print('Test edge types:', test_edge_types)

    data_train = filter_data_by_edge_types(data, train_edge_types)
    data_test = filter_data_by_edge_types(data, test_edge_types)

    # 用全图（原始 data）的关系集合，确保训练/测试一致
    global_rel2id = build_global_rel2id(data.edge_types)
    num_relations = len(global_rel2id)

    # --- 构建同质图（训练用） ---
    shared_aligner = FeatureAligner(data_train, args.feat_dim).to(device)
    x, edge_index, edge_type, node_offset = to_homogeneous_manual_aligned(
        data_train, shared_aligner, global_rel2id
    )
    x, edge_index, edge_type, data_train = x.to(device), edge_index.to(device), edge_type.to(device), data_train.to(device)

    diffusion_encoder = DDPMGraphEncoder(
        in_channels=x.size(1),
        hidden_channels=args.hidden_dim,
        out_channels=args.feat_dim,
        num_relations=num_relations,
        T=args.diffusion_T,
        beta_schedule=args.diffusion_beta_schedule,
        num_layers=3,
        num_bases=args.num_bases,
        use_checkpoint=True,
        use_amp=args.use_amp,  # 先默认 False，更稳
        amp_dtype=args.amp_dtype,  # 以后需要可以启用 bf16/fp16
        dropout=args.ddpm_dropout
    ).to(device)

    known_edge_types = train_edge_types
    unknown_edge_types = test_edge_types
    moe_encoder = MoE_HeteroEncoder(
        data, data_train, args.feat_dim, num_relations, shared_aligner,
        known_edge_types=known_edge_types,
        unknown_edge_types=unknown_edge_types,
        rel2id=global_rel2id
    ).to(device)

    predictor = LinkPredictor(args.feat_dim).to(device)

    optimizer = torch.optim.Adam(
        list(diffusion_encoder.parameters()) +
        list(moe_encoder.parameters()) +
        list(predictor.parameters()),
        lr=3e-4 if args.lr == 0.001 else args.lr,  # 建议默认更稳的 3e-4
        weight_decay=args.weight_decay
    )

    if not train_edge_types:
        print("No training edge types. Check your test_ratio!")
        return {k: 0 for k in ['AUC', 'AUPR', 'F1', 'Recall', 'Precision', 'ACC', 'MRR', 'Hits@1', 'Hits@5', 'Hits@10']}

    # ----- 训练 -----
    for epoch in range(1, args.epochs + 1):
        diffusion_encoder.train()
        moe_encoder.train()
        predictor.train()
        optimizer.zero_grad()

        H_common, loss_diff = diffusion_encoder(
            x, edge_index, edge_type, training=True, generator=g
        )

        H_specific, H_coarse, H_fine, masks, weights, loss_coarse, per_rel_feats = moe_encoder(data_train, x, edge_index, edge_type, node_offset)

        H_total = H_common + H_specific

        loss_pred = 0.0
        fixed_train_perm = {}
        for target_edge in train_edge_types:
            e = data_train[target_edge].edge_index
            num_edges = e.size(1)
            if args.sample_all:
                max_per_type = num_edges
            else:
                max_per_type = min(args.max_per_type, num_edges)
            perm = torch.randperm(e.size(1), generator=g, device=e.device)[:max_per_type]
            fixed_train_perm[target_edge] = perm
            src_type, _, dst_type = target_edge
            src_offset, dst_offset = node_offset[src_type], node_offset[dst_type]
            num_src, num_dst = data_train[src_type].num_nodes, data_train[dst_type].num_nodes
            edge_index_train = data_train[target_edge].edge_index

            perm = fixed_train_perm[target_edge]
            edge_index_train = edge_index_train[:, perm]
            num_samples = edge_index_train.size(1)

            pos_edges, neg_edges = sample_pos_neg_edges(
                edge_index_train, src_offset, dst_offset, num_src, num_dst, num_samples, generator=g
            )

            # logits
            pos_logits = predictor(H_total, pos_edges[0].to(device), pos_edges[1].to(device))
            neg_logits = predictor(H_total, neg_edges[0].to(device), neg_edges[1].to(device))
            loss_pred = loss_pred + F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
            loss_pred = loss_pred + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))


        # AFTER
        gamma = args.diffusion_loss_weight
        final_loss = loss_pred + gamma * loss_diff + loss_coarse
        final_loss.backward(retain_graph=True)
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                list(diffusion_encoder.parameters()) +
                list(moe_encoder.parameters()) +
                list(predictor.parameters()),
                max_norm=args.grad_clip
            )
        optimizer.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch}/{args.epochs} | pred={loss_pred.item():.4f} | "
                f"diff={loss_diff.item():.4f} | coarse_ctr={loss_coarse.item():.4f} | "
                f"Gate={weights.detach().cpu().numpy()}"
            )

    # ----- Zero-shot test -----
    diffusion_encoder.eval()
    moe_encoder.eval()
    predictor.eval()
    all_metrics = []

    with torch.no_grad():
        x_test, edge_index_test, edge_type_test, node_offset_test = to_homogeneous_manual_aligned(
            data_test, shared_aligner, global_rel2id
        )
        x_test, edge_index_test, edge_type_test, data_test = x_test.to(device), edge_index_test.to(device), edge_type_test.to(device), data_test.to(device)

        H_common = diffusion_encoder(x_test, edge_index_test, edge_type_test, training=False, t_frac=args.diffusion_t_frac)
        H_specific, _, _, masks, _, _, _ = moe_encoder(data_test, x_test, edge_index_test, edge_type_test, node_offset_test)
        H_total = H_common + H_specific
        test_edges_for_plot = []
        for target_edge in test_edge_types:
            src_type, _, dst_type = target_edge
            src_offset, dst_offset = node_offset_test[src_type], node_offset_test[dst_type]
            num_src, num_dst = data_test[src_type].num_nodes, data_test[dst_type].num_nodes

            edge_index_eval = data_test[target_edge].edge_index.to(device)  # 局部索引
            num_samples = edge_index_eval.size(1)
            pos_edges_cls, neg_edges_cls = sample_pos_neg_edges(
                edge_index_eval, src_offset, dst_offset, num_src, num_dst, num_samples
            )

            pos_logits = predictor(H_total, pos_edges_cls[0], pos_edges_cls[1])
            neg_logits = predictor(H_total, neg_edges_cls[0].to(device), neg_edges_cls[1].to(device))
            pos_prob = torch.sigmoid(pos_logits)
            neg_prob = torch.sigmoid(neg_logits)
            cls_metrics = compute_metrics(pos_prob, neg_prob)

            rank_metrics = ranking_metrics_by_tail_corruption(
                H_total, pos_edges=pos_edges_cls, predictor=predictor,
                dst_range=(dst_offset, dst_offset + num_dst),
                num_neg=args.num_neg, hits=(1, 5, 10),
                generator=g
            )

            metrics = {**cls_metrics, **rank_metrics}
            print(f'Test Edge Type: {target_edge}, Metrics: {metrics}')
            all_metrics.append(metrics)
            test_edges_for_plot.append((target_edge, pos_edges_cls, neg_edges_cls, pos_prob, neg_prob))


    # 对所有 test edge type 做均值
    keys = all_metrics[0].keys()
    summary = {k: float(np.mean([m[k] for m in all_metrics])) for k in keys}
    print('********Zero-shot Test Results (mean over test edge types):*********\n', summary)
    return summary

def main(args):
    print('New revision!!')
    set_seed(args.seed)
    start_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    t0_ms = now_ms()
    repeat_times = args.repeat_times
    metrics_all = {k: [] for k in ['AUC', 'AUPR', 'F1', 'Recall', 'Precision', 'ACC', 'MRR', 'Hits@1', 'Hits@5', 'Hits@10']}

    for run in range(repeat_times):
        print(f"==== Run {run + 1}/{repeat_times} ====")
        metrics = zero_shot_train_and_eval(args, seed=args.seed)
        for k in metrics_all:
            metrics_all[k].append(metrics[k])
        print(' | '.join([f"{k}: {metrics[k]:.4f}" for k in metrics]))

    print("\n=== Test Results (mean ± std) ===")
    summary = {}
    for k, vals in metrics_all.items():
        vals = np.array(vals)
        print(f"{k}: {vals.mean():.4f} ± {vals.std():.4f}")
        summary[k] = {'mean': float(vals.mean()), 'std': float(vals.std())}

    end_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    t1_ms = now_ms()
    elapsed_ms = int(t1_ms - t0_ms)  # 毫秒
    elapsed_seconds = elapsed_ms / 1000.0  # 若仍想以秒显示/保存
    print(f"\n总用时: {elapsed_ms} ms ({elapsed_seconds:.3f} s)")
    results = {
        'dataset': args.dataset,
        'feat_dim': args.feat_dim,
        'hidden_dim': args.hidden_dim,
        'epochs': args.epochs,
        'lr': args.lr,
        'repeat_times': args.repeat_times,
        'start_time': start_time,
        'end_time': end_time,
        'elapsed_seconds': elapsed_seconds,
        'results': summary
    }

    print(f'\nResults: {results}')

    os.makedirs('output', exist_ok=True)
    with open('./output/results1.txt', 'a', encoding='utf-8') as f:
        f.write(json.dumps(results, indent=2, ensure_ascii=False))
        f.write('\n\n')

def now_ms():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter_ns() // 1_000_000

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='ACM', choices=['ACM', 'Freebase', 'B-dataset', 'C-dataset', 'F-dataset'])
    parser.add_argument('--feat_dim', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--repeat_times', type=int, default=10)
    parser.add_argument('--predict_type_ratio', type=float, default=0.2, help='Fraction of edge types used for prediction (test). Must be in (0,1].')
    parser.add_argument('--diffusion_T', type=int, default=100)
    parser.add_argument('--diffusion_beta_schedule', type=str, default='cosine', choices=['cosine', 'linear'])
    parser.add_argument('--diffusion_loss_weight', type=float, default=0.5)
    parser.add_argument('--diffusion_t_frac', type=float, default=0.8)
    parser.add_argument('--num_folds', type=int, default=6, help='Split edge types into N folds (default=5).')
    parser.add_argument('--test_fold_idx', type=int, default=0, help='Which fold index (0-based) to use as TEST set.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sample_all', action='store_true', default=False, help='All edge types are sampled during training by default (True). This option can be disabled by setting it to False.')
    parser.add_argument('--max_per_type', type=int, default=5000)
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--amp_dtype', type=str, default='bf16', choices=['bf16', 'fp16'])
    parser.add_argument('--ddpm_dropout', type=float, default=0.1)
    parser.add_argument('--num_bases', type=int, default=16)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--num_neg', type=int, default=100)
    args = parser.parse_args()
    main(args)