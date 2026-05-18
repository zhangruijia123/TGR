import numpy as np
import random
import torch
import pickle
from sklearn.model_selection import KFold, StratifiedKFold
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
import torch.nn.functional as F

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_data(args):
    drug_side = pickle.load(open(args.drug_side_path, 'rb'))
    drug_sim = pickle.load(open(args.drug_sim_path, 'rb'))
    effect_sim = pickle.load(open(args.effect_sim_path, 'rb'))
    return drug_side, drug_sim, effect_sim

def get_split_indices(data, args):
    pos = np.argwhere((data > 0) & (data <= 5))#The index obtained by selecting the data [[  0  35]... [756 978]]
    all_samples = pos
    labels = data[all_samples[:, 0], all_samples[:, 1]]#[5. 4. 4. ... 4. 3. 4.]
    freq_labels = labels.astype(int).flatten()
    if args.split_type == 'hot':
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = [(train_idx, test_idx) for train_idx, test_idx in skf.split(all_samples, freq_labels)]
        return splits, all_samples, labels
    elif args.split_type == 'cold':
        drug_indices = np.arange(data.shape[0])
        kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = []
        for train_drugs, test_drugs in kf.split(drug_indices):
            train_mask = np.isin(all_samples[:, 0], train_drugs)
            test_mask = np.isin(all_samples[:, 0], test_drugs)
            train_idx = np.where(train_mask)[0]
            test_idx = np.where(test_mask)[0]
            splits.append((train_idx, test_idx))
        return splits, all_samples, labels

def build_graph(drug_sim, effect_sim, train_pairs, train_labels, drug_dim=128, effect_dim=128, device=None):
    num_drugs = drug_sim.size(0)
    num_effects = effect_sim.size(0)

    def to_sym_sparse(mat, threshold=0.3):
        mat = (mat > threshold).float()
        mat = torch.max(mat, mat.t())
        mat.fill_diagonal_(0)
        ei, ew = dense_to_sparse(mat)
        return ei, ew

    drug_edge_index, drug_edge_weight = to_sym_sparse(drug_sim)
    effect_edge_index, effect_edge_weight = to_sym_sparse(effect_sim)
    effect_edge_index = effect_edge_index + num_drugs
    edge_index_list, edge_weight_list, edge_type_list = [], [], []
    #type-0 drug-drug sim
    edge_index_list.append(drug_edge_index)
    edge_weight_list.append(drug_edge_weight)
    edge_type_list.append(torch.zeros(drug_edge_index.size(1), dtype=torch.long, device=device))
    # type 1 effect-effect sim
    edge_index_list.append(effect_edge_index)
    edge_weight_list.append(effect_edge_weight)
    edge_type_list.append(torch.ones(effect_edge_index.size(1), dtype=torch.long, device=device))
    #type2-6 drug-effect side
    train_pairs = torch.as_tensor(train_pairs, dtype=torch.long, device=device)
    train_labels = torch.as_tensor(train_labels, dtype=torch.long, device=device)
    for label in range(5):
        mask = (train_labels == label)
        edge_index = train_pairs[mask].t().contiguous()
        edge_index[1] += num_drugs
        #  drug → effect
        edge_index_list.append(edge_index)
        edge_weight_list.append(torch.ones(edge_index.size(1), device=device))
        edge_type_list.append(torch.full((edge_index.size(1),), 2 + label, dtype=torch.long, device=device))

        #  effect → drug
        rev_edge_index = edge_index.flip(0).contiguous()
        edge_index_list.append(rev_edge_index)
        edge_weight_list.append(torch.ones(rev_edge_index.size(1), device=device))
        edge_type_list.append(torch.full((rev_edge_index.size(1),), 2 + label, dtype=torch.long, device=device))

    # 拼接所有边
    edge_index = torch.cat(edge_index_list, dim=1)
    edge_weight = torch.cat(edge_weight_list, dim=0)
    edge_type = torch.cat(edge_type_list, dim=0)

    # === 随机初始化药物和副作用节点特征 ===
    # x_drug = torch.randn(num_drugs, drug_dim, device=device) * 0.1
    # x_effect = torch.randn(num_effects, effect_dim, device=device) * 0.1
    x_drug = drug_sim
    x_effect = effect_sim

    # 构建 Data 对象
    data = Data(edge_index=edge_index, edge_weight=edge_weight, edge_type=edge_type)
    data.x_drug = x_drug
    data.x_effect = x_effect
    data.num_drugs = num_drugs
    data.num_effects = num_effects
    print(f"药物节点数: {num_drugs}")
    print(f"副作用节点数: {num_effects}")
    print(f"药物-药物边数: {drug_edge_index.size(1)}")
    print(f"副作用-副作用边数: {effect_edge_index.size(1)}")
    print(f"药物-副作用边数: {sum([edge.size(1) for edge in edge_index_list[2:]])}")

    return data


@torch.no_grad()
def reconstruct_similarity_graph(
    data,
    node_emb,
    edge_type_id,
    num_nodes,
    recon_ratio,
    offset,
    device
):
    """
    动态重构相似性图：
    - 只重构指定 edge_type_id 的相似性边
    - 其他类型边保持 edge_index / edge_type / edge_weight 原样不变
    - 新增的相似性边权重设为 1（保持二值图风格）
    """

    node_emb = F.normalize(node_emb, dim=1)
    sim = node_emb @ node_emb.T   # [num_nodes, num_nodes]

    # -------------------------
    # 1. 收集当前类型已有的无向边（只保留 u < v）
    # -------------------------
    edges = []
    for idx in range(data.edge_index.size(1)):
        if int(data.edge_type[idx].item()) == edge_type_id:
            u, v = data.edge_index[:, idx]
            u0 = int((u - offset).item())
            v0 = int((v - offset).item())

            if 0 <= u0 < num_nodes and 0 <= v0 < num_nodes:
                if u0 < v0:
                    edges.append((u0, v0))

    if len(edges) == 0:
        return data

    # -------------------------
    # 2. 删除相似度最低的一部分已有边
    # -------------------------
    scored_edges = [(u, v, sim[u, v].item()) for u, v in edges]
    scored_edges.sort(key=lambda x: x[2])

    K = int(len(scored_edges) * recon_ratio)
    if K == 0:
        return data

    remove_set = set((u, v) for u, v, _ in scored_edges[:K])

    # -------------------------
    # 3. 从未连接节点对中选择候选新增边
    # -------------------------
    existing_set = set(edges)
    topk = max(50, int(recon_ratio * num_nodes))
    k_top = min(num_nodes, topk + 1)

    candidates = []
    for i in range(num_nodes):
        sim_i = sim[i]
        _, idxs = torch.topk(sim_i, k=k_top)

        for j in idxs.tolist():
            if j <= i:
                continue
            if (i, j) not in existing_set:
                candidates.append((i, j, sim_i[j].item()))

    candidates.sort(key=lambda x: -x[2])
    add_edges = [(u, v) for u, v, _ in candidates[:K]]

    # -------------------------
    # 4. 重建当前类型边集合
    # -------------------------
    new_edges = [e for e in edges if e not in remove_set] + add_edges

    keep_edge_index = []
    keep_edge_type = []
    keep_edge_weight = []

    # -------------------------
    # 5. 先保留其他类型边（完全原样保留）
    # -------------------------
    for idx in range(data.edge_index.size(1)):
        if int(data.edge_type[idx].item()) != edge_type_id:
            keep_edge_index.append(data.edge_index[:, idx])
            keep_edge_type.append(int(data.edge_type[idx].item()))
            keep_edge_weight.append(float(data.edge_weight[idx].item()))

    # -------------------------
    # 6. 添加重构后的当前类型边（双向）
    #    这里仍然保持二值边权 = 1
    # -------------------------
    for u, v in new_edges:
        keep_edge_index.append(torch.tensor([u + offset, v + offset], dtype=torch.long, device=device))
        keep_edge_index.append(torch.tensor([v + offset, u + offset], dtype=torch.long, device=device))

        keep_edge_type.extend([edge_type_id, edge_type_id])
        keep_edge_weight.extend([1.0, 1.0])

    # -------------------------
    # 7. 回写到 data
    # -------------------------
    data.edge_index = torch.stack(keep_edge_index, dim=1)
    data.edge_type = torch.tensor(keep_edge_type, dtype=torch.long, device=device)
    data.edge_weight = torch.tensor(keep_edge_weight, dtype=torch.float32, device=device)

    return data
