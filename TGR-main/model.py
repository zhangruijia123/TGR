import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class TGR(nn.Module):
    def __init__(self, dropout: float,
                 num_drugs: int,
                 num_effects: int,
                 num_layers: int,
                 num_classes: int,
                 hidden_dim: int):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.num_drugs = num_drugs
        self.num_effects = num_effects
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.freq_gnn_layers = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim, normalize=True)
            for _ in range(num_layers)
        ])
        self.sim_convs = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim, normalize=True)
            for _ in range(num_layers)
        ])
        self.linner_drug = nn.Sequential(
            nn.Linear(self.num_drugs, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            # nn.Linear(hidden_dim, num_classes)
        )
        self.linner_effect = nn.Sequential(
            nn.Linear(self.num_effects, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            # nn.Linear(hidden_dim, num_classes)
        )
        self.linner_share = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            # nn.Linear(hidden_dim, num_classes)
        )
        self.classifier = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        # ===== modules for alternative cross-view fusion strategies =====
        # weighted_sum: learnable scalar weights for frequency and similarity views
        self.fusion_logits = nn.Parameter(torch.zeros(2))

        # attention: node-wise attention over two views
        self.view_attn = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2)
        )
        self.w_pi_1 = nn.Linear(hidden_dim, hidden_dim)
        self.w_pi_2 = nn.Linear(hidden_dim, hidden_dim)
        self.w_c_z = nn.Linear(hidden_dim, hidden_dim)
        self.u_j_z = nn.Linear(hidden_dim, hidden_dim)
        self.w_c_r = nn.Linear(hidden_dim, hidden_dim)
        self.u_j_r = nn.Linear(hidden_dim, hidden_dim)
        self.w_p = nn.Linear(hidden_dim, hidden_dim)
        self.u_p = nn.Linear(hidden_dim, hidden_dim)
        self.w_i = nn.Linear(hidden_dim, hidden_dim)
        self.u_i = nn.Linear(hidden_dim, hidden_dim)

    def generate_sess_emb(self, s_emb, t_emb):
        m_c = torch.tanh(self.w_pi_1(s_emb * t_emb))
        m_j = torch.tanh(self.w_pi_2(s_emb + t_emb))
        r_i = torch.sigmoid(self.w_c_z(m_c) + self.u_j_z(m_j))
        r_p = torch.sigmoid(self.w_c_r(m_c) + self.u_j_r(m_j))
        m_p = torch.tanh(self.w_p(s_emb * r_p) + self.u_p((1 - r_p) * t_emb))
        m_i = torch.tanh(self.w_i(t_emb * r_i) + self.u_i((1 - r_i) * s_emb))
        p_pre = (s_emb + m_i) * m_p
        i_pre = (t_emb + m_p) * m_i
        return i_pre, p_pre

    def _mask_edges(self, edge_type, r):
        return edge_type == (2 + r)
    def encode_graph(self, x, edge_index, edge_weight, conv_layers):
        for conv in conv_layers:
            x = F.relu(conv(x, edge_index, edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def encode_freq(self, x, edge_index, edge_weight, edge_type, agg='mean'):
        #区分边关系
        h_list = []
        for r in range(self.num_classes):
            m = self._mask_edges(edge_type, r)
            ei_r, ew_r = edge_index[:, m], edge_weight[m]
            if ei_r.numel() == 0:
                continue
            h_r = self.encode_graph(x, ei_r, ew_r, self.freq_gnn_layers)
            h_list.append(h_r)
        if not h_list:
            return torch.zeros_like(x)
        if agg == 'sum':
            return sum(h_list)
        elif agg == 'mean':
            return torch.mean(torch.stack(h_list), dim=0)
        # elif agg == 'weighted':
        #     # 可根据边数量或频率值加权
        #     weights = torch.tensor(rel_sizes, dtype=torch.float32, device=x.device)
        #     weights = weights / (weights.sum() + 1e-8)
        #     return sum(w * h for w, h in zip(weights, h_list))
    #
    def encode_sim(self, x, data):
        # h_list = []
        sim_mask = (data.edge_type == 0) | (data.edge_type == 1)
        ei_sim = data.edge_index[:, sim_mask]
        ew_sim = data.edge_weight[sim_mask] if data.edge_weight is not None else None
        h = self.encode_graph(x, ei_sim, ew_sim, self.sim_convs)
        return h

    @torch.no_grad()
    def get_freq_embedding(self, data):
        self.eval()
        x_drug = self.linner_drug(data.x_drug)
        x_effect = self.linner_effect(data.x_effect)
        x = torch.cat([x_drug, x_effect], dim=0)
        x = self.linner_share(x)

        h_freq = self.encode_freq(
            x,
            data.edge_index,
            data.edge_weight,
            data.edge_type,
            agg='mean'
        )
        return h_freq

    @torch.no_grad()
    def get_sim_embedding(self, data):
        """
        Obtain similarity-view embeddings for sim-view-guided rewiring.
        This variant uses embeddings learned from the current similarity graph
        to reconstruct the similarity graph itself.
        """
        self.eval()

        x_drug = self.linner_drug(data.x_drug)
        x_effect = self.linner_effect(data.x_effect)
        x = torch.cat([x_drug, x_effect], dim=0)
        x = self.linner_share(x)

        h_sim = self.encode_sim(x, data)
        return h_sim

    def get_base_embeddings(self, data):
        """
        返回共享空间下的基础表示:
        z_base shape = [num_drugs + num_effects, hidden_dim]
        """
        x_drug = self.linner_drug(data.x_drug)
        x_effect = self.linner_effect(data.x_effect)
        x = torch.cat([x_drug, x_effect], dim=0)
        z_base = self.linner_share(x)
        return z_base

    def get_final_embeddings(self, data):
        """
        返回:
        z_base: 共享空间基础表示
        h_final: 图传播/重构后的最终表示
        """
        z_base = self.get_base_embeddings(data)

        h_freq = self.encode_freq(
            z_base, data.edge_index, data.edge_weight, data.edge_type, agg='mean'
        )
        h_sim = self.encode_sim(z_base, data)
        h_freq1, h_sim1 = self.generate_sess_emb(h_freq, h_sim)
        #h = h_freq+h_sim
        # alpha = torch.softmax(self.fusion_logits, dim=0)
        # h= alpha[0] * h_freq + alpha[1] * h_sim
        # attn_logits = self.view_attn(torch.cat([h_freq, h_sim], dim=1))  # [N, 2]
        # attn = torch.softmax(attn_logits, dim=1)
        # h = attn[:, 0:1] * h_freq + attn[:, 1:2] * h_sim
        #h_final = torch.cat([h, h], dim=1)
        #h_final = torch.cat([h, h], dim=1)
        h_final = torch.cat([h_freq1, h_sim1], dim=1)
        # h_final = torch.cat([h_freq, h_sim], dim=1)

        return z_base, h_final

    def infer_cold_drug_embedding(self, test_drug_feat, z_train_base_drug, h_train_final_drug, topk=10):
        """
        test_drug_feat: [B, num_train_drugs]
            每个测试药物对训练药物集合的相似性向量
        z_train_base_drug: [num_train_drugs, hidden_dim]
            训练药物在共享空间的基础表示
        h_train_final_drug: [num_train_drugs, 2*hidden_dim]
            训练药物的最终表示
        """
        # 测试药物先映射到与训练药物相同的共享空间
        z_test = self.linner_share(self.linner_drug(test_drug_feat))  # [B, hidden_dim]

        # 归一化后计算余弦相似度
        z_test_norm = F.normalize(z_test, p=2, dim=1)  # [B, hidden_dim]
        z_train_norm = F.normalize(z_train_base_drug, p=2, dim=1)  # [N, hidden_dim]

        sim = torch.matmul(z_test_norm, z_train_norm.t())  # [B, N]

        k = min(topk, sim.size(1))
        topk_val, topk_idx = torch.topk(sim, k=k, dim=1)  # [B, k], [B, k]

        # 用 softmax 作为归一化权重，通常比直接除和更稳
        weights = F.softmax(topk_val, dim=1)  # [B, k]

        neigh_emb = h_train_final_drug[topk_idx]  # [B, k, 2*hidden_dim]
        h_test_drug = torch.sum(weights.unsqueeze(-1) * neigh_emb, dim=1)  # [B, 2*hidden_dim]

        return h_test_drug

    def predict_cold(self, test_drug_feat, effect_idx, z_train_base_drug, h_train_final_drug, h_effect_final, topk=10):
        """
        冷启动测试预测
        test_drug_feat: [B, num_train_drugs]
        effect_idx: [B]，这里是副作用原始索引，不需要加药物偏移
        h_effect_final: [num_effects, 2*hidden_dim]
        """
        h_test_drug = self.infer_cold_drug_embedding(
            test_drug_feat=test_drug_feat,
            z_train_base_drug=z_train_base_drug,
            h_train_final_drug=h_train_final_drug,
            topk=topk
        )

        h_effect = h_effect_final[effect_idx]  # [B, 2*hidden_dim]
        h_cat = torch.cat([h_test_drug, h_effect], dim=1)  # [B, 4*hidden_dim]
        out = self.classifier(h_cat)
        return out

    def forward(self, data, drug_idx, effect_idx):
        _, h_final = self.get_final_embeddings(data)
        h_d = h_final[drug_idx]
        h_e = h_final[effect_idx]
        h_cat = torch.cat([h_d, h_e], dim=1)
        out = self.classifier(h_cat)
        return out

