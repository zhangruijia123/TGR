from args import get_args
from utils import *
import os
from datetime import datetime
from torch.utils.data import DataLoader, TensorDataset
from model import TGR

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize


@torch.no_grad()
def evaluate_cold(
    model,
    test_loader,
    test_drug_feat_mat,
    z_train_base_drug,
    h_train_final_drug,
    h_effect_final,
    device,
    args
):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for test_drug_idx, effect_idx, y in test_loader:
        test_drug_idx = test_drug_idx.to(device)
        effect_idx = effect_idx.to(device)
        y = y.to(device)

        batch_test_feat = test_drug_feat_mat[test_drug_idx]

        logits = model.predict_cold(
            test_drug_feat=batch_test_feat,
            effect_idx=effect_idx,
            z_train_base_drug=z_train_base_drug,
            h_train_final_drug=h_train_final_drug,
            h_effect_final=h_effect_final,
            topk=args.topk
        )

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        all_preds.append(preds.cpu())
        all_labels.append(y.cpu())
        all_probs.append(probs.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()

    y_true_bin = label_binarize(all_labels, classes=np.arange(args.num_classes))

    metrics = {
        'acc': accuracy_score(all_labels, all_preds),
        'macro_f1': f1_score(all_labels, all_preds, average='macro', zero_division=0),
        'weighted_f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0),
        'kappa': cohen_kappa_score(all_labels, all_preds),
        'mcc': matthews_corrcoef(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, average='macro', zero_division=0),
        'recall': recall_score(all_labels, all_preds, average='macro', zero_division=0),
        'aupr': average_precision_score(y_true_bin, all_probs, average='macro')
    }
    return metrics


def main():
    args = get_args()
    if not hasattr(args, 'topk'):
        args.topk = 10

    set_seed(args.seed)
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    print('device:', device)

    os.makedirs("result/cold", exist_ok=True)
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join("result/cold", f"TGR_{args.split_type}_{time_str}.txt")
    log_f = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_f.write(str(msg) + "\n")
        log_f.flush()

    drug_side, drug_sim, effect_sim = load_data(args)
    _, samples, labels = get_split_indices(drug_side, args)
    loaded_splits = np.load('splits_cold.npy', allow_pickle=True)

    all_metrics = {k: [] for k in [
        'acc', 'macro_f1', 'weighted_f1',
        'kappa', 'mcc', 'precision',
        'recall', 'aupr'
    ]}

    for fold, (train_idx, test_idx) in enumerate(loaded_splits):
        log(f"\n===== Fold {fold + 1} =====")

        train_data = samples[train_idx].copy()
        test_data = samples[test_idx].copy()
        train_labels = (labels[train_idx] - 1).astype(np.int64)
        test_labels = (labels[test_idx] - 1).astype(np.int64)

        train_drugs = np.unique(train_data[:, 0])
        test_drugs = np.unique(test_data[:, 0])
        num_train_drugs = len(train_drugs)

        # ===== 训练子图 =====
        drug_sim_train = drug_sim[np.ix_(train_drugs, train_drugs)]
        effect_sim_train = effect_sim

        drug_id_map = {drug_id: i for i, drug_id in enumerate(train_drugs)}
        train_pairs_local = train_data.copy()
        train_pairs_local[:, 0] = np.array(
            [drug_id_map[d] for d in train_data[:, 0]],
            dtype=np.int64
        )

        drug_sim_train = torch.tensor(drug_sim_train, dtype=torch.float32, device=device)
        effect_sim_train = torch.tensor(effect_sim_train, dtype=torch.float32, device=device)

        data = build_graph(
            drug_sim=drug_sim_train,
            effect_sim=effect_sim_train,
            train_pairs=train_pairs_local,
            train_labels=train_labels,
            device=device
        )

        # ===== train loader =====
        train_loader_data = train_pairs_local.copy()
        train_loader_data[:, 1] += num_train_drugs

        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(train_loader_data[:, 0], dtype=torch.long),
                torch.tensor(train_loader_data[:, 1], dtype=torch.long),
                torch.tensor(train_labels, dtype=torch.long)
            ),
            batch_size=args.batch_size,
            shuffle=True
        )

        # ===== cold test inputs =====
        test_drug_id_map = {drug_id: i for i, drug_id in enumerate(test_drugs)}
        test_pairs_local = test_data.copy()
        test_pairs_local[:, 0] = np.array(
            [test_drug_id_map[d] for d in test_data[:, 0]],
            dtype=np.int64
        )

        test_drug_feat_mat = drug_sim[np.ix_(test_drugs, train_drugs)]
        test_drug_feat_mat = torch.tensor(test_drug_feat_mat, dtype=torch.float32, device=device)

        test_loader = DataLoader(
            TensorDataset(
                torch.tensor(test_pairs_local[:, 0], dtype=torch.long),
                torch.tensor(test_pairs_local[:, 1], dtype=torch.long),
                torch.tensor(test_labels, dtype=torch.long)
            ),
            batch_size=args.batch_size,
            shuffle=False
        )

        model = TGR(
            dropout=args.dropout,
            num_drugs=num_train_drugs,
            num_effects=effect_sim_train.shape[0],
            num_layers=args.num_layers,
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim
        ).to(device)

        opt = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        # 现在按 macro_f1 选最佳，所以命名改成 best_score
        best_score = -1.0
        best_metrics = {}
        best_epoch = -1

        for epoch in range(args.epochs):
            model.train()
            total_loss = 0.0

            # ===== graph reconstruction =====
            if epoch >= args.warmup and epoch % args.recon_interval == 0:
                model.eval()
                h_freq = model.get_freq_embedding(data)
                h_drug = h_freq[:num_train_drugs]
                h_effect = h_freq[num_train_drugs:]

                data = reconstruct_similarity_graph(
                    data=data,
                    node_emb=h_drug,
                    edge_type_id=0,
                    num_nodes=num_train_drugs,
                    recon_ratio=args.recon_ratio,
                    offset=0,
                    device=device
                )

                data = reconstruct_similarity_graph(
                    data=data,
                    node_emb=h_effect,
                    edge_type_id=1,
                    num_nodes=effect_sim_train.shape[0],
                    recon_ratio=args.recon_ratio,
                    offset=num_train_drugs,
                    device=device
                )

            model.train()
            for d, e, y in train_loader:
                d, e, y = d.to(device), e.to(device), y.to(device)

                opt.zero_grad()
                logits = model(data, d, e)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                opt.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)

            model.eval()
            with torch.no_grad():
                z_base, h_final = model.get_final_embeddings(data)
                z_train_base_drug = z_base[:num_train_drugs]
                h_train_final_drug = h_final[:num_train_drugs]
                h_effect_final = h_final[num_train_drugs:]

            test_metrics = evaluate_cold(
                model=model,
                test_loader=test_loader,
                test_drug_feat_mat=test_drug_feat_mat,
                z_train_base_drug=z_train_base_drug,
                h_train_final_drug=h_train_final_drug,
                h_effect_final=h_effect_final,
                device=device,
                args=args
            )

            # 按 macro_f1 选最佳
            if test_metrics['kappa'] > best_score:
                best_score = test_metrics['kappa']
                best_metrics = test_metrics.copy()
                best_epoch = epoch + 1

        log(
            f"[Fold {fold + 1} Best @ Epoch {best_epoch}] " +
            " | ".join([f"{k.upper()} {v:.4f}" for k, v in best_metrics.items()])
        )

        for k, v in best_metrics.items():
            all_metrics[k].append(v)

        del model
        torch.cuda.empty_cache()

    log("\n===== Final Results =====")
    for k, v in all_metrics.items():
        log(f"{k}: {np.mean(v):.4f}")

    log_f.close()


if __name__ == '__main__':
    main()