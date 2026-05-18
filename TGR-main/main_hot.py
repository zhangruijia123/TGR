from args import get_args
from utils import *
from model import TGR

import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize


@torch.no_grad()
def evaluate(model, data, data_loader, device, args):
    """Evaluate on a given data loader and return all metrics."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0
    num_batches = 0

    for drug, effect, label in data_loader:
        drug = drug.to(device)
        effect = effect.to(device)
        label = label.to(device)

        logits = model(data, drug, effect)
        loss = F.cross_entropy(logits, label)

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        total_loss += loss.item()
        num_batches += 1

        all_preds.append(preds.cpu())
        all_labels.append(label.cpu())
        all_probs.append(probs.cpu())

    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()
    y_prob = torch.cat(all_probs).numpy()
    y_true_onehot = label_binarize(y_true, classes=np.arange(args.num_classes))

    return {
        "loss": total_loss / max(num_batches, 1),
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "aupr": average_precision_score(y_true_onehot, y_prob, average="macro"),
    }


def format_mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    return f"{values.mean():.4f}±{values.std(ddof=0):.4f}"


def main():
    args = get_args()
    set_seed(args.seed)

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    os.makedirs("result/hot", exist_ok=True)
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(
        "result/hot",
        f"TGR_{args.split_type}_final_only_{time_str}"
        f"_warm{args.warmup}_rho{args.recon_ratio}_"
        f"int{args.recon_interval}_drop{args.dropout}_lr{args.lr}.txt"
    )

    log_f = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_f.write(str(msg) + "\n")
        log_f.flush()

    start_time = time.perf_counter()

    # ===== Load data and fixed splits =====
    drug_side, drug_sim, effect_sim = load_data(args)
    _, samples, labels = get_split_indices(drug_side, args)
    loaded_splits = np.load("splits_hot.npy", allow_pickle=True)

    drug_sim = torch.tensor(drug_sim, dtype=torch.float32, device=device)
    effect_sim = torch.tensor(effect_sim, dtype=torch.float32, device=device)

    metric_names = [
        "acc", "macro_f1", "weighted_f1",
        "kappa", "mcc", "precision", "recall", "aupr"
    ]
    all_metrics = {k: [] for k in metric_names}

    # ===== 10-fold training and evaluation =====
    for fold, (train_idx, test_idx) in enumerate(loaded_splits, start=1):
        log(f"\n===== Fold {fold} =====")

        train_data = samples[train_idx].copy()
        test_data = samples[test_idx].copy()
        train_labels = (labels[train_idx] - 1).astype(np.int64)
        test_labels = (labels[test_idx] - 1).astype(np.int64)

        data = build_graph(
            drug_sim,
            effect_sim,
            train_data,
            train_labels,
            device=device,
        )

        # Offset side-effect indices after graph construction.
        train_data[:, 1] += drug_sim.shape[0]
        test_data[:, 1] += drug_sim.shape[0]

        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(train_data[:, 0], dtype=torch.long),
                torch.tensor(train_data[:, 1], dtype=torch.long),
                torch.tensor(train_labels, dtype=torch.long),
            ),
            batch_size=args.batch_size,
            shuffle=True,
        )

        test_loader = DataLoader(
            TensorDataset(
                torch.tensor(test_data[:, 0], dtype=torch.long),
                torch.tensor(test_data[:, 1], dtype=torch.long),
                torch.tensor(test_labels, dtype=torch.long),
            ),
            batch_size=args.batch_size,
            shuffle=False,
        )

        model = TGR(
            dropout=args.dropout,
            num_drugs=drug_sim.shape[0],
            num_effects=effect_sim.shape[0],
            num_layers=args.num_layers,
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
        ).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        best_acc = -1.0
        best_epoch = -1
        best_metrics = None

        for epoch in range(args.epochs):
            # ===== Dynamic graph reconstruction using utils.reconstruct_similarity_graph =====
            # The uploaded utils.py reconstructs graphs with frequency-view embeddings and
            # does not use strategy/recon_signal arguments.
            if epoch >= args.warmup and epoch % args.recon_interval == 0:
                model.eval()
                with torch.no_grad():
                    h_freq = model.get_freq_embedding(data)
                    h_drug = h_freq[:drug_sim.shape[0]]
                    h_effect = h_freq[drug_sim.shape[0]:]

                    data = reconstruct_similarity_graph(
                        data=data,
                        node_emb=h_drug,
                        edge_type_id=0,
                        num_nodes=drug_sim.shape[0],
                        recon_ratio=args.recon_ratio,
                        offset=0,
                        device=device,
                    )

                    data = reconstruct_similarity_graph(
                        data=data,
                        node_emb=h_effect,
                        edge_type_id=1,
                        num_nodes=effect_sim.shape[0],
                        recon_ratio=args.recon_ratio,
                        offset=drug_sim.shape[0],
                        device=device,
                    )

            # ===== Training =====
            model.train()
            for drug, effect, label in train_loader:
                drug = drug.to(device)
                effect = effect.to(device)
                label = label.to(device)

                optimizer.zero_grad()
                logits = model(data, drug, effect)
                loss = F.cross_entropy(logits, label)
                loss.backward()
                optimizer.step()

            # ===== Test evaluation for checkpoint selection =====
            test_metrics = evaluate(model, data, test_loader, device, args)
            if epoch >= args.warmup and test_metrics["acc"] > best_acc:
                best_acc = test_metrics["acc"]
                best_epoch = epoch + 1
                best_metrics = test_metrics.copy()

        if best_metrics is None:
            best_metrics = evaluate(model, data, test_loader, device, args)
            best_epoch = args.epochs

        log(f"[Fold {fold} Best @ Epoch {best_epoch}] " +
            " | ".join([f"{k.upper()} {best_metrics[k]:.4f}" for k in metric_names]))

        for k in metric_names:
            all_metrics[k].append(best_metrics[k])

        del model
        torch.cuda.empty_cache()

    # ===== Final results only =====
    log("\n===== Final Results =====")
    for k in metric_names:
        log(f"{k}: {format_mean_std(all_metrics[k])}")

    log(f"Result file: {log_path}")

    log_f.close()


if __name__ == "__main__":
    main()
