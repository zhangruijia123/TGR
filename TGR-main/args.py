import argparse



def get_args():
    parser = argparse.ArgumentParser(description='Drug-Side Effect Frequency Prediction')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--drug_side_path', type=str, default='./data/drug_side.pkl')
    parser.add_argument('--drug_sim_path', type=str, default='./data/Text_similarity_five.pkl')
    parser.add_argument('--effect_sim_path', type=str, default='./data/side_effect_semantic.pkl')

    parser.add_argument('--split_type', type=str, default='cold', choices=['hot', 'cold'],
                        help='Hot start vs Cold start splitting')
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden layer dimension')
    parser.add_argument('--drug_dim', type=int, default=128)
    parser.add_argument('--effect_dim', type=int, default=128)
    #冷启动
    # parser.add_argument('--dropout', type=float, default=0.3)
    # parser.add_argument('--num_layers', type=int, default=2)
    # parser.add_argument('--num_classes', type=int, default=5)
    # parser.add_argument('--lr', type=float, default=1e-3)
    # parser.add_argument('--topk', type=int, default=5)
    # parser.add_argument('--epochs', type=int, default=100)  # 100
    # parser.add_argument('--weight_decay', type=float, default=0.00001, metavar='FLOAT', help='weight decay')
    # parser.add_argument('--warmup', type=int, default=40, help='开始图重构的轮数')
    # parser.add_argument('--recon_interval', type=int, default=10, help='图重构间隔轮数')
    # parser.add_argument('--recon_ratio', type=float, default=0.05, help='保留边比例')
    #独立测试

    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--num_classes', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--topk', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=100)  # 100
    parser.add_argument('--weight_decay', type=float, default=0.0001, metavar='FLOAT', help='weight decay')
    parser.add_argument('--warmup', type=int, default=40, help='开始图重构的轮数')
    parser.add_argument('--recon_interval', type=int, default=15, help='图重构间隔轮数')
    parser.add_argument('--recon_ratio', type=float, default=0.05, help='保留边比例')
    parser.add_argument('--dropout', type=float, default=0.2)
    #热启动
    # parser.add_argument('--dropout', type=float, default=0.1)
    # parser.add_argument('--num_layers', type=int, default=2)
    # parser.add_argument('--num_classes', type=int, default=5)
    # parser.add_argument('--lr', type=float, default=1e-3)
    # parser.add_argument('--epochs', type=int, default=100)  # 100
    # parser.add_argument('--weight_decay', type=float, default=0.00001, metavar='FLOAT', help='weight decay')
    # parser.add_argument('--warmup', type=int, default=40, help='开始图重构的轮数')
    # parser.add_argument('--recon_interval', type=int, default=10, help='图重构间隔轮数')
    # parser.add_argument('--recon_ratio', type=float, default=0.1, help='保留边比例')
    parser.add_argument(
        '--recon_strategy',
        type=str,
        default='add_cut',
        choices=['none', 'add_cut', 'random', 'add_only', 'cut_only'],
        help='Dynamic rewiring strategy'
    )

    parser.add_argument(
        '--recon_signal',
        type=str,
        default='freq_emb',
        choices=['freq_emb', 'sim_emb', 'base_emb'],
        help='Guidance signal used for graph rewiring'
    )
    # 在get_args()函数中添加：
    return parser.parse_args()