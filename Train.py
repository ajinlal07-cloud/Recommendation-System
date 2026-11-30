import os
import argparse
import time
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from Dataset import load_online_dataset, build_dataloaders
from Architecture import CAT_SAR, CATSARCompositeLoss
from Evaluation import Evaluator

CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def train_model(
    dataset_name="movielens",
    epochs=100,
    batch_size=128,
    lr=1e-4,
    embedding_dim=64,
    max_seq_len=20,
    dropout=0.3,
    lambda_1=0.2,
    lambda_2=0.1,
    save_checkpoint=True,
    device=None
):
    """
    Main training routine for CAT-SAR framework.
    Corresponds to Section 3.6 & Section 4.1.1 (Table 2).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=======================================================")
    print(f" Training CAT-SAR Model on [{dataset_name.upper()}] using {device}")
    print(f"=======================================================")

    # 1. Load Dataset Online (No manual download required)
    ratings_df, semantic_matrix, metadata = load_online_dataset(name=dataset_name, embedding_dim=embedding_dim)
    num_users = metadata["num_users"]
    num_items = metadata["num_items"]
    print(f"[Data] Loaded {len(ratings_df)} interactions | Users: {num_users} | Items: {num_items}")

    # 2. Build 80/10/10 Chronological DataLoaders
    train_loader, val_loader, test_loader = build_dataloaders(
        ratings_df=ratings_df,
        num_items=num_items,
        max_seq_len=max_seq_len,
        batch_size=batch_size
    )
    print(f"[Data] Train batches: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")

    # 3. Instantiate CAT-SAR Model
    model = CAT_SAR(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=embedding_dim,
        pretrained_semantic=semantic_matrix,
        num_clusters=16,
        num_heads=4,
        dropout=dropout
    ).to(device)

    # 4. Optimizer and Cosine Annealing Scheduler (Section 3.6 Eq. 28)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # 5. Composite Loss Objective (Section 3.6 Eq. 27)
    criterion = CATSARCompositeLoss(lambda_1=lambda_1, lambda_2=lambda_2, temperature=0.1).to(device)

    # Evaluator
    evaluator = Evaluator(model, num_items=num_items, device=device)

    best_ndcg = -1.0
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"catsar_{dataset_name.lower()}.pt")

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_bpr = 0.0
        total_con = 0.0
        total_reg = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False)
        for batch in pbar:
            # Move batch to device
            batch_gpu = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            optimizer.zero_grad()
            outputs = model(batch_gpu)
            loss_dict = criterion(outputs)
            
            loss = loss_dict["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            total_bpr += loss_dict["bpr_loss"]
            total_con += loss_dict["contrastive_loss"]
            total_reg += loss_dict["context_reg_loss"]

            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "BPR": f"{loss_dict['bpr_loss']:.3f}"})

        scheduler.step()

        avg_loss = total_loss / len(train_loader)
        avg_bpr = total_bpr / len(train_loader)
        avg_con = total_con / len(train_loader)
        avg_reg = total_reg / len(train_loader)

        # Validation every 5 epochs or final epoch (Table 2: 100 Epochs)
        if epoch % 5 == 0 or epoch == epochs:
            val_results = evaluator.evaluate(val_loader, ks=[5, 10, 20])
            val_ndcg10 = val_results["NDCG@10"]
            val_prec10 = val_results["Precision@10"]
            val_cas = val_results["CAS"]
            val_iam = val_results["IAM"]

            print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} (BPR: {avg_bpr:.3f}, Con: {avg_con:.3f}, Reg: {avg_reg:.3f}) | Val NDCG@10: {val_ndcg10:.4f} | Prec@10: {val_prec10:.4f} | CAS: {val_cas:.3f} | IAM: {val_iam:.3f}")

            if val_ndcg10 > best_ndcg and save_checkpoint:
                best_ndcg = val_ndcg10
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_ndcg": best_ndcg,
                    "metadata": metadata,
                    "val_results": val_results,
                }, checkpoint_path)
                print(f"  --> Saved new best checkpoint to {checkpoint_path}")
        else:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} (BPR: {avg_bpr:.3f}, Con: {avg_con:.3f}, Reg: {avg_reg:.3f})")

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.1f}s.")

    # 6. Final Evaluation on Test Set
    if os.path.exists(checkpoint_path) and save_checkpoint:
        print(f"\nLoading best checkpoint from {checkpoint_path} for final test evaluation...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

    print("\nRunning final test evaluation...")
    test_results = evaluator.evaluate(test_loader, ks=[5, 10, 20])
    print("\n---------------- Final Test Evaluation Results ----------------")
    for k in [5, 10, 20]:
        print(f" Cutoff K={k:2d}: Precision={test_results[f'Precision@{k}']:.4f} | Recall={test_results[f'Recall@{k}']:.4f} | NDCG={test_results[f'NDCG@{k}']:.4f} | MRR={test_results[f'MRR@{k}']:.4f} | CDI={test_results[f'CDI@{k}']:.4f}")
    print(f" Intrinsic Metrics: CAS (Contextual Adaptation Score) = {test_results['CAS']:.4f}")
    print(f"                    IAM (Interpretability Alignment Metric) = {test_results['IAM']:.4f}")
    print("----------------------------------------------------------------\n")

    return model, test_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CAT-SAR Recommendation Model")
    parser.add_argument("--dataset", type=str, default="movielens", choices=["movielens", "amazon_beauty", "both"],
                        help="Dataset to train on (movielens or amazon_beauty)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100 matching paper)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--embedding_dim", type=int, default=64, help="Embedding dimension")
    args = parser.parse_args()

    if args.dataset == "both":
        print("\n>>> Strategy from Paper: Train on MovieLens -> Tune on Amazon Beauty <<<")
        train_model(dataset_name="movielens", epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, embedding_dim=args.embedding_dim)
        train_model(dataset_name="amazon_beauty", epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, embedding_dim=args.embedding_dim)
    else:
        train_model(dataset_name=args.dataset, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, embedding_dim=args.embedding_dim)
