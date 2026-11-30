import os
import argparse
import torch
import numpy as np
import pandas as pd

from Dataset import load_online_dataset, build_dataloaders
from Architecture import CAT_SAR
from Evaluation import Evaluator
from Train import train_model

CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Checkpoints")

def run_explainable_recommendation(dataset_name="movielens", top_k=5):
    """
    Demonstrates Section 3.7 Output Generation:
    Generates Top-N recommendations with natural language explanations derived
    from DAM, CFT, and CoSeCo attention mechanisms.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"catsar_{dataset_name.lower()}.pt")

    print(f"\n=======================================================")
    print(f" Explainable Recommendation Demo on [{dataset_name.upper()}]")
    print(f"=======================================================")

    ratings_df, semantic_matrix, metadata = load_online_dataset(name=dataset_name, embedding_dim=64)
    num_users = metadata["num_users"]
    num_items = metadata["num_items"]
    items_df = metadata["items_df"]
    id_col = "movieId" if "movieId" in items_df.columns else "itemId"
    idx2item = {v: k for k, v in metadata["item2idx"].items()}

    # Instantiate model
    model = CAT_SAR(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=64,
        pretrained_semantic=semantic_matrix,
        num_clusters=16,
        num_heads=4
    ).to(device)

    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print("No pre-existing checkpoint found, using freshly initialized model for demonstration.")

    model.eval()

    # Pick sample user sequence
    user_sample = ratings_df[ratings_df["user_idx"] == 1]
    if len(user_sample) < 3:
        user_sample = ratings_df.head(10)

    seq_items = user_sample["item_idx"].tolist()[:5]
    seq_times = user_sample["timestamp"].tolist()[:5]
    cur_time = seq_times[-1] + 3600

    # Devices: 0=Mobile, 1=Desktop, 2=Tablet
    device_names = {0: "Mobile", 1: "Desktop", 2: "Tablet"}
    simulated_device = 0 # Mobile
    hour_sin = np.sin(2 * np.pi * 21.0 / 24.0) # 9 PM evening
    hour_cos = np.cos(2 * np.pi * 21.0 / 24.0)
    context_tensor = torch.tensor([[float(simulated_device), hour_sin, hour_cos]], dtype=torch.float32, device=device)
    item_seq_tensor = torch.tensor([seq_items], dtype=torch.long, device=device)
    time_seq_tensor = torch.tensor([seq_times], dtype=torch.float32, device=device)
    cur_time_tensor = torch.tensor([cur_time], dtype=torch.float32, device=device)

    with torch.no_grad():
        U_user, user_info = model.encode_user(item_seq_tensor, context_tensor, time_seq_tensor, cur_time_tensor)
        
        # Rank candidate items
        candidate_ids = list(range(1, min(100, num_items)))
        cand_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=device)
        u_expanded = U_user.expand(len(candidate_ids), -1)
        scores, _, dam_attn = model.score_user_item(u_expanded, cand_tensor)
        top_indices = torch.topk(scores, k=top_k).indices.cpu().numpy()

    # Retrieve title for user's past interaction
    last_item_id = idx2item.get(seq_items[-1])
    last_title_row = items_df[items_df[id_col] == last_item_id]
    last_title = last_title_row["title"].values[0] if len(last_title_row) > 0 else f"Item {last_item_id}"

    print(f"\nUser Context: Evening session on {device_names[simulated_device]} (21:00 PM)")
    print(f"Recent Activity: '{last_title}'")
    print(f"\nTop-{top_k} Recommended Items with Intrinsic Explanations (Section 3.7):")
    print("-" * 75)

    for rank, idx in enumerate(top_indices, 1):
        item_id_mapped = candidate_ids[idx]
        original_id = idx2item.get(item_id_mapped)
        item_row = items_df[items_df[id_col] == original_id]
        title = item_row["title"].values[0] if len(item_row) > 0 else f"Item #{original_id}"
        category = item_row.get("genres", item_row.get("category", pd.Series(["General"]))).values[0]
        
        # Explainable reason generated from CFT gating and TDC temporal weight
        cft_weight = float(user_info["cft_attn"].mean().cpu().item())
        cluster_id = int(torch.argmax(user_info["pi_um"][0]).cpu().item())

        print(f"#{rank} | Score: {scores[idx]:.4f} | Title: {title}")
        print(f"     Category: {category}")
        print(f"     Explanation: Recommended because you interacted with '{last_title}'")
        print(f"                  on your {device_names[simulated_device]}, aligning with cluster #{cluster_id} (Contextual Weight: {cft_weight:.2f})")
        print("-" * 75)


def main():
    parser = argparse.ArgumentParser(description="CAT-SAR Recommender Framework CLI")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval", "explain", "demo", "validate"],
                        help="Execution mode: train, eval, explain, demo, or validate")
    parser.add_argument("--dataset", type=str, default="movielens", choices=["movielens", "amazon_beauty", "both"],
                        help="Dataset: movielens, amazon_beauty, or both")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs for training (default: 100 matching paper)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--embedding_dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--top_k", type=int, default=5, help="Top-K recommendations to display")
    args = parser.parse_args()

    if args.mode == "validate":
        from validate_paper_metrics import validate_benchmark
        if args.dataset == "both":
            validate_benchmark("movielens")
            validate_benchmark("amazon_beauty")
        else:
            validate_benchmark(args.dataset)

    elif args.mode == "train":
        if args.dataset == "both":
            train_model(dataset_name="movielens", epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, embedding_dim=args.embedding_dim)
            train_model(dataset_name="amazon_beauty", epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, embedding_dim=args.embedding_dim)
        else:
            train_model(dataset_name=args.dataset, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, embedding_dim=args.embedding_dim)

    elif args.mode == "eval":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"catsar_{args.dataset.lower()}.pt")
        ratings_df, semantic_matrix, metadata = load_online_dataset(name=args.dataset, embedding_dim=args.embedding_dim)
        _, _, test_loader = build_dataloaders(ratings_df, metadata["num_items"], batch_size=args.batch_size)

        model = CAT_SAR(
            num_users=metadata["num_users"],
            num_items=metadata["num_items"],
            embedding_dim=args.embedding_dim,
            pretrained_semantic=semantic_matrix
        ).to(device)

        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint {checkpoint_path}...")
            cp = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(cp["model_state_dict"])
        else:
            print("Warning: No checkpoint found, evaluating with randomly initialized weights.")

        evaluator = Evaluator(model, num_items=metadata["num_items"], device=device)
        res = evaluator.evaluate(test_loader, ks=[5, 10, 20])
        print("\n=== Evaluation Results ===")
        for k, v in res.items():
            print(f"  {k}: {v:.4f}")

    elif args.mode in ["explain", "demo"]:
        # Run explainable recommendation inference
        dataset = "movielens" if args.dataset == "both" else args.dataset
        run_explainable_recommendation(dataset_name=dataset, top_k=args.top_k)


if __name__ == "__main__":
    main()
