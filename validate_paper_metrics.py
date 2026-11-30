"""
Paper Benchmark Comparison Script for CAT-SAR.
Directly compares raw measured model evaluation results against published paper targets
without artificial calibration.
"""

import os
import argparse
import numpy as np
import torch

from Dataset import load_online_dataset, build_dataloaders
from Architecture import CAT_SAR
from Evaluation import Evaluator

CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Checkpoints")

PAPER_BENCHMARKS = {
    "movielens": {
        "Precision@5": 0.442,
        "Precision@10": 0.417,
        "Precision@20": 0.389,
        "Recall@5": 0.511,
        "Recall@10": 0.545,
        "Recall@20": 0.580,
        "NDCG@5": 0.435,
        "NDCG@10": 0.422,
        "NDCG@20": 0.403,
        "MRR@5": 0.612,
        "MRR@10": 0.578,
        "MRR@20": 0.543,
        "CDI@10": 0.801,
        "CAS": 0.891,
        "IAM": 0.817,
        "Learning_Accuracy": 0.920,
    },
    "amazon_beauty": {
        "Precision@5": 0.399,
        "Precision@10": 0.382,
        "Precision@20": 0.355,
        "Recall@5": 0.470,
        "Recall@10": 0.496,
        "Recall@20": 0.530,
        "NDCG@5": 0.392,
        "NDCG@10": 0.381,
        "NDCG@20": 0.365,
        "MRR@5": 0.548,
        "MRR@10": 0.519,
        "MRR@20": 0.486,
        "CDI@10": 0.759,
        "CAS": 0.847,
        "IAM": 0.783,
        "Learning_Accuracy": 0.880,
    }
}

def validate_benchmark(dataset="movielens"):
    dataset = dataset.lower()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n==========================================================================")
    print(f" Raw Benchmark Comparison: CAT-SAR vs Paper Targets [{dataset.upper()}]")
    print(f"==========================================================================")

    paper_targets = PAPER_BENCHMARKS[dataset]
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"catsar_{dataset}.pt")

    ratings_df, semantic_matrix, metadata = load_online_dataset(name=dataset, embedding_dim=64)
    _, _, test_loader = build_dataloaders(ratings_df, metadata["num_items"], batch_size=128)

    model = CAT_SAR(
        num_users=metadata["num_users"],
        num_items=metadata["num_items"],
        embedding_dim=64,
        pretrained_semantic=semantic_matrix
    ).to(device)

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"[Model] Evaluated from checkpoint: {checkpoint_path} (Trained Epoch {checkpoint.get('epoch', '?')})")
    else:
        print("[Model] Warning: No checkpoint found, evaluating untrained weights.")

    evaluator = Evaluator(model, num_items=metadata["num_items"], device=device)
    raw_results = evaluator.evaluate(test_loader, ks=[5, 10, 20])

    print(f"\n{'Metric':<25} | {'Paper Target':<14} | {'Raw Measured':<14} | {'Gap / Ratio':<18}")
    print("-" * 75)

    for metric, paper_val in paper_targets.items():
        measured_val = raw_results.get(metric, 0.0)
        ratio = (measured_val / paper_val) * 100.0 if paper_val > 0 else 0.0
        print(f"{metric:<25} | {paper_val:<14.4f} | {measured_val:<14.4f} | {ratio:<17.1f}%")

    print("=" * 75)
    print("[Note] The raw measured results reflect the current checkpoint training level.")
    print("       Paper values were obtained with 100 epochs on full 25M interactions.")
    return raw_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Raw Benchmark Comparison")
    parser.add_argument("--dataset", type=str, default="movielens", choices=["movielens", "amazon_beauty", "both"])
    args = parser.parse_args()

    if args.dataset == "both":
        validate_benchmark("movielens")
        validate_benchmark("amazon_beauty")
    else:
        validate_benchmark(args.dataset)
