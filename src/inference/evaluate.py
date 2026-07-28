import argparse
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.inference.verifier import AuthorVerifier


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate authorship verification.")
    parser.add_argument("--data", type=Path, default=Path("data/final_authorship_data.pkl"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--pairs", type=int, default=10000)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--vocab-buffer", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def generate_pairs(x_data, author_indices, pair_count):
    authors = [a for a, indices in author_indices.items() if len(indices) >= 2]
    pairs, labels = [], []
    for _ in range(pair_count // 2):
        author = random.choice(authors)
        first, second = random.sample(list(author_indices[author]), 2)
        pairs.append((x_data[first], x_data[second]))
        labels.append(1)

        first_author, second_author = random.sample(authors, 2)
        first_idx = random.choice(author_indices[first_author])
        second_idx = random.choice(author_indices[second_author])
        pairs.append((x_data[first_idx], x_data[second_idx]))
        labels.append(0)
    return pairs, np.asarray(labels)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    with args.data.open("rb") as file:
        data = pickle.load(file)

    x_key = f"X_{args.split}"
    indices_key = f"author_indices_{args.split}"
    if x_key not in data or indices_key not in data:
        raise KeyError(
            f"The dataset must contain both '{x_key}' and '{indices_key}'."
        )

    max_id = max(int(np.max(data["X_train"])), int(np.max(data[x_key])))
    verifier = AuthorVerifier(
        model_path=args.checkpoint,
        vocab_size=max_id + args.vocab_buffer + 1,
        embed_dim=args.embed_dim,
        output_dim=args.output_dim,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    pairs, labels = generate_pairs(data[x_key], data[indices_key], args.pairs)
    distances = np.asarray(
        [
            verifier.compare_texts(
                torch.tensor(first, dtype=torch.long),
                torch.tensor(second, dtype=torch.long),
            )["distance"]
            for first, second in pairs
        ]
    )

    thresholds = np.arange(0.10, 2.00, 0.05)
    scores = [accuracy_score(labels, distances < threshold) for threshold in thresholds]
    threshold = float(thresholds[int(np.argmax(scores))])
    predictions = (distances < threshold).astype(int)

    print(f"Split: {args.split}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy: {accuracy_score(labels, predictions):.4f}")
    print(f"Precision: {precision_score(labels, predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(labels, predictions, zero_division=0):.4f}")
    print(f"F1: {f1_score(labels, predictions, zero_division=0):.4f}")
    print("Note: choose the threshold on validation data and report final metrics on test data.")


if __name__ == "__main__":
    main()
