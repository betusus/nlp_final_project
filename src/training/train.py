import argparse
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from src.losses.triplet_loss import TripletLoss
from src.models.encoder import StyleEncoder
from src.models.siamese import SiameseNetwork


class TripletGenerator:
    def __init__(self, data, split, batch_size, device):
        suffix = "train" if split == "train" else "val"
        self.x_data = data[f"X_{suffix}"]
        self.author_indices = data[f"author_indices_{suffix}"]
        self.batch_size = batch_size
        self.device = device
        self.authors = [
            author
            for author, indices in self.author_indices.items()
            if len(indices) >= 2
        ]
        if len(self.authors) < 2:
            raise ValueError("At least two authors with two texts each are required.")

    def __iter__(self):
        while True:
            anchors, positives, negatives = [], [], []
            for _ in range(self.batch_size):
                target_author = random.choice(self.authors)
                anchor_idx, positive_idx = random.sample(
                    list(self.author_indices[target_author]), 2
                )
                negative_author = random.choice(
                    [author for author in self.authors if author != target_author]
                )
                negative_idx = random.choice(self.author_indices[negative_author])

                anchors.append(self.x_data[anchor_idx])
                positives.append(self.x_data[positive_idx])
                negatives.append(self.x_data[negative_idx])

            yield tuple(
                torch.tensor(np.asarray(values), dtype=torch.long, device=self.device)
                for values in (anchors, positives, negatives)
            )


def load_data(path):
    with path.open("rb") as file:
        data = pickle.load(file)

    required = {
        "X_train",
        "X_val",
        "author_indices_train",
        "author_indices_val",
    }
    missing = required.difference(data)
    if missing:
        raise KeyError(f"Missing dataset keys: {sorted(missing)}")

    max_token_id = max(int(np.max(data["X_train"])), int(np.max(data["X_val"])))
    if min(int(np.min(data["X_train"])), int(np.min(data["X_val"]))) < 0:
        raise ValueError("Token IDs must be non-negative.")
    return data, max_token_id


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Siamese style encoder.")
    parser.add_argument("--data", type=Path, default=Path("data/final_authorship_data.pkl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--vocab-buffer", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, max_token_id = load_data(args.data)
    vocab_size = max_token_id + args.vocab_buffer + 1

    generator = iter(
        TripletGenerator(data, "train", args.batch_size, device)
    )
    encoder = StyleEncoder(vocab_size, args.embed_dim, args.output_dim)
    model = SiameseNetwork(encoder).to(device)
    criterion = TripletLoss(margin=args.margin)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training on {device}; vocabulary size={vocab_size}")

    for epoch in tqdm(range(1, args.epochs + 1), desc="Epochs"):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            anchor, positive, negative = next(generator)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(anchor, positive, negative)
            loss = criterion(*outputs)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        mean_loss = float(np.mean(losses))
        print(f"Epoch {epoch:03d} | loss={mean_loss:.4f}")

        if epoch % args.save_every == 0 or epoch == args.epochs:
            checkpoint_path = args.output_dir / f"encoder_epoch_{epoch:03d}.pth"
            torch.save(
                {
                    "state_dict": encoder.state_dict(),
                    "vocab_size": vocab_size,
                    "embed_dim": args.embed_dim,
                    "output_dim": args.output_dim,
                    "epoch": epoch,
                },
                checkpoint_path,
            )


if __name__ == "__main__":
    main()
