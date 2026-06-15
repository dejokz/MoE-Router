"""Train a tiny Mixture-of-Experts router to classify token parity.

The task is intentionally small: tokens are integers in the range 0-9 and the
router has two possible experts. Expert 0 represents even-number tokens and
expert 1 represents odd-number tokens. The model is not given a parity rule; it
learns the dispatch mapping from supervised examples.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for training the router."""

    epochs: int = 250
    batch_size: int = 20
    learning_rate: float = 0.05
    embedding_dim: int = 8
    seed: int = 7


class MoERouter(nn.Module):
    """A learned router that assigns integer tokens to expert logits.

    The router uses an embedding table followed by a linear projection to two
    routing logits. Dispatch decisions are made with ``argmax`` over those
    learned logits, not by checking the token value directly.
    """

    def __init__(self, vocab_size: int = 10, embedding_dim: int = 8, num_experts: int = 2) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gate = nn.Linear(embedding_dim, num_experts)

    def forward(self, tokens: Tensor) -> Tensor:
        """Return unnormalized expert logits for each input token."""
        return self.gate(self.embedding(tokens))

    @torch.no_grad()
    def dispatch(self, tokens: Tensor) -> Tensor:
        """Return the learned expert index with the highest routing logit."""
        return self(tokens).argmax(dim=-1)


def build_training_data(repeats: int = 100) -> TensorDataset:
    """Build a balanced supervised dataset for tokens 0-9.

    Labels are prepared outside the model so the network must learn the mapping
    through gradient descent. The model itself never applies a hand-written
    parity test during routing.
    """
    tokens = torch.arange(10, dtype=torch.long).repeat(repeats)
    labels = (tokens % 2).long()
    return TensorDataset(tokens, labels)


def train_router(config: TrainingConfig) -> Tuple[MoERouter, float]:
    """Train the router and return the model plus final full-dataset accuracy."""
    torch.manual_seed(config.seed)

    dataset = build_training_data()
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    model = MoERouter(embedding_dim=config.embedding_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(config.epochs):
        for tokens, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tokens), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    all_tokens, all_labels = dataset.tensors
    predictions = model.dispatch(all_tokens)
    accuracy = (predictions == all_labels).float().mean().item()
    return model, accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a learned MoE router for even/odd token dispatch.")
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size)
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate)
    parser.add_argument("--embedding-dim", type=int, default=TrainingConfig.embedding_dim)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        embedding_dim=args.embedding_dim,
        seed=args.seed,
    )
    model, accuracy = train_router(config)

    tokens = torch.arange(10, dtype=torch.long)
    assignments = model.dispatch(tokens).tolist()
    print(f"Final accuracy: {accuracy:.1%}")
    print("Learned dispatch table:")
    for token, expert in zip(tokens.tolist(), assignments):
        expert_name = "even" if expert == 0 else "odd"
        print(f"  token {token} -> expert {expert} ({expert_name})")


if __name__ == "__main__":
    main()
