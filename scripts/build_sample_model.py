import json
import random
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from src.features import Featurizer
from src.model import FastText, collate


def main():
    random.seed(42)
    torch.manual_seed(42)

    frame = pd.read_csv("data/sample_tickets.csv")
    texts = frame["text"].tolist()
    labels = sorted(frame["label"].unique())
    label_to_id = {label: index for index, label in enumerate(labels)}
    targets = torch.tensor(
        [label_to_id[label] for label in frame["label"]],
        dtype=torch.long,
    )

    featurizer = Featurizer.fit(
        texts,
        ngrams=2,
        min_count=2,
        buckets=200_000,
    )
    input_batches = [
        featurizer.transform_one(text)
        for text in texts
    ]

    model = FastText(
        num_embeddings=featurizer.num_embeddings,
        dim=50,
        num_classes=len(labels),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    batch_size = 32
    for _ in range(10):
        indices = list(range(len(input_batches)))
        random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            batch_x = [input_batches[index] for index in batch_indices]
            batch_y = targets[batch_indices]

            ids, offsets = collate(batch_x)
            optimizer.zero_grad()
            logits = model(ids, offsets)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")
    featurizer.save(model_dir / "featurizer.json")

    config = {
        "labels": labels,
        "dim": 50,
        "num_embeddings": featurizer.num_embeddings,
        "mlflow_run_id": "sample-model-v1",
        "data_source": "sample_tickets",
    }
    (model_dir / "config.json").write_text(
        json.dumps(config, indent=2),
    )


if __name__ == "__main__":
    main()
