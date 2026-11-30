"""Train a minimal account-device-card GNN for connected fraud rings.

Install `.[graph]` first. Heterogeneous identity data is projected into a
homogeneous graph for a small GraphSAGE baseline. Its node probabilities can be
joined back to account IDs and blended by the scoring service.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/transactions.csv"))
    args = parser.parse_args()
    try:
        import torch
        from torch_geometric.data import Data
        from torch_geometric.nn import SAGEConv
    except ImportError as exc:
        raise SystemExit("Install graph dependencies first: pip install -e '.[graph]'") from exc

    df = pd.read_csv(args.data)
    nodes = pd.Index(pd.concat([df.account_id, df.device_id, df.card_id]).unique())
    index = {node: i for i, node in enumerate(nodes)}
    pairs = []
    for row in df[["account_id", "device_id", "card_id"]].itertuples(index=False):
        pairs.extend([(index[row.account_id], index[row.device_id]), (index[row.account_id], index[row.card_id])])
    edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    labels = df.groupby("account_id").is_fraud.max().reindex(nodes, fill_value=0).astype("float32")
    x = torch.ones((len(nodes), 1))
    data = Data(x=x, edge_index=edge_index, y=torch.tensor(labels.values))

    class RingGNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.one = SAGEConv(1, 16)
            self.two = SAGEConv(16, 1)
        def forward(self, graph):
            return self.two(torch.relu(self.one(graph.x, graph.edge_index)), graph.edge_index).squeeze()

    model = RingGNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    weight = torch.tensor([(labels == 0).sum() / max((labels == 1).sum(), 1)])
    for _ in range(75):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(data), data.y, pos_weight=weight)
        loss.backward(); optimizer.step()
    print(f"GNN training complete; final loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
