"""Train L3 using the standard PyTorch Transformer encoder."""
import torch
from torch import nn

from train import LABELS, MAX_TOKENS, PAD, main


class PyTorchIntentEncoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.token = nn.Embedding(size, 32, padding_idx=PAD)
        self.position = nn.Embedding(MAX_TOKENS, 32)
        layer = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(32, len(LABELS))

    def forward(self, ids):
        pad = ids.eq(PAD)
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(positions)
        hidden = self.encoder(x, src_key_padding_mask=pad)
        pooled = hidden.masked_fill(pad.unsqueeze(-1), 0).sum(1) / (~pad).sum(1, keepdim=True)
        return self.head(pooled)


if __name__ == "__main__":
    main(PyTorchIntentEncoder, default_out="runs/intent-l3-pytorch", description=__doc__)
