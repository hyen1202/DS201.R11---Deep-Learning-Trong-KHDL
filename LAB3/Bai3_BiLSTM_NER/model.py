import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import PAD


class BiLSTMTagger(nn.Module):
    """Encoder 5 lớp BiLSTM (hidden 256 mỗi chiều) + Linear(512, num_tags) cho từng token."""

    def __init__(self, vocab_size, num_tags=21, emb=300, hidden=256, layers=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.encoder = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True,
                               bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_tags)       # ghép 2 chiều -> 2H = 512

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.emb(ids), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        output, _ = self.encoder(packed)
        output, _ = pad_packed_sequence(output, batch_first=True,
                                        total_length=ids.size(1))
        return self.fc(self.drop(output))               # [B, L, num_tags]


def n_params(module):
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    m = BiLSTMTagger(vocab_size=3000)
    x = torch.randint(2, 3000, (4, 12))
    lengths = torch.tensor([12, 7, 3, 1])
    print("input:", tuple(x.shape))
    print("logits:", tuple(m(x, lengths).shape))
