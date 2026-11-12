import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from data import PAD


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb=300, hidden=256, layers=5, dropout=0.3,
                 num_classes=3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, ids, lengths):
        # packing với độ dài thật -> LSTM không cập nhật trạng thái ở bước đệm
        packed = pack_padded_sequence(self.emb(ids), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        return self.fc(self.drop(h_n[-1]))      # logits, không softmax


def n_params(module):
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    m = LSTMClassifier(vocab_size=2000)
    x = torch.randint(2, 2000, (4, 12))
    lengths = torch.tensor([12, 7, 3, 1])
    print("input:", tuple(x.shape))
    print("logits:", tuple(m(x, lengths).shape))
