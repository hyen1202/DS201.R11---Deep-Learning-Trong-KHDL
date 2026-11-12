import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import PAD, PAD_TAG


class CRF(nn.Module):
    """Linear-chain CRF: score(y) = start[y1] + Σ emit[t, yt] + Σ trans[y(t-1), yt] + end[yL]."""

    def __init__(self, num_tags):
        super().__init__()
        self.start = nn.Parameter(torch.empty(num_tags).uniform_(-0.1, 0.1))
        self.end = nn.Parameter(torch.empty(num_tags).uniform_(-0.1, 0.1))
        self.trans = nn.Parameter(torch.empty(num_tags, num_tags).uniform_(-0.1, 0.1))

    def _gold_score(self, em, tags, mask):
        B, L, _ = em.shape
        ar = torch.arange(B, device=em.device)
        score = self.start[tags[:, 0]] + em[ar, 0, tags[:, 0]]
        for t in range(1, L):
            step = self.trans[tags[:, t - 1], tags[:, t]] + em[ar, t, tags[:, t]]
            score = score + step * mask[:, t]
        last = tags.gather(1, (mask.sum(1).long() - 1).unsqueeze(1)).squeeze(1)
        return score + self.end[last]

    def _log_partition(self, em, mask):
        """Forward algorithm: log Σ_y exp(score(y))."""
        alpha = self.start + em[:, 0]                                    # [B, T]
        for t in range(1, em.size(1)):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.trans + em[:, t].unsqueeze(1), 1)
            alpha = torch.where(mask[:, t].unsqueeze(1).bool(), nxt, alpha)
        return torch.logsumexp(alpha + self.end, dim=1)

    def nll(self, em, tags, mask):
        """-log p(y|x) của từng câu; mask = 1 ở token thật."""
        mask = mask.to(em.dtype)
        return self._log_partition(em, mask) - self._gold_score(em, tags, mask)

    @torch.no_grad()
    def decode(self, em, lengths):
        """Viterbi; trả list chuỗi id nhãn đúng độ dài thật."""
        B, L, _ = em.shape
        mask = torch.arange(L, device=em.device)[None] < lengths.to(em.device)[:, None]
        score, history = self.start + em[:, 0], []
        for t in range(1, L):
            best, idx = (score.unsqueeze(2) + self.trans + em[:, t].unsqueeze(1)).max(1)
            score = torch.where(mask[:, t].unsqueeze(1), best, score)
            history.append(idx)
        score = score + self.end
        paths = []
        for b in range(B):
            tag = int(score[b].argmax())
            path = [tag]
            for t in range(int(lengths[b]) - 1, 0, -1):
                tag = int(history[t - 1][b, tag])
                path.append(tag)
            paths.append(path[::-1])
        return paths


class BiLSTMCRF(nn.Module):
    """Encoder giống Bài 3 (5 lớp BiLSTM, 256/chiều, Linear(512, 21)) + CRF."""

    def __init__(self, vocab_size, num_tags=21, emb=300, hidden=256, layers=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.encoder = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True,
                               bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_tags)
        self.crf = CRF(num_tags)

    def forward(self, ids, lengths):
        """Emission scores [B, L, num_tags]."""
        packed = pack_padded_sequence(self.emb(ids), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        output, _ = self.encoder(packed)
        output, _ = pad_packed_sequence(output, batch_first=True,
                                        total_length=ids.size(1))
        return self.fc(self.drop(output))

    def loss(self, ids, lengths, tags):
        """NLL của CRF, chia cho số token thật (cùng thang đo với CE theo token ở Bài 3)."""
        mask = tags != PAD_TAG
        nll = self.crf.nll(self(ids, lengths), tags.masked_fill(~mask, 0), mask)
        return nll.sum() / mask.sum()

    def decode(self, ids, lengths):
        return self.crf.decode(self(ids, lengths), lengths)


def n_params(module):
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    m = BiLSTMCRF(vocab_size=3000)
    x = torch.randint(2, 3000, (4, 12))
    lengths = torch.tensor([12, 7, 3, 1])
    print("input:", tuple(x.shape))
    print("emissions:", tuple(m(x, lengths).shape))
    print("độ dài chuỗi Viterbi:", [len(p) for p in m.decode(x, lengths)])
