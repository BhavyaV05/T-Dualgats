"""Incongruity-contrast (IC) module.

For each utterance i, each graph g in {speaker, discourse} and each direction d in {past (j < i), future (j > i)}:
    c_i^{g,d} = sum_{j in N_g^d(i)} softmax_j( (Wq l_i)^T (Wk h_j^g) / sqrt(k) ) Wv h_j^g
    l_i       = literal encoding (DualGATs' H0, before any graph layer)
    h_j^g     = DualGATs' final output of graph g
Features per context:
    contrast modes ('past', 'both'): [ l_i - c ; l_i * c ; empty ]
    'readout' mode (row E2 control) : [ c ; empty ]                      (same context, no comparison with l_i)
The fused vector u_i = MLP(concat of all contexts); the MLP's last layer starts at zero, so u_i = 0 at init.

modes: 'readout' (E2), 'past' (E3: past contexts only), 'both' (E4).
shuffle_future (E5, evaluation only): every dialogue in the batch receives the future contexts of another dialogue
(a cyclic shift of the batch), at the same utterance positions.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GRAPHS = ('spk', 'dis')


class ICModule(nn.Module):
    def __init__(self, dim, mode='both', key_dim=128, out_dim=300, dropout=0.2):
        super().__init__()
        assert mode in ('readout', 'past', 'both')
        self.mode = mode
        self.dirs = ('past',) if mode == 'past' else ('past', 'fut')
        self.keys = ['%s_%s' % (g, d) for g in GRAPHS for d in self.dirs]
        self.key_dim = key_dim
        self.q = nn.ModuleDict({k: nn.Linear(dim, key_dim) for k in self.keys})
        self.k = nn.ModuleDict({k: nn.Linear(dim, key_dim) for k in self.keys})
        self.v = nn.ModuleDict({k: nn.Linear(dim, dim) for k in self.keys})
        per = (2 * dim + 1) if mode != 'readout' else (dim + 1)
        last = nn.Linear(out_dim, out_dim)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.fuse = nn.Sequential(nn.Linear(per * len(self.keys), out_dim), nn.ReLU(), nn.Dropout(dropout), last)
        self.shuffle_future = False

    def contexts(self, L, HS, HD, sem_adj, dis_adj):
        """Returns {key: (c (B,N,D), empty (B,N,1))}."""
        B, N, _ = L.shape
        t = torch.arange(N, device=L.device)
        before = (t.unsqueeze(0) < t.unsqueeze(1)).unsqueeze(0)      # [i, j] = j < i
        after = (t.unsqueeze(0) > t.unsqueeze(1)).unsqueeze(0)       # [i, j] = j > i
        out = {}
        for g in GRAPHS:
            H, adj = (HS, sem_adj) if g == 'spk' else (HD, dis_adj)
            for d in self.dirs:
                key = '%s_%s' % (g, d)
                allow = (adj > 0) & (before if d == 'past' else after)
                s = torch.bmm(self.q[key](L), self.k[key](H).transpose(1, 2)) / math.sqrt(self.key_dim)
                a = F.softmax(s.masked_fill(~allow, -1e9), dim=-1) * allow   # rows with no neighbour -> all 0
                c = torch.bmm(a, self.v[key](H))
                empty = (allow.sum(-1, keepdim=True) == 0).to(L.dtype)
                if d == 'fut' and self.shuffle_future and B > 1:
                    perm = torch.roll(torch.arange(B, device=L.device), 1)   # no dialogue keeps its own future
                    c, empty = c[perm], empty[perm]
                out[key] = (c, empty)
        return out

    def forward(self, L, HS, HD, sem_adj, dis_adj):
        feats = []
        for key, (c, empty) in self.contexts(L, HS, HD, sem_adj, dis_adj).items():
            feats.append(torch.cat([c, empty], -1) if self.mode == 'readout'
                         else torch.cat([L - c, L * c, empty], -1))
        return self.fuse(torch.cat(feats, -1))
