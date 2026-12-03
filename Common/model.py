"""IC-DualGATs: the original DualGATs plus three switchable additions.

    args.causal    (E1)  future edges removed: speaker/discourse adjacency AND the bi-affine exchange restricted
                         to j <= i, so no information from later turns (or from padding) reaches utterance i
    args.ic_mode   (E2-E5, E7)  'none' | 'readout' | 'past' | 'both': the IC module, added to the classifier's
                         first layer through a bias-free projection (u_i = 0 at init -> exactly DualGATs)
    args.highpass  (E6, E7)  high-pass gate in every graph attention layer (beta = 0 at init -> exactly DualGATs)

The original modules are created first and in the original order, so for a given seed the DualGATs part gets the
same initial weights in every row; new modules are created after them.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .paths import TD  # noqa: F401  (sets sys.path)
from model_utils import RGAT, DiffLoss     # T-Dualgats copy of the original (identical apart from optional hooks)
from .layers import HighPassGate, rgat_forward
from .ic import ICModule


class ICDualGATs(nn.Module):

    def __init__(self, args, num_class):
        super().__init__()
        self.args = args
        # ---------------- original DualGATs, same modules in the same order as model.py
        self.fc1 = nn.Linear(args.emb_dim, args.hidden_dim)
        SpkGAT, DisGAT = [], []
        for _ in range(args.gnn_layers):
            SpkGAT.append(RGAT(args, args.hidden_dim, args.hidden_dim, dropout=args.dropout, num_relation=6))
            DisGAT.append(RGAT(args, args.hidden_dim, args.hidden_dim, dropout=args.dropout, num_relation=18))
        self.SpkGAT = nn.ModuleList(SpkGAT)
        self.DisGAT = nn.ModuleList(DisGAT)
        self.affine1 = nn.Parameter(torch.empty(size=(args.hidden_dim, args.hidden_dim)))
        nn.init.xavier_uniform_(self.affine1.data, gain=1.414)
        self.affine2 = nn.Parameter(torch.empty(size=(args.hidden_dim, args.hidden_dim)))
        nn.init.xavier_uniform_(self.affine2.data, gain=1.414)
        self.diff_loss = DiffLoss(args)
        self.beta = 0.3
        in_dim = args.hidden_dim * 2 + args.emb_dim
        layers = [nn.Linear(in_dim, args.hidden_dim), nn.ReLU()]
        for _ in range(args.mlp_layers - 1):
            layers += [nn.Linear(args.hidden_dim, args.hidden_dim), nn.ReLU()]
        layers += [nn.Linear(args.hidden_dim, num_class)]
        self.out_mlp = nn.Sequential(*layers)
        self.drop = nn.Dropout(args.dropout)

        # ---------------- additions (created after the original modules)
        self.causal = bool(getattr(args, 'causal', False))
        self.ic_mode = getattr(args, 'ic_mode', 'none')
        self.ic, self.u_proj = None, None
        if self.ic_mode != 'none':
            self.ic = ICModule(args.hidden_dim, self.ic_mode, key_dim=getattr(args, 'ic_key_dim', 128),
                               out_dim=getattr(args, 'ic_dim', 300), dropout=args.dropout)
            self.u_proj = nn.Linear(getattr(args, 'ic_dim', 300), args.hidden_dim, bias=False)
        self.hp_gates = None
        if getattr(args, 'highpass', False):
            heads = len(self.SpkGAT[0].attentions) + 1
            self.hp_gates = nn.ModuleList([nn.ModuleList([HighPassGate(args.hidden_dim) for _ in range(heads)])
                                           for _ in range(2 * args.gnn_layers)])   # [spk l0, dis l0, spk l1, ...]
        self.last_ic_contrib = 0.0

    def new_parameters(self):
        """Parameters that do not exist in DualGATs (trained with their own learning rate)."""
        mods = [m for m in (self.ic, self.u_proj, self.hp_gates) if m is not None]
        return [p for m in mods for p in m.parameters()]

    def forward(self, utterance_features, semantic_adj, structure_adj):
        N = utterance_features.size(1)
        tri = None
        if self.causal:
            tri = torch.tril(torch.ones(N, N, dtype=torch.bool, device=utterance_features.device)).unsqueeze(0)
            semantic_adj = semantic_adj * tri
            structure_adj = structure_adj * tri
        g = (lambda i: self.hp_gates[i]) if self.hp_gates is not None else (lambda i: None)

        H0 = F.relu(self.fc1(utterance_features))
        H = [H0]
        diff_loss = 0
        for l in range(self.args.gnn_layers):
            src_s, src_d = (H[l], H[l]) if l == 0 else (H[2 * l - 1], H[2 * l])
            H1_semantic = rgat_forward(self.SpkGAT[l], src_s, semantic_adj, g(2 * l))
            H1_structure = rgat_forward(self.DisGAT[l], src_d, structure_adj, g(2 * l + 1))
            diff_loss = diff_loss + self.diff_loss(H1_semantic, H1_structure)
            s1 = torch.bmm(torch.matmul(H1_semantic, self.affine1), torch.transpose(H1_structure, 1, 2))
            s2 = torch.bmm(torch.matmul(H1_structure, self.affine2), torch.transpose(H1_semantic, 1, 2))
            if tri is not None:
                s1, s2 = s1.masked_fill(~tri, -1e9), s2.masked_fill(~tri, -1e9)
            A1, A2 = F.softmax(s1, dim=-1), F.softmax(s2, dim=-1)
            H1_semantic_new = torch.bmm(A1, H1_structure)
            H1_structure_new = torch.bmm(A2, H1_semantic)
            last = l == self.args.gnn_layers - 1
            H.append(H1_semantic_new if last else self.drop(H1_semantic_new))
            H.append(H1_structure_new if last else self.drop(H1_structure_new))

        feats = torch.cat([H[-2], H[-1], utterance_features], dim=2)
        if self.ic is None:
            logits = self.out_mlp(feats)
        else:
            u = self.u_proj(self.ic(H0, H[-2], H[-1], semantic_adj, structure_adj))
            self.last_ic_contrib = u.detach().abs().mean().item()
            logits = self.out_mlp[1:](self.out_mlp[0](feats) + u)
        return logits, self.beta * (diff_loss / self.args.gnn_layers)
