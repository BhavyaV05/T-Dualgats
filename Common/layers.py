"""Forward passes of the original GraphAttentionLayer / RGAT, with an optional high-pass gate (row E6).

The original modules (T-Dualgats/model_utils.py, same as the repo's) are used for their PARAMETERS; only the forward
is re-expressed here so a gate can be inserted. With gate=None the computation is the original one, op for op
(checked against the original model in Common/check.py: identical logits).

High-pass gate (after FAGCN, Bo et al. AAAI 2021): softmax attention only averages neighbours (a low-pass filter).
    h_agg  = sum_j alpha_ij W h_j
    beta_i = tanh(w^T [W h_i ; h_agg])                 in (-1, 1), w and its bias start at 0 -> beta = 0
    h_i'   = h_agg + beta_i (W h_i - h_agg)
beta > 0 keeps more of the node's own signal (moves away from the neighbour average), beta < 0 smooths harder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HighPassGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Linear(2 * dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, wh, h_agg):
        return torch.tanh(self.lin(torch.cat([wh, h_agg], dim=-1)))


def gat_forward(layer, h, adj, gate=None):
    """GraphAttentionLayer.forward (relation-aware, as used by DualGATs) + optional high-pass gate."""
    Wh = torch.matmul(h, layer.W)
    a_input = layer._prepare_attentional_mechanism_input(Wh)
    if layer.relation:
        relation_one_hot = layer.relation_embedding(adj.long())
        a_input = torch.cat([a_input, relation_one_hot], dim=-1)
    e = layer.leakyrelu(torch.matmul(a_input, layer.a).squeeze(3))
    zero_vec = -9e15 * torch.ones_like(e)
    attention = torch.where(adj > 0, e, zero_vec)
    attention = F.softmax(attention, dim=2)
    attention = F.dropout(attention, layer.dropout, training=layer.training)
    h_prime = torch.matmul(attention, Wh)
    if gate is not None:
        h_prime = h_prime + gate(Wh, h_prime) * (Wh - h_prime)
    h_prime = layer.layer_norm(h_prime)
    return F.gelu(h_prime) if layer.concat else h_prime


def rgat_forward(rgat, x, adj, gates=None):
    """RGAT.forward; gates = None or a list with one gate per head + one for the output attention."""
    residual = x
    x = F.dropout(x, rgat.dropout, training=rgat.training)
    x = torch.cat([gat_forward(att, x, adj, gates[i] if gates is not None else None)
                   for i, att in enumerate(rgat.attentions)], dim=-1)
    x = F.dropout(x, rgat.dropout, training=rgat.training)
    x = F.gelu(gat_forward(rgat.out_att, x, adj, gates[-1] if gates is not None else None))
    x = rgat.fc(x)
    x = x + residual
    return rgat.layer_norm(x)
