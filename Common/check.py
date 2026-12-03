"""Correctness checks for the IC-DualGATs code. Run from the repository root:  python T-Dualgats/Common/check.py"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from Common.paths import TD  # noqa: E402,F401
from Common.data import get_loaders  # noqa: E402
from Common.model import ICDualGATs  # noqa: E402
from Common.ic import ICModule  # noqa: E402
import model as td_model  # noqa: E402  T-Dualgats/model.py (verified bit-identical to the original DualGATs)

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + ('  ' + extra if extra else ''))


def A(**kw):
    a = argparse.Namespace(hidden_dim=300, gnn_layers=2, emb_dim=1024, mlp_layers=2, dropout=0.2, dataset_name='IEMOCAP',
                           device=dev, edge_mode='none', causal=False, ic_mode='none', highpass=False, ic_dim=300,
                           ic_key_dim=128, batch_size=16)
    a.__dict__.update(kw)
    return a


def seed(s=100):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed()
_, _, te = get_loaders('IEMOCAP', None, 16, A())
feats, labels, sem, stru, lengths, spk, _, _ = next(iter(te))
feats, sem, stru = feats.to(dev), sem.to(dev), stru.to(dev)
B, N, _ = feats.shape
valid = (labels != -1).to(dev)
print('batch', tuple(feats.shape))

# 1. no additions == original DualGATs (same seed -> same weights; also cross-load to be sure)
seed(); orig = td_model.DualGATs(A(), 6).to(dev).eval()
seed(); mine = ICDualGATs(A(), 6).to(dev).eval()
same_init = all(torch.equal(a, b) for a, b in zip(orig.state_dict().values(), mine.state_dict().values()))
check('same seed -> identical initial weights as the original', same_init)
with torch.no_grad():
    lo, _ = orig(feats, sem, stru); lm, _ = mine(feats, sem, stru)
check('no additions: logits identical to original DualGATs', torch.equal(lo, lm), 'max diff %.1e' % (lo - lm).abs().max().item())

# 2. every addition starts as an exact no-op
for kw in [dict(ic_mode='readout'), dict(ic_mode='past'), dict(ic_mode='both'), dict(highpass=True),
           dict(ic_mode='both', highpass=True)]:
    seed(); m = ICDualGATs(A(**kw), 6).to(dev).eval()
    base_same = all(torch.equal(m.state_dict()[k], v) for k, v in mine.state_dict().items())
    with torch.no_grad():
        l2, _ = m(feats, sem, stru)
    check('init no-op %-32s' % str(kw), base_same and torch.equal(l2, lm), 'max diff %.1e, DualGATs weights unchanged: %s'
          % ((l2 - lm).abs().max().item(), base_same))

# 3. causal (E1): turns >= k cannot influence predictions at turns < k (incl. via the bi-affine exchange and padding)
k = int(lengths.min()) // 2
f2 = feats.clone(); f2[:, k:] += torch.randn_like(f2[:, k:])
for causal in (True, False):
    seed(); m = ICDualGATs(A(causal=causal), 6).to(dev).eval()
    with torch.no_grad():
        a, _ = m(feats, sem, stru); b, _ = m(f2, sem, stru)
    d = (a[:, :k] - b[:, :k]).abs().max().item()
    if causal:
        check('E1 causal: predictions before turn k ignore turns >= k', d < 1e-5, 'diff %.1e' % d)
    else:
        check('control: without causal they do depend on later turns', d > 1e-4, 'diff %.1e' % d)

# 4. IC directions, at module level with a non-zero last layer
L = torch.randn(B, N, 300, device=dev); HS = torch.randn_like(L); HD = torch.randn_like(L)
HS2, HD2 = HS.clone(), HD.clone(); HS2[:, k:] += 1.0; HD2[:, k:] += 1.0      # change turns >= k
for mode in ('past', 'both', 'readout'):
    seed(); ic = ICModule(300, mode).to(dev).eval()
    torch.nn.init.normal_(ic.fuse[-1].weight, std=0.05)
    with torch.no_grad():
        u1 = ic(L, HS, HD, sem, stru); u2 = ic(L, HS2, HD2, sem, stru)
    d = (u1[:, :k] - u2[:, :k]).abs().max().item()
    if mode == 'past':
        check('E3 past-only IC: u before turn k ignores turns >= k', d < 1e-5, 'diff %.1e' % d)
    else:
        check('IC %s: u before turn k uses later turns' % mode, d > 1e-4, 'diff %.1e' % d)

# 5. E5 shuffle: future contexts swapped between dialogues, past contexts untouched
seed(); ic = ICModule(300, 'both').to(dev).eval()
with torch.no_grad():
    c1 = ic.contexts(L, HS, HD, sem, stru)
    ic.shuffle_future = True
    c2 = ic.contexts(L, HS, HD, sem, stru)
past_same = all(torch.equal(c1[x][0], c2[x][0]) for x in c1 if x.endswith('past'))
fut_diff = all(not torch.equal(c1[x][0], c2[x][0]) for x in c1 if x.endswith('fut'))
check('E5 shuffle changes only future contexts', past_same and fut_diff)

# 6. gradients reach the new parameters (zero-initialised parts included)
seed(); m = ICDualGATs(A(ic_mode='both', highpass=True), 6).to(dev).train()
logits, dl = m(feats, sem, stru)
loss = torch.nn.functional.cross_entropy(logits.permute(0, 2, 1), labels.to(dev), ignore_index=-1) + dl
loss.backward()
g_last = m.ic.fuse[-1].weight.grad.abs().sum().item()
g_gate = sum(p.grad.abs().sum().item() for p in m.hp_gates.parameters())
check('gradient reaches IC fusion (zero-init) and high-pass gates', g_last > 0 and g_gate > 0,
      'fusion %.2e, gates %.2e' % (g_last, g_gate))
n_new = sum(p.numel() for p in m.new_parameters()); n_all = sum(p.numel() for p in m.parameters())
print('parameters: DualGATs %d, new (IC + gates) %d' % (n_all - n_new, n_new))

print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
