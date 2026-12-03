"""Shared runner for the experiment folders. Each E*/run.py calls main(ROW, __file__).

    python T-Dualgats/E4/run.py --dataset MUSTARD            # all folds x seeds 100 101 102
    python T-Dualgats/E4/run.py --dataset IEMOCAP --seeds 100
    python T-Dualgats/E4/run.py --dataset MELD --smoke       # 2 epochs, written to E4/smoke/

Protocol (as in the proposal): early stopping on validation weighted F1 (patience 12, max 60 epochs); the model of the
best validation epoch is scored on test once; test is never used for selection. Results land in
<experiment>/results/<DATASET>/<tag>_<DATASET>_fold<f>_seed<s>.json, including every test prediction so subsets and
bootstrap tests can be computed later (Common/summarize.py). Already finished runs are skipped (resumable).
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .paths import TD  # noqa: F401
from .data import DATASETS, get_loaders, n_folds
from .model import ICDualGATs
from .metrics import compute_metrics

try:
    from transformers import AdamW as _HFAdamW   # the optimiser of the original code
except ImportError:
    _HFAdamW = None


def make_optimizer(groups):
    if _HFAdamW is not None:
        try:
            return _HFAdamW(groups, no_deprecation_warning=True)
        except TypeError:
            return _HFAdamW(groups)
    return torch.optim.AdamW(groups, weight_decay=0.0, eps=1e-6)   # transformers.AdamW defaults


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True


def build_args(dataset, row, cli):
    hp = DATASETS[dataset]['hp']
    a = argparse.Namespace(hidden_dim=300, emb_dim=1024, mlp_layers=2, max_grad_norm=5.0,
                           lr=hp['lr'], dropout=hp['dropout'], batch_size=hp['batch_size'], gnn_layers=hp['gnn_layers'],
                           dataset_name=dataset, causal=False, ic_mode='none', highpass=False,
                           ic_dim=300, ic_key_dim=128, ic_lr=cli.ic_lr, epochs=cli.epochs, patience=cli.patience)
    for k, v in row.items():
        setattr(a, k, v)
    return a


def run_epoch(model, loader, device, args, optimizer=None, collect=False):
    train = optimizer is not None
    model.train() if train else model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    losses, ys, ps, preds = [], [], [], []
    ic_c = []
    for feats, label, sem, stru, lengths, speakers, utts, ids in loader:
        feats, label, sem, stru = feats.to(device), label.to(device), sem.to(device), stru.to(device)
        with torch.set_grad_enabled(train):
            logits, diff = model(feats, sem, stru)
            loss = loss_fn(logits.permute(0, 2, 1), label) + diff
        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
        losses.append(loss.item())
        ic_c.append(model.last_ic_contrib)
        keep = label != -1
        ys.append(label[keep].cpu().numpy())
        pr = logits.argmax(-1)
        ps.append(pr[keep].cpu().numpy())
        if collect:
            lab, prc = label.cpu().numpy(), pr.cpu().numpy()
            for b, did in enumerate(ids):
                for i in range(int(lengths[b])):
                    if lab[b, i] != -1:
                        preds.append([did if isinstance(did, str) else int(did), i, int(lab[b, i]), int(prc[b, i])])
    y, p = np.concatenate(ys), np.concatenate(ps)
    pos = 1 if args.dataset_name == 'MUSTARD' else None
    m = compute_metrics(y, p, pos)
    m['loss'] = float(np.mean(losses))
    m['ic_contrib'] = float(np.mean(ic_c))
    return m, preds


def run_one(dataset, fold, seed, args, ckpt_path=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.device = device
    seed_everything(seed)
    tr, va, te = get_loaders(dataset, fold, args.batch_size, args)
    model = ICDualGATs(args, DATASETS[dataset]['n_classes']).to(device)
    seed_everything(seed)                      # new modules consume RNG: same batching/dropout in every row
    new = {id(p) for p in model.new_parameters()}
    groups = [{'params': [p for p in model.parameters() if id(p) not in new], 'lr': args.lr}]
    if new:
        groups.append({'params': model.new_parameters(), 'lr': args.ic_lr})
    opt = make_optimizer(groups)

    best_v, best_state, best_epoch, bad, hist = -1.0, None, 0, 0, []
    for e in range(args.epochs):
        t0 = time.time()
        trm, _ = run_epoch(model, tr, device, args, opt)
        vam, _ = run_epoch(model, va, device, args)
        hist.append({'epoch': e + 1, 'train_loss': trm['loss'], 'train_wf1': trm['wf1'], 'valid_loss': vam['loss'],
                     'valid_wf1': vam['wf1'], 'ic_contrib': trm['ic_contrib'], 'sec': round(time.time() - t0, 1)})
        if vam['wf1'] > best_v:                # strict: the first epoch wins ties
            best_v, best_epoch, bad = vam['wf1'], e + 1, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_valid = vam
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                break
    model.load_state_dict(best_state)
    tem, preds = run_epoch(model, te, device, args, collect=True)
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({'state': best_state, 'args': {k: v for k, v in vars(args).items() if k != 'device'}}, ckpt_path)
    return {'best': {'epoch': best_epoch, 'valid': best_valid, 'test': tem}, 'epochs_run': len(hist),
            'history': hist, 'predictions': preds}


def main(row, run_file):
    exp_dir = os.path.dirname(os.path.abspath(run_file))
    ap = argparse.ArgumentParser(description='Experiment %s' % row['tag'])
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[100, 101, 102])
    ap.add_argument('--folds', type=int, nargs='+', default=None, help='default: all folds (MUStARD has 5)')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--ic_lr', type=float, default=1e-3, help='learning rate of the new (non-DualGATs) parameters')
    ap.add_argument('--smoke', action='store_true', help='2 epochs, results in <exp>/smoke/')
    cli = ap.parse_args()
    if cli.smoke:
        cli.epochs, cli.patience = 2, 0
    ds = cli.dataset
    folds = cli.folds if cli.folds is not None else list(range(n_folds(ds)))
    out_dir = os.path.join(exp_dir, 'smoke' if cli.smoke else 'results', ds)
    os.makedirs(out_dir, exist_ok=True)
    for seed in cli.seeds:
        for fold in folds:
            out = os.path.join(out_dir, '%s_%s_fold%d_seed%d.json' % (row['tag'], ds, fold, seed))
            if os.path.exists(out):
                print('skip (done):', os.path.basename(out)); continue
            args = build_args(ds, row, cli)
            ckpt = os.path.join(exp_dir, 'ckpt', ds, 'fold%d_seed%d.pt' % (fold, seed)) \
                if row.get('save_ckpt') and not cli.smoke else None
            t0 = time.time()
            r = run_one(ds, fold, seed, args, ckpt)
            r['config'] = {k: v for k, v in vars(args).items() if k != 'device'}
            r['config'].update({'tag': row['tag'], 'seed': seed, 'fold': fold})
            json.dump(r, open(out, 'w'))
            b = r['best']
            extra = ' sarc-F1 %.2f' % b['test']['pos_f1'] if 'pos_f1' in b['test'] else ''
            print('%s %s fold %d seed %d | best epoch %d | valid wF1 %.2f | TEST wF1 %.2f%s | %d epochs %.0fs | ic %.4f'
                  % (row['tag'], ds, fold, seed, b['epoch'], b['valid']['wf1'], b['test']['wf1'], extra,
                     r['epochs_run'], time.time() - t0, r['history'][-1]['ic_contrib']), flush=True)
