"""Results table for one dataset across rows E0-E7.   python T-Dualgats/Common/summarize.py --dataset MUSTARD

Per row: test scores (mean +/- std over seeds; for MUStARD each seed's score is the cross-validated score over all
5 test folds), the paired difference to E0 per seed, and a one-sided paired bootstrap over test dialogues
(p = share of resamples in which the row is not better than E0). For IEMOCAP and MELD the same is reported on the
subsets fixed in Subsets/ (emotion shift, future-dependent). Writes T-Dualgats/results_summary_<DATASET>.md.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from Common.metrics import compute_metrics  # noqa: E402
from Common.paths import TD, SUBSETS_DIR  # noqa: E402

ROWS = ['E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7']
DESC = {'E0': 'DualGATs', 'E1': 'future edges removed', 'E2': '+ readout, no contrast', 'E3': '+ IC past only',
        'E4': '+ IC past and future', 'E5': 'E4, future shuffled', 'E6': '+ high-pass attention', 'E7': 'E4 + E6'}


def load(ds):
    """{row: {seed: [(dialogue, pos, gold, pred), ...] pooled over folds}}"""
    out = {}
    for r in ROWS:
        per_seed = defaultdict(list)
        for f in glob.glob(os.path.join(TD, r, 'results', ds, '*.json')):
            j = json.load(open(f))
            per_seed[j['config']['seed']] += [tuple(p) for p in j['predictions']]
        if per_seed:
            out[r] = dict(per_seed)
    return out


def score(preds, metric, keep=None, pos=None):
    if keep is not None:
        preds = [p for p in preds if (p[0], p[1]) in keep]
    if not preds:
        return float('nan')
    y = np.array([p[2] for p in preds]); q = np.array([p[3] for p in preds])
    return compute_metrics(y, q, pos)[metric]


def bootstrap_p(row, base, metric, keep, pos, n=1000, seed=0):
    """One-sided paired bootstrap over dialogues: share of resamples where mean-over-seeds(row - E0) <= 0."""
    seeds = sorted(set(row) & set(base))
    if not seeds:
        return float('nan')
    by_d = lambda preds: _group(preds, keep)
    R = {s: by_d(row[s]) for s in seeds}; Bs = {s: by_d(base[s]) for s in seeds}
    dialogues = sorted(set().union(*[set(R[s]) for s in seeds]), key=str)
    rng = np.random.RandomState(seed)
    worse = 0
    for _ in range(n):
        pick = [dialogues[i] for i in rng.randint(0, len(dialogues), len(dialogues))]
        diffs = []
        for s in seeds:
            pr = [p for d in pick for p in R[s].get(d, [])]
            pb = [p for d in pick for p in Bs[s].get(d, [])]
            diffs.append(score(pr, metric, None, pos) - score(pb, metric, None, pos))
        worse += np.mean(diffs) <= 0
    return worse / n


def _group(preds, keep):
    g = defaultdict(list)
    for p in preds:
        if keep is None or (p[0], p[1]) in keep:
            g[p[0]].append(p)
    return g


def fmt(xs):
    xs = [x for x in xs if x == x]
    if not xs:
        return '-'
    return '%.2f +/- %.2f' % (np.mean(xs), np.std(xs, ddof=1)) if len(xs) > 1 else '%.2f' % xs[0]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['IEMOCAP', 'MELD', 'MUSTARD'])
    ap.add_argument('--boot', type=int, default=1000)
    ds = ap.parse_args().dataset
    n_boot = ap.parse_args().boot
    res = load(ds)
    if 'E0' not in res:
        sys.exit('no E0 results for %s yet' % ds)
    pos = 1 if ds == 'MUSTARD' else None
    evals = [('all', 'wf1', None)]
    if ds == 'MUSTARD':
        evals.append(('all', 'pos_f1', None))
    else:
        sub = json.load(open(os.path.join(SUBSETS_DIR, 'subsets_%s.json' % ds)))
        for name in ('future_dep', 'shift'):
            evals.append((name, 'wf1', {(d if isinstance(d, str) else int(d), i) for d, i in sub[name]}))

    lines = ['# %s results' % ds, '',
             'Test scores at the best validation epoch. Mean +/- std over seeds; d = paired difference to E0 per seed; '
             'p = one-sided paired bootstrap over test dialogues (%d resamples).' % n_boot, '']
    for subset, metric, keep in evals:
        label = '%s on %s' % ({'wf1': 'weighted F1', 'pos_f1': 'sarcastic-class F1'}[metric],
                              'all test utterances' if subset == 'all' else 'the %s subset (%d utterances)' % (subset, len(keep)))
        lines += ['## ' + label, '', '| Row | Model | Seeds | Score | d vs E0 | p |', '|---|---|---|---|---|---|']
        base = res['E0']
        for r in ROWS:
            if r not in res:
                continue
            seeds = sorted(res[r])
            sc = [score(res[r][s], metric, keep, pos) for s in seeds]
            if r == 'E0':
                d, p = '-', '-'
            else:
                common = [s for s in seeds if s in base]
                d = fmt([score(res[r][s], metric, keep, pos) - score(base[s], metric, keep, pos) for s in common])
                p = '%.3f' % bootstrap_p(res[r], base, metric, keep, pos, n=n_boot)
            lines.append('| %s | %s | %s | %s | %s | %s |' % (r, DESC[r], len(seeds), fmt(sc), d, p))
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    open(os.path.join(TD, 'results_summary_%s.md' % ds), 'w').write(text + '\n')
