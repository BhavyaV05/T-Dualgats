"""Datasets and loaders for IEMOCAP, MELD and MUStARD, all in the original DualGATs pickle format.

All three reuse the original MyDataset (padding, speaker graph, discourse graph, collate) unchanged;
only the pickle path and, for MUStARD, the cross-validation fold differ.
"""
import json
import os

from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler

from .paths import ROOT, TD, DATA_DIR
from dataset import MyDataset, read_pickle   # original repo

# hyper-parameters: the DualGATs README values (MUStARD uses IEMOCAP's, as in the baseline run)
DATASETS = {
    'IEMOCAP': dict(pkl=os.path.join(ROOT, 'data', 'IEMOCAP_Features.pkl'), n_classes=6, folds=None,
                    hp=dict(lr=1e-4, dropout=0.2, batch_size=16, gnn_layers=2), stock_name='IEMOCAP'),
    'MELD': dict(pkl=os.path.join(DATA_DIR, 'MELD_Features.pkl'), n_classes=7, folds=None,
                 hp=dict(lr=1e-4, dropout=0.3, batch_size=32, gnn_layers=2), stock_name='MELD'),
    'MUSTARD': dict(pkl=os.path.join(TD, 'sarcasm', 'data', 'MUStARD_Features.pkl'), n_classes=2,
                    folds=os.path.join(TD, 'sarcasm', 'data', 'folds.json'),
                    hp=dict(lr=1e-4, dropout=0.2, batch_size=16, gnn_layers=2), stock_name='MUSTARD'),
}


class ERCData(MyDataset):
    """MyDataset reading an explicit pickle path (and a CV fold for MUStARD)."""

    def __init__(self, dataset, split, fold=None, args=None):
        cfg = DATASETS[dataset]
        self.args = args
        # 'MELD' makes MyDataset.read convert one-hot speakers; other names pass int speakers through
        self.dataset_name = cfg['stock_name']
        (self.videoSpeakers, self.videoLabels, self.utterance_feature, self.links, self.relations,
         self.videoSentence, self.trainVid, self.testVid, self.validVid) = read_pickle(cfg['pkl'])
        if cfg['folds'] is not None:
            f = json.load(open(cfg['folds']))[fold]
            self.trainVid, self.validVid, self.testVid = f['train'], f['valid'], f['test']
        self.data = self.read(split)
        self.len = len(self.data)


def n_folds(dataset):
    cfg = DATASETS[dataset]
    return len(json.load(open(cfg['folds']))) if cfg['folds'] else 1


def get_loaders(dataset, fold, batch_size, args):
    """Same sampling as the original get_data_loaders: random order for train and valid, fixed for test."""
    sets = {s: ERCData(dataset, s, fold, args) for s in ('train', 'dev', 'test')}
    for s, d in sets.items():
        # a batch holding one dialogue makes DiffLoss divide by zero
        assert len(d) % batch_size != 1, '%s %s: %d dialogues %% batch %d == 1' % (dataset, s, len(d), batch_size)
    mk = lambda d, shuffle: DataLoader(d, batch_size=batch_size, collate_fn=d.collate_fn, num_workers=0,
                                       sampler=SubsetRandomSampler(list(range(len(d)))) if shuffle else None)
    return mk(sets['train'], True), mk(sets['dev'], True), mk(sets['test'], False)
