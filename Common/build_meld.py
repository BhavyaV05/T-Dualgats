"""Build T-Dualgats/data/MELD_Features.pkl from the COSMIC MELD features, with discourse graphs from the SAME
trained parser that produced data/IEMOCAP_Features.pkl (checkpoints/discourse_parser/best.pt).

    python T-Dualgats/Common/build_meld.py        (run from the repository root)

COSMIC MELD layout (checked): 0 speakers (one-hot), 1 emotion (7 classes), 2 sentiment, 3-6 RoBERTa features 1-4,
7 sentences, 8 train ids, 9 test ids, 10 valid ids. discourse_parser/infer.py reads MELD with IEMOCAP's positions
(it would take the sentiment labels as features), so it is not used here. Feature set 1 (index 3) matches the
default roberta_index=0 used for IEMOCAP.
"""
import os
import pickle
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Common.paths import ROOT, DATA_DIR  # noqa: E402

sys.path.insert(0, ROOT)
from discourse_parser.infer import build_edus, resolve_speaker_ids  # noqa: E402
from discourse_parser.model import DiscourseParser  # noqa: E402

SRC = os.path.join(ROOT, 'erc-training', 'meld', 'meld_features_roberta.pkl')
CKPT = os.path.join(ROOT, 'checkpoints', 'discourse_parser', 'best.pt')
OUT = os.path.join(DATA_DIR, 'MELD_Features.pkl')

if __name__ == '__main__':
    raw = pickle.load(open(SRC, 'rb'), encoding='latin1')
    speakers, labels, feats, sentences = raw[0], raw[1], raw[3], raw[7]
    train, test, valid = raw[8], raw[9], raw[10]
    assert max(max(v) for v in labels.values()) == 6 and len(next(iter(feats.values()))[0]) == 1024

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    parser = DiscourseParser(ck['vocab'], **ck['config']).to(dev)
    parser.load_state_dict(ck['state_dict'])
    parser.eval()

    links, relations = {}, {}
    ids = list(speakers)
    with torch.no_grad():
        for n, vid in enumerate(ids):
            spk = resolve_speaker_ids('MELD', speakers[vid])
            if len(spk) == 1:                          # one-utterance dialogue: nothing to parse
                edges = []
            else:
                edges, *_ = parser({'edus': build_edus(sentences[vid], spk), 'relations': []}, dev, teacher_forcing=False)
            links[vid] = [(i, j) for (i, j, r) in edges]
            relations[vid] = [r for (i, j, r) in edges]
            if (n + 1) % 300 == 0:
                print('parsed %d/%d' % (n + 1, len(ids)), flush=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    # speakers stay one-hot: the original MyDataset converts them for 'MELD'
    with open(OUT, 'wb') as f:
        pickle.dump((speakers, labels, feats, links, relations, sentences, train, test, valid), f)
    print('wrote %s: %d dialogues (train %d, valid %d, test %d), %.1f links per dialogue'
          % (OUT, len(ids), len(train), len(valid), len(test), sum(map(len, links.values())) / len(ids)))
