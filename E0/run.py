"""E0: DualGATs baseline (reference).

Run from the repository root, e.g.:
    python T-Dualgats/E0/run.py --dataset MUSTARD
    python T-Dualgats/E0/run.py --dataset IEMOCAP --seeds 100 101 102
Results: T-Dualgats/E0/results/<DATASET>/   (see Common/train.py for options)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Common.train import main  # noqa: E402

ROW = dict(tag='E0')

if __name__ == '__main__':
    main(ROW, __file__)
