"""Train the generator (offline teacher or online model): see upbeat/model.py and recipes/embody.sh.
usage: python train/train_model.py --data_dir <dir> --out_dir <dir> [options of upbeat.model.main]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from upbeat.model import main

if __name__ == "__main__":
    main()
