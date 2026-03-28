import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import pandas as pd
from pathlib import Path

DATA_DIR = Path('../data')

def load_filtered_csv(path=None):
    if path is None:
        path = DATA_DIR / 'processed' / 'arxiv_filtered_10k.csv'
    return pd.read_csv(path)

def save_df(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
