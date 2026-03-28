#!/usr/bin/env python3
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import numpy as np
import joblib
import faiss
from src.recommender import load_sbert_model, recommend
from src.eval import coverage, diversity_category


if __name__ == '__main__':
    df = pd.read_csv('../data/processed/arxiv_cleaned_gpu.csv')
    emb = np.load('../data/processed/sbert_embeddings.npy').astype('float32')
    model = load_sbert_model('../data/processed/sbert_model.pkl')
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    profiles = [
        'graph neural networks for drug discovery',
        'reinforcement learning in robotics',
        'natural language processing for scientific papers',
        'quantum computing algorithms',
        'computer vision for medical imaging'
    ]

    rec_idxs = []
    all_recs = []
    for p in profiles:
        recs = recommend(index, model, [p], df, top_n=10)
        all_recs.extend(recs)
        rec_idxs.extend([df[df['title']==r['title']].index[0] for r in recs])
    cov = coverage(rec_idxs, len(df))
    div = diversity_category(all_recs)
    print(f'Coverage: {cov:.2%}, Diversity (categories): {div}')
