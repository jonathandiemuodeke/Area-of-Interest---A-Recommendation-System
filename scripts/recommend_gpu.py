#!/usr/bin/env python3
import sys
import os

#  Ensure src/ is discoverable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import joblib
import numpy as np
import faiss
import torch
import pandas as pd
from src.recommender import recommend, load_sbert_model


def main(args):
    print(" Loading cleaned data...")
    df = pd.read_csv(args.cleaned_csv)

    print(" Loading SBERT embeddings...")
    embeddings = np.load(args.embeddings).astype('float32')

    print(" Loading FAISS index...")
    index = faiss.read_index(args.faiss_index)

    print(" Loading SBERT model...")
    model = load_sbert_model(args.model)

    #  Build query list (supports multiple with ||)
    queries = [q.strip() for q in args.query.split('||') if q.strip()]

    print(f" Running recommendations for {len(queries)} query(ies)...")
    results = recommend(index, model, queries, df, top_n=args.top_n)

    print("\n================= RECOMMENDATION RESULTS =================\n")

    for i, r in enumerate(results, 1):
        print(
            f"🔹 Recommendation #{i}\n"
            f"Title     : {r['title']}\n"
            f"Authors   : {r['authors']}\n"
            f"Category  : {r['categories']}\n"
            f"Score     : {r['score']:.4f}\n"
            f"------------------------------------------------------------\n"
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--cleaned_csv',
        default='../data/processed/arxiv_cleaned_gpu.csv'
    )

    parser.add_argument(
        '--embeddings',
        default='../data/processed/sbert_embeddings.npy'
    )

    parser.add_argument(
        '--faiss_index',
        default='../data/processed/faiss_index.index'
    )

    parser.add_argument(
        '--model',
        default='../data/processed/sbert_model.pkl'
    )

    parser.add_argument(
        '--query',
        required=True,
        help="Query text or multiple texts separated by '||'"
    )

    parser.add_argument(
        '--top_n',
        type=int,
        default=5
    )

    args = parser.parse_args()
    main(args)
