#!/usr/bin/env python3
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
from pathlib import Path
import numpy as np
import joblib
from src.data_utils import load_filtered_csv, save_df
from src.preprocessing import build_cleaned_text, generate_sbert_embeddings, save_embeddings


def main(args):
    df = load_filtered_csv(args.input)
    df['cleaned_text'] = build_cleaned_text(df)
    print('Cleaned text built, shape=', df.shape)
    # save cleaned csv
    save_df(df, args.cleaned_output)
    # generate embeddings
    device = 'cuda' if args.use_cuda else 'cpu'
    embeddings, model = generate_sbert_embeddings(df['cleaned_text'].tolist(), model_name=args.model, device=device, batch_size=args.batch_size)
    embeddings = embeddings.astype('float32')
    save_embeddings(embeddings, args.emb_out)
    joblib.dump(model, args.model_out)
    print('Saved embeddings and model')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='../data/processed/arxiv_filtered_10k.csv')
    parser.add_argument('--cleaned_output', default='../data/processed/arxiv_cleaned_gpu.csv')
    parser.add_argument('--emb_out', default='../data/processed/sbert_embeddings.npy')
    parser.add_argument('--model_out', default='../data/processed/sbert_model.pkl')
    parser.add_argument('--model', default='all-MiniLM-L6-v2')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--use_cuda', action='store_true')
    args = parser.parse_args()
    main(args)
