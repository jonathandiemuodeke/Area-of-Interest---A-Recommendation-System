#!/usr/bin/env python3
import numpy as np
import faiss
import joblib
from pathlib import Path

EMB_PATH = '../data/processed/sbert_embeddings.npy'
INDEX_OUT = '../data/processed/faiss_index.index'

if __name__ == '__main__':
    emb = np.load(EMB_PATH).astype('float32')
    d = emb.shape[1]
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(d)
    index.add(emb)
    Path(INDEX_OUT).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, INDEX_OUT)
    print('FAISS index saved to', INDEX_OUT)
