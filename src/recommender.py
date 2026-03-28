import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import joblib
import torch


def build_faiss_index(embeddings):
    # embeddings: numpy float32 array, L2-normalized for cosine similarity
    d = embeddings.shape[1]
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    return index


def load_sbert_model(path=None):
    # if a saved joblib exists, load it; otherwise, create fresh model
    if path:
        try:
            return joblib.load(path)
        except Exception:
            pass
    # fallback
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return SentenceTransformer('all-MiniLM-L6-v2', device=device)


def encode_texts(model, texts, device='cuda'):
    return model.encode(texts, device=device, convert_to_numpy=True)


def recommend(index, model, query_texts, df, top_n=5):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    embs = model.encode(query_texts, device=device, convert_to_numpy=True)
    # allow multi-text profile by averaging
    if len(embs.shape) == 2:
        user_emb = embs.mean(axis=0, keepdims=True)
    else:
        user_emb = embs.reshape(1, -1)
    faiss.normalize_L2(user_emb)
    D, I = index.search(user_emb.astype('float32'), top_n)
    # D: similarities, I: indices
    results = []
    for score, idx in zip(D[0], I[0]):
        row = df.iloc[idx]
        results.append({'title': row.get('title',''), 'authors': row.get('authors',''), 'categories': row.get('categories',''), 'abstract': row.get('abstract',''), 'score': float(score)})
    return results
