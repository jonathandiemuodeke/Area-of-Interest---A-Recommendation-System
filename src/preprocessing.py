import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import re
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
import joblib


def clean_text(text):
    if text is None:
        return ''
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def build_cleaned_text(df, fields=('title','abstract','categories')):
    parts = []
    for f in fields:
        if f in df.columns:
            parts.append(df[f].astype(str))
        else:
            parts.append(df.get(f, ['']*len(df)))
    combined = (parts[0] + ' ' + parts[1] + ' ' + parts[2]).fillna('').astype(str)
    return combined.apply(clean_text)


def generate_sbert_embeddings(texts, model_name='all-MiniLM-L6-v2', device='cuda', batch_size=64):
    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, device=device)
    return embeddings, model


def save_embeddings(embeddings, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, embeddings)
