#!/usr/bin/env python3
import sys
import os

# ✅ Ensure src/ is discoverable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gradio as gr
import pandas as pd
import numpy as np
import joblib
import faiss
import torch
from src.recommender import load_sbert_model, recommend


def start():
    print("✅ Loading cleaned dataset...")
    df = pd.read_csv('../data/processed/arxiv_cleaned_gpu.csv')

    print("✅ Loading embeddings...")
    emb = np.load('../data/processed/sbert_embeddings.npy').astype('float32')
    faiss.normalize_L2(emb)

    print("✅ Building FAISS index...")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    print("✅ Loading SBERT model...")
    model = load_sbert_model('../data/processed/sbert_model.pkl')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"✅ Running on device: {device}")

    def query_fn(texts, top_n):
        queries = [q.strip() for q in texts.split('||') if q.strip()]

        recs = recommend(index, model, queries, df, top_n=top_n)

        md = ""

        for r in recs:
            md += (
                f"### {r['title']}\n"
                f"**Authors:** {r['authors']}\n\n"
                f"**Category:** {r['categories']}\n\n"
                f"**Score:** {r['score']:.3f}\n\n"
                f"<details><summary>Abstract</summary>\n\n"
                f"{r['abstract']}\n\n"
                f"</details>\n\n"
                f"---\n\n"
            )

        return md

    iface = gr.Interface(
        fn=query_fn,
        inputs=[
            gr.Textbox(lines=4, label='User profile (separate items with ||)'),
            gr.Slider(1, 20, value=5, label='Top N')
        ],
        outputs=[gr.Markdown()],
        title='Scientific Article Recommender (Gradio)'
    )

    iface.launch()


if __name__ == '__main__':
    start()
