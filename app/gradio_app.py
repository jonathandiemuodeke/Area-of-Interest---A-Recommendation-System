#!/usr/bin/env python3
"""
Gradio + CLI hybrid app:
- Loads config.yaml (or uses defaults)
- Builds/loads FAISS index
- Serves Gradio UI with:
    * user profile textbox (multi items separated by "||")
    * preset dropdown (AI / NLP / CV / Bio)
    * top_n slider
    * Markdown output with collapsible abstracts
    * Downloadable CSV of recommendations
    * Similarity bar chart (returned as img file)
- CLI mode: pass --query "..." to run headless and print/save CSV
- JSON logging for every recommendation request (appends to json_log file)
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import yaml
import json
import time
import tempfile
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import joblib
import faiss
import torch
from matplotlib import pyplot as plt

# Gradio import is optional for CLI-only use
try:
    import gradio as gr
except Exception:
    gr = None

from src.recommender import load_sbert_model, recommend

# ---------------------------
# Helper: load config
# ---------------------------
DEFAULT_CONFIG = {
    'data': {
        'cleaned_csv': 'data/processed/arxiv_cleaned_gpu.csv',
        'embeddings': 'data/processed/sbert_embeddings.npy'
    },
    'faiss': {
        'index_path': 'data/processed/faiss_index.index'
    },
    'model': {
        'sbert_model': 'data/processed/sbert_model.pkl'
    },
    'app': {
        'default_top_n': 5,
        'max_top_n': 20,
        'temp_dir': 'tmp',
        'json_log': 'reports/recommendation_log.json',
        'csv_outdir': 'reports/recommendations_csv'
    }
}

def load_config(path='config.yaml'):
    cfg = DEFAULT_CONFIG.copy()
    if Path(path).exists():
        with open(path, 'r', encoding='utf-8') as f:
            user_cfg = yaml.safe_load(f) or {}
        # deep update
        for k, v in user_cfg.items():
            if k in cfg and isinstance(v, dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    # ensure dirs
    Path(cfg['app']['temp_dir']).mkdir(parents=True, exist_ok=True)
    Path(cfg['app']['csv_outdir']).mkdir(parents=True, exist_ok=True)
    Path(Path(cfg['app']['json_log']).parent).mkdir(parents=True, exist_ok=True)
    return cfg

# ---------------------------
# Load resources (data, embeddings, model, faiss)
# ---------------------------
def initialize(cfg):
    print("Loading cleaned dataframe:", cfg['data']['cleaned_csv'])
    df = pd.read_csv(cfg['data']['cleaned_csv'])
    print("Loading embeddings:", cfg['data']['embeddings'])
    emb = np.load(cfg['data']['embeddings']).astype('float32')
    print("Embeddings shape:", emb.shape)

    # Build or load FAISS index
    index_path = cfg['faiss'].get('index_path')
    index = None
    if index_path and Path(index_path).exists():
        try:
            print("Loading FAISS index from", index_path)
            index = faiss.read_index(index_path)
            print("Loaded FAISS index:", index.ntotal, "vectors")
        except Exception as e:
            print("Failed to load FAISS index:", e)

    if index is None:
        print("Building FAISS index in-memory")
        faiss.normalize_L2(emb)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        print("FAISS index built, total vectors:", index.ntotal)

    # Load SBERT model or joblib pickled model
    model_path = cfg['model'].get('sbert_model')
    print("Loading SBERT model (or wrapper) from:", model_path)
    model = load_sbert_model(model_path)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:", device)

    return {
        'df': df,
        'embeddings': emb,
        'index': index,
        'model': model,
        'device': device
    }

# ---------------------------
# Utility: create Markdown + CSV + bar chart
# ---------------------------
def format_recommendations_markdown(recs):
    md = ""
    for r in recs:
        md += (
            f"### {r['title']}\n"
            f"**Authors:** {r['authors']}\n\n"
            f"**Category:** {r['categories']}\n\n"
            f"**Score:** {r['score']:.3f}\n\n"
            f"<details><summary>Abstract</summary>\n\n{r['abstract']}\n\n</details>\n\n"
            f"---\n\n"
        )
    return md

def save_recs_csv(recs, outdir, prefix='recommendation'):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    fname = f"{prefix}_{ts}.csv"
    fpath = Path(outdir) / fname
    pd.DataFrame(recs).to_csv(fpath, index=False)
    return str(fpath)

def save_similarity_bar(recs, temp_dir):
    # recs is list of dicts with 'title' and 'score'
    titles = [r['title'][:80] for r in recs]
    scores = [r['score'] for r in recs]
    fig, ax = plt.subplots(figsize=(8, max(2, 0.4*len(recs))))
    ax.barh(range(len(scores))[::-1], scores[::-1])
    ax.set_yticks(range(len(scores)))
    ax.set_yticklabels([t for t in titles[::-1]])
    ax.set_xlabel("Similarity score")
    ax.set_xlim(0, 1.0)
    plt.tight_layout()
    tmpfile = Path(temp_dir) / f"sim_bar_{int(time.time())}.png"
    fig.savefig(tmpfile, dpi=150)
    plt.close(fig)
    return str(tmpfile)

# ---------------------------
# JSON logging
# ---------------------------
def append_json_log(log_path, entry):
    # entry should be JSON-serializable dict
    if not Path(log_path).exists():
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump([entry], f, ensure_ascii=False, indent=2)
    else:
        with open(log_path, 'r+', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except Exception:
                data = []
            data.append(entry)
            f.seek(0)
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.truncate()

# ---------------------------
# High-level request handler
# ---------------------------
def handle_request(resources, cfg, user_texts, top_n, profile_preset=None, user_id=None):
    # profile_preset: optional short description to append if selected
    if profile_preset and profile_preset.lower() != 'none':
        # map presets to small descriptions (could be extended)
        preset_map = {
            'AI': 'graph neural networks drug discovery',
            'NLP': 'natural language processing scientific papers',
            'CV': 'computer vision medical imaging',
            'Bio': 'bioinformatics genomic analysis'
        }
        pp = preset_map.get(profile_preset, '')
        if pp:
            # append preset as another profile text so it influences aggregation
            if user_texts.strip():
                user_texts = user_texts.strip() + ' || ' + pp
            else:
                user_texts = pp

    queries = [q.strip() for q in user_texts.split('||') if q.strip()]
    if not queries:
        return {
            'markdown': "Please enter one or more queries / abstracts (separate multiple with `||`).",
            'csv': None,
            'img': None,
            'recs': []
        }

    # Generate recommendations (using src.recommender.recommend)
    recs = recommend(resources['index'], resources['model'], queries, resources['df'], top_n=top_n)

    # Save CSV
    csv_path = save_recs_csv(recs, cfg['app']['csv_outdir'])

    # Save similarity bar image
    img_path = save_similarity_bar(recs, cfg['app']['temp_dir'])

    # Prepare markdown
    md = format_recommendations_markdown(recs)

    # JSON log entry
    log_entry = {
        'timestamp_utc': datetime.utcnow().isoformat() + "Z",
        'user_id': user_id,
        'queries': queries,
        'top_n': top_n,
        'preset': profile_preset,
        'num_recommendations': len(recs),
        'csv_path': csv_path,
        'img_path': img_path,
        'recs_summary': [
            {'title': r['title'], 'score': r['score'], 'categories': r['categories']} for r in recs
        ]
    }
    append_json_log(cfg['app']['json_log'], log_entry)

    return {
        'markdown': md,
        'csv': csv_path,
        'img': img_path,
        'recs': recs
    }

# ---------------------------
# CLI runner
# ---------------------------
def run_cli(cfg, args):
    resources = initialize(cfg)
    out = handle_request(resources, cfg, args.query, args.top_n, profile_preset=args.preset, user_id=args.user_id)
    print("=== Markdown ===")
    print(out['markdown'][:2000])  # print first portion
    print("\nCSV saved to:", out['csv'])
    print("Image saved to:", out['img'])
    return 0

# ---------------------------
# Gradio UI
# ---------------------------
def run_gradio(cfg):
    if gr is None:
        raise RuntimeError("Gradio is not installed in this environment. Install it with `pip install gradio`.")

    resources = initialize(cfg)

    preset_options = ['None', 'AI', 'NLP', 'CV', 'Bio']

    def query_fn(texts, top_n, preset):
        res = handle_request(resources, cfg, texts, top_n, profile_preset=preset, user_id=None)
        # return markdown and file objects
        # For CSV we return a file path (Gradio will provide a download)
        return res['markdown'], res['csv'], res['img']

    with gr.Blocks() as demo:
        gr.Markdown("# Scientific Article Recommender (SBERT + FAISS)\nEnter one or more queries/abstracts separated by `||`.\n")
        with gr.Row():
            txt = gr.Textbox(label="User profile (separate items with ||)", lines=4)
            preset = gr.Dropdown(label="Profile preset (optional)", choices=preset_options, value='None')
        with gr.Row():
            topn = gr.Slider(1, cfg['app']['max_top_n'], value=cfg['app']['default_top_n'], step=1, label='Top N')
        with gr.Row():
            btn = gr.Button("Recommend")
        # Outputs: Markdown, CSV file, Similarity bar image
        out_md = gr.Markdown()
        out_csv = gr.File(label="Download recommendations (CSV)")
        out_img = gr.Image(type='filepath', label='Similarity scores')

        btn.click(fn=query_fn, inputs=[txt, topn, preset], outputs=[out_md, out_csv, out_img])

    demo.launch()

# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--mode', choices=['gui', 'cli'], default='gui', help='Run mode')
    parser.add_argument('--query', help='(CLI) Query text, use || to separate multiple items')
    parser.add_argument('--top_n', type=int, default=None)
    parser.add_argument('--preset', default=None, help='Profile preset: AI, NLP, CV, Bio')
    parser.add_argument('--user_id', default=None, help='Optional user id for logging')

    args = parser.parse_args()
    cfg = load_config(args.config)

    # override default top_n if CLI provided
    if args.top_n is None:
        args.top_n = cfg['app']['default_top_n']

    if args.mode == 'cli':
        if not args.query:
            print("CLI mode requires --query argument.")
            sys.exit(1)
        return run_cli(cfg, args)
    else:
        return run_gradio(cfg)

if __name__ == '__main__':
    main()
