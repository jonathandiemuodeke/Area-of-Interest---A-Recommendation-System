# This file lists the typical commands to run the pipeline
# 1) Place your filtered CSV into data/processed/arxiv_filtered_10k.csv
# 2) Generate embeddings (SBERT) and save: python scripts/preprocess_gpu.py
# 3) Build FAISS index: python scripts/build_faiss_index.py
# 4) Run evaluation: python scripts/evaluate_gpu.py
# 5) Launch demo: python app/gradio_app.py
# Notes: adjust paths in scripts if needed
