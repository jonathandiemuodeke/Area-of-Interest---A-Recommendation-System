# Scientific Article Recommendation System

## Overview

This project implements a recommendation system that suggests scientific articles to users based on their research interests using a TF-IDF and cosine similarity approach.

## Dataset

- Source: [arXiv Metadata Dataset (Cornell University)](https://www.kaggle.com/datasets/Cornell-University/arxiv)
- Filtered subset: 10,000 articles from `cs.AI` and `cs.LG` (2020–present)

## Project Structure

(Insert folder tree here)

## Running the Project

1. Run `01_data_filtering.ipynb` on Kaggle (done).
2. Download `arxiv_filtered_10k.csv` to `data/processed/`.
3. Run remaining notebooks in order (02–06).

## Techniques Used

- TF-IDF vectorization
- Truncated SVD (dimensionality reduction)
- Cosine similarity
- Exploratory Data Analysis

**\***CREATE A VIRTUAL ENVIRONMENT AND NAME IT SARS
