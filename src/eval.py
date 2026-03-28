import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from collections import Counter


def coverage(recommended_indices, dataset_size):
    return len(set(recommended_indices)) / dataset_size


def diversity_category(recommendations):
    cats = [r['categories'].split()[0] if r.get('categories') else None for r in recommendations]
    return len(set(cats))
