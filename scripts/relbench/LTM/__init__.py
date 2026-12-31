"""
Large tabular / text model baselines: TP-BERTa, Nomic, BGE

This package provides three main interfaces:

1. get_embeddings: embeddings of a DataFrame, returned as a numpy array

2. preprocess: embeddings of a dataset, saved as train.csv, val.csv, test.csv

3. train: train a prediction head on these CSV files
"""

from .get_embeddings import get_embeddings
from .process_tables import preprocess
from .train import train_prediction_head as train

__all__ = [
    'get_embeddings',
    'preprocess',
    'train',
]
