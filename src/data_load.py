from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd

def load_data(test_size=0.2, random_state=42):
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target

    return train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
