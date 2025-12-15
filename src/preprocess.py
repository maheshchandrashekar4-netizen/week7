from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def build_preprocess_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
