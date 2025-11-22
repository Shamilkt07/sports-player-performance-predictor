#Create a safe predictor helper

import pandas as pd
import joblib
import os

MODEL_PATH = "models/model.pkl"
CLEAN_DATA_PATH = "data/players_clean.csv"

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)
    return joblib.load(MODEL_PATH)

def prepare_input(sample: dict):
    """Convert user input into full input row using train CSV defaults."""
    if not os.path.exists(CLEAN_DATA_PATH):
        raise FileNotFoundError(CLEAN_DATA_PATH)

    df_train = pd.read_csv(CLEAN_DATA_PATH)

    # Target column removal
    target = "overall"
    features = [c for c in df_train.columns if c != target]

    num_cols = df_train[features].select_dtypes(include="number").columns
    cat_cols = df_train[features].select_dtypes(exclude="number").columns

    num_default = df_train[num_cols].median()
    cat_default = df_train[cat_cols].mode().iloc[0]

    full_row = {}
    for col in features:
        if col in sample:
            full_row[col] = sample[col]
        else:
            if col in num_cols:
                full_row[col] = float(num_default[col])
            else:
                full_row[col] = cat_default[col]

    return pd.DataFrame([full_row], columns=features)
